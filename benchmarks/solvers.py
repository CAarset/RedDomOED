"""Benchmark of the design solvers: the relaxed problem, the p-continuation and exact binary designs.

Problems are synthetic low-rank factors of growing size (``AOptimal.from_factors``: R with a decaying spectrum,
C_hat with a decaying spectrum, ``--per-sensor`` observations per sensor), or factors saved from a real problem
(``--factors``, e.g. ``examples/helmholtz_paper.py --save-factors``). Every (problem, method) runs in a fresh
process; records are appended to a JSON file, and ``--table`` compares the methods on every problem (values
relative to the best any method found).

    uv sync --extra casadi --group bench
    uv run python benchmarks/solvers.py --device cuda --sensors 30 100 300 1000 3000 --rank 100 300 --out solvers.json
    uv run python benchmarks/solvers.py --device cuda --factors results/paper/factors.npz --budget 6 24 --out paper.json
    uv run python benchmarks/solvers.py --table --out solvers.json

Methods (``--methods``; ``default`` and ``all`` name the groups below):

  newton          the built-in method: projected gradient, then active-set Newton on the free sensors
  ipopt           Ipopt (interior point) through CasADi, exact Hessian
  ipopt-lbfgs     Ipopt with its limited-memory quasi-Newton Hessian
  sqp-<qp>        CasADi's sqpmethod, exact Hessian, QP solver <qp>: qrqp, qpoases, highs, daqp (default group);
                  osqp, proxqp, piqp, ipqp. Its convexification fails on the nonconvex continuation steps (CasADi
                  3.8), so these continue with Ipopt
  feasiblesqp     CasADi's feasiblesqpmethod (continuation: Ipopt)
  uno, sleqp      the Uno and SLEQP interfaces of CasADi (continuation: Ipopt)
  madnlp          MadNLP (GPU interior point) through CasADi: needs MadNLP's libMad.so on the library path; options
                  via --options '{"madnlp": {"madnlp": {...}}}'
  bonmin          exact binary design by branch and bound (Bonmin B-BB through CasADi), for few sensors
  cvxpy-<SOLVER>  the relaxed problem as a second-order cone program in CVXPY, solved by <SOLVER>: CLARABEL and SCS
                  (default group), MOSEK, and the GPU solvers CUCLARABEL and CUOPT where installed

The objective and its derivatives always evaluate on ``--device`` (torch: "cuda" also means an AMD GPU with a ROCm
build of PyTorch); the CasADi solvers and CVXPY's CPU solvers run on the CPU. Sizes a method cannot handle are
skipped with a reason: exact-Hessian methods above ``--max-dense`` sensors (the n x n Hessian), Bonmin above
``--bonmin-max-sensors``, CVXPY when its conic data exceed ``--cvxpy-max-nnz`` nonzeros.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import subprocess
import sys
import time

os.environ.setdefault("NGSRNG_QUIET", "1")

QPS = ("qrqp", "qpoases", "highs", "daqp", "osqp", "proxqp", "piqp", "ipqp")
CVXPY_OPTIONS = {"CLARABEL": {"tol_gap_abs": 1e-10, "tol_gap_rel": 1e-10, "tol_feas": 1e-10, "max_iter": 500},
                 "SCS": {"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iters": 200_000},
                 "CUCLARABEL": {"tol_gap_abs": 1e-10, "tol_gap_rel": 1e-10, "tol_feas": 1e-10}}
DEFAULT = ["newton", "ipopt", "ipopt-lbfgs", "sqp-qrqp", "sqp-qpoases", "sqp-highs", "sqp-daqp", "bonmin",
           "cvxpy-CLARABEL", "cvxpy-SCS"]
ALL = DEFAULT + [f"sqp-{q}" for q in QPS if f"sqp-{q}" not in DEFAULT] + [
    "feasiblesqp", "uno", "sleqp", "madnlp", "cvxpy-MOSEK", "cvxpy-CUCLARABEL", "cvxpy-CUOPT"]


def spec(name: str) -> dict:
    """What a method name runs: {"relaxed": (method, options), "continuation": ...} or {"binary": ...} or
    {"cvxpy": solver}; "casadi": the CasADi plugin it needs (None: none)."""
    ipopt = ("ipopt", {})
    if name == "newton":
        return {"relaxed": ("newton", {}), "continuation": ("newton", {}), "casadi": None, "dense": False}
    if name in ("ipopt", "ipopt-lbfgs"):
        o = {"hessian": "limited-memory"} if name == "ipopt-lbfgs" else {}
        return {"relaxed": ("ipopt", o), "continuation": ("ipopt", o), "casadi": "ipopt", "dense": not o}
    if name.startswith("sqp-") and name[4:] in QPS:
        return {"relaxed": ("sqpmethod", {"qpsol": name[4:]}), "continuation": ipopt, "casadi": "sqpmethod",
                "dense": True}
    if name in ("feasiblesqp", "uno", "sleqp"):
        plugin = "feasiblesqpmethod" if name == "feasiblesqp" else name
        return {"relaxed": (plugin, {}), "continuation": ipopt, "casadi": plugin, "dense": True}
    if name == "madnlp":
        return {"relaxed": ("madnlp", {}), "continuation": ("madnlp", {}), "casadi": "madnlp", "dense": True}
    if name == "bonmin":
        return {"binary": ("bonmin", {}), "casadi": "bonmin", "dense": True}
    if name.startswith("cvxpy-"):
        return {"cvxpy": name[6:].upper(), "casadi": None, "dense": False}
    raise ValueError(f"unknown method {name!r}")


# ---------------------------------------------------------------------------------------------------- problems
def synthetic(n_sensors, per_sensor, rank, seed=0, noise=1e-3):
    import numpy as np

    rng = np.random.default_rng(seed)
    m = n_sensors * per_sensor
    scales = 1.0 / (1.0 + np.arange(rank)) ** 1.5  # decaying data-informed spectrum
    r = scales[:, None] * rng.standard_normal((rank, m)) / np.sqrt(noise)
    q, _ = np.linalg.qr(rng.standard_normal((rank, rank)))
    chat = (q * (1.0 / (1.0 + np.arange(rank)) ** 2)) @ q.T
    return r, chat, np.tile(np.arange(n_sensors), per_sensor)


def load_problem(cfg):
    """(R, C_hat, sensor of every observation) of a configuration."""
    import numpy as np

    if cfg["source"] == "synthetic":
        return synthetic(cfg["sensors"], cfg["per_sensor"], cfg["rank"], cfg["seed"])
    f = np.load(cfg["source"])
    return f["r"], f["chat"], f["sensors"]


def problem_size(cfg):
    """(sensors, observations, rank) without building the problem."""
    if cfg["source"] == "synthetic":
        return cfg["sensors"], cfg["sensors"] * cfg["per_sensor"], cfg["rank"]
    import numpy as np

    f = np.load(cfg["source"])
    return int(f["sensors"].max()) + 1, int(f["r"].shape[1]), int(f["r"].shape[0])


def cvxpy_relaxed(r, chat, rows, budget, solver, options):
    """The relaxed problem as an SOCP (Sagnol 2011): with L_w = I + sum_k w_k R_k R_k^T and C_hat = K K^T,
    tr(L_w^-1 C_hat) = min |K - R Z|_F^2 + sum_k |Z_k|_F^2 / w_k over Z (one block of rows per sensor), and each
    |Z_k|^2 <= t_k w_k is a rotated second-order cone. Returns (weights, timings and solver statistics)."""
    import cvxpy as cp
    import numpy as np

    lam, vec = np.linalg.eigh(0.5 * (chat + chat.T))
    keep = lam > 1e-14 * lam.max()
    kmat = vec[:, keep] * np.sqrt(lam[keep])
    n = int(rows.max()) + 1
    counts = np.bincount(rows, minlength=n)
    if counts.min() != counts.max():
        raise ValueError("the SOCP formulation here assumes the same number of observations for every sensor")
    p, ncol = int(counts[0]), kmat.shape[1]
    a = r[:, np.argsort(rows, kind="stable")]  # rows of Z blocked by sensor
    w, t = cp.Variable(n, nonneg=True), cp.Variable(n)
    z = cp.Variable((n * p, ncol))
    zr = cp.reshape(z, (n, p * ncol), order="C")
    cone = cp.SOC(t + w, cp.hstack([2 * zr, cp.reshape(t - w, (n, 1), order="C")]), axis=1)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(kmat - a @ z) + cp.sum(t)), [w <= 1, cp.sum(w) <= budget, cone])
    t0 = time.perf_counter()
    prob.solve(solver=solver, **options)
    total = time.perf_counter() - t0
    stats = prob.solver_stats
    info = {"status": prob.status, "time": total, "compile_time": prob.compilation_time,
            "solve_time": getattr(stats, "solve_time", None), "iterations": getattr(stats, "num_iters", None),
            "socp_value": None if prob.value is None else float(prob.value - np.trace(chat))}
    return np.clip(np.asarray(w.value, dtype=float), 0.0, 1.0), info


# ------------------------------------------------------------------------------------------------------ worker
def run_one(cfg):
    import ngsrng  # noqa: F401, I001  (torch before anything NGSolve)
    import numpy as np
    import torch

    import reddomoed as oed
    from reddomoed.relaxed import POLISH_BOUND, relaxed_problem
    from reddomoed.solvers import minimize

    gpu = cfg["device"].startswith("cuda")

    def sync():
        if gpu:
            torch.cuda.synchronize()

    def clock():
        sync()
        return time.perf_counter()

    r, chat, rows = load_problem(cfg)
    obj = oed.AOptimal.from_factors(r, chat, rows, device=cfg["device"])
    k = min(cfg["budget"], obj.n - 1)
    method = spec(cfg["method"])
    rec = {"config": cfg, "sizes": {"sensors": obj.n, "observations": int(r.shape[1]), "rank": obj.rank,
                                    "budget": k}, "times": {}}
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    # oracle costs (after a warm-up evaluation)
    rng = np.random.default_rng(1)
    ws = rng.uniform(0, 1, (6, obj.n)) * (k / obj.n * 2)
    obj.value_and_gradient(ws[0])
    t = clock()
    for w in ws[1:]:
        obj.value_and_gradient(w)
    rec["times"]["value_and_gradient"] = (clock() - t) / 5
    t = clock()
    obj.hessian(ws[1], np.arange(min(40, obj.n)))
    rec["times"]["hessian_40"] = clock() - t
    if method["dense"]:
        t = clock()
        obj.hessian(ws[2])
        rec["times"]["hessian_full"] = clock() - t
    extra = cfg.get("options", {})

    def certificate(w):
        c = oed.certify(obj, w, k)
        return {"certified": bool(c.optimal), "violation": float(c.violation), "dominant": int(c.dominant.size),
                "free": int(c.free.size)}

    def polish(w):
        """The Newton phase from w: weights onto their bounds, ties exact (what solve_relaxed does after CasADi)."""
        t = clock()
        sol = minimize(relaxed_problem(obj, k), w, method="newton", maxiter=0, bound=POLISH_BOUND)
        return sol.x, clock() - t

    if "relaxed" in method:
        name, opts = method["relaxed"]
        t = clock()
        rel = oed.solve_relaxed(obj, k, method=name, polish=False, **(opts | extra))
        rec["times"]["relaxed"] = clock() - t
        rec["relaxed"] = {"value": rel.value, "status": rel.solution.status, "iterations": rel.solution.iterations,
                          "oracle_calls": rel.solution.counts} | certificate(rel.weights)
        start = rel
        if name != "newton":
            w, rec["times"]["polish"] = polish(rel.weights)
            rec["polished"] = {"value": obj.value(w)} | certificate(w)
            start = oed.solve_relaxed(obj, k, w0=w, method="newton")  # continuation from the exact classification
        if cfg["continuation"]:
            cname, copts = method["continuation"]
            t = clock()
            des = oed.p_continuation(obj, k, start, method=cname, **(copts | (extra if cname == name else {})))
            rec["times"]["p_continuation"] = clock() - t
            rec["binary"] = {"value": des.value, "method": cname, "success": bool(des.success),
                             "passes": des.passes,
                             "sensors": None if des.sensors is None else des.sensors.tolist()}
    elif "binary" in method:
        ref = oed.solve_relaxed(obj, k)
        x0 = obj.indicator(np.argsort(-ref.weights, kind="stable")[:k])
        problem = relaxed_problem(obj, k)
        t = clock()
        sol = minimize(problem, x0, method="bonmin", discrete=True, time_limit=cfg["bonmin_time_limit"], **extra)
        rec["times"]["binary"] = clock() - t
        chosen = np.flatnonzero(sol.x > 0.5)
        rec["binary"] = {"value": obj.value(obj.indicator(chosen)), "method": "bonmin", "status": sol.status,
                         "oracle_calls": sol.counts, "sensors": chosen.tolist(), "relaxed_bound": ref.value}
    else:
        solver = method["cvxpy"]
        f = obj.factors()
        w, info = cvxpy_relaxed(f["r"], f["chat"], f["sensors"], k, solver, CVXPY_OPTIONS.get(solver, {}) | extra)
        rec["times"]["relaxed"] = info.pop("time")
        rec["relaxed"] = {"value": obj.value(w)} | info | certificate(w)
        w, rec["times"]["polish"] = polish(w)
        rec["polished"] = {"value": obj.value(w)} | certificate(w)
    rec["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9 if gpu else None
    rec["hardware"] = hardware(torch, gpu)
    return rec


def hardware(torch, gpu):
    out = {"cpu": platform.processor() or platform.machine(), "cpus": os.cpu_count(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "hip": getattr(torch.version, "hip", None),
           "gpu": torch.cuda.get_device_name(0) if gpu else None, "python": platform.python_version()}
    for mod in ("casadi", "cvxpy", "ngsrng"):
        try:
            out[mod] = getattr(__import__(mod), "__version__", "?")
        except ImportError:
            out[mod] = None
    return out


# ------------------------------------------------------------------------------------------------------- table
def instance(c):
    return (c["device"], c["source"], c.get("sensors"), c.get("rank"), c["budget"], c.get("seed"))


def table(path):
    recs = json.load(open(path))
    best = {}
    for r in recs:
        if "error" in r or "skipped" in r:
            continue
        key = instance(r["config"])
        b = best.setdefault(key, {"relaxed": float("inf"), "binary": float("inf")})
        for part in ("relaxed", "polished"):
            if part in r:
                b["relaxed"] = min(b["relaxed"], r[part]["value"])
        if "binary" in r:
            b["binary"] = min(b["binary"], r["binary"]["value"])
    print(f"{'device':6} {'problem':>16} {'k':>3} {'method':15} {'relaxed s':>9} {'rel. err':>8} {'cert':>4} "
          f"{'grads':>6} {'hess':>5} {'polish s':>8} {'contin. s':>9} {'binary err':>10}  note")
    for r in sorted(recs, key=lambda r: (instance(r["config"]), r["config"]["method"])):
        c = r["config"]
        name = (f"{c['sensors']}x{c['rank']}" if c["source"] == "synthetic" else os.path.basename(c["source"]))[:16]
        head = f"{c['device']:6} {name:>16} {c['budget']:3d} {c['method']:15}"
        if "skipped" in r or "error" in r:
            print(f"{head}  {'skipped: ' + r['skipped'] if 'skipped' in r else 'ERROR ' + r['error'][-100:]!s}")
            continue
        b, t = best[instance(c)], r["times"]
        rel, bina = r.get("relaxed"), r.get("binary")
        relerr = (rel["value"] - b["relaxed"]) / abs(b["relaxed"]) if rel else float("nan")
        binerr = (bina["value"] - b["binary"]) / abs(b["binary"]) if bina else float("nan")
        calls = (rel or {}).get("oracle_calls", (bina or {}).get("oracle_calls", {}))
        note = (rel or bina).get("status", "")
        cert = "-" if not rel else "yes" if rel["certified"] else "no"
        print(f"{head} {t.get('relaxed', t.get('binary', float('nan'))):9.3f} {relerr:8.1e} {cert:>4} "
              f"{calls.get('gradients', '-'):>6} {calls.get('hessians', '-'):>5} {t.get('polish', float('nan')):8.3f} "
              f"{t.get('p_continuation', float('nan')):9.3f} {binerr:10.1e}  {str(note)[:30]}")


# -------------------------------------------------------------------------------------------------------- main
def skip_reason(cfg, args):
    """Why a configuration cannot run (None: it can)."""
    method = spec(cfg["method"])
    n, m, rank = problem_size(cfg)
    if method["dense"] and n > args.max_dense:
        return f"{n} sensors > --max-dense {args.max_dense} (dense n x n Hessian)"
    if "binary" in method and n > args.bonmin_max_sensors:
        return f"{n} sensors > --bonmin-max-sensors {args.bonmin_max_sensors}"
    if method["casadi"]:
        try:
            import casadi
        except ImportError:
            return "CasADi is not installed (uv sync --extra casadi)"
        if not casadi.has_nlpsol(method["casadi"]):
            return f"CasADi cannot load the {method['casadi']} plugin"
    if "cvxpy" in method:
        try:
            import cvxpy
        except ImportError:
            return "CVXPY is not installed (uv sync --group bench)"
        if method["cvxpy"] not in cvxpy.installed_solvers():
            return f"CVXPY solver {method['cvxpy']} is not installed"
        if rank * rank * m > args.cvxpy_max_nnz:
            return f"SOCP data of about {rank * rank * m:.1e} nonzeros > --cvxpy-max-nnz {args.cvxpy_max_nnz:.0e}"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", nargs="+", default=["cpu"], help="torch devices ('cuda' also for ROCm builds)")
    ap.add_argument("--methods", nargs="+", default=["default"], help="method names, or the groups default / all")
    ap.add_argument("--sensors", type=int, nargs="+", default=[30, 100, 300, 1000, 3000])
    ap.add_argument("--per-sensor", type=int, default=14, help="observations per sensor (synthetic problems)")
    ap.add_argument("--rank", type=int, nargs="+", default=[100, 300])
    ap.add_argument("--factors", nargs="+", default=[], help="saved factors (.npz) instead of synthetic problems")
    ap.add_argument("--budget", type=int, nargs="+", default=[24])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-continuation", action="store_true")
    ap.add_argument("--max-dense", type=int, default=6000, help="largest n for exact-Hessian (dense n x n) methods")
    ap.add_argument("--bonmin-max-sensors", type=int, default=40)
    ap.add_argument("--bonmin-time-limit", type=float, default=600.0)
    ap.add_argument("--cvxpy-max-nnz", type=float, default=5e7)
    ap.add_argument("--options", default="{}", help='JSON: extra solver options per method (for its own solver, not '
                    'the Ipopt continuation of the SQP methods), e.g. \'{"ipopt": {"ipopt.linear_solver": "ma57"}}\'')
    ap.add_argument("--timeout", type=float, default=1800, help="seconds per configuration")
    ap.add_argument("--out", default="solvers.json")
    ap.add_argument("--table", action="store_true", help="print the comparison of --out and exit")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.table:
        return table(args.out)
    if args.worker:
        print(json.dumps(run_one(json.loads(args.worker))))
        return
    methods = []
    for m in args.methods:
        methods += DEFAULT if m == "default" else ALL if m == "all" else [m]
    for m in methods:
        spec(m)  # unknown names fail before anything runs
    extra = json.loads(args.options)
    if args.factors:
        problems = [{"source": os.path.abspath(f)} for f in args.factors]
    else:
        problems = [{"source": "synthetic", "sensors": s, "rank": r, "per_sensor": args.per_sensor, "seed": args.seed}
                    for s, r in itertools.product(args.sensors, args.rank)]
    records = json.load(open(args.out)) if os.path.exists(args.out) else []
    for device, prob, budget, method in itertools.product(args.device, problems, args.budget, methods):
        cfg = prob | {"device": device, "budget": budget, "method": method, "continuation": not args.no_continuation,
                      "bonmin_time_limit": args.bonmin_time_limit, "options": extra.get(method, {})}
        reason = skip_reason(cfg, args)
        if reason:
            print("skipping", method, prob, "-", reason, flush=True)
            records.append({"config": cfg, "skipped": reason})
            json.dump(records, open(args.out, "w"), indent=1)
            continue
        print("running", cfg, flush=True)
        try:
            proc = subprocess.run([sys.executable, __file__, "--worker", json.dumps(cfg)], capture_output=True,
                                  text=True, timeout=args.timeout)
            rec = json.loads(proc.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            rec = {"config": cfg, "error": f"timeout after {args.timeout} s"}
        except (IndexError, json.JSONDecodeError):
            rec = {"config": cfg, "error": proc.stderr[-4000:]}
        records.append(rec)
        json.dump(records, open(args.out, "w"), indent=1)
    table(args.out)


if __name__ == "__main__":
    main()
