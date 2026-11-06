"""Performance benchmark of the design pipeline on the Helmholtz source problem.

Times every stage (mesh, observation matrix, prior, factorisation, objective set-up, objective evaluations, relaxed
solve, p-continuation, greedy, random search) over a grid of problem sizes, on the CPU or a GPU (ngsrng runs the
prior and the factorisation there, and the design linear algebra follows the prior's device; ``--device cuda`` is
also the device name of an AMD GPU under PyTorch's ROCm build). Meant for capable machines; every configuration
runs in a fresh process, so one that runs out of memory does not stop the others.

    uv sync --extra cuda          # NVIDIA: CUDA torch and ngsrng's cuDSS solver (AMD: --extra rocm)
    uv run python benchmarks/benchmark.py --device cuda --maxh 0.03 0.02 --order 1 2 --sensors 300 1000 \
        --rank exact 500 --out benchmark.json

``--method`` picks the design solver (default: the built-in Newton method; "ipopt" for CasADi's Ipopt);
``benchmarks/solvers.py`` compares the solvers in detail.

Results (one record per configuration: sizes, timings in seconds, peak memory, versions, hardware) are appended to
the JSON file; ``--table`` prints a summary of an existing file.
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


def run_one(cfg: dict) -> dict:
    import ngsrng  # noqa: I001  (torch before NGSolve)
    import ngsolve
    import numpy as np
    import torch

    import reddomoed as oed
    from reddomoed import helmholtz as hz

    cuda = cfg["device"].startswith("cuda")
    rec = {"config": cfg, "times": {}, "sizes": {}}

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def timed(name, fn, repeat=1):
        sync()
        t = time.perf_counter()
        for _ in range(repeat):
            out = fn()
        sync()
        rec["times"][name] = (time.perf_counter() - t) / repeat
        return out

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    geo = hz.Geometry()
    mesh = timed("mesh", lambda: geo.mesh(maxh=cfg["maxh"], refine_source=cfg["refine_source"]))
    sensors = timed("sensors", lambda: hz.ring_sensors(mesh, cfg["sensors"], *geo.sensor_radii))
    model = hz.HelmholtzSource(mesh, order=cfg["order"], wavenumbers=hz.PAPER_WAVENUMBERS[: cfg["wavenumbers"]])
    g = timed("observation_matrix", lambda: model.observation_matrix(sensors))
    prior = timed("prior", lambda: hz.prior(model.parameter_space, device=cfg["device"], seed=0))
    rank = None if cfg["rank"] == "exact" else int(cfg["rank"])
    obs = timed("factorisation", lambda: ngsrng.LinearObservations(prior, g, noise=1.0, rank=rank,
                                                                     power_iterations=cfg["power_iterations"]))
    rows = model.sensor_of_row(len(sensors))
    level = 1e-2 * float(np.mean(obs.data_variance())) if obs.exact else 1e-2
    obj = timed("objective_setup", lambda: oed.AOptimal(obs, rows, noise_scale=level))
    rec["sizes"] = {"parameter_ndof": model.parameter_space.ndof, "state_ndof": model.state_space.ndof,
                    "sensors": len(sensors), "observations": int(g.shape[0]), "nrand": int(prior.nrand),
                    "rank": obj.rank, "engine": getattr(prior, "engine", "?")}
    rng = np.random.default_rng(0)
    ws = rng.uniform(0, 1, (cfg["evals"], obj.n))
    it = iter(ws)
    timed("value_and_gradient", lambda: obj.value_and_gradient(next(it)), repeat=cfg["evals"])
    v = rng.standard_normal(obj.n)
    it = iter(ws)
    timed("hessp", lambda: obj.hessp(next(it), v), repeat=min(cfg["evals"], 10))
    timed("hessian_32", lambda: obj.hessian(ws[0], np.arange(min(32, obj.n))))
    k = min(cfg["budget"], obj.n - 1)
    rel = timed("relaxed", lambda: oed.solve_relaxed(obj, k, method=cfg["method"]))
    rec["relaxed"] = {"certified": bool(rel.optimal), "iterations": rel.solution.iterations,
                      "oracle_calls": rel.solution.counts, "dominant": int(rel.certificate.dominant.size),
                      "free": int(rel.certificate.free.size)}
    des = timed("p_continuation", lambda: oed.p_continuation(obj, k, rel, method=cfg["method"]))
    rec["binary"] = {"success": bool(des.success), "passes": des.passes, "gap": float(des.gap)}
    timed("greedy", lambda: oed.greedy(obj, k))
    timed("random_search_100", lambda: oed.random_search(obj, k, trials=100, seed=0))
    rec["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9 if cuda else None
    try:
        import resource

        rec["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError:
        rec["peak_rss_gb"] = None
    rec["versions"] = {"ngsrng": getattr(ngsrng, "__version__", "?"), "ngsolve": ngsolve.__version__,
                       "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()}
    rec["hardware"] = {"cpu": platform.processor() or platform.machine(), "cpus": os.cpu_count(),
                       "gpu": torch.cuda.get_device_name(0) if cuda else None, "cuda": torch.version.cuda,
                       "hip": getattr(torch.version, "hip", None)}
    return rec


def table(path):
    recs = json.load(open(path))
    keys = ["observation_matrix", "factorisation", "objective_setup", "value_and_gradient", "relaxed",
            "p_continuation", "greedy"]
    head = f"{'device':8} {'maxh':>5} {'p':>2} {'sens':>5} {'ndof':>7} {'rank':>5} "
    print(head + " ".join(f"{k[:12]:>12}" for k in keys))
    for r in recs:
        if "error" in r:
            print(r["config"], "ERROR", r["error"][-200:])
            continue
        c, s, t = r["config"], r["sizes"], r["times"]
        print(f"{c['device']:8} {c['maxh']:5.3f} {c['order']:2d} {s['sensors']:5d} {s['parameter_ndof']:7d} "
              f"{s['rank']:5d} " + " ".join(f"{t.get(k, float('nan')):12.4g}" for k in keys))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", nargs="+", default=["cpu"])
    ap.add_argument("--maxh", type=float, nargs="+", default=[0.03])
    ap.add_argument("--order", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--sensors", type=int, nargs="+", default=[300])
    ap.add_argument("--rank", nargs="+", default=["exact"], help="'exact' or the rank of a randomised factorisation")
    ap.add_argument("--power-iterations", type=int, default=2)
    ap.add_argument("--wavenumbers", type=int, default=7, help="how many of the paper's 7 wave numbers")
    ap.add_argument("--refine-source", type=int, default=1)
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--evals", type=int, default=20)
    ap.add_argument("--method", default="newton", help="design solver: newton, or ipopt (CasADi)")
    ap.add_argument("--out", default="benchmark.json")
    ap.add_argument("--table", action="store_true", help="print a summary of --out and exit")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.table:
        return table(args.out)
    if args.worker:
        print(json.dumps(run_one(json.loads(args.worker))))
        return
    records = json.load(open(args.out)) if os.path.exists(args.out) else []
    for device, maxh, order, sensors, rank in itertools.product(args.device, args.maxh, args.order, args.sensors,
                                                                 args.rank):
        cfg = {"device": device, "maxh": maxh, "order": order, "sensors": sensors, "rank": rank,
               "power_iterations": args.power_iterations, "wavenumbers": args.wavenumbers,
               "refine_source": args.refine_source, "budget": args.budget, "evals": args.evals,
               "method": args.method}
        print("running", cfg, flush=True)
        proc = subprocess.run([sys.executable, __file__, "--worker", json.dumps(cfg)], capture_output=True, text=True)
        try:
            rec = json.loads(proc.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            rec = {"config": cfg, "error": proc.stderr[-4000:]}
        records.append(rec)
        json.dump(records, open(args.out, "w"), indent=1)
    table(args.out)


if __name__ == "__main__":
    main()
