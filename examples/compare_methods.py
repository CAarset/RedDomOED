"""Binary designs by every method, from saved factors (``AOptimal.factors()``, e.g. ``--save-factors`` of
helmholtz_paper.py or the factors.npz of elastic.py).

    uv run python examples/compare_methods.py results/elastic/factors.npz --budgets 1-40 42-100:2 --out s.json
    uv run python examples/compare_methods.py results/elastic/factors.npz --noise-scale 0.1 --budgets 5 10 \\
        --start-budgets 5 10 --random-starts 10 --out results/sweep/s01.json

For every budget: the relaxed optimum w* with its classification, and binary designs by

    dc       the DC cardinality schedule from w* (Algorithm 1)
    rounding the m0 largest weights of w* (ties by gradient): DC with theta -> 0
    pcont    the p-continuation from w*
    greedy   forward greedy selection

and, for ``--start-budgets``, DC from the uniform design m0/m and from ``--random-starts`` random starting points
(uniform weights scaled to sum m0): how much the start matters. Values are posterior traces if the prior trace is
known (``--prior-trace``, or the results.json next to the factors), else J - tr C0. The printed and stored
``rel`` numbers are relative differences 100 (J(w) - J(w*)) / J(w*) in %. ``--noise-scale`` multiplies the noise
standard deviation of the saved factors.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("NGSRNG_QUIET", "1")

import ngsrng  # noqa: E402, F401, I001  (before NGSolve)
import numpy as np  # noqa: E402

import reddomoed as oed  # noqa: E402


def budgets(spec):
    """Budgets from items "k", "a-b" (every budget from a to b) and "a-b:s" (every s-th)."""
    out = []
    for s in spec:
        rng, _, step = s.partition(":")
        a, _, b = rng.partition("-")
        out += list(range(int(a), int(b) + 1, int(step) if step else 1)) if b else [int(a)]
    return sorted(set(out))


def setup_record(args) -> dict:
    """The results.json of the run that saved the factors (empty if there is none)."""
    res = Path(args.factors).parent / "results.json"
    return json.load(open(res)) if res.exists() else {}


def prior_trace(args, f):
    """tr C0: --prior-trace, else from the factors file (elastic.py stores it), else from the results.json next to it;
    0 (values are then J - tr C0) with a warning if none is known."""
    if args.prior_trace is not None:
        return args.prior_trace
    if "prior_trace" in f:
        return float(f["prior_trace"])
    known = setup_record(args).get("setup", {}).get("prior_trace")
    if known is None:
        warnings.warn("prior trace unknown: values are J - tr C0 and the relative differences are meaningless",
                      stacklevel=2)
        return 0.0
    return known


def load(paths, greedy=None) -> dict:
    """A sweep from compare_methods.py outputs: one .json, or .jsonl files (a header line, then one line per budget;
    several files, e.g. budget ranges run in parallel, are merged). Returns {"args", "prior_trace", "sigma", "greedy",
    "budgets": {str(k): record}}. ``greedy`` (an .npz of :func:`greedy_sequence`) fills in the greedy designs of
    budgets that have none."""
    paths = [paths] if isinstance(paths, str | Path) else list(paths)
    if len(paths) == 1 and str(paths[0]).endswith(".json"):
        return _with_greedy(json.load(open(paths[0])), greedy)
    out, seq = None, None
    for path in paths:
        lines = []
        with open(path) as fh:
            for line in fh:
                try:
                    lines.append(json.loads(line))
                except json.JSONDecodeError:  # a line cut off by an interrupted run: that budget is recomputed
                    warnings.warn(f"{path}: skipping an incomplete line", stacklevel=2)
        head = lines[0]["header"]
        if out is None:
            out = head | {"budgets": {}}
        elif abs(out["prior_trace"] - head["prior_trace"]) > 1e-12 or out["sigma"] != head["sigma"]:
            raise ValueError(f"{path}: another set-up than {paths[0]}")
        for line in lines:  # the longest greedy sequence of the header and of later "greedy" lines (resumed runs)
            g = None if "budget" in line else line.get("header", line).get("greedy")
            if g is not None and (seq is None or len(g["sensors"]) > len(seq["sensors"])):
                seq = g
        for rec in lines[1:]:
            if "budget" in rec:
                out["budgets"][str(rec["budget"])] = rec
    out["greedy"] = seq
    for k, rec in out["budgets"].items():
        if seq is not None and len(seq["sensors"]) >= int(k):
            rec.setdefault("greedy_design", seq["sensors"][: int(k)])
    out["budgets"] = dict(sorted(out["budgets"].items(), key=lambda kv: int(kv[0])))
    return _with_greedy(out, greedy)


def _with_greedy(out, greedy):
    if greedy is None or not Path(greedy).exists():
        return out
    g = np.load(greedy)
    sens, vals, trace0 = g["sensors"], g["values"], out["prior_trace"]
    out["greedy"] = {"sensors": sens.tolist(), "values": vals.tolist()}
    for k, rec in out["budgets"].items():
        k = int(k)
        if k <= sens.size and rec.get("greedy_design") is None:
            v = trace0 + float(vals[k - 1])
            rec |= {"greedy": v, "greedy_rel": 100.0 * (v - rec["relaxed"]) / rec["relaxed"],
                    "greedy_design": sens[:k].tolist()}
    return out


def greedy_sequence(J, budget, cache=None, chunk=100):
    """Forward greedy selection up to ``budget`` sensors, cached in ``cache`` (.npz: sensors in order and values).
    A shorter cached sequence is continued, and the cache is saved every ``chunk`` sensors."""
    sens, vals = np.zeros(0, dtype=np.intp), np.zeros(0)
    if cache and Path(cache).exists():
        g = np.load(cache)
        sens, vals = g["sensors"], g["values"]
    while sens.size < budget:
        g = oed.greedy(J, min(budget, sens.size + chunk), initial=sens)
        sens, vals = g.sensors, np.concatenate([vals, g.values])
        if cache:
            np.savez(str(cache) + ".tmp.npz", sensors=sens, values=vals)
            Path(str(cache) + ".tmp.npz").replace(cache)
        print(f"greedy: {sens.size} sensors", flush=True)
    return sens, vals


def budget_record(J, k, warm, trace0, greedy, args) -> dict:
    """Relaxed optimum and binary designs of every method for budget ``k`` (see the module docstring)."""
    times = {}
    t = time.time()
    rel = oed.solve_relaxed(J, k, w0=warm, screen=args.screen)
    times["relaxed"] = time.time() - t
    bound = trace0 + rel.value

    def pct(v, bound=bound):
        return None if v is None else 100.0 * (trace0 + v - bound) / bound

    c = rel.certificate
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t = time.time()
        dc = oed.dc_continuation(J, k, rel, theta=args.theta, certify_design=False)
        times["dc"] = time.time() - t
        t = time.time()
        rd = oed.dc_continuation(J, k, rel, theta=1e-9, certify_design=False)
        times["rounding"] = time.time() - t
        t = time.time()
        pc = oed.p_continuation(J, k, rel, certify_design=False)
        times["pcont"] = time.time() - t
    dset, pset = set(dc.sensors.tolist()), set() if pc.sensors is None else set(pc.sensors.tolist())
    df = set(c.dominant.tolist()) | set(c.free.tolist())
    supp = np.flatnonzero(rel.weights > 0.0)
    rec = {"relaxed": bound, "certified": bool(rel.optimal), "status": rel.solution.status,
           "dominant": int(c.dominant.size), "free": int(c.free.size),
           "support": supp.tolist(), "weights": rel.weights[supp].tolist(),
           "screen": {key: rel.solution.iterations.get(key) for key in ("screen_rounds", "working_set")},
           "dc": trace0 + dc.value, "dc_rel": pct(dc.value), "dc_steps": dc.steps,
           "dc_uncertified": dc.uncertified, "dc_outside_DF": len(dset - df), "dc_design": sorted(dset),
           "rounding": trace0 + rd.value, "rounding_rel": pct(rd.value), "rounding_design": rd.sensors.tolist(),
           "pcont": trace0 + pc.value if pc.success else None, "pcont_rel": pct(pc.value) if pc.success else None,
           "pcont_design": sorted(pset) if pc.success else None,
           "shared": len(dset & pset) / k if pc.success else None}
    if greedy is not None:
        gsens, gvals = greedy
        rec |= {"greedy": trace0 + float(gvals[k - 1]), "greedy_rel": pct(float(gvals[k - 1]))}
        if not args.out or args.out.endswith(".json"):
            rec["greedy_design"] = np.asarray(gsens[:k]).tolist()
    uniform = args.uniform or k in args.extra
    if uniform:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            t = time.time()
            uni = oed.dc_continuation(J, k, rel, theta=args.theta, start=np.full(J.n, k / J.n), screen=args.screen,
                                      certify_design=False)
            times["dc_uniform"] = time.time() - t
        rec |= {"dc_uniform": trace0 + uni.value, "dc_uniform_rel": pct(uni.value), "dc_uniform_steps": uni.steps,
                "dc_uniform_uncertified": uni.uncertified, "dc_uniform_design": uni.sensors.tolist(),
                "dc_uniform_shared": len(set(uni.sensors.tolist()) & dset) / k}
    if k in args.extra and args.random_starts:
        rng = np.random.default_rng(args.seed + k)
        vals = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for _ in range(args.random_starts):
                w0 = rng.uniform(0.0, 1.0, J.n)
                w0 = np.minimum(w0 * k / w0.sum(), 1.0)
                vals.append(pct(oed.dc_continuation(J, k, rel, theta=args.theta, start=w0, screen=args.screen,
                                                    certify_design=False).value))
        rec["dc_random_rel"] = vals
    return rec | {"times": times}, rel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("factors")
    ap.add_argument("--budgets", nargs="+", default=["1-36"])
    ap.add_argument("--noise-scale", type=float, default=1.0, help="factor on the noise standard deviation")
    ap.add_argument("--prior-trace", type=float, help="tr C0 (default: from results.json next to the factors)")
    ap.add_argument("--theta", type=float, default=0.95)
    ap.add_argument("--uniform", action="store_true", help="DC from the uniform design m0/m at every budget")
    ap.add_argument("--start-budgets", nargs="*", default=[],
                    help="budgets with DC from the uniform design and from --random-starts random ones")
    ap.add_argument("--random-starts", type=int, default=0)
    ap.add_argument("--screen", type=int, default=0,
                    help="solve the relaxed problems over working sets enlarged by this many sensors (0: all)")
    ap.add_argument("--greedy", help="cache of the greedy sequence (.npz; computed if missing or too short)")
    ap.add_argument("--no-greedy", action="store_true",
                    help="no greedy designs (compute them separately with --greedy and --budgets <max> --greedy-only, "
                         "and pass the cache to load())")
    ap.add_argument("--greedy-only", action="store_true", help="only compute the greedy sequence into --greedy")
    ap.add_argument("--warm", nargs="+", help="sweep(s) whose nearest smaller budget warm-starts the first budget")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--device", default="cpu", help="torch device of the design linear algebra (cpu, cuda)")
    ap.add_argument("--out", help=".json (rewritten after every budget) or .jsonl (one line per budget, appended)")
    ap.add_argument("--resume", action="store_true",
                    help="keep the budgets already in --out and warm-start from the nearest smaller stored one")
    args = ap.parse_args()
    f = np.load(args.factors)
    J = oed.AOptimal.from_factors(f["r"] / args.noise_scale, f["chat"], f["sensors"], device=args.device)
    trace0 = prior_trace(args, f)
    level = float(f["noise_level"]) if "noise_level" in f else setup_record(args).get("args", {}).get("noise_level")
    sigma = None if level is None else level * args.noise_scale  # noise standard deviation / root mean data variance
    ks, args.extra = budgets(args.budgets), set(budgets(args.start_budgets))
    if args.greedy_only:
        greedy_sequence(J, max(ks), args.greedy)
        return
    greedy = None if args.no_greedy else greedy_sequence(J, max(ks), args.greedy)
    lines = bool(args.out) and args.out.endswith(".jsonl")
    rows = {}
    if args.resume and args.out and Path(args.out).exists():
        with open(args.out, "rb+") as fh:  # an interrupted run may have left a cut-off last line
            fh.seek(0, 2)
            if fh.tell():
                fh.seek(-1, 2)
                if fh.read(1) != b"\n":
                    fh.write(b"\n")
        done = load([args.out])
        rows = {int(k): r for k, r in done["budgets"].items()}
        if lines and greedy is not None and (done["greedy"] is None
                                             or len(done["greedy"]["sensors"]) < len(greedy[0])):
            with open(args.out, "a") as fh:
                fh.write(json.dumps({"greedy": {"sensors": np.asarray(greedy[0]).tolist(),
                                                "values": np.asarray(greedy[1]).tolist()}}) + "\n")
        print(f"resuming after {len(rows)} budgets", flush=True)
    elif lines:
        head = {"args": vars(args) | {"extra": sorted(args.extra)}, "prior_trace": trace0, "sigma": sigma,
                "greedy": None if greedy is None else {"sensors": np.asarray(greedy[0]).tolist(),
                                                        "values": np.asarray(greedy[1]).tolist()}}
        with open(args.out, "w") as fh:
            fh.write(json.dumps({"header": head}) + "\n")
    known = dict(rows)
    for path in args.warm or []:
        known |= {int(k): r for k, r in load(path)["budgets"].items() if int(k) not in known}
    print(f"{'k':>4} {'tr C_post(w*)':>13} {'dom':>4} {'free':>4} {'DC':>9} {'round':>9} {'p-cont':>9} {'greedy':>9} "
          f"{'shared':>6}  (relative difference to the bound, %)", flush=True)
    for k in ks:
        if k in rows:
            continue
        below = [j for j in known if j < k]
        warm = None
        if below:
            last = known[max(below)]
            warm = np.zeros(J.n)
            warm[last["support"]] = last["weights"]
        t0 = time.time()
        rec, rel = budget_record(J, k, warm, trace0, greedy, args)
        rec["time"] = time.time() - t0
        rows[k] = known[k] = rec

        def show(v, missing="failed"):
            return f"{v:9.4f}" if v is not None else f"{missing:>9}"

        print(f"{k:4d} {rec['relaxed']:13.6f} {rec['dominant']:4d} {rec['free']:4d} {show(rec['dc_rel'])} "
              f"{show(rec['rounding_rel'])} {show(rec['pcont_rel'])} {show(rec.get('greedy_rel'), '-')} "
              f"{100 * rec['shared'] if rec['shared'] is not None else float('nan'):5.0f}%"
              + (f"  uniform start {rec['dc_uniform_rel']:.4f}" if "dc_uniform" in rec else "")
              + (f"  random starts {np.min(rec['dc_random_rel']):.4f}..{np.max(rec['dc_random_rel']):.4f}"
                 if "dc_random_rel" in rec else "")
              + f"  ({rec['time']:.0f}s: " + ", ".join(f"{m} {t:.0f}" for m, t in rec["times"].items()) + ")",
              flush=True)
        if lines:
            with open(args.out, "a") as fh:
                fh.write(json.dumps({"budget": k} | rec) + "\n")
        elif args.out:
            json.dump({"args": vars(args) | {"extra": sorted(args.extra)}, "prior_trace": trace0, "sigma": sigma,
                       "budgets": rows}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
