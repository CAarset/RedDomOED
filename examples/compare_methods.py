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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("factors")
    ap.add_argument("--budgets", nargs="+", default=["1-36"])
    ap.add_argument("--noise-scale", type=float, default=1.0, help="factor on the noise standard deviation")
    ap.add_argument("--prior-trace", type=float, help="tr C0 (default: from results.json next to the factors)")
    ap.add_argument("--theta", type=float, default=0.95)
    ap.add_argument("--start-budgets", nargs="*", default=[], help="budgets with DC from other starting points")
    ap.add_argument("--random-starts", type=int, default=0)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out")
    ap.add_argument("--resume", action="store_true",
                    help="keep the budgets already in --out and warm-start from the last stored relaxed optimum")
    args = ap.parse_args()
    f = np.load(args.factors)
    J = oed.AOptimal.from_factors(f["r"] / args.noise_scale, f["chat"], f["sensors"], device="cpu")
    trace0 = prior_trace(args, f)
    level = float(f["noise_level"]) if "noise_level" in f else setup_record(args).get("args", {}).get("noise_level")
    sigma = None if level is None else level * args.noise_scale  # noise standard deviation / root mean data variance
    ks, extra = budgets(args.budgets), set(budgets(args.start_budgets))
    greedy = oed.greedy(J, max(ks))
    rows, warm = {}, None
    if args.resume and args.out and Path(args.out).exists():
        done = json.load(open(args.out))
        rows = {int(k): r for k, r in done["budgets"].items()}
        if rows:
            last = rows[max(rows)]
            warm = np.zeros(J.n)
            warm[last["support"]] = last["weights"]
        print(f"resuming after {len(rows)} budgets", flush=True)
    print(f"{'k':>4} {'tr C_post(w*)':>13} {'dom':>4} {'free':>4} {'DC':>9} {'round':>9} {'p-cont':>9} {'greedy':>9} "
          f"{'shared':>6}  (relative difference to the bound, %)", flush=True)
    for k in ks:
        if k in rows:
            continue
        t0 = time.time()
        rel = oed.solve_relaxed(J, k, w0=warm)
        warm = rel.weights
        bound = trace0 + rel.value

        def pct(v, bound=bound):
            return None if v is None else 100.0 * (trace0 + v - bound) / bound

        c = rel.certificate
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dc = oed.dc_continuation(J, k, rel, theta=args.theta)
            rd = oed.dc_continuation(J, k, rel, theta=1e-9)
            pc = oed.p_continuation(J, k, rel)
        dset, pset = set(dc.sensors.tolist()), set() if pc.sensors is None else set(pc.sensors.tolist())
        df = set(c.dominant.tolist()) | set(c.free.tolist())
        supp = np.flatnonzero(rel.weights > 0.0)
        rec = {"relaxed": bound, "certified": bool(rel.optimal), "status": rel.solution.status,
               "dominant": int(c.dominant.size), "free": int(c.free.size),
               "support": supp.tolist(), "weights": rel.weights[supp].tolist(),
               "dc": trace0 + dc.value, "dc_rel": pct(dc.value), "dc_steps": dc.steps,
               "dc_uncertified": dc.uncertified, "dc_outside_DF": len(dset - df), "dc_design": sorted(dset),
               "rounding": trace0 + rd.value, "rounding_rel": pct(rd.value), "rounding_design": rd.sensors.tolist(),
               "pcont": trace0 + pc.value if pc.success else None, "pcont_rel": pct(pc.value) if pc.success else None,
               "pcont_design": sorted(pset) if pc.success else None,
               "greedy": trace0 + float(greedy.values[k - 1]), "greedy_rel": pct(float(greedy.values[k - 1])),
               "greedy_design": greedy.sensors[:k].tolist(), "shared": len(dset & pset) / k if pc.success else None}
        if k in extra:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                uni = oed.dc_continuation(J, k, rel, theta=args.theta, start=np.full(J.n, k / J.n))
                rec |= {"dc_uniform": trace0 + uni.value, "dc_uniform_rel": pct(uni.value),
                        "dc_uniform_steps": uni.steps, "dc_uniform_design": uni.sensors.tolist(),
                        "dc_uniform_shared": len(set(uni.sensors.tolist()) & dset) / k}
                rng = np.random.default_rng(args.seed + k)
                vals = []
                for _ in range(args.random_starts):
                    w0 = rng.uniform(0.0, 1.0, J.n)
                    w0 = np.minimum(w0 * k / w0.sum(), 1.0)
                    vals.append(pct(oed.dc_continuation(J, k, rel, theta=args.theta, start=w0).value))
                if vals:
                    rec["dc_random_rel"] = vals
        rec["time"] = time.time() - t0
        rows[k] = rec

        def show(v):
            return f"{v:9.4f}" if v is not None else f"{'failed':>9}"

        print(f"{k:4d} {bound:13.6f} {c.dominant.size:4d} {c.free.size:4d} {show(rec['dc_rel'])} "
              f"{show(rec['rounding_rel'])} {show(rec['pcont_rel'])} {show(rec['greedy_rel'])} "
              f"{100 * rec['shared'] if rec['shared'] is not None else float('nan'):5.0f}%"
              + (f"  uniform start {rec['dc_uniform_rel']:.4f}" if "dc_uniform" in rec else "")
              + (f"  random starts {np.min(rec['dc_random_rel']):.4f}..{np.max(rec['dc_random_rel']):.4f}"
                 if "dc_random_rel" in rec else ""), flush=True)
        if args.out:
            json.dump({"args": vars(args), "prior_trace": trace0, "sigma": sigma, "budgets": rows}, open(args.out, "w"),
                      indent=1)


if __name__ == "__main__":
    main()
