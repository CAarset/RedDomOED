"""Binary designs by every method, from saved factors (``AOptimal.factors()``, e.g. ``--save-factors`` of
helmholtz_paper.py or the factors.npz of elastic.py).

    uv run python examples/compare_methods.py results/paper/factors.npz --budgets 1-36 --out results/paper/methods.json

For every budget: the relaxed bound with its classification, the DC cardinality schedule, the p-continuation and
greedy; values are J = tr C_post - tr C0 (add the prior trace for posterior traces). ``--noise-factor`` multiplies the
noise variance of the saved objective.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings

os.environ.setdefault("NGSRNG_QUIET", "1")

import ngsrng  # noqa: E402, F401, I001  (before NGSolve)
import numpy as np  # noqa: E402

import reddomoed as oed  # noqa: E402


def budgets(spec):
    out = []
    for s in spec:
        a, _, b = s.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("factors")
    ap.add_argument("--budgets", nargs="+", default=["1-36"])
    ap.add_argument("--noise-factor", type=float, default=1.0)
    ap.add_argument("--theta", type=float, default=0.95)
    ap.add_argument("--out")
    args = ap.parse_args()
    f = np.load(args.factors)
    J = oed.AOptimal.from_factors(f["r"] / np.sqrt(args.noise_factor), f["chat"], f["sensors"], device="cpu")
    ks = budgets(args.budgets)
    greedy = oed.greedy(J, max(ks))
    rows, warm = {}, None
    print(f"{'k':>4} {'relaxed':>11} {'dom':>4} {'free':>4} {'DC':>9} {'p-cont':>9} {'greedy':>9}  (excess over the "
          "bound, % of the relaxed reduction)")
    for k in ks:
        t0 = time.time()
        rel = oed.solve_relaxed(J, k, w0=warm)
        warm = rel.weights
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dc = oed.dc_continuation(J, k, rel, theta=args.theta)
            pc = oed.p_continuation(J, k, rel)
        c = rel.certificate
        rec = {"relaxed": rel.value, "certified": bool(rel.optimal), "dominant": int(c.dominant.size),
               "free": int(c.free.size), "dc": dc.value, "dc_steps": dc.steps, "dc_design": dc.sensors.tolist(),
               "pcont": pc.value if pc.success else None,
               "pcont_design": None if pc.sensors is None else pc.sensors.tolist(),
               "greedy": float(greedy.values[k - 1]), "greedy_design": greedy.sensors[:k].tolist(),
               "time": time.time() - t0}
        rows[k] = rec

        def excess(v, bound=rel.value):
            return f"{100 * (v - bound) / -bound:8.3f}%" if v is not None else f"{'failed':>9}"

        print(f"{k:4d} {rel.value:11.6f} {c.dominant.size:4d} {c.free.size:4d} {excess(rec['dc'])} "
              f"{excess(rec['pcont'])} {excess(rec['greedy'])}", flush=True)
        if args.out:
            json.dump({"args": vars(args), "budgets": rows}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
