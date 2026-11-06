"""Benchmark of the design solvers (relaxed problem and p-continuation) on synthetic problems of growing size.

The objective is built from random low-rank factors (``AOptimal.from_factors``): R with decaying row scales (the
singular values of the whitened prior-to-data map), C_hat with a decaying spectrum, and several observations per
sensor. This isolates the design layer from the PDE set-up and scales to many sensors. Each configuration runs in
a fresh process; results are appended to a JSON file.

    uv run python benchmarks/solvers.py --device cuda --sensors 300 3000 30000 --rank 300 1000 \
        --methods newton ipopt ipopt-lbfgs --out solvers.json
    uv run python benchmarks/solvers.py --table --out solvers.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("NGSRNG_QUIET", "1")

METHODS = {"newton": ("newton", {}), "ipopt": ("ipopt", {}), "ipopt-lbfgs": ("ipopt", {"hessian": "limited-memory"})}


def synthetic(n_sensors, per_sensor, rank, seed=0, noise=1e-3):
    import numpy as np

    rng = np.random.default_rng(seed)
    m = n_sensors * per_sensor
    scales = 1.0 / (1.0 + np.arange(rank)) ** 1.5  # decaying data-informed spectrum
    r = scales[:, None] * rng.standard_normal((rank, m)) / np.sqrt(noise)
    q, _ = np.linalg.qr(rng.standard_normal((rank, rank)))
    chat = (q * (1.0 / (1.0 + np.arange(rank)) ** 2)) @ q.T
    return r, chat, np.tile(np.arange(n_sensors), per_sensor)


def run_one(cfg):
    import ngsrng  # noqa: F401, I001  (torch before anything NGSolve)
    import torch

    import reddomoed as oed

    cuda = cfg["device"].startswith("cuda")

    def sync():
        if cuda:
            torch.cuda.synchronize()

    r, chat, rows = synthetic(cfg["sensors"], cfg["per_sensor"], cfg["rank"], cfg["seed"])
    obj = oed.AOptimal.from_factors(r, chat, rows, device=cfg["device"])
    method, options = METHODS[cfg["method"]]
    k = min(cfg["budget"], obj.n - 1)
    rec = {"config": cfg, "times": {}}
    sync()
    t = time.perf_counter()
    rel = oed.solve_relaxed(obj, k, method=method, **options)
    sync()
    rec["times"]["relaxed"] = time.perf_counter() - t
    c = rel.certificate
    rec["relaxed"] = {"value": rel.value, "certified": bool(rel.optimal), "spread": c.spread,
                      "dominant": int(c.dominant.size), "free": int(c.free.size),
                      "iterations": rel.solution.iterations, "oracle_calls": rel.solution.counts,
                      "status": rel.solution.status}
    if cfg["continuation"]:
        t = time.perf_counter()
        des = oed.p_continuation(obj, k, rel, method=method, **options)
        sync()
        rec["times"]["p_continuation"] = time.perf_counter() - t
        rec["binary"] = {"value": des.value, "gap": des.gap, "success": bool(des.success), "passes": des.passes}
    rec["hardware"] = {"cpus": os.cpu_count(), "gpu": torch.cuda.get_device_name(0) if cuda else None,
                       "torch": torch.__version__}
    return rec


def table(path):
    recs = json.load(open(path))
    print(f"{'device':8} {'method':12} {'sensors':>7} {'rank':>5} {'k':>4} {'relaxed s':>10} {'certified':>9} "
          f"{'grads':>6} {'hess':>5} {'contin. s':>10} {'gap':>9}")
    for r in recs:
        c = r["config"]
        if "error" in r:
            print(f"{c['device']:8} {c['method']:12} {c['sensors']:7d} {c['rank']:5d}  ERROR {r['error'][-120:]!r}")
            continue
        rel, t = r["relaxed"], r["times"]
        print(f"{c['device']:8} {c['method']:12} {c['sensors']:7d} {c['rank']:5d} {c['budget']:4d} "
              f"{t['relaxed']:10.3f} {str(rel['certified']):>9} {rel['oracle_calls'].get('gradients', -1):6d} "
              f"{rel['oracle_calls'].get('hessians', -1):5d} {t.get('p_continuation', float('nan')):10.3f} "
              f"{r.get('binary', {}).get('gap', float('nan')):9.2e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", nargs="+", default=["cpu"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--sensors", type=int, nargs="+", default=[300, 3000])
    ap.add_argument("--per-sensor", type=int, default=14, help="observations per sensor")
    ap.add_argument("--rank", type=int, nargs="+", default=[300])
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--no-continuation", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per configuration")
    ap.add_argument("--out", default="solvers.json")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.table:
        return table(args.out)
    if args.worker:
        print(json.dumps(run_one(json.loads(args.worker))))
        return
    records = json.load(open(args.out)) if os.path.exists(args.out) else []
    for device, sensors, rank, method in itertools.product(args.device, args.sensors, args.rank, args.methods):
        cfg = {"device": device, "sensors": sensors, "per_sensor": args.per_sensor, "rank": rank, "method": method,
               "budget": args.budget, "continuation": not args.no_continuation, "seed": args.seed}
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
