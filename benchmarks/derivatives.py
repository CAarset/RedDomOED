"""Speed and accuracy of the gradient and Hessian-vector product formulas.

Formulas (see ``reddomoed.objective``):

  gradient  paper     -|S L_w^-1 r_i|^2 summed per sensor (Theorem 8)                    O(m l r)
            gram      -<P_k, G> from the precomputed sensor Grams P_k = R_k R_k^T          O(n l^2 + l^3)
            autograd  reverse mode through the paper's value
            naive     dense, full parameter space, explicit inverse (DenseAOptimal)      O(N^3 + N^2 m)
  H v       paper     2 sum_i z_i^T N y_i (Theorem 17)                                     O(m l (l + 3r))
            sandwich  2 <P_k, L_w^-1 V G> with V = R D_v R^T                              O(m l^2)
            gram      the same from the sensor Grams                                      O(n l^2 + l^3)
            autograd  forward over reverse mode through the paper's value
            naive     dense, full parameter space                                         O(N^3 + N^2 m)

(n sensors, m observations, l the rank, r the rank of C_hat, N the parameters.) Gradients are timed at fresh
designs, so they include the factorisation of L_w (or the dense inverse); Hessian-vector products twice per design:
the first pays for the factorisation ("ms new w"), the second reuses it, as in a Newton-CG iteration ("ms"). Medians
over ``--repeat`` designs.
Accuracy: relative 2-norm error against 50-digit arithmetic (mpmath) for small problems, otherwise against the dense
formulas (or the paper's when there is no dense problem); "ref" says which.

    uv run python benchmarks/derivatives.py --out derivatives.json                       # synthetic, default grid
    uv run python benchmarks/derivatives.py --device cuda --params 4000 --sensors 300 3000 --out derivatives.json
    uv run python benchmarks/derivatives.py --helmholtz 0.05 --out derivatives.json      # the Helmholtz problem
    uv run python benchmarks/derivatives.py --factors results/paper/factors.npz --out derivatives.json
    uv run python benchmarks/derivatives.py --table --out derivatives.json

Each problem runs in a fresh process; records are appended to the JSON file. ``--device cuda`` is an NVIDIA GPU, or
an AMD GPU with PyTorch's ROCm build.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

os.environ.setdefault("NGSRNG_QUIET", "1")

GRADIENTS = ("paper", "gram", "autograd", "naive")
HESSPS = ("paper", "sandwich", "gram", "autograd", "naive")


def build(cfg):
    """(dense reference or None, low-rank objective without and with the sensor Grams, Gram set-up seconds)."""
    import numpy as np

    import reddomoed as oed

    dev = cfg["device"]
    if cfg["source"] == "synthetic":
        dense = oed.DenseAOptimal.synthetic(cfg["params"], cfg["sensors"], cfg["per_sensor"], decay=cfg["decay"],
                                            seed=cfg["seed"], device=dev)
        factor = dense.low_rank(rtol=cfg["rtol"], gram=False)
    elif cfg["source"] == "helmholtz":
        import ngsrng

        from reddomoed import helmholtz as hz

        geo = hz.Geometry()
        mesh = geo.mesh(maxh=cfg["maxh"], refine_source=1)
        sensors = hz.ring_sensors(mesh, cfg["sensors"], *geo.sensor_radii)
        model = hz.HelmholtzSource(mesh, order=cfg["order"])
        prior = hz.prior(model.parameter_space, seed=0)
        obs = ngsrng.LinearObservations(prior, model.observation_matrix(sensors), noise=1.0)  # exact
        rows = model.sensor_of_row(len(sensors))
        noise = 1e-4 * float(obs.data_variance().mean())
        factor = oed.AOptimal(obs, rows, noise_scale=noise, rtol=cfg["rtol"], gram=False, device=dev)
        dense = (oed.DenseAOptimal.from_observations(obs, rows, noise_scale=noise, device=dev)
                 if model.parameter_space.ndof <= cfg["max_naive"] else None)
    else:
        f = np.load(cfg["source"])
        dense = None
        factor = oed.AOptimal.from_factors(f["r"], f["chat"], f["sensors"], device=dev, gram=False)
    sync(dev)
    t = time.perf_counter()
    gram = oed.AOptimal.from_factors(**factor.factors(), device=dev, gram=True)
    sync(dev)
    return dense, factor, gram, time.perf_counter() - t


def sync(device):
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def run_one(cfg):
    import ngsrng  # noqa: F401, I001  (torch before NGSolve)
    import numpy as np
    import torch

    t0 = time.perf_counter()
    dense, factor, gram, gram_setup = build(cfg)
    setup = time.perf_counter() - t0
    dev = cfg["device"]
    n = factor.n
    rng = np.random.default_rng(cfg["seed"] + 1)
    k = max(1, n // 10)

    def design():
        w = np.zeros(n)
        on = rng.choice(n, size=max(k, min(n, 3 * k)), replace=False)
        w[on] = rng.uniform(0.05, 1.0, on.size)
        return w

    designs = [design() for _ in range(cfg["repeat"] + 1)]
    dirs = [rng.standard_normal(n) for _ in range(cfg["repeat"] + 1)]
    small = dense is not None and dense.params <= cfg["mp_max"]
    naive_ok = dense is not None and dense.params <= cfg["max_naive"]
    rec = {"config": cfg, "sizes": {"sensors": n, "observations": int(factor._r.shape[1]), "rank": factor.rank,
                                    "params": None if dense is None else dense.params,
                                    "gram_mb": gram._gram.numel() * 8 / 1e6},
           "times": {"setup": setup, "gram_setup": gram_setup}, "gradient": {}, "hessp": {}}

    def target(name, kind):
        if name == "naive":
            return None if not naive_ok else (dense.gradient if kind == "g" else dense.hessp)
        obj = gram if name == "gram" else factor
        return (lambda w: obj.gradient(w, name)) if kind == "g" else (lambda w, v: obj.hessp(w, v, name))

    # references at the first design / direction
    w0, v0 = designs[0], dirs[0]
    if small:
        _, g_ref, h_ref = dense.exact(w0, v0)
        ref = "mpmath"
    elif naive_ok:
        g_ref, h_ref, ref = dense.gradient(w0), dense.hessp(w0, v0), "naive"
    else:
        g_ref, h_ref, ref = factor.gradient(w0, "paper"), factor.hessp(w0, v0, "paper"), "paper"
    rec["reference"] = ref

    def err(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    for name in GRADIENTS:
        fn = target(name, "g")
        if fn is None:
            continue
        out = fn(w0)  # warm-up, and the accuracy sample
        times = []
        for w in designs[1:]:
            sync(dev)
            t = time.perf_counter()
            fn(w)
            sync(dev)
            times.append(time.perf_counter() - t)
        rec["gradient"][name] = {"time": float(np.median(times)), "error": err(out, g_ref)}
    for name in HESSPS:
        fn = target(name, "h")
        if fn is None:
            continue
        out = fn(w0, v0)  # warm-up, and the accuracy sample
        first, again = [], []
        for w, v in zip(designs[1:], dirs[1:], strict=True):
            for times in (first, again):  # the first product at a new design pays for the factorisation
                sync(dev)
                t = time.perf_counter()
                fn(w, v)
                sync(dev)
                times.append(time.perf_counter() - t)
        rec["hessp"][name] = {"time": float(np.median(again)), "time_new_w": float(np.median(first)),
                              "error": err(out, h_ref)}
    gpu = str(dev).startswith("cuda")
    rec["hardware"] = {"cpu": platform.processor() or platform.machine(), "cpus": os.cpu_count(),
                       "torch_threads": torch.get_num_threads(), "torch": torch.__version__,
                       "cuda": torch.version.cuda, "hip": getattr(torch.version, "hip", None),
                       "gpu": torch.cuda.get_device_name(0) if gpu else None}
    return rec


def table(path):
    recs = json.load(open(path))
    print(f"{'device':6} {'problem':>22} {'l':>4} {'what':8} {'formula':9} {'ms':>9} {'ms new w':>9} {'error':>8}  ref")
    for r in recs:
        c = r["config"]
        if "error" in r:
            print(f"{c['device']:6} ERROR {r['error'][-200:]}")
            continue
        s = r["sizes"]
        if c["source"] == "synthetic":
            name = f"N{s['params']} n{s['sensors']} m{s['observations']}"
        elif c["source"] == "helmholtz":
            name = f"helm {c['maxh']} N{s['params']} n{s['sensors']}"
        else:
            name = os.path.basename(c["source"])
        for what in ("gradient", "hessp"):
            for f, v in r[what].items():
                new = f"{1e3 * v['time_new_w']:9.2f}" if "time_new_w" in v else f"{'':9}"
                print(f"{c['device']:6} {name[:22]:>22} {s['rank']:4d} {what:8} {f:9} {1e3 * v['time']:9.2f} {new} "
                      f"{v['error']:8.1e}  {r['reference']}")
        print(f"{'':6} {'':>22} {'':4} {'set-up':8} gram: {r['times']['gram_setup']:.2f} s, {s['gram_mb']:.0f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", nargs="+", default=["cpu"])
    ap.add_argument("--params", type=int, nargs="+", default=[1500], help="synthetic: parameters N")
    ap.add_argument("--sensors", type=int, nargs="+", default=[50, 300], help="sensors (synthetic, or Helmholtz rings)")
    ap.add_argument("--per-sensor", type=int, default=14)
    ap.add_argument("--decay", type=float, default=12.0, help="synthetic: singular values of B ~ exp(-j / decay)")
    ap.add_argument("--rtol", type=float, default=1e-12, help="drop factorisation directions below rtol * largest")
    ap.add_argument("--helmholtz", type=float, nargs="*", default=None, metavar="MAXH",
                    help="the Helmholtz problem at these mesh sizes instead of synthetic problems")
    ap.add_argument("--order", type=int, default=1)
    ap.add_argument("--factors", nargs="+", default=[], help="saved factors (.npz): low-rank formulas only")
    ap.add_argument("--max-naive", type=int, default=4000, help="largest parameter dimension for the dense formulas")
    ap.add_argument("--mp-max", type=int, default=80, help="largest parameter dimension for the mpmath reference")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--out", default="derivatives.json")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.table:
        return table(args.out)
    if args.worker:
        print(json.dumps(run_one(json.loads(args.worker))))
        return
    base = {"rtol": args.rtol, "repeat": args.repeat, "seed": args.seed, "max_naive": args.max_naive,
            "mp_max": args.mp_max}
    if args.factors:
        problems = [{"source": os.path.abspath(f)} for f in args.factors]
    elif args.helmholtz is not None:
        problems = [{"source": "helmholtz", "maxh": h, "order": args.order, "sensors": s}
                    for h in (args.helmholtz or [0.05]) for s in args.sensors]
    else:
        problems = [{"source": "synthetic", "params": p, "sensors": s, "per_sensor": args.per_sensor,
                     "decay": args.decay} for p in args.params for s in args.sensors]
    records = json.load(open(args.out)) if os.path.exists(args.out) else []
    for device in args.device:
        for prob in problems:
            cfg = base | prob | {"device": device}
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
