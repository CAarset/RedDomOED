"""Sensor placement for the elastic inverse source problem (see :mod:`reddomoed.elastic`): many weak candidates.

    uv run python examples/elastic.py --out results/elastic                          # all methods, default budgets
    uv run python examples/elastic.py --budgets 20 80 --methods relaxed dc greedy    # a subset

The candidates are a line just below the surface (spacing 0.005) and 25 boreholes (spacing 0.02): 2406 sensors, each
observing both displacement components at its location at one frequency (4 real observations). The noise is
uncorrelated, with variance ``--noise-level`` times the mean prior variance of the data, so that single sensors are weak
and good designs need many of them.

For every budget: the relaxed optimum with its classification (Theorem 3), the DC cardinality schedule
(:func:`reddomoed.dc_continuation`), the p-continuation, greedy and the best of ``--random-trials`` random designs.
The observation matrix is cached in ``<out>/observation_matrix.npy``, the objective's factors in
``<out>/factors.npz``; results go to ``<out>/results.json`` and the designs to ``<out>/designs.npz``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("NGSRNG_QUIET", "1")

import ngsrng  # noqa: E402, I001  (before NGSolve)
import numpy as np  # noqa: E402

import reddomoed as oed  # noqa: E402
from reddomoed import elastic as el  # noqa: E402
from reddomoed import helmholtz as hz  # noqa: E402

METHODS = ("relaxed", "dc", "pcont", "greedy", "random")


def setup(args, out: Path):
    """Model, candidate sensors, observations and the objective (the observation matrix cached in ``out``)."""
    geometry = el.Geometry()
    mesh = geometry.mesh()
    sensors = geometry.sensors(surface_spacing=args.surface_spacing, boreholes=args.boreholes,
                               borehole_spacing=args.borehole_spacing)
    model = el.ElasticSource(geometry, mesh, order=args.order, frequencies=tuple(args.frequencies))
    cache, key = out / "observation_matrix.npy", out / "observation_matrix.key"
    spec = repr((geometry, args.order, tuple(args.frequencies), args.kernel, args.radius, sensors.round(12).tolist()))
    if cache.exists() and key.exists() and key.read_text() == spec:
        g = np.load(cache)
    else:
        g = model.observation_matrix(sensors, radius=args.radius, kernel=args.kernel)
        np.save(cache, g)
        key.write_text(spec)
    prior = hz.prior(model.parameter_space, seed=0)
    obs = ngsrng.LinearObservations(prior, g, noise=1.0, rank=args.rank, power_iterations=args.power_iterations)
    sigma2 = args.noise_level * float(obs.data_variance().mean())
    objective = oed.AOptimal(obs, model.sensor_of_row(len(sensors)), noise_scale=sigma2, rtol=args.rtol)
    return geometry, mesh, sensors, model, g, prior, obs, objective, sigma2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--frequencies", type=float, nargs="+", default=[2.0])
    ap.add_argument("--surface-spacing", type=float, default=0.005)
    ap.add_argument("--boreholes", type=int, default=25)
    ap.add_argument("--borehole-spacing", type=float, default=0.02)
    ap.add_argument("--kernel", default="point", choices=["point", "ball", "gaussian"], help="sensor model")
    ap.add_argument("--radius", type=float, default=0.01, help="radius of local averages (ball, gaussian)")
    ap.add_argument("--noise-level", type=float, default=1.0, help="noise variance / mean prior data variance")
    ap.add_argument("--rank", type=int, default=800)
    ap.add_argument("--power-iterations", type=int, default=2)
    ap.add_argument("--rtol", type=float, default=1e-10)
    ap.add_argument("--budgets", type=int, nargs="+", default=[10, 20, 40, 80, 160, 320])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--theta", type=float, default=0.95, help="DC schedule factor")
    ap.add_argument("--random-trials", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/elastic")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    _, _, sensors, model, g, _, _, J, sigma2 = setup(args, out)
    trace0 = J.prior_trace()
    log = {"args": vars(args),
           "setup": {"sensors": len(sensors), "observations": int(g.shape[0]), "parameter_ndof": g.shape[1],
                     "state_ndof": model.state_space.ndof, "rank": J.rank, "sigma2": sigma2, "prior_trace": trace0,
                     "all_sensors": trace0 + J.value(np.ones(J.n)), "time": time.time() - t},
           "budgets": {}}
    print(json.dumps(log["setup"]), flush=True)
    np.save(out / "sensors.npy", sensors)
    np.savez(out / "factors.npz", **J.factors())
    designs = {}
    greedy = oed.greedy(J, max(args.budgets)) if "greedy" in args.methods else None
    warm = None
    for k in sorted(args.budgets):
        rec = {}
        t0 = time.time()
        rel = oed.solve_relaxed(J, k, w0=warm)
        warm = rel.weights
        c = rel.certificate
        rec["relaxed"] = {"value": trace0 + rel.value, "certified": bool(rel.optimal), "dominant": int(c.dominant.size),
                          "free": int(c.free.size), "redundant": int(c.redundant.size),
                          "support": int(np.count_nonzero(rel.weights)), "time": time.time() - t0,
                          "status": rel.solution.status}
        designs[f"relaxed_{k}"] = rel.weights
        runs = {"dc": lambda k=k, rel=rel: oed.dc_continuation(J, k, rel, theta=args.theta),
                "pcont": lambda k=k, rel=rel: oed.p_continuation(J, k, rel)}
        for name in ("dc", "pcont"):
            if name not in args.methods:
                continue
            t0 = time.time()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                d = runs[name]()
            rec[name] = {"value": None if d.sensors is None else trace0 + d.value, "success": bool(d.success),
                         "certified": bool(d.certified), "steps": d.steps, "time": time.time() - t0,
                         "warnings": [str(w.message) for w in caught]}
            if d.sensors is not None:
                designs[f"{name}_{k}"] = d.sensors
        if greedy is not None:
            rec["greedy"] = {"value": trace0 + greedy.values[k - 1]}
            designs[f"greedy_{k}"] = np.asarray(greedy.sensors[:k])
        if "random" in args.methods:
            t0 = time.time()
            rnd = oed.random_search(J, k, trials=args.random_trials, seed=args.seed)
            rec["random"] = {"best": trace0 + rnd.value, "worst": trace0 + float(rnd.values.max()),
                             "median": trace0 + float(np.median(rnd.values)), "time": time.time() - t0}
        log["budgets"][k] = rec
        line = "  ".join(f"{m} {rec[m]['value']:.5g}" for m in ("relaxed", "dc", "pcont", "greedy")
                         if m in rec and rec[m].get("value") is not None)
        print(f"k={k:4d}  {line}  ({c.dominant.size} dom, {c.free.size} free, support {rec['relaxed']['support']})",
              flush=True)
        json.dump(log, open(out / "results.json", "w"), indent=1)
        np.savez(out / "designs.npz", **designs)


if __name__ == "__main__":
    main()
