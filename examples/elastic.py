"""Sensor placement for the elastic inverse source problem (see :mod:`reddomoed.elastic`): many candidates, each
observing at several frequencies.

    uv run python examples/elastic.py --out results/elastic                          # all methods, default budgets
    uv run python examples/elastic.py --budgets 20 80 --methods relaxed dc greedy    # a subset
    uv run python examples/elastic.py --noise-level 1 --out results/elastic_1 --cache results/elastic

The candidates are a line just below the surface (spacing 0.005) and 25 boreholes (spacing 0.02): 2406 sensors, each
observing both displacement components at its location, real and imaginary parts, at every frequency (by default
f = 1, ..., 10, angular frequencies 2 pi f: 40 real observations per sensor). The waves are discretised with
elements of order 4 (``--order``), the source with order 2 (``--parameter-order``): on the default mesh, the sensor data
of a smooth source agree with those of a mesh refined by 0.6 to 0.05% at f = 6 and 0.2% at f = 10. The noise is white
(independent, identically distributed Gaussian) with standard deviation sigma = ``--noise-level`` times the root mean
prior variance of the data.

The observation matrix G is computed one frequency at a time and cached (``--cache``, default ``--out``) as memory
maps with its Gram matrices; the objective's factors are exact, from the generalised eigenproblem of G^T G and the
prior precision (:class:`reddomoed.GramObservations`), truncated at lam / sigma^2 <= ``--tol``. Checks (in
``results.json``): adjoint rows against forward solves, and the low-rank traces against the dense full-rank posterior.

For every budget: the relaxed optimum with its classification (Theorem 3), the DC cardinality schedule
(:func:`reddomoed.dc_continuation`), the p-continuation, greedy and the best of ``--random-trials`` random designs.
The objective's factors go to ``<out>/factors.npz``, results to ``<out>/results.json`` and the designs to
``<out>/designs.npz``.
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
import scipy.linalg as sl  # noqa: E402

import reddomoed as oed  # noqa: E402
from reddomoed import elastic as el  # noqa: E402
from reddomoed import helmholtz as hz  # noqa: E402
from reddomoed.gram import dense_precision  # noqa: E402

METHODS = ("relaxed", "dc", "pcont", "greedy", "random")


def observation_blocks(model, geometry, sensors, args, out: Path):
    """G one frequency at a time (rows [Re u_x; Re u_y; Im u_x; Im u_y] at the sensors), with its Gram matrix G^T G:
    cached in ``args.cache`` (default ``out``; observation_matrix_<f>.npy, gram_<f>.npy, checked against a key of the
    model and sensors) and returned as memory maps, so that G is never in memory as a whole."""
    out = Path(args.cache) if getattr(args, "cache", None) else out
    out.mkdir(parents=True, exist_ok=True)
    blocks, grams = [], []
    for f in model.frequencies:
        cache, gcache, key = (out / f"observation_matrix_{f:g}.npy", out / f"gram_{f:g}.npy",
                              out / f"observation_matrix_{f:g}.key")
        spec = repr((el.MODEL_VERSION, geometry, tuple(args.maxh), args.source_maxh, args.order,
                     getattr(args, "parameter_order", None), f, args.kernel, args.radius, sensors.round(12).tolist()))
        if not (cache.exists() and gcache.exists() and key.exists() and key.read_text() == spec):
            t = time.time()
            g = model.observation_matrix(sensors, radius=args.radius, kernel=args.kernel, frequencies=f)
            np.save(cache, g)
            np.save(gcache, g.T @ g)
            key.write_text(spec)
            print(f"observation matrix at frequency {f:g}: {g.shape} in {time.time() - t:.0f}s", flush=True)
            del g
        blocks.append(np.load(cache, mmap_mode="r"))
        grams.append(np.load(gcache))
    return blocks, grams


def setup(args, out: Path):
    """Model, candidate sensors, observations (exact factorisation through G^T G) and the objective."""
    geometry = el.Geometry()
    mesh = geometry.mesh(maxh=tuple(args.maxh), source_maxh=args.source_maxh)
    sensors = geometry.sensors(surface_spacing=args.surface_spacing, boreholes=args.boreholes,
                               borehole_spacing=args.borehole_spacing)
    model = el.ElasticSource(geometry, mesh, order=args.order, frequencies=tuple(args.frequencies),
                             parameter_order=getattr(args, "parameter_order", None))
    prior = hz.prior(model.parameter_space, seed=0)
    if len(prior.space.free) != model.parameter_space.ndof:
        raise ValueError("expected a parameter space without fixed dofs")
    blocks, grams = observation_blocks(model, geometry, sensors, args, out)
    gram = sum(grams)
    precision = dense_precision(prior)
    rows = sum(b.shape[0] for b in blocks)
    data_variance = float(np.trace(sl.cho_solve(sl.cho_factor(precision), gram))) / rows  # mean prior data variance
    sigma2 = args.noise_level**2 * data_variance
    obs = oed.GramObservations(prior, blocks, noise=sigma2, tol=args.tol, gram=gram, precision=precision)
    objective = oed.AOptimal(obs, model.sensor_of_row(len(sensors)))
    return geometry, mesh, sensors, model, obs, prior, objective, sigma2


def apply(obs, s) -> np.ndarray:
    """G s (all rows) from the blocks."""
    return np.concatenate([b @ s for b in obs.blocks])


def adjoint_check(model, obs, sensors, prior, samples: int = 2) -> float:
    """Largest relative difference between G s (rows from adjoint solves) and the forward states of prior samples s
    sampled at the sensors, ordered as the rows: per frequency [Re u_x; Re u_y; Im u_x; Im u_y]."""
    err = 0.0
    for _ in range(samples):
        s = prior.sample().vec.FV().NumPy().copy()
        for f, b in zip(model.frequencies, obs.blocks, strict=True):
            u = model.state(s, f)
            vals = np.array([u(model.mesh(*p)) for p in sensors])  # (points, 2), complex
            direct = np.concatenate([vals[:, 0].real, vals[:, 1].real, vals[:, 0].imag, vals[:, 1].imag])
            err = max(err, float(np.linalg.norm(b @ s - direct) / np.linalg.norm(direct)))
    return err


class FullRank:
    """The Gaussian posterior with the full observation matrix, dense in the parameter dofs: the prior precision,
    the rows of G of a design (all sensors: from the Gram matrix) and white noise of variance ``obs.noise``. For
    inversions and checks of the low-rank objective; the L2 trace is tr(C_post M)."""

    def __init__(self, obs, space, sensor_of_row):
        import ngsolve as ngs
        import scipy.sparse as sp

        u, v = space.TnT()
        rows, cols, vals = ngs.BilinearForm(u * v * ngs.dx).Assemble().mat.COO()
        n = space.ndof
        self.mass = sp.csr_matrix((np.asarray(vals), (np.asarray(rows), np.asarray(cols))), shape=(n, n)).toarray()
        self.obs, self.sensor_of_row = obs, np.asarray(sensor_of_row)

    def _system(self, sensors, data=None):
        """Cholesky factor of P + G_S^T G_S / sigma2 and G_S^T d_S / sigma2 (d: all rows) for the design S."""
        obs = self.obs
        if sensors is None:
            gtg = obs.gram
            rhs = None if data is None else sum(b.T @ d for b, d in zip(obs.blocks, self._split(data), strict=True))
        else:
            rows = np.flatnonzero(np.isin(self.sensor_of_row, np.asarray(sensors)))
            gs = obs.rows(rows)
            gtg = gs.T @ gs
            rhs = None if data is None else gs.T @ data[rows]
        c = sl.cho_factor(obs.precision + gtg / obs.noise)
        return c, None if rhs is None else rhs / obs.noise

    def _split(self, data):
        return np.split(data, np.cumsum([b.shape[0] for b in self.obs.blocks])[:-1])

    def trace(self, sensors) -> float:
        """tr C_post in L2 for the design ``sensors`` (all sensors: ``None``)."""
        c, _ = self._system(sensors)
        return float(np.trace(sl.cho_solve(c, self.mass)))

    def prior_trace(self) -> float:
        return float(np.trace(sl.cho_solve(sl.cho_factor(self.obs.precision), self.mass)))

    def mean(self, sensors, data) -> np.ndarray:
        """Posterior mean coefficients from the full data vector ``data`` (all rows), using the design's rows."""
        c, rhs = self._system(sensors, data)
        return sl.cho_solve(c, rhs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", type=int, default=4, help="polynomial order of the waves")
    ap.add_argument("--parameter-order", type=int, default=2, help="polynomial order of the source")
    ap.add_argument("--frequencies", type=float, nargs="+", default=[float(f) for f in range(1, 11)])
    ap.add_argument("--maxh", type=float, nargs=3, default=[0.02, 0.033, 0.045],
                    help="mesh size per layer (a third of the S wavelength at f = 10: order 4 keeps the dispersion "
                         "error small)")
    ap.add_argument("--source-maxh", type=float, default=0.03)
    ap.add_argument("--surface-spacing", type=float, default=0.005)
    ap.add_argument("--boreholes", type=int, default=25)
    ap.add_argument("--borehole-spacing", type=float, default=0.02)
    ap.add_argument("--kernel", default="point", choices=["point", "ball", "gaussian"], help="sensor model")
    ap.add_argument("--radius", type=float, default=0.01, help="radius of local averages (ball, gaussian)")
    ap.add_argument("--noise-level", type=float, default=1.0,
                    help="noise standard deviation / root mean prior data variance")
    ap.add_argument("--tol", type=float, default=1e-8,
                    help="drop the directions of the factorisation with lam / sigma^2 below this")
    ap.add_argument("--budgets", type=int, nargs="*", default=[10, 20, 40, 80, 160, 320],
                    help="budgets of the relaxed and binary designs (none: only the factors and checks)")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--theta", type=float, default=0.95, help="DC schedule factor")
    ap.add_argument("--random-trials", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/elastic")
    ap.add_argument("--cache", help="directory of the cached observation matrices (default: --out)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    _, _, sensors, model, obs, prior, J, sigma2 = setup(args, out)
    trace0 = J.prior_trace()
    full = FullRank(obs, model.parameter_space, model.sensor_of_row(len(sensors)))
    log = {"args": vars(args),
           "setup": {"sensors": len(sensors), "observations": int(obs.m), "parameter_ndof": int(obs.ndof),
                     "state_ndof": model.state_space.ndof, "rank": J.rank, "sigma2": sigma2, "prior_trace": trace0,
                     "all_sensors": trace0 + J.value(np.ones(J.n)), "time": time.time() - t,
                     "checks": {"adjoint": adjoint_check(model, obs, sensors, prior),
                                "prior_trace_dense": full.prior_trace(), "all_sensors_full_rank": full.trace(None)}},
           "budgets": {}}
    print(json.dumps(log["setup"]), flush=True)
    np.save(out / "sensors.npy", sensors)
    np.savez(out / "factors.npz", **J.factors(), prior_trace=trace0, noise_level=args.noise_level)
    json.dump(log, open(out / "results.json", "w"), indent=1)
    designs = {}
    greedy = oed.greedy(J, max(args.budgets)) if "greedy" in args.methods and args.budgets else None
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
