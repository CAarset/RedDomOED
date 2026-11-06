"""Your own problem: A-optimal placement of point sensors for a Matern field on the unit square.

    uv run python examples/custom_problem.py

The prior and the observations come from ngsrng (any prior, observation operator or noise variances it supports);
reddomoed adds the design layer. Here the candidates are a 6 x 6 grid of point sensors.

For point values of a single smooth field, the relaxed optimum typically spreads the budget over all candidates
(every sensor is "free" in Theorem 3), so the relaxed lower bound is far below what any binary design reaches.
Problems with more global observations, like the Helmholtz problem of examples/quickstart.py, have many dominant
and redundant sensors and binary designs close to the bound.
"""

import os

os.environ.setdefault("NGSRNG_QUIET", "1")  # no notice about ngsrng's machine calibration (python -m ngsrng.calibrate)

import ngsrng  # noqa: E402, I001  (import before NGSolve: it loads torch first)
import ngsolve as ngs  # noqa: E402
import numpy as np  # noqa: E402

import reddomoed as oed  # noqa: E402

mesh = ngs.Mesh(ngs.unit_square.GenerateMesh(maxh=0.08))
fes = ngs.H1(mesh, order=2)
spec = ngsrng.matern_correlation(0.3, nu=1.0, boundary="robin").bind(fes)  # unit variance, correlation length 0.3
prior = ngsrng.Gaussian(fes, spec, dtype="float64", method={"solver": "direct"}, seed=0)

xs = np.linspace(0.1, 0.9, 6)
candidates = np.array([(x, y) for y in xs for x in xs])
observations = ngsrng.LinearObservations(prior, points=candidates, noise=0.1)

J = oed.AOptimal(observations)
trace0, k = J.prior_trace(), 5
relaxed = oed.solve_relaxed(J, k)
greedy = oed.greedy(J, k)
print(relaxed.certificate.summary())
print(f"tr C0 = {trace0:.4f}; relaxed lower bound {trace0 + relaxed.value:.4f}; "
      f"greedy design {greedy.design(k)}: {trace0 + greedy.values[-1]:.4f}")
