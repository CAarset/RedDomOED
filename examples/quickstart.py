"""Quick start: the paper's Helmholtz source problem at coarse resolution (a few minutes on a laptop).

    uv run python examples/quickstart.py

72 candidate sensors on two rings around the source disk each measure Re and Im of the field at 7 wave numbers
(14 observations per sensor). We choose 6 sensors: the relaxed optimum is certified globally optimal and splits the
sensors into dominant, free and redundant ones (Theorem 3); the p-continuation turns it into a binary design, whose
distance to the relaxed optimum bounds its suboptimality.
"""

import os

os.environ.setdefault("NGSRNG_QUIET", "1")  # no notice about ngsrng's machine calibration (python -m ngsrng.calibrate)

import ngsrng  # noqa: E402, I001  (import before NGSolve: it loads torch first)
import ngsolve as ngs  # noqa: E402
import numpy as np  # noqa: E402

import reddomoed as oed  # noqa: E402
from reddomoed import helmholtz as hz  # noqa: E402

geometry = hz.Geometry()  # unit disk, source disk of radius 0.35, three sound-hard scatterers
mesh = geometry.mesh(maxh=0.1)
sensors = hz.ring_sensors(mesh, 50, *geometry.sensor_radii)
model = hz.HelmholtzSource(mesh, order=1)
prior = hz.prior(model.parameter_space)  # (1 - 0.01125 Laplace)^-2 with a variance-preserving Robin condition

observations = ngsrng.LinearObservations(prior, model.observation_matrix(sensors), noise=1.0)
sigma2 = 1e-4 * oed.data_variance(observations).mean()  # noise: 1% of the RMS of the data
J = oed.AOptimal(observations, model.sensor_of_row(len(sensors)), noise_scale=sigma2)
trace0, k = J.prior_trace(), 6

relaxed = oed.solve_relaxed(J, k)
print(relaxed.certificate.summary())
design = oed.p_continuation(J, k, relaxed)
greedy = oed.greedy(J, k)
random = oed.random_search(J, k, trials=1000, seed=0)

print(f"\ntr C_post with {k} of {J.n} sensors (no sensors: {trace0:.4f})")
print(f"  relaxed optimum (lower bound)  {trace0 + relaxed.value:.5f}")
print(f"  p-continuation                 {trace0 + design.value:.5f}   sensors {design.sensors}")
print(f"  greedy                         {trace0 + greedy.values[-1]:.5f}   sensors {greedy.design(k)}")
print(f"  best of 1000 random designs    {trace0 + random.value:.5f}")

w = J.indicator(design.sensors)
variance = J.variance(w)  # exact posterior variance map; ngs.Draw(variance) in a notebook
print(f"\nposterior variance integrates to {ngs.Integrate(variance, mesh):.5f}; "
      f"at the centre: {variance(mesh(0.0, 0.0)):.4f} (prior {J.prior_variance()(mesh(0.0, 0.0)):.4f})")
sample = J.posterior(w, seed=1).sample()  # a GridFunction drawn from the posterior
print("posterior sample at the centre:", np.round(sample(mesh(0.0, 0.0)), 4))
