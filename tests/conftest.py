import os

# Built-in ngsrng selection rules only (never a machine-specific calibration), and no calibration notice.
os.environ.setdefault("NGSRNG_TUNING", "none")
os.environ.setdefault("NGSRNG_QUIET", "1")

import ngsrng  # noqa: E402, F401, I001  (torch before NGSolve)
import ngsolve as ngs  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from reddomoed import AOptimal  # noqa: E402


@pytest.fixture(scope="session")
def small():
    """Matern prior on the unit square (P2) with 12 point sensors, each making 3 observations of its own noise."""
    mesh = ngs.Mesh(ngs.unit_square.GenerateMesh(maxh=0.25))
    fes = ngs.H1(mesh, order=2, dirichlet="left")
    prior = ngsrng.Gaussian(fes, ngsrng.matern(4.0, scale=30.0, robin=4.0 / 1.42), dtype="float64",
                            method={"solver": "direct"}, seed=0)
    rng = np.random.default_rng(1)
    n = 12
    pts = rng.uniform(0.05, 0.95, (n, 2))
    # sensor k observes f(x_k), f(x_k + shift) and f(x_k - shift): rows are blocked by observation, as in the paper
    shift = np.array([0.03, -0.02])
    points = np.vstack([pts, np.clip(pts + shift, 0.01, 0.99), np.clip(pts - shift, 0.01, 0.99)])
    sensors = np.tile(np.arange(n), 3)
    var = np.repeat(np.linspace(0.01, 0.05, n)[None], 3, axis=0).ravel()
    obs = ngsrng.LinearObservations(prior, points=points, noise=var)
    return {"prior": prior, "obs": obs, "sensors": sensors, "var": var, "n": n, "points": points}


@pytest.fixture(scope="session")
def small_objective(small):
    return AOptimal(small["obs"], small["sensors"])
