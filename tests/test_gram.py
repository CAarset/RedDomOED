"""GramObservations against ngsrng's exact factorisation."""

import numpy as np
import pytest

from reddomoed import AOptimal, GramObservations


@pytest.fixture(scope="module")
def blocks(small):
    """The whitened rows of G (unit noise), in three blocks: one per observation of every sensor."""
    g = small["obs"].G.toarray() / np.sqrt(small["var"])[:, None]
    n = small["n"]
    return [g[i * n:(i + 1) * n] for i in range(3)]


@pytest.fixture(scope="module")
def gram_objective(small, blocks):
    return AOptimal(GramObservations(small["prior"], blocks, tol=1e-14), small["sensors"])


@pytest.mark.parametrize("seed", [0, 1])
def test_objective_matches_ngsrng(small_objective, gram_objective, seed):
    w = np.random.default_rng(seed).uniform(0, 1, small_objective.n)
    w[:3] = 0.0
    assert gram_objective.value(w) == pytest.approx(small_objective.value(w), rel=1e-10)
    np.testing.assert_allclose(gram_objective.gradient(w), small_objective.gradient(w), rtol=1e-8)
    assert gram_objective.prior_trace() == pytest.approx(small_objective.prior_trace(), rel=1e-10)


def test_variance_maps_match_ngsrng(small_objective, gram_objective):
    w = np.random.default_rng(2).uniform(0, 1, small_objective.n)
    a = gram_objective.variance(w).vec.FV().NumPy()
    b = small_objective.variance(w).vec.FV().NumPy()
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-12 * np.abs(b).max())
    t = gram_objective.observations.local_covariance(gram_objective.observation_weights(w)).trace()[0]
    assert t == pytest.approx(gram_objective.posterior_trace(w), rel=1e-10)


def test_noise_and_truncation(small, blocks, small_objective):
    obs = GramObservations(small["prior"], blocks, noise=2.0, tol=1e-14)
    w = np.random.default_rng(4).uniform(0, 1, small["n"])
    ref = AOptimal(small["obs"], small["sensors"], noise_scale=2.0)
    assert AOptimal(obs, small["sensors"]).value(w) == pytest.approx(ref.value(w), rel=1e-10)
    # dropping the directions with lam / noise <= tol changes the value by at most tol times the prior trace
    full = GramObservations(small["prior"], blocks, tol=1e-14)
    lam = full.singular_values**2
    tol = float(np.sqrt(lam[5] * lam[6]))
    cut = GramObservations(small["prior"], blocks, tol=tol, gram=full.gram, precision=full.precision)
    assert cut.rank == 6
    diff = AOptimal(cut, small["sensors"]).value(w) - AOptimal(full, small["sensors"]).value(w)
    assert 0.0 <= diff <= tol * small_objective.prior_trace()


def test_rows(small, blocks):
    obs = GramObservations(small["prior"], blocks, tol=1e-14)
    index = np.array([0, 5, 13, 30, 35])
    np.testing.assert_array_equal(obs.rows(index), np.vstack(blocks)[index])
    assert obs.data_variance_total == pytest.approx(float(np.sum(obs.gram * np.linalg.inv(obs.precision))),
                                                    rel=1e-10)
