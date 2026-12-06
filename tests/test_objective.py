"""The A-optimal objective against dense covariance algebra."""

import ngsrng
import numpy as np
import pytest
from ngsrng.reference import covariance_errors, exact_covariance, sampler_covariance

from reddomoed import AOptimal


def dense_posterior(small, w, noise_scale=1.0):
    prior, obs = small["prior"], small["obs"]
    s0 = exact_covariance(prior)
    g = obs.G[:, prior.space.free].toarray()
    prec = np.diag(w[small["sensors"]] / (small["var"] * noise_scale))
    return s0, np.linalg.inv(np.linalg.inv(s0) + g.T @ prec @ g)


def l2_trace(prior, cov):
    return float(np.sum(cov * prior.space.mass_free.toarray()))


@pytest.mark.parametrize("seed", [0, 1])
def test_value_is_the_posterior_trace_difference(small, small_objective, seed):
    w = np.random.default_rng(seed).uniform(0, 1, small["n"])
    w[:2] = 0.0
    s0, sp_ = dense_posterior(small, w)
    expected = l2_trace(small["prior"], sp_) - l2_trace(small["prior"], s0)
    assert small_objective.value(w) == pytest.approx(expected, rel=1e-10)
    assert small_objective.value(np.zeros(small["n"])) == pytest.approx(0.0, abs=1e-14)
    assert small_objective.prior_trace() == pytest.approx(l2_trace(small["prior"], s0), rel=1e-10)


def test_gradient_hessian_and_hessp(small_objective):
    obj = small_objective
    rng = np.random.default_rng(3)
    w = rng.uniform(0.1, 0.9, obj.n)
    h = 1e-6
    eye = np.eye(obj.n)
    fd = np.array([(obj.value(w + h * e) - obj.value(w - h * e)) / (2 * h) for e in eye])
    g = obj.gradient(w)
    np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-12)
    assert np.all(g < 0)
    hess = obj.hessian(w)
    fdh = np.array([(obj.gradient(w + h * e) - obj.gradient(w - h * e)) / (2 * h) for e in eye])
    np.testing.assert_allclose(hess, fdh, rtol=1e-5, atol=1e-10 * np.abs(hess).max())
    assert np.linalg.eigvalsh(hess).min() > -1e-12 * np.abs(hess).max()  # convex
    v = rng.standard_normal(obj.n)
    np.testing.assert_allclose(obj.hessp(w, v), hess @ v, rtol=1e-10, atol=1e-14)
    sub = np.array([1, 4, 7])
    np.testing.assert_allclose(obj.hessian(w, sub), hess[np.ix_(sub, sub)], rtol=1e-12)


def test_hessian_in_blocks(small_objective, monkeypatch):
    import reddomoed.objective

    w = np.random.default_rng(5).uniform(0.1, 0.9, small_objective.n)
    whole = small_objective.hessian(w)
    monkeypatch.setattr(reddomoed.objective, "HESSIAN_BLOCK", 50)  # blocks of one or two observations
    np.testing.assert_allclose(small_objective.hessian(w), whole, rtol=1e-12, atol=1e-15 * np.abs(whole).max())


def test_restriction_keeps_full_problem_values(small_objective):
    obj = small_objective
    rng = np.random.default_rng(4)
    red = obj.restrict(on=[0, 3], off=[5])
    assert red.n == obj.n - 3 and list(red.fixed_on) == [0, 3]
    wl = rng.uniform(0, 1, red.n)
    wf = red.expand(wl)
    assert wf[0] == 1 and wf[3] == 1 and wf[5] == 0
    assert red.value(wl) == pytest.approx(obj.value(wf), rel=1e-12)
    np.testing.assert_allclose(red.gradient(wl), obj.gradient(wf)[red.sensors], rtol=1e-10)
    # nested restriction composes
    red2 = red.restrict(on=[1], off=[0])
    wl2 = rng.uniform(0, 1, red2.n)
    assert red2.value(wl2) == pytest.approx(obj.value(red2.expand(wl2)), rel=1e-12)
    np.testing.assert_allclose(red2.hessian(wl2), obj.hessian(red2.expand(wl2), red2.sensors), rtol=1e-10)


def test_noise_scale_rescales_the_noise(small):
    w = np.random.default_rng(5).uniform(0, 1, small["n"])
    scaled = AOptimal(small["obs"], small["sensors"], noise_scale=3.0)
    obs3 = ngsrng.LinearObservations(small["prior"], small["obs"].G, noise=3.0 * small["var"])
    direct = AOptimal(obs3, small["sensors"])
    assert scaled.value(w) == pytest.approx(direct.value(w), rel=1e-10)
    s0, sp_ = dense_posterior(small, w, noise_scale=3.0)
    assert scaled.value(w) == pytest.approx(l2_trace(small["prior"], sp_ - s0), rel=1e-10)


def test_posterior_and_variance_map(small, small_objective):
    obj = small_objective
    w = np.r_[np.ones(4), 0.5 * np.ones(4), np.zeros(4)]
    _, sp_ = dense_posterior(small, w)
    post = obj.posterior(w)
    assert covariance_errors(sampler_covariance(post), sp_)["rel_fro"] < 1e-9
    var = obj.variance(w)
    import ngsolve as ngs

    assert ngs.Integrate(var, small["prior"].space.mesh) == pytest.approx(obj.posterior_trace(w), rel=1e-9)


def test_input_checks(small):
    with pytest.raises(ValueError):
        AOptimal(small["obs"], small["sensors"][:-1])
    with pytest.raises(ValueError):
        AOptimal(small["obs"], small["sensors"] + 1)  # sensor 0 makes no observation
    with pytest.raises(ValueError):
        AOptimal(small["obs"], small["sensors"], noise_scale=0.0)
    obj = AOptimal(small["obs"], small["sensors"])
    with pytest.raises(ValueError):
        obj.value(np.ones(3))
    with pytest.raises(ValueError):
        obj.restrict(on=[1], off=[1])


def test_from_factors(small_objective):
    obj = small_objective
    obs = obj.observations
    lq = obs.lq()
    chat = lq.T @ (obs.prior.space.mass_free @ lq)
    raw = AOptimal.from_factors(obs.R, chat, obj._sensor_of_row)
    w = np.random.default_rng(8).uniform(0, 1, obj.n)
    assert raw.value(w) == pytest.approx(obj.value(w), rel=1e-12)
    np.testing.assert_allclose(raw.gradient(w), obj.gradient(w), rtol=1e-12)
    with pytest.raises(ValueError):
        raw.prior_trace()
    red = obj.restrict(off=[2, 5])
    again = AOptimal.from_factors(**red.factors())
    wl = np.random.default_rng(9).uniform(0, 1, red.n)
    assert again.value(wl) == pytest.approx(red.value(wl), rel=1e-12)
    with pytest.raises(ValueError):
        obj.restrict(on=[0]).factors()


def test_from_factors_is_basis_free(small_objective):
    """Factors in any orthonormal basis (Q -> Q U) give the same objective: from_factors rotates to the SVD basis."""
    f = small_objective.factors()
    u, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((f["r"].shape[0],) * 2))
    turned = AOptimal.from_factors(u @ f["r"], u @ f["chat"] @ u.T, f["sensors"])
    w = np.random.default_rng(4).uniform(0, 1, small_objective.n)
    assert turned.value(w) == pytest.approx(small_objective.value(w), rel=1e-13)
    np.testing.assert_allclose(turned.gradient(w), small_objective.gradient(w), rtol=1e-11)
