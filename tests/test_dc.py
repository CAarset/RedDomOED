"""The DC cardinality schedule and the exact-penalty facts it rests on."""

import numpy as np
import pytest

from reddomoed import dc_continuation, dc_threshold, solve_relaxed
from reddomoed.solvers import Problem, minimize


@pytest.mark.parametrize("k", [2, 4, 7])
def test_dc_continuation(small_objective, k):
    obj = small_objective
    rel = solve_relaxed(obj, k)
    des = dc_continuation(obj, k, rel)
    assert des.success and des.sensors.size == k and len(set(des.sensors)) == k
    assert des.value == pytest.approx(obj.design_value(des.sensors), rel=1e-12)
    assert des.value >= rel.value - 1e-12
    kappas = [kap for kap, _ in des.path]
    assert all(a > b for a, b in zip(kappas, kappas[1:], strict=False)) and kappas[-1] >= k
    for kap, w in des.path[1:]:
        assert np.count_nonzero(w) <= kap and w.sum() == pytest.approx(k, abs=1e-8)


def test_dc_small_theta_rounds(small_objective):
    """theta -> 0 jumps to kappa = k at once: the k largest relaxed weights (ties by gradient)."""
    obj, k = small_objective, 3
    rel = solve_relaxed(obj, k)
    if rel.certificate.binary:
        pytest.skip("binary relaxed optimum")
    w = rel.weights.copy()
    w[rel.certificate.redundant], w[rel.certificate.dominant] = 0.0, 1.0
    top = np.sort(np.lexsort((rel.certificate.gradient, -w))[:k])
    des = dc_continuation(obj, k, rel, theta=1e-6)
    assert des.steps == 0 and list(des.sensors) == list(top)


def test_threshold_bounds_the_gradient(small_objective):
    obj = small_objective
    big = dc_threshold(obj)
    rng = np.random.default_rng(0)
    for w in (np.zeros(obj.n), np.ones(obj.n), *rng.uniform(0, 1, (5, obj.n))):
        g = obj.gradient(w)
        assert np.all(g < 0) and -g.min() <= big * (1 + 1e-12)


def test_dca_step_is_the_restricted_relaxed_problem(small_objective):
    """For rho > L, argmin_K J + rho <1_{T^c}, w> vanishes off T and solves the relaxed problem on T (Proposition 7)."""
    obj, k = small_objective, 3
    T = np.array([0, 2, 3, 5, 8, 9])
    lin = np.full(obj.n, 1.01 * dc_threshold(obj))
    lin[T] = 0.0

    def fg(w):
        v, g = obj.value_and_gradient(w)
        return v + lin @ w, g + lin

    w = minimize(Problem(obj.n, float(k), fg, obj.hessian), np.full(obj.n, k / obj.n), method="newton").x
    assert np.abs(np.delete(w, T)).max() < 1e-10
    sub = solve_relaxed(obj.restrict(off=np.setdiff1d(np.arange(obj.n), T)), k)
    assert obj.value(w) == pytest.approx(sub.value, rel=1e-9)
