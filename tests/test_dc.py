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


def _penalised(obj, k, rho):
    """F_rho(w) = J(w) + rho (||w||_1 - (sum of the k largest entries of w))."""
    return lambda w: obj.value(w) + rho * (w.sum() - np.sort(w)[-k:].sum())


def test_binary_designs_are_strict_local_minima_of_the_exact_penalty(small_objective):
    """Theorem 5 (ii): F_rho(v) > F_rho(1_S) for feasible v != 1_S with ||v - 1_S||_inf < 1/2 (rho > L)."""
    obj, k = small_objective, 3
    f = _penalised(obj, k, 1.01 * dc_threshold(obj))
    rng = np.random.default_rng(3)
    for _ in range(5):
        s = rng.choice(obj.n, k, replace=False)
        w = obj.indicator(s)
        fw = f(w)
        for scale in (0.4, 1e-2, 1e-5):
            d = rng.uniform(0.0, scale, obj.n) * np.where(w > 0, -1.0, 1.0)  # inwards from 1_S
            d *= rng.uniform(size=obj.n) < 0.5  # sparse perturbations too
            if d.sum() > 0:  # stay within the budget: shrink the increases
                up = d > 0
                d[up] *= max(0.0, -d[~up].sum()) / d[up].sum()
            if not d.any():
                continue
            assert f(w + d) > fw


def test_exact_penalty_has_the_binary_optimum(small_objective):
    """Theorem 5 (iii): min F_rho over the relaxed feasible set equals the best binary design (sampled from below)."""
    from itertools import combinations

    obj, k = small_objective, 2
    best = min(obj.design_value(np.array(c)) for c in combinations(range(obj.n), k))
    f = _penalised(obj, k, 1.01 * dc_threshold(obj))
    rng = np.random.default_rng(4)
    for _ in range(3000):
        v = rng.dirichlet(np.full(obj.n, rng.choice([0.05, 0.3, 1.0]))) * k * rng.uniform(0.5, 1.0)
        v = np.minimum(v, 1.0)
        assert f(v) >= best - 1e-12


@pytest.mark.parametrize("k", [2, 4, 7])
def test_dc_selects_dominant_and_free_sensors_only(small_objective, k):
    """The candidate sets are nested in the support of the start: from the relaxed optimum, DC never selects a
    redundant sensor, and every restricted problem is certified."""
    rel = solve_relaxed(small_objective, k)
    des = dc_continuation(small_objective, k, rel)
    c = rel.certificate
    assert np.isin(des.sensors, np.union1d(c.dominant, c.free)).all()
    assert des.uncertified == 0
    supports = [np.flatnonzero(w) for _, w in des.path]
    assert all(np.isin(b, a).all() for a, b in zip(supports, supports[1:], strict=False))


def test_dc_from_other_starting_points(small_objective):
    obj, k = small_objective, 3
    rel = solve_relaxed(obj, k)
    rand = np.random.default_rng(1).uniform(0.0, 1.0, obj.n)
    for start in (np.full(obj.n, k / obj.n), np.minimum(rand * k / rand.sum(), 1.0)):
        des = dc_continuation(obj, k, rel, start=start)
        assert des.sensors.size == k and des.value >= rel.value - 1e-12
    with pytest.raises(ValueError):
        dc_continuation(obj, k, rel, start=np.full(obj.n, 1.0))


@pytest.mark.parametrize("k", [2, 3, 5])
def test_known_relaxed_optimum_replaces_the_solve(small_objective, k):
    """From another start, a candidate set containing the support of the certified relaxed optimum w* has w* as its
    optimum: taking it without a solve gives the same design as solving (w* unknown: certificate marked invalid)."""
    from dataclasses import replace

    obj = small_objective
    rel = solve_relaxed(obj, k)
    unknown = replace(rel, certificate=replace(rel.certificate, optimal=False))
    start = np.full(obj.n, k / obj.n)
    fast = dc_continuation(obj, k, rel, start=start)
    slow = dc_continuation(obj, k, unknown, start=start)
    assert fast.sensors.tolist() == slow.sensors.tolist()
    assert fast.value == pytest.approx(slow.value, rel=1e-12)
    assert fast.steps < slow.steps
