"""Solvers on the capped simplex: projection, continuation subproblems, Newton and CasADi's solvers."""

import importlib.util
import itertools

import numpy as np
import pytest

from reddomoed import p_continuation, solve_relaxed
from reddomoed.binary import power_problem
from reddomoed.relaxed import relaxed_problem
from reddomoed.solvers import Problem, _active_set, minimize, project

HAVE_CASADI = importlib.util.find_spec("casadi") is not None
needs_casadi = pytest.mark.skipif(not HAVE_CASADI, reason="CasADi not installed")


@pytest.mark.parametrize("c", [0.5, 3.0, 7.9, 20.0])
def test_projection_onto_capped_simplex(c):
    rng = np.random.default_rng(int(c * 10))
    for _ in range(20):
        x = rng.normal(0.5, 1.0, 12)
        y = project(x, c)
        assert np.all((y >= 0) & (y <= 1)) and y.sum() <= c + 1e-12
        # optimality: y = clip(x - tau) with tau >= 0, and tau > 0 only if the budget is active
        free = (y > 1e-12) & (y < 1 - 1e-12)
        if free.any():
            tau = np.mean(x[free] - y[free])
            assert np.allclose(x[free] - y[free], tau, atol=1e-10) and tau >= -1e-12
            assert tau <= 1e-12 or y.sum() == pytest.approx(min(c, 12.0), abs=1e-10)
        # no feasible point is closer
        for _ in range(5):
            z = project(rng.uniform(0, 1, 12) * min(1.0, c / 12), c)
            assert np.linalg.norm(x - y) <= np.linalg.norm(x - z) + 1e-12


def test_active_set_takes_steps_below_rounding_to_a_bound():
    """A free weight at 1e-17 blocks the step after t ~ 1e-17, which no line search resolves: the step only puts the
    weight on its bound (it stalled before, as on the elastic example at sigma = 1, budget 1790)."""
    a = np.array([0.5, 0.5, -1.0])
    p = Problem(3, 1.0, lambda x: (0.5 * float((x - a) @ (x - a)), x - a), lambda x, s: np.eye(len(s)))
    x, _, status = _active_set(p, np.array([0.5, 0.5 - 1e-17, 1e-17]), bound=0.0)
    assert status == "kkt"
    assert np.array_equal(x, [0.5, 0.5, 0.0])


def test_power_problem_derivatives(small_objective):
    prob = power_problem(small_objective, 0.6, 4.0)
    rng = np.random.default_rng(2)
    z = rng.uniform(0.2, 0.9, small_objective.n)
    h = 1e-6
    eye = np.eye(z.size)
    fd = np.array([(prob.value_and_gradient(z + h * e)[0] - prob.value_and_gradient(z - h * e)[0]) / (2 * h)
                   for e in eye])
    np.testing.assert_allclose(prob.value_and_gradient(z)[1], fd, rtol=1e-5, atol=1e-10)
    sub = np.array([0, 3, 4, 9])
    fdh = np.array([(prob.value_and_gradient(z + h * e)[1] - prob.value_and_gradient(z - h * e)[1]) / (2 * h)
                    for e in eye[sub]])[:, sub]
    hess = prob.hessian(z, sub)
    np.testing.assert_allclose(hess, fdh, rtol=1e-4, atol=1e-8 * np.abs(hess).max())


@needs_casadi
@pytest.mark.parametrize("k", [2, 5])
def test_ipopt_and_newton_agree(small_objective, k):
    a = solve_relaxed(small_objective, k, method="newton")
    b = solve_relaxed(small_objective, k, method="ipopt")
    c = solve_relaxed(small_objective, k, method="ipopt", hessian="limited-memory")
    assert a.optimal and b.optimal and c.optimal
    assert b.value == pytest.approx(a.value, rel=1e-10) and c.value == pytest.approx(a.value, rel=1e-10)
    assert b.solution.iterations["ipopt"] > 0
    np.testing.assert_allclose(b.weights, a.weights, atol=1e-6)


@needs_casadi
def test_continuation_with_ipopt(small_objective):
    des = p_continuation(small_objective, 4, method="ipopt")
    assert des.sensors.size == 4 and des.success
    assert des.value == pytest.approx(small_objective.design_value(des.sensors), rel=1e-12)


@needs_casadi
@pytest.mark.parametrize("qpsol", ["qrqp", "highs"])
def test_sqp_solves_the_relaxed_problem_exactly(small_objective, qpsol):
    a = solve_relaxed(small_objective, 5, method="newton")
    b = solve_relaxed(small_objective, 5, method="sqpmethod", qpsol=qpsol, polish=False)  # active set: no polish
    assert b.optimal and b.value == pytest.approx(a.value, rel=1e-12)
    assert b.solution.status == "Solve_Succeeded" and b.solution.counts["hessians"] > 0


@needs_casadi
def test_bonmin_finds_the_best_binary_design(small_objective):
    obj, k = small_objective, 3
    best = min(obj.design_value(c) for c in itertools.combinations(range(obj.n), k))
    sol = minimize(relaxed_problem(obj, k), np.full(obj.n, k / obj.n), method="bonmin", discrete=True)
    assert set(np.unique(sol.x)) <= {0.0, 1.0} and sol.x.sum() == k
    assert obj.value(sol.x) == pytest.approx(best, rel=1e-10)


@needs_casadi
def test_unknown_casadi_plugin(small_objective):
    with pytest.raises(ValueError, match="cannot load"):
        solve_relaxed(small_objective, 2, method="no_such_solver")
