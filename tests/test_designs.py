"""Relaxed optimum and its certificate, p-continuation, greedy and random search."""

from itertools import combinations

import numpy as np
import pytest

from reddomoed import certify, greedy, p_continuation, random_search, solve_relaxed
from reddomoed.binary import switch_off


def random_feasible(rng, n, k, count):
    """Random points of {0 <= w <= 1, sum(w) <= k}."""
    w = rng.dirichlet(np.ones(n), count) * k * rng.uniform(0.5, 1.0, (count, 1))
    return w[np.all(w <= 1, axis=1)]


@pytest.mark.parametrize("k", [1, 3, 6])
def test_relaxed_optimum_is_certified_and_a_lower_bound(small_objective, k):
    obj = small_objective
    rel = solve_relaxed(obj, k)
    assert rel.optimal, rel.certificate.summary()
    assert rel.weights.sum() == pytest.approx(k, abs=1e-8)
    assert rel.certificate.spread < 1e-8
    rng = np.random.default_rng(k)
    assert all(obj.value(w) >= rel.value - 1e-12 for w in random_feasible(rng, obj.n, k, 200))
    best_binary = min(obj.design_value(c) for c in combinations(range(obj.n), k))
    assert best_binary >= rel.value - 1e-12


def test_certificate_rejects_suboptimal_designs(small_objective):
    obj = small_objective
    k = 3
    rel = solve_relaxed(obj, k)
    worst = np.argsort(rel.certificate.gradient)[-k:]  # the least informative sensors
    assert not certify(obj, obj.indicator(worst), k).optimal
    assert not certify(obj, rel.weights * 0.9, k).optimal  # budget not used


def test_binary_relaxed_optimum_is_certified(small_objective):
    """Budget 1 with these sensors: the relaxed optimum is binary iff its certificate says so; then the
    continuation returns it, certified."""
    obj = small_objective
    for k in range(1, obj.n):
        rel = solve_relaxed(obj, k)
        if rel.certificate.binary:
            des = p_continuation(obj, k, rel)
            assert des.certified and des.passes == 0
            assert des.value == pytest.approx(rel.value, rel=1e-10)
            break


@pytest.mark.parametrize("k", [2, 4, 7])
def test_p_continuation(small_objective, k):
    obj = small_objective
    des = p_continuation(obj, k)
    assert des.sensors.size == k and len(set(des.sensors)) == k
    assert des.value == pytest.approx(obj.design_value(des.sensors), rel=1e-12)
    assert des.gap >= -1e-12
    values = np.sort([obj.design_value(c) for c in combinations(range(obj.n), k)])
    assert des.value <= values[int(0.05 * values.size)] + 1e-12  # among the best 5% of all designs here
    if k == 7:
        assert des.value == pytest.approx(values[0], rel=1e-12)  # the brute-force optimum
    assert des.path[0][0] == 1.0 and all(p1 > p2 for (p1, _), (p2, _) in zip(des.path, des.path[1:], strict=False))


def test_switch_off_keeps_enough_sensors():
    w = np.array([0.5, 1e-20, 1e-17, 0.9, 1e-16, 1e-30])
    np.testing.assert_array_equal(switch_off(w, 2, 1e-15), [False, True, True, False, True, True])
    np.testing.assert_array_equal(switch_off(w, 4, 1e-15), [False, True, False, False, False, True])
    np.testing.assert_array_equal(switch_off(np.full(4, 1e-20), 2, 1e-15), [False, False, True, True])


def test_p_continuation_failure_returns_no_design(small_objective):
    """No rounding when the continuation stops early: a warning, and the undecided sensors instead of a design."""
    with pytest.warns(RuntimeWarning, match="no binary design"):
        des = p_continuation(small_objective, 4, p_min=0.95, passes=1)
    assert not des.success and des.sensors is None and des.certificate is None and not des.certified
    assert np.isnan(des.value) and np.isnan(des.gap) and des.remaining.size > 4


def test_greedy_matches_brute_force_steps(small_objective):
    obj = small_objective
    res = greedy(obj, 5)
    chosen = []
    for j in range(5):
        cands = [i for i in range(obj.n) if i not in chosen]
        vals = [obj.design_value(chosen + [i]) for i in cands]
        chosen.append(cands[int(np.argmin(vals))])
        assert res.values[j] == pytest.approx(min(vals), rel=1e-10)
    assert list(res.sensors) == chosen
    warm = greedy(obj, 5, initial=chosen[:2])
    assert list(warm.sensors) == chosen and warm.start == 2
    np.testing.assert_allclose(warm.values, res.values[2:], rtol=1e-10)


@pytest.mark.parametrize("refresh", [1, 3, 50])
def test_incremental_greedy_matches_gains(small_objective, refresh):
    """greedy_extend (Woodbury updates of the gain blocks) selects as the gains recomputed at every step, also with
    sensors fixed on and from an initial design."""
    for obj, start in ((small_objective, []), (small_objective.restrict(on=[1], off=[4]), [2])):
        budget = min(obj.n, 12)
        chosen, values = list(start), []
        for _ in range(budget - len(start)):
            g = obj.gains(chosen)
            g[chosen] = -np.inf
            j = int(np.argmax(g))
            chosen.append(j)
            values.append(obj.design_value(chosen))
        added, vals = obj.greedy_extend(start, budget, refresh=refresh)
        assert list(start) + added.tolist() == chosen
        np.testing.assert_allclose(vals, values, rtol=1e-10)


def test_gains_match_design_values(small_objective):
    """gains(S)_j = J(S) - J(S + {j}), also with sensors fixed on (a base matrix) and fewer local sensors."""
    for obj, chosen in ((small_objective, []), (small_objective, [3, 7]), (small_objective.restrict(on=[1], off=[4]),
                                                                          [0, 5])):
        g = obj.gains(chosen)
        base = obj.design_value(chosen)
        expected = [0.0 if j in chosen else base - obj.design_value(chosen + [j]) for j in range(obj.n)]
        np.testing.assert_allclose(g, expected, rtol=1e-10, atol=1e-14 * abs(base))
        assert np.all(np.delete(g, chosen) > 0)


def test_random_search(small_objective):
    obj = small_objective
    ex = random_search(obj, 2, trials=1000)
    assert ex.exhaustive and ex.values.size == 66
    brute = min(combinations(range(obj.n), 2), key=obj.design_value)
    assert list(ex.sensors) == list(brute)
    a, b = random_search(obj, 4, trials=50, seed=7), random_search(obj, 4, trials=50, seed=7)
    assert not a.exhaustive and a.values.size == 50 and np.array_equal(a.values, b.values)
    assert a.value == pytest.approx(obj.design_value(a.sensors), rel=1e-12)


def test_design_value_paths_agree(small_objective):
    obj = small_objective
    for chosen in ([0], [1, 5, 9], list(range(11))):  # few observations (Woodbury) and many (rank space)
        assert obj.design_value(chosen) == pytest.approx(obj.value(obj.indicator(chosen)), rel=1e-10)
    red = obj.restrict(on=[2])
    assert red.design_value([0, 4]) == pytest.approx(obj.design_value(red.sensors[[0, 4]].tolist() + [2]),
                                                     rel=1e-10)
