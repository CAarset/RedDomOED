"""Reference designs: greedy selection and random (or exhaustive) search over binary designs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np

__all__ = ["GreedyDesign", "RandomSearch", "greedy", "random_search"]


@dataclass
class GreedyDesign:
    """Nested greedy designs: ``sensors[:j]`` is the greedy design with j sensors.

    ``values[i]`` is the objective after adding ``sensors[start + i]`` (``start`` = number of initial sensors).
    """

    sensors: np.ndarray  # local sensors: the initial ones, then in the order added
    values: np.ndarray
    start: int = 0

    def design(self, budget: int) -> np.ndarray:
        return np.sort(self.sensors[:budget])


def greedy(objective, budget: int, initial=()) -> GreedyDesign:
    """Add, one at a time, the sensor that decreases J most (ties: the lowest index), starting from ``initial``.

    Needs only the objective's ``gains`` (the decrease of J from adding each sensor to a binary design, in closed
    form for :class:`reddomoed.AOptimal`), ``value``, ``indicator`` and ``n``; an objective with ``greedy_extend``
    (:meth:`reddomoed.AOptimal.greedy_extend`, which updates the gains incrementally) selects the same way itself.
    """
    chosen = [int(i) for i in np.asarray(initial, dtype=np.intp).ravel()]
    budget = int(budget)
    if not len(chosen) <= budget <= objective.n:
        raise ValueError("need len(initial) <= budget <= number of sensors")
    extend = getattr(objective, "greedy_extend", None)
    if extend is not None:  # the objective updates its gains incrementally (AOptimal)
        added, values = extend(chosen, budget)
        return GreedyDesign(np.array(chosen + added.tolist(), dtype=np.intp), values, len(chosen))
    value = objective.value(objective.indicator(chosen))
    values = []
    for _ in range(budget - len(chosen)):
        gains = objective.gains(chosen)
        gains[chosen] = -np.inf
        j = int(np.argmax(gains))
        value -= gains[j]
        chosen.append(j)
        values.append(value)
    return GreedyDesign(np.array(chosen, dtype=np.intp), np.asarray(values), len(chosen) - len(values))


@dataclass
class RandomSearch:
    """Best of ``values.size`` binary designs drawn uniformly (or of all designs, if ``exhaustive``)."""

    sensors: np.ndarray
    value: float
    values: np.ndarray
    exhaustive: bool


def random_search(objective, budget: int, trials: int = 1000, seed=None) -> RandomSearch:
    """Evaluate all designs with ``budget`` sensors if there are fewer than ``trials``, else ``trials`` random ones."""
    n, k = objective.n, int(budget)
    if comb(n, k) < trials:
        designs, exhaustive = combinations(range(n), k), True
    else:
        rng = np.random.default_rng(seed)
        designs, exhaustive = (rng.choice(n, k, replace=False) for _ in range(trials)), False
    best, best_value, values = None, np.inf, []
    for d in designs:
        v = objective.design_value(d)
        values.append(v)
        if v < best_value:
            best, best_value = np.sort(np.asarray(d, dtype=np.intp)), v
    return RandomSearch(best, best_value, np.asarray(values), exhaustive)
