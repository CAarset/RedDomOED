"""Reference designs: greedy selection and random (or exhaustive) search over binary designs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
import torch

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

    Adding sensor j with observation block R_j changes L to L + R_j R_j^T, so its gain is
    tr((I + R_j^T L^-1 R_j)^-1 R_j^T L^-1 C_hat L^-1 R_j): the gains of all sensors cost two products with R.
    """
    obj = objective
    chosen = [int(i) for i in np.asarray(initial, dtype=np.intp).ravel()]
    budget = int(budget)
    if not len(chosen) <= budget <= obj.n:
        raise ValueError("need len(initial) <= budget <= number of sensors")
    blocks = _row_blocks(obj._rows, obj.n)
    dev = obj.device

    def block(j):
        return obj._r[:, torch.as_tensor(blocks[j], device=dev)]

    lw = obj._lw0().clone()
    for i in chosen:
        lw += block(i) @ block(i).T
    available = np.ones(obj.n, dtype=bool)
    available[chosen] = False
    value = obj.value(obj.indicator(chosen))
    values = []
    for _ in range(budget - len(chosen)):
        chol = torch.linalg.cholesky(lw)
        z = torch.cholesky_solve(obj._r, chol)  # L^-1 R
        y = obj._half @ z  # S L^-1 R
        gains = np.full(obj.n, -np.inf)
        for q, (idx, rows) in _groups(blocks, available).items():  # rows: (q, count) observation numbers
            rows = torch.as_tensor(rows, device=dev)
            p, c = np.empty((len(idx), q, q)), np.empty((len(idx), q, q))
            for a in range(q):  # (R_j^T L^-1 R_j)_ab and (R_j^T L^-1 C_hat L^-1 R_j)_ab for all sensors j at once
                for b in range(a, q):
                    p[:, a, b] = p[:, b, a] = (obj._r[:, rows[a]] * z[:, rows[b]]).sum(0).cpu().numpy()
                    c[:, a, b] = c[:, b, a] = (y[:, rows[a]] * y[:, rows[b]]).sum(0).cpu().numpy()
            gains[idx] = np.trace(np.linalg.solve(p + np.eye(q), c), axis1=1, axis2=2)
        j = int(np.argmax(gains))
        lw += block(j) @ block(j).T
        available[j] = False
        value -= gains[j]
        chosen.append(j)
        values.append(value)
    return GreedyDesign(np.array(chosen, dtype=np.intp), np.asarray(values), len(chosen) - len(values))


def _row_blocks(rows, n):
    order = np.argsort(rows, kind="stable")
    return np.split(order, np.cumsum(np.bincount(rows, minlength=n))[:-1])


def _groups(blocks, available):
    """Available sensors grouped by their number q of observations: {q: (sensors, (q, count) array of rows)}."""
    groups = {}
    for i in np.flatnonzero(available):
        groups.setdefault(len(blocks[i]), []).append(i)
    return {q: (np.array(idx), np.array([blocks[i] for i in idx]).T) for q, idx in groups.items()}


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
