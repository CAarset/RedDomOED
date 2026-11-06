"""The relaxed (convex) design problem  min J(w)  s.t. 0 <= w <= 1, sum(w) <= k.

Solved to machine precision (see :mod:`reddomoed.solvers`), so that the redundant-dominant classification of
Theorem 3 can be read off with a tight tolerance. The minimum is a lower bound for every design with k sensors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .certificate import Certificate, certify
from .solvers import Problem, Solution, minimize

__all__ = ["RelaxedDesign", "solve_relaxed", "relaxed_problem"]

# weights this close to 0 or 1 start the polish on the bound (an interior-point solution approaches the bounds only
# to its tolerance); the active-set method releases any that should not be there
POLISH_BOUND = 1e-6


@dataclass
class RelaxedDesign:
    """Solution of the relaxed problem: a lower bound for the objective of every design with ``budget`` sensors."""

    weights: np.ndarray  # local weights of the objective
    value: float
    budget: int
    certificate: Certificate
    solution: Solution  # solver statistics

    @property
    def optimal(self) -> bool:
        return self.certificate.optimal


def relaxed_problem(objective, budget: float) -> Problem:
    """The relaxed problem for the local sensors of ``objective`` as a :class:`reddomoed.solvers.Problem`."""
    return Problem(objective.n, float(budget), objective.value_and_gradient, objective.hessian)


def solve_relaxed(objective, budget: int, w0=None, *, method: str = "newton", gtol: float = 1e-6, wtol: float = 1e-8,
                  polish: bool = True, **solver_options) -> RelaxedDesign:
    """Global minimiser of the relaxed problem for the local sensors of ``objective``.

    ``w0`` warm-starts the solver (default: the budget spread uniformly); ``method`` is "newton" (torch-native,
    default) or a CasADi plugin ("ipopt", "sqpmethod", ...; see :func:`reddomoed.solvers.minimize`). After those,
    ``polish`` runs the active-set Newton method from their solution, which puts the weights exactly on their bounds
    and the free gradients into exact ties. ``gtol`` and ``wtol`` are the tolerances of the optimality certificate.
    """
    n, k = objective.n, int(budget)
    if not 0 < k <= n:
        raise ValueError(f"budget must be in 1..{n}")
    problem = relaxed_problem(objective, k)
    w0 = np.full(n, k / n) if w0 is None else np.asarray(w0, dtype=float)
    sol = minimize(problem, w0, method=method, **solver_options)
    if method != "newton" and polish:
        polished = minimize(problem, sol.x, method="newton", maxiter=0, bound=POLISH_BOUND)
        if polished.value <= sol.value + 1e-12 * abs(sol.value):
            sol.x, sol.value = polished.x, polished.value
            sol.iterations |= {f"polish_{k}": v for k, v in polished.iterations.items()}
            sol.counts = polished.counts
    w = sol.x
    return RelaxedDesign(w, objective.value(w), k, certify(objective, w, k, gtol=gtol, wtol=wtol), sol)
