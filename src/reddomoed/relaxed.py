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
                  polish: bool = True, screen: int | None = None, **solver_options) -> RelaxedDesign:
    """Global minimiser of the relaxed problem for the local sensors of ``objective``.

    ``w0`` warm-starts the solver (default: the budget spread uniformly); ``method`` is "newton" (torch-native,
    default) or a CasADi plugin ("ipopt", "sqpmethod", ...; see :func:`reddomoed.solvers.minimize`). After those,
    ``polish`` runs the active-set Newton method from their solution, which puts the weights exactly on their bounds
    and the free gradients into exact ties. ``gtol`` and ``wtol`` are the tolerances of the optimality certificate.

    ``screen`` (a number of sensors) solves over a working set instead of all sensors (:func:`_screened`): the same
    optimality conditions, for a fraction of the cost per iteration when the optimum has a small support.
    """
    n, k = objective.n, int(budget)
    if not 0 < k <= n:
        raise ValueError(f"budget must be in 1..{n}")
    if screen and 4 * int(screen) < n:
        return _screened(objective, k, w0, int(screen), method=method, gtol=gtol, wtol=wtol, polish=polish,
                         **solver_options)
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


# a sensor fixed outside the working set violates the optimality conditions if its gradient lies on the wrong side
# of the threshold by more than this, relative to the threshold (far tighter than a certificate's gtol)
SCREEN_MARGIN = 1e-9
SCREEN_ROUNDS = 50


def _screened(objective, k: int, w0, extra: int, *, gtol: float, wtol: float, **options) -> RelaxedDesign:
    """The relaxed problem over a working set W, with the other sensors fixed, until the fixings are optimal.

    Sort the gradient at ``w0``: W holds the sensors ranked k - ``extra`` to k + ``extra`` and those with a weight
    strictly between 0 and 1 (unless that is most of them, as for a constant ``w0``); the sensors ranked before W are
    fixed to 1, the others to 0. The optimum over W with these fixings is optimal over all sensors if and only if the
    fixings satisfy the optimality conditions with its threshold lambda (Theorem 3): every sensor fixed to 1 has
    gradient <= lambda, every sensor fixed to 0 gradient >= lambda. Otherwise, the (at most ``extra`` of each kind)
    most violating sensors join W, and the problem is solved again from the last weights. Each round costs one
    gradient over all sensors; the solver's iterations only involve the sensors of W (those fixed to 1 enter a
    constant part of the matrix, computed once per round).
    """
    n = objective.n
    w0 = np.full(n, k / n) if w0 is None else np.clip(np.asarray(w0, dtype=float), 0.0, 1.0)
    g = objective.gradient(w0)
    rank = np.empty(n, dtype=np.intp)
    rank[np.argsort(g, kind="stable")] = np.arange(n)
    work = (rank >= k - extra) & (rank < k + extra)
    frac = (w0 > 0.0) & (w0 < 1.0)
    if np.count_nonzero(frac) <= n // 4:
        work |= frac
    on = ~work & (rank < k)
    w, counts, iterations, rounds = np.where(on, 1.0, w0 * work), {}, {}, 0
    while rounds < SCREEN_ROUNDS:
        rounds += 1
        idx, fixed_on = np.flatnonzero(work), np.flatnonzero(on)
        sub = objective.restrict(on=fixed_on, off=np.flatnonzero(~work & ~on))
        rel = solve_relaxed(sub, k - fixed_on.size, w0=w[idx], gtol=gtol, wtol=wtol, **options)
        for key, val in rel.solution.counts.items():
            counts[key] = counts.get(key, 0) + val
        for key, val in rel.solution.iterations.items():
            iterations[key] = iterations.get(key, 0) + val
        w = on.astype(float)
        w[idx] = rel.weights
        cert = certify(objective, w, k, gtol=gtol, wtol=wtol)
        g, lam = cert.gradient, rel.certificate.threshold
        margin = SCREEN_MARGIN * abs(lam)
        low = np.flatnonzero(~work & ~on & (g < lam - margin))  # fixed to 0, should be on or tied
        high = np.flatnonzero(on & (g > lam + margin))  # fixed to 1, should be off or tied
        if not (low.size or high.size) or not rel.optimal:
            break
        low = low[np.argsort(g[low], kind="stable")[:extra]]
        high = high[np.argsort(-g[high], kind="stable")[:extra]]
        work[low] = work[high] = True
        on[high] = False
    iterations |= {"screen_rounds": rounds, "working_set": int(work.sum()), "fixed_on": int(on.sum())}
    sol = Solution(w, rel.solution.value, rel.solution.method, iterations, counts, rel.solution.status)
    return RelaxedDesign(w, objective.value(w), k, cert, sol)
