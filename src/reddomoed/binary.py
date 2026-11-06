"""Binary designs by p-continuation from the relaxed optimum (Algorithm 1 of the paper).

The budget constraint sum(w^p) <= k with p -> 0 approaches the cardinality constraint |{w > 0}| <= k. In the
variables z = w^p it is linear again:  min J(z^(1/p))  s.t. 0 <= z <= 1, sum(z) <= k. Starting from the relaxed
optimum (p = 1), with its dominant sensors fixed on and redundant sensors fixed off (Theorem 3: they are the same in
every global optimum), p is decreased geometrically. Each subproblem starts from the previous solution z: its
weights z^(1/p) are then slightly smaller than before, which drives undecided sensors to 0 gradually (on test
problems this finds better designs than restarting from the previous weights, z = w^p). A sensor whose weight
vanishes is switched off for good (the gradient in z vanishes there), until exactly k sensors remain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .certificate import Certificate, certify
from .relaxed import RelaxedDesign, solve_relaxed
from .solvers import Problem, minimize

__all__ = ["BinaryDesign", "p_continuation", "power_problem"]


@dataclass
class BinaryDesign:
    """A design of exactly ``budget`` sensors."""

    sensors: np.ndarray  # local sensors of the objective that are on
    value: float
    budget: int
    certificate: Certificate  # certified = globally optimal over all designs in [0, 1]^n with this budget
    relaxed: RelaxedDesign | None = None  # lower bound
    success: bool = True  # False: the continuation lost sensors in every pass; the design is a rounding
    passes: int = 0
    path: list = field(default_factory=list)  # (p, local weights) along the successful (or last) pass

    @property
    def certified(self) -> bool:
        return self.certificate.optimal

    @property
    def gap(self) -> float:
        """Upper bound for the suboptimality: value minus the relaxed optimum (>= 0)."""
        return np.nan if self.relaxed is None else self.value - self.relaxed.value


def p_continuation(objective, budget: int, relaxed: RelaxedDesign | None = None, *, delta: float = 0.1,
                   p_min: float = 1e-2, passes: int = 5, vanish: float = 1e-15, method: str = "newton",
                   gtol: float = 1e-6, wtol: float = 1e-8, **solver_options) -> BinaryDesign:
    """Binary design with ``budget`` of the local sensors of ``objective`` by p-continuation.

    Each pass multiplies p by (1 - ``delta``) until ``p_min``; a pass that switches off too many sensors (or ends
    with more than ``budget`` left) is repeated with ``delta`` and ``p_min`` halved, at most ``passes`` times. If
    every pass fails, the result rounds the last weights (``success=False``). ``method`` and ``solver_options``
    select the solver of the subproblems (see :func:`reddomoed.solvers.minimize`).
    """
    k = int(budget)
    if relaxed is None:
        relaxed = solve_relaxed(objective, k, method=method, gtol=gtol, wtol=wtol)
    cert = relaxed.certificate
    dom, red, free = cert.dominant, cert.redundant, cert.free
    if cert.binary:  # the relaxed optimum is binary (Theorem 3, strict gap): certified globally optimal
        chosen = np.sort(np.concatenate([dom, free]))
        return _finish(objective, chosen, k, relaxed, True, 0, [(1.0, relaxed.weights)], gtol, wtol)

    sub = objective.restrict(on=dom, off=red)  # local sensors of sub = free (in order)
    # the subproblems need not be solved to machine precision (their exponents 1/p amplify rounding)
    options = ({"gtol": 1e-10} if method == "newton" else {"tol": 1e-10}) | solver_options
    c = k - dom.size
    start = relaxed.weights[free]
    path, w_last = [], relaxed.weights
    for npass in range(1, passes + 1):
        cur, active, z, p = sub, np.arange(free.size), start.copy(), 1.0
        path = [(1.0, relaxed.weights)]
        outcome = None
        while p > p_min:
            p *= 1.0 - delta
            z = minimize(power_problem(cur, p, c), z, method=method, **options).x
            w = z ** (1.0 / p)
            gone = w < vanish
            if gone.any():
                cur = cur.restrict(off=np.flatnonzero(gone))
                active, w, z = active[~gone], w[~gone], z[~gone]
            full = np.zeros(objective.n)
            full[dom] = 1.0
            full[free[active]] = w
            path.append((p, full))
            if active.size <= c:
                outcome = "binary" if active.size == c else "lost"
                break
        w_last = path[-1][1]
        if outcome == "binary":
            chosen = np.sort(np.concatenate([dom, free[active]]))
            return _finish(objective, chosen, k, relaxed, True, npass, path, gtol, wtol)
        delta, p_min = delta / 2, p_min / 2
    chosen = np.sort(np.argsort(-w_last, kind="stable")[:k])
    return _finish(objective, chosen, k, relaxed, False, passes, path, gtol, wtol)


def power_problem(objective, p: float, budget: float) -> Problem:
    """min J(z^(1/p)) over 0 <= z <= 1, sum(z) <= budget, with the chain-rule gradient and Hessian:
    with q = 1/p and w = z^q, grad = q z^(q-1) grad J(w), Hessian = D H(w) D + diag(q (q-1) z^(q-2) grad J(w)),
    D = diag(q z^(q-1))."""
    q = 1.0 / p

    def fg(z):
        z = np.clip(z, 0.0, 1.0)
        v, g = objective.value_and_gradient(z**q)
        return v, g * q * z ** (q - 1.0)

    def hess(z, subset):
        z = np.clip(z, 0.0, 1.0)
        w = z**q
        g = objective.gradient(w)[subset]
        zs = z[subset]
        d = q * zs ** (q - 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            extra = np.nan_to_num(q * (q - 1.0) * zs ** (q - 2.0) * g, nan=0.0, posinf=0.0, neginf=0.0)
        return d[:, None] * objective.hessian(w, subset) * d[None, :] + np.diag(extra)

    return Problem(objective.n, float(budget), fg, hess, convex=False)


def _finish(objective, chosen, k, relaxed, success, passes, path, gtol, wtol):
    w = objective.indicator(chosen)
    cert = certify(objective, w, k, gtol=gtol, wtol=wtol)
    return BinaryDesign(np.asarray(chosen, dtype=np.intp), objective.value(w), k, cert, relaxed, success, passes,
                        path)
