"""Binary designs by p-continuation from the relaxed optimum (Algorithm 1 of the paper).

The budget constraint sum(w^p) <= k with p -> 0 approaches the cardinality constraint |{w > 0}| <= k. In the
variables z = w^p it is linear again:  min J(z^(1/p))  s.t. 0 <= z <= 1, sum(z) <= k. Starting from the relaxed
optimum (p = 1), with its dominant sensors fixed on and redundant sensors fixed off (Theorem 3: they are the same in
every global optimum), p is decreased geometrically, and only the free sensors that are still undecided enter each
subproblem. Each subproblem starts from the previous solution z (Algorithm 1 restarts from z = w^p instead; on test
problems both give the same designs in nearly all cases).

A sensor whose weight w = z^(1/p) vanishes is switched off for good: its gradient in z, which carries the factor
z^(1/p - 1), vanishes as well, so the continuation cannot revive it, while it may still hold budget in z. Switching off
never leaves fewer free sensors than the remaining budget k - (number of dominant sensors): if more weights vanish in
one step than there are sensors to spare, those with the smallest weights go first. The continuation therefore ends
exactly when k sensors remain; if it has not by ``p_min`` in any pass, no design is returned (with a warning) rather
than a rounding of the weights.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .certificate import Certificate, certify
from .relaxed import RelaxedDesign, solve_relaxed
from .solvers import Problem, minimize

__all__ = ["BinaryDesign", "p_continuation", "power_problem", "switch_off"]


@dataclass
class BinaryDesign:
    """A design of exactly ``budget`` sensors, or, if ``success`` is False, the state where the continuation stopped:
    then ``sensors`` and ``certificate`` are None, ``value`` is NaN and ``remaining`` holds the undecided sensors."""

    sensors: np.ndarray | None  # local sensors of the objective that are on
    value: float
    budget: int
    certificate: Certificate | None  # certified = globally optimal over all designs in [0, 1]^n with this budget
    relaxed: RelaxedDesign | None = None  # lower bound
    success: bool = True
    passes: int = 0
    path: list = field(default_factory=list)  # (p, local weights) along the successful (or last) pass
    remaining: np.ndarray | None = None  # failure only: sensors on or undecided at the end of the last pass
    steps: int = 0  # subproblems solved (all passes)
    uncertified: int = 0  # DC only: restricted relaxed problems not certified by Theorem 3

    @property
    def certified(self) -> bool:
        return self.certificate is not None and self.certificate.optimal

    @property
    def gap(self) -> float:
        """Upper bound for the suboptimality: value minus the relaxed optimum (>= 0)."""
        return np.nan if self.relaxed is None else self.value - self.relaxed.value


def p_continuation(objective, budget: int, relaxed: RelaxedDesign | None = None, *, delta: float = 0.1,
                   p_min: float = 1e-2, passes: int = 5, vanish: float = 1e-15, method: str = "newton",
                   gtol: float = 1e-6, wtol: float = 1e-8, certify_design: bool = True,
                   **solver_options) -> BinaryDesign:
    """Binary design with ``budget`` of the local sensors of ``objective`` by p-continuation.

    Each pass multiplies p by (1 - ``delta``) until ``p_min``, switching off sensors whose weight drops below
    ``vanish``; a pass that ends with more than ``budget`` sensors is repeated with ``delta`` and ``p_min`` halved, at
    most ``passes`` times. If every pass fails, a RuntimeWarning is issued and the result has ``success=False`` and no
    design (see :class:`BinaryDesign`). ``method`` and ``solver_options`` select the solver of the subproblems (see
    :func:`reddomoed.solvers.minimize`). ``certify_design=False`` skips the certificate of the final design (one
    gradient over all sensors).
    """
    k = int(budget)
    if relaxed is None:
        relaxed = solve_relaxed(objective, k, method=method, gtol=gtol, wtol=wtol)
    cert = relaxed.certificate
    dom, red, free = cert.dominant, cert.redundant, cert.free
    if cert.binary:  # the relaxed optimum is binary (Theorem 3, strict gap): certified globally optimal
        chosen = np.sort(np.concatenate([dom, free]))
        return _finish(objective, chosen, k, relaxed, True, 0, [(1.0, relaxed.weights)], gtol, wtol, 0,
                       certify_design)

    sub = objective.restrict(on=dom, off=red)  # local sensors of sub = free (in order)
    # the subproblems need not be solved to machine precision (their exponents 1/p amplify rounding)
    options = {"tol": 1e-10} | solver_options
    c = k - dom.size
    start = relaxed.weights[free]
    path, steps = [], 0
    for npass in range(1, passes + 1):
        cur, active, z, p = sub, np.arange(free.size), start.copy(), 1.0
        path = [(1.0, relaxed.weights)]
        while p > p_min and active.size > c:
            p *= 1.0 - delta
            z = minimize(power_problem(cur, p, c), z, method=method, **options).x
            steps += 1
            w = z ** (1.0 / p)
            gone = switch_off(w, c, vanish)
            if gone.any():
                cur = cur.restrict(off=np.flatnonzero(gone))
                active, w, z = active[~gone], w[~gone], z[~gone]
            full = np.zeros(objective.n)
            full[dom] = 1.0
            full[free[active]] = w
            path.append((p, full))
        if active.size == c:
            chosen = np.sort(np.concatenate([dom, free[active]]))
            return _finish(objective, chosen, k, relaxed, True, npass, path, gtol, wtol, steps, certify_design)
        delta, p_min = delta / 2, p_min / 2
    remaining = np.sort(np.concatenate([dom, free[active]]))
    warnings.warn(f"p-continuation for budget {k}: {remaining.size} sensors still undecided at p = {p:.3g} after "
                  f"{passes} passes; no binary design returned", RuntimeWarning, stacklevel=2)
    return BinaryDesign(None, np.nan, k, None, relaxed, False, passes, path, remaining, steps)


def switch_off(w: np.ndarray, keep: int, vanish: float) -> np.ndarray:
    """Mask of the weights below ``vanish`` to switch off, leaving at least ``keep`` sensors: if more vanish than can
    be spared, the smallest go first (ties: the later index)."""
    gone = w < vanish
    spare = w.size - keep
    if np.count_nonzero(gone) > spare:
        idx = np.flatnonzero(gone)
        order = np.lexsort((-idx, w[idx]))  # ascending weight, then descending index
        gone[:] = False
        gone[idx[order[:max(spare, 0)]]] = True
    return gone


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


def _finish(objective, chosen, k, relaxed, success, passes, path, gtol, wtol, steps, certify_design=True):
    w = objective.indicator(chosen)
    cert = certify(objective, w, k, gtol=gtol, wtol=wtol) if certify_design else None
    return BinaryDesign(np.asarray(chosen, dtype=np.intp), objective.value(w), k, cert, relaxed, success, passes,
                        path, None, steps)
