"""Global optimality certificate: the redundant-dominant classification (Theorem 3 of the paper).

For the relaxed budget-constrained problem  min J(w)  s.t. 0 <= w <= 1, sum(w) <= k  with J convex and C1, sort the
gradient at a feasible w ascending and let lambda be the smaller of its k-th entry and 0. Then w is a global minimiser
if and only if

    w_i = 1 for every i with grad_i < lambda   (dominant),
    w_i = 0 for every i with grad_i > lambda   (redundant),
    sum(w) = k if lambda < 0 (sum(w) <= k if lambda = 0),

while the sensors with grad_i = lambda (free) share the remaining budget: the theorem places no further condition on
their weights. These are the KKT conditions with lambda = -nu, nu >= 0 the multiplier of the budget. Under the paper's
Assumption 2 (a negative gradient in at least k sensors on the feasible set; for the A-optimal objective: at least k
informative sensors), lambda < 0 and the clamp at 0 is inactive; it extends the test to objectives for which the budget
need not be used up. For the A-optimal objective, all global optima share I + R W R^T (tr(X^-1 C) is strictly convex),
hence the gradient, lambda and this classification; the free weights are unique if no d != 0 on the free sensors has
sum(d) = 0 and sum_i d_i R_i R_i^T = 0. If exactly k sensors have grad_i <= lambda, the optimum is binary.
Equalities are tested with a relative tolerance ``gtol`` on the gradient and an absolute tolerance ``wtol`` on the
weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Certificate", "certify"]


@dataclass(frozen=True)
class Certificate:
    """Theorem 3 test of a design ``weights`` for a budget, with its redundant-dominant classification."""

    budget: int
    weights: np.ndarray
    gradient: np.ndarray
    threshold: float  # lambda: the budget-th smallest gradient entry, or 0 if that is positive
    dominant: np.ndarray  # gradient below the threshold: weight 1 in every optimum
    free: np.ndarray  # gradient tied with the threshold
    redundant: np.ndarray  # gradient above the threshold: weight 0 in every optimum
    violation: float  # largest violation of the optimality conditions (weights)
    optimal: bool

    @property
    def binary(self) -> bool:
        """The weights are certified optimal and the optimum is binary: no sensor outside the best ``budget`` ties
        with the threshold (for weights that are not optimal, the classification says nothing)."""
        return self.optimal and self.dominant.size + self.free.size == self.budget

    @property
    def spread(self) -> float:
        """Relative spread of the gradient over the free sensors (0 at an exact optimum)."""
        if self.free.size < 2:
            return 0.0
        g = self.gradient[self.free]
        return float((g.max() - g.min()) / max(abs(self.threshold), float(np.abs(g).max()), np.finfo(float).tiny))

    def summary(self) -> str:
        state = "globally optimal" if self.optimal else f"not optimal (violation {self.violation:.2e})"
        return (f"budget {self.budget}: {state}; {self.dominant.size} dominant, {self.free.size} free, "
                f"{self.redundant.size} redundant; threshold {self.threshold:.6e}")


def certify(objective, weights, budget: int, *, gtol: float = 1e-6, wtol: float = 1e-8) -> Certificate:
    """Test the global optimality of ``weights`` (local weights of ``objective``) for the relaxed problem."""
    w = np.asarray(weights, dtype=float)
    n = w.size
    k = int(budget)
    if not 0 < k <= n:
        raise ValueError(f"budget must be in 1..{n}")
    g = objective.gradient(w)
    lam = min(float(np.sort(g)[k - 1]), 0.0)
    tol = gtol * abs(lam)
    dominant = np.flatnonzero(g < lam - tol)
    redundant = np.flatnonzero(g > lam + tol)
    free = np.flatnonzero(np.abs(g - lam) <= tol)
    violation = max(
        float(np.max(1.0 - w[dominant], initial=0.0)),
        float(np.max(w[redundant], initial=0.0)),
        abs(float(w.sum()) - k) if lam < 0.0 else max(float(w.sum()) - k, 0.0),
        float(np.max(-w, initial=0.0)),
        float(np.max(w - 1.0, initial=0.0)),
    )
    return Certificate(k, w.copy(), g, lam, dominant, free, redundant, violation, violation <= wtol)
