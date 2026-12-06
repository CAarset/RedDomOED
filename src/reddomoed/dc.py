"""Binary designs by the DC algorithm with a cardinality schedule, in the exact-penalty regime.

The budget is written as the difference-of-convex penalty rho (||w||_1 - |||w|||_kappa), where |||w|||_kappa is the sum
of the kappa largest entries (Gotoh, Takeda & Tono 2018). For rho above L = ||C_hat||_2 max_k ||R_k||_F^2, a bound on
the gradient of J, the penalty is exact, and each step of the DC algorithm (linearising -rho |||.|||_kappa at the
current weights) is the relaxed problem restricted to the kappa sensors of largest weight: convex, certified by
Theorem 3, and independent of rho (see the DC manuscript). The method is therefore the cardinality schedule

    kappa_0 = |supp w*|,  kappa_{j+1} = max(k, floor(theta kappa_j)),
    T_{j+1} = the kappa_{j+1} largest weights of w_j (ties: smallest gradient), w_{j+1} = relaxed optimum over T_{j+1},

until kappa = k (the k sensors of T are the design) or a relaxed optimum is binary (then it is the best design within
its candidate set). Sensors outside T keep weight 0 but compete for T through the tie-break by gradient.
"""

from __future__ import annotations

import numpy as np

from .binary import BinaryDesign, _finish
from .relaxed import RelaxedDesign, solve_relaxed

__all__ = ["dc_continuation", "dc_threshold"]


def dc_threshold(objective) -> float:
    """L = ||C_hat||_2 max_k ||R_k||_F^2: the penalty is exact for rho > L (Lemma 2 of the DC paper)."""
    f = objective.factors()
    norm_chat = float(np.linalg.eigvalsh(f["chat"])[-1])
    col = (f["r"] ** 2).sum(0)
    return norm_chat * float(np.bincount(f["sensors"], weights=col).max())


def _cleaned(rel: RelaxedDesign) -> np.ndarray:
    """The relaxed weights with the classification applied exactly (dominant 1, redundant 0), if it is certified;
    otherwise the weights as they are (a classification of a non-optimal point means nothing)."""
    w = rel.weights.copy()
    if not rel.optimal:
        return w
    w[rel.certificate.redundant] = 0.0
    w[rel.certificate.dominant] = 1.0
    return w


def dc_continuation(objective, budget: int, relaxed: RelaxedDesign | None = None, *, theta: float = 0.95,
                    method: str = "newton", gtol: float = 1e-6, wtol: float = 1e-8, **solver_options) -> BinaryDesign:
    """Binary design with ``budget`` of the local sensors of ``objective`` by the DC cardinality schedule.

    ``theta`` in (0, 1) is the schedule factor (theta -> 0: rounding of the relaxed optimum; for kappa < 1 / (1 - theta)
    one candidate goes per step). ``method``, ``gtol``, ``wtol`` and ``solver_options`` go to
    :func:`reddomoed.solve_relaxed` for every restricted problem. The result's ``path`` holds (kappa, weights) per
    step and ``steps`` the number of restricted problems solved.
    """
    k = int(budget)
    if not 0.0 < theta < 1.0:
        raise ValueError("theta must lie in (0, 1)")
    opts = {"method": method, "gtol": gtol, "wtol": wtol} | solver_options
    if relaxed is None:
        relaxed = solve_relaxed(objective, k, **opts)
    n = objective.n
    w, g = _cleaned(relaxed), relaxed.certificate.gradient
    path, steps = [(int(np.count_nonzero(w)), w)], 0
    if relaxed.certificate.binary:
        return _finish(objective, np.flatnonzero(w), k, relaxed, True, 0, path, gtol, wtol, 0)
    kappa = int(np.count_nonzero(w))
    while True:
        kappa = max(k, int(np.floor(theta * kappa)))
        chosen = np.sort(np.lexsort((g, -w))[:kappa])  # largest weights first, ties by smallest gradient
        if kappa == k:
            break
        rel = solve_relaxed(objective.restrict(off=np.setdiff1d(np.arange(n), chosen)), k, w0=w[chosen], **opts)
        steps += 1
        w = np.zeros(n)
        w[chosen] = _cleaned(rel)
        path.append((kappa, w))
        if rel.certificate.binary:
            chosen = np.flatnonzero(w)
            break
        g = objective.gradient(w)
    if chosen.size != k:
        raise RuntimeError(f"DC schedule ended with {chosen.size} sensors for budget {k}")
    return _finish(objective, chosen, k, relaxed, True, 0, path, gtol, wtol, steps)
