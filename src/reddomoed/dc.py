"""Binary designs by the DC algorithm with a cardinality schedule, in the exact-penalty regime.

The budget is written as the difference-of-convex penalty rho (||w||_1 - |||w|||_kappa), where |||w|||_kappa is the sum
of the kappa largest entries (Gotoh, Takeda & Tono 2018). For rho above L = ||C_hat||_2 max_k ||R_k||_F^2, a bound on
the gradient of J, the penalty is exact, and each step of the DC algorithm (linearising -rho |||.|||_kappa at the
current weights) is the relaxed problem restricted to the kappa sensors of largest weight: convex, certified by
Theorem 3, and independent of rho (proofs in the accompanying manuscript). The method is therefore the cardinality
schedule

    T_0 = supp w_0,  kappa_0 = |T_0|,  kappa_{j+1} = max(k, floor(theta kappa_j)),
    T_{j+1} = the kappa_{j+1} largest weights of w_j within T_j (ties: smallest gradient),
    w_{j+1} = relaxed optimum over T_{j+1},

until kappa = k (the k sensors of T are the design) or a relaxed optimum is binary (then it is the best design within
its candidate set). The starting point w_0 is the relaxed optimum w* by default (dominant weights set to 1, redundant
ones to 0). Every T_{j+1} is in top_kappa(w_j): weights outside T_j are 0 and tie with the zero weights inside, and
breaking those ties within T_j is one of the admissible choices. The sets are therefore nested,
T_{j+1} c T_j c supp w_0, and DC never selects a sensor outside the support of its starting point; from w*, only
dominant and free sensors (Theorem 3). If w_j is optimal over T_j and T_{j+1} contains its support, w_j stays optimal
over T_{j+1}, and the step needs no solve. Likewise, from another starting point, a candidate set that contains the
support of the (certified) relaxed optimum w* over all sensors has w* as an optimum: w* is feasible there and no set
of fewer candidates can do better. Such a step takes w* without a solve (any optimum over T is an admissible DCA
iterate; the optimum is unique unless the free sensor Grams are linearly dependent).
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
                    start=None, method: str = "newton", gtol: float = 1e-6, wtol: float = 1e-8,
                    certify_design: bool = True, **solver_options) -> BinaryDesign:
    """Binary design with ``budget`` of the local sensors of ``objective`` by the DC cardinality schedule.

    ``theta`` in (0, 1) is the schedule factor (theta -> 0: rounding of the relaxed optimum; for kappa < 1 / (1 - theta)
    one candidate goes per step). ``method``, ``gtol``, ``wtol`` and ``solver_options`` go to
    :func:`reddomoed.solve_relaxed` for every restricted problem. ``start`` (weights in [0, 1] with sum at most
    ``budget``) replaces the relaxed optimum as starting point; ``relaxed`` is then only the bound. The result's
    ``path`` holds (kappa, weights) per step, ``steps`` the number of restricted problems solved and ``uncertified``
    the number of those not certified by Theorem 3. ``certify_design=False`` skips the certificate of the final design
    (one gradient over all sensors; the result's ``certificate`` is then None).
    """
    k = int(budget)
    if not 0.0 < theta < 1.0:
        raise ValueError("theta must lie in (0, 1)")
    opts = {"method": method, "gtol": gtol, "wtol": wtol} | solver_options
    if relaxed is None:
        relaxed = solve_relaxed(objective, k, **opts)
    n = objective.n
    if start is None:
        w, g, optimal = _cleaned(relaxed), relaxed.certificate.gradient, relaxed.optimal
        if relaxed.certificate.binary:
            return _finish(objective, np.flatnonzero(w), k, relaxed, True, 0, [(k, w)], gtol, wtol, 0,
                           certify_design)
    else:
        w = np.asarray(start, dtype=float).copy()
        if w.shape != (n,) or w.min() < 0.0 or w.max() > 1.0 or w.sum() > k * (1.0 + 1e-12):
            raise ValueError("start must lie in [0, 1]^n with sum at most budget")
        g, optimal = objective.gradient(w), False
    known = _cleaned(relaxed) if relaxed.optimal else None  # optimal over every candidate set containing its support
    known_support = None if known is None else np.flatnonzero(known > 0.0)
    cand = np.flatnonzero(w > 0.0)
    if cand.size < k:
        raise ValueError(f"the starting point has {cand.size} < {k} sensors in its support")
    origin = cand
    path, steps, uncertified, kappa = [(cand.size, w)], 0, 0, cand.size
    while True:
        kappa = max(k, int(np.floor(theta * kappa)))
        chosen = np.sort(cand[np.lexsort((g[cand], -w[cand]))[:kappa]])  # largest weights, ties by smallest gradient
        if kappa == k:
            break
        if optimal and np.count_nonzero(w[chosen]) == np.count_nonzero(w):  # T contains supp w: still optimal
            cand = chosen
            path.append((kappa, w))
            continue
        if known is not None and np.isin(known_support, chosen).all():  # T contains supp w*: w* is optimal over T
            w, g, optimal, cand = known, relaxed.certificate.gradient, True, chosen
            path.append((kappa, w))
            if relaxed.certificate.binary:
                chosen = np.flatnonzero(w)
                break
            continue
        sub = objective.restrict(off=np.setdiff1d(np.arange(n), chosen))
        rel = solve_relaxed(sub, k, w0=w[chosen], **opts)
        steps += 1
        uncertified += not rel.optimal
        optimal = rel.optimal
        w = np.zeros(n)
        w[chosen] = _cleaned(rel)
        cand = chosen
        path.append((kappa, w))
        if rel.certificate.binary:
            chosen = np.flatnonzero(w)
            break
        g = np.full(n, np.inf)  # only the candidates' entries are used: from the restricted objective (same values)
        g[chosen] = sub.gradient(w[chosen])
    if chosen.size != k:
        raise RuntimeError(f"DC schedule ended with {chosen.size} sensors for budget {k}")
    if np.setdiff1d(chosen, origin).size:
        raise RuntimeError("DC selected a sensor outside the support of its starting point")
    out = _finish(objective, chosen, k, relaxed, True, 0, path, gtol, wtol, steps, certify_design)
    out.uncertified = uncertified
    return out
