"""Exact factorisation of dense observations through their Gram matrix, for parameter spaces of a few thousand dofs.

ngsrng's :class:`ngsrng.LinearObservations` factorises the whitened, prior-preconditioned forward map F = G L by a
randomised sketch that holds G, its whitened copy and the sketch blocks in memory. When there are many observations
per sensor (e.g. several frequencies), G (m x n) is the largest object of the problem, while the parameter space is
small enough for dense n x n algebra. Then the factorisation follows exactly, and in one pass over G at a time, from
the Gram matrix G^T G and the dense prior precision P (free dofs): with the generalised eigenvectors

    G^T G v_i = lam_i P v_i,    V^T P V = I,

the eigenvectors of F^T F = L^T G^T G L are Q = L^-1 V (orthonormal), so that

    L Q = V,    R = Q^T F^T = (G V)^T / sqrt(noise),    singular values sqrt(lam_i / noise),

the same factorisation, in the same basis (rows of R orthogonal with decreasing norms), as ngsrng's. Directions with
lam_i / noise <= ``tol`` are dropped: each changes no posterior variance by more than ``tol`` times its prior variance.
"""

from __future__ import annotations

import ngsrng
import numpy as np
import scipy.linalg as sl
import torch

__all__ = ["GramObservations", "dense_precision", "gram"]


def dense_precision(prior) -> np.ndarray:
    """The prior precision P on the free dofs as a dense symmetric matrix (nfree x nfree)."""
    n = len(prior.space.free)
    p = prior.apply_precision(torch.eye(n, dtype=torch.float64)).cpu().numpy()
    return 0.5 * (p + p.T)


def _free_columns(block, free, ndof):
    return block if len(free) == ndof else np.asarray(block)[:, free]


def gram(blocks, free=None) -> np.ndarray:
    """G^T G from the row blocks of G (restricted to the columns ``free``; None: all)."""
    out = None
    for b in blocks:
        b = b if free is None else _free_columns(b, free, b.shape[1])
        g = b.T @ b
        out = g if out is None else out + g
    return 0.5 * (out + out.T)


class GramObservations:
    """Observations y = G s + e of an ngsrng prior, with white noise of variance ``noise``, factorised exactly through
    G^T G (see the module docstring).

    ``blocks``: the row blocks of G (m_i x ndof arrays or memory maps, stacked in order), read twice (for G^T G, unless
    ``gram`` is given, and for R) and kept for :meth:`rows`. ``gram`` (G^T G on the free dofs) and ``precision``
    (:func:`dense_precision`) can be passed when already computed.

    Provides what :class:`reddomoed.AOptimal` uses of a factorised :class:`ngsrng.LinearObservations`: ``R``,
    ``singular_values``, ``lq()``, ``prior``, ``correlated_noise``, :meth:`posterior_update` and
    :meth:`local_covariance` (pointwise variance maps and traces: the prior's exact local covariance plus the exact
    low-rank update).
    """

    correlated_noise = False

    def __init__(self, prior, blocks, *, noise: float = 1.0, tol: float = 1e-10, gram=None, precision=None):
        if not np.isscalar(noise) or noise <= 0:
            raise ValueError("noise must be a positive variance (white noise)")
        self.prior, self.noise, self.tol = prior, float(noise), float(tol)
        self.blocks = list(blocks)
        self.free = np.asarray(prior.space.free)
        self.ndof = self.blocks[0].shape[1]
        self.precision = dense_precision(prior) if precision is None else np.asarray(precision, dtype=float)
        self.gram = globals()["gram"](self.blocks, self.free) if gram is None else np.asarray(gram, dtype=float)
        lam, v = sl.eigh(self.gram, self.precision)
        lam, v = np.clip(lam[::-1], 0.0, None), v[:, ::-1]
        #: tr(C0 G^T G): the summed prior variance of all observations
        self.data_variance_total = float(lam.sum())
        keep = lam / self.noise > self.tol
        self._v = np.ascontiguousarray(v[:, keep])
        self.sv = np.sqrt(lam[keep] / self.noise)
        self.r = np.hstack([(_free_columns(b, self.free, self.ndof) @ self._v).T for b in self.blocks])
        self.r /= np.sqrt(self.noise)
        self.m = self.r.shape[1]
        self._gram_v = None

    @property
    def R(self) -> np.ndarray:  # noqa: N802 - the matrix of F^T = Q R
        """R (rank x m) of F^T = Q R: rows orthogonal, norms ``singular_values``."""
        return self.r

    @property
    def singular_values(self) -> np.ndarray:
        return self.sv

    @property
    def rank(self) -> int:
        return self.sv.size

    def lq(self) -> np.ndarray:
        """L Q = V (nfree x rank): the kept generalised eigenvectors, V^T P V = I."""
        return self._v

    def rows(self, index) -> np.ndarray:
        """The rows ``index`` of G (all columns), gathered from the blocks."""
        index = np.asarray(index)
        out, start = [], 0
        for b in self.blocks:
            sel = index[(index >= start) & (index < start + b.shape[0])] - start
            if sel.size:
                out.append(np.asarray(b[sel]))
            start += b.shape[0]
        return np.vstack(out) if out else np.zeros((0, self.ndof))

    def posterior_update(self, noise_scaling=None):
        """(U, D) with Sigma_post = Sigma0 + U D U^T (free dofs), U = V, D = (I + R S R^T)^-1 - I, S =
        diag(noise_scaling) (as :meth:`ngsrng.LinearObservations.posterior_update`; from the SVD of R S^1/2, which
        keeps the weakly informed directions accurate)."""
        sc = np.ones(self.m) if noise_scaling is None else np.asarray(noise_scaling, dtype=float)
        if sc.shape != (self.m,) or (sc < 0).any():
            raise ValueError("noise_scaling must be a non-negative vector with one entry per observation")
        u, t, _ = np.linalg.svd(self.r * np.sqrt(sc)[None, :], full_matrices=False)
        return self._v, (u * (-(t**2) / (1.0 + t**2))) @ u.T

    def update_gram(self) -> np.ndarray:
        """V^T M V (rank x rank, M the mass matrix on the free dofs), computed once."""
        if self._gram_v is None:
            g = self._v.T @ (self.prior.space.mass_free @ self._v)
            self._gram_v = 0.5 * (g + g.T)
        return self._gram_v

    def local_covariance(self, noise_scaling=None, prior_method="selinv", **prior_options):
        """The posterior covariance on element-local dof pairs (:class:`ngsrng.LocalCovariance`): the prior's
        (:func:`ngsrng.local_covariance` with ``prior_method``, cached on the prior) plus the exact update."""
        base = ngsrng.local_covariance(self.prior, prior_method, **prior_options)
        return base.plus([self.posterior_update(noise_scaling)], method=f"{base.method} + Gram update",
                         grams=[self.update_gram()])

    def posterior(self, *args, **kwargs):
        raise NotImplementedError("GramObservations has no sampled posteriors; form the posterior mean from G itself "
                                  "(e.g. rows() and precision)")
