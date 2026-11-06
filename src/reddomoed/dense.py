"""The A-optimal objective without the low-rank factorisation: dense, full-rank, textbook formulas.

In whitened prior coordinates (C0 = C C^T on the N free dofs), with B = C^T G^T Gamma^-1/2 (N x m) and
C_full = C^T M C (N x N), the posterior covariance of a design w is C (I + B W B^T)^-1 C^T, so with
A_w = I + B W B^T

    J(w)        = tr(A_w^-1 C_full) - tr(C_full)
    dJ/dw_k     = - sum_{i in rows(k)} b_i^T E b_i,                 E = A_w^-1 C_full A_w^-1
    (H v)_k     = 2 sum_{i in rows(k)} b_i^T A_w^-1 V E b_i,         V = B D_v B^T

(the derivative of the posterior covariance, dA_w^-1[v] = -A_w^-1 V A_w^-1). Everything is formed explicitly, with
an explicit inverse of A_w: O(N^3 + N^2 m) per design. This is the reference for :class:`reddomoed.AOptimal`, which
evaluates the same objective in the l-dimensional range of B (B = Q R, l = rank of B): the two agree exactly when
the factorisation is exact (:meth:`DenseAOptimal.low_rank`).
"""

from __future__ import annotations

import numpy as np
import torch

from .objective import AOptimal

__all__ = ["DenseAOptimal"]


class DenseAOptimal:
    """A-optimal objective J(w) = tr C_post(w) - tr C0 in the full parameter space (dense; a reference).

    ``b``: B = C^T G^T Gamma^-1/2 (N x m, whitened and prior-preconditioned observation functionals), ``chat``:
    C^T M C (N x N), ``sensors``: the sensor of every observation, ``noise_scale``: multiplies every noise variance.
    """

    def __init__(self, b, chat, sensors=None, *, noise_scale: float = 1.0, device="cpu"):
        self.device = torch.device(device)
        b = np.asarray(b, dtype=float)
        m = b.shape[1]
        rows = np.arange(m) if sensors is None else np.asarray(sensors, dtype=np.intp)
        if rows.shape != (m,):
            raise ValueError(f"sensors needs one entry per observation ({m})")
        self.n = int(rows.max()) + 1
        self._b = self._t(b / np.sqrt(noise_scale))
        self._chat = self._t(0.5 * (chat + chat.T))
        self._trace = float(np.trace(chat))
        self._rows = rows
        self._rows_t = torch.as_tensor(rows, dtype=torch.long, device=self.device)
        self._cache = None

    @classmethod
    def from_observations(cls, observations, sensors=None, *, noise_scale: float = 1.0, device="cpu"):
        """The dense objective of ngsrng observations (exact prior covariance on the free dofs: N^2 numbers)."""
        from ngsrng.reference import exact_covariance

        obs = observations
        if obs.correlated_noise:
            raise ValueError("design weights need uncorrelated noise")
        c = np.linalg.cholesky(exact_covariance(obs.prior))
        g = obs.G_free.toarray() if hasattr(obs.G_free, "toarray") else np.asarray(obs.G_free)
        b = c.T @ (g / obs.noise_std[:, None]).T
        mass = obs.prior.space.mass_free
        return cls(b, c.T @ (mass @ c), sensors, noise_scale=noise_scale, device=device)

    @classmethod
    def synthetic(cls, n_params: int, n_sensors: int, per_sensor: int, *, decay: float = 12.0, seed: int = 0,
                  device="cpu"):
        """A random problem with the structure of a smoothing forward map: B with singular values decaying like
        exp(-j / decay) (a numerical rank of about 28 decay at 1e-12), C_full with eigenvalues (1 + j)^-2, and
        ``per_sensor`` observations per sensor (rows blocked by observation, as in the paper)."""
        rng = np.random.default_rng(seed)
        m = n_sensors * per_sensor
        k = min(n_params, m)
        u, _ = np.linalg.qr(rng.standard_normal((n_params, k)))
        v, _ = np.linalg.qr(rng.standard_normal((m, k)))
        b = (u * (1e3 * np.exp(-np.arange(k) / decay))) @ v.T
        q, _ = np.linalg.qr(rng.standard_normal((n_params, n_params)))
        chat = (q * (1.0 / (1.0 + np.arange(n_params)) ** 2)) @ q.T
        return cls(b, chat, np.tile(np.arange(n_sensors), per_sensor), device=device)

    def low_rank(self, rtol: float = 1e-12, **options) -> AOptimal:
        """The same objective as :class:`reddomoed.AOptimal` from the SVD B = Q R (directions with singular value
        below ``rtol`` times the largest dropped): R = diag(s) V^T, C_hat = Q^T C_full Q. ``options`` go to
        :meth:`AOptimal.from_factors` (e.g. ``gram``)."""
        u, s, vt = torch.linalg.svd(self._b, full_matrices=False)
        keep = s > rtol * s[0]
        q = u[:, keep]
        r = (s[keep, None] * vt[keep]).cpu().numpy()
        chat = (q.T @ self._chat @ q).cpu().numpy()
        return AOptimal.from_factors(r, chat, self._rows, device=options.pop("device", self.device), **options)

    @property
    def params(self) -> int:
        """Number of parameters N."""
        return self._b.shape[0]

    def exact(self, w, v, dps: int = 50) -> tuple[float, np.ndarray, np.ndarray]:
        """J(w), its gradient and H(w) v in ``dps``-digit arithmetic (mpmath; for small problems: O(N^3) operations
        on multiprecision numbers). A reference for the accuracy of the floating-point formulas."""
        import mpmath

        with mpmath.workdps(dps):
            b = mpmath.matrix(self._b.cpu().numpy().tolist())
            c = mpmath.matrix(self._chat.cpu().numpy().tolist())
            nn, m = b.rows, b.cols
            wr = [mpmath.mpf(float(w[k])) for k in self._rows]
            vr = [mpmath.mpf(float(v[k])) for k in self._rows]
            ainv = mpmath.inverse(mpmath.eye(nn) + b * mpmath.diag(wr) * b.T)
            e = ainv * c * ainv
            t = ainv * (b * mpmath.diag(vr) * b.T) * e
            value = sum(ainv[i, j] * c[j, i] for i in range(nn) for j in range(nn)) - sum(c[i, i] for i in range(nn))
            g, hv = np.zeros(self.n), np.zeros(self.n)
            for i in range(m):
                col = b[:, i]
                g[self._rows[i]] -= float((col.T * e * col)[0])
                hv[self._rows[i]] += float(2 * (col.T * t * col)[0])
        return float(value), g, hv

    def _t(self, x) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device=self.device)

    def _sum_rows(self, values: torch.Tensor) -> np.ndarray:
        out = torch.zeros(self.n, dtype=torch.float64, device=self.device)
        return out.index_add_(0, self._rows_t, values).cpu().numpy()

    def _state(self, w):
        """A_w^-1 (explicit inverse) and E = A_w^-1 C_full A_w^-1, cached for the last w."""
        w = np.asarray(w, dtype=float)
        if self._cache is None or not np.array_equal(self._cache[0], w):
            wr = self._t(w)[self._rows_t]
            a = torch.eye(self._b.shape[0], dtype=torch.float64, device=self.device) + (self._b * wr) @ self._b.T
            ainv = torch.linalg.inv(a)
            self._cache = (w.copy(), ainv, ainv @ self._chat @ ainv)
        return self._cache[1], self._cache[2]

    def value(self, w) -> float:
        ainv, _ = self._state(w)
        return float((ainv * self._chat).sum()) - self._trace

    def gradient(self, w) -> np.ndarray:
        _, e = self._state(w)
        return -self._sum_rows((self._b * (e @ self._b)).sum(0))

    def hessp(self, w, v) -> np.ndarray:
        ainv, e = self._state(w)
        vr = self._t(np.asarray(v, dtype=float))[self._rows_t]
        t = ainv @ ((self._b * vr) @ self._b.T) @ e
        return 2.0 * self._sum_rows((self._b * (0.5 * (t + t.T) @ self._b)).sum(0))
