"""The A-optimal objective over sensor weights, evaluated on ngsrng's low-rank factorisation.

For a Gaussian prior N(m0, C0) and observations y = G f + e, e ~ N(0, Gamma) with Gamma diagonal, design weights
w_k in [0, 1] scale the noise precision of every observation made by sensor k. ngsrng factorises the prior-
preconditioned, whitened adjoint once, F^T = L^T G^T Gamma^-1/2 = Q R with C0 = L L^T (Q orthonormal, R of size
l x m), independently of w. With L_w = I + R W R^T and C_hat = (L Q)^T M (L Q) (M the mass matrix, so all traces are
L2 traces of covariance operators):

    J(w) = tr C_post(w) - tr C0 = tr(L_w^-1 C_hat) - tr(C_hat)                       (trace-free objective)
    dJ/dw_k = - sum_{i in rows(k)} |C_hat^1/2 L_w^-1 r_i|^2
    d2J/dw_k dw_l = 2 sum_{i in rows(k), j in rows(l)} (r_i^T L_w^-1 r_j) (r_i^T L_w^-1 C_hat L_w^-1 r_j)

(Aarset, Inverse Problems 41 065013, 2025, Theorems 8 and 17). Only L_w depends on w: one evaluation costs one
l x l Cholesky factorisation and two products with R, done in float64 torch on the prior's device (a GPU if the
prior runs on one); weights and results are NumPy arrays.
"""

from __future__ import annotations

import copy

import ngsrng
import numpy as np
import torch

__all__ = ["AOptimal"]

HESSIAN_BLOCK = 1 << 24  # entries of the observation-pair blocks of a Hessian (128 MB)


class AOptimal:
    """A-optimal design objective J(w) = tr C_post(w) - tr C0 over sensor weights w in [0, 1]^n.

    Parameters
    ----------
    observations : ngsrng.LinearObservations
        Factorised observations (``factorize=True``; ``rank=None`` exact, ``rank=k`` randomised) with uncorrelated
        noise. Its noise variances define the noise of a sensor with weight 1.
    sensors : array of int, optional
        The sensor making each observation (one entry per row of the observation operator, values 0..n-1). Default:
        one sensor per observation.
    noise_scale : float
        Multiplies every noise variance (a uniform noise level costs nothing: it rescales R).
    rtol : float
        Drop factorisation directions with singular value below ``rtol`` times the largest (0 keeps all).
    device : torch device, optional
        Where the design linear algebra runs (default: the prior's device).

    Weights are local to the design variables: :meth:`restrict` fixes sensors to 1 (always on) or 0 (off) and returns
    the objective over the remaining ones; :meth:`expand` maps local weights back to all sensors. Values are always
    those of the full problem.
    """

    def __init__(self, observations, sensors=None, *, noise_scale: float = 1.0, rtol: float = 0.0, device=None):
        obs = observations
        if not hasattr(obs, "R"):
            raise ValueError("observations must be factorised (LinearObservations(..., factorize=True))")
        if obs.correlated_noise:
            raise ValueError("design weights need uncorrelated noise (a noise variance per observation)")
        keep = obs.singular_values > rtol * obs.singular_values.max()
        lq = obs.lq()[:, keep]  # L Q: noise-space directions mapped to FE coefficients (free dofs)
        chat = lq.T @ (obs.prior.space.mass_free @ lq)
        self._setup(obs.R[keep], chat, sensors, noise_scale,
                    device if device is not None else getattr(obs.prior, "device", "cpu"))
        self.observations = obs
        self._lq = lq

    @classmethod
    def from_factors(cls, r, chat, sensors=None, *, noise_scale: float = 1.0, device="cpu") -> AOptimal:
        """The objective from precomputed factors: R (l x m) of the whitened adjoint F^T = Q R and C_hat (l x l).

        For factorisations made elsewhere, and for synthetic problems. Without the ngsrng observations there are no
        posteriors, variance maps or prior trace; everything else works.
        """
        obj = cls.__new__(cls)
        obj._setup(np.asarray(r, dtype=float), np.asarray(chat, dtype=float), sensors, noise_scale, device)
        obj.observations, obj._lq = None, None
        return obj

    def factors(self) -> dict:
        """The factors of the objective over its design variables: ``AOptimal.from_factors(**J.factors())`` rebuilds
        it (R already includes the noise scale). For objectives without sensors fixed on."""
        if self._base is not None:
            raise ValueError("an objective with sensors fixed on has no plain factors")
        return {"r": self._r.cpu().numpy(), "chat": (self._half.T @ self._half).cpu().numpy(),
                "sensors": self._rows.copy()}

    def _setup(self, r, chat, sensors, noise_scale, device):
        if noise_scale <= 0:
            raise ValueError("noise_scale must be positive")
        m = r.shape[1]
        rows = np.arange(m) if sensors is None else np.asarray(sensors, dtype=np.intp)
        if rows.shape != (m,):
            raise ValueError(f"sensors needs one entry per observation ({m})")
        n = int(rows.max()) + 1
        if rows.min() < 0 or np.bincount(rows, minlength=n).min() == 0:
            raise ValueError("sensors must number the sensors 0..n-1, each making at least one observation")
        self.device = torch.device(device)
        chat = 0.5 * (chat + chat.T)
        lam, vec = np.linalg.eigh(chat)
        self.noise_scale = float(noise_scale)
        self.n_sensors = n  # all sensors (fixed and free)
        self._half = self._t(np.sqrt(np.clip(lam, 0.0, None))[:, None] * vec.T)  # S with S^T S = C_hat
        self._trace_chat = float(np.trace(chat))
        self._r = self._t(r / np.sqrt(noise_scale))  # columns of the free sensors' observations
        self._sensor_of_row = rows  # global sensor of every observation
        self._set_rows(rows)  # local sensor of each column of _r
        self._index = np.arange(n)  # global number of each local sensor
        self._ones = np.zeros(0, dtype=np.intp)  # global sensors fixed to 1
        self._base = None  # I + R_ones R_ones^T (None: identity)
        self._cache = None
        self._prior_local = None

    def _t(self, x) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device=self.device)

    def _set_rows(self, rows):
        self._rows = rows
        self._rows_t = torch.as_tensor(rows, dtype=torch.long, device=self.device)

    def _lw0(self) -> torch.Tensor:
        return torch.eye(self.rank, dtype=torch.float64, device=self.device) if self._base is None else self._base

    def _sum_rows(self, values: torch.Tensor) -> np.ndarray:
        """Sum per-observation values over the observations of each sensor."""
        out = torch.zeros(self.n, dtype=torch.float64, device=self.device)
        return out.index_add_(0, self._rows_t, values).cpu().numpy()

    # ------------------------------------------------------------------------------------------------ structure
    @property
    def n(self) -> int:
        """Number of design variables (free sensors)."""
        return self._index.size

    @property
    def rank(self) -> int:
        """Rank l of the factorisation."""
        return self._r.shape[0]

    @property
    def sensors(self) -> np.ndarray:
        """Global number of every design variable."""
        return self._index.copy()

    @property
    def fixed_on(self) -> np.ndarray:
        """Global numbers of the sensors fixed to 1."""
        return self._ones.copy()

    @property
    def prior(self):
        return self.observations.prior

    def restrict(self, on=(), off=()) -> AOptimal:
        """The objective with local sensors ``on`` fixed to weight 1 and ``off`` fixed to 0, over the others."""
        on, off = np.asarray(on, dtype=np.intp).ravel(), np.asarray(off, dtype=np.intp).ravel()
        fixed = np.zeros(self.n, dtype=bool)
        fixed[on] = True
        if fixed[off].any():
            raise ValueError("a sensor cannot be fixed both on and off")
        fixed[off] = True
        out = copy.copy(self)
        if on.size:
            r_on = self._r[:, self._cols(np.isin(self._rows, on))]
            out._base = self._lw0() + r_on @ r_on.T
            out._ones = np.sort(np.concatenate([self._ones, self._index[on]]))
        free = np.flatnonzero(~fixed)
        local = np.full(self.n, -1, dtype=np.intp)
        local[free] = np.arange(free.size)
        cols = local[self._rows] >= 0
        out._r = self._r[:, self._cols(cols)].contiguous()
        out._set_rows(local[self._rows[cols]])
        out._index = self._index[free]
        out._cache = None
        return out

    def _cols(self, mask) -> torch.Tensor:
        return torch.as_tensor(np.flatnonzero(mask), dtype=torch.long, device=self.device)

    def expand(self, w) -> np.ndarray:
        """Weights of all sensors from local weights (fixed sensors: 1 or 0)."""
        full = np.zeros(self.n_sensors)
        full[self._ones] = 1.0
        full[self._index] = np.asarray(w, dtype=float)
        return full

    def indicator(self, chosen) -> np.ndarray:
        """Local weight vector with the local sensors ``chosen`` on."""
        w = np.zeros(self.n)
        w[np.asarray(chosen, dtype=np.intp)] = 1.0
        return w

    # ------------------------------------------------------------------------------------------------- objective
    def _check(self, w) -> np.ndarray:
        w = np.asarray(w, dtype=float)
        if w.shape != (self.n,):
            raise ValueError(f"expected {self.n} weights, got shape {w.shape}")
        return w

    def _factor(self, w):
        """Cholesky factor C of L_w, X = L_w^-1 S^T and the value, cached for the last w."""
        if self._cache is not None and np.array_equal(self._cache[0], w):
            return self._cache
        wr = self._t(w)[self._rows_t]
        nz = torch.nonzero(wr).ravel()
        rn = self._r[:, nz]
        chol = torch.linalg.cholesky((rn * wr[nz]) @ rn.T + self._lw0())
        x = torch.cholesky_solve(self._half.T.contiguous(), chol)
        value = float((self._half * x.T).sum()) - self._trace_chat
        self._cache = (w.copy(), chol, x, value, None)
        return self._cache

    def value(self, w) -> float:
        """J(w) = tr C_post(w) - tr C0 (<= 0)."""
        return self._factor(self._check(w))[3]

    def value_and_gradient(self, w) -> tuple[float, np.ndarray]:
        w = self._check(w)
        c = self._factor(w)
        if c[4] is None:
            y = c[2].T @ self._r  # S L_w^-1 R
            self._cache = c = (*c[:4], -self._sum_rows((y * y).sum(0)))
        return c[3], c[4].copy()

    def gradient(self, w) -> np.ndarray:
        return self.value_and_gradient(w)[1]

    def hessian(self, w, subset=None) -> np.ndarray:
        """Hessian (dense, positive semidefinite), or its block on the local sensors ``subset``."""
        w = self._check(w)
        chol, x = self._factor(w)[1:3]
        subset = np.arange(self.n) if subset is None else np.asarray(subset, dtype=np.intp)
        pos = np.full(self.n, -1, dtype=np.intp)
        pos[subset] = np.arange(subset.size)
        cols = np.flatnonzero(pos[self._rows] >= 0)
        rs = self._r[:, torch.as_tensor(cols, device=self.device)]
        y = x.T @ rs  # S L^-1 R
        z = torch.cholesky_solve(rs, chol)  # L^-1 R
        loc = torch.as_tensor(pos[self._rows[cols]], dtype=torch.long, device=self.device)
        h = torch.zeros(subset.size, subset.size, dtype=torch.float64, device=self.device)
        step = max(1, HESSIAN_BLOCK // cols.size)  # observation pairs a block at a time: no m x m matrix
        for a in range(0, cols.size, step):
            b = slice(a, a + step)
            hr = 2.0 * (rs[:, b].T @ z) * (y[:, b].T @ y)  # per observation pair
            t = torch.zeros(hr.shape[0], subset.size, dtype=torch.float64, device=self.device).index_add_(1, loc, hr)
            h.index_add_(0, loc[b], t)
        h = h.cpu().numpy()
        return 0.5 * (h + h.T)

    def hessp(self, w, v) -> np.ndarray:
        """Hessian-vector product without forming any m x m matrix (cost of about three gradients)."""
        w = self._check(w)
        chol, x = self._factor(w)[1:3]
        vr = self._t(v)[self._rows_t]
        y = x.T @ self._r  # S L^-1 R
        z = torch.cholesky_solve(self._r, chol)  # L^-1 R
        nmat = (self._r * vr) @ y.T  # R D_v Y^T
        return self._sum_rows(2.0 * (z * (nmat @ y)).sum(0))

    def design_value(self, chosen) -> float:
        """J of the binary design with the local sensors ``chosen`` on (fast for designs with few observations)."""
        chosen = np.asarray(chosen, dtype=np.intp)
        cols = np.flatnonzero(np.isin(self._rows, chosen))
        if self._base is not None or cols.size >= self.rank:
            return self.value(self.indicator(chosen))
        # Woodbury in observation space: J = -tr((I + R_S^T R_S)^-1 (S R_S)^T (S R_S))
        rs = self._r[:, torch.as_tensor(cols, device=self.device)]
        y = (self._half @ rs).T
        small = torch.eye(cols.size, dtype=torch.float64, device=self.device) + rs.T @ rs
        return -float((y * torch.cholesky_solve(y, torch.linalg.cholesky(small))).sum())

    # --------------------------------------------------------------------------------------- traces and posterior
    def prior_trace(self) -> float:
        """tr C0 (L2 trace), exact: one-off cost of one covariance application per free dof (cached)."""
        return float(self._prior_covariance().trace()[0])

    def posterior_trace(self, w) -> float:
        """tr C_post(w) = tr C0 + J(w)."""
        return self.prior_trace() + self.value(w)

    def _prior_covariance(self):
        if self.observations is None:
            raise ValueError("prior traces, variance maps and posteriors need the ngsrng observations")
        if self._prior_local is None:
            self._prior_local = ngsrng.local_covariance(self.prior, "exact")
        return self._prior_local

    def _update(self, w):
        """Posterior covariance update (L Q) (L_w^-1 - I) (L Q)^T as (L Q, L_w^-1 - I)."""
        chol = self._factor(self._check(w))[1]
        middle = torch.cholesky_inverse(chol).cpu().numpy()
        return self._lq, 0.5 * (middle + middle.T) - np.eye(self.rank)

    def variance(self, w):
        """Posterior pointwise variance as a GridFunction (exact; no new solves per design)."""
        return self._prior_covariance().plus([self._update(w)], "design", 0).variance()

    def prior_variance(self):
        return self._prior_covariance().variance()

    def observation_weights(self, w) -> np.ndarray:
        """Noise-precision scaling of every observation for local weights w (as ngsrng's ``noise_scaling``)."""
        return self.expand(self._check(w))[self._sensor_of_row] / self.noise_scale

    def posterior(self, w, data=None, seed=None, form: str = "fe"):
        """The posterior Gaussian for design weights w (an ngsrng Gaussian: sample, mean, variance maps...)."""
        if self.observations is None:
            raise ValueError("posteriors need the ngsrng observations")
        return self.observations.posterior(data=data, seed=seed, form=form, noise_scaling=self.observation_weights(w))
