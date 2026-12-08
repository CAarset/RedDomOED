"""The A-optimal objective over sensor weights, evaluated on ngsrng's low-rank factorisation.

For a Gaussian prior N(m0, C0) and observations y = G f + e, e ~ N(0, Gamma) with Gamma diagonal, design weights
w_k in [0, 1] scale the noise precision of every observation made by sensor k. ngsrng factorises the prior-
preconditioned, whitened adjoint once, F^T = L^T G^T Gamma^-1/2 = Q R with C0 = L L^T (Q orthonormal, R of size
l x m), independently of w. With L_w = I + R W R^T and C_hat = (L Q)^T M (L Q) (M the mass matrix, so all traces are
L2 traces of covariance operators):

    J(w) = tr C_post(w) - tr C0 = tr(L_w^-1 C_hat) - tr(C_hat)                       (trace-free objective)
    dJ/dw_k = - sum_{i in rows(k)} |C_hat^1/2 L_w^-1 r_i|^2
    d2J/dw_k dw_l = 2 sum_{i in rows(k), j in rows(l)} (r_i^T L_w^-1 r_j) (r_i^T L_w^-1 C_hat L_w^-1 r_j)

(Aarset, Inverse Problems 41 065013, 2025, Theorems 8 and 17). The same derivatives are per-sensor quadratic forms
of l x l matrices: with the sensor Grams P_k = R_k R_k^T (R_k: the columns of sensor k), L_w = I + sum_k w_k P_k,
G = L_w^-1 C_hat L_w^-1 and, for a direction v, V = sum_k v_k P_k,

    dJ/dw_k = -<P_k, G>,        (H v)_k = 2 <P_k, L_w^-1 V G>                         (<A, B> = tr(A^T B))

since dL_w[v] = V and dG[v] = -(L^-1 V G + (L^-1 V G)^T). Precomputing the P_k (n l(l+1)/2 numbers, ``gram``) makes
value, gradient and Hessian-vector products cost O(n l^2 + l^3), independent of the number of observations per
sensor; without them they cost O(m l^2). :meth:`AOptimal.gradient` and :meth:`AOptimal.hessp` take ``formula`` to
select the paper's forms, these, or autograd (for comparison; see ``benchmarks/derivatives.py``). All linear algebra
runs in float64 torch on the prior's device (a GPU if the prior runs on one); weights and results are NumPy arrays.
"""

from __future__ import annotations

import copy
import os

import ngsrng
import numpy as np
import torch

__all__ = ["AOptimal"]

HESSIAN_BLOCK = 1 << 24  # entries of the observation-pair blocks of a Hessian (128 MB)
GRAM_MEMORY_SHARE = 0.125  # gram="auto": the sensor Grams may take at most this share of the device's memory
PRIOR_COVARIANCE = "selinv"  # ngsrng method of the prior's local covariance: exact by selected inversion
GRADIENT_FORMULAS = ("paper", "gram", "autograd")
HESSP_FORMULAS = ("paper", "sandwich", "gram", "autograd")


def _memory(device: torch.device) -> int:
    """Bytes of memory of ``device``: the GPU's, or the machine's physical memory."""
    if device.type == "cuda":
        return int(torch.cuda.get_device_properties(device).total_memory)
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):  # no sysconf (Windows): assume 8 GB
        return 8 << 30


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
    gram : bool or "auto"
        Precompute the sensor Grams P_k = R_k R_k^T (n l(l+1)/2 numbers) and evaluate L_w, gradients and Hessian-vector
        products from them (cost independent of the observations per sensor). "auto": if they take at most
        ``GRAM_MEMORY_SHARE`` of the device's memory and gradients from them are faster on this device (timed at
        set-up).

    Weights are local to the design variables: :meth:`restrict` fixes sensors to 1 (always on) or 0 (off) and returns
    the objective over the remaining ones; :meth:`expand` maps local weights back to all sensors. Values are always
    those of the full problem.
    """

    def __init__(self, observations, sensors=None, *, noise_scale: float = 1.0, rtol: float = 0.0, device=None,
                 gram="auto"):
        obs = observations
        if not hasattr(obs, "R"):
            raise ValueError("observations must be factorised (LinearObservations(..., factorize=True))")
        if obs.correlated_noise:
            raise ValueError("design weights need uncorrelated noise (a noise variance per observation)")
        keep = obs.singular_values > rtol * obs.singular_values.max()
        lq = obs.lq()[:, keep]  # L Q: noise-space directions mapped to FE coefficients (free dofs)
        chat = lq.T @ (obs.prior.space.mass_free @ lq)
        self._setup(obs.R[keep], chat, sensors, noise_scale,
                    device if device is not None else getattr(obs.prior, "device", "cpu"), gram)
        self.observations = obs

    @classmethod
    def from_factors(cls, r, chat, sensors=None, *, noise_scale: float = 1.0, device="cpu", gram="auto") -> AOptimal:
        """The objective from precomputed factors: R (l x m) of the whitened adjoint F^T = Q R and C_hat (l x l).

        For factorisations made elsewhere, and for synthetic problems. Without the ngsrng observations there are no
        posteriors, variance maps or prior trace; everything else works.

        The factors are first rotated to the SVD basis of R (R -> U^T R = diag(s) V^T, C_hat -> U^T C_hat U, i.e.
        Q -> Q U), which leaves J and all its derivatives unchanged. It is the basis ngsrng's factorisation already
        uses: there the rows of R are orthogonal with decreasing norms, which keeps the Cholesky factorisation of
        I + R W R^T accurate to round-off; in a general basis (e.g. a triangular R of a QR) the derivatives lose up to
        four digits on ill-conditioned problems.
        """
        r, chat = np.asarray(r, dtype=float), np.asarray(chat, dtype=float)
        u, s, vt = np.linalg.svd(r, full_matrices=False)
        r, chat = s[:, None] * vt, u.T @ chat @ u
        obj = cls.__new__(cls)
        obj._setup(r, chat, sensors, noise_scale, device, gram)
        obj.observations = None
        return obj

    def factors(self) -> dict:
        """The factors of the objective over its design variables: ``AOptimal.from_factors(**J.factors())`` rebuilds
        it (R already includes the noise scale). For objectives without sensors fixed on."""
        if self._base is not None:
            raise ValueError("an objective with sensors fixed on has no plain factors")
        return {"r": self._r.cpu().numpy(), "chat": (self._half.T @ self._half).cpu().numpy(),
                "sensors": self._rows.copy()}

    def _setup(self, r, chat, sensors, noise_scale, device, gram="auto"):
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
        l = self.rank
        self._tri = torch.triu_indices(l, l, device=self.device)  # packed upper triangle of l x l matrices
        self._tri_w = torch.where(self._tri[0] == self._tri[1], 1.0, 2.0).to(torch.float64)  # <A, B> in packed form
        self._gram = None  # n x l(l+1)/2: packed P_k (None: not used)
        if gram == "auto":
            gram = n * self._tri.shape[1] * 8 <= GRAM_MEMORY_SHARE * _memory(self.device) and self._gram_is_faster()
        elif gram:
            self._gram = self._sensor_grams()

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
        if self._gram is not None:
            out._gram = self._gram[torch.as_tensor(free, device=self.device)]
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

    def _sensor_grams(self) -> torch.Tensor:
        """Packed upper triangles of P_k = R_k R_k^T for every local sensor (n x l(l+1)/2), in sensor blocks."""
        l, m = self._r.shape
        order = np.argsort(self._rows, kind="stable")
        counts = np.bincount(self._rows, minlength=self.n)
        start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        slot = np.arange(m) - start[self._rows[order]]  # position of every observation within its sensor
        padded = torch.zeros(self.n, int(counts.max()), l, dtype=torch.float64, device=self.device)
        padded[torch.as_tensor(self._rows[order], device=self.device), torch.as_tensor(slot, device=self.device)] = (
            self._r[:, torch.as_tensor(order, device=self.device)].T)
        out = torch.empty(self.n, self._tri.shape[1], dtype=torch.float64, device=self.device)
        step = max(1, HESSIAN_BLOCK // (l * l))
        for a in range(0, self.n, step):
            blk = padded[a : a + step]
            out[a : a + step] = (blk.transpose(1, 2) @ blk)[:, self._tri[0], self._tri[1]]
        return out

    def _gram_is_faster(self) -> bool:
        """Time gradients at random designs with and without the sensor Grams on this device (the faster depends on
        its memory bandwidth against its float64 throughput); keep the Grams if they win."""
        import time

        self._gram = self._sensor_grams()
        rng = np.random.default_rng(0)
        designs = [rng.uniform(0.0, 1.0, self.n) for _ in range(3)]
        best = {}
        for use in (True, False, True, False):
            grams, self._gram = self._gram, (self._gram if use else None)
            for w in designs:
                self._cache = None
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t = time.perf_counter()
                self.gradient(w)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                best[use] = min(best.get(use, np.inf), time.perf_counter() - t)
            self._gram = grams
        self._cache = None
        if best[True] >= best[False]:
            self._gram = None
        return self._gram is not None

    def _unpack(self, packed: torch.Tensor) -> torch.Tensor:
        """The symmetric l x l matrix of a packed upper triangle."""
        a = torch.zeros(self.rank, self.rank, dtype=torch.float64, device=self.device)
        a[self._tri[0], self._tri[1]] = packed
        return a + torch.triu(a, 1).T

    def _weighted_gram(self, v: torch.Tensor, gram: bool) -> torch.Tensor:
        """sum_k v_k P_k = R diag(v per observation) R^T over the sensors with v_k != 0 (from the Grams: over all of
        them unless few are nonzero, since gathering rows costs as much as the product)."""
        if gram:
            nz = torch.nonzero(v).ravel()
            if 8 * nz.numel() >= v.numel():
                return self._unpack(self._gram.T @ v)
            return self._unpack(self._gram[nz].T @ v[nz])
        vr = v[self._rows_t]
        nz = torch.nonzero(vr).ravel()
        if 2 * nz.numel() >= vr.numel():  # mostly nonzero: multiply through instead of gathering columns
            return (self._r * vr) @ self._r.T
        rn = self._r[:, nz]
        return (rn * vr[nz]) @ rn.T

    def _contract(self, a: torch.Tensor, gram: bool) -> np.ndarray:
        """<P_k, a> for every local sensor k (a: l x l, symmetrised)."""
        a = 0.5 * (a + a.T)
        if gram:
            return (self._gram @ (self._tri_w * a[self._tri[0], self._tri[1]])).cpu().numpy()
        return self._sum_rows((self._r * (a @ self._r)).sum(0))

    def _uses_gram(self, gram: bool | None = None) -> bool:
        if gram and self._gram is None:
            self._gram = self._sensor_grams()
        return self._gram is not None if gram is None else bool(gram)

    def _factor(self, w):
        """Cholesky factor C of L_w, X = L_w^-1 S^T and the value (and later the gradient and G = X X^T), cached for
        the last w."""
        if self._cache is not None and np.array_equal(self._cache["w"], w):
            return self._cache
        lw = self._weighted_gram(self._t(w), self._uses_gram()) + self._lw0()
        chol = torch.linalg.cholesky(lw)
        x = torch.cholesky_solve(self._half.T.contiguous(), chol)
        value = float((self._half * x.T).sum()) - self._trace_chat
        self._cache = {"w": w.copy(), "chol": chol, "x": x, "value": value}
        return self._cache

    def _g(self, c) -> torch.Tensor:
        """G = L_w^-1 C_hat L_w^-1 = X X^T at the cached point."""
        if "g" not in c:
            c["g"] = c["x"] @ c["x"].T
        return c["g"]

    def value(self, w) -> float:
        """J(w) = tr C_post(w) - tr C0 (<= 0)."""
        return self._factor(self._check(w))["value"]

    def value_and_gradient(self, w) -> tuple[float, np.ndarray]:
        w = self._check(w)
        c = self._factor(w)
        if "grad" not in c:
            c["grad"] = self.gradient(w)
        return c["value"], c["grad"].copy()

    def gradient(self, w, formula: str | None = None) -> np.ndarray:
        """dJ/dw. ``formula``: "paper" (-|S L_w^-1 r_i|^2 summed per sensor, O(m l r)), "gram" (-<P_k, G> from the
        sensor Grams, O(n l^2)), "autograd" (reverse mode through the value), or None (gram if precomputed, else
        paper)."""
        w = self._check(w)
        formula = formula or ("gram" if self._gram is not None else "paper")
        if formula == "autograd":
            return torch.func.grad(self._value_torch)(self._t(w)).cpu().numpy()
        c = self._factor(w)
        if formula == "paper":
            y = c["x"].T @ self._r  # S L_w^-1 R
            return -self._sum_rows((y * y).sum(0))
        if formula == "gram":
            return -self._contract(self._g(c), self._uses_gram(True))
        raise ValueError(f"unknown gradient formula {formula!r}; choose from {GRADIENT_FORMULAS}")

    def hessp(self, w, v, formula: str | None = None) -> np.ndarray:
        """Hessian-vector product H(w) v, without forming any m x m matrix. ``formula``: "paper" (Theorem 17:
        2 sum_i z_i^T N y_i with Z = L^-1 R, Y = S L^-1 R, N = R D_v Y^T; O(m l (l + 3r))), "sandwich"
        (2 <P_k, L^-1 V G>, V = R D_v R^T; O(m l^2)), "gram" (the same from the sensor Grams; O(n l^2 + l^3)),
        "autograd" (forward over reverse mode through the value), or None (gram if precomputed, else sandwich)."""
        w = self._check(w)
        formula = formula or ("gram" if self._gram is not None else "sandwich")
        vt = self._t(np.asarray(v, dtype=float))
        if formula == "autograd":
            return torch.func.jvp(torch.func.grad(self._value_torch), (self._t(w),), (vt,))[1].cpu().numpy()
        c = self._factor(w)
        if formula == "paper":
            vr = vt[self._rows_t]
            y = c["x"].T @ self._r  # S L^-1 R
            z = torch.cholesky_solve(self._r, c["chol"])  # L^-1 R
            nmat = (self._r * vr) @ y.T  # R D_v Y^T
            return self._sum_rows(2.0 * (z * (nmat @ y)).sum(0))
        if formula in ("sandwich", "gram"):
            gram = formula == "gram" and self._uses_gram(True)
            t = torch.cholesky_solve(self._weighted_gram(vt, gram) @ self._g(c), c["chol"])  # L^-1 V G
            return 2.0 * self._contract(t, gram)
        raise ValueError(f"unknown Hessian-vector formula {formula!r}; choose from {HESSP_FORMULAS}")

    def _value_torch(self, w: torch.Tensor) -> torch.Tensor:
        """J(w) as a differentiable torch function (for the autograd formulas)."""
        lw = (self._r * w[self._rows_t]) @ self._r.T + self._lw0()
        x = torch.cholesky_solve(self._half.T.contiguous(), torch.linalg.cholesky(lw))
        return (self._half * x.T).sum() - self._trace_chat

    def hessian(self, w, subset=None) -> np.ndarray:
        """Hessian (dense, positive semidefinite), or its block on the local sensors ``subset``."""
        w = self._check(w)
        c = self._factor(w)
        chol, x = c["chol"], c["x"]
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

    def gains(self, chosen=()) -> np.ndarray:
        """Decrease of J when each local sensor is added to the binary design ``chosen``: J(S) - J(S + {j}).

        With L = L_w for the indicator of S and R_j the observation block of sensor j, the Woodbury identity gives
        gain_j = tr((I + R_j^T L^-1 R_j)^-1 (S L^-1 R_j)^T (S L^-1 R_j)) (S^T S = C_hat): one Cholesky factorisation
        and two products with R for all sensors, then a small q x q solve per sensor with q observations (batched
        over sensors with the same q). Entries of sensors in ``chosen`` are 0.
        """
        chosen = np.unique(np.asarray(chosen, dtype=np.intp).ravel())
        c = self._factor(self.indicator(chosen))
        z = torch.cholesky_solve(self._r, c["chol"])  # L^-1 R
        y = c["x"].T @ self._r  # S L^-1 R
        out = np.zeros(self.n)
        available = np.ones(self.n, dtype=bool)
        available[chosen] = False
        order = np.argsort(self._rows, kind="stable")
        blocks = np.split(order, np.cumsum(np.bincount(self._rows, minlength=self.n))[:-1])  # columns per sensor
        by_size = {}
        for j in np.flatnonzero(available):
            by_size.setdefault(blocks[j].size, []).append(j)
        for q, idx in by_size.items():
            cols = torch.as_tensor(np.array([blocks[j] for j in idx]).T, device=self.device)  # (q, sensors)
            rq, zq, yq = self._r[:, cols], z[:, cols], y[:, cols]  # (l, q, sensors)
            p = torch.einsum("lac,lbc->cab", rq, zq)  # R_j^T L^-1 R_j
            cq = torch.einsum("lac,lbc->cab", yq, yq)  # (S L^-1 R_j)^T (S L^-1 R_j)
            eye = torch.eye(q, dtype=torch.float64, device=self.device)
            out[idx] = torch.linalg.solve(p + eye, cq).diagonal(dim1=1, dim2=2).sum(-1).cpu().numpy()
        return out

    def greedy_extend(self, chosen, budget: int, refresh: int = 50) -> tuple[np.ndarray, np.ndarray]:
        """Forward greedy selection from the binary design ``chosen`` until it has ``budget`` sensors: the sensors
        added, in order, and J after each addition. The same selection as maximising :meth:`gains` at every step
        (ties: the lowest index), but cheaper per step.

        :meth:`gains` needs, for every sensor j, the q x q blocks P_j = R_j^T L^-1 R_j and C_j = (S L^-1 R_j)^T
        (S L^-1 R_j). Adding sensor s changes L by R_s R_s^T, so by the Woodbury identity, with Z_s = L^-1 R_s,
        K = I + R_s^T Z_s, A = Z_s^T R, B = K^-1 A and D = (G R_s)^T R (G = L^-1 C_hat L^-1),

            P_j <- P_j - A_j^T B_j,    C_j <- C_j - D_j^T B_j - B_j^T D_j + B_j^T (R_s^T G R_s) B_j,

        one product of R with 2 q columns (O(q l m)) instead of two with all of L^-1 (O(l^2 m)). The blocks are
        recomputed from scratch every ``refresh`` additions, which bounds the accumulated rounding.
        """
        chosen = [int(i) for i in np.asarray(chosen, dtype=np.intp).ravel()]
        budget = int(budget)
        if not len(chosen) <= budget <= self.n:
            raise ValueError("need len(chosen) <= budget <= number of sensors")
        order = np.argsort(self._rows, kind="stable")
        blocks = np.split(order, np.cumsum(np.bincount(self._rows, minlength=self.n))[:-1])  # columns per sensor
        groups = {}
        for j in range(self.n):
            groups.setdefault(blocks[j].size, []).append(j)
        groups = [(np.array(idx), torch.as_tensor(np.array([blocks[j] for j in idx]).T, device=self.device))
                  for idx in groups.values()]  # (sensors, columns of shape (q, sensors))
        dev, f64 = self.device, torch.float64
        added, values, value = [], [], 0.0
        while len(chosen) < budget:
            if (len(added) % refresh) == 0:  # (re)compute the blocks for the current design
                lw = self._weighted_gram(self._t(self.indicator(chosen)), self._uses_gram()) + self._lw0()
                chol = torch.linalg.cholesky(lw)
                x = torch.cholesky_solve(self._half.T.contiguous(), chol)  # L^-1 S^T
                value = float((self._half * x.T).sum()) - self._trace_chat  # exact J again (no drift in the sum)
                z = torch.cholesky_solve(self._r, chol)  # L^-1 R
                y = x.T @ self._r  # S L^-1 R
                state = []
                for _, cols in groups:
                    state.append([torch.einsum("lac,lbc->cab", self._r[:, cols], z[:, cols]),
                                  torch.einsum("lac,lbc->cab", y[:, cols], y[:, cols])])
                del z, y
            gains = np.empty(self.n)
            for (idx, _), (p, cq) in zip(groups, state, strict=True):
                eye = torch.eye(p.shape[1], dtype=f64, device=dev)
                gains[idx] = torch.linalg.solve(p + eye, cq).diagonal(dim1=1, dim2=2).sum(-1).cpu().numpy()
            gains[chosen] = -np.inf
            s = int(np.argmax(gains))
            value -= gains[s]
            chosen.append(s)
            added.append(s)
            values.append(value)
            if len(chosen) == budget:
                break
            rs = self._r[:, torch.as_tensor(blocks[s], device=dev)]  # l x q_s
            zs = torch.cholesky_solve(rs, chol)
            grs = x @ (x.T @ rs)  # G R_s
            ad = torch.cat([zs, grs], 1).T @ self._r  # [A; D]: 2 q_s x m
            q = rs.shape[1]
            k = torch.eye(q, dtype=f64, device=dev) + rs.T @ zs
            a, d = ad[:q], ad[q:]
            b = torch.linalg.solve(k, a)
            dstar = rs.T @ grs
            for (_, cols), pc in zip(groups, state, strict=True):
                ag, bg, dg = a[:, cols], b[:, cols], d[:, cols]  # (q_s, q, sensors)
                pc[0] -= torch.einsum("aqs,ars->sqr", ag, bg)
                t = torch.einsum("aqs,ars->sqr", dg, bg)
                pc[1] -= t + t.transpose(1, 2) - torch.einsum("aqs,ab,brs->sqr", bg, dstar, bg)
            lw = lw + rs @ rs.T
            chol = torch.linalg.cholesky(lw)
            x = torch.cholesky_solve(self._half.T.contiguous(), chol)
        return np.asarray(added, dtype=np.intp), np.asarray(values)

    # --------------------------------------------------------------------------------------- traces and posterior
    def prior_trace(self) -> float:
        """tr C0 (L2 trace), exact: ngsrng's selected inversion of the prior precision (one sparse factorisation;
        cached by ngsrng)."""
        return float(self._prior_covariance().trace()[0])

    def posterior_trace(self, w) -> float:
        """tr C_post(w) = tr C0 + J(w)."""
        return self.prior_trace() + self.value(w)

    def _prior_covariance(self):
        if self.observations is None:
            raise ValueError("prior traces, variance maps and posteriors need the ngsrng observations")
        return ngsrng.local_covariance(self.prior, PRIOR_COVARIANCE)

    def variance(self, w):
        """Posterior pointwise variance as a GridFunction (exact; no new solves per design)."""
        self._prior_covariance()
        return self.observations.local_covariance(noise_scaling=self.observation_weights(w),
                                                  prior_method=PRIOR_COVARIANCE).variance()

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
