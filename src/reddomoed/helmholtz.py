"""The Helmholtz source problem of the paper: geometry, candidate sensors, forward operator and prior.

An unknown real source f, supported in a disk D, radiates time-harmonic waves

    -Delta u - omega^2 u = f 1_D   in the unit disk minus three sound-hard rectangular scatterers,
    du/dn = i omega u              on the outer circle (first-order absorbing condition),
    du/dn = 0                      on the scatterers,

observed through point values Re u(x_k), Im u(x_k) at sensors on concentric rings around D, for several wave numbers.
Every sensor gives 2 * len(wavenumbers) real observations, all sharing one design weight. The prior on f is the
Whittle-Matern-type Gaussian with covariance (beta - alpha Delta)^-2 on D and a Robin boundary condition.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import ngsolve as ngs
import ngsrng
import numpy as np
import scipy.sparse as sp
from netgen.occ import Circle, Glue, MoveTo, OCCGeometry

#: Wave numbers of the paper's experiments.
PAPER_WAVENUMBERS = (20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0)
#: Sound-hard rectangular scatterers as (corner x, corner y, width, height).
PAPER_SCATTERERS = ((0.5, -0.2, 0.1, 0.4), (-0.6, -0.2, 0.1, 0.5), (-0.3, -0.75, 0.5, 0.2))
#: Prior (beta - alpha Delta)^-2: alpha = 0.3^2 / 8, a Matern field with correlation length 0.3 and nu = 1.
PAPER_ALPHA = 0.01125
PAPER_BETA = 1.0

#: Material and boundary names of the geometry.
SOURCE = "source"
BUFFER = "buffer"
EXTERIOR = "exterior"
ABSORBING = "outer"


@dataclass(frozen=True)
class Geometry:
    """Unit-disk geometry: source disk D, a buffer annulus, and the measurement annulus with the scatterers."""

    source_radius: float = 0.35
    buffer_radius: float = 0.4
    outer_radius: float = 1.0
    scatterers: tuple = PAPER_SCATTERERS

    def __post_init__(self):
        if not 0 < self.source_radius < self.buffer_radius < self.outer_radius:
            raise ValueError("need 0 < source_radius < buffer_radius < outer_radius")

    def occ(self) -> OCCGeometry:
        source = Circle((0.0, 0.0), self.source_radius).Face()
        source.faces.name = SOURCE
        outer = Circle((0.0, 0.0), self.outer_radius).Face()
        outer.edges.name = ABSORBING
        buffer = Circle((0.0, 0.0), self.buffer_radius).Face()
        outer = outer - buffer
        buffer = buffer - source
        buffer.faces.name = BUFFER
        buffer.edges.name = "interface"
        for i, (x0, y0, w, h) in enumerate(self.scatterers):
            scatterer = MoveTo(x0, y0).Rectangle(w, h).Face()
            scatterer.edges.name = f"scatterer{i}"
            outer = outer - scatterer
        outer.faces.name = EXTERIOR
        return OCCGeometry(Glue([source, buffer, outer]), dim=2)

    def mesh(self, maxh: float = 0.03, refine_source: int = 1) -> ngs.Mesh:
        """Straight-sided mesh of size ``maxh``, with the source disk refined ``refine_source`` times."""
        mesh = ngs.Mesh(self.occ().GenerateMesh(maxh=maxh))
        for _ in range(int(refine_source)):
            for el in mesh.Elements():
                mesh.SetRefinementFlag(el, el.mat == SOURCE)
            mesh.Refine()
        return mesh

    @property
    def sensor_radii(self) -> tuple[float, float]:
        """Radial extent of the candidate sensor rings: 10% beyond the buffer, up to 90% of the outer radius."""
        return 1.1 * self.buffer_radius, 0.9 * self.outer_radius


def ring_sensors(mesh: ngs.Mesh, target: int, r_min: float, r_max: float, base: int = 24) -> np.ndarray:
    """At least ``target`` candidate sensors on concentric rings (ring ``i`` holds ``base * 2**i`` equi-angular points).

    Rings are equispaced in [r_min, r_max]; points outside the mesh (inside scatterers) are dropped, and rings are
    added (respacing all radii) until ``target`` points remain. Ordered ring by ring from the inside out.
    """
    rings = max(1, int(np.log2(target / base + 1)))
    while True:
        coords = []
        for i, r in enumerate(np.linspace(r_min, r_max, rings)):
            t = np.linspace(0.0, 2.0 * np.pi, base * 2**i, endpoint=False)
            coords.append(np.column_stack((r * np.cos(t), r * np.sin(t))))
        coords = np.vstack(coords)
        inside = np.array([mesh.Contains(*p) for p in coords], dtype=bool)
        if inside.sum() >= target:
            return coords[inside]
        rings += 1


def _scipy(mat: ngs.BaseMatrix, shape) -> sp.csr_matrix:
    rows, cols, vals = mat.COO()
    return sp.csr_matrix((np.asarray(vals), (np.asarray(rows), np.asarray(cols))), shape=shape)


@dataclass
class HelmholtzSource:
    """Point observations of the Helmholtz fields radiated by a source f on D, for several wave numbers.

    ``parameter_space`` is H1 of order ``order`` on the closed source disk; ``state_space`` complex H1 of the same
    order on the whole mesh. The observation matrix maps parameter coefficients to the real data vector
    [Re u_1(x); Im u_1(x); Re u_2(x); ...] (one block of ``len(points)`` rows per wave number and part).
    """

    mesh: ngs.Mesh
    order: int = 1
    wavenumbers: tuple = PAPER_WAVENUMBERS
    parameter_space: ngs.FESpace = field(init=False)
    state_space: ngs.FESpace = field(init=False)

    def __post_init__(self):
        self.wavenumbers = tuple(sorted({float(w) for w in np.atleast_1d(self.wavenumbers)}))
        self.parameter_space = ngs.Compress(ngs.H1(self.mesh, order=self.order, definedon=SOURCE))
        self.state_space = ngs.H1(self.mesh, order=self.order, complex=True)
        # real twin of the state space (same dofs): load and point-evaluation matrices are real
        self._real_state = ngs.H1(self.mesh, order=self.order)
        u, v = self.parameter_space.TrialFunction(), self._real_state.TestFunction()
        load = ngs.BilinearForm(trialspace=self.parameter_space, testspace=self._real_state)
        load += u * v * ngs.dx
        load.Assemble()
        self._load = _scipy(load.mat, (self._real_state.ndof, self.parameter_space.ndof))  # f -> (f, v)_D

    @property
    def n_observations_per_sensor(self) -> int:
        return 2 * len(self.wavenumbers)

    def _form(self, omega: float, symmetric: bool) -> ngs.BilinearForm:
        u, v = self.state_space.TnT()
        a = ngs.BilinearForm(self.state_space, symmetric=symmetric)
        a += ngs.grad(u) * ngs.grad(v) * ngs.dx - omega**2 * u * v * ngs.dx
        a += -1j * omega * u * v * ngs.ds(ABSORBING)
        return a.Assemble()

    def operator(self, omega: float) -> sp.csr_matrix:
        """Helmholtz matrix of (grad u, grad v) - omega^2 (u, v) - i omega (u, v)_outer (complex symmetric)."""
        n = self.state_space.ndof
        return _scipy(self._form(omega, symmetric=False).mat, (n, n))

    def solve(self, omega: float, rhs: np.ndarray) -> np.ndarray:
        """K^-1 rhs for a block of right-hand sides (state ndof x k), with NGSolve's sparse LDL^T factorisation.

        The factorisation does not pivot; if its residual exceeds 1e-8 (relative), UMFPACK (pivoting) is used.
        """
        rhs = np.asarray(rhs, dtype=complex).reshape(self.state_space.ndof, -1)
        for inverse in ("sparsecholesky", "umfpack"):
            x = self._apply(self._form(omega, symmetric=inverse == "sparsecholesky").mat.Inverse(inverse=inverse), rhs)
            res = np.abs(self.operator(omega) @ x - rhs).max() / max(np.abs(rhs).max(), 1e-300)
            if res < 1e-8:
                break
        return x

    def _apply(self, inv, rhs):
        n, k = rhs.shape
        out = np.empty_like(rhs)
        for i in range(0, k, 256):  # MultiVectors of up to 256 columns
            m = min(256, k - i)
            src, dst = ngs.MultiVector(n, m, True), ngs.MultiVector(n, m, True)
            for j in range(m):
                src[j].FV().NumPy()[:] = rhs[:, i + j]
            with ngs.TaskManager():
                dst[:] = inv * src
            for j in range(m):
                out[:, i + j] = dst[j].FV().NumPy()
        return out

    def state(self, f, omega: float) -> ngs.GridFunction:
        """The field u radiated by the source f (GridFunction or coefficient vector of ``parameter_space``)."""
        coef = f.vec.FV().NumPy() if isinstance(f, ngs.GridFunction) else np.asarray(f, dtype=float)
        u = ngs.GridFunction(self.state_space)
        u.vec.FV().NumPy()[:] = self.solve(float(omega), self._load @ coef)[:, 0]
        return u

    def observation_matrix(self, points: np.ndarray, radius: float | None = None, kernel: str = "ball") -> np.ndarray:
        """Dense observation matrix (2 * len(wavenumbers) * len(points) x parameter ndof).

        Sensors measure point values of the field, or with ``radius`` its normalised local average around each point
        (``kernel`` "ball" or "gaussian", see ``ngsrng.observation_operator``). Row block (2j, 2j + 1) holds Re and Im
        of the measurements of u_j = K_j^-1 M f. With K_j complex symmetric, the rows of block j are Re / Im of
        (M^T K_j^-1 O^T)^T: one multi-right-hand-side solve per wave number.
        """
        points = np.asarray(points, dtype=float)
        if radius is None:
            obs = ngsrng.observation_operator(self._real_state, points=points)
        else:
            obs = ngsrng.observation_operator(self._real_state, averages=(points, float(radius), kernel))
        rhs = obs.T.toarray()
        blocks = []
        for omega in self.wavenumbers:
            z = self._load.T @ self.solve(omega, rhs)  # parameter ndof x sensors
            blocks += [z.real.T, z.imag.T]
        return np.ascontiguousarray(np.vstack(blocks))

    def field_energy(self, prior, probes: int = 128, seed: int = 0) -> tuple[float, float]:
        """Mean field energy per parameter dof, (1/n) sum_j E |u_j|^2_{L2(Omega)} for f ~ ``prior``, and its standard
        error.

        This is the weighted trace tr(C0 H) / n with H = sum_j Re(B_j^H M B_j), B_j = K_j^-1 M_load (n = parameter
        ndof, M the state mass matrix), estimated by ngsrng's XNysTrace from ``probes`` applications of H (two
        Helmholtz solves per wave number each). The paper's noise variance is 0.01^2 times this quantity.
        """
        free = prior.space.free
        ndof = self.parameter_space.ndof
        u, v = self._real_state.TnT()
        mass = _scipy(ngs.BilinearForm(u * v * ngs.dx).Assemble().mat, (self._real_state.ndof,) * 2)

        def apply_h(coeff):  # free-dof coefficients -> dual vectors of H
            f = np.zeros((ndof, coeff.shape[1]))
            f[free] = coeff
            dual = np.zeros_like(f)
            for omega in self.wavenumbers:
                state = mass @ self.solve(omega, self._load @ f)
                dual += (self._load.T @ np.conj(self.solve(omega, np.conj(state)))).real  # B^H M B f
            return dual[free]

        est = ngsrng.covariance_trace(prior, weight=apply_h, probes=probes, seed=seed)
        return est.value / ndof, est.stderr / ndof

    def sensor_of_row(self, n_sensors: int) -> np.ndarray:
        """The sensor observed by each row of :meth:`observation_matrix`."""
        return np.tile(np.arange(n_sensors), self.n_observations_per_sensor)


def prior(space: ngs.FESpace, alpha: float = PAPER_ALPHA, beta: float = PAPER_BETA, robin="auto", seed=None,
          device: str = "cpu", **gaussian_options) -> ngsrng.Gaussian:
    """Gaussian prior N(0, (beta - alpha Delta)^-2) on ``space``, with the Robin condition alpha du/dn + rho u = 0.

    ``robin="auto"`` is the variance-preserving choice rho = sqrt(alpha beta) / 1.42 (Daon & Stadler 2018); a number
    is rho itself; ``None`` is the natural (Neumann) condition. Built as ngsrng's Matern precision with
    kappa^2 = beta / alpha and scale 1 / alpha, in double precision; on the CPU with a direct solver, on a GPU
    (``device="cuda"``) with ngsrng's choice of solver. Further options go to ``ngsrng.Gaussian``.
    """
    kappa = np.sqrt(beta / alpha)
    # ngsrng's form is (grad u, grad v) + kappa^2 (u, v) + b (u, v)_ds, scaled by 1/alpha: b = rho / alpha, and the
    # paper's rho = sqrt(alpha beta) / 1.42 gives b = kappa / 1.42
    b = None if robin is None else kappa / 1.42 if robin == "auto" else robin / alpha
    spec = ngsrng.matern(kappa, power=2, scale=1.0 / alpha, robin=b)
    options = {"dtype": "float64"} | ({"method": {"solver": "direct"}} if device == "cpu" else {}) | gaussian_options
    return ngsrng.Gaussian(space, spec, seed=seed, device=device, **options)
