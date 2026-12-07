"""Time-harmonic elastic waves in a layered half-space: a volumetric source observed by two-component sensors.

An unknown real source density s, supported in a region D at depth, radiates compressional (P) and shear (S) waves
through a layered medium with a traction-free surface, which also carries Rayleigh waves:

    -omega^2 rho u - div sigma(u) = -grad(s 1_D)                  in Omega = (-a, a) x (-b, 0),
    sigma(u) n = 0                                                on the surface y = 0,
    sigma(u) n = i omega rho (c_P (u.n) n + c_S (u - (u.n) n))    on the sides and the bottom,

with sigma(u) = lambda div(u) I + 2 mu eps(u), wave speeds c_P = sqrt((lambda + 2 mu) / rho) and c_S = sqrt(mu / rho),
and the first-order absorbing condition of Lysmer & Kuhlemeyer (1969). Stiff, irregular boulders scattered through the
two upper layers (a piecewise constant material field on the mesh) scatter the waves and break the mirror symmetry of
the layered medium, which would otherwise make mirror-image designs equally good. The source is an isotropic moment-
tensor density (an explosion-type source): its weak form is (s, div v)_D. Candidate sensors lie just below the surface
and along vertical boreholes; each records both displacement components at its location (point evaluations, as a
geophone), real and imaginary parts, at every frequency (4 observations per sensor and frequency, sharing one design
weight). The prior on s is the Matern-type Gaussian of :func:`reddomoed.helmholtz.prior`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import ngsolve as ngs
import ngsrng
import numpy as np
import scipy.sparse as sp
from netgen.geom2d import SplineGeometry

from .helmholtz import _scipy

SOURCE = "source"
BLOCK = 256  # right-hand sides per solve
SURFACE = "surface"
ABSORBING = "absorbing"


class _Lame:
    """Lame parameters from the wave speeds and the density."""

    @property
    def mu(self) -> float:
        return self.rho * self.c_s**2

    @property
    def lam(self) -> float:
        return self.rho * self.c_p**2 - 2.0 * self.mu


@dataclass(frozen=True)
class Layer(_Lame):
    """A horizontal layer from ``top`` down to the next layer's top (depths as negative y), with its material."""

    top: float
    c_p: float
    c_s: float
    rho: float = 1.0


@dataclass(frozen=True)
class Rock(_Lame):
    """An inclusion: the star-shaped region |x - center| < radius (1 + sum_j a_j cos(j phi - b_j)), phi the polar
    angle about ``center`` and ``shape`` the pairs (a_j, b_j) for j = 2, 3, ..., with its own material."""

    center: tuple
    radius: float
    shape: tuple = ()
    c_p: float = 3.0
    c_s: float = 1.7
    rho: float = 1.6

    @property
    def reach(self) -> float:
        """Largest distance of the boundary from the center."""
        return self.radius * (1.0 + sum(abs(a) for a, _ in self.shape))

    def contains(self, points: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(np.asarray(points, dtype=float)) - np.asarray(self.center, dtype=float)
        phi = np.arctan2(d[:, 1], d[:, 0])
        r = self.radius * (1.0 + sum(a * np.cos(j * phi - b) for j, (a, b) in enumerate(self.shape, start=2)))
        return np.hypot(d[:, 0], d[:, 1]) < r


#: Slow sediments over two stiffer layers (Vp / Vs = 2, 1.8, 1.8).
LAYERS = (Layer(0.0, 1.2, 0.6), Layer(-0.25, 1.8, 1.0), Layer(-1.1, 2.5, 1.4))


def boulders(seed: int = 3, groups=((10, (-0.24, -0.02), (0.04, 0.08)), (7, (-1.08, -0.27), (0.08, 0.17)),
                                    (3, (-0.47, -0.27), (0.05, 0.08))),
             half_width: float = 2.0, source=(-0.8, 0.8, -0.9, -0.5), margin: float = 0.3, gap: float = 0.03):
    """Irregular, irregularly spaced granite-like boulders (c_P 3.0, c_S 1.7, rho 1.6): for each group (count,
    (y_min, y_max), (r_min, r_max)), random star-shaped rocks (harmonics 2-5 with amplitudes up to 0.3 / j) lying
    within the depth range, ``margin`` from the sides, clear of the source region and of each other by ``gap``. The
    defaults put glacial boulders in the till layer, larger ones in the layer below and a few between the source and
    the surface."""
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = source
    rocks = []
    for count, (ylo, yhi), (rlo, rhi) in groups:
        placed = 0
        for _ in range(10000):
            if placed == count:
                break
            shape = tuple((float(rng.uniform(0.0, 0.3 / j)), float(rng.uniform(0.0, 2.0 * np.pi))) for j in range(2, 6))
            rock = Rock((float(rng.uniform(-half_width + margin, half_width - margin)), float(rng.uniform(ylo, yhi))),
                        float(rng.uniform(rlo, rhi)), shape)
            (cx, cy), reach = rock.center, rock.reach
            if cy + reach > yhi or cy - reach < ylo:
                continue  # outside the depth range
            if x0 - reach - gap < cx < x1 + reach + gap and y0 - reach - gap < cy < y1 + reach + gap:
                continue  # touches the source region
            if any(np.hypot(cx - o.center[0], cy - o.center[1]) < reach + o.reach + gap for o in rocks):
                continue
            rocks.append(rock)
            placed += 1
        if placed < count:
            raise ValueError(f"could not place {count} rocks in depth range ({ylo}, {yhi})")
    return tuple(rocks)


BOULDERS = boulders()


@dataclass(frozen=True)
class Geometry:
    """The box (-half_width, half_width) x (-depth, 0) with horizontal layers, ``rocks`` (inclusions of another
    material: they break the mirror symmetry of the layered medium) and a rectangular source region
    ``source`` = (x0, x1, y0, y1) inside one layer."""

    half_width: float = 2.0
    depth: float = 2.0
    layers: tuple = LAYERS
    source: tuple = (-0.8, 0.8, -0.9, -0.5)
    rocks: tuple = BOULDERS

    def __post_init__(self):
        tops = [lay.top for lay in self.layers]
        if tops[0] != 0.0 or any(b >= a for a, b in zip(tops, tops[1:], strict=False)) or tops[-1] <= -self.depth:
            raise ValueError("layer tops must start at 0 and decrease strictly, above the bottom")
        x0, x1, y0, y1 = self.source
        if not (-self.half_width < x0 < x1 < self.half_width and self._layer_of(y0) == self._layer_of(y1)):
            raise ValueError("the source region must lie inside the box and inside one layer")

    def _layer_of(self, y: float) -> int:
        return max(i for i, lay in enumerate(self.layers) if lay.top >= y)

    @property
    def materials(self) -> list[str]:
        return [f"layer{i}" for i in range(len(self.layers))]

    def mesh(self, maxh=(0.04, 0.06, 0.08), source_maxh: float = 0.03) -> ngs.Mesh:
        """Mesh with size ``maxh[i]`` in layer i (a number: the same everywhere) and ``source_maxh`` in the source."""
        a, b = self.half_width, self.depth
        tops = [lay.top for lay in self.layers] + [-b]
        hs = np.broadcast_to(np.asarray(maxh, dtype=float), (len(self.layers),))
        geo = SplineGeometry()
        left = [geo.AppendPoint(-a, y) for y in tops]
        right = [geo.AppendPoint(a, y) for y in tops]
        nl = len(self.layers)
        src = nl + 1  # domain number of the source region
        k = self._layer_of(self.source[3]) + 1
        for i in range(nl):
            d = i + 1
            geo.Append(["line", right[i + 1], right[i]], leftdomain=d, rightdomain=0, bc=ABSORBING)
            geo.Append(["line", left[i], left[i + 1]], leftdomain=d, rightdomain=0, bc=ABSORBING)
            below = d + 1 if i + 1 < nl else 0
            geo.Append(["line", left[i + 1], right[i + 1]], leftdomain=d, rightdomain=below,
                       bc=ABSORBING if below == 0 else f"interface{i}")
        geo.Append(["line", right[0], left[0]], leftdomain=1, rightdomain=0, bc=SURFACE)
        x0, x1, y0, y1 = self.source
        corners = [geo.AppendPoint(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        for p, q in zip(corners, corners[1:] + corners[:1], strict=True):
            geo.Append(["line", p, q], leftdomain=src, rightdomain=k, bc="source_boundary")
        for i, name in enumerate(self.materials):
            geo.SetMaterial(i + 1, name)
            geo.SetDomainMaxH(i + 1, float(hs[i]))
        geo.SetMaterial(src, SOURCE)
        geo.SetDomainMaxH(src, float(source_maxh))
        return ngs.Mesh(geo.GenerateMesh(maxh=float(hs.max())))

    def material_cf(self, mesh: ngs.Mesh, attribute: str) -> ngs.CoefficientFunction:
        """A material property (``c_p``, ``c_s``, ``rho``, ``mu``, ``lam``) as a piecewise constant (L2, order 0)
        GridFunction: the layer's value, or a rock's on the elements whose centroid lies in it (the mesh does not
        resolve the rocks' boundaries)."""
        values = {name: getattr(lay, attribute) for name, lay in zip(self.materials, self.layers, strict=True)}
        values[SOURCE] = getattr(self.layers[self._layer_of(self.source[3])], attribute)
        layered = mesh.MaterialCF(values)
        if not self.rocks:
            return layered
        field = ngs.GridFunction(ngs.L2(mesh, order=0))
        field.Set(layered)
        vals = field.vec.FV().NumPy()
        centroids = element_centroids(mesh)
        for rock in self.rocks:
            vals[rock.contains(centroids)] = getattr(rock, attribute)
        return field

    def sensors(self, surface_spacing: float = 0.01, boreholes: int = 17, borehole_spacing: float = 0.02,
                borehole_depth: float = 1.6, surface_depth: float = 0.005, margin: float = 0.1) -> np.ndarray:
        """Candidate sensors: a line just below the surface and ``boreholes`` equispaced vertical boreholes down to
        ``borehole_depth``, all at least ``margin`` from the sides and outside the source region (plus ``margin``)."""
        a = self.half_width - margin
        xs = np.arange(-a, a + 1e-12, surface_spacing)
        points = [np.column_stack((xs, np.full(xs.size, -surface_depth)))]
        ys = -np.arange(surface_depth + borehole_spacing, borehole_depth + 1e-12, borehole_spacing)
        for x in np.linspace(-a, a, boreholes):
            points.append(np.column_stack((np.full(ys.size, x), ys)))
        points = np.vstack(points)
        x0, x1, y0, y1 = self.source
        inside = ((points[:, 0] > x0 - margin) & (points[:, 0] < x1 + margin)
                  & (points[:, 1] > y0 - margin) & (points[:, 1] < y1 + margin))
        return points[~inside]


@dataclass
class ElasticSource:
    """Two-component observations of the elastic fields radiated by a volumetric source on the source region.

    ``parameter_space`` is H1 of order ``order`` on the closed source region; ``state_space`` the complex vector-valued
    H1 of the same order on the whole mesh. The observation matrix maps parameter coefficients to the real data
    [Re u_x(x); Re u_y(x); Im u_x(x); Im u_y(x)] per frequency (blocks of ``len(points)`` rows), u at ``frequencies``
    (angular frequency omega = 2 pi f).
    """

    geometry: Geometry
    mesh: ngs.Mesh
    order: int = 2
    frequencies: tuple = (2.0,)
    parameter_space: ngs.FESpace = field(init=False)
    state_space: ngs.FESpace = field(init=False)

    def __post_init__(self):
        self.frequencies = tuple(sorted({float(f) for f in np.atleast_1d(self.frequencies)}))
        self.parameter_space = ngs.Compress(ngs.H1(self.mesh, order=self.order, definedon=SOURCE))
        self.state_space = ngs.VectorH1(self.mesh, order=self.order, complex=True)
        self._real_state = ngs.VectorH1(self.mesh, order=self.order)  # same dofs: x block, then y block
        self._scalar = ngs.H1(self.mesh, order=self.order)  # the dofs of one component
        s, v = self.parameter_space.TrialFunction(), self._real_state.TestFunction()
        load = ngs.BilinearForm(trialspace=self.parameter_space, testspace=self._real_state)
        load += s * ngs.div(v) * ngs.dx
        load.Assemble()
        self._load = _scipy(load.mat, (self._real_state.ndof, self.parameter_space.ndof))  # s -> (s, div v)_D
        g = self.geometry
        self._cf = {name: g.material_cf(self.mesh, name) for name in ("rho", "mu", "lam", "c_p", "c_s")}
        self._solvers = {}

    @property
    def n_observations_per_sensor(self) -> int:
        return 4 * len(self.frequencies)

    def _form(self, omega: float, symmetric: bool) -> ngs.BilinearForm:
        u, v = self.state_space.TnT()
        cf = self._cf

        def eps(w):
            return ngs.Sym(ngs.Grad(w))

        def sigma(w):
            return cf["lam"] * ngs.Trace(eps(w)) * ngs.Id(2) + 2.0 * cf["mu"] * eps(w)

        n = ngs.specialcf.normal(2)
        rho, cp, cs = (ngs.BoundaryFromVolumeCF(cf[k]) for k in ("rho", "c_p", "c_s"))
        a = ngs.BilinearForm(self.state_space, symmetric=symmetric)
        a += ngs.InnerProduct(sigma(u), eps(v)) * ngs.dx - omega**2 * cf["rho"] * u * v * ngs.dx
        un, vn = u * n, v * n
        a += -1j * omega * rho * (cp * un * vn + cs * (u - un * n) * (v - vn * n)) * ngs.ds(ABSORBING)
        return a.Assemble()

    def operator(self, omega: float) -> sp.csr_matrix:
        n = self.state_space.ndof
        return _scipy(self._form(omega, symmetric=False).mat, (n, n))

    def _solver(self, omega: float) -> dict:
        """K and its factorisation for ``omega`` (the last one is kept): NGSolve's sparse LDL^T without pivoting (K
        is complex symmetric), replaced by UMFPACK if a solve with it is inaccurate."""
        if self._solvers.get("omega") != float(omega):
            self._solvers = {"omega": float(omega), "k": self.operator(omega), "method": "sparsecholesky",
                             "inv": self._form(omega, symmetric=True).mat.Inverse(inverse="sparsecholesky")}
        return self._solvers

    def solve(self, omega: float, rhs: np.ndarray) -> np.ndarray:
        """K^-1 rhs for a block of right-hand sides (state ndof x k), checked by its relative residual (1e-8)."""
        rhs = np.asarray(rhs, dtype=complex).reshape(self.state_space.ndof, -1)
        s = self._solver(omega)
        x = _apply(s["inv"], rhs)
        res = np.abs(s["k"] @ x - rhs).max() / max(np.abs(rhs).max(), 1e-300)
        if res > 1e-8 and s["method"] == "sparsecholesky":
            s["method"], s["inv"] = "umfpack", self._form(omega, symmetric=False).mat.Inverse(inverse="umfpack")
            x = _apply(s["inv"], rhs)
        return x

    def state(self, s, frequency: float) -> ngs.GridFunction:
        """The displacement radiated by the source s (GridFunction or coefficient vector of ``parameter_space``)."""
        coef = s.vec.FV().NumPy() if isinstance(s, ngs.GridFunction) else np.asarray(s, dtype=float)
        u = ngs.GridFunction(self.state_space)
        u.vec.FV().NumPy()[:] = self.solve(2.0 * np.pi * float(frequency), self._load @ coef)[:, 0]
        return u

    def observation_matrix(self, points: np.ndarray, radius: float = 0.01, kernel: str = "point",
                           frequencies=None) -> np.ndarray:
        """Dense observation matrix (4 len(frequencies) len(points) x parameter ndof): both displacement components
        at every point (``kernel="point"``), or their normalised local averages over a ball (``"ball"``; the mesh must
        resolve it) or a Gaussian (``"gaussian"``) of radius ``radius``. With K complex symmetric, the rows are Re / Im
        of (L^T K^-1 O^T)^T: one multi-right-hand-side solve per frequency. ``frequencies``: a subset of the model's
        (default: all), e.g. one at a time; the rows of several frequencies are stacked in their order."""
        freqs = self.frequencies if frequencies is None else tuple(float(f) for f in np.atleast_1d(frequencies))
        if not set(freqs) <= set(self.frequencies):
            raise ValueError(f"frequencies must be among the model's {self.frequencies}")
        points = np.asarray(points, dtype=float)
        if kernel == "point":
            obs = ngsrng.observation_operator(self._scalar, points=points)
        else:
            obs = ngsrng.observation_operator(self._scalar, averages=(points, float(radius), kernel))
        zero = sp.csr_matrix(obs.shape)
        cols = sp.vstack([sp.hstack([obs, zero]), sp.hstack([zero, obs])]).T.tocsc()  # x rows, then y rows
        n2 = cols.shape[1]
        out = np.empty((2 * len(freqs) * n2, self.parameter_space.ndof))
        for i, f in enumerate(freqs):
            for a in range(0, n2, BLOCK):  # a block of right-hand sides at a time: memory O(state ndof BLOCK)
                b = min(a + BLOCK, n2)
                z = self._load.T @ self.solve(2.0 * np.pi * f, cols[:, a:b].toarray())  # parameter ndof x (b - a)
                out[2 * i * n2 + a:2 * i * n2 + b] = z.real.T
                out[(2 * i + 1) * n2 + a:(2 * i + 1) * n2 + b] = z.imag.T
        return out

    def sensor_of_row(self, n_sensors: int) -> np.ndarray:
        """The sensor observed by each row of :meth:`observation_matrix`."""
        return np.tile(np.arange(n_sensors), self.n_observations_per_sensor)


def element_centroids(mesh: ngs.Mesh) -> np.ndarray:
    """Vertex centroid of every volume element (in the element numbering = the dofs of L2 of order 0)."""
    xy = np.array([v.point for v in mesh.vertices])
    return np.array([xy[[v.nr for v in el.vertices]].mean(0) for el in mesh.Elements(ngs.VOL)])


def _apply(inv, rhs):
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
