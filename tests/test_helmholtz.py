"""The Helmholtz source problem on a coarse mesh."""

import ngsolve as ngs
import numpy as np
import pytest
from ngsrng.reference import exact_covariance

from reddomoed import helmholtz as hz


@pytest.fixture(scope="module")
def coarse():
    geo = hz.Geometry()
    mesh = geo.mesh(maxh=0.15, refine_source=1)
    model = hz.HelmholtzSource(mesh, order=2, wavenumbers=(20.0, 35.0))
    sensors = hz.ring_sensors(mesh, 30, *geo.sensor_radii)
    return geo, mesh, model, sensors


def test_geometry_and_sensors(coarse):
    geo, mesh, model, sensors = coarse
    assert set(mesh.GetMaterials()) == {hz.SOURCE, hz.BUFFER, hz.EXTERIOR}
    assert hz.ABSORBING in mesh.GetBoundaries()
    assert len(sensors) >= 30
    r = np.linalg.norm(sensors, axis=1)
    lo, hi = geo.sensor_radii
    assert r.min() == pytest.approx(lo) and r.max() == pytest.approx(hi)
    assert all(mesh(*p).nr >= 0 for p in sensors)
    # the paper's grid: four rings of 24, 48, 96, 192 candidates; the scatterers remove 17 + 11 of the middle ones
    paper = hz.ring_sensors(mesh, 300, *geo.sensor_radii)
    counts = np.unique(np.round(np.linalg.norm(paper, axis=1), 6), return_counts=True)[1]
    assert list(counts) == [24, 31, 85, 192]
    with pytest.raises(ValueError):
        hz.Geometry(source_radius=0.5, buffer_radius=0.4)


def test_observation_matrix_matches_forward_solves(coarse):
    _, mesh, model, sensors = coarse
    g = model.observation_matrix(sensors)
    ns = len(sensors)
    assert g.shape == (2 * len(model.wavenumbers) * ns, model.parameter_space.ndof)
    f = ngs.GridFunction(model.parameter_space)
    f.Set(ngs.exp(-20 * ((ngs.x - 0.1) ** 2 + ngs.y**2)) - ngs.x * ngs.y)
    data = g @ f.vec.FV().NumPy()
    for j, omega in enumerate(model.wavenumbers):
        u = model.state(f, omega)
        vals = np.array([u(mesh(*p)) for p in sensors])
        np.testing.assert_allclose(data[2 * j * ns : (2 * j + 1) * ns], vals.real, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(data[(2 * j + 1) * ns : (2 * j + 2) * ns], vals.imag, rtol=1e-8, atol=1e-12)
    assert np.array_equal(model.sensor_of_row(ns), np.tile(np.arange(ns), 4))


def test_helmholtz_operator_is_complex_symmetric(coarse):
    k = coarse[2].operator(30.0)
    assert abs(k - k.T).max() < 1e-12 * abs(k).max()
    assert abs(k.imag).max() > 0


def test_averaging_sensors(coarse):
    _, mesh, model, sensors = coarse
    g_avg = model.observation_matrix(sensors[:4], radius=0.05)
    g_pt = model.observation_matrix(sensors[:4])
    assert g_avg.shape == g_pt.shape
    # averages of a smooth field are close to point values, not equal
    rel = np.linalg.norm(g_avg - g_pt) / np.linalg.norm(g_pt)
    assert 1e-4 < rel < 0.5


@pytest.mark.parametrize("robin", ["auto", 1.42, None])
def test_prior_is_the_inverse_squared_operator(coarse, robin):
    """Covariance (beta - alpha Delta)^-2 with alpha du/dn + rho u = 0: coefficients K^-1 M K^-1 for the form
    alpha (grad u, grad v) + beta (u, v) + rho (u, v)_ds."""
    model = coarse[2]
    fes = model.parameter_space
    prior = hz.prior(fes, robin=robin)
    rho = {"auto": np.sqrt(hz.PAPER_ALPHA * hz.PAPER_BETA) / 1.42, 1.42: 1.42, None: 0.0}[robin]
    u, v = fes.TnT()
    a = ngs.BilinearForm(fes)
    a += hz.PAPER_ALPHA * ngs.grad(u) * ngs.grad(v) * ngs.dx + hz.PAPER_BETA * u * v * ngs.dx
    if rho:
        a += rho * u * v * ngs.ds
    a.Assemble()
    m = ngs.BilinearForm(u * v * ngs.dx).Assemble()
    k, mm = (np.array(x.mat.ToDense()) for x in (a, m))
    expected = np.linalg.solve(k, mm @ np.linalg.inv(k))
    np.testing.assert_allclose(exact_covariance(prior), expected, rtol=1e-8, atol=1e-10 * np.abs(expected).max())


def test_field_energy_matches_dense_trace(coarse):
    """(1/n) sum_j E|u_j|^2 = tr(C0 H) / n with H = sum_j Re(B_j^H M B_j), computed densely."""
    model = coarse[2]
    prior = hz.prior(model.parameter_space)
    u, v = model._real_state.TnT()
    mass = np.array(ngs.BilinearForm(u * v * ngs.dx).Assemble().mat.ToDense())
    load = model._load.toarray()
    h = sum((b.conj().T @ mass @ b).real for b in (model.solve(w, load) for w in model.wavenumbers))
    exact = np.sum(exact_covariance(prior) * h) / model.parameter_space.ndof
    est, err = model.field_energy(prior, probes=256)
    assert est == pytest.approx(exact, rel=1e-4) and err < 1e-3 * exact
