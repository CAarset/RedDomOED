"""The elastic model: observation matrix against direct solves, and the boulders of the medium."""

import ngsolve as ngs
import numpy as np
import pytest

from reddomoed import elastic as el


@pytest.fixture(scope="module")
def model():
    g = el.Geometry()
    return el.ElasticSource(g, g.mesh(maxh=0.25, source_maxh=0.15), order=1, frequencies=(1.0, 1.5))


def test_observation_matrix_is_the_sampled_state(model):
    """G s = [Re u_x; Re u_y; Im u_x; Im u_y] at the sensors per frequency, u the state of s (adjoint solves agree
    with forward solves, K being complex symmetric)."""
    points = np.array([[-1.3, -0.005], [0.2, -0.005], [1.7, -0.4], [-0.5, -1.2]])
    g = model.observation_matrix(points)
    assert g.shape == (4 * 2 * len(points), model.parameter_space.ndof)
    s = np.random.default_rng(0).standard_normal(model.parameter_space.ndof)
    rows = []
    for f in model.frequencies:
        u = model.state(s, f)
        vals = np.array([[u(model.mesh(*p))[c] for p in points] for c in (0, 1)]).ravel()  # x block, then y
        rows += [vals.real, vals.imag]
    np.testing.assert_allclose(g @ s, np.concatenate(rows), rtol=1e-8, atol=1e-10 * np.abs(g @ s).max())
    assert np.array_equal(model.sensor_of_row(len(points)), np.tile(np.arange(4), 8))
    # one frequency at a time: the blocks of the whole matrix
    np.testing.assert_allclose(model.observation_matrix(points, frequencies=1.5), g[4 * len(points):], rtol=1e-9,
                               atol=1e-12 * np.abs(g).max())


def test_boulders_break_the_symmetry():
    g = el.Geometry()
    rocks = g.rocks
    assert len(rocks) == 20
    x0, x1, y0, y1 = g.source
    for i, r in enumerate(rocks):  # inside the box, away from the sides, the surface, the source and each other
        (cx, cy), reach = r.center, r.reach
        assert abs(cx) + reach < g.half_width and cy + reach < 0.0
        assert not (x0 - reach < cx < x1 + reach and y0 - reach < cy < y1 + reach)
        assert all(np.hypot(cx - o.center[0], cy - o.center[1]) > reach + o.reach for o in rocks[i + 1:])
    mesh = g.mesh(maxh=0.1, source_maxh=0.1)
    cs = g.material_cf(mesh, "c_s").vec.FV().NumPy()
    centroids = el.element_centroids(mesh)
    inside = np.any([r.contains(centroids) for r in rocks], axis=0)
    assert inside.any() and np.all(cs[inside] == rocks[0].c_s)
    # not mirror symmetric: the rock elements and their mirror images differ
    mirrored = np.any([r.contains(centroids * [-1.0, 1.0]) for r in rocks], axis=0)
    assert np.count_nonzero(inside != mirrored) > 0.5 * np.count_nonzero(inside)
    assert el.Geometry(rocks=()).material_cf(mesh, "c_s") is not None
    assert isinstance(el.Geometry(rocks=()).material_cf(mesh, "c_s"), ngs.CoefficientFunction)
