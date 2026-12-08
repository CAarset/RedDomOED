"""Gradient and Hessian-vector formulas: paper, sandwich, sensor Grams, autograd, and the dense reference."""

import numpy as np
import pytest

from reddomoed import AOptimal, DenseAOptimal
from reddomoed.objective import GRADIENT_FORMULAS, HESSP_FORMULAS


@pytest.fixture(scope="module")
def dense():
    return DenseAOptimal.synthetic(60, 12, 4, decay=4.0, seed=3)


def rel(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b)


def test_formulas_match_an_exact_reference(dense):
    """Every formula against 50-digit arithmetic: the low-rank ones to about 1e-14 (the SVD's rounding), the dense
    one with its explicit inverse of A_w only to about 1e-10."""
    rng = np.random.default_rng(0)
    w, v = rng.uniform(0, 1, dense.n), rng.standard_normal(dense.n)
    w[[1, 5]] = 0.0  # sensors switched off
    value, g, hv = dense.exact(w, v)
    assert dense.value(w) == pytest.approx(value, rel=1e-11)
    assert rel(dense.gradient(w), g) < 1e-9 and rel(dense.hessp(w, v), hv) < 1e-9
    for gram in (False, True):
        low = dense.low_rank(gram=gram)
        assert low.value(w) == pytest.approx(value, rel=1e-13)
        for f in GRADIENT_FORMULAS:
            assert rel(low.gradient(w, f), g) < 1e-12, f
        for f in HESSP_FORMULAS:
            assert rel(low.hessp(w, v, f), hv) < 1e-12, f


def test_hessp_is_the_hessian_times_v(small_objective):
    obj = small_objective
    rng = np.random.default_rng(1)
    w, v = rng.uniform(0.05, 0.9, obj.n), rng.standard_normal(obj.n)
    hv = obj.hessian(w) @ v
    for f in HESSP_FORMULAS:
        assert rel(obj.hessp(w, v, f), hv) < 1e-11, f
    sub = obj.restrict(on=[0, 2], off=[4])  # fixed sensors: a base matrix, gram rows restricted
    ws, vs = w[sub.sensors], v[sub.sensors]
    for f in HESSP_FORMULAS:
        assert rel(sub.hessp(ws, vs, f), sub.hessian(ws) @ vs) < 1e-11, f
    for f in GRADIENT_FORMULAS:
        assert rel(sub.gradient(ws, f), sub.gradient(ws, "paper")) < 1e-12, f


def test_gram_choice(small, monkeypatch):
    import reddomoed.objective

    assert AOptimal(small["obs"], small["sensors"], gram=True)._gram is not None
    assert AOptimal(small["obs"], small["sensors"], gram=False)._gram is None
    AOptimal(small["obs"], small["sensors"])  # "auto": timed, either way
    monkeypatch.setattr(reddomoed.objective, "GRAM_MEMORY_SHARE", 1e-15)  # no Grams within the limit
    obj = AOptimal(small["obs"], small["sensors"])
    assert obj._gram is None
    w = np.full(obj.n, 0.3)
    assert rel(obj.gradient(w, "gram"), obj.gradient(w, "paper")) < 1e-12  # built on demand
    with pytest.raises(ValueError):
        obj.gradient(w, "nope")
