"""The screened (working-set) relaxed solve against the plain one."""

import numpy as np
import pytest

from reddomoed import AOptimal, dc_continuation, solve_relaxed


@pytest.fixture(scope="module")
def synthetic():
    """200 sensors with two observations each, of strengths spread over two orders of magnitude, rank 20."""
    rng = np.random.default_rng(3)
    rank, m = 20, 200
    r = rng.standard_normal((rank, 2 * m)) * np.repeat(10.0 ** rng.uniform(-1.0, 0.5, m), 2)[None, :]
    q = np.linalg.qr(rng.standard_normal((rank, rank)))[0]
    chat = q @ np.diag(np.linspace(1.0, 0.1, rank)) @ q.T
    return AOptimal.from_factors(r, chat, np.repeat(np.arange(m), 2), gram=False)


@pytest.mark.parametrize("k", [1, 5, 20, 60, 150])
@pytest.mark.parametrize("warm", [False, True])
def test_screened_matches_plain(synthetic, k, warm):
    w0 = solve_relaxed(synthetic, max(k - 1, 1)).weights if warm and k > 1 else None
    plain = solve_relaxed(synthetic, k, w0=w0)
    screened = solve_relaxed(synthetic, k, w0=w0, screen=5)
    assert plain.optimal and screened.optimal
    assert screened.value == pytest.approx(plain.value, rel=1e-10)
    np.testing.assert_array_equal(screened.certificate.dominant, plain.certificate.dominant)
    np.testing.assert_array_equal(screened.certificate.free, plain.certificate.free)
    assert screened.solution.iterations["working_set"] < synthetic.n
    if k == 150:
        assert screened.solution.iterations["fixed_on"] > 0  # sensors fixed to 1 outside the working set


def test_screened_dc_steps(synthetic):
    k = 10
    rel = solve_relaxed(synthetic, k, screen=5)
    start = np.full(synthetic.n, k / synthetic.n)
    a = dc_continuation(synthetic, k, rel, start=start)
    b = dc_continuation(synthetic, k, rel, start=start, screen=5, certify_design=False)
    assert a.uncertified == b.uncertified == 0
    assert b.value == pytest.approx(a.value, rel=1e-9)
    assert a.certificate is not None and b.certificate is None


def test_screening_rounds(synthetic):
    """A working set too small for the optimum's support grows over several rounds."""
    rel = solve_relaxed(synthetic, 20, screen=2)
    assert rel.optimal and rel.solution.iterations["screen_rounds"] > 1
    assert rel.value == pytest.approx(solve_relaxed(synthetic, 20).value, rel=1e-10)
