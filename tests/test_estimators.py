"""Unit tests for src/estimators.py."""
from __future__ import annotations

import numpy as np
import pytest

from src import dgp, estimators, metrics


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(0)


def _sample(N: int, T: int, rng) -> np.ndarray:
    Sigma, _ = dgp.one_factor_sigma(N, sigma2=0.5, rng=rng)
    return dgp.simulate_returns_gaussian(Sigma, T, rng), Sigma


# ------------------------------------------------------------------ #
def test_sample_second_moment_shape_and_symmetry(rng):
    R = rng.standard_normal((10, 20))
    S0 = estimators.sample_second_moment(R)
    assert S0.shape == (10, 10)
    assert np.allclose(S0, S0.T)


def test_ridgelet1_weights_sum_to_one(rng):
    R, _ = _sample(30, 40, rng)
    S0 = estimators.sample_second_moment(R)
    w = estimators.ridgelet1_weights(S0, tau=1e-8)
    assert abs(w.sum() - 1.0) < 1e-10


def test_ridgelet1_isv_near_zero_when_N_gt_T(rng):
    """Paper's central mechanism — Ridgelet1 ISV → 0 when N > T."""
    R, _ = _sample(N=80, T=20, rng=rng)
    S0 = estimators.sample_second_moment(R)
    w = estimators.ridgelet1_weights(S0, tau=1e-8)
    assert metrics.in_sample_variance(w, S0) < 1e-10


def test_ridgeless_does_not_interpolate_when_N_gt_T(rng):
    """Paper's counter-mechanism — ridgeless ISV stays positive."""
    R, _ = _sample(N=80, T=20, rng=rng)
    S0 = estimators.sample_second_moment(R)
    w = estimators.ridgeless_weights(S0)
    assert metrics.in_sample_variance(w, S0) > 1e-4


def test_exact_zvp_interpolates(rng):
    R, _ = _sample(N=80, T=20, rng=rng)
    S0 = estimators.sample_second_moment(R)
    w = estimators.exact_zvp_weights(S0)
    assert metrics.in_sample_variance(w, S0) < 1e-14
    assert metrics.interpolation_residual(w, R) < 1e-9
    assert abs(w.sum() - 1.0) < 1e-10


def test_ridgelet1_converges_to_exact_zvp(rng):
    """Smaller tau → closer to omega_exa."""
    R, _ = _sample(N=120, T=25, rng=rng)
    S0 = estimators.sample_second_moment(R)
    w_exa = estimators.exact_zvp_weights(S0)
    d_large = np.linalg.norm(
        estimators.ridgelet1_weights(S0, tau=1e-4) - w_exa
    )
    d_small = np.linalg.norm(
        estimators.ridgelet1_weights(S0, tau=1e-10) - w_exa
    )
    assert d_small < d_large


def test_ridgelet1_and_ridgeless_close_when_N_lt_T(rng):
    """When S0 is invertible the tiny ridge is negligible."""
    R, _ = _sample(N=10, T=200, rng=rng)
    S0 = estimators.sample_second_moment(R)
    w1 = estimators.ridgelet1_weights(S0, tau=1e-8)
    wL = estimators.ridgeless_weights(S0)
    assert np.linalg.norm(w1 - wL) < 1e-5


def test_ridgelet2_uses_omega_ridge():
    """Identity Omega in Ridgelet2 reproduces Ridgelet1."""
    rng = np.random.default_rng(1)
    R, _ = _sample(N=40, T=60, rng=rng)
    S0 = estimators.sample_second_moment(R)
    w1 = estimators.ridgelet1_weights(S0, tau=1e-6)
    w2 = estimators.ridgelet2_weights(S0, np.eye(40), tau=1e-6)
    assert np.allclose(w1, w2, atol=1e-10)


def test_plugin_mvp_weights_sum_to_one():
    Sigma = np.eye(5) + 0.1
    w = estimators.plugin_mvp_weights(Sigma)
    assert abs(w.sum() - 1.0) < 1e-12


def test_equal_weights_sum_to_one():
    w = estimators.equal_weights(7)
    assert w.shape == (7,)
    assert abs(w.sum() - 1.0) < 1e-12
