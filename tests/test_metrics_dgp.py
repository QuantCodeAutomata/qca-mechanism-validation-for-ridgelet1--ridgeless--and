"""Tests for src/metrics.py and src/dgp.py."""
from __future__ import annotations

import numpy as np
import pytest

from src import dgp, estimators, metrics


def test_oracle_variance_matches_inverse_formula():
    Sigma = np.array([[2.0, 0.5], [0.5, 1.0]])
    expected = 1.0 / (np.ones(2) @ np.linalg.solve(Sigma, np.ones(2)))
    assert abs(metrics.oracle_variance(Sigma) - expected) < 1e-12


def test_relative_variance_at_oracle_is_one():
    Sigma = np.array([[2.0, 0.5], [0.5, 1.0]])
    omega_star = np.linalg.solve(Sigma, np.ones(2))
    omega_star = omega_star / omega_star.sum()
    assert abs(metrics.relative_variance(omega_star, Sigma) - 1.0) < 1e-10


def test_relative_risk_nonnegative():
    Sigma = np.eye(4) + 0.2
    w = np.array([0.5, 0.5, 0.0, 0.0])
    rr = metrics.relative_risk(w, Sigma)
    assert rr >= 0


def test_one_factor_sigma_is_pd():
    rng = np.random.default_rng(0)
    Sigma, b = dgp.one_factor_sigma(50, rng=rng)
    assert Sigma.shape == (50, 50)
    assert np.all(np.linalg.eigvalsh(Sigma) > 0)
    assert b.shape == (50,)


def test_sparse_omega_is_pd_and_symmetric():
    rng = np.random.default_rng(0)
    Om = dgp.sparse_omega(40, rng=rng)
    assert np.allclose(Om, Om.T)
    assert np.all(np.linalg.eigvalsh(Om) > 0)


def test_simulate_returns_gaussian_shape():
    rng = np.random.default_rng(0)
    Sigma, _ = dgp.one_factor_sigma(10, rng=rng)
    R = dgp.simulate_returns_gaussian(Sigma, 25, rng)
    assert R.shape == (10, 25)


def test_simulate_returns_t5_has_finite_covariance():
    rng = np.random.default_rng(0)
    Sigma, _ = dgp.one_factor_sigma(10, rng=rng)
    R = dgp.simulate_returns_t5(Sigma, 500, rng)
    assert R.shape == (10, 500)
    # Sample covariance should be finite and roughly the same order as Sigma
    S = (R @ R.T) / 500
    assert np.all(np.isfinite(S))


def test_interpolation_residual_zero_for_orthogonal_omega():
    # R has shape N x T = 4 x 3 (paper convention)
    R = np.eye(4)[:, :3]
    # Pick omega in the null space of R (the last basis vector)
    omega = np.array([0.0, 0.0, 0.0, 1.0])
    assert metrics.interpolation_residual(omega, R) < 1e-12
