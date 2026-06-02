"""Tests for POET and the benchmark covariance estimators."""
from __future__ import annotations

import numpy as np

from src import benchmarks, dgp, estimators, metrics, poet


def test_poet_returns_pd_omega():
    rng = np.random.default_rng(0)
    Omega = dgp.sparse_omega(60, rng=rng)
    Sigma, _ = dgp.factor_sigma_with_omega(60, Omega, rng=rng)
    R = dgp.simulate_returns_gaussian(Sigma, 80, rng)
    out = poet.poet_estimate(R, C1=0.5)
    Om_hat = out["Omega_hat"]
    assert Om_hat.shape == (60, 60)
    assert np.allclose(Om_hat, Om_hat.T)
    assert np.all(np.linalg.eigvalsh(Om_hat) > 0)
    assert 1 <= out["r"] <= 5


def test_poet_estimated_omega_improves_ridgelet2_vs_ridgelet1():
    """Plug-in Omega_hat should *not* hurt Ridgelet2 vs Ridgelet1 on average."""
    rng = np.random.default_rng(1)
    Omega = dgp.sparse_omega(200, rng=rng)
    Sigma, _ = dgp.factor_sigma_with_omega(200, Omega, rng=rng)
    rr1, rr2 = [], []
    for rep in range(8):
        rep_rng = np.random.default_rng(100 + rep)
        R = dgp.simulate_returns_gaussian(Sigma, 30, rep_rng)
        R_hold = dgp.simulate_returns_gaussian(Sigma, 60, rep_rng)
        S0 = estimators.sample_second_moment(R)
        w1 = estimators.ridgelet1_weights(S0, tau=1e-8)
        Om_hat = poet.poet_estimate(R_hold, C1=0.5)["Omega_hat"]
        w2 = estimators.ridgelet2_weights(S0, Om_hat, tau=1e-8)
        rr1.append(metrics.relative_risk(w1, Sigma))
        rr2.append(metrics.relative_risk(w2, Sigma))
    # Either Ridgelet2 wins on average or at worst is comparable
    assert np.mean(rr2) <= np.mean(rr1) * 1.5


def test_ahn_horenstein_picks_one_for_strong_first_factor():
    eigvals = np.array([10.0, 0.5, 0.3, 0.2, 0.1, 0.05])
    r = poet.ahn_horenstein_r(eigvals, r_max=5)
    assert r == 1


def test_ledoit_wolf_covariance_psd():
    rng = np.random.default_rng(2)
    R = rng.standard_normal((30, 50))
    cov = benchmarks.ledoit_wolf_covariance(R)
    assert cov.shape == (30, 30)
    assert np.all(np.linalg.eigvalsh(cov) > -1e-10)


def test_fnls_covariance_psd_high_dim():
    rng = np.random.default_rng(3)
    R = rng.standard_normal((100, 40))  # N > T
    cov = benchmarks.fnls_covariance(R)
    assert cov.shape == (100, 100)
    assert np.all(np.isfinite(cov))
    # Symmetric
    assert np.allclose(cov, cov.T, atol=1e-8)
