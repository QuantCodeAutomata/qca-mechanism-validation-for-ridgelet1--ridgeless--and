"""Data-generating processes for the simulation experiments.

Provides one-factor covariance construction, sparse-Omega calibration,
and Gaussian / t5 sample generation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy import stats


# ------------------------------------------------------------------ #
# One-factor covariance
# ------------------------------------------------------------------ #
def one_factor_sigma(
    N: int,
    sigma2: float = 0.5,
    b_low: float = 0.5,
    b_high: float = 1.5,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build Sigma = b b^T + sigma2 * I_N from a single random loading vector."""
    rng = rng if rng is not None else np.random.default_rng(0)
    b = rng.uniform(b_low, b_high, size=N)
    Sigma = np.outer(b, b) + sigma2 * np.eye(N)
    return Sigma, b


# ------------------------------------------------------------------ #
# Sparse idiosyncratic Omega (Setting 2)
# ------------------------------------------------------------------ #
def sparse_omega(
    N: int,
    diag_low: float = 0.4,
    diag_high: float = 0.8,
    sparsity: float = 0.02,
    off_low: float = 0.05,
    off_high: float = 0.20,
    rng: Optional[np.random.Generator] = None,
    pd_floor: float = 1e-3,
) -> np.ndarray:
    """Construct sparse positive-definite Omega.

    Off-diagonal entries are nonzero with probability ``sparsity``.
    After symmetrising we floor small eigenvalues to keep Omega PD.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    diag = rng.uniform(diag_low, diag_high, size=N)
    Omega = np.diag(diag)
    iu = np.triu_indices(N, k=1)
    n_off = iu[0].size
    mask = rng.random(n_off) < sparsity
    signs = rng.choice([-1.0, 1.0], size=n_off)
    vals = rng.uniform(off_low, off_high, size=n_off) * signs
    vals = vals * mask
    Omega[iu] = vals
    Omega = Omega + Omega.T - np.diag(np.diag(Omega))
    # PD enforcement via eigenvalue flooring
    w, V = np.linalg.eigh(Omega)
    w = np.maximum(w, pd_floor)
    Omega = (V * w) @ V.T
    Omega = 0.5 * (Omega + Omega.T)
    return Omega


def factor_sigma_with_omega(
    N: int,
    Omega: np.ndarray,
    b_low: float = 0.5,
    b_high: float = 1.5,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sigma = b b^T + Omega with random loading vector."""
    rng = rng if rng is not None else np.random.default_rng(0)
    b = rng.uniform(b_low, b_high, size=N)
    Sigma = np.outer(b, b) + Omega
    Sigma = 0.5 * (Sigma + Sigma.T)
    return Sigma, b


# ------------------------------------------------------------------ #
# Sample generation
# ------------------------------------------------------------------ #
def sigma_sqrt(Sigma: np.ndarray) -> np.ndarray:
    """Symmetric matrix square root via eigendecomposition."""
    w, V = np.linalg.eigh(0.5 * (Sigma + Sigma.T))
    w = np.maximum(w, 0.0)
    return (V * np.sqrt(w)) @ V.T


@dataclass
class SimSample:
    R: np.ndarray  # N x T
    Sigma: np.ndarray


def simulate_returns_gaussian(
    Sigma: np.ndarray, T: int, rng: np.random.Generator
) -> np.ndarray:
    """Generate r_t ~ N(0, Sigma), return matrix shape (N, T)."""
    N = Sigma.shape[0]
    L = sigma_sqrt(Sigma)
    Z = rng.standard_normal(size=(N, T))
    return L @ Z


def simulate_returns_t5(
    Sigma: np.ndarray,
    T: int,
    rng: np.random.Generator,
    df: int = 5,
    standardize: bool = True,
) -> np.ndarray:
    """Generate r_t = Sigma^{1/2} w_t with w_t iid t_df entries.

    If ``standardize`` we rescale t draws to unit variance so that
    Cov(r_t) = Sigma exactly (paper's Sigma-scaling interpretation).
    """
    N = Sigma.shape[0]
    L = sigma_sqrt(Sigma)
    Z = stats.t.rvs(df=df, size=(N, T), random_state=rng)
    if standardize and df > 2:
        Z = Z / np.sqrt(df / (df - 2))
    return L @ Z
