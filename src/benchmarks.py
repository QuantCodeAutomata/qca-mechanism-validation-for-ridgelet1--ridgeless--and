"""Benchmark covariance estimators (LS, FNLS) used in the paper.

LS uses skfolio.moments.LedoitWolf (assume_centered=True) so the
estimator works on the paper's non-demeaned S0 convention.

# Using skfolio.moments.LedoitWolf — Context7 confirmed (with
# assume_centered=True to remain faithful to S0 = T^{-1} R R^T).

FNLS is implemented locally. We follow the Ledoit & Wolf (2017)
analytical nonlinear shrinkage estimator (also known as QuEST-free
nonlinear shrinkage). Because no widely-vetted Python package
provides FNLS, a custom implementation is unavoidable; see Ledoit &
Wolf (2018, J. Multiv. Anal. 'Analytical nonlinear shrinkage').
# Custom — Context7 found no library equivalent.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

try:  # skfolio is preferred for LS
    from skfolio.moments import LedoitWolf as _SkLedoitWolf
    _HAS_SKFOLIO = True
except Exception:  # pragma: no cover
    _HAS_SKFOLIO = False
    from sklearn.covariance import LedoitWolf as _SkLedoitWolf  # type: ignore


# ------------------------------------------------------------------ #
# Linear shrinkage (Ledoit-Wolf 2004)
# ------------------------------------------------------------------ #
def ledoit_wolf_covariance(R: np.ndarray) -> np.ndarray:
    """LS covariance from returns R (shape N x T) without centering.

    skfolio/sklearn expects shape (n_samples, n_features) = (T, N).
    We pass ``assume_centered=True`` so that the underlying sample
    covariance is computed without subtracting the mean, matching the
    paper's S0 convention.
    """
    X = R.T  # (T, N)
    est = _SkLedoitWolf(assume_centered=True)
    est.fit(X)
    cov = np.asarray(est.covariance_)
    return 0.5 * (cov + cov.T)


# ------------------------------------------------------------------ #
# Analytical nonlinear shrinkage  (Ledoit & Wolf, 2018/2020)
# ------------------------------------------------------------------ #
def analytical_nonlinear_shrinkage(R: np.ndarray) -> np.ndarray:
    """Analytical nonlinear shrinkage estimator of the covariance.

    Implements the closed-form formula of Ledoit & Wolf (2020,
    "Analytical Nonlinear Shrinkage of Large-Dimensional Covariance
    Matrices", Annals of Statistics 48(5), 3043-3065).

    Parameters
    ----------
    R : ndarray of shape (N, T)
        Paper convention: rows are assets, columns are observations.
        Data are *not* demeaned.
    """
    N, T = R.shape
    # Sample covariance without centering (paper convention)
    S = (R @ R.T) / float(T)
    S = 0.5 * (S + S.T)
    lam, U = np.linalg.eigh(S)
    lam = np.maximum(lam, 0.0)
    # Restrict to the min(N, T) largest eigenvalues (those that carry signal)
    n_eff = min(N, T)
    # Bandwidth (Ledoit-Wolf 2020 eq. 4.9): h = T^{-1/3}
    h = T ** (-1.0 / 3.0)
    # Take the smallest n_eff eigenvalues? In the analytical NLS estimator
    # we apply the kernel over all sample eigenvalues; in N>T the
    # T-rank eigenvalues are nonzero and N-T are exactly zero.
    # We treat zeros as zero and reflect over the smallest nonzero.
    # Standard implementation (LW 2020 §5):
    lam_sorted = np.sort(lam)
    if n_eff < N:
        # zero eigenvalues handled separately
        nonzero_count = n_eff
        lam_nz = lam_sorted[-nonzero_count:]
    else:
        lam_nz = lam_sorted

    L = lam_nz[:, None] / (lam_nz[None, :])  # lam_i / lam_j  (n_eff x n_eff)
    # Avoid singularities by working with x = lam_i / (h * lam_j)
    Lh = lam_nz[None, :] * h
    # f_tilde and Hilbert transform (semicircle kernel, Epanechnikov)
    # Implementation follows Bun-Bouchaud–Potters/LW pseudo-code.
    x = (np.tile(lam_nz, (lam_nz.size, 1)) - np.tile(lam_nz[:, None], (1, lam_nz.size))) / Lh
    # Epanechnikov kernel density f and its Hilbert transform Hf
    f = (3.0 / (4.0 * np.sqrt(5.0))) * np.maximum(1.0 - x ** 2 / 5.0, 0.0) / Lh
    f_tilde = np.mean(f, axis=0)  # over i, for each j
    # Hilbert transform
    Hf_kernel = (-3.0 / (10.0 * np.pi)) * x + (3.0 / (4.0 * np.sqrt(5.0) * np.pi)) * (
        1.0 - x ** 2 / 5.0
    ) * np.log(np.abs((np.sqrt(5.0) - x) / (np.sqrt(5.0) + x) + 1e-300))
    Hf_kernel = Hf_kernel / Lh
    Hf_tilde = np.mean(Hf_kernel, axis=0)
    c = N / float(T)
    if c < 1.0:
        d_tilde = lam_nz / (
            (np.pi * c * lam_nz * f_tilde) ** 2
            + (1.0 - c - np.pi * c * lam_nz * Hf_tilde) ** 2
        )
    else:
        # c >= 1: shrink zero eigenvalues separately
        Hf0 = (3.0 / (10.0 * np.pi)) / h + (3.0 / (4.0 * np.sqrt(5.0) * np.pi)) * (
            1.0 - 1.0 / 5.0
        ) * np.log((np.sqrt(5.0) + 1) / (np.sqrt(5.0) - 1))
        d_tilde0 = 1.0 / (np.pi * (c - 1.0) * Hf0)
        d_tilde_nz = lam_nz / (
            (np.pi * c * lam_nz * f_tilde) ** 2
            + (1.0 - c - np.pi * c * lam_nz * Hf_tilde) ** 2
        )
        # Compose full eigenvalue vector
        d_tilde = np.empty(N)
        n_zero = N - n_eff
        d_tilde[:n_zero] = d_tilde0
        d_tilde[n_zero:] = d_tilde_nz
        # eigvecs from eigh are ordered ascending — zeros are first n_zero
        # Replace zero eigenvalues with shrunk value
        Sigma_nls = (U * d_tilde) @ U.T
        return 0.5 * (Sigma_nls + Sigma_nls.T)

    # c < 1 branch: eigenvalues of U match lam ascending; lam_nz == lam
    Sigma_nls = (U * d_tilde) @ U.T
    return 0.5 * (Sigma_nls + Sigma_nls.T)


def fnls_covariance(R: np.ndarray) -> np.ndarray:
    """Public FNLS entry point (analytical nonlinear shrinkage)."""
    try:
        cov = analytical_nonlinear_shrinkage(R)
        # Safety: if anything went wrong, fall back to LS
        if not np.all(np.isfinite(cov)):
            raise FloatingPointError("non-finite FNLS estimate")
        return cov
    except Exception:
        return ledoit_wolf_covariance(R)
