"""Portfolio weight estimators used in the paper replication.

All estimators take a non-demeaned sample second-moment matrix
``S0 = T^{-1} R R^T`` (R has shape ``N x T``) following the paper's
explicit convention rather than the package default of centering.

# Custom — Context7 found no library equivalent for paper-specific
# Ridgelet1 / Ridgelet2 / exact ZVP weight constructions.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


# ------------------------------------------------------------------ #
# Sample second moment
# ------------------------------------------------------------------ #
def sample_second_moment(R: np.ndarray) -> np.ndarray:
    """Return ``S0 = T^{-1} R R^T`` (paper convention, no demeaning).

    Parameters
    ----------
    R : ndarray of shape (N, T)
        Return matrix with rows indexing assets and columns indexing
        time observations.
    """
    if R.ndim != 2:
        raise ValueError("R must be a 2-D array (N x T)")
    N, T = R.shape
    if T == 0:
        raise ValueError("T must be > 0")
    return (R @ R.T) / float(T)


# ------------------------------------------------------------------ #
# Ridgelet1 weights:  (S0 + tau I)^{-1} 1, normalised to sum to one.
# ------------------------------------------------------------------ #
def ridgelet1_weights(S0: np.ndarray, tau: float = 1e-8) -> np.ndarray:
    """Compute Ridgelet1 portfolio weights with a tiny identity ridge."""
    N = S0.shape[0]
    A = S0 + tau * np.eye(N)
    ones = np.ones(N)
    # scipy.linalg.solve for symmetric positive definite system
    x = sla.solve(A, ones, assume_a="sym")
    s = ones @ x
    if not np.isfinite(s) or abs(s) < 1e-300:
        raise FloatingPointError("Ridgelet1 normaliser is ~zero or non-finite")
    return x / s


# ------------------------------------------------------------------ #
# Ridgelet2 weights:  (S0 + tau Omega_hat)^{-1} 1
# ------------------------------------------------------------------ #
def ridgelet2_weights(
    S0: np.ndarray, Omega_hat: np.ndarray, tau: float = 1e-8
) -> np.ndarray:
    """Ridgelet2 portfolio: identity ridge replaced by Omega_hat."""
    N = S0.shape[0]
    A = S0 + tau * Omega_hat
    ones = np.ones(N)
    # Symmetrise to mitigate floating point drift
    A = 0.5 * (A + A.T)
    try:
        x = sla.solve(A, ones, assume_a="sym")
    except np.linalg.LinAlgError:
        x = sla.lstsq(A, ones)[0]
    s = ones @ x
    if not np.isfinite(s) or abs(s) < 1e-300:
        raise FloatingPointError("Ridgelet2 normaliser is ~zero or non-finite")
    return x / s


# ------------------------------------------------------------------ #
# Ridgeless (pseudoinverse) weights
# ------------------------------------------------------------------ #
def ridgeless_weights(S0: np.ndarray) -> np.ndarray:
    """Ridgeless / pseudoinverse based minimum variance portfolio."""
    N = S0.shape[0]
    ones = np.ones(N)
    S_pinv = np.linalg.pinv(S0)
    x = S_pinv @ ones
    s = ones @ x
    if not np.isfinite(s) or abs(s) < 1e-300:
        raise FloatingPointError("Ridgeless normaliser is ~zero or non-finite")
    return x / s


# ------------------------------------------------------------------ #
# Exact minimum-l2-norm zero-variance portfolio
# ------------------------------------------------------------------ #
def exact_zvp_weights(S0: np.ndarray, tol_factor: float = 1e-10) -> np.ndarray:
    """Closed-form minimum-l2-norm zero-variance portfolio.

    Solves ``min ||omega||^2  s.t.  R^T omega = 0, 1^T omega = 1`` via
    ``omega = P_S^perp 1 / (1^T P_S^perp 1)`` with
    ``P_S^perp = I - U U^T`` where ``U`` collects the eigenvectors of
    ``S0`` associated with nonzero eigenvalues.
    """
    N = S0.shape[0]
    S0_sym = 0.5 * (S0 + S0.T)
    eigvals, eigvecs = np.linalg.eigh(S0_sym)
    if eigvals.size == 0:
        raise ValueError("Empty S0")
    tol = max(eigvals.max(), 0.0) * tol_factor
    mask = eigvals > tol
    U = eigvecs[:, mask]
    ones = np.ones(N)
    # P_perp @ 1  =  1 - U (U^T 1)
    proj = ones - U @ (U.T @ ones)
    denom = ones @ proj
    if denom <= 0 or not np.isfinite(denom):
        raise FloatingPointError(
            "Exact ZVP denominator non-positive; 1 may lie in span(R)"
        )
    return proj / denom


# ------------------------------------------------------------------ #
# Plug-in MVP from arbitrary covariance estimate
# ------------------------------------------------------------------ #
def plugin_mvp_weights(Sigma_hat: np.ndarray) -> np.ndarray:
    """Plug-in MVP: ``Sigma_hat^{-1} 1`` normalised."""
    N = Sigma_hat.shape[0]
    ones = np.ones(N)
    A = 0.5 * (Sigma_hat + Sigma_hat.T)
    try:
        x = sla.solve(A, ones, assume_a="sym")
    except np.linalg.LinAlgError:
        x = np.linalg.pinv(A) @ ones
    s = ones @ x
    if abs(s) < 1e-300 or not np.isfinite(s):
        raise FloatingPointError("Plug-in MVP normaliser ~ zero")
    return x / s


def equal_weights(N: int) -> np.ndarray:
    """Equal-weight portfolio."""
    return np.full(N, 1.0 / N)
