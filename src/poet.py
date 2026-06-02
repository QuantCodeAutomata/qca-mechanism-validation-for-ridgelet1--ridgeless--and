"""POET (Principal Orthogonal complEment Thresholding) estimator.

Implements the residual covariance estimator described in Fan, Liao
and Mincheva (2013) and adopted by the paper to construct Omega_hat
for Ridgelet2.

# Custom — Context7 found no Python package that exactly reproduces
# the paper's adaptive-threshold POET with CV tuning for MVP.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


# ------------------------------------------------------------------ #
# Factor-number selection: Ahn–Horenstein (2013) eigenvalue ratio
# ------------------------------------------------------------------ #
def ahn_horenstein_r(eigvals: np.ndarray, r_max: int = 10) -> int:
    """Pick r maximising eigvals[i]/eigvals[i+1] for i = 0..r_max-1."""
    ev = np.sort(eigvals)[::-1]
    r_max = min(r_max, len(ev) - 1)
    ratios = []
    for i in range(r_max):
        denom = ev[i + 1] if ev[i + 1] > 1e-16 else 1e-16
        ratios.append(ev[i] / denom)
    if not ratios:
        return 1
    return int(np.argmax(ratios) + 1)


# ------------------------------------------------------------------ #
# Adaptive thresholding (soft thresholding on the off-diagonal)
# ------------------------------------------------------------------ #
def adaptive_threshold(
    S_u: np.ndarray, theta_hat: np.ndarray, C1: float, eta_T: float
) -> np.ndarray:
    """Soft-threshold the off-diagonal of S_u; preserve diagonal.

    The element-wise threshold is ``T_ij = C1 * sqrt(theta_hat_ij * eta_T)``.
    """
    N = S_u.shape[0]
    out = S_u.copy()
    thr = C1 * np.sqrt(np.maximum(theta_hat * eta_T, 0.0))
    off_diag_mask = ~np.eye(N, dtype=bool)
    soft = np.sign(out) * np.maximum(np.abs(out) - thr, 0.0)
    out[off_diag_mask] = soft[off_diag_mask]
    # symmetrise (numerical hygiene)
    out = 0.5 * (out + out.T)
    return out


def _pd_floor(M: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Project a symmetric matrix to PD by flooring eigenvalues."""
    M = 0.5 * (M + M.T)
    w, V = np.linalg.eigh(M)
    w = np.maximum(w, floor)
    return (V * w) @ V.T


# ------------------------------------------------------------------ #
# POET core
# ------------------------------------------------------------------ #
def poet_estimate(
    R: np.ndarray,
    r: Optional[int] = None,
    C1: float = 0.5,
    r_max: int = 10,
    pd_floor: float = 1e-6,
) -> dict:
    """Estimate the idiosyncratic covariance Omega_hat using POET.

    Parameters
    ----------
    R : ndarray, shape (N, T)
        Return matrix (paper convention).
    r : int, optional
        Number of factors. If None, selected by Ahn-Horenstein on the
        eigenvalues of S0 = T^{-1} R R^T.
    C1 : float
        Threshold constant.
    r_max : int
        Upper bound for factor-number selection.

    Returns
    -------
    dict with keys: Omega_hat, r, eigvals, S0, S_u, theta_hat
    """
    N, T = R.shape
    S0 = (R @ R.T) / float(T)
    S0 = 0.5 * (S0 + S0.T)
    eigvals, eigvecs = np.linalg.eigh(S0)
    # sort descending
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    if r is None:
        r = ahn_horenstein_r(eigvals, r_max=min(r_max, N - 1))
    r = max(1, min(r, N - 1))
    # Residual second-moment component
    Lr = eigvecs[:, :r] * eigvals[:r]
    factor_cov = Lr @ eigvecs[:, :r].T  # = U_r diag(lam) U_r^T
    S_u = S0 - factor_cov
    S_u = 0.5 * (S_u + S_u.T)
    # Residuals u_hat = R - B_hat F_hat where B_hat = U_r * sqrt(lam),
    # F_hat = sqrt(lam)^{-1} U_r^T R   -->  B_hat F_hat = U_r U_r^T R
    Ur = eigvecs[:, :r]
    factor_part = Ur @ (Ur.T @ R)
    u_hat = R - factor_part  # shape (N, T)
    # theta_hat_{ij} = T^{-1} sum_t (u_it u_jt - sigma_hat_ij)^2
    # Compute element-wise via outer products averaged over t.
    # To avoid O(N^2 T) memory we accumulate in a single pass.
    sigma_hat = (u_hat @ u_hat.T) / float(T)
    # theta_hat = E[(u_i u_j - sigma_hat_ij)^2]
    # = T^{-1} sum_t (u_it u_jt)^2  -  sigma_hat_ij^2
    sq_uu = (u_hat ** 2) @ (u_hat.T ** 2) / float(T)
    theta_hat = sq_uu - sigma_hat ** 2
    theta_hat = np.maximum(theta_hat, 0.0)
    # eta_T per Fan, Liao & Mincheva (2013): sqrt(log N / T) + 1/sqrt(N)
    eta_T = np.sqrt(np.log(max(N, 2)) / float(T)) + 1.0 / np.sqrt(N)
    Omega_thresh = adaptive_threshold(sigma_hat, theta_hat, C1=C1, eta_T=eta_T)
    Omega_hat = _pd_floor(Omega_thresh, floor=pd_floor)
    return {
        "Omega_hat": Omega_hat,
        "r": r,
        "eigvals": eigvals,
        "S0": S0,
        "S_u": sigma_hat,
        "theta_hat": theta_hat,
        "eta_T": eta_T,
        "C1": C1,
    }


# ------------------------------------------------------------------ #
# 5-fold CV for C1 selection
# ------------------------------------------------------------------ #
def cv_select_C1(
    R: np.ndarray,
    C1_grid: Optional[np.ndarray] = None,
    n_splits: int = 5,
    r: Optional[int] = None,
    tau: float = 1e-8,
    pd_floor: float = 1e-6,
) -> dict:
    """Pick C1 by minimising mean validation portfolio variance.

    Folds are formed over time indices (chronological blocks) to avoid
    look-ahead. For each candidate C1 we estimate Omega_hat from the
    training folds, build the Ridgelet2 portfolio using the training
    S0, and score it on the held-out fold using realised variance.
    """
    from .estimators import ridgelet2_weights  # local import to avoid cycle

    N, T = R.shape
    if C1_grid is None:
        C1_grid = np.array([0.1, 0.25, 0.5, 1.0, 2.0])
    fold_size = max(1, T // n_splits)
    folds = []
    for k in range(n_splits):
        a = k * fold_size
        b = (k + 1) * fold_size if k < n_splits - 1 else T
        folds.append((a, b))

    scores = np.zeros_like(C1_grid, dtype=float)
    for i, C1 in enumerate(C1_grid):
        fold_scores = []
        for a, b in folds:
            train_idx = np.r_[0:a, b:T]
            if train_idx.size < 2 or b - a < 1:
                continue
            R_tr = R[:, train_idx]
            R_val = R[:, a:b]
            try:
                est = poet_estimate(R_tr, r=r, C1=C1, pd_floor=pd_floor)
                S0_tr = (R_tr @ R_tr.T) / float(R_tr.shape[1])
                w = ridgelet2_weights(S0_tr, est["Omega_hat"], tau=tau)
                # realised portfolio variance on validation fold
                rp = w @ R_val
                fold_scores.append(float(np.var(rp, ddof=1)))
            except Exception:
                fold_scores.append(np.inf)
        scores[i] = np.mean(fold_scores) if fold_scores else np.inf
    best_idx = int(np.nanargmin(scores))
    return {
        "C1_grid": C1_grid,
        "scores": scores,
        "C1_best": float(C1_grid[best_idx]),
    }
