"""Risk and diagnostic metrics used across experiments."""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def in_sample_variance(omega: np.ndarray, S0: np.ndarray) -> float:
    """omega^T S0 omega."""
    return float(omega @ (S0 @ omega))


def oos_variance(omega: np.ndarray, Sigma: np.ndarray) -> float:
    """True out-of-sample variance using population Sigma."""
    return float(omega @ (Sigma @ omega))


def oracle_variance(Sigma: np.ndarray) -> float:
    """V(omega*) = (1^T Sigma^{-1} 1)^{-1}."""
    N = Sigma.shape[0]
    ones = np.ones(N)
    A = 0.5 * (Sigma + Sigma.T)
    x = sla.solve(A, ones, assume_a="pos")
    return float(1.0 / (ones @ x))


def relative_variance(omega: np.ndarray, Sigma: np.ndarray) -> float:
    """V(omega)/V(omega*)."""
    return oos_variance(omega, Sigma) / oracle_variance(Sigma)


def relative_risk(omega: np.ndarray, Sigma: np.ndarray) -> float:
    """sqrt(RV) - 1, as in the paper."""
    return float(np.sqrt(relative_variance(omega, Sigma)) - 1.0)


def interpolation_residual(omega: np.ndarray, R: np.ndarray) -> float:
    """||R^T omega||_2 — measures interpolation of training data."""
    return float(np.linalg.norm(R.T @ omega))


def budget_residual(omega: np.ndarray) -> float:
    """|1^T omega - 1|."""
    return float(abs(omega.sum() - 1.0))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def annualised_std(daily_returns: np.ndarray, periods: int = 252) -> float:
    """std(daily returns) * sqrt(periods)."""
    return float(np.std(daily_returns, ddof=1) * np.sqrt(periods))
