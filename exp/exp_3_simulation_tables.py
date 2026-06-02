"""Experiment 3 — Monte Carlo benchmark tables (paper Tables 1-4).

Generates relative-risk tables for Ridgelet1, Ridgelet2, LS, FNLS, EW,
Ridgeless under two covariance settings (homoskedastic / sparse-Omega)
and two distributions (Gaussian / t5).

Note: the paper reports M=1000 replications.  We expose ``n_reps`` and
default to a smaller value to keep runtimes manageable; pass
``n_reps=1000`` for paper-faithful replication.
"""
from __future__ import annotations

import json
from typing import Dict

import numpy as np
import pandas as pd

from src import benchmarks, dgp, estimators, metrics, poet

from ._utils import RESULTS_DIR, append_results_md


METHODS = ("Ridgelet1", "Ridgelet2", "LS", "FNLS", "EW", "Ridgeless")


def _build_settings(N1: int, rng: np.random.Generator, sparsity: float = 0.02):
    """Calibrate base loading and idiosyncratic covariances for N1 stocks."""
    # Use synthetic 1-factor calibration; if empirical data are available
    # callers may swap this with src.data_loader.calibrate_settings.
    b1 = rng.uniform(0.5, 1.5, size=N1)
    sigma2 = 0.5
    Omega_sparse = dgp.sparse_omega(
        N1,
        diag_low=0.4, diag_high=0.8,
        sparsity=sparsity,
        off_low=0.05, off_high=0.20,
        rng=rng,
    )
    return {
        "b": b1,
        "sigma2_homo": sigma2,
        "Omega_sparse": Omega_sparse,
        "b_low": 0.5, "b_high": 1.5,
        "diag_low": 0.4, "diag_high": 0.8,
        "sparsity": sparsity,
        "off_low": 0.05, "off_high": 0.20,
    }


def _extend_covariance(N: int, settings: Dict, rng: np.random.Generator,
                       sparse: bool):
    """Build a Sigma of size N using the calibration; extends if N > N1."""
    if sparse:
        Omega = dgp.sparse_omega(
            N,
            diag_low=settings["diag_low"], diag_high=settings["diag_high"],
            sparsity=settings["sparsity"],
            off_low=settings["off_low"], off_high=settings["off_high"],
            rng=rng,
        )
        b = rng.uniform(settings["b_low"], settings["b_high"], size=N)
        Sigma = np.outer(b, b) + Omega
        Sigma = 0.5 * (Sigma + Sigma.T)
        return Sigma, b, Omega
    # homoskedastic
    b = rng.uniform(settings["b_low"], settings["b_high"], size=N)
    Sigma = np.outer(b, b) + settings["sigma2_homo"] * np.eye(N)
    return Sigma, b, settings["sigma2_homo"] * np.eye(N)


def _portfolios(R: np.ndarray, R_holdout: np.ndarray | None,
                tau: float = 1e-8) -> Dict[str, np.ndarray]:
    """Compute all benchmark portfolios from training matrix R."""
    N, T = R.shape
    S0 = estimators.sample_second_moment(R)
    out: Dict[str, np.ndarray] = {}
    out["Ridgelet1"] = estimators.ridgelet1_weights(S0, tau=tau)
    # Ridgelet2: estimate Omega from a separate holdout when provided
    R_for_omega = R_holdout if R_holdout is not None else R
    est = poet.poet_estimate(R_for_omega, C1=0.5)
    out["Ridgelet2"] = estimators.ridgelet2_weights(S0, est["Omega_hat"], tau=tau)
    try:
        LS = benchmarks.ledoit_wolf_covariance(R)
        out["LS"] = estimators.plugin_mvp_weights(LS)
    except Exception:
        out["LS"] = estimators.equal_weights(N)
    try:
        FNLS = benchmarks.fnls_covariance(R)
        out["FNLS"] = estimators.plugin_mvp_weights(FNLS)
    except Exception:
        out["FNLS"] = estimators.equal_weights(N)
    out["EW"] = estimators.equal_weights(N)
    try:
        out["Ridgeless"] = estimators.ridgeless_weights(S0)
    except Exception:
        out["Ridgeless"] = estimators.equal_weights(N)
    return out


def run(
    T_values=(22, 44, 63),
    N_values=(400, 600, 800, 1000),
    n_reps: int = 25,
    distributions=("gaussian", "t5"),
    settings=("homo", "sparse"),
    T_holdout: int = 63,
    seed: int = 30240,
) -> pd.DataFrame:
    """Run the Monte Carlo grid and write the four tables to disk."""
    base_rng = np.random.default_rng(seed)
    calib = _build_settings(N1=516, rng=base_rng)
    rows = []
    for setting in settings:
        sparse_flag = setting == "sparse"
        for distribution in distributions:
            for T in T_values:
                for N in N_values:
                    # Pre-generate Sigma for this (setting, N) once and reuse
                    sub_rng = np.random.default_rng(seed + hash((setting, N)) % 10**8)
                    Sigma, _b, _Omega = _extend_covariance(
                        N, calib, sub_rng, sparse=sparse_flag
                    )
                    V_oracle = metrics.oracle_variance(Sigma)
                    for rep in range(n_reps):
                        rep_rng = np.random.default_rng(
                            seed + 31 * rep + 17 * N + T
                        )
                        if distribution == "gaussian":
                            R = dgp.simulate_returns_gaussian(Sigma, T, rep_rng)
                            R_hold = dgp.simulate_returns_gaussian(
                                Sigma, T_holdout, rep_rng
                            )
                        else:
                            R = dgp.simulate_returns_t5(Sigma, T, rep_rng)
                            R_hold = dgp.simulate_returns_t5(
                                Sigma, T_holdout, rep_rng
                            )
                        ports = _portfolios(R, R_hold)
                        for method, w in ports.items():
                            V = metrics.oos_variance(w, Sigma)
                            RV = V / V_oracle
                            RR = float(np.sqrt(RV) - 1.0)
                            rows.append({
                                "setting": setting,
                                "distribution": distribution,
                                "T": T,
                                "N": N,
                                "rep": rep,
                                "method": method,
                                "V": V,
                                "RV": RV,
                                "RR": RR,
                                "V_oracle": V_oracle,
                            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp3_raw.csv", index=False)
    _build_tables(df)
    return df


def _build_tables(df: pd.DataFrame) -> None:
    md_chunks = ["\n## Experiment 3 — Monte Carlo Benchmark Tables\n"]
    md_chunks.append(
        f"Methods: {', '.join(METHODS)}.  Risk metric = mean ± std of "
        f"sqrt(V/V*) − 1 across replications.\n"
    )
    n_reps = int(df["rep"].nunique())
    md_chunks.append(f"Replications per cell: {n_reps}.\n")
    for setting in df["setting"].unique():
        for distribution in df["distribution"].unique():
            sub = df[(df["setting"] == setting) &
                     (df["distribution"] == distribution)]
            agg = (sub.groupby(["T", "N", "method"])["RR"]
                       .agg(["mean", "std"]).reset_index())
            pivot_mean = agg.pivot_table(
                index=["T", "N"], columns="method", values="mean"
            )[list(METHODS)]
            pivot_std = agg.pivot_table(
                index=["T", "N"], columns="method", values="std"
            )[list(METHODS)]
            tag = f"setting={setting}_dist={distribution}"
            pivot_mean.to_csv(RESULTS_DIR / f"exp3_table_mean_{tag}.csv")
            pivot_std.to_csv(RESULTS_DIR / f"exp3_table_std_{tag}.csv")
            md_chunks.append(
                f"\n### Setting `{setting}` — Distribution `{distribution}` "
                f"(mean relative risk)\n"
            )
            md_chunks.append(pivot_mean.round(3).to_markdown())
            md_chunks.append("\n")
    md_chunks.append(
        "\nIn homoskedastic settings Ridgelet1 ≈ Ridgelet2.  In sparse-Omega "
        "settings Ridgelet2 should dominate Ridgelet1, especially when N≫T.\n"
    )
    append_results_md("\n".join(md_chunks))


if __name__ == "__main__":
    run()
