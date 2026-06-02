"""Experiment 4 — POET-based Ridgelet2 oracle-optimality study.

Compares Ridgelet1 (identity ridge), Ridgelet2 with estimated Omega_hat
from POET, and Oracle-Ridgelet2 with the true Omega plugged in.
Also studies threshold-constant CV, factor-number selection, and a
holdout-vs-in-sample comparison for Omega estimation.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import dgp, estimators, metrics, poet

from ._utils import FIG_DIR, RESULTS_DIR, append_results_md


def _make_factor_dgp(N: int, rng: np.random.Generator):
    """Build a factor-model DGP with sparse non-identity Omega."""
    Omega = dgp.sparse_omega(
        N, diag_low=0.4, diag_high=0.8,
        sparsity=0.02, off_low=0.05, off_high=0.20, rng=rng,
    )
    b = rng.uniform(0.5, 1.5, size=N)
    Sigma = np.outer(b, b) + Omega
    Sigma = 0.5 * (Sigma + Sigma.T)
    return Sigma, b, Omega


def run(
    T_values=(22, 44, 63),
    N_values=(400, 600, 1000),
    n_reps: int = 15,
    T_holdout: int = 63,
    tau: float = 1e-8,
    seed: int = 40240,
    cv_C1_grid=(0.1, 0.25, 0.5, 1.0, 2.0),
) -> pd.DataFrame:
    rng_master = np.random.default_rng(seed)
    rows = []
    for T in T_values:
        for N in N_values:
            sub_rng = np.random.default_rng(seed + 7 * N + T)
            Sigma, b, Omega_true = _make_factor_dgp(N, sub_rng)
            V_oracle = metrics.oracle_variance(Sigma)
            for rep in range(n_reps):
                rep_rng = np.random.default_rng(seed + 1009 * rep + 17 * N + T)
                R = dgp.simulate_returns_gaussian(Sigma, T, rep_rng)
                R_hold = dgp.simulate_returns_gaussian(Sigma, T_holdout, rep_rng)
                S0 = estimators.sample_second_moment(R)

                # 1. Ridgelet1
                w1 = estimators.ridgelet1_weights(S0, tau=tau)
                # 2. Ridgelet2 with POET-on-holdout, default C1
                est_h = poet.poet_estimate(R_hold, C1=0.5)
                w2_hold = estimators.ridgelet2_weights(S0, est_h["Omega_hat"], tau=tau)
                # 3. Ridgelet2 with POET on training sample
                est_t = poet.poet_estimate(R, C1=0.5)
                w2_train = estimators.ridgelet2_weights(S0, est_t["Omega_hat"], tau=tau)
                # 4. Oracle Ridgelet2
                w2_oracle = estimators.ridgelet2_weights(S0, Omega_true, tau=tau)
                # 5. CV-tuned C1 on holdout
                cv = poet.cv_select_C1(
                    R_hold, C1_grid=np.asarray(cv_C1_grid),
                    n_splits=min(5, max(2, T_holdout // 10)), tau=tau,
                )
                est_cv = poet.poet_estimate(R_hold, C1=cv["C1_best"])
                w2_cv = estimators.ridgelet2_weights(S0, est_cv["Omega_hat"], tau=tau)
                # 6. POET with true factor count r=1 fixed
                est_r1 = poet.poet_estimate(R_hold, r=1, C1=0.5)
                w2_r1 = estimators.ridgelet2_weights(S0, est_r1["Omega_hat"], tau=tau)

                omega_qual = float(
                    np.linalg.norm(est_h["Omega_hat"] - Omega_true) /
                    np.linalg.norm(Omega_true)
                )

                rv = lambda w: metrics.oos_variance(w, Sigma) / V_oracle  # noqa: E731
                rr = lambda w: float(np.sqrt(rv(w)) - 1.0)               # noqa: E731

                rows.append({
                    "T": T, "N": N, "rep": rep,
                    "rr_R1": rr(w1),
                    "rr_R2_holdout": rr(w2_hold),
                    "rr_R2_train": rr(w2_train),
                    "rr_R2_oracle": rr(w2_oracle),
                    "rr_R2_cv": rr(w2_cv),
                    "rr_R2_r1": rr(w2_r1),
                    "rv_R1": rv(w1),
                    "rv_R2_holdout": rv(w2_hold),
                    "rv_R2_oracle": rv(w2_oracle),
                    "Omega_relF": omega_qual,
                    "C1_cv": cv["C1_best"],
                    "r_selected": est_h["r"],
                })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp4_raw.csv", index=False)
    _make_plots(df)
    _summarise(df)
    return df


def _make_plots(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    agg = df.groupby(["T", "N"]).mean(numeric_only=True).reset_index()
    fig, axes = plt.subplots(1, len(agg["T"].unique()), figsize=(13, 4),
                             sharey=True)
    if len(agg["T"].unique()) == 1:
        axes = [axes]
    for ax, T in zip(axes, sorted(agg["T"].unique())):
        sub = agg[agg["T"] == T].sort_values("N")
        ax.plot(sub["N"], sub["rr_R1"], "o-", label="Ridgelet1")
        ax.plot(sub["N"], sub["rr_R2_holdout"], "s-", label="Ridgelet2 (holdout)")
        ax.plot(sub["N"], sub["rr_R2_cv"], "v--", label="Ridgelet2 (CV C1)")
        ax.plot(sub["N"], sub["rr_R2_oracle"], "k-", label="Oracle Ridgelet2")
        ax.set_xlabel("N")
        ax.set_title(f"T = {T}")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Mean relative risk")
    fig.suptitle("Exp 4 — POET Ridgelet2 vs Oracle Ridgelet2")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp4_gap_to_oracle.png", dpi=130)
    plt.close(fig)


def _summarise(df: pd.DataFrame) -> None:
    md = ["\n## Experiment 4 — POET Ridgelet2 vs Oracle\n"]
    md.append("Mean relative risk per (T, N), Gaussian factor model.\n")
    agg = (df.groupby(["T", "N"])
             .agg({"rr_R1": "mean", "rr_R2_holdout": "mean",
                   "rr_R2_train": "mean", "rr_R2_oracle": "mean",
                   "rr_R2_cv": "mean", "Omega_relF": "mean",
                   "C1_cv": "mean", "r_selected": "mean"})
             .reset_index())
    md.append(agg.round(4).to_markdown(index=False))
    delta = (df["rr_R2_holdout"] - df["rr_R2_oracle"]).abs().mean()
    summary = {
        "mean_gap_holdout_to_oracle": float(delta),
        "mean_Omega_relF": float(df["Omega_relF"].mean()),
        "mean_r_selected": float(df["r_selected"].mean()),
    }
    md.append(
        f"\nMean |RR(Ridgelet2) − RR(Oracle Ridgelet2)| = {delta:.4f}.\n"
    )
    (RESULTS_DIR / "exp4_summary.json").write_text(json.dumps(summary, indent=2))
    append_results_md("\n".join(md))


if __name__ == "__main__":
    run()
