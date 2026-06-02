"""Experiment 2 — Double-descent risk curves for Ridgelet1 vs Ridgeless.

Reproduces the paper's Figure 1 / Figure 3 phenomenology in the
high-dimensional MVP problem. We compute out-of-sample variance using
the true Sigma so the curves expose the structural risk profile.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import dgp, estimators, metrics

from ._utils import FIG_DIR, RESULTS_DIR, append_results_md


DEFAULT_N_GRID = (
    5, 10, 15, 20, 22, 25, 30, 40, 50, 63, 80, 100, 150, 200, 300, 400, 600, 800, 1000
)


def run(
    T_values=(22, 44, 63),
    N_grid=DEFAULT_N_GRID,
    n_reps: int = 30,
    tau_main: float = 1e-8,
    tau_robust=(1e-8, 1e-10),
    seed: int = 20240,
) -> pd.DataFrame:
    """Run the Monte Carlo grid and return aggregated risk metrics."""
    rows = []
    for T in T_values:
        for N in N_grid:
            for rep in range(n_reps):
                rng = np.random.default_rng(seed + T * 1000 + N * 7 + rep)
                Sigma, _ = dgp.one_factor_sigma(N, sigma2=0.5, rng=rng)
                R = dgp.simulate_returns_gaussian(Sigma, T, rng)
                S0 = estimators.sample_second_moment(R)
                # Ridgelet1 (main tau)
                w1 = estimators.ridgelet1_weights(S0, tau=tau_main)
                # Ridgeless
                try:
                    wL = estimators.ridgeless_weights(S0)
                    isv_L = metrics.in_sample_variance(wL, S0)
                    oos_L = metrics.oos_variance(wL, Sigma)
                    rv_L = oos_L / metrics.oracle_variance(Sigma)
                except Exception:
                    isv_L = oos_L = rv_L = np.nan
                oracle_v = metrics.oracle_variance(Sigma)
                row = {
                    "T": T,
                    "N": N,
                    "rep": rep,
                    "tau": tau_main,
                    "isv_R1": metrics.in_sample_variance(w1, S0),
                    "oos_R1": metrics.oos_variance(w1, Sigma),
                    "rv_R1": metrics.oos_variance(w1, Sigma) / oracle_v,
                    "rr_R1": np.sqrt(metrics.oos_variance(w1, Sigma) / oracle_v) - 1,
                    "isv_Less": isv_L,
                    "oos_Less": oos_L,
                    "rv_Less": rv_L,
                    "rr_Less": np.sqrt(rv_L) - 1 if rv_L == rv_L else np.nan,
                    "V_oracle": oracle_v,
                }
                # Tau robustness (additional small tau)
                for tau_r in tau_robust:
                    if tau_r == tau_main:
                        continue
                    w = estimators.ridgelet1_weights(S0, tau=tau_r)
                    row[f"rv_R1_tau{tau_r:.0e}"] = (
                        metrics.oos_variance(w, Sigma) / oracle_v
                    )
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp2_double_descent.csv", index=False)
    _make_plots(df, T_values, N_grid)
    _summarise(df, T_values)
    return df


def _make_plots(df: pd.DataFrame, T_values, N_grid) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    agg = df.groupby(["T", "N"]).mean(numeric_only=True).reset_index()

    # ---- Figure 1 style: T=22 only ----
    if 22 in T_values:
        sub = agg[agg["T"] == 22].sort_values("N")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(sub["N"], sub["oos_R1"], "o-", label="Ridgelet1 OOS variance")
        ax.plot(sub["N"], sub["oos_Less"], "s--", label="Ridgeless OOS variance")
        ax.plot(sub["N"], sub["isv_R1"], "v:", label="Ridgelet1 in-sample variance")
        ax.plot(sub["N"], sub["isv_Less"], "^:", label="Ridgeless in-sample variance")
        ax.plot(sub["N"], sub["V_oracle"], "k-", lw=1, label="Oracle variance")
        ax.axvline(22, color="red", linestyle="--", alpha=0.5, label="N = T")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.set_xlabel("N (assets)")
        ax.set_ylabel("Variance")
        ax.set_title("Figure 1-style decomposition (T = 22)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "exp2_figure1_style.png", dpi=130)
        plt.close(fig)

    # ---- Figure 3 style: relative risk vs N for each T ----
    fig, ax = plt.subplots(figsize=(8, 5))
    palette = sns.color_palette("tab10", n_colors=len(T_values))
    for col, T in zip(palette, T_values):
        sub = agg[agg["T"] == T].sort_values("N")
        ax.plot(sub["N"], sub["rr_R1"], "o-", color=col, label=f"Ridgelet1 T={T}")
        ax.plot(sub["N"], sub["rr_Less"], "s--", color=col, alpha=0.7,
                label=f"Ridgeless T={T}")
        ax.axvline(T, color=col, linestyle=":", alpha=0.4)
    ax.set_xscale("log")
    ax.set_xlabel("N (assets)")
    ax.set_ylabel("Mean relative risk  sqrt(RV) - 1")
    ax.set_title("Figure 3-style: double descent in relative risk")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp2_figure3_style.png", dpi=130)
    plt.close(fig)


def _summarise(df: pd.DataFrame, T_values) -> None:
    rep_count = int(df["rep"].nunique())
    summary = {"n_reps": rep_count}
    md = ["\n## Experiment 2 — Double-Descent Risk Curves\n"]
    md.append(
        f"**Setup.** One-factor Sigma, Gaussian returns, tau=1e-8, "
        f"{rep_count} Monte Carlo replications per grid point.\n"
    )
    # Identify the peak relative risk for Ridgelet1 in each T
    md.append("### Peak relative risk for Ridgelet1 (and N where it occurs)\n")
    md.append("| T | N* (peak) | mean RR at peak |\n|---|----------:|----------------:|")
    for T in T_values:
        sub = (
            df[df["T"] == T]
            .groupby("N")["rr_R1"]
            .mean()
            .reset_index()
        )
        idx = sub["rr_R1"].idxmax()
        summary[f"peak_N_T{T}"] = int(sub.loc[idx, "N"])
        summary[f"peak_RR_T{T}"] = float(sub.loc[idx, "rr_R1"])
        md.append(
            f"| {T} | {int(sub.loc[idx, 'N'])} | {sub.loc[idx, 'rr_R1']:.4f} |"
        )
    md.append(
        "\nRidgeless tends to diverge once N > T, while Ridgelet1 declines "
        "after the peak (double-descent).\n"
    )
    md.append("Figures: `figures/exp2_figure1_style.png`, `figures/exp2_figure3_style.png`.\n")
    (RESULTS_DIR / "exp2_summary.json").write_text(json.dumps(summary, indent=2))
    append_results_md("\n".join(md))


if __name__ == "__main__":
    run()
