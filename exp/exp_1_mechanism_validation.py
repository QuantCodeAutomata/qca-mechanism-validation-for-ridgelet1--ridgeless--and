"""Experiment 1 — Mechanism validation for Ridgelet1, Ridgeless and
the exact zero-variance portfolio in the high-dimensional regime.

Reproduces the key numerical claim of the paper that Ridgelet1 with a
tiny fixed ridge ``tau=1e-8`` behaves like an approximate minimum-l2
zero-variance portfolio when ``N > T`` and that the pseudoinverse-based
ridgeless portfolio does not interpolate the training data.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for headless runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import dgp, estimators, metrics

from ._utils import FIG_DIR, RESULTS_DIR, append_results_md


# ------------------------------------------------------------------ #
def run(
    N_grid=(10, 20, 40, 60, 100, 200, 400, 600, 800, 1000),
    T_values=(22, 44, 63),
    n_reps: int = 20,
    tau_grid=(1e-4, 1e-6, 1e-8, 1e-10),
    tau_main: float = 1e-8,
    seed: int = 12345,
) -> pd.DataFrame:
    rows = []
    for T in T_values:
        for N in N_grid:
            for rep in range(n_reps):
                rng = np.random.default_rng(seed + 1000 * T + N * 7 + rep)
                Sigma, _b = dgp.one_factor_sigma(N, sigma2=0.5, rng=rng)
                R = dgp.simulate_returns_gaussian(Sigma, T, rng)
                S0 = estimators.sample_second_moment(R)

                # Estimators
                w_tau = estimators.ridgelet1_weights(S0, tau=tau_main)
                try:
                    w_plus = estimators.ridgeless_weights(S0)
                except Exception:
                    w_plus = np.full(N, np.nan)
                try:
                    w_exa = estimators.exact_zvp_weights(S0)
                except Exception:
                    w_exa = np.full(N, np.nan)

                row = {
                    "T": T,
                    "N": N,
                    "rep": rep,
                    "isv_ridgelet1": metrics.in_sample_variance(w_tau, S0),
                    "isv_ridgeless": (
                        metrics.in_sample_variance(w_plus, S0)
                        if np.all(np.isfinite(w_plus))
                        else np.nan
                    ),
                    "isv_exact_zvp": (
                        metrics.in_sample_variance(w_exa, S0)
                        if np.all(np.isfinite(w_exa))
                        else np.nan
                    ),
                    "interp_ridgelet1": metrics.interpolation_residual(w_tau, R),
                    "interp_ridgeless": (
                        metrics.interpolation_residual(w_plus, R)
                        if np.all(np.isfinite(w_plus))
                        else np.nan
                    ),
                    "budget_ridgelet1": metrics.budget_residual(w_tau),
                    "oos_ridgelet1": metrics.oos_variance(w_tau, Sigma),
                    "oos_ridgeless": (
                        metrics.oos_variance(w_plus, Sigma)
                        if np.all(np.isfinite(w_plus))
                        else np.nan
                    ),
                }
                if np.all(np.isfinite(w_exa)) and np.all(np.isfinite(w_tau)):
                    row["dist_to_exa"] = float(np.linalg.norm(w_tau - w_exa))
                    row["cos_to_exa"] = metrics.cosine_similarity(w_tau, w_exa)
                else:
                    row["dist_to_exa"] = np.nan
                    row["cos_to_exa"] = np.nan
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp1_mechanism.csv", index=False)

    # ---- Tau robustness sub-study at one (T, N) where N >> T ----
    tau_rows = []
    rng = np.random.default_rng(seed + 99)
    T_tau, N_tau = 22, 400
    Sigma, _ = dgp.one_factor_sigma(N_tau, sigma2=0.5, rng=rng)
    R = dgp.simulate_returns_gaussian(Sigma, T_tau, rng)
    S0 = estimators.sample_second_moment(R)
    w_exa = estimators.exact_zvp_weights(S0)
    for tau in tau_grid:
        w_tau = estimators.ridgelet1_weights(S0, tau=tau)
        tau_rows.append(
            {
                "tau": tau,
                "isv": metrics.in_sample_variance(w_tau, S0),
                "interp": metrics.interpolation_residual(w_tau, R),
                "dist_to_exa": float(np.linalg.norm(w_tau - w_exa)),
                "cos_to_exa": metrics.cosine_similarity(w_tau, w_exa),
            }
        )
    tau_df = pd.DataFrame(tau_rows)
    tau_df.to_csv(RESULTS_DIR / "exp1_tau_robustness.csv", index=False)

    _make_plots(df, tau_df, T_values)
    _write_summary(df, tau_df)
    return df


# ------------------------------------------------------------------ #
def _make_plots(df: pd.DataFrame, tau_df: pd.DataFrame, T_values) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    agg = (
        df.groupby(["T", "N"])
        .mean(numeric_only=True)
        .reset_index()
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for T in T_values:
        sub = agg[agg["T"] == T].sort_values("N")
        axes[0].plot(sub["N"], sub["isv_ridgelet1"], "o-", label=f"Ridgelet1 T={T}")
        axes[0].plot(sub["N"], sub["isv_ridgeless"], "s--", label=f"Ridgeless T={T}")
    axes[0].set_xscale("log")
    axes[0].set_yscale("symlog", linthresh=1e-14)
    axes[0].set_xlabel("N")
    axes[0].set_ylabel("In-sample variance")
    axes[0].set_title("In-sample variance vs N")
    axes[0].legend(fontsize=7)

    for T in T_values:
        sub = agg[agg["T"] == T].sort_values("N")
        axes[1].plot(sub["N"], sub["interp_ridgelet1"], "o-", label=f"Ridgelet1 T={T}")
        axes[1].plot(sub["N"], sub["interp_ridgeless"], "s--", label=f"Ridgeless T={T}")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("N")
    axes[1].set_ylabel("||R^T omega||")
    axes[1].set_title("Interpolation residual vs N")
    axes[1].legend(fontsize=7)

    for T in T_values:
        sub = agg[(agg["T"] == T) & agg["dist_to_exa"].notna()].sort_values("N")
        axes[2].plot(sub["N"], sub["dist_to_exa"], "o-", label=f"T={T}")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("N")
    axes[2].set_ylabel("||omega_tau - omega_exa||")
    axes[2].set_title("Ridgelet1 vs exact ZVP")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp1_mechanism.png", dpi=130)
    plt.close(fig)

    # Tau robustness plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(tau_df["tau"], tau_df["dist_to_exa"], "o-", label="||omega_tau - omega_exa||")
    ax.loglog(tau_df["tau"], tau_df["interp"], "s-", label="||R^T omega_tau||")
    ax.set_xlabel("tau")
    ax.set_ylabel("Metric value")
    ax.set_title("Ridgelet1 convergence to exact ZVP (T=22, N=400)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp1_tau_robustness.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ #
def _write_summary(df: pd.DataFrame, tau_df: pd.DataFrame) -> None:
    over = df[df["N"] > df["T"]]
    under = df[df["N"] < df["T"]]
    summary = {
        "n_replications": int(df["rep"].nunique()),
        "fraction_machine_interpolation_ridgelet1_N>T": float(
            (over["isv_ridgelet1"] < 1e-12).mean()
        ),
        "fraction_machine_interpolation_ridgeless_N>T": float(
            (over["isv_ridgeless"] < 1e-12).mean()
        ),
        "mean_dist_to_exact_zvp_ridgelet1_N>T": float(over["dist_to_exa"].mean()),
        "mean_cos_to_exact_zvp_ridgelet1_N>T": float(over["cos_to_exa"].mean()),
        "mean_isv_ridgeless_N>T": float(over["isv_ridgeless"].mean()),
        "mean_isv_ridgelet1_N<T": float(under["isv_ridgelet1"].mean()),
        "mean_isv_ridgeless_N<T": float(under["isv_ridgeless"].mean()),
    }
    (RESULTS_DIR / "exp1_summary.json").write_text(json.dumps(summary, indent=2))

    md = ["\n## Experiment 1 — Mechanism Validation\n"]
    md.append("**Setup.** One-factor Sigma = b b^T + 0.5 I, Gaussian returns, "
              f"tau=1e-8, {summary['n_replications']} replications per (T, N).\n")
    md.append("\n### Key numerical findings (N > T regime)\n")
    md.append(
        f"- Fraction of replications with Ridgelet1 ISV < 1e-12: "
        f"**{summary['fraction_machine_interpolation_ridgelet1_N>T']:.3f}**"
    )
    md.append(
        f"- Fraction of replications with Ridgeless ISV < 1e-12: "
        f"**{summary['fraction_machine_interpolation_ridgeless_N>T']:.3f}**"
    )
    md.append(
        f"- Mean ‖omega_tau − omega_exact‖₂ (N>T): "
        f"**{summary['mean_dist_to_exact_zvp_ridgelet1_N>T']:.3e}**"
    )
    md.append(
        f"- Mean cosine(omega_tau, omega_exact) (N>T): "
        f"**{summary['mean_cos_to_exact_zvp_ridgelet1_N>T']:.6f}**"
    )
    md.append(
        f"- Mean Ridgeless ISV (N>T): "
        f"**{summary['mean_isv_ridgeless_N>T']:.3e}**"
    )
    md.append("\n### Tau robustness at T=22, N=400\n")
    md.append(tau_df.to_markdown(index=False, floatfmt=".3e"))
    md.append("\n\nFigures: `figures/exp1_mechanism.png`, `figures/exp1_tau_robustness.png`.\n")
    append_results_md("\n".join(md))


if __name__ == "__main__":
    run()
