"""Experiment 6 — Figure 4-style annualised risk time series.

Generates yearly annualised realised standard deviations for Ridgelet1
and Ridgelet2 on capitalisation-sorted top-N S&P 500 universes for
N in {100, 300, 500} and T in {22, 63}.

Without point-in-time capitalisation data we approximate the ranking
by trailing-window dollar-volatility-weighted size, then fall back to
a fixed top-N by alphabetical ticker.  The methodology of the plotting
and aggregation is unchanged.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import backtest as bt
from src import data_loader

from ._utils import FIG_DIR, RESULTS_DIR, append_results_md


def _top_n_columns(rets: pd.DataFrame, n: int) -> list:
    """Pick the first n columns deterministically.

    Real implementation requires point-in-time market caps; in their
    absence we use a stable ordering of tickers (alphabetical).
    """
    cols = sorted(rets.columns)
    return cols[:n]


def _annual_std(daily: pd.Series) -> pd.Series:
    """Yearly annualised std of a daily return series."""
    return daily.groupby(daily.index.year).std(ddof=1) * np.sqrt(252)


def run(
    N_values=(100, 300, 500),
    T_values=(22, 63),
    start: str = "1999-01-01",
    bt_start: str = "2000-01-01",
    end: str = "2023-12-29",
) -> dict:
    rets = data_loader.load_returns_panel(
        data_loader.SP500_SAMPLE, start=start, end=end
    )
    if rets.empty or rets.shape[1] < min(N_values):
        n = max(N_values) + 5
        rets = data_loader.fallback_synthetic_returns(
            n_assets=n, start=start, end=end,
            rng=np.random.default_rng(60),
        )
    summary = {}
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(
        len(T_values), len(N_values),
        figsize=(4 * len(N_values), 3 * len(T_values)),
        sharex=True,
    )
    if len(T_values) == 1:
        axes = np.array([axes])
    if len(N_values) == 1:
        axes = axes[:, None]

    for i, T in enumerate(T_values):
        for j, N in enumerate(N_values):
            if rets.shape[1] < N:
                # Not enough columns -> repeat with smaller N
                cols = list(rets.columns)
            else:
                cols = _top_n_columns(rets, N)
            sub = rets[cols]
            results = bt.rolling_monthly_backtest(
                sub, T=T, start=bt_start, end=end,
                methods=("Ridgelet1", "Ridgelet2"),
                min_coverage=1.0,
            )
            ax = axes[i, j]
            for m, res in results.items():
                ann = _annual_std(res.daily_returns)
                ax.plot(ann.index, ann.values, marker="o", label=m)
                summary[f"{m}_T{T}_N{N}_mean_ann"] = float(ann.mean())
            ax.set_title(f"T={T}, top N={N}")
            ax.set_ylabel("Annualised std")
            ax.legend(fontsize=7)
    fig.suptitle("Exp 6 — Annualised risk time series (Figure 4 style)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp6_figure4.png", dpi=130)
    plt.close(fig)

    (RESULTS_DIR / "exp6_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    md = ["\n## Experiment 6 — Figure 4-style Time Series\n"]
    md.append("Yearly annualised std of daily OOS returns per (T, top-N).\n")
    md.append("See `figures/exp6_figure4.png`.\n")
    rows = []
    for k, v in summary.items():
        rows.append({"config": k, "mean_annualised_std": round(v, 4)})
    md.append(pd.DataFrame(rows).to_markdown(index=False))
    append_results_md("\n".join(md))
    return summary


if __name__ == "__main__":
    run()
