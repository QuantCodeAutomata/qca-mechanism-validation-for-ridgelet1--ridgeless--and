# Ridgelet1 / Ridgelet2 / Ridgeless — Replication Repository

Replication of the paper's core claim that the **Ridgelet1** portfolio
(`(S_0 + τ I)^{-1} 1` normalised, with a tiny fixed `τ = 1e-8`) is the
appropriate approximate minimum-variance portfolio when the asset
dimension `N` exceeds the training sample size `T`, while the
pseudoinverse-based ridgeless portfolio is *not*.

The repository implements:

| Estimator | Where |
|-----------|-------|
| Ridgelet1 / Ridgelet2 / Exact ZVP / Ridgeless | `src/estimators.py` (custom — Context7 found no library equivalent) |
| Linear shrinkage (LS) | `src/benchmarks.py` (uses `skfolio.moments.LedoitWolf(assume_centered=True)`) |
| Analytical nonlinear shrinkage (FNLS) | `src/benchmarks.py` (custom — Ledoit & Wolf 2020) |
| POET adaptive-threshold `Ω̂` + CV | `src/poet.py` |
| Monthly-rebalanced backtest engine | `src/backtest.py` |
| One-factor / sparse-Ω DGP + Gaussian/t₅ samplers | `src/dgp.py` |
| Daily adjusted-price loader (Massive → yfinance → synthetic) | `src/data_loader.py` |

## Repository layout

```
.
├── data/                  daily price cache (parquet)
├── src/                   core implementation
├── exp/                   six experiments (exp_1 … exp_6)
├── tests/                 pytest unit + integration tests
├── results/               raw CSVs, RESULTS.md summary, figures/
├── run_all.py             entry point — runs every experiment
└── conftest.py
```

## Quick start

```bash
pip install -r requirements.txt
pytest -q                      # unit + integration tests
python run_all.py --fast       # smoke-test all six experiments
python run_all.py              # full run (paper-scale grids)
```

For the empirical backtests (exp 5, 6) export `MASSIVE_API_KEY` if you
want adjusted daily returns from the Massive REST API; otherwise the
loader falls back to `yfinance`, and finally to a deterministic
synthetic panel so the pipeline always produces output.

## Experiments

| # | Title | File |
|---|-------|------|
| 1 | Mechanism validation (Ridgelet1 vs Ridgeless vs Exact ZVP) | `exp/exp_1_mechanism_validation.py` |
| 2 | Double-descent risk curves | `exp/exp_2_double_descent.py` |
| 3 | Monte Carlo benchmark tables (Gaussian + t₅, homo + sparse Ω) | `exp/exp_3_simulation_tables.py` |
| 4 | POET Ridgelet2 oracle-optimality study | `exp/exp_4_poet_ridgelet2.py` |
| 5 | Empirical monthly-rebalanced backtest (S&P 500 + Nikkei 225) | `exp/exp_5_empirical_backtest.py` |
| 6 | Figure 4-style annualised-risk time series | `exp/exp_6_figure4_time_series.py` |

All experiments write a section to `results/RESULTS.md`, raw CSVs to
`results/`, and figures to `results/figures/`.

## Reproducibility notes

* `S_0 = T^{-1} R R^T` is computed **without demeaning** — the paper's
  convention. We pass `assume_centered=True` to the skfolio Ledoit-Wolf
  estimator to remain consistent.
* All Ridgelet solves use `scipy.linalg.solve(... assume_a="pos")`
  instead of explicit inverses; the exact ZVP is built from `numpy.linalg.eigh`
  with a tolerance of `λ_max · 1e-10`.
* Random seeds are propagated explicitly through every experiment.
