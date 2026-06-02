"""Tests for the rolling backtest engine."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import backtest, data_loader


def test_make_weight_functions_keys():
    fns = backtest.make_weight_functions()
    for k in ("Ridgelet1", "Ridgelet2", "LS", "FNLS", "EW", "Ridgeless"):
        assert k in fns


def test_rolling_monthly_backtest_runs_on_synthetic():
    rets = data_loader.fallback_synthetic_returns(
        n_assets=30, start="2010-01-04", end="2012-12-30",
        rng=np.random.default_rng(7),
    )
    out = backtest.rolling_monthly_backtest(
        rets, T=22, methods=("Ridgelet1", "EW"), min_coverage=1.0
    )
    for m, res in out.items():
        assert isinstance(res.daily_returns, pd.Series)
        assert res.daily_returns.notna().any()
        ann = res.annualised_std()
        assert ann > 0 and ann < 5.0


def test_weights_sum_to_one_on_one_window():
    rng = np.random.default_rng(11)
    R = rng.standard_normal((40, 30))  # N=40, T=30 (N>T)
    fns = backtest.make_weight_functions()
    for m, fn in fns.items():
        w = fn(R)
        assert abs(w.sum() - 1.0) < 1e-6, f"{m} budget violated"
