"""Monthly-rebalanced rolling-window backtest engine.

Used by experiments 5 and 6.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from . import benchmarks, estimators
from . import poet as poet_mod


WeightFn = Callable[[np.ndarray], np.ndarray]


def make_weight_functions() -> Dict[str, WeightFn]:
    """Factory returning ``method_name -> weight_function(R)`` dict.

    Each function accepts an ``(N, T)`` return matrix and returns the
    portfolio weights for that estimator.
    """

    def w_ridgelet1(R: np.ndarray) -> np.ndarray:
        S0 = estimators.sample_second_moment(R)
        return estimators.ridgelet1_weights(S0, tau=1e-8)

    def w_ridgelet2(R: np.ndarray) -> np.ndarray:
        S0 = estimators.sample_second_moment(R)
        est = poet_mod.poet_estimate(R, C1=0.5)
        return estimators.ridgelet2_weights(S0, est["Omega_hat"], tau=1e-8)

    def w_ls(R: np.ndarray) -> np.ndarray:
        cov = benchmarks.ledoit_wolf_covariance(R)
        return estimators.plugin_mvp_weights(cov)

    def w_fnls(R: np.ndarray) -> np.ndarray:
        cov = benchmarks.fnls_covariance(R)
        return estimators.plugin_mvp_weights(cov)

    def w_ew(R: np.ndarray) -> np.ndarray:
        return estimators.equal_weights(R.shape[0])

    def w_ridgeless(R: np.ndarray) -> np.ndarray:
        S0 = estimators.sample_second_moment(R)
        return estimators.ridgeless_weights(S0)

    return {
        "Ridgelet1": w_ridgelet1,
        "Ridgelet2": w_ridgelet2,
        "LS": w_ls,
        "FNLS": w_fnls,
        "EW": w_ew,
        "Ridgeless": w_ridgeless,
    }


@dataclass
class BacktestResult:
    method: str
    T: int
    daily_returns: pd.Series  # daily OOS portfolio returns

    def annualised_std(self, periods: int = 252) -> float:
        return float(self.daily_returns.std(ddof=1) * np.sqrt(periods))


def _month_starts(index: pd.DatetimeIndex) -> List[pd.Timestamp]:
    """Return the first trading day of each month present in ``index``."""
    s = pd.Series(index=index, data=range(len(index)))
    starts = s.groupby([index.year, index.month]).head(1).index
    return list(pd.DatetimeIndex(starts))


def rolling_monthly_backtest(
    returns: pd.DataFrame,
    T: int,
    methods: Optional[Iterable[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    min_coverage: float = 1.0,
) -> Dict[str, BacktestResult]:
    """Run a monthly-rebalanced backtest with trailing window ``T``.

    Parameters
    ----------
    returns : DataFrame
        Daily return panel (rows=dates, columns=tickers).
    T : int
        Trailing window length in trading days.
    methods : iterable of str, optional
        Subset of method names. Defaults to all.
    start, end : str, optional
        Backtest period bounds.
    min_coverage : float
        Minimum fraction of observed returns each asset must have over
        the trailing window to be included (1.0 = complete cases).
    """
    if methods is None:
        methods = list(make_weight_functions().keys())
    wfns = make_weight_functions()

    rets = returns.copy()
    rets.index = pd.DatetimeIndex(rets.index)
    if start is not None:
        rets = rets[rets.index >= pd.Timestamp(start)]
    if end is not None:
        rets = rets[rets.index <= pd.Timestamp(end)]

    month_starts = _month_starts(rets.index)
    # Skip the first months until we have a full trailing window
    daily_oos: Dict[str, List[pd.Series]] = {m: [] for m in methods}

    for i, ms in enumerate(month_starts):
        idx_pos = rets.index.get_loc(ms)
        if isinstance(idx_pos, slice):  # safety
            idx_pos = idx_pos.start
        if idx_pos < T:
            continue
        # Trailing window ends the day before ms
        train_slice = rets.iloc[idx_pos - T : idx_pos]
        # Holding period: ms (inclusive) through end of next month - 1 day
        if i + 1 < len(month_starts):
            hold = rets.loc[ms : month_starts[i + 1] - pd.Timedelta(days=1)]
        else:
            hold = rets.loc[ms:]
        if hold.empty:
            continue
        # Universe screening: keep assets with sufficient coverage in train
        coverage = train_slice.notna().mean(axis=0)
        eligible = coverage[coverage >= min_coverage].index
        if len(eligible) < 2:
            continue
        # Also require presence in holding period to compute returns
        eligible = eligible.intersection(hold.columns)
        train_arr = train_slice[eligible].to_numpy()
        if np.isnan(train_arr).any():
            # Fill any remaining NaNs with zeros (transparent rule)
            train_arr = np.nan_to_num(train_arr, nan=0.0)
        R_train = train_arr.T  # (N, T)
        hold_arr = hold[eligible].to_numpy()
        hold_arr = np.nan_to_num(hold_arr, nan=0.0)  # missing -> zero return
        for m in methods:
            try:
                w = wfns[m](R_train)
            except Exception:
                continue
            port_returns = hold_arr @ w  # (n_hold_days,)
            daily_oos[m].append(
                pd.Series(port_returns, index=hold.index, name=m)
            )

    results: Dict[str, BacktestResult] = {}
    for m in methods:
        if daily_oos[m]:
            s = pd.concat(daily_oos[m]).sort_index()
            # Deduplicate any month-boundary overlap
            s = s[~s.index.duplicated(keep="first")]
        else:
            s = pd.Series(dtype=float, name=m)
        results[m] = BacktestResult(method=m, T=T, daily_returns=s)
    return results
