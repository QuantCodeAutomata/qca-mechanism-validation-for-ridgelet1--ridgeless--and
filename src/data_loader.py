"""Daily adjusted return data loader.

Primary source: Massive REST API (env var ``MASSIVE_API_KEY`` or
``MASSIVE_TOKEN``). Fallback: yfinance.

Local parquet cache lives in the project ``data/`` directory.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "cache"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _massive_key() -> Optional[str]:
    return os.getenv("MASSIVE_API_KEY") or os.getenv("MASSIVE_TOKEN")


# ------------------------------------------------------------------ #
# Single-ticker loader (with cache)
# ------------------------------------------------------------------ #
def load_daily_close(
    ticker: str,
    start: str,
    end: str,
    use_cache: bool = True,
) -> pd.Series:
    """Return a daily close-price series for ``ticker`` between dates.

    Tries Massive first, then yfinance. Returns an empty series on
    failure.
    """
    cache_path = DATA_DIR / f"{ticker.replace('/', '_')}_{start}_{end}.parquet"
    if use_cache and cache_path.exists():
        try:
            df = pd.read_parquet(cache_path)
            return df["close"].rename(ticker)
        except Exception:
            pass
    # ---- Massive ----
    key = _massive_key()
    if key:
        try:
            from massive import RESTClient

            client = RESTClient(api_key=key)
            aggs = []
            for a in client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan="day",
                from_=start,
                to=end,
                limit=50000,
            ):
                aggs.append(a)
            if aggs:
                rows = []
                for a in aggs:
                    ts = getattr(a, "timestamp", None) or getattr(a, "t", None)
                    close = getattr(a, "close", None) or getattr(a, "c", None)
                    if ts is None or close is None:
                        continue
                    rows.append((pd.to_datetime(ts, unit="ms"), float(close)))
                if rows:
                    df = pd.DataFrame(rows, columns=["date", "close"]).set_index("date")
                    df = df.sort_index()
                    try:
                        df.to_parquet(cache_path)
                    except Exception:
                        pass
                    return df["close"].rename(ticker)
        except Exception:
            pass
    # ---- yfinance fallback ----
    try:
        import yfinance as yf

        data = yf.download(
            ticker, start=start, end=end, auto_adjust=True, progress=False
        )
        if data is not None and not data.empty:
            close = data["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close.name = ticker
            df = close.to_frame("close")
            try:
                df.to_parquet(cache_path)
            except Exception:
                pass
            return df["close"].rename(ticker)
    except Exception:
        pass
    return pd.Series(dtype=float, name=ticker)


# ------------------------------------------------------------------ #
# Multi-ticker return panel
# ------------------------------------------------------------------ #
def load_returns_panel(
    tickers: Iterable[str], start: str, end: str
) -> pd.DataFrame:
    """Build a DataFrame of daily simple returns indexed by date."""
    series = []
    for t in tickers:
        s = load_daily_close(t, start, end)
        if not s.empty:
            series.append(s)
    if not series:
        return pd.DataFrame()
    px = pd.concat(series, axis=1).sort_index()
    rets = px.pct_change().dropna(how="all")
    return rets


# ------------------------------------------------------------------ #
# Small predefined universes (used as fall-back when constituent
# histories are unavailable).
# ------------------------------------------------------------------ #
SP500_SAMPLE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NVDA", "JPM",
    "V", "JNJ", "WMT", "PG", "MA", "UNH", "HD", "BAC", "DIS", "ADBE",
    "CRM", "NFLX", "PFE", "KO", "PEP", "INTC", "CSCO", "VZ", "T",
    "MRK", "ABBV", "XOM", "CVX", "ABT", "ACN", "AVGO", "COST", "NKE",
    "MCD", "TXN", "ORCL", "TMO", "QCOM", "MDT", "HON", "IBM", "GS",
    "AMD", "BLK", "LIN", "AMGN", "LLY",
]

NIKKEI_SAMPLE = [
    "7203.T", "6758.T", "9984.T", "6861.T", "8035.T", "6098.T",
    "9433.T", "8306.T", "8316.T", "9432.T", "7974.T", "4063.T",
    "6367.T", "8058.T", "8001.T", "8031.T", "8411.T", "9020.T",
    "6594.T", "4452.T",
]


def fallback_synthetic_returns(
    n_assets: int = 50,
    start: str = "2000-01-03",
    end: str = "2023-12-29",
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Generate a deterministic synthetic daily-return panel.

    Used in CI / offline environments where neither Massive nor
    yfinance can fetch real data.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    dates = pd.bdate_range(start=start, end=end)
    # One-factor process with mild idiosyncratic variance
    b = rng.uniform(0.5, 1.5, size=n_assets)
    f = rng.standard_normal(len(dates)) * 0.012
    eps = rng.standard_normal((len(dates), n_assets)) * 0.018
    R = f[:, None] * b[None, :] + eps
    cols = [f"SYN{i:03d}" for i in range(n_assets)]
    return pd.DataFrame(R, index=dates, columns=cols)
