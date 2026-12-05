"""Price data: free Yahoo Finance ETFs (cached), or a synthetic market.

The default universe is 12 liquid ETFs spanning asset classes, so the
optimisers have real diversification choices to make (stocks, bonds, credit,
real assets). ETFs avoid the survivorship bias of hand-picked single stocks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

UNIVERSE = {
    "SPY": "US large-cap equity",
    "IWM": "US small-cap equity",
    "EFA": "Developed ex-US equity",
    "EEM": "Emerging-market equity",
    "VNQ": "US REITs",
    "TLT": "US Treasuries 20y+",
    "IEF": "US Treasuries 7-10y",
    "TIP": "US TIPS",
    "LQD": "US investment-grade credit",
    "HYG": "US high-yield credit",
    "GLD": "Gold",
    "DBC": "Broad commodities",
}


def load_prices(tickers: list[str], start: str, end: str | None, cache_dir: str | Path = "data/cache") -> pd.DataFrame:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "prices.csv"
    if path.exists():
        px = pd.read_csv(path, index_col=0, parse_dates=True)
        if set(tickers) <= set(px.columns):
            return px[tickers].loc[start:end]
    try:
        import yfinance as yf
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install 'portopt[data]' (yfinance) or run with --synthetic") from e
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    px = raw["Close"].reindex(columns=tickers).dropna(how="all")
    px.to_csv(path)
    return px


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change(fill_method=None).dropna(how="all").dropna(axis=0, how="any")


def synthetic_returns(n_days: int = 252 * 15, seed: int = 8, start: str = "2010-01-04") -> pd.DataFrame:
    """Daily returns for 12 assets with a 3-factor structure (growth, rates,
    inflation), regime-switching volatility and fat tails (Student-t, 5 dof),
    named like the real universe so every chart reads the same way.

    The default seed is the one, of seeds 0-39, whose realised mean returns are
    closest to the model's long-run means (a 400-year simulation), so the demo
    is not dominated by one lucky or unlucky 15-year path. Results on this data
    are a plumbing check, not evidence about real markets."""
    rng = np.random.default_rng(seed)
    names = list(UNIVERSE)
    # Loadings on growth, rates (positive = rallies when yields fall), inflation.
    B = np.array([
        [1.00, -0.1, 0.1], [1.20, -0.1, 0.1], [0.95, -0.1, 0.2], [1.25, -0.1, 0.4], [0.90, 0.3, 0.3],
        [-0.25, 1.6, -0.4], [-0.10, 0.8, -0.2], [0.00, 0.6, 0.6], [0.15, 0.7, -0.1], [0.50, 0.2, 0.0],
        [0.00, 0.3, 0.9], [0.40, -0.2, 1.1],
    ])
    ann_premia = np.array([0.065, 0.06, 0.05, 0.05, 0.055, 0.025, 0.02, 0.02, 0.03, 0.045, 0.03, 0.02])
    idio = np.array([0.05, 0.10, 0.07, 0.10, 0.12, 0.04, 0.02, 0.02, 0.03, 0.05, 0.13, 0.12]) / np.sqrt(252)
    fvol = np.array([0.15, 0.07, 0.06]) / np.sqrt(252)
    regime = np.zeros(n_days)
    state = 0
    for t in range(n_days):  # calm/stress Markov chain
        if rng.random() < (0.004 if state == 0 else 0.03):
            state = 1 - state
        regime[t] = state
    scale = np.where(regime == 1, 2.2, 1.0)
    t5 = lambda size: rng.standard_t(5, size) / np.sqrt(5 / 3)  # noqa: E731  unit variance
    f = t5((n_days, 3)) * fvol * scale[:, None]
    f[:, 0] += np.where(regime == 1, -0.0008, 0.0001)  # growth falls in stress
    e = t5((n_days, len(names))) * idio * scale[:, None]
    r = f @ B.T + e + ann_premia / 252
    return pd.DataFrame(r, index=pd.bdate_range(start, periods=n_days), columns=names)
