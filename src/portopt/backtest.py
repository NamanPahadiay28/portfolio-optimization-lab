"""Walk-forward backtest: at each month end, estimate inputs from the trailing
window only, optimise, then hold the weights (drifting with prices) until the
next rebalance. Transaction costs are charged on traded weight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from portopt import estimators as est
from portopt import models as mdl

Strategy = Callable[[pd.DataFrame], pd.Series]  # trailing returns -> weights


@dataclass
class BacktestResult:
    returns: pd.Series  # daily net portfolio returns
    weights: pd.DataFrame  # target weights at each rebalance
    turnover: pd.Series  # one-way turnover at each rebalance


def make_strategies(cfg: dict) -> dict[str, Strategy]:
    w_max = cfg.get("w_max", 1.0)
    gamma = cfg.get("risk_aversion", 3.0)
    cov_fn = est.ESTIMATORS[cfg.get("cov_estimator", "ledoit_wolf")]

    def cov(r):
        return cov_fn(r)

    def mu_hat(r, S):
        return est.james_stein_mean(r, S) if cfg.get("shrink_mean", True) else est.sample_mean(r)

    def bl(r):
        S = cov(r)
        w_eq = pd.Series(1.0 / r.shape[1], index=r.columns)  # equal weight as the "market" prior
        P, Q = mdl.momentum_views(r)
        mu, S_post = mdl.black_litterman(S, w_eq, P, Q, risk_aversion=gamma, tau=cfg.get("tau", 0.05))
        return mdl.mean_variance(mu, S_post, gamma, w_max)

    return {
        "Equal weight": lambda r: mdl.equal_weight(cov(r)),
        "Minimum variance": lambda r: mdl.min_variance(cov(r), w_max),
        "Mean-variance": lambda r: (lambda S: mdl.mean_variance(mu_hat(r, S), S, gamma, w_max))(cov(r)),
        "Max Sharpe": lambda r: (lambda S: mdl.max_sharpe(mu_hat(r, S), S, 0.0, w_max))(cov(r)),
        "Risk parity": lambda r: mdl.risk_parity(cov(r)),
        "HRP": lambda r: mdl.hrp(cov(r)),
        "Black-Litterman": bl,
    }


def run(returns: pd.DataFrame, strategy: Strategy, lookback: int = 756, cost_bps: float = 10.0, rebalance: str = "ME") -> BacktestResult:
    dates = returns.index
    month_ends = returns.groupby(dates.to_period(rebalance[0])).tail(1).index
    rebal = [d for d in month_ends if dates.get_loc(d) >= lookback]
    w = pd.Series(0.0, index=returns.columns)
    out, weights, turns = [], {}, {}
    rebal_set = set(rebal)
    start = dates.get_loc(rebal[0])
    for i in range(start, len(dates) - 1):
        t = dates[i]
        cost = 0.0
        if t in rebal_set:
            hist = returns.iloc[i - lookback + 1 : i + 1]  # data through t's close only
            target = strategy(hist).reindex(returns.columns).fillna(0.0)
            trade = (target - w).abs().sum()
            cost = trade * cost_bps / 1e4
            turns[t] = trade / 2
            weights[t] = target
            w = target
        r1 = returns.iloc[i + 1]
        gross = float(w @ r1)
        out.append((dates[i + 1], gross - cost))
        w = w * (1 + r1) / (1 + gross)
    ret = pd.Series(dict(out), name="return")
    return BacktestResult(ret, pd.DataFrame(weights).T, pd.Series(turns, name="turnover"))


def metrics(r: pd.Series, rf: float = 0.0, periods: int = 252) -> dict:
    wealth = (1 + r).cumprod()
    years = len(r) / periods
    ann = wealth.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(periods)
    dd = (wealth / wealth.cummax() - 1).min()
    down = r[r < 0].std() * np.sqrt(periods)
    var95 = -np.quantile(r, 0.05)
    return {
        "ann_return": ann,
        "ann_vol": vol,
        "sharpe": (r.mean() * periods - rf) / vol,
        "sortino": (r.mean() * periods - rf) / down,
        "max_drawdown": dd,
        "calmar": ann / abs(dd),
        "var95_daily": var95,
        "cvar95_daily": -r[r <= -var95].mean(),
    }


def diversification(w: pd.Series, cov: pd.DataFrame) -> dict:
    """Effective number of bets and diversification ratio (Choueifaty 2008)."""
    w = w.reindex(cov.index).fillna(0.0)
    vol = np.sqrt(w @ cov @ w)
    rc = mdl.risk_contributions(w, cov)
    return {
        "effective_n_weights": 1 / float((w**2).sum()),
        "effective_n_risk": 1 / float((rc**2).sum()),
        "diversification_ratio": float(w @ np.sqrt(np.diag(cov)) / vol),
        "max_weight": float(w.max()),
    }
