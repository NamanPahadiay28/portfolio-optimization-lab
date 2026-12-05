"""Portfolio construction methods. Every function takes annualised inputs and
returns a pd.Series of weights that sum to 1.

Mean-variance (Markowitz 1952)
    max  μᵀw − (γ/2) wᵀΣw   s.t. 1ᵀw = 1, w_min ≤ w ≤ w_max
Minimum variance
    min  wᵀΣw               s.t. same constraints
Maximum Sharpe (tangency), long-only
    Substitute w = y / 1ᵀy (Cornuejols & Tütüncü 2007, sec. 8.2):
    min  yᵀΣy  s.t. (μ − r_f)ᵀy = 1, y ≥ 0, y_i ≤ w_max·1ᵀy, then w = y/1ᵀy.
    This is a convex QP even though the Sharpe ratio is not concave.
Risk parity / equal risk contribution (Maillard, Roncalli & Teiletche 2010)
    each asset contributes the same share of variance: w_i (Σw)_i = wᵀΣw / n.
    Solved by cyclical coordinate descent on Spinu's (2013) convex form
    min ½ yᵀΣy − Σ b_i ln y_i, then w = y / 1ᵀy (Griveau-Billion et al. 2013).
Hierarchical risk parity (López de Prado 2016)
    cluster assets by correlation distance, order them by the dendrogram, and
    split capital top-down by inverse cluster variance. No matrix inversion.
Black-Litterman (1992; He & Litterman 1999): see ``black_litterman``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from portopt.qp import portfolio_constraints, solve_qp


def _as(w: np.ndarray, names) -> pd.Series:
    w = np.where(np.abs(w) < 1e-10, 0.0, w)
    return pd.Series(w / w.sum(), index=names)


def equal_weight(cov: pd.DataFrame) -> pd.Series:
    n = len(cov)
    return pd.Series(1.0 / n, index=cov.index)


def min_variance(cov: pd.DataFrame, w_max: float = 1.0, w_min: float = 0.0) -> pd.Series:
    n = len(cov)
    A, l, u = portfolio_constraints(n, w_min, w_max)
    res = solve_qp(2 * cov.to_numpy(), np.zeros(n), A, l, u)
    return _as(res.x, cov.index)


def mean_variance(mu: pd.Series, cov: pd.DataFrame, risk_aversion: float = 3.0, w_max: float = 1.0, w_min: float = 0.0) -> pd.Series:
    n = len(cov)
    A, l, u = portfolio_constraints(n, w_min, w_max)
    res = solve_qp(risk_aversion * cov.to_numpy(), -mu.reindex(cov.index).to_numpy(), A, l, u)
    return _as(res.x, cov.index)


def max_sharpe(mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0, w_max: float = 1.0) -> pd.Series:
    ex = mu.reindex(cov.index).to_numpy() - rf
    if (ex <= 0).all():
        return min_variance(cov, w_max)  # no asset beats cash: fall back
    n = len(cov)
    rows = [ex[None, :], np.eye(n)]
    lo = [[1.0], np.zeros(n)]
    hi = [[1.0], np.full(n, np.inf)]
    if w_max < 1.0:  # y_i - w_max * 1'y <= 0
        rows.append(np.eye(n) - w_max * np.ones((n, n)))
        lo.append(np.full(n, -np.inf))
        hi.append(np.zeros(n))
    A = np.vstack(rows)
    res = solve_qp(2 * cov.to_numpy(), np.zeros(n), A, np.concatenate(lo), np.concatenate(hi))
    return _as(np.maximum(res.x, 0.0), cov.index)


def risk_contributions(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Share of portfolio variance from each asset (sums to 1)."""
    w = w.reindex(cov.index).to_numpy()
    S = cov.to_numpy()
    rc = w * (S @ w)
    return pd.Series(rc / rc.sum(), index=cov.index)


def risk_parity(cov: pd.DataFrame, budget: pd.Series | None = None, tol: float = 1e-12, max_iter: int = 10_000) -> pd.Series:
    S = cov.to_numpy()
    n = len(S)
    b = np.full(n, 1.0 / n) if budget is None else budget.reindex(cov.index).to_numpy() / budget.sum()
    y = 1.0 / np.sqrt(np.diag(S))
    y /= np.sqrt(y @ S @ y)
    for _ in range(max_iter):
        y_old = y.copy()
        for i in range(n):
            # minimise ½ yᵀSy − Σ b ln y over y_i: S_ii y_i² + c_i y_i − b_i = 0
            c = S[i] @ y - S[i, i] * y[i]
            y[i] = (-c + np.sqrt(c * c + 4 * S[i, i] * b[i])) / (2 * S[i, i])
        if np.max(np.abs(y - y_old)) < tol:
            break
    return _as(y, cov.index)


def hrp(cov: pd.DataFrame) -> pd.Series:
    S = cov.to_numpy()
    sd = np.sqrt(np.diag(S))
    corr = np.clip(S / np.outer(sd, sd), -1, 1)
    dist = np.sqrt(0.5 * (1 - corr))
    np.fill_diagonal(dist, 0.0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="single"))
    w = np.ones(len(S))

    def cluster_var(idx):
        sub = S[np.ix_(idx, idx)]
        ivp = 1 / np.diag(sub)
        ivp /= ivp.sum()
        return ivp @ sub @ ivp

    stack = [list(order)]
    while stack:
        items = stack.pop()
        if len(items) < 2:
            continue
        half = len(items) // 2
        left, right = items[:half], items[half:]
        vl, vr = cluster_var(left), cluster_var(right)
        a = 1 - vl / (vl + vr)
        w[left] *= a
        w[right] *= 1 - a
        stack += [left, right]
    return _as(w, cov.index)


def implied_equilibrium_returns(cov: pd.DataFrame, w_mkt: pd.Series, risk_aversion: float) -> pd.Series:
    """Reverse optimisation: the returns that make w_mkt mean-variance optimal, π = δΣw."""
    return pd.Series(risk_aversion * cov.to_numpy() @ w_mkt.reindex(cov.index).to_numpy(), index=cov.index)


def black_litterman(
    cov: pd.DataFrame,
    w_mkt: pd.Series,
    P: np.ndarray,
    Q: np.ndarray,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    omega: np.ndarray | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Posterior mean and covariance of returns.

    Prior: μ ~ N(π, τΣ) with π = δΣw_mkt. Views: Pμ = Q + ε, ε ~ N(0, Ω).
        μ_BL = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹ [(τΣ)⁻¹π + PᵀΩ⁻¹Q]
        Σ_BL = Σ + [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹
    Default Ω = diag(P τΣ Pᵀ) (He & Litterman 1999): each view as uncertain as
    the prior on that portfolio.
    """
    S = cov.to_numpy()
    pi = implied_equilibrium_returns(cov, w_mkt, risk_aversion).to_numpy()
    P = np.atleast_2d(P)
    Q = np.atleast_1d(Q)
    tS = tau * S
    if omega is None:
        omega = np.diag(np.diag(P @ tS @ P.T))
    M = np.linalg.inv(np.linalg.inv(tS) + P.T @ np.linalg.inv(omega) @ P)
    mu = M @ (np.linalg.solve(tS, pi) + P.T @ np.linalg.solve(omega, Q))
    return pd.Series(mu, index=cov.index), pd.DataFrame(S + M, index=cov.index, columns=cov.index)


def momentum_views(returns: pd.DataFrame, lookback: int = 252, skip: int = 21, top: int = 3, view_return: float = 0.04) -> tuple[np.ndarray, np.ndarray]:
    """One relative view from trailing 12-1 momentum: the top assets beat the
    bottom assets by ``view_return`` a year (Jegadeesh & Titman 1993 style)."""
    window = returns.iloc[-lookback:-skip] if skip else returns.iloc[-lookback:]
    mom = (1 + window).prod() - 1
    ranked = mom.sort_values()
    n = len(returns.columns)
    p = np.zeros(n)
    cols = list(returns.columns)
    for name in ranked.index[-top:]:
        p[cols.index(name)] = 1.0 / top
    for name in ranked.index[:top]:
        p[cols.index(name)] = -1.0 / top
    return p[None, :], np.array([view_return])


def efficient_frontier(mu: pd.Series, cov: pd.DataFrame, n_points: int = 40, w_max: float = 1.0) -> pd.DataFrame:
    """Trace the long-only frontier by sweeping risk aversion."""
    rows = []
    for g in np.logspace(-1, 3, n_points):
        w = mean_variance(mu, cov, g, w_max)
        rows.append({"risk_aversion": g, "vol": float(np.sqrt(w @ cov @ w)), "ret": float(w @ mu)})
    return pd.DataFrame(rows).drop_duplicates(subset=["vol", "ret"]).sort_values("vol")
