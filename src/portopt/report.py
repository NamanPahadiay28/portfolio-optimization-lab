"""Run every strategy, compare them, and write tables and charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portopt import backtest as bt  # noqa: E402
from portopt import estimators as est  # noqa: E402
from portopt import models as mdl  # noqa: E402

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
SERIES = ["#9ca3af", "#2563eb", "#ea580c", "#dc2626", "#16a34a", "#0891b2", "#9333ea"]


def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)


def compare(returns: pd.DataFrame, cfg: dict) -> dict:
    strategies = bt.make_strategies(cfg)
    results = {name: bt.run(returns, fn, cfg.get("lookback", 756), cfg.get("cost_bps", 10.0)) for name, fn in strategies.items()}
    rows = {}
    full_cov = est.ledoit_wolf_cc(returns)[0]
    for name, res in results.items():
        m = bt.metrics(res.returns)
        avg_w = res.weights.mean()
        rows[name] = {**m, "avg_turnover_per_rebalance": res.turnover.mean(), **bt.diversification(avg_w, full_cov)}
    table = pd.DataFrame(rows).T
    return {"table": table, "results": results}


def estimator_study(returns: pd.DataFrame, lookback: int = 756, horizon: int = 63) -> pd.DataFrame:
    """Out-of-sample realised volatility of the minimum-variance portfolio built
    from each covariance estimator: the cleanest test of a risk estimate."""
    rows = []
    for start in range(lookback, len(returns) - horizon, horizon):
        hist, fut = returns.iloc[start - lookback : start], returns.iloc[start : start + horizon]
        for name, fn in est.ESTIMATORS.items():
            S = fn(hist)
            w = mdl.min_variance(S)
            pred = float(np.sqrt(w @ S @ w))
            real = float((fut @ w).std() * np.sqrt(252))
            rows.append({"date": returns.index[start], "estimator": name, "predicted_vol": pred, "realised_vol": real})
    df = pd.DataFrame(rows)
    g = df.groupby("estimator").agg(
        mean_realised_vol=("realised_vol", "mean"),
        mean_predicted_vol=("predicted_vol", "mean"),
        n_windows=("realised_vol", "size"),
    )
    g["realised_over_predicted"] = g["mean_realised_vol"] / g["mean_predicted_vol"]
    return g.sort_values("mean_realised_vol")


def write(returns: pd.DataFrame, cfg: dict, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    comp = compare(returns, cfg)
    comp["table"].to_csv(out / "strategy_comparison.csv")
    est_tab = estimator_study(returns, cfg.get("lookback", 756))
    est_tab.to_csv(out / "estimator_study.csv")
    for name, res in comp["results"].items():
        slug = name.lower().replace(" ", "_").replace("-", "_")
        res.weights.to_csv(out / f"weights_{slug}.csv")

    # Snapshot on the last window for the frontier and weights charts.
    hist = returns.iloc[-cfg.get("lookback", 756) :]
    S = est.ledoit_wolf_cc(hist)[0]
    # Sample means here, so the frontier is visible. On 3-year windows the
    # James-Stein estimator usually shrinks every mean to the grand mean, which
    # flattens the frontier and turns max Sharpe into minimum variance.
    mu = est.sample_mean(hist)
    w_max = cfg.get("w_max", 1.0)
    snap = {
        "Equal weight": mdl.equal_weight(S),
        "Minimum variance": mdl.min_variance(S, w_max),
        "Max Sharpe (sample means)": mdl.max_sharpe(mu, S, 0.0, w_max),
        "Risk parity": mdl.risk_parity(S),
        "HRP": mdl.hrp(S),
    }
    pd.DataFrame(snap).to_csv(out / "latest_weights.csv")
    frontier = mdl.efficient_frontier(mu, S, 50, w_max)
    charts(comp, frontier, mu, S, snap, out / "summary.png")
    return {"table": comp["table"], "estimators": est_tab, "latest_weights": pd.DataFrame(snap)}


def charts(comp, frontier, mu, S, snap, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    names = list(comp["results"])
    colors = dict(zip(names, SERIES))

    ax = axes[0, 0]
    for n, res in comp["results"].items():
        ax.plot((1 + res.returns).cumprod(), lw=1.3 if n != "Equal weight" else 1.0, color=colors[n], label=n)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    _style(ax, "Growth of $1, net of 10 bp costs (monthly rebalance)")

    ax = axes[0, 1]
    vols = np.sqrt(np.diag(S))
    ax.plot(frontier["vol"], frontier["ret"], color=INK, lw=1.4, label="Efficient frontier (long-only)")
    ax.scatter(vols, mu, s=14, color=MUTED)
    for name, v, m_ in zip(S.index, vols, mu):
        ax.annotate(name, (v, m_), fontsize=7, color=MUTED, xytext=(3, 2), textcoords="offset points")
    for n, w in snap.items():
        ax.scatter(np.sqrt(w @ S @ w), w @ mu, s=40, color=colors.get(n.split(" (")[0], INK), zorder=3, label=n)
    ax.legend(frameon=False, fontsize=7)
    _style(ax, "Long-only frontier, latest 3 years (sample means, 30% cap)", "annual volatility", "expected annual return")

    ax = axes[1, 0]
    t = comp["table"]
    ax.barh(t.index, t["sharpe"], color=[colors[n] for n in t.index])
    for y, (s, dd) in enumerate(zip(t["sharpe"], t["max_drawdown"])):
        ax.text(s, y, f"  maxDD {dd:.0%}", va="center", fontsize=7, color=MUTED)
    _style(ax, "Out-of-sample Sharpe ratio", "Sharpe")

    ax = axes[1, 1]
    snap_df = pd.DataFrame(snap)
    bottom = np.zeros(snap_df.shape[1])
    cmap = plt.get_cmap("tab20")
    for i, asset in enumerate(snap_df.index):
        ax.bar(snap_df.columns, snap_df.loc[asset], bottom=bottom, color=cmap(i), label=asset)
        bottom += snap_df.loc[asset].to_numpy()
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.tick_params(axis="x", labelrotation=20)
    _style(ax, "Latest weights by method")

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
