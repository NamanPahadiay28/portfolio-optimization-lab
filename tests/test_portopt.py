import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from portopt import backtest as bt
from portopt import data
from portopt import estimators as est
from portopt import models as mdl
from portopt.qp import portfolio_constraints, solve_qp


@pytest.fixture(scope="module")
def rets():
    return data.synthetic_returns(n_days=252 * 6, seed=3)


@pytest.fixture(scope="module")
def cov(rets):
    return est.ledoit_wolf_cc(rets.iloc[:756])[0]


def _slsqp(f, n, w_max=1.0):
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1}]
    r = minimize(f, np.ones(n) / n, bounds=[(0, w_max)] * n, constraints=cons, method="SLSQP", options={"ftol": 1e-15, "maxiter": 1000})
    return r.x, r.fun


def test_qp_solver_matches_unconstrained_closed_form():
    rng = np.random.default_rng(0)
    B = rng.normal(size=(6, 6))
    P = B @ B.T + np.eye(6)
    q = rng.normal(size=6)
    A = np.ones((1, 6))  # one equality: sum x = 2
    res = solve_qp(P, q, A, np.array([2.0]), np.array([2.0]))
    # KKT system [P A'; A 0][x; y] = [-q; b]
    K = np.block([[P, A.T], [A, np.zeros((1, 1))]])
    exact = np.linalg.solve(K, np.concatenate([-q, [2.0]]))[:6]
    assert res.converged
    assert np.allclose(res.x, exact, atol=1e-6)


def test_min_variance_matches_scipy(cov):
    for cap in (1.0, 0.25):
        w = mdl.min_variance(cov, cap)
        x, fun = _slsqp(lambda v: v @ cov.values @ v, len(cov), cap)
        assert w @ cov @ w == pytest.approx(fun, rel=1e-6)
        assert w.sum() == pytest.approx(1.0)
        assert w.min() >= -1e-9 and w.max() <= cap + 1e-6


def test_unconstrained_min_variance_closed_form(cov):
    A, l, u = portfolio_constraints(len(cov), -10.0, 10.0)
    res = solve_qp(2 * cov.values, np.zeros(len(cov)), A, l, u)
    Si1 = np.linalg.solve(cov.values, np.ones(len(cov)))
    assert np.allclose(res.x, Si1 / Si1.sum(), atol=1e-6)


def test_max_sharpe_matches_scipy(rets, cov):
    mu = est.sample_mean(rets.iloc[:756])
    for cap in (1.0, 0.3):
        w = mdl.max_sharpe(mu, cov, 0.0, cap)
        _, fun = _slsqp(lambda v: -(v @ mu.values) / np.sqrt(v @ cov.values @ v), len(cov), cap)
        ours = (w @ mu) / np.sqrt(w @ cov @ w)
        assert ours >= -fun - 1e-6  # at least as good as SLSQP
        assert w.max() <= cap + 1e-6


def test_mean_variance_moves_along_frontier(rets, cov):
    mu = est.sample_mean(rets.iloc[:756])
    vols = [np.sqrt(mdl.mean_variance(mu, cov, g) @ cov @ mdl.mean_variance(mu, cov, g)) for g in (1, 5, 50)]
    assert vols[0] >= vols[1] >= vols[2]  # more risk aversion, less risk


def test_risk_parity_equalises_contributions(cov):
    w = mdl.risk_parity(cov)
    rc = mdl.risk_contributions(w, cov)
    assert np.allclose(rc, 1 / len(cov), atol=1e-8)
    budget = pd.Series(np.arange(1, len(cov) + 1, dtype=float), index=cov.index)
    rc_b = mdl.risk_contributions(mdl.risk_parity(cov, budget), cov)
    assert np.allclose(rc_b, budget / budget.sum(), atol=1e-8)


def test_risk_parity_diagonal_case_is_inverse_vol():
    vols = np.array([0.1, 0.2, 0.4])
    cov = pd.DataFrame(np.diag(vols**2), index=list("abc"), columns=list("abc"))
    w = mdl.risk_parity(cov)
    assert np.allclose(w, (1 / vols) / (1 / vols).sum())


def test_hrp_weights_valid_and_favour_low_vol(cov):
    w = mdl.hrp(cov)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    vols = np.sqrt(np.diag(cov))
    assert w.iloc[np.argmin(vols)] > w.iloc[np.argmax(vols)]


def test_black_litterman_no_view_and_certain_view(cov):
    w_mkt = pd.Series(1 / len(cov), index=cov.index)
    pi = mdl.implied_equilibrium_returns(cov, w_mkt, 2.5)
    P = np.zeros((1, len(cov)))
    P[0, 0], P[0, 1] = 1, -1
    # A view equal to the prior leaves the mean unchanged.
    mu, _ = mdl.black_litterman(cov, w_mkt, P, [pi.iloc[0] - pi.iloc[1]], 2.5)
    assert np.allclose(mu, pi, atol=1e-10)
    # A near-certain view is matched almost exactly.
    mu2, _ = mdl.black_litterman(cov, w_mkt, P, [0.10], 2.5, omega=np.array([[1e-12]]))
    assert mu2.iloc[0] - mu2.iloc[1] == pytest.approx(0.10, abs=1e-6)
    # Mean-variance on the prior with the same risk aversion recovers the market.
    w = mdl.mean_variance(pi, cov, 2.5, w_min=-1, w_max=2)
    assert np.allclose(w, w_mkt, atol=1e-5)


def test_ledoit_wolf_is_well_conditioned(rets):
    r = rets.iloc[:120]  # short window: sample covariance is noisy
    S_lw, delta = est.ledoit_wolf_cc(r)
    S = est.sample_cov(r)
    assert 0 <= delta <= 1
    assert np.linalg.cond(S_lw) <= np.linalg.cond(S) + 1e-9
    assert np.linalg.eigvalsh(S_lw.values).min() > 0


def test_backtest_has_no_lookahead(rets):
    """Weights at a rebalance date must not change if later prices change."""
    strat = bt.make_strategies({"w_max": 0.3})["Minimum variance"]
    base = bt.run(rets, strat, lookback=504)
    t = base.weights.index[5]
    alt = rets.copy()
    later = alt.index > t
    alt.loc[later] = np.random.default_rng(9).normal(0, 0.05, (later.sum(), alt.shape[1]))
    other = bt.run(alt, strat, lookback=504)
    pd.testing.assert_frame_equal(base.weights.loc[:t], other.weights.loc[:t])
    pd.testing.assert_series_equal(base.returns.loc[:t], other.returns.loc[:t])


def test_backtest_weights_and_costs(rets):
    res = bt.run(rets, bt.make_strategies({"w_max": 0.3})["Risk parity"], lookback=504, cost_bps=10)
    assert np.allclose(res.weights.sum(axis=1), 1.0)
    free = bt.run(rets, bt.make_strategies({"w_max": 0.3})["Risk parity"], lookback=504, cost_bps=0)
    assert res.returns.sum() < free.returns.sum()


def test_metrics_sanity():
    r = pd.Series(np.random.default_rng(1).normal(0.0004, 0.01, 2520))
    m = bt.metrics(r)
    assert m["ann_vol"] == pytest.approx(0.01 * np.sqrt(252), rel=0.05)
    assert m["max_drawdown"] < 0 and m["cvar95_daily"] > m["var95_daily"]
