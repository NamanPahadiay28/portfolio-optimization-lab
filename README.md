# portfolio-optimization-lab

Seven ways to build a multi-asset portfolio, solved with a **quadratic-programming
solver written from scratch** and compared in an honest walk-forward backtest.

| Method | Idea | Needs expected returns? |
|---|---|---|
| Equal weight | 1/N in every asset | No |
| Minimum variance | Lowest-risk fully invested portfolio | No |
| Mean-variance (Markowitz) | Maximise μᵀw − (γ/2)wᵀΣw | Yes |
| Max Sharpe (tangency) | Best return per unit of risk, solved as a convex QP | Yes |
| Risk parity (ERC) | Every asset contributes equal risk | No |
| Hierarchical risk parity | Cluster by correlation, split capital top-down | No |
| Black-Litterman | Market-implied returns blended with a momentum view | Prior + views |

Everything runs on 12 asset-class ETFs (US, international and EM equity,
REITs, Treasuries, TIPS, IG and HY credit, gold, commodities), long-only,
30% cap per asset, rebalanced monthly on a trailing 3-year window, 10 bp costs.

## The maths that is built here, not imported

* **`qp.py`**: an ADMM solver for min ½xᵀPx + qᵀx s.t. l ≤ Ax ≤ u (the OSQP
  algorithm: Cholesky-factored x-step, projection z-step, adaptive ρ).
  Tests check it against the KKT closed form and SciPy's SLSQP.
* **Max Sharpe as a QP**: substitute w = y/1ᵀy to turn the non-concave Sharpe
  ratio into min yᵀΣy s.t. μᵀy = 1, y ≥ 0.
* **Risk parity**: cyclical coordinate descent on Spinu's convex reformulation;
  each coordinate update is the root of a quadratic.
* **Ledoit-Wolf shrinkage** toward constant correlation, and **James-Stein**
  shrinkage of means.
* **Black-Litterman** posterior with He-Litterman Ω, from reverse optimisation π = δΣw.

See [docs/METHODS.md](docs/METHODS.md) for derivations.

## Results

> The cloud environment that built this could not reach market-data sites, so
> the numbers below come from the bundled **synthetic** market (12 assets, a
> 3-factor model with fat tails and calm/stress regimes). Run
> `portopt run` on your machine for real ETF data from Yahoo Finance; nothing
> else changes.

| Strategy | Return | Vol | Sharpe | Max DD | Turnover / month | Effective # of risk bets |
|---|---|---|---|---|---|---|
| Equal weight | 5.1% | 8.7% | 0.62 | −13.4% | 1.8% | 7.4 |
| Minimum variance | 3.6% | 5.0% | **0.73** | **−8.4%** | 1.8% | 4.6 |
| Mean-variance | 3.0% | 8.0% | 0.41 | −15.5% | 13.6% | 9.7 |
| Max Sharpe | 3.1% | 5.3% | 0.60 | −9.8% | 6.0% | 5.3 |
| Risk parity | 4.3% | 6.1% | 0.72 | −10.8% | 1.7% | **12.0** |
| HRP | 3.8% | 5.6% | 0.69 | −8.6% | 2.9% | 7.1 |
| Black-Litterman | 4.0% | 8.5% | 0.51 | −15.3% | 18.7% | 8.5 |

What it shows (the classic lesson of DeMiguel, Garlappi & Uppal 2009):

* Methods that **ignore expected returns** (min variance, risk parity, HRP)
  beat those that estimate them out of sample. Mean estimates from 3 years of
  data are mostly noise, and the optimiser bets on that noise, with 7× the turnover.
* **Risk parity** is the most diversified (12 effective bets of 12 possible)
  with nearly the best Sharpe.
* **James-Stein** shrinks 3-year means almost fully to the grand mean, which
  is the estimator's way of saying the differences are not significant.
* **Covariance estimators**: on 47 out-of-sample quarters, Ledoit-Wolf and
  sample covariance predicted min-variance risk within 2–3%; EWMA
  under-predicted by 3%.

![summary](docs/summary.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data]"
pytest -q                       # 13 tests
portopt run --synthetic         # offline, ~20 s
portopt run                     # real ETFs from Yahoo Finance (2007 → today)
portopt weights                 # today's weights by method
portopt run --cov ewma --w-max 0.2 --cost-bps 20   # try your own settings
```

Outputs land in `outputs/<synthetic|real>/`: `strategy_comparison.csv`,
`estimator_study.csv`, `latest_weights.csv`, per-strategy weight histories, and
`summary.png`.

## Ideas to extend

1. Robust optimisation: an ellipsoidal uncertainty set on μ (a second-order cone).
2. Add a turnover penalty ‖w − w_prev‖₁ to the QP (split into positive and negative parts).
3. CVaR optimisation as a linear programme (Rockafellar & Uryasev 2000).
4. Bootstrap the backtest to put confidence intervals on each Sharpe ratio.
