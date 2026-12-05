"""Command line.

  portopt run --synthetic                 # offline demo
  portopt run                             # 12 real ETFs from Yahoo Finance (needs [data] extra)
  portopt weights                         # today's weights from each method
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from portopt import data
from portopt import estimators as est
from portopt import models as mdl
from portopt.report import write


def _returns(a) -> pd.DataFrame:
    if a.synthetic:
        return data.synthetic_returns()
    px = data.load_prices(list(data.UNIVERSE), a.start, a.end)
    return data.to_returns(px)


def _cfg(a) -> dict:
    return {"w_max": a.w_max, "risk_aversion": a.risk_aversion, "lookback": a.lookback, "cost_bps": a.cost_bps,
            "cov_estimator": a.cov, "shrink_mean": not a.no_mean_shrink}


def cmd_run(a) -> int:
    r = _returns(a)
    out = f"{a.out}/{'synthetic' if a.synthetic else 'real'}"
    res = write(r, _cfg(a), out)
    fmt = {"ann_return": "{:.1%}", "ann_vol": "{:.1%}", "sharpe": "{:.2f}", "max_drawdown": "{:.1%}",
           "avg_turnover_per_rebalance": "{:.1%}", "effective_n_risk": "{:.1f}"}
    t = res["table"][list(fmt)]
    print(t.apply(lambda c: c.map(fmt[c.name].format)).to_string())
    print("\nCovariance estimators (min-variance portfolio, out of sample):")
    print(res["estimators"].round(4).to_string())
    print(f"\nwritten to {out}")
    return 0


def cmd_weights(a) -> int:
    r = _returns(a).iloc[-a.lookback :]
    S = est.ESTIMATORS[a.cov](r)
    mu = est.james_stein_mean(r, S)
    w = pd.DataFrame({
        "min_var": mdl.min_variance(S, a.w_max),
        "max_sharpe": mdl.max_sharpe(mu, S, 0.0, a.w_max),
        "risk_parity": mdl.risk_parity(S),
        "hrp": mdl.hrp(S),
    })
    print(w.map(lambda x: f"{x:.1%}").to_string())
    return 0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="portopt")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--synthetic", action="store_true")
    common.add_argument("--start", default="2007-01-01")
    common.add_argument("--end", default=None)
    common.add_argument("--w-max", type=float, default=0.30, help="max weight per asset")
    common.add_argument("--risk-aversion", type=float, default=3.0)
    common.add_argument("--lookback", type=int, default=756, help="estimation window in trading days")
    common.add_argument("--cost-bps", type=float, default=10.0)
    common.add_argument("--cov", choices=list(est.ESTIMATORS), default="ledoit_wolf")
    common.add_argument("--no-mean-shrink", action="store_true")
    common.add_argument("--out", default="outputs")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", parents=[common], help="backtest every method").set_defaults(fn=cmd_run)
    sub.add_parser("weights", parents=[common], help="current weights").set_defaults(fn=cmd_weights)
    a = p.parse_args(argv)
    sys.exit(a.fn(a))
