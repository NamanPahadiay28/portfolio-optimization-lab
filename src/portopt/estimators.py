"""Estimating expected returns and covariance from a return history.

Optimisers amplify estimation error (Michaud 1989), so the inputs matter as
much as the optimiser. Implemented:

* sample covariance and EWMA covariance (RiskMetrics 1996);
* Ledoit-Wolf (2004) shrinkage toward a constant-correlation target;
* sample mean and James-Stein shrinkage of the mean toward the grand mean
  (Jorion 1986).

All inputs are periodic (e.g. daily) returns; annualise with ``periods``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sample_cov(r: pd.DataFrame, periods: int = 252) -> pd.DataFrame:
    return r.cov() * periods


def ewma_cov(r: pd.DataFrame, halflife: float = 63, periods: int = 252) -> pd.DataFrame:
    x = r.to_numpy()
    w = 0.5 ** (np.arange(len(x))[::-1] / halflife)
    w /= w.sum()
    xc = x - w @ x
    S = (xc * w[:, None]).T @ xc
    return pd.DataFrame(S * periods, index=r.columns, columns=r.columns)


def ledoit_wolf_cc(r: pd.DataFrame, periods: int = 252) -> tuple[pd.DataFrame, float]:
    """Shrink the sample covariance toward a constant-correlation matrix.

    Returns (covariance, shrinkage intensity in [0, 1]). Ledoit & Wolf (2004),
    "Honey, I shrunk the sample covariance matrix".
    """
    X = r.to_numpy()
    T, n = X.shape
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / T
    sd = np.sqrt(np.diag(S))
    corr = S / np.outer(sd, sd)
    rbar = (corr.sum() - n) / (n * (n - 1))
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, np.diag(S))

    Y2 = Xc**2
    pi_mat = Y2.T @ Y2 / T - S**2
    pi_hat = pi_mat.sum()
    theta_ii = (Xc**3).T @ Xc / T - np.diag(S)[:, None] * S  # theta_{ii,ij}
    theta_jj = theta_ii.T
    rho_off = (rbar / 2) * ((np.sqrt(np.diag(S))[None, :] / sd[:, None]) * theta_ii + (sd[:, None] / sd[None, :]) * theta_jj)
    np.fill_diagonal(rho_off, 0.0)
    rho_hat = np.trace(pi_mat) + rho_off.sum()
    gamma_hat = np.linalg.norm(F - S, "fro") ** 2
    kappa = (pi_hat - rho_hat) / gamma_hat if gamma_hat > 0 else 0.0
    delta = float(np.clip(kappa / T, 0.0, 1.0))
    cov = delta * F + (1 - delta) * S
    return pd.DataFrame(cov * periods * T / (T - 1), index=r.columns, columns=r.columns), delta


def sample_mean(r: pd.DataFrame, periods: int = 252) -> pd.Series:
    return r.mean() * periods


def james_stein_mean(r: pd.DataFrame, cov: pd.DataFrame, periods: int = 252) -> pd.Series:
    """Shrink sample means toward their grand mean; intensity from Jorion (1986)."""
    mu = r.mean().to_numpy()
    T, n = r.shape
    S = cov.to_numpy() / periods
    grand = np.full(n, mu.mean())
    d = mu - grand
    Si = np.linalg.pinv(S)
    w = min(1.0, (n - 2) / (T * float(d @ Si @ d))) if n > 2 and d @ Si @ d > 0 else 1.0
    return pd.Series(((1 - w) * mu + w * grand) * periods, index=r.columns)


ESTIMATORS = {"sample": sample_cov, "ewma": ewma_cov, "ledoit_wolf": lambda r, periods=252: ledoit_wolf_cc(r, periods)[0]}
