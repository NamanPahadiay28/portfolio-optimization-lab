"""A small quadratic-programming solver written from scratch (ADMM).

Solves
    minimise   ½ xᵀPx + qᵀx
    subject to l ≤ Ax ≤ u

which covers every long-only, capped, fully-invested portfolio problem in
this project (an equality is a row with l = u). The algorithm is the
operator-splitting ADMM used by OSQP (Stellato et al. 2020, Boyd et al. 2011):

    x̃  = argmin ½xᵀPx + qᵀx + (σ/2)‖x − xᵏ‖² + (ρ/2)‖Ax − zᵏ + yᵏ/ρ‖²
    x  = α x̃ + (1 − α) xᵏ                       (over-relaxation)
    z  = Π_[l,u](α A x̃ + (1 − α) zᵏ + yᵏ/ρ)      (clip to the bounds)
    y  = yᵏ + ρ(α A x̃ + (1 − α) zᵏ − z)

The x-step is one linear solve with the fixed matrix P + σI + ρAᵀA, factored
once with a Cholesky decomposition. ρ is re-balanced from the primal/dual
residual ratio, with a refactorisation, when they drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve


@dataclass
class QPResult:
    x: np.ndarray
    iterations: int
    primal_residual: float
    dual_residual: float
    converged: bool


def solve_qp(
    P: np.ndarray,
    q: np.ndarray,
    A: np.ndarray,
    l: np.ndarray,
    u: np.ndarray,
    rho: float = 1.0,
    sigma: float = 1e-6,
    alpha: float = 1.6,
    eps: float = 1e-9,
    max_iter: int = 20_000,
    x0: np.ndarray | None = None,
) -> QPResult:
    n, m = P.shape[0], A.shape[0]
    x = np.zeros(n) if x0 is None else x0.astype(float).copy()
    z = np.clip(A @ x, l, u)
    y = np.zeros(m)

    def factor(r: float):
        return cho_factor(P + sigma * np.eye(n) + r * A.T @ A)

    K = factor(rho)
    rp = rd = np.inf
    for k in range(1, max_iter + 1):
        rhs = sigma * x - q + A.T @ (rho * z - y)
        xt = cho_solve(K, rhs)
        zt = A @ xt
        x_new = alpha * xt + (1 - alpha) * x
        z_rel = alpha * zt + (1 - alpha) * z
        z_new = np.clip(z_rel + y / rho, l, u)
        y = y + rho * (z_rel - z_new)
        x, z = x_new, z_new

        if k % 10 == 0:
            Ax = A @ x
            rp = np.linalg.norm(Ax - z, np.inf)
            rd = np.linalg.norm(P @ x + q + A.T @ y, np.inf)
            scale_p = max(np.linalg.norm(Ax, np.inf), np.linalg.norm(z, np.inf), 1.0)
            scale_d = max(np.linalg.norm(P @ x, np.inf), np.linalg.norm(A.T @ y, np.inf), np.linalg.norm(q, np.inf), 1.0)
            if rp <= eps * scale_p and rd <= eps * scale_d:
                return QPResult(x, k, rp, rd, True)
            if k % 100 == 0:  # adaptive rho (Stellato et al. 2020, sec. 5.2)
                ratio = np.sqrt((rp / scale_p) / max(rd / scale_d, 1e-30))
                if ratio > 5 or ratio < 0.2:
                    rho = float(np.clip(rho * ratio, 1e-6, 1e6))
                    K = factor(rho)
    return QPResult(x, max_iter, rp, rd, False)


def portfolio_constraints(n: int, w_min: float | np.ndarray = 0.0, w_max: float | np.ndarray = 1.0, budget: float = 1.0):
    """Rows: budget (1ᵀw = budget) and box bounds w_min ≤ w ≤ w_max."""
    A = np.vstack([np.ones((1, n)), np.eye(n)])
    l = np.concatenate([[budget], np.broadcast_to(w_min, n)])
    u = np.concatenate([[budget], np.broadcast_to(w_max, n)])
    return A, l.astype(float), u.astype(float)
