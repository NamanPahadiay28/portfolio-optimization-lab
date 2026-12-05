# Methods

Notation: n assets, weights w, expected returns μ, covariance Σ, all annual.
Constraints throughout: 1ᵀw = 1 (fully invested), 0 ≤ w ≤ w_max (long-only, capped).

## 1. Estimation

**Sample covariance** S = XᵀX/(T−1) on demeaned returns, ×252 to annualise.

**Ledoit-Wolf (2004) constant-correlation shrinkage.** Target F has the sample
variances on the diagonal and r̄·σᵢσⱼ off it, where r̄ is the average sample
correlation. Σ̂ = δF + (1−δ)S, with δ = clip(κ/T, 0, 1) and κ = (π̂ − ρ̂)/γ̂
estimated from the data (π̂: variance of the sample covariance entries,
ρ̂: their covariance with the target, γ̂: ‖F − S‖²). More noise means more shrinkage.

**EWMA covariance** weights observation t by 0.5^{age/halflife} (RiskMetrics).

**James-Stein mean (Jorion 1986).** μ̂_JS = (1 − φ)μ̂ + φ·μ̄1, with
φ = min(1, (n − 2) / (T (μ̂ − μ̄1)ᵀ S⁻¹ (μ̂ − μ̄1))). When the spread of the means
is small relative to their estimation error, φ → 1.

## 2. Optimisation problems

**Minimum variance:** min wᵀΣw. Unconstrained solution w = Σ⁻¹1 / 1ᵀΣ⁻¹1.

**Mean-variance:** max μᵀw − (γ/2)wᵀΣw. As a QP: P = γΣ, q = −μ.

**Maximum Sharpe:** max (μ − r_f)ᵀw / √(wᵀΣw) is not concave, but with
y = w/κ for κ > 0 chosen so that (μ − r_f)ᵀy = 1, the problem becomes
min yᵀΣy s.t. (μ − r_f)ᵀy = 1, y ≥ 0, and the cap wᵢ ≤ c becomes the linear
yᵢ − c·1ᵀy ≤ 0. Recover w = y/1ᵀy.

**Risk parity (ERC).** Risk contribution RCᵢ = wᵢ(Σw)ᵢ; ERC wants RCᵢ = wᵀΣw/n.
Spinu (2013) shows y* = argmin ½yᵀΣy − Σbᵢ ln yᵢ satisfies yᵢ(Σy)ᵢ = bᵢ, so
w = y*/1ᵀy* is the risk-budget portfolio. Coordinate i solves
Σᵢᵢyᵢ² + cᵢyᵢ − bᵢ = 0 with cᵢ = Σⱼ≠ᵢ Σᵢⱼyⱼ, giving the positive root
yᵢ = (−cᵢ + √(cᵢ² + 4Σᵢᵢbᵢ)) / (2Σᵢᵢ).

**Hierarchical risk parity (López de Prado 2016).** Distance dᵢⱼ = √(½(1 − ρᵢⱼ)),
single-linkage clustering, quasi-diagonal ordering from the dendrogram, then
recursive bisection: split each cluster in two and give the halves weight in
inverse proportion to their inverse-variance portfolio variance.

**Black-Litterman (1992; He & Litterman 1999).** Prior π = δΣw_mkt (reverse
optimisation). Views Pμ = Q + ε with ε ~ N(0, Ω), Ω = diag(P τΣ Pᵀ).
Posterior:

    μ_BL = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹ [(τΣ)⁻¹π + PᵀΩ⁻¹Q]
    Σ_BL = Σ + [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹

Here the "market" prior is equal weight, and the single view is that the
three assets with the best 12-1 month momentum beat the worst three by 4% a year.

## 3. The QP solver (ADMM)

Problem: min ½xᵀPx + qᵀx s.t. l ≤ Ax ≤ u. Introduce z = Ax and iterate
(Stellato et al. 2020):

1. Solve (P + σI + ρAᵀA) x̃ = σxᵏ − q + Aᵀ(ρzᵏ − yᵏ). The matrix is fixed,
   so it is Cholesky-factored once.
2. Relax: x = αx̃ + (1 − α)xᵏ, ž = αAx̃ + (1 − α)zᵏ, with α = 1.6.
3. Project: z = clip(ž + yᵏ/ρ, l, u).
4. Dual update: y = yᵏ + ρ(ž − z).

Stop when the primal residual ‖Ax − z‖∞ and the dual residual ‖Px + q + Aᵀy‖∞
are below tolerance. Every 100 iterations ρ is rescaled by
√(primal/dual) when the two residuals drift apart, and the matrix is re-factored.

## 4. Backtest

At each month end t: take the 756 trading days ending at t, estimate, optimise,
trade to the target (cost = 10 bp × traded weight), hold until the next month
end while weights drift with prices. Only data through t's close is used.
Diversification is reported as the effective number of bets 1/Σ RCᵢ²
(Meucci 2009) and the diversification ratio wᵀσ / √(wᵀΣw) (Choueifaty & Coignard 2008).

## References

Markowitz (1952); Black & Litterman (1992); He & Litterman (1999);
Jorion (1986); Michaud (1989); Ledoit & Wolf (2004); Maillard, Roncalli &
Teiletche (2010); Spinu (2013); Griveau-Billion, Richard & Roncalli (2013);
López de Prado (2016); DeMiguel, Garlappi & Uppal (2009); Boyd et al. (2011);
Stellato et al., OSQP (2020); Cornuejols & Tütüncü, *Optimization Methods in Finance* (2007).
