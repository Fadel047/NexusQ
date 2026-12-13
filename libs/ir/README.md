# NexusQ - ir

Link `NexusQ::ir` and include `<quant/ir/models/gaussian_rates.hpp>`.
`GaussianRateGrid` generates steps for the stochastic spread of the short
rate over the initial curve's forward rate. The caller supplies that curve
and year fractions on the model clock. The LSV adapter uses Actual/365 Fixed.

| Model | Parameters and assumptions |
| --- | --- |
| `GaussianHjm` | One or two independent factors. Each `HjmFactor{a, sigma}` has deterministic instantaneous forward volatility `sigma exp(-a (T-t))`. |
| `Lgm1f{kappa, alpha}` | One Gaussian Markov factor with `H'(t) = exp(-kappa t)` and `zeta(t) = alpha² t`. The equivalent short-rate diffusion is `alpha exp(-kappa t)`. |
| `std::monostate` | Deterministic rates. |

Rates and volatilities are in decimal units. Mean reversions are annual.
These are finite-dimensional [Gaussian HJM and LGM specifications](https://warwick.ac.uk/fac/sci/mathsys/people/students/mathsysii/tokaeva/hw_lgm_analyticswapscapfloorsonrfr-6.pdf).
The two parametrizations coincide at zero mean reversion for equal volatility.

Advance the grid once per time interval, then reuse the sequence of steps
across paths. Each path starts at zero in both centered rate coordinates.
For an interval of length dt, multiply the initial forward discount by
`exp(-step.spread(state) * dt)` before calling `step.advance(state, shocks)`
with independent unit normals. The centered states have exact Gaussian
transitions. The rate integral uses left endpoints. The deterministic
shift per interval is half the increment in the variance of that integral
divided by dt. This makes the expected path discount equal the initial
discount factor on the simulation grid, including at negative rates.

## Caplets and calibration

Include `<quant/ir/pricers/caplet.hpp>` for `gaussian_caplet_price` or
`<quant/ir/calibration/gaussian_rates.hpp>` to fit model parameters.
These are individual caplets with unit notional and a single discount
and projection curve. The simple rate fixes at the start T of accrual,
with no fixing lag, and pays at U. The payoff is `delta * max(L - K, 0)`.
Accrual defaults to Actual/360. Model time is Actual/365 Fixed.

Under the payment measure the compounded rate `1 + delta * L` is lognormal
with forward `D(T) / D(U)`. Each independent HJM factor contributes its
variance at fixing times the squared [bond loading](https://codebrowser.dev/quantlib/quantlib/ql/models/shortrate/onefactormodels/hullwhite.cpp.html)
`((1 - exp(-a * (U - T))) / a)²` to log variance. The zero-reversion
loading is U − T. LGM uses factor variance `alpha² T exp(-2 kappa T)`.

```cpp
using namespace nexusq;
const ir::CapletQuote quote{
    {fixing, payment, 0.025}, {0.008, common::VolatilityType::Normal}
};
// quotes contains individual caplet quotes across several expiries.
const auto fit = ir::calibrate_gaussian_rates(curve, quotes, ir::Lgm1f{0.1, 0.01});
const auto premium = ir::gaussian_caplet_price(quote.caplet, curve, fit.model);
```

Each quote has an annualized normal volatility in decimal rate units
or an unshifted Black volatility in decimal returns. The optional third
field specifies the quote day count, defaulting to Actual/365 Fixed.
Normal quotes can have negative rates and strikes. Calibration needs a
positive compounded strike, positive time value and future fixing dates.

Supply strictly positive starting parameters. A one-factor model needs
at least two independent observations. For `GaussianHjm` with two factors
use distinct starting mean reversions and at least four independent
observations. The fit preserves their initial ordering so the mapping to
LSV spot-rate correlations remains stable. Multiple strikes on a single
fixing and payment date do not identify additional factor parameters.

The optimizer converts premiums to total log standard deviations of the
compounded rate. `fit.residuals` reports model divided by target minus one
in input order. `fit.rmse()` is dimensionless. Check both this diagnostic
and repriced premiums. `fit.iterations` counts accepted steps.
`fit.scaled_pivot_ratio` reports the ratio of the smallest to largest
absolute QR pivot after normalizing Jacobian columns. Values near zero
warn of poorly separated parameter effects in the fitted log coordinates.
