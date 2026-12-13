# NexusQ - equity

Link `NexusQ::equity`. All values are per share in the equity currency.
The market reference date is the valuation date. The spot must be positive.

## Forwards and dividends

Include `<quant/equity/pricers/forward.hpp>`. `equity_forward` returns the
fair delivery price. `npv` values an existing long `EquityForward` at the
discounted difference between the fair and contractual delivery prices.
The funding curve must use the equity currency.

Choose one dividend convention for a given valuation. Omitting dividends
uses a zero yield. A registered schedule is used only when requested.

- `DividendYield{q}` uses a continuously compounded annual yield and
  Actual/365 Fixed by default. The forward is `spot * exp(-q * t) / D(T)`.
- `CashDividends{"id"}` uses a schedule in the equity currency. The forward
  is `(spot - PV(dividends)) / D(T)`. Include ex-dates strictly after the
  reference date through maturity, inclusive. Discount each amount to
  today using its payment date, even if payment follows maturity.
  The curve must cover those payments or explicitly allow extrapolation.

## European options

Include `<quant/equity/pricers/black_scholes.hpp>`. Exercise and payment
are at expiry. Specify an absolute strike. The pricer uses Black-76 on the
equity forward. With fixed cash dividends this is an adjusted-spot
approximation. It does not model individual stock price jumps at ex-dates.
The prepaid forward must remain positive.

Pass a lognormal flat volatility, curve or surface. Flat volatility uses
Actual/365 Fixed. Curves and surfaces use their own day count and must share
the market reference date. For strike conversion the pricer supplies the
quoted spot and the dividend-adjusted forward at expiry.

```cpp
using namespace nexusq;
const equity::Equity stock{"ABC", core::Currency::EUR};
const equity::EuropeanOption call{stock, expiry, {common::OptionType::Call, 100.0}};
const equity::CashDividends cash{"ABC"};
const auto forward = equity::equity_forward(stock, expiry, market, "ois", cash);
const auto price = equity::black_scholes_price(
    call, market, "ois", market.volatility_surface("ABC"), cash
);
```

Here `market` contains the spot, schedule and smile under `ABC` and a EUR
discount curve under `ois`. The [prepaid forward formulas](https://aimo.web.illinois.edu/Chapter_1.pdf#page=16)
describe the relationship between spot, dividend income and delivery price.

### Digital options and implied volatility

`black_scholes_price` also accepts a `EuropeanDigital` with a
`common::CashOrNothingPayoff` or `common::AssetOrNothingPayoff`. Exercise
is strict. The payoff is zero at the strike for a deterministic terminal spot.

Use `black_scholes_implied_volatility(call, market, "ois", price, cash)`
to invert a discounted vanilla premium. The result is annualized on
Actual/365 Fixed by default. Pass the source curve or surface day count
as the last argument when it differs.

### Spot sensitivities

Include `<quant/equity/pricers/greeks.hpp>`. The function
`black_scholes_greeks` accepts the same arguments as the vanilla pricer.
It returns price, spot delta, spot gamma, vega, theta and rho.

- `SmileDynamics::StickyStrike` is the default. Delta and gamma use the
  analytical forward sensitivities and the derivative of forward with
  respect to spot.
- For surfaces, `StickySpotMoneyness` and `StickyForwardMoneyness` preserve
  volatility at fixed K/S and K/F respectively. The contract strike stays
  fixed. Delta and gamma use symmetric repricing with a relative spot bump
  of 0.0001 by default. These are bump-dependent estimates at smile knots.
  The surface extrapolation policy applies to both shifted quotes.
- Vega is per unit of annualized volatility. Theta is annual calendar decay
  with spot fixed and the expiry's implied financing and dividend rates
  held constant. Cash entitlements are unchanged during this local roll.
  Rho shifts all continuously compounded funding zero rates in parallel,
  including discounting at dividend payment dates. Both hold volatility fixed.

### Monte Carlo

Include `<quant/equity/pricers/monte_carlo.hpp>`. The terminal pricer draws
one lognormal value per observation for a vanilla option. A surface fixes
one volatility at the option's strike and expiry for the entire simulation.

```cpp
#include <quant/math/random/pseudo_random_generator.hpp>

nexusq::math::PseudoRandomGenerator rng{1234};
const auto result = equity::monte_carlo_price(
    call, market, "ois", market.volatility_surface("ABC"), rng, 100000, cash
);
```

For multiple dates use `EquityGbm` from `<quant/equity/models/gbm.hpp>`.
Supply a flat lognormal volatility or a deterministic volatility curve.
Observation dates must be strictly increasing and after the reference date.
Variance increments are differences of total variances `sigma(t)^2 * t`,
which must be non-negative. The final observation is the dividend horizon.

```cpp
equity::EquityGbm paths{
    stock, {first_observation, expiry}, market, "ois",
    market.volatility_curve("ABC"), rng, cash
};
const auto estimate = engines::monte_carlo_price(
    call.payoff, [&] { return paths.sample_path().back(); }, 100000, paths.discount_factor()
);
```

The generator must outlive the sampler. Each draw reuses the path buffer.
Values correspond to the requested dates, after any same-day detachment.
For cash dividends, only the risky component follows GBM. The stock price
adds the value of dividends still attached at each observation date.
This follows the [escrowed dividend model](https://rpc.cfainstitute.org/research/financial-analysts-journal/1988/adapting-the-binomial-model-to-value-options-on-assets-with-fixed-cash-payouts).

### Variance reduction and Monte Carlo Greeks

European, Asian, lookback and barrier options share the same settings.
Both variance reduction methods are opt-in and can be combined.

```cpp
#include <quant/equity/pricers/monte_carlo_greeks.hpp>

const engines::VarianceReduction reduction{
    .antithetic = true, .control_pilot_samples = 1024
};
const auto price = equity::monte_carlo_price(
    call, market, "ois", market.flat_volatility("ABC"), rng, 50000, cash, reduction
);
const auto risk = equity::monte_carlo_greeks(
    call, market, "ois", market.flat_volatility("ABC"), rng, 50000, cash, reduction
);
const auto delta = risk.spot_delta.value;
const auto delta_error = risk.spot_delta.standard_error;
```

Antithetic sampling averages the payoffs of paths driven by Z and −Z.
Each pair counts as one independent observation. The control is the last
simulated share price minus its forward, discounted to the valuation date
with the payment discount factor. An independent pilot fits the coefficient.
Zero pilot observations disable the control. The example uses 1,024 pilot
pairs and 50,000 production pairs per call, with only the latter counted
in `samples`. Compare standard errors at equal work for the payoff of interest.

`risk.valuation` contains the price estimate. Each sensitivity uses the same
normal draws and fitted coefficient across scenarios. Its standard error
comes from the individual finite differences and excludes discretization
and bump bias. Barrier sensitivities, especially gamma, can be noisy.
Pass `MonteCarloBumps` after the reduction settings to change the steps.

| Field | Default step | Convention |
| --- | --- | --- |
| `spot_delta`, `spot_gamma` | 1% of spot | Per unit of spot, with known observations fixed |
| `vega` | 0.001 | Per unit parallel shift of annualized volatility quotes |
| `theta` | 0.1/365 years | Annual decay on the volatility time basis, with expiry financing and dividend yield frozen |
| `rho` | 0.0001 | Per unit parallel shift of continuous funding rates, including dividend payments |

Differences are central, with a second-order forward vega when a down
shift would make volatility negative. A European surface quote stays fixed
at the original strike and expiry except for the vega shift. Theta holds
cash entitlements and the observation schedule fixed. Its step must stay
short of the first future fixing. Bumped total variances must remain
non-decreasing. Greeks require a future expiry. A known payment has exact
discount sensitivities and consumes no draws.

## Trees and finite differences

Include `<quant/equity/pricers/early_exercise.hpp>`. All three pricers
accept `EuropeanOption`, `AmericanOption` and `BermudanOption` with a
non-negative absolute strike and flat lognormal volatility on Actual/365
Fixed. Exercise pays immediately, per share, in the equity currency.

```cpp
using namespace nexusq;
const common::VanillaPayoff put{common::OptionType::Put, 100.0};
const common::FlatVolatility vol{0.20, common::VolatilityType::Lognormal};
const equity::AmericanOption american{stock, expiry, put};
const equity::BermudanOption bermudan{stock, expiry, put, {expiry.add_months(-3)}};
const auto binomial = equity::binomial_price(american, market, "ois", vol, 1000);
const auto trinomial = equity::trinomial_price(bermudan, market, "ois", vol, 1000);
const auto pde = equity::finite_difference_price(american, market, "ois", vol, 1000, 640);
```

Expiry is always exercisable. A Bermudan schedule contains only earlier
dates in strictly increasing order. An empty schedule gives a European
option. Past dates are ignored for an outstanding contract. An American
option can exercise at every time node including today. Refine the grid
to approximate continuous exercise.

The requested time steps (default 500) are a positive minimum. The grid
rounds up to include all remaining Bermudan exercise dates or all American
cash ex-dates exactly. This can require a daily grid or finer. Fractional
days use linear interpolation of the adjacent day-count fractions.
The PDE takes an even number of space intervals (default 400, minimum 4).
Check convergence by refining both dimensions.

Pass `DividendYield` or `CashDividends` after the grid sizes. The default is
zero yield. Cash dividends follow the same escrow model as `EquityGbm`.
Dated exercise uses the ex-dividend spot. American exercise also captures
the instant before each future detachment, including one at expiry.

### Longstaff–Schwartz Monte Carlo

Include `<quant/equity/pricers/longstaff_schwartz.hpp>`. This pricer uses
the same contracts, dividend rules, volatility and time grid conventions
as the trees. The default minimum is 50 steps.

```cpp
nexusq::math::PseudoRandomGenerator rng{1234};
const auto estimate = equity::longstaff_schwartz_price(
    american, market, "ois", vol, rng, 80000, 40000, 50
);
```

Here 40,000 training paths determine when to exercise. A separate set of
80,000 pricing paths estimates the value of that policy. Supply at least
two pricing paths and three training paths. The standard error measures
sampling uncertainty conditional on the policy. It excludes errors from
the regression and exercise grid. Immediate exercise and deterministic
payments return zero pricing samples.

## Dupire local volatility

Include `<quant/equity/pricers/dupire.hpp>`. Build a snapshot from a
lognormal implied volatility surface, the funding curve and a continuous
dividend yield. Rebuild it after market changes. Supply increasing future
expiries, including each maturity to price, and at least four increasing
values of k = log(K/F). The source surface can use any supported strike
axis. Its own extrapolation policy applies when sampling quotes.

```cpp
const equity::DupireLocalVolatility local{
    stock, market, "ois", smile, {expiry.add_months(-3), expiry},
    {-0.4, -0.2, 0.0, 0.2, 0.4}, equity::DividendYield{0.02},
    nexusq::math::ExtrapolationPolicy::Flat
};
const auto sigma = local.through(expiry).back().local_volatility(0.0);
const auto price = equity::dupire_price(call, local, 1.6, 640, 600);
```

Each slice covers the interval ending at its expiry. Total implied
variance w starts at zero. The time derivative uses differences at fixed
k on the surface day count. Three-point strike differences act on the
midpoint variance. The [Dupire density factor](https://codebrowser.dev/quantlib/quantlib/ql/termstructures/volatility/equityfx/localvolsurface.cpp.html)
is `(1 - k w_k / (2w))² - w_k² (1/w + 1/4) / 4 + w_kk / 2`.
Divide the time derivative by this factor to get local variance.
At each requested expiry the builder also converts the sampled quotes to
Black calls in units of the prepaid forward. Their slopes against K/F
must lie in [−1, 0] and increase weakly, including the segment from K = 0.
Decreasing total variance and non-positive midpoint density factors are rejected.
A flat zero-variance stencil gives zero local volatility.

The two outside quotes serve only as derivative inputs. Local variance
is linear between interior nodes and constant over each time interval.
The default rejects queries outside those nodes. The example explicitly
extends the end values. The European PDE uses log-forward coordinates
from −1.6 to 1.6, 640 space intervals and 600 time steps per slice.
For a positive strike the domain must contain log(K/F) in its interior.
Check sensitivity to the domain, mesh and derivative nodes. Bilinear
implied quotes can have kinks and the sampled checks do not guarantee
an arbitrage-free continuous surface.

## Heston stochastic variance

Include `<quant/equity/pricers/heston.hpp>`. Both pricers accept a European
vanilla, use Actual/365 Fixed and take optional dividends last. Cash
dividends follow the adjusted-forward approximation used by Black–Scholes.

```cpp
const equity::HestonModel model{
    .initial_variance = 0.04, .mean_reversion = 2.0,
    .long_run_variance = 0.04, .vol_of_variance = 0.3, .correlation = -0.7
};
const auto price = equity::heston_price(call, market, "ois", model);
const auto mc = equity::heston_monte_carlo_price(
    call, market, "ois", model, rng, 40000, 128
);
```

Variance follows `dv = κ(θ − v)dt + ξ sqrt(v)dW`. The initial and long-run
inputs are annualized variances, so 0.04 corresponds to 20% volatility.
Correlation couples the return and variance shocks. The model allows
zero mean reversion and does not require the Feller condition.

Near the money Fourier pricing subtracts a Black reference with matching
expected integrated variance on the contour u − i/2. Beyond three
reference standard deviations in log strike, the pricer looks for a safe
exponential tilt to integrate the out-of-the-money premium directly.
It uses the central contour if the search finds no admissible improvement.
The damped integral is normalized by the corresponding real moment.
An unresolved damped integral or failure to converge raises a numerical error.
The simulation
uses full truncation Euler for variance and log steps for the stock.
When ξ is zero both methods use the exact integrated variance. Refine the
simulation time steps separately from sampling error. The tests include
a [QuantLib reference case](https://github.com/lballabio/QuantLib/blob/master/test-suite/hestonmodel.cpp)
and independent inversion of the two exercise probabilities.

### Heston calibration

Include `<quant/equity/calibration/heston.hpp>`. Supply a European
`common::OptionPriceGrid` of calls or puts, or a lognormal
`common::VolatilitySurface`. The fit visits the original expiry and strike
nodes. Strike coordinates use the quoted spot and the dividend-adjusted
forward at each expiry. Premiums must have positive time value and be in
the stock currency. Pass the same dividend convention as for pricing.
Each expiry must satisfy the same discrete call spread and convexity
checks as Dupire. Calendar checks compare adjacent expiries where the
same quote column has matching K/F. An ITM premium too close to intrinsic
to recover its time value reliably is rejected. Prefer OTM quotes or
implied volatility inputs for very small premiums.

```cpp
const equity::HestonModel seed{0.04, 1.5, 0.05, 0.3, -0.6};
const auto fit = equity::calibrate_heston(
    stock, market, "ois", smile, seed, equity::DividendYield{0.02}
);
const auto fitted_price = equity::heston_price(
    call, market, "ois", fit.model, equity::DividendYield{0.02}
);
```

The five-parameter fit requires at least five informative quotes. Start
with strictly positive variance parameters, mean reversion and volatility
of variance, and correlation strictly between −1 and 1. The optimizer
uses log parameters and a hyperbolic tangent for correlation. It fits
all nodes with equal weight in annualized Black implied volatility. The
surface day count applies to implied quotes. Premium grids use Actual/365
Fixed. Heston dynamics always use Actual/365 Fixed.

`fit.residuals` holds model minus observed volatility in expiry-major
order. `fit.rmse()` uses the same units, so 0.01 is one volatility point.
`fit.iterations` counts accepted steps. A small `fit.scaled_pivot_ratio`
signals nearly dependent parameter sensitivities in the transformed
coordinates. Inspect residuals across the smile
and compare starting points. Local convergence does not guarantee a
unique global fit. Pass `math::LeastSquaresSettings` after dividends to
override the solver settings.

## Local stochastic volatility

Include `<quant/equity/pricers/lsv.hpp>`. An `LsvModel` fits a leverage
function to a Dupire snapshot for **given** variance and rate parameters.
Rebuild it after changing those parameters, the smile, rates or dividends.
Use `{fit.model}` for the variance factors and the model returned by
[rate calibration](../ir/README.md#caplets-and-calibration) for funding.
Spot-rate correlations remain separate inputs.
It uses the original funding curve through the Dupire forwards and discounts.
The yield is deterministic and continuous. Each Dupire interval rescales
the local variance onto the Actual/365 Fixed clock of the joint process.

```cpp
using namespace nexusq;
const equity::LsvDynamics dynamics{
    .variances = {{0.02, 2.0, 0.02, 0.10, -0.6}, {0.02, 1.0, 0.02, 0.08, -0.35}},
    .rates = ir::GaussianHjm{{{0.15, 0.007}}},
    .spot_rate_correlations = {-0.2}
};
math::PseudoRandomGenerator training{921};
const equity::LsvModel particles{local, dynamics, training, {20000, 32, 16}};
const equity::LsvModel pde{local, dynamics, equity::LsvPdeSettings{
    .steps_per_slice = 16, .log_price = {-1.2, 1.2, 160},
    .variance = {-0.02, 0.14, 32}, .rate = {-0.06, 0.06, 12}
}};
math::PseudoRandomGenerator pricing{341};
const auto estimate = equity::lsv_monte_carlo_price(call, particles, pricing, 50000);
const auto leverage = pde.through(expiry).back().leverage(0, 0.0);
```

Use `ir::Lgm1f{0.1, 0.01}` for linear Gaussian Markov rates, or omit
`rates` and the correlations for deterministic funding. See the
[rate conventions](../ir/README.md). One or two Heston variances contribute
additively after full truncation. Their initial sum must be positive.
Each variance driver has its own correlation with the spot return and an
independent residual. Rate innovations are mutually independent. Their
correlations with spot have squared norm at most one. Cross-correlations
with the variance drivers therefore follow from the shared spot shock.
Zero-volatility rate factors consume no random draws or grid axes.
Active factors keep their original correlation indices.

### Calibration

Let X = log(S/F), V be the sum of positive variance factors and p the
density of X weighted by the path discount relative to the initial curve.
At each left endpoint, the squared leverage is the rate-adjusted local
variance divided by the discounted conditional mean of V given X.
For stochastic funding the adjustment at x is twice the integral up to x
of the discounted short-rate spread density, divided by p(x). The spread
is centered using the discounted mean. The same stochastic rate integral
enters the stock drift and the path discount. See the
[hybrid calibration equation](https://epubs.siam.org/doi/10.1137/17M1114570).

- **Particles** are sorted by X and split into approximately equal counts
  with tied levels kept together. The example uses 20,000 paths, 32 bins
  and 16 steps per slice. Use at least two bins and two paths per requested
  bin. Conditional estimates use discounted weights. The rate integral
  uses bin masses and neighboring center spacings.
- **Forward PDE** uses a [semi-Lagrangian Fokker–Planck scheme](https://epubs.siam.org/doi/10.1137/17M1143022).
  Opposite shifts along each independent diffusion direction distribute
  discounted mass to neighboring nodes using multilinear weights.
  The rate integral and density use the same Gaussian smoothing kernel
  with bandwidth equal to the larger of the log spacing and one local
  ATM step deviation. Columns at or below `min_column_mass` are excluded
  from the fit. Outflow through the boundaries is recorded in
  `lost_mass()` and exceeding `max_lost_mass` raises a numerical error.
  Include negative raw variances in the mesh for full truncation.

Both solvers interpolate conditional variance and rate adjustment linearly,
holding the end estimates flat. The Dupire wing policy still applies to
the local target. Use sufficient strike coverage or explicitly choose flat
local variance wings. Construction checks the leverage at the knots of
the local and fitted variance curves, including the final pricing step.
A negative adjusted target or a positive target with non-positive fitted
variance raises a numerical error. Inspect the step and log moneyness in
the exception and refine the grid or particle representation.

### Pricing and convergence

Use the fitted snapshot for European vanillas, cash and asset digitals,
or discrete barriers. Expiry and each monitoring date must be future
Dupire slice endpoints. A touch counts. Rebates are discounted to today
from expiry on each path. The leverage query above uses the start of the
last slice and log-forward moneyness zero. Pricing uses independent paths
on the calibration time grid. Its standard error excludes calibration,
mesh, boundary and time discretization errors.

Use `lsv_repricing` with an independent generator and one or more target
premiums discounted to the valuation date, per share in stock currency.
Choose the same carry and dividend conventions for the model and targets.

```cpp
const std::vector<equity::LsvRepricingQuote> quotes{
    {call, equity::dupire_price(call, local, 1.6, 640, 600)}
};
math::PseudoRandomGenerator validation{729};
const auto rows = equity::lsv_repricing(pde, quotes, validation, 100000);
const auto difference = rows.front().error();
const auto score = rows.front().standardized_error();
```

Each row reports expiry, absolute strike, side, target, and Monte Carlo
estimate in input order. The error is model minus target. Its standardized
value divides by the pricing standard error and is empty for zero standard
error. All rows share paths, so their errors are correlated. Include both
wings and several expiries, and repeat particle calibration with fresh seeds.

The PDE stores two mass arrays. Each has one axis for X, one per stochastic
variance and one per stochastic rate factor. The default grid uses 160 log
price intervals. With two stochastic variances and two stochastic rates,
the buffers alone require about 773 MiB. Prefer particles for the largest
grids. Check vanilla repricing
and refine particle counts, bin sizes and time steps. For the PDE refine
space with time, keeping squared spacing small relative to the time step.
Small boundary losses alone do not establish convergence.

## Discretely observed options

The equity `monte_carlo_price` overloads accept `AsianOption`, `LookbackOption`
and `BarrierOption` with a flat lognormal volatility or a volatility curve.
Supply at least two samples and a non-empty, strictly increasing schedule
ending on or before expiry. All payments are per share at expiry.

The pricer reads historical observations from `MarketData` using the
equity spot identifier as the fixing series. Missing required past fixings
raise an error. For the reference date it uses the recorded fixing if
available and otherwise the spot. A known payment returns its discounted
value with zero standard error and zero simulated samples.

### Asian options

Include `<quant/equity/instruments/asian_option.hpp>`. The average A gives
equal weight to each fixing. Use `AsianAverage::Arithmetic` (default) or
`AsianAverage::Geometric`. The two [Asian payoff conventions](https://aimo.web.illinois.edu/Chapter_6.pdf#page=14)
use the following terminal payments.

| Payoff | Call | Put |
| --- | --- | --- |
| Fixed absolute strike K | max(A − K, 0) | max(K − A, 0) |
| Floating strike A | max(S(T) − A, 0) | max(A − S(T), 0) |

```cpp
const equity::AsianOption fixed{
    stock, expiry, common::VanillaPayoff{common::OptionType::Call, 100.0},
    fixings, equity::AsianAverage::Arithmetic
};
const equity::AsianOption floating{
    stock, expiry, equity::FloatingAsianPayoff{common::OptionType::Put},
    fixings, equity::AsianAverage::Geometric
};
const auto asian = equity::monte_carlo_price(
    floating, market, "ois", market.flat_volatility("ABC"), rng, 100000, cash
);
```

For fixed strikes, simulation ends at the last fixing. For floating strikes
the terminal spot is also required, but enters the average only if expiry
is explicitly scheduled. Once all fixings are known, a floating Asian
becomes a vanilla option struck at the realised average.

### Lookback options

Include `<quant/equity/instruments/lookback_option.hpp>`. Let M and m be the
maximum and minimum prices over the scheduled fixings. The two
[lookback conventions](https://www.mathworks.com/help/fininst/supported-equity-derivatives.html)
give these payments at expiry.

| Payoff | Call | Put |
| --- | --- | --- |
| Fixed absolute strike K | max(M − K, 0) | max(K − m, 0) |
| Floating strike | max(S(T) − m, 0) | max(M − S(T), 0) |

```cpp
const equity::LookbackOption fixed_lookback{stock, expiry, call.payoff, fixings};
const equity::LookbackOption floating_lookback{
    stock, expiry, equity::FloatingLookbackPayoff{common::OptionType::Put}, fixings
};
const auto lookback = equity::monte_carlo_price(
    floating_lookback, market, "ois", market.flat_volatility("ABC"), rng, 100000, cash
);
```

The terminal spot enters the extrema only if expiry is a fixing date.
If monitoring ends before expiry, a floating lookback becomes a vanilla
option struck at the realised minimum for a call or maximum for a put.

### Barrier options

Include `<quant/equity/instruments/barrier_option.hpp>`. A touch counts as
a hit. Monitoring is discrete, including expiry only when scheduled.
`UpAndIn` and `DownAndIn` activate on a hit. `UpAndOut` and `DownAndOut`
deactivate on a hit. At expiry the active contract pays the vanilla payoff
and the inactive contract pays the rebate (zero by default).

```cpp
const equity::BarrierOption barrier{
    stock, expiry, call.payoff, monitoring_dates,
    equity::BarrierType::UpAndOut, 130.0, 2.0
};
const auto knock_out = equity::monte_carlo_price(
    barrier, market, "ois", market.flat_volatility("ABC"), rng, 100000, cash
);
```
