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
