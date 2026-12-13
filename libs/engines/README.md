# NexusQ - engines

Link `NexusQ::engines` to use the pricing functions. The target exposes
`NexusQ::common` for payoffs and market data.

## European vanilla options

Include `<quant/engines/analytic/vanilla.hpp>`. Both functions return the
present value per unit of underlying, in the same units as the forward.

| Function | Annualized volatility | Forward and absolute strike |
| --- | --- | --- |
| `black76_price` | Lognormal, decimal returns | Positive forward and non-negative strike |
| `bachelier_price` | Normal, forward quote units | Signed forward and strike |

Pass the outright forward for expiry, the annualized volatility, the year
fraction to expiry on the volatility time basis and the discount factor to
payment. Discount factors above one are allowed. At zero time or zero
volatility the result is the discounted payoff evaluated at the forward.

```cpp
const nexusq::common::VanillaPayoff call{nexusq::common::OptionType::Call, 100.0};
const auto price = nexusq::engines::black76_price(call, 105.0, 0.20, 1.0, 0.96);
```

`european_vanilla_price` accepts a `common::FlatVolatility` in the volatility
argument and selects the formula by its type. When using a volatility
surface, query it with the absolute payoff strike and the expiry's forward.
Supply the spot as well for a spot-based moneyness axis.

```cpp
using namespace nexusq::common;
const auto sigma = surface.volatility(
    expiry, call.strike(), StrikeType::Absolute, {.spot = spot, .forward = forward}
);
const auto time = year_fraction(surface.reference_date(), expiry, surface.day_count());
const auto pv = nexusq::engines::european_vanilla_price(
    call, forward, {sigma, surface.type()}, time, curve.discount_factor(expiry)
);
```

This example assumes payment at expiry and a shared reference date for
the surface and discount curve. The pricing functions compute the total
standard deviation internally. [QuantLib's Black and Bachelier formulas](https://codebrowser.dev/quantlib/quantlib/ql/pricingengines/blackformula.cpp.html)
take that standard deviation directly.

### Analytical sensitivities

Include `<quant/engines/analytic/greeks.hpp>` and call
`european_vanilla_greeks` with the same inputs as `european_vanilla_price`.
The result includes the discounted price. The strike is absolute and the
volatility is held fixed when the forward moves, even for a smile quoted
in moneyness. Payment is at expiry with a flat continuously compounded rate
`r = -log(discount_factor) / time_to_expiry`.

| Field | Sensitivity |
| --- | --- |
| `forward_delta` | First derivative with respect to the forward |
| `forward_gamma` | Second derivative with respect to the forward |
| `vega` | Per unit of annualized volatility in the model's quote units |
| `theta` | Annual calendar decay at constant forward and rate |
| `rho` | Per unit of continuous rate at constant forward |

The combined result requires positive time to expiry. At zero volatility
the engine rejects an at-the-money payoff because its delta is undefined.

### Implied volatility and digitals

`<quant/engines/analytic/implied_volatility.hpp>` provides
`implied_volatility(payoff, forward, premium, type, time, discount)`.
The premium is discounted. The return value is annualized. The engine
uses put-call parity and solves for total standard deviation with Brent's
method. Discounted intrinsic value gives zero volatility. Expired options,
premiums below intrinsic value, zero Black strikes and Black premiums at
or above the discounted upper bound are rejected.

`<quant/engines/analytic/digital.hpp>` provides `european_digital_price`.
Use the vanilla pricing arguments with a `CashOrNothingPayoff` or an
`AssetOrNothingPayoff`. Exercise is strict. With a deterministic underlying
equal to the strike, both calls and puts pay zero. A Bachelier asset
digital can have a negative value.

## Monte Carlo

Include `<quant/engines/monte_carlo/monte_carlo.hpp>`. Supply a sampler
that generates one independent state per call under the pricing measure.
The payoff maps that state to a scalar payment. The engine applies a
single deterministic discount factor and accumulates the price and its
estimated standard error in one pass. At least two observations are required.

```cpp
#include <quant/math/random/distributions/normal_distribution.hpp>
#include <quant/math/random/pseudo_random_generator.hpp>

// One year, forward 105, annual normal volatility 20 in forward units.
nexusq::math::PseudoRandomGenerator rng{4173};
nexusq::math::NormalDistribution terminal{rng, 105.0, 20.0};
const auto estimate = nexusq::engines::monte_carlo_price(
    call, [&] { return terminal.sample(); }, 100000, 0.96
);
```

`estimate.samples` counts independent observations. With antithetic sampling,
return the average payoff of each pair as one observation. The reported
`standard_error` assumes independent observations with finite variance.

For a control variate, let the sampler return a `ControlledObservation`
containing the target payment and a control payment minus its known mean.
Use `fit_control_variate(sample, pilot_samples)` on at least two independent
pilot observations. It estimates covariance divided by control variance
and returns zero for a constant control. On fresh draws, accumulate
`sample().adjusted(beta)` in `MonteCarloStatistics` and call `result()`.
The statistics take discounted observations directly. Keep the discount
and pairing conventions consistent between the pilot and pricing draws.
