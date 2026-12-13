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

## Lognormal trees and finite differences

Include `<quant/engines/lognormal/tree.hpp>` or
`<quant/engines/lognormal/finite_difference.hpp>`. The three engines take
a `LognormalExerciseGrid` with total standard deviation and one optional
discounted exercise payoff per node in time, including today and expiry.
The last payoff is mandatory. Each interval carries equal variance.

For a risky price divided by its forward, Y, the exercise value is
`max(slope * Y + intercept, 0)`. For example a European call has terminal
coefficients `{D(T) * F(T), -D(T) * K}`. All values are already discounted
to today. Rollback compares the conditional expectation with exercise
where allowed. With zero variance the largest discounted payoff wins.

- `binomial_price(grid)` uses reciprocal jumps and probabilities that keep
  the conditional mean of Y unchanged.
- `trinomial_price(grid)` combines two such half steps per interval.
  Both recombining trees use linear storage and quadratic time.
- `finite_difference_price(grid, space_steps)` solves the backward pricing
  equation in log Y using the tridiagonal solver from `math`. The mesh
  spans eight standard deviations plus half the total variance on each
  side. Discounted boundary values stay fixed between exercise dates.
  The scheme uses Crank–Nicolson when the variance per step is at most
  twice the squared log spacing. Otherwise it increases the implicit
  weight to keep the explicit stencil non-negative. Work scales with the
  product of time and space steps.

### Longstaff–Schwartz

Include `<quant/engines/monte_carlo/longstaff_schwartz.hpp>` and call
`longstaff_schwartz_price(grid, generator, samples, training_samples)`.
The grid is the same as for trees. Simulation visits only eligible dates.
By convexity, waiting is at least as valuable when the terminal affine
payoff dominates the earlier one at every positive relative price.
The engine skips training at these dates.

Each remaining regression fits discounted future cash flows on the
in-the-money paths using a constant, Y − 1 and its square. Rank-deficient
fits use the sample mean. An empty fit defers exercise. The initial
decision compares intrinsic value to the training estimate. The fitted
policy is then evaluated on fresh paths. Training storage scales with
training paths times exercise dates. Pricing streams one path at a time.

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
