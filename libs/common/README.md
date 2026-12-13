# NexusQ - common

Link `NexusQ::common` for day counts, discount curves and bootstrapping,
cash flows, payoffs and market data.

## Market data

Include `<quant/common/marketdata/market_data.hpp>`. A `MarketData` snapshot
has one reference date. Each category has its own identifiers. For example,
the same underlying can have a spot, a dividend schedule and a volatility
surface under the same identifier. A duplicate within a category throws
and leaves the original entry intact.

### Observed data

- `DividendSchedule` holds non-negative cash amounts per share in one
  currency, ordered by ex-date. Each payment date must be on or after its
  ex-date. Multiple events can share an ex-date. The schedule keeps all
  events, including past ones, so callers can apply their own cutoff.
- `OptionPriceGrid` holds non-negative premiums per unit in one currency
  for a single option type (call or put). Rows are expiries after the
  reference date. Columns use the selected strike convention.
  Both axes must increase strictly. `price(expiry, strike)` requires an
  exact match on both axes and throws if the quote is missing.

### Strike conventions

`OptionPriceGrid` and `VolatilitySurface` default to `StrikeType::Absolute`.
Pass the strike type after the prices for a price grid or immediately
after the volatility type for a surface. `strike_type_from_code` accepts
the following codes, ignoring case, spaces, hyphens and underscores.

| Code | StrikeType | Coordinate |
| --- | --- | --- |
| ABS | Absolute | K |
| MN | Moneyness | K / S |
| MN FWD | ForwardMoneyness | K / F(T) |
| LOG MN | LogMoneyness | ln(K / S) |
| LOG or LOG MN FWD | LogForwardMoneyness | ln(K / F(T)) |

`S` is the spot on the reference date. Supply the outright forward
`F(T)` for the requested expiry in the same units as the absolute strike.
Conversions use only the required references. Converting between a ratio
and its own logarithm needs neither price. Moneyness ratios and the prices
used to compute them must be positive and finite. Log coordinates can
be negative, zero or positive.

```cpp
using namespace nexusq::common;
const StrikeContext context{.spot = 100.0, .forward = 125.0};
const auto mn_fwd = convert_strike(
    1.10, StrikeType::Moneyness, StrikeType::ForwardMoneyness, context
); // 0.88
const auto vol = surface.volatility(expiry, 110.0, StrikeType::Absolute, context);
const auto premium = grid.price(expiry, mn_fwd, StrikeType::ForwardMoneyness, context);
```

Two-argument queries use the stored axis. Typed queries convert the input
to that axis before lookup or interpolation. This preserves the quoted
nodes even when forwards vary by expiry. Only converted queries allow
roundoff at a grid quote or a surface boundary. Prices are never interpolated.

### Volatility

`VolatilityCurve` interpolates annualized volatility linearly in time to
expiry. `VolatilitySurface` interpolates it bilinearly in time and the
selected strike coordinate. Both require at least two
points per axis. Use `FlatVolatility` for a single constant quote.

Lognormal volatility uses decimal returns per square root of a year
(0.20 means 20%). The unshifted lognormal surface requires positive absolute strikes.
Normal volatility uses underlying quote units per square root of a year
and allows signed absolute strikes.

Expiries must follow the reference date. Time defaults to Actual/365 Fixed.
Extrapolation defaults to `math::ExtrapolationPolicy::None`. The optional
`Flat` and `Linear` policies apply to both surface axes. A negative
extrapolated volatility raises `core::NumericalError`. Interpolating
volatility directly gives no guarantee of arbitrage-free option prices.
