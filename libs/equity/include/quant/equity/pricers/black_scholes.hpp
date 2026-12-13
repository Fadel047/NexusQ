#pragma once

#include <concepts>
#include <string_view>

#include <quant/common/day_count/day_count.hpp>
#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/marketdata/strike.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/analytic/digital.hpp>
#include <quant/engines/analytic/implied_volatility.hpp>
#include <quant/engines/analytic/vanilla.hpp>
#include <quant/equity/instruments/european_option.hpp>
#include <quant/equity/pricers/forward.hpp>

namespace nexusq::equity {

template <typename Volatility>
concept EquityVolatility = std::same_as<Volatility, common::FlatVolatility> ||
                           std::same_as<Volatility, common::VolatilityCurve> ||
                           std::same_as<Volatility, common::VolatilitySurface>;

namespace detail {

struct BlackScholesInputs {
    ForwardInputs carry;
    common::FlatVolatility volatility;
    core::Real time;
};

template <typename Option, EquityVolatility Volatility>
[[nodiscard]]
inline BlackScholesInputs black_scholes_inputs(
    const Option& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const Volatility& volatility,
    const Dividends& dividends
) {
    const auto strike = option.payoff.strike();
    if (strike < 0.0) {
        throw core::InvalidArgumentError("Equity option strike must be non-negative");
    }
    const auto& reference = market.reference_date();
    auto day_count = common::DayCountConvention::Actual365Fixed;
    common::VolatilityType type;
    core::Real sigma = 0.0;
    if constexpr (std::same_as<Volatility, common::FlatVolatility>) {
        type = volatility.type;
        sigma = volatility.value;
    } else {
        type = volatility.type();
        if (volatility.reference_date() != reference) {
            throw core::InvalidArgumentError("Equity and volatility reference dates must match");
        }
        day_count = volatility.day_count();
    }
    if (type != common::VolatilityType::Lognormal) {
        throw core::InvalidArgumentError("Black-Scholes requires lognormal volatility");
    }

    const auto carry = forward_inputs(
        option.underlying, option.expiry, market, discount_curve_id, dividends
    );
    // The payoff is deterministic at expiry and a zero strike needs no smile quote.
    if (option.expiry > reference && strike > 0.0) {
        if constexpr (std::same_as<Volatility, common::VolatilityCurve>) {
            sigma = volatility.volatility(option.expiry);
        } else if constexpr (std::same_as<Volatility, common::VolatilitySurface>) {
            sigma = volatility.volatility(
                option.expiry, strike, common::StrikeType::Absolute, {carry.spot, carry.forward}
            );
        }
    }
    const auto time = common::year_fraction(reference, option.expiry, day_count);
    return {carry, {sigma, type}, time};
}

} // namespace detail

template <EquityVolatility Volatility>
[[nodiscard]]
inline core::Real black_scholes_price(
    const EuropeanOption& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const Volatility& volatility,
    const Dividends& dividends = DividendYield{}
) {
    const auto [carry, vol, time] = detail::black_scholes_inputs(
        option, market, discount_curve_id, volatility, dividends
    );
    return engines::black76_price(
        option.payoff, carry.forward, vol.value, time, carry.discount_factor
    );
}

template <typename Payoff, EquityVolatility Volatility>
[[nodiscard]]
inline core::Real black_scholes_price(
    const EuropeanDigital<Payoff>& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const Volatility& volatility,
    const Dividends& dividends = DividendYield{}
) {
    const auto [carry, vol, time] = detail::black_scholes_inputs(
        option, market, discount_curve_id, volatility, dividends
    );
    return engines::european_digital_price(
        option.payoff, carry.forward, vol, time, carry.discount_factor
    );
}

[[nodiscard]]
inline core::Real black_scholes_implied_volatility(
    const EuropeanOption& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    core::Real premium,
    const Dividends& dividends = DividendYield{},
    common::DayCountConvention day_count = common::DayCountConvention::Actual365Fixed
) {
    const auto carry = detail::forward_inputs(
        option.underlying, option.expiry, market, discount_curve_id, dividends
    );
    return engines::implied_volatility(
        option.payoff, carry.forward, premium, common::VolatilityType::Lognormal,
        common::year_fraction(market.reference_date(), option.expiry, day_count),
        carry.discount_factor
    );
}

} // namespace nexusq::equity
