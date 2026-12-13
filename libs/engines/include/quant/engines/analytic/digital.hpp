#pragma once

#include <concepts>

#include <quant/common/marketdata/volatility.hpp>
#include <quant/common/payoffs/digital_payoff.hpp>
#include <quant/common/payoffs/payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/analytic/vanilla.hpp>

namespace nexusq::engines {

template <typename Digital>
    requires (std::same_as<Digital, common::CashOrNothingPayoff> ||
              std::same_as<Digital, common::AssetOrNothingPayoff>)
[[nodiscard]]
inline core::Real european_digital_price(
    const Digital& payoff,
    core::Real forward,
    common::FlatVolatility volatility,
    core::Real time_to_expiry,
    core::Real discount_factor
) {
    const auto deviation = detail::checked_standard_deviation(
        forward, volatility.value, time_to_expiry, discount_factor
    );
    const auto strike = payoff.strike();
    const bool black = volatility.type == common::VolatilityType::Lognormal;
    if (black) {
        detail::validate_black76_domain(forward, strike);
    } else if (volatility.type != common::VolatilityType::Normal) {
        throw core::InvalidArgumentError("Invalid volatility type");
    }

    core::Real amount;
    if (deviation == 0.0 || (black && strike == 0.0)) {
        // The payoff uses strict exercise, including exactly at the strike.
        amount = payoff(forward);
    } else {
        constexpr bool cash = std::same_as<Digital, common::CashOrNothingPayoff>;
        const auto sign = payoff.type() == common::OptionType::Call ? 1.0 : -1.0;
        constexpr auto shift = cash ? -0.5 : 0.5;
        const auto d = black
            ? detail::log_forward_over_strike(forward, strike) / deviation + shift * deviation
            : (forward - strike) / deviation;
        const auto probability = detail::normal_cdf(sign * d);
        if constexpr (cash) {
            amount = payoff.cash_amount() * probability;
        } else {
            amount = forward * probability;
            if (!black) {
                amount += sign * deviation * detail::normal_density(d);
            }
        }
    }
    // An asset-or-nothing option can deliver a negative underlying under Bachelier.
    const auto price = discount_factor * amount;
    if (!core::is_finite(price)) {
        throw core::NumericalError("Non-finite digital option price");
    }
    return price;
}

} // namespace nexusq::engines
