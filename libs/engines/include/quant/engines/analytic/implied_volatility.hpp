#pragma once

#include <algorithm>
#include <cmath>

#include <quant/common/marketdata/volatility.hpp>
#include <quant/common/payoffs/payoff.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/analytic/vanilla.hpp>
#include <quant/math/solvers/brent.hpp>

namespace nexusq::engines {

// Invert a discounted European premium per unit to annualized volatility.
[[nodiscard]]
inline core::Real implied_volatility(
    const common::VanillaPayoff& payoff,
    core::Real forward,
    core::Real premium,
    common::VolatilityType type,
    core::Real time_to_expiry,
    core::Real discount_factor
) {
    if (!core::is_finite(premium) || premium < 0.0 || time_to_expiry <= 0.0) {
        throw core::InvalidArgumentError(
            "Implied volatility requires a finite non-negative premium and positive expiry"
        );
    }
    const auto floor = european_vanilla_price(
        payoff, forward, {0.0, type}, time_to_expiry, discount_factor
    );
    const auto strike = payoff.strike();
    const bool black = type == common::VolatilityType::Lognormal;
    if (black) {
        const auto cap = payoff.type() == common::OptionType::Call ? forward : strike;
        if (strike == 0.0 || premium >= discount_factor * cap) {
            throw core::InvalidArgumentError("No unique finite Black-76 implied volatility");
        }
    }
    if (premium < floor) {
        throw core::InvalidArgumentError("Premium below discounted intrinsic value");
    }
    if (premium == floor) {
        return 0.0;
    }

    // Strip intrinsic value by parity to keep small time values in the residual.
    const common::VanillaPayoff otm{
        forward <= strike ? common::OptionType::Call : common::OptionType::Put, strike
    };
    const auto target = premium - floor;
    const auto residual = [&](core::Real deviation) {
        return detail::vanilla_value(otm, forward, type, deviation, discount_factor).price
             - target;
    };

    // Near the money, time value sets the scale even for very small deviations.
    auto upper = std::max(std::abs(forward - strike), target / discount_factor);
    if (black) {
        upper /= std::max(forward, strike);
    }
    if (!core::is_finite(upper) || upper == 0.0) {
        throw core::NumericalError("Cannot scale implied volatility bracket");
    }
    while (residual(upper) < 0.0) {
        upper *= 2.0;
        if (!core::is_finite(upper)) {
            throw core::NumericalError("Cannot bracket implied volatility");
        }
    }
    const auto deviation = upper * math::brent(
        [&](core::Real x) { return residual(x * upper); },
        0.0, 1.0, 8.0 * core::constants::machine_epsilon
    );
    const auto result = deviation / std::sqrt(time_to_expiry);
    if (!core::is_finite(result) || result <= 0.0) {
        throw core::NumericalError("Implied volatility is outside the representable range");
    }
    return result;
}

} // namespace nexusq::engines
