#pragma once

#include <cmath>

#include <quant/common/marketdata/volatility.hpp>
#include <quant/common/payoffs/payoff.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/analytic/vanilla.hpp>

namespace nexusq::engines {

struct VanillaGreeks {
    core::Real price;
    core::Real forward_delta;
    core::Real forward_gamma;
    core::Real vega;
    core::Real theta;
    core::Real rho;
};

// Fixed absolute strike and volatility. Payment at expiry, D = exp(-r T).
// Theta is annual calendar decay at fixed forward and r. Rho holds forward fixed.
[[nodiscard]]
inline VanillaGreeks european_vanilla_greeks(
    const common::VanillaPayoff& payoff,
    core::Real forward,
    common::FlatVolatility volatility,
    core::Real time_to_expiry,
    core::Real discount_factor
) {
    const auto deviation = detail::checked_standard_deviation(
        forward, volatility.value, time_to_expiry, discount_factor
    );
    if (time_to_expiry == 0.0) {
        throw core::InvalidArgumentError("Greeks require positive time to expiry");
    }
    const auto [price, d] = detail::vanilla_value(
        payoff, forward, volatility.type, deviation, discount_factor
    );
    const auto sign = payoff.type() == common::OptionType::Call ? 1.0 : -1.0;
    const bool black = volatility.type == common::VolatilityType::Lognormal;
    core::Real delta;
    core::Real gamma = 0.0;
    core::Real vega = 0.0;
    if (deviation == 0.0 || (black && payoff.strike() == 0.0)) {
        if (forward == payoff.strike()) {
            throw core::InvalidArgumentError("Forward delta is undefined at the payoff kink");
        }
        delta = sign * (forward - payoff.strike()) > 0.0 ? sign * discount_factor : 0.0;
    } else {
        const auto scale = black ? forward : 1.0;
        const auto density = discount_factor * detail::normal_density(d);
        delta = sign * discount_factor * detail::normal_cdf(sign * d);
        gamma = density / deviation / scale;
        vega = density * scale * std::sqrt(time_to_expiry);
    }
    const auto theta = (-std::log(discount_factor) * price - 0.5 * volatility.value * vega)
                     / time_to_expiry;
    const auto rho = -time_to_expiry * price;
    if (!core::is_finite(delta) || !core::is_finite(gamma) || !core::is_finite(vega) ||
        !core::is_finite(theta) || !core::is_finite(rho)) {
        throw core::NumericalError("Non-finite European option sensitivity");
    }
    return {price, delta, gamma, vega, theta, rho};
}

} // namespace nexusq::engines
