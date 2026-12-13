#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>

#include <quant/common/marketdata/volatility.hpp>
#include <quant/common/payoffs/payoff.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::engines {

namespace detail {

[[nodiscard]]
inline core::Real normal_cdf(core::Real x) {
    return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

[[nodiscard]]
inline core::Real normal_density(core::Real x) {
    return std::exp(-0.5 * x * x) * std::numbers::inv_sqrtpi / std::numbers::sqrt2;
}

[[nodiscard]]
inline core::Real checked_standard_deviation(
    core::Real forward,
    core::Real volatility,
    core::Real time_to_expiry,
    core::Real discount_factor
) {
    if (!core::is_finite(forward)) {
        throw core::InvalidArgumentError("Forward must be finite");
    }
    if (!core::is_finite(volatility) || volatility < 0.0) {
        throw core::InvalidArgumentError("Volatility must be finite and non-negative");
    }
    if (!core::is_finite(time_to_expiry) || time_to_expiry < 0.0) {
        throw core::InvalidArgumentError("Time to expiry must be finite and non-negative");
    }
    if (!core::is_finite(discount_factor) || discount_factor <= 0.0) {
        throw core::InvalidArgumentError("Discount factor must be finite and positive");
    }
    const auto deviation = volatility * std::sqrt(time_to_expiry);
    if (!core::is_finite(deviation)) {
        throw core::NumericalError("Non-finite standard deviation");
    }
    return deviation;
}

[[nodiscard]]
inline core::Real discounted_price(core::Real amount, core::Real discount_factor) {
    const auto price = amount * discount_factor;
    if (!core::is_finite(price) || price < 0.0) {
        throw core::NumericalError("Invalid European option price");
    }
    return price;
}

inline void validate_black76_domain(core::Real forward, core::Real strike) {
    if (forward <= 0.0 || strike < 0.0) {
        throw core::InvalidArgumentError(
            "Black-76 requires a positive forward and a non-negative strike"
        );
    }
}

[[nodiscard]]
inline core::Real log_forward_over_strike(core::Real forward, core::Real strike) {
    const auto [low, high] = std::minmax(forward, strike);
    const auto relative_gap = (high - low) / low;
    const auto gap = core::is_finite(relative_gap)
        ? std::log1p(relative_gap)
        : std::log(high) - std::log(low);
    return forward < strike ? -gap : gap;
}

struct VanillaValue {
    core::Real price;
    core::Real standardized_forward; // Black d1 or Bachelier d for the delta.
};

[[nodiscard]]
inline VanillaValue black76_value(
    const common::VanillaPayoff& payoff,
    core::Real forward,
    core::Real deviation,
    core::Real discount_factor
) {
    const auto strike = payoff.strike();
    validate_black76_domain(forward, strike);
    if (deviation == 0.0 || strike == 0.0) {
        return {discounted_price(payoff(forward), discount_factor), 0.0};
    }
    if (forward == strike) {
        // Avoid subtracting two nearly equal probabilities for small deviations.
        const auto amount = forward * std::erf(0.5 * deviation / std::numbers::sqrt2);
        return {discounted_price(amount, discount_factor), 0.5 * deviation};
    }

    // Price the out-of-the-money side directly and add intrinsic value by parity.
    const auto [low, high] = std::minmax(forward, strike);
    const auto log_ratio = log_forward_over_strike(forward, strike);
    const auto log_gap = std::abs(log_ratio);
    const auto scaled = log_ratio / deviation;
    const auto center = -std::abs(scaled);
    const auto half = 0.5 * deviation;
    const auto lower_probability = normal_cdf(center - half);
    core::Real time_value;
    if (deviation + log_gap < 1e-4) {
        // Expand the CDF difference about its midpoint to avoid cancellation.
        // The next relative term is O((deviation + log_gap)^4 / 1920).
        const auto correction = (log_gap * log_gap - deviation * deviation) / 24.0;
        const auto probability = deviation * normal_density(center)
                               * (1.0 + correction);
        time_value = low * probability - (high - low) * lower_probability;
    } else {
        time_value = low * normal_cdf(center + half) - high * lower_probability;
    }
    return {discounted_price(payoff(forward) + time_value, discount_factor), scaled + half};
}

[[nodiscard]]
inline VanillaValue bachelier_value(
    const common::VanillaPayoff& payoff,
    core::Real forward,
    core::Real deviation,
    core::Real discount_factor
) {
    if (deviation == 0.0) {
        return {discounted_price(payoff(forward), discount_factor), 0.0};
    }

    const auto sign = payoff.type() == common::OptionType::Call ? 1.0 : -1.0;
    const auto spread = forward - payoff.strike();
    const auto d = spread / deviation;
    const auto amount = sign * spread * normal_cdf(sign * d) + deviation * normal_density(d);
    return {discounted_price(amount, discount_factor), d};
}

[[nodiscard]]
inline VanillaValue vanilla_value(
    const common::VanillaPayoff& payoff,
    core::Real forward,
    common::VolatilityType type,
    core::Real deviation,
    core::Real discount_factor
) {
    switch (type) {
        case common::VolatilityType::Lognormal:
            return black76_value(payoff, forward, deviation, discount_factor);
        case common::VolatilityType::Normal:
            return bachelier_value(payoff, forward, deviation, discount_factor);
    }
    throw core::InvalidArgumentError("Invalid volatility type");
}

} // namespace detail

[[nodiscard]]
inline core::Real european_vanilla_price(
    const common::VanillaPayoff& payoff,
    core::Real forward,
    common::FlatVolatility volatility,
    core::Real time_to_expiry,
    core::Real discount_factor
) {
    const auto deviation = detail::checked_standard_deviation(
        forward, volatility.value, time_to_expiry, discount_factor
    );
    return detail::vanilla_value(
        payoff, forward, volatility.type, deviation, discount_factor
    ).price;
}

// Unshifted Black-76. Volatility is in decimal returns per square root of a year.
[[nodiscard]]
inline core::Real black76_price(
    const common::VanillaPayoff& payoff,
    core::Real forward,
    core::Real lognormal_volatility,
    core::Real time_to_expiry,
    core::Real discount_factor
) {
    return european_vanilla_price(
        payoff, forward, {lognormal_volatility, common::VolatilityType::Lognormal},
        time_to_expiry, discount_factor
    );
}

// Bachelier. Volatility is in forward quote units per square root of a year.
[[nodiscard]]
inline core::Real bachelier_price(
    const common::VanillaPayoff& payoff,
    core::Real forward,
    core::Real normal_volatility,
    core::Real time_to_expiry,
    core::Real discount_factor
) {
    return european_vanilla_price(
        payoff, forward, {normal_volatility, common::VolatilityType::Normal},
        time_to_expiry, discount_factor
    );
}

} // namespace nexusq::engines
