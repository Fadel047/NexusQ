#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <string_view>

#include <quant/common/day_count/day_count.hpp>
#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/analytic/vanilla.hpp>
#include <quant/engines/monte_carlo/monte_carlo.hpp>
#include <quant/equity/instruments/european_option.hpp>
#include <quant/equity/models/detail/heston_step.hpp>
#include <quant/equity/models/heston.hpp>
#include <quant/equity/pricers/forward.hpp>
#include <quant/math/integration/adaptive_simpson.hpp>
#include <quant/math/random/distributions/normal_distribution.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::equity {

namespace detail {

struct HestonInputs {
    ForwardInputs carry;
    core::Real time;
    core::Real variance;
};

[[nodiscard]]
inline HestonInputs heston_inputs(
    const EuropeanOption& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const HestonModel& model,
    const Dividends& dividends
) {
    if (option.payoff.strike() < 0.0) {
        throw core::InvalidArgumentError("Heston strike must be non-negative");
    }
    const auto carry = forward_inputs(
        option.underlying, option.expiry, market, discount_curve_id, dividends
    );
    const auto time = common::year_fraction(
        market.reference_date(), option.expiry, common::DayCountConvention::Actual365Fixed
    );
    return {carry, time, model.expected_integrated_variance(time)};
}

// Log E[(S/F)^p]. The half contour and the damped wings share the same transform.
[[nodiscard]]
inline std::complex<core::Real> heston_log_moment(
    const HestonModel& model, core::Real time, std::complex<core::Real> p
) {
    const auto [v0, kappa, theta, xi, rho] = model;
    const auto q = p * (1.0 - p);
    const auto b = kappa - rho * xi * p;
    const auto d = std::sqrt(b * b + xi * xi * q);
    // Rationalize (b-d)/xi^2 and use the decaying exponential branch.
    const auto a = -q / (b + d);
    const auto dt = d * time;
    const auto h = std::abs(dt) < 1e-5
        ? 0.5 * time * (1.0 - dt / 2.0 + dt * dt / 6.0)
        : (1.0 - std::exp(-dt)) / (2.0 * d);
    const auto z = xi * xi * a * h;
    const auto log_ratio = std::abs(z) < 1e-5
        ? 1.0 - z / 2.0 + z * z / 3.0
        : std::log(1.0 + z) / z;
    const auto c = kappa * theta * a * (time - 2.0 * h * log_ratio);
    return c - v0 * q * h / (1.0 + z);
}

// Move past the payoff pole to integrate the OTM premium directly. Choose
// a small exponential bound on the premium inside the first moment pole.
struct HestonContour {
    core::Real shift = 0.5;
    core::Real log_moment = 0.0;
};

[[nodiscard]]
inline HestonContour heston_contour(
    const HestonModel& model, core::Real time, core::Real variance, core::Real log_ratio
) {
    HestonContour best;
    if (std::abs(log_ratio) < 3.0 * std::sqrt(variance)) {
        return best;
    }
    const auto xi = model.vol_of_variance;
    core::Real bound = 0.0;
    for (auto distance = 1.0; distance < 1e16; distance *= 1.5) {
        const auto p = 0.5 - std::copysign(distance, log_ratio);
        const auto b = (model.mean_reversion - model.correlation * xi * p) * time;
        const auto scale = xi * time;
        const auto d2 = b * b + scale * scale * p * (1.0 - p);
        // cos(w/2) + b sin(w/2)/w stays positive for w = sqrt(-d2)
        // below pi when b >= 0. For negative b restrict both terms.
        if (b < -1.0 || d2 < (b < 0.0 ? -1.0 : -9.0)) {
            break;
        }
        const auto moment = heston_log_moment(model, time, p).real();
        const auto candidate = moment + (p - 0.5) * log_ratio;
        if (!core::is_finite(candidate) || candidate >= bound) {
            break;
        }
        best = {p, moment};
        bound = candidate;
    }
    return best;
}

[[nodiscard]]
inline core::Real heston_integral(
    const HestonModel& model, core::Real time, core::Real variance, core::Real log_ratio,
    HestonContour contour
) {
    const auto central = contour.shift == 0.5;
    const auto transform = [&](core::Real u) {
        return std::exp(heston_log_moment(model, time, {contour.shift, u}) - contour.log_moment);
    };
    const auto integrand = [&](core::Real u) {
        const std::complex<core::Real> p{contour.shift, u};
        const auto reference = central ? std::exp(-0.5 * variance * (u * u + 0.25)) : 0.0;
        return std::real(std::polar(1.0, u * log_ratio) * (reference - transform(u)) / (p * (1.0 - p)));
    };
    core::Real sum = 0.0;
    core::Real lower = 0.0;
    const auto max_width = 4.0 / std::max(std::abs(log_ratio), 1e-6);
    const auto tolerance = central ? 1e-12 : 1e-13 / std::abs(contour.shift);
    for (core::Size panel = 0; panel < 4096; ++panel) {
        const auto upper = lower + std::min(1.0 + lower, max_width);
        sum += math::adaptive_simpson(integrand, lower, upper, tolerance);
        const auto envelope = std::abs(transform(upper))
                            + (central ? std::exp(-0.5 * variance * upper * upper) : 0.0);
        if (envelope / upper < tolerance) {
            if (!central && sum <= 16.0 * (panel + 1) * tolerance) {
                throw core::NumericalError("Unresolved damped Heston integral");
            }
            const auto scale = contour.log_moment + (contour.shift - 0.5) * log_ratio;
            return std::exp(scale) * sum / core::constants::pi;
        }
        lower = upper;
    }
    throw core::NumericalError("Heston Fourier integral failed to converge");
}

[[nodiscard]]
inline core::Real heston_vanilla_price(
    const common::VanillaPayoff& payoff,
    const HestonInputs& inputs,
    const HestonModel& model
) {
    const auto& [carry, time, variance] = inputs;
    const auto strike = payoff.strike();
    const auto discount = carry.discount_factor;
    const auto forward = carry.forward;
    if (variance == 0.0 || model.vol_of_variance == 0.0 || strike == 0.0) {
        return engines::black76_price(payoff, forward, std::sqrt(variance), 1.0, discount);
    }
    const auto log_ratio = std::log(forward) - std::log(strike);
    const auto contour = heston_contour(model, time, variance, log_ratio);
    const auto integral = heston_integral(model, time, variance, log_ratio, contour);
    const auto lower = discount * payoff(forward);
    const auto base = contour.shift == 0.5
        ? engines::black76_price(payoff, forward, std::sqrt(variance), 1.0, discount) : lower;
    const auto price = base + discount * std::sqrt(forward) * std::sqrt(strike) * integral;
    const auto upper = lower + discount * std::min(forward, strike);
    const auto tolerance = 1e-10 * discount * std::max(forward, strike);
    if (!core::is_finite(price) || price < lower - tolerance || price > upper + tolerance) {
        throw core::NumericalError("Heston price outside arbitrage bounds");
    }
    // Only remove integration roundoff at the payoff bounds.
    return std::clamp(price, lower, upper);
}

} // namespace detail

[[nodiscard]]
inline core::Real heston_price(
    const EuropeanOption& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const HestonModel& model,
    const Dividends& dividends = DividendYield{}
) {
    const auto inputs = detail::heston_inputs(option, market, discount_curve_id, model, dividends);
    return detail::heston_vanilla_price(option.payoff, inputs, model);
}

[[nodiscard]]
inline engines::MonteCarloResult heston_monte_carlo_price(
    const EuropeanOption& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const HestonModel& model,
    math::RandomNumberGenerator& generator,
    core::Size samples,
    core::Size time_steps,
    const Dividends& dividends = DividendYield{}
) {
    if (time_steps == 0 || samples < 2) {
        throw core::InvalidArgumentError("Heston simulation requires positive steps and two samples");
    }
    const auto [carry, time, variance] = detail::heston_inputs(
        option, market, discount_curve_id, model, dividends
    );
    if (variance == 0.0) {
        return {engines::black76_price(
            option.payoff, carry.forward, 0.0, time, carry.discount_factor
        ), 0.0, 0};
    }
    // Deterministic variance integrates exactly, even for a single large step.
    const auto deterministic = model.vol_of_variance == 0.0;
    const auto steps = deterministic ? core::Size{1} : time_steps;
    const auto initial = deterministic ? variance / time : model.initial_variance;
    const detail::HestonStep step{model, time / steps};
    math::NormalDistribution normal{generator};
    return engines::monte_carlo_price(option.payoff, [&] {
        detail::HestonState state{0.0, initial};
        for (core::Size i = 0; i < steps; ++i) {
            step.advance(state, 1.0, normal, i + 1 == steps);
        }
        const auto price = carry.forward * std::exp(state.log_relative_price);
        if (!core::is_finite(price) || price <= 0.0) {
            throw core::NumericalError("Invalid simulated Heston terminal price");
        }
        return price;
    }, samples, carry.discount_factor);
}

} // namespace nexusq::equity
