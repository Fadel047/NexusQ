#pragma once

#include <cmath>
#include <concepts>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::engines {

struct MonteCarloResult {
    core::Real price;
    core::Real standard_error;
    core::Size samples;
};

class MonteCarloStatistics {
public:
    void add(core::Real value) {
        if (!core::is_finite(value)) {
            throw core::NumericalError("Non-finite Monte Carlo observation");
        }
        // Welford's recurrence avoids subtracting nearly equal raw moments.
        const auto delta = value - mean_;
        mean_ += delta / static_cast<core::Real>(++samples_);
        m2_ += delta * (value - mean_);
    }

    [[nodiscard]]
    MonteCarloResult result() const {
        if (samples_ < 2) {
            throw core::InvalidArgumentError("Standard error requires at least two observations");
        }
        if (!core::is_finite(mean_) || !core::is_finite(m2_) || m2_ < 0.0) {
            throw core::NumericalError("Invalid Monte Carlo moments");
        }
        const auto n = static_cast<core::Real>(samples_);
        return {mean_, std::sqrt(m2_ / (n - 1.0) / n), samples_};
    }

private:
    core::Size samples_ = 0;
    core::Real mean_ = 0.0;
    core::Real m2_ = 0.0;
};

struct VarianceReduction {
    bool antithetic = false;
    core::Size control_pilot_samples = 0; // Zero disables the control variate.

    void validate() const {
        if (control_pilot_samples == 1) {
            throw core::InvalidArgumentError("Control variate fitting needs at least two pilot samples");
        }
    }
};

struct ControlledObservation {
    core::Real value;
    core::Real centered_control;

    [[nodiscard]]
    core::Real adjusted(core::Real beta) const {
        return std::fma(-beta, centered_control, value);
    }
};

// Fit on independent pilot observations so the production estimate stays unbiased.
template <typename Sampler>
[[nodiscard]]
core::Real fit_control_variate(Sampler&& sample, core::Size pilot_samples) {
    if (pilot_samples < 2) {
        throw core::InvalidArgumentError("Control variate fitting needs at least two pilot samples");
    }
    core::Real mean_x = 0.0;
    core::Real mean_y = 0.0;
    core::Real covariance = 0.0;
    core::Real variance = 0.0;
    for (core::Size i = 0; i < pilot_samples; ++i) {
        const auto [y, x] = sample();
        const auto dx = x - mean_x;
        const auto n = static_cast<core::Real>(i + 1);
        mean_x += dx / n;
        mean_y += (y - mean_y) / n;
        covariance += dx * (y - mean_y);
        variance += dx * (x - mean_x);
    }
    if (!core::is_finite(covariance) || !core::is_finite(variance) || variance < 0.0) {
        throw core::NumericalError("Invalid control variate moments");
    }
    const auto beta = variance == 0.0 ? 0.0 : covariance / variance;
    if (!core::is_finite(beta)) {
        throw core::NumericalError("Non-finite control variate coefficient");
    }
    return beta;
}

// Each sample must give one independent observation. The sampler owns the
// model and random stream and may return a scalar, a path or a vector of states.
template <typename Payoff, typename Sampler>
    requires requires(const Payoff& payoff, Sampler& sample) {
        { payoff(sample()) } -> std::convertible_to<core::Real>;
    }
[[nodiscard]]
MonteCarloResult monte_carlo_price(
    const Payoff& payoff,
    Sampler&& sample,
    core::Size samples,
    core::Real discount_factor
) {
    if (samples < 2) {
        throw core::InvalidArgumentError("Standard error requires at least two observations");
    }
    if (!core::is_finite(discount_factor) || discount_factor <= 0.0) {
        throw core::InvalidArgumentError("Discount factor must be finite and positive");
    }

    MonteCarloStatistics statistics;
    for (core::Size i = 0; i < samples; ++i) {
        statistics.add(discount_factor * static_cast<core::Real>(payoff(sample())));
    }
    return statistics.result();
}

} // namespace nexusq::engines
