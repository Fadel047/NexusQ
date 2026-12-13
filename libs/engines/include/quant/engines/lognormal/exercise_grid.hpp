#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::engines {

// Discounted intrinsic value as a function of the risky asset divided by its forward.
struct DiscountedExercise {
    core::Real slope;
    core::Real intercept;

    [[nodiscard]]
    core::Real operator()(core::Real relative_price) const {
        const auto value = slope * relative_price + intercept;
        if (!core::is_finite(value)) {
            throw core::NumericalError("Non-finite exercise value");
        }
        return std::max(value, 0.0);
    }
};

struct LognormalExerciseGrid {
    core::Real total_deviation;
    // Equal variance steps, including the valuation and maturity nodes.
    std::vector<std::optional<DiscountedExercise>> exercise;

    void validate() const {
        if (!core::is_finite(total_deviation) || total_deviation < 0.0 ||
            exercise.empty() || !exercise.back() ||
            (exercise.size() == 1 && total_deviation > 0.0)) {
            throw core::InvalidArgumentError("Invalid lognormal exercise grid");
        }
        for (const auto& payoff : exercise) {
            if (payoff && (!core::is_finite(payoff->slope) || !core::is_finite(payoff->intercept))) {
                throw core::InvalidArgumentError("Non-finite exercise coefficients");
            }
        }
    }

    [[nodiscard]]
    core::Real deterministic_price() const {
        core::Real best = 0.0;
        for (const auto& payoff : exercise) {
            if (payoff) {
                best = std::max(best, (*payoff)(1.0));
            }
        }
        return best;
    }
};

namespace detail {

[[nodiscard]]
inline core::Real relative_price(core::Real log_price) {
    const auto price = std::exp(log_price);
    if (!core::is_finite(price) || price == 0.0) {
        throw core::NumericalError("Lognormal grid exceeds representable range");
    }
    return price;
}

} // namespace detail

} // namespace nexusq::engines
