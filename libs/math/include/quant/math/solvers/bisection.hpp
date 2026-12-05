
#pragma once

#include <cmath>
#include <numeric>

#include "quant/core/errors/exceptions.hpp"
#include "quant/core/types/numeric.hpp"

namespace nexusq::math {

template <typename Function>
[[nodiscard]]
core::Real bisection(
    Function&& function,
    core::Real lower,
    core::Real upper,
    core::Real tolerance = 1e-12,
    core::Size max_iterations = 100
) {
    if (!std::isfinite(lower) || !std::isfinite(upper) || lower >= upper) {
        throw core::InvalidArgumentError(
            "Bisection requires finite bounds with lower < upper"
        );
    }

    if (!std::isfinite(tolerance) || tolerance <= 0.0 || max_iterations == 0) {
        throw core::InvalidArgumentError(
            "Bisection requires a positive tolerance and iteration limit"
        );
    }

    core::Real f_lower = static_cast<core::Real>(function(lower));
    core::Real f_upper = static_cast<core::Real>(function(upper));

    if (!std::isfinite(f_lower) || !std::isfinite(f_upper)) {
        throw core::NumericalError(
            "Bisection encountered a non-finite function value"
        );
    }

    if (f_lower == 0.0) {
        return lower;
    }

    if (f_upper == 0.0) {
        return upper;
    }

    if (std::signbit(f_lower) == std::signbit(f_upper)) {
        throw core::InvalidArgumentError(
            "Bisection requires a sign change over the interval"
        );
    }

    for (core::Size iteration = 0; iteration < max_iterations; ++iteration) {
        const core::Real midpoint = std::midpoint(lower, upper);

        if (midpoint == lower || midpoint == upper) {
            return midpoint;
        }

        const core::Real f_midpoint =
            static_cast<core::Real>(function(midpoint));

        if (!std::isfinite(f_midpoint)) {
            throw core::NumericalError(
                "Bisection encountered a non-finite function value"
            );
        }

        if (f_midpoint == 0.0) {
            return midpoint;
        }

        if (std::signbit(f_midpoint) == std::signbit(f_lower)) {
            lower = midpoint;
            f_lower = f_midpoint;
        } else {
            upper = midpoint;
            f_upper = f_midpoint;
        }

        if (upper - lower <= tolerance) {
            return std::midpoint(lower, upper);
        }
    }

    throw core::NumericalError(
        "Bisection failed to converge within the maximum number of iterations"
    );
}

} // namespace nexusq::math
