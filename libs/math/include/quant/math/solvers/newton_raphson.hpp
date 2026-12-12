
#pragma once

#include <cmath>
#include <limits>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::math {

template <typename Function, typename Derivative>
[[nodiscard]]
core::Real newton_raphson(
    Function&& function,
    Derivative&& derivative,
    core::Real initial_guess,
    core::Real tolerance = 1e-12,
    core::Size max_iterations = 100
) {
    if (!std::isfinite(initial_guess) ||
        !std::isfinite(tolerance) ||
        tolerance <= 0.0 ||
        max_iterations == 0) {
        throw core::InvalidArgumentError(
            "Invalid Newton-Raphson parameters"
        );
    }

    core::Real x = initial_guess;

    for (core::Size iteration = 0; iteration < max_iterations; ++iteration) {
        const core::Real fx =
            static_cast<core::Real>(function(x));

        if (!std::isfinite(fx)) {
            throw core::NumericalError(
                "Newton-Raphson encountered a non-finite function value"
            );
        }

        if (std::abs(fx) <= tolerance) {
            return x;
        }

        const core::Real dfx =
            static_cast<core::Real>(derivative(x));

        if (!std::isfinite(dfx) ||
            std::abs(dfx) <= std::numeric_limits<core::Real>::epsilon()) {
            throw core::NumericalError(
                "Newton-Raphson encountered an invalid or near-zero derivative"
            );
        }

        const core::Real next_x = x - fx / dfx;

        if (!std::isfinite(next_x)) {
            throw core::NumericalError(
                "Newton-Raphson produced a non-finite iterate"
            );
        }

        if (std::abs(next_x - x) <= tolerance) {
            const core::Real next_fx =
                static_cast<core::Real>(function(next_x));

            if (!std::isfinite(next_fx)) {
                throw core::NumericalError(
                    "Newton-Raphson encountered a non-finite function value"
                );
            }

            if (std::abs(next_fx) <= tolerance) {
                return next_x;
            }
        }

        x = next_x;
    }

    throw core::NumericalError(
        "Newton-Raphson failed to converge within the maximum number of iterations"
    );
}

} // namespace nexusq::math
