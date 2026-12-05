
#pragma once

#include <cmath>
#include <numeric>

#include "quant/core/errors/exceptions.hpp"
#include "quant/core/types/numeric.hpp"

namespace nexusq::math::detail {

template <typename Function>
[[nodiscard]]
core::Real adaptive_simpson_recursive(
    Function& function,
    core::Real lower,
    core::Real upper,
    core::Real f_lower,
    core::Real f_mid,
    core::Real f_upper,
    core::Real estimate,
    core::Real tolerance,
    core::Size max_depth
) {
    const core::Real midpoint = std::midpoint(lower, upper);
    const core::Real left_midpoint = std::midpoint(lower, midpoint);
    const core::Real right_midpoint = std::midpoint(midpoint, upper);

    if (left_midpoint == lower ||
        left_midpoint == midpoint ||
        right_midpoint == midpoint ||
        right_midpoint == upper) {
        throw core::NumericalError(
            "Adaptive Simpson reached floating-point resolution"
        );
    }

    const core::Real f_left =
        static_cast<core::Real>(function(left_midpoint));

    const core::Real f_right =
        static_cast<core::Real>(function(right_midpoint));

    if (!std::isfinite(f_left) || !std::isfinite(f_right)) {
        throw core::NumericalError(
            "Adaptive Simpson encountered a non-finite function value"
        );
    }

    const core::Real left_estimate =
        (midpoint - lower) / 6.0 *
        (f_lower + 4.0 * f_left + f_mid);

    const core::Real right_estimate =
        (upper - midpoint) / 6.0 *
        (f_mid + 4.0 * f_right + f_upper);

    const core::Real refined_estimate =
        left_estimate + right_estimate;

    const core::Real difference =
        refined_estimate - estimate;

    if (!std::isfinite(refined_estimate) ||
        !std::isfinite(difference)) {
        throw core::NumericalError(
            "Adaptive Simpson produced a non-finite estimate"
        );
    }

    if (std::abs(difference) <= 15.0 * tolerance) {
        return refined_estimate + difference / 15.0;
    }

    if (max_depth == 0) {
        throw core::NumericalError(
            "Adaptive Simpson failed to converge within maximum depth"
        );
    }

    const core::Real left_result = adaptive_simpson_recursive(
        function,
        lower,
        midpoint,
        f_lower,
        f_left,
        f_mid,
        left_estimate,
        tolerance / 2.0,
        max_depth - 1
    );

    const core::Real right_result = adaptive_simpson_recursive(
        function,
        midpoint,
        upper,
        f_mid,
        f_right,
        f_upper,
        right_estimate,
        tolerance / 2.0,
        max_depth - 1
    );

    return left_result + right_result;
}

} // namespace nexusq::math::detail

namespace nexusq::math {

template <typename Function>
[[nodiscard]]
core::Real adaptive_simpson(
    Function&& function,
    core::Real lower,
    core::Real upper,
    core::Real tolerance = 1e-10,
    core::Size max_depth = 20
) {
    if (!std::isfinite(lower) ||
        !std::isfinite(upper) ||
        !std::isfinite(tolerance) ||
        tolerance <= 0.0) {
        throw core::InvalidArgumentError(
            "Adaptive Simpson requires finite bounds and positive tolerance"
        );
    }

    if (lower == upper) {
        return 0.0;
    }

    const core::Real midpoint = std::midpoint(lower, upper);

    if (midpoint == lower || midpoint == upper) {
        throw core::NumericalError(
            "Adaptive Simpson cannot subdivide the interval"
        );
    }

    const core::Real f_lower =
        static_cast<core::Real>(function(lower));

    const core::Real f_mid =
        static_cast<core::Real>(function(midpoint));

    const core::Real f_upper =
        static_cast<core::Real>(function(upper));

    if (!std::isfinite(f_lower) ||
        !std::isfinite(f_mid) ||
        !std::isfinite(f_upper)) {
        throw core::NumericalError(
            "Adaptive Simpson encountered a non-finite function value"
        );
    }

    const core::Real estimate =
        (upper - lower) / 6.0 *
        (f_lower + 4.0 * f_mid + f_upper);

    if (!std::isfinite(estimate)) {
        throw core::NumericalError(
            "Adaptive Simpson produced a non-finite initial estimate"
        );
    }

    const core::Real result = detail::adaptive_simpson_recursive(
        function,
        lower,
        upper,
        f_lower,
        f_mid,
        f_upper,
        estimate,
        tolerance,
        max_depth
    );

    if (!std::isfinite(result)) {
        throw core::NumericalError(
            "Adaptive Simpson produced a non-finite result"
        );
    }

    return result;
}

} // namespace nexusq::math
