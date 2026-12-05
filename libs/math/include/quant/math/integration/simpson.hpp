
#pragma once

#include <cmath>

#include "quant/core/errors/exceptions.hpp"
#include "quant/core/types/numeric.hpp"

namespace nexusq::math {

template <typename Function>
[[nodiscard]]
core::Real simpson(
    Function&& function,
    core::Real lower,
    core::Real upper,
    core::Size intervals = 1000
) {
    if (!std::isfinite(lower) || !std::isfinite(upper)) {
        throw core::InvalidArgumentError(
            "Simpson integration requires finite bounds"
        );
    }

    if (intervals < 2 || intervals % 2 != 0) {
        throw core::InvalidArgumentError(
            "Simpson integration requires a positive even number of intervals"
        );
    }

    if (lower == upper) {
        return 0.0;
    }

    const core::Real step =
        (upper - lower) / static_cast<core::Real>(intervals);

    if (!std::isfinite(step)) {
        throw core::NumericalError(
            "Simpson integration produced an invalid step size"
        );
    }

    const core::Real first =
        static_cast<core::Real>(function(lower));

    const core::Real last =
        static_cast<core::Real>(function(upper));

    if (!std::isfinite(first) || !std::isfinite(last)) {
        throw core::NumericalError(
            "Simpson integration encountered a non-finite function value"
        );
    }

    core::Real sum = first + last;
    core::Real compensation = 0.0;

    for (core::Size i = 1; i < intervals; ++i) {
        const core::Real x =
            lower + static_cast<core::Real>(i) * step;

        const core::Real value =
            static_cast<core::Real>(function(x));

        if (!std::isfinite(value)) {
            throw core::NumericalError(
                "Simpson integration encountered a non-finite function value"
            );
        }

        const core::Real weighted_value =
            (i % 2 == 0 ? 2.0 : 4.0) * value;

        const core::Real adjusted =
            weighted_value - compensation;

        const core::Real temporary = sum + adjusted;

        compensation = (temporary - sum) - adjusted;
        sum = temporary;
    }

    const core::Real result = (step / 3.0) * sum;

    if (!std::isfinite(result)) {
        throw core::NumericalError(
            "Simpson integration produced a non-finite result"
        );
    }

    return result;
}

} // namespace nexusq::math
