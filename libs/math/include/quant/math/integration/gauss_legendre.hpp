
#pragma once

#include <cmath>
#include <limits>
#include <numeric>

#include "quant/core/errors/exceptions.hpp"
#include "quant/core/types/numeric.hpp"

namespace nexusq::math {

template <typename Function>
[[nodiscard]]
core::Real gauss_legendre(
    Function&& function,
    core::Real lower,
    core::Real upper,
    core::Size order = 16
) {
    if (!std::isfinite(lower) || !std::isfinite(upper)) {
        throw core::InvalidArgumentError(
            "Gauss-Legendre integration requires finite bounds"
        );
    }

    if (order == 0 || order > 256) {
        throw core::InvalidArgumentError(
            "Gauss-Legendre order must be between 1 and 256"
        );
    }

    if (lower == upper) {
        return 0.0;
    }

    const core::Real midpoint = std::midpoint(lower, upper);
    const core::Real half_length = (upper - lower) / 2.0;

    if (!std::isfinite(midpoint) || !std::isfinite(half_length)) {
        throw core::NumericalError(
            "Gauss-Legendre integration produced invalid transformed bounds"
        );
    }

    constexpr core::Real pi =
        3.141592653589793238462643383279502884;

    core::Real sum = 0.0;
    core::Real compensation = 0.0;

    const core::Size half_order = (order + 1) / 2;

    for (core::Size i = 0; i < half_order; ++i) {
        core::Real root = std::cos(
            pi * (static_cast<core::Real>(i) + 0.75) /
            (static_cast<core::Real>(order) + 0.5)
        );

        core::Real derivative = 0.0;
        bool converged = false;

        for (core::Size iteration = 0; iteration < 100; ++iteration) {
            core::Real p0 = 1.0;
            core::Real p1 = root;

            for (core::Size j = 2; j <= order; ++j) {
                const core::Real degree = static_cast<core::Real>(j);

                const core::Real p2 =
                    ((2.0 * degree - 1.0) * root * p1 -
                     (degree - 1.0) * p0) / degree;

                p0 = p1;
                p1 = p2;
            }

            const core::Real polynomial = order == 1 ? root : p1;
            const core::Real previous = order == 1 ? 1.0 : p0;

            derivative =
                static_cast<core::Real>(order) *
                (root * polynomial - previous) /
                (root * root - 1.0);

            const core::Real correction = polynomial / derivative;
            root -= correction;

            if (std::abs(correction) <=
                4.0 * std::numeric_limits<core::Real>::epsilon()) {
                converged = true;
                break;
            }
        }

        if (!converged || !std::isfinite(root) ||
            !std::isfinite(derivative)) {
            throw core::NumericalError(
                "Gauss-Legendre failed to compute a quadrature node"
            );
        }

        core::Real p0 = 1.0;
        core::Real p1 = root;

        for (core::Size j = 2; j <= order; ++j) {
            const core::Real degree = static_cast<core::Real>(j);

            const core::Real p2 =
                ((2.0 * degree - 1.0) * root * p1 -
                 (degree - 1.0) * p0) / degree;

            p0 = p1;
            p1 = p2;
        }

        const core::Real polynomial = order == 1 ? root : p1;
        const core::Real previous = order == 1 ? 1.0 : p0;

        derivative =
            static_cast<core::Real>(order) *
            (root * polynomial - previous) /
            (root * root - 1.0);

        const core::Real weight =
            2.0 / ((1.0 - root * root) * derivative * derivative);

        const core::Real left_value =
            static_cast<core::Real>(
                function(midpoint - half_length * root)
            );

        if (!std::isfinite(left_value) || !std::isfinite(weight)) {
            throw core::NumericalError(
                "Gauss-Legendre encountered a non-finite value"
            );
        }

        core::Real contribution;

        if (std::abs(root) <=
            4.0 * std::numeric_limits<core::Real>::epsilon()) {
            contribution = weight * left_value;
        } else {
            const core::Real right_value =
                static_cast<core::Real>(
                    function(midpoint + half_length * root)
                );

            if (!std::isfinite(right_value)) {
                throw core::NumericalError(
                    "Gauss-Legendre encountered a non-finite value"
                );
            }

            contribution = weight * (left_value + right_value);
        }

        const core::Real adjusted = contribution - compensation;
        const core::Real temporary = sum + adjusted;

        compensation = (temporary - sum) - adjusted;
        sum = temporary;
    }

    const core::Real result = half_length * sum;

    if (!std::isfinite(result)) {
        throw core::NumericalError(
            "Gauss-Legendre integration produced a non-finite result"
        );
    }

    return result;
}

} // namespace nexusq::math
