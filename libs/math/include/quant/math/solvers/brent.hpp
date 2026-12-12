
#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::math {

template <typename Function>
[[nodiscard]]
core::Real brent(
    Function&& function,
    core::Real lower,
    core::Real upper,
    core::Real tolerance = 1e-12,
    core::Size max_iterations = 100
) {
    if (!std::isfinite(lower) ||
        !std::isfinite(upper) ||
        lower >= upper) {
        throw core::InvalidArgumentError(
            "Brent requires finite bounds with lower < upper"
        );
    }

    if (!std::isfinite(tolerance) ||
        tolerance <= 0.0 ||
        max_iterations == 0) {
        throw core::InvalidArgumentError(
            "Brent requires a positive tolerance and iteration limit"
        );
    }

    core::Real a = lower;
    core::Real b = upper;

    core::Real fa = static_cast<core::Real>(function(a));
    core::Real fb = static_cast<core::Real>(function(b));

    if (!std::isfinite(fa) || !std::isfinite(fb)) {
        throw core::NumericalError(
            "Brent encountered a non-finite function value"
        );
    }

    if (fa == 0.0) {
        return a;
    }

    if (fb == 0.0) {
        return b;
    }

    if (std::signbit(fa) == std::signbit(fb)) {
        throw core::InvalidArgumentError(
            "Brent requires a sign change over the interval"
        );
    }

    if (std::abs(fa) < std::abs(fb)) {
        std::swap(a, b);
        std::swap(fa, fb);
    }

    core::Real c = a;
    core::Real fc = fa;
    core::Real d = c;

    bool used_bisection = true;

    for (core::Size iteration = 0;
         iteration < max_iterations;
         ++iteration) {

        if (std::abs(b - a) <= tolerance) {
            return b;
        }

        core::Real s;

        if (fa != fc && fb != fc) {
            s =
                a * fb * fc / ((fa - fb) * (fa - fc)) +
                b * fa * fc / ((fb - fa) * (fb - fc)) +
                c * fa * fb / ((fc - fa) * (fc - fb));
        } else {
            s = b - fb * (b - a) / (fb - fa);
        }

        const core::Real interpolation_bound =
            std::midpoint(a, std::midpoint(a, b));

        const core::Real minimum_bound =
            std::min(interpolation_bound, b);

        const core::Real maximum_bound =
            std::max(interpolation_bound, b);

        const bool outside_interval =
            !std::isfinite(s) ||
            s <= minimum_bound ||
            s >= maximum_bound;

        const bool insufficient_progress =
            (used_bisection &&
             std::abs(s - b) >= std::abs(b - c) / 2.0) ||
            (!used_bisection &&
             std::abs(s - b) >= std::abs(c - d) / 2.0);

        const bool interval_too_small =
            (used_bisection &&
             std::abs(b - c) < tolerance) ||
            (!used_bisection &&
             std::abs(c - d) < tolerance);

        if (outside_interval ||
            insufficient_progress ||
            interval_too_small) {
            s = std::midpoint(a, b);
            used_bisection = true;
        } else {
            used_bisection = false;
        }

        const core::Real fs =
            static_cast<core::Real>(function(s));

        if (!std::isfinite(fs)) {
            throw core::NumericalError(
                "Brent encountered a non-finite function value"
            );
        }

        if (fs == 0.0) {
            return s;
        }

        d = c;
        c = b;
        fc = fb;

        if (std::signbit(fa) != std::signbit(fs)) {
            b = s;
            fb = fs;
        } else {
            a = s;
            fa = fs;
        }

        if (std::abs(fa) < std::abs(fb)) {
            std::swap(a, b);
            std::swap(fa, fb);
        }
    }

    throw core::NumericalError(
        "Brent failed to converge within the maximum number of iterations"
    );
}

} // namespace nexusq::math
