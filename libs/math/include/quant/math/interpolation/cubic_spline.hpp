
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/interpolation/detail/interpolation_arithmetic.hpp>
#include <quant/math/interpolation/interpolation_policy.hpp>

namespace nexusq::math {

class CubicSpline {
public:
    CubicSpline(
        std::vector<core::Real> x,
        std::vector<core::Real> y,
        ExtrapolationPolicy extrapolation = ExtrapolationPolicy::None
    )
        : x_(std::move(x)),
          y_(std::move(y)),
          extrapolation_(extrapolation) {
        if (x_.size() != y_.size() || x_.size() < 2) {
            throw core::InvalidArgumentError(
                "CubicSpline requires at least two matching data points"
            );
        }

        if (extrapolation_ != ExtrapolationPolicy::None &&
            extrapolation_ != ExtrapolationPolicy::Flat &&
            extrapolation_ != ExtrapolationPolicy::Linear) {
            throw core::InvalidArgumentError(
                "Invalid spline extrapolation policy"
            );
        }

        const core::Size n = x_.size();
        core::Real max_y = 0.0;

        for (core::Size i = 0; i < n; ++i) {
            if (!std::isfinite(x_[i]) || !std::isfinite(y_[i])) {
                throw core::InvalidArgumentError(
                    "Spline data must be finite"
                );
            }

            if (i > 0 && x_[i] <= x_[i - 1]) {
                throw core::InvalidArgumentError(
                    "Spline abscissas must be strictly increasing"
                );
            }
            max_y = std::max(max_y, std::abs(y_[i]));
        }

        x_scale_ = detail::normalize_cubic_data(
            x_, std::max(std::abs(x_.front()), std::abs(x_.back()))
        );
        y_scale_ = detail::normalize_cubic_data(y_, max_y);
        second_derivatives_.assign(n, 0.0);

        if (n == 2) {
            return;
        }

        std::vector<core::Real> diagonal(n - 2);
        std::vector<core::Real> upper(n - 2);
        std::vector<core::Real> rhs(n - 2);

        for (core::Size i = 1; i < n - 1; ++i) {
            const core::Real h_left = x_[i] - x_[i - 1];
            const core::Real h_right = x_[i + 1] - x_[i];

            diagonal[i - 1] = 2.0 * (h_left + h_right);

            if (i < n - 2) {
                upper[i - 1] = h_right;
            }

            rhs[i - 1] = 6.0 * (
                (y_[i + 1] - y_[i]) / h_right -
                (y_[i] - y_[i - 1]) / h_left
            );
        }

        for (core::Size i = 1; i < n - 2; ++i) {
            const core::Real factor =
                (x_[i + 1] - x_[i]) / diagonal[i - 1];

            diagonal[i] -= factor * upper[i - 1];
            rhs[i] -= factor * rhs[i - 1];
        }

        second_derivatives_[n - 2] = detail::checked_interpolation(
            rhs[n - 3] / diagonal[n - 3]
        );

        for (core::Index i = static_cast<core::Index>(n) - 4;
             i >= 0;
             --i) {
            const core::Size j = static_cast<core::Size>(i);

            second_derivatives_[j + 1] = detail::checked_interpolation(
                (rhs[j] - upper[j] * second_derivatives_[j + 2]) /
                diagonal[j]
            );
        }
    }

    [[nodiscard]]
    core::Real operator()(core::Real value) const {
        if (!std::isfinite(value)) {
            throw core::InvalidArgumentError(
                "Spline argument must be finite"
            );
        }

        return detail::checked_interpolation(evaluate(value) * y_scale_);
    }

    [[nodiscard]]
    core::Size size() const noexcept {
        return x_.size();
    }

private:
    [[nodiscard]]
    core::Real evaluate(core::Real value) const {
        // Scaling a tiny out-of-range query can round it onto a zero endpoint.
        if (value < x_.front() * x_scale_) {
            return extrapolate(value / x_scale_, false);
        }

        if (value > x_.back() * x_scale_) {
            return extrapolate(value / x_scale_, true);
        }

        value /= x_scale_;
        if (value == x_.back()) {
            return y_.back();
        }

        const auto upper = std::upper_bound(
            x_.begin(),
            x_.end(),
            value
        );

        const core::Size i =
            static_cast<core::Size>(upper - x_.begin() - 1);

        if (value == x_[i]) {
            return y_[i];
        }

        const core::Real h = x_[i + 1] - x_[i];
        const core::Real a = (x_[i + 1] - value) / h;
        const core::Real b = (value - x_[i]) / h;

        return a * y_[i] +
               b * y_[i + 1] +
               ((a * a * a - a) * second_derivatives_[i] +
                (b * b * b - b) * second_derivatives_[i + 1]) *
               h * h / 6.0;
    }

    [[nodiscard]]
    core::Real endpoint_derivative(bool right) const noexcept {
        const core::Size n = x_.size();
        const core::Size i = right ? n - 2 : 0;
        const core::Real h = x_[i + 1] - x_[i];
        const core::Real secant = (y_[i + 1] - y_[i]) / h;

        if (right) {
            return secant +
                   h * (second_derivatives_[i] +
                        2.0 * second_derivatives_[i + 1]) / 6.0;
        }

        return secant -
               h * (2.0 * second_derivatives_[i] +
                    second_derivatives_[i + 1]) / 6.0;
    }

    [[nodiscard]]
    core::Real extrapolate(core::Real value, bool right) const {
        if (extrapolation_ == ExtrapolationPolicy::None) {
            throw core::InvalidArgumentError(
                "Spline argument is outside the data range"
            );
        }

        const core::Real endpoint = right ? x_.back() : x_.front();
        const core::Real endpoint_value = right ? y_.back() : y_.front();

        if (extrapolation_ == ExtrapolationPolicy::Flat) {
            return endpoint_value;
        }

        return endpoint_value + endpoint_derivative(right) * (value - endpoint);
    }

    std::vector<core::Real> x_;
    std::vector<core::Real> y_;
    std::vector<core::Real> second_derivatives_;
    ExtrapolationPolicy extrapolation_;
    core::Real x_scale_;
    core::Real y_scale_;
};

} // namespace nexusq::math
