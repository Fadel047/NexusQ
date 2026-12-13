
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

class BilinearInterpolation {
public:
    BilinearInterpolation(
        std::vector<core::Real> x,
        std::vector<core::Real> y,
        std::vector<std::vector<core::Real>> z,
        ExtrapolationPolicy extrapolation = ExtrapolationPolicy::None
    )
        : x_(std::move(x)),
          y_(std::move(y)),
          z_(std::move(z)),
          extrapolation_(extrapolation) {
        if (x_.size() < 2 || y_.size() < 2 ||
            z_.size() != y_.size()) {
            throw core::InvalidArgumentError(
                "BilinearInterpolation requires at least two points per dimension"
            );
        }

        if (extrapolation_ != ExtrapolationPolicy::None &&
            extrapolation_ != ExtrapolationPolicy::Flat &&
            extrapolation_ != ExtrapolationPolicy::Linear) {
            throw core::InvalidArgumentError(
                "Invalid bilinear extrapolation policy"
            );
        }

        for (core::Size i = 0; i < x_.size(); ++i) {
            if (!std::isfinite(x_[i]) ||
                (i > 0 && x_[i] <= x_[i - 1])) {
                throw core::InvalidArgumentError(
                    "X coordinates must be finite and strictly increasing"
                );
            }
        }

        for (core::Size j = 0; j < y_.size(); ++j) {
            if (!std::isfinite(y_[j]) ||
                (j > 0 && y_[j] <= y_[j - 1])) {
                throw core::InvalidArgumentError(
                    "Y coordinates must be finite and strictly increasing"
                );
            }

            if (z_[j].size() != x_.size()) {
                throw core::InvalidArgumentError(
                    "BilinearInterpolation requires a rectangular data grid"
                );
            }

            for (const core::Real value : z_[j]) {
                if (!std::isfinite(value)) {
                    throw core::InvalidArgumentError(
                        "Interpolation values must be finite"
                    );
                }
            }
        }
    }

    [[nodiscard]]
    core::Real operator()(
        core::Real x_value,
        core::Real y_value
    ) const {
        if (!std::isfinite(x_value) || !std::isfinite(y_value)) {
            throw core::InvalidArgumentError(
                "Interpolation arguments must be finite"
            );
        }

        const bool outside =
            x_value < x_.front() || x_value > x_.back() ||
            y_value < y_.front() || y_value > y_.back();

        if (outside && extrapolation_ == ExtrapolationPolicy::None) {
            throw core::InvalidArgumentError(
                "Interpolation arguments are outside the data range"
            );
        }

        if (extrapolation_ == ExtrapolationPolicy::Flat) {
            x_value = std::clamp(x_value, x_.front(), x_.back());
            y_value = std::clamp(y_value, y_.front(), y_.back());
        }

        const core::Size i = find_interval(x_, x_value);
        const core::Size j = find_interval(y_, y_value);

        const auto tx = detail::interpolation_weight(x_value, x_[i], x_[i + 1]);
        const auto ty = detail::interpolation_weight(y_value, y_[j], y_[j + 1]);
        const auto row_value = [&](core::Size row) {
            return detail::checked_interpolation(
                std::lerp(z_[row][i], z_[row][i + 1], tx)
            );
        };

        if (ty == 0.0) {
            return row_value(j);
        }
        if (ty == 1.0) {
            return row_value(j + 1);
        }

        return detail::checked_interpolation(
            std::lerp(row_value(j), row_value(j + 1), ty)
        );
    }

    [[nodiscard]]
    const std::vector<core::Real>& x_coordinates() const noexcept {
        return x_;
    }

    [[nodiscard]]
    core::Size x_size() const noexcept {
        return x_.size();
    }

    [[nodiscard]]
    core::Size y_size() const noexcept {
        return y_.size();
    }

private:
    [[nodiscard]]
    static core::Size find_interval(
        const std::vector<core::Real>& coordinates,
        core::Real value
    ) {
        if (value <= coordinates.front()) {
            return 0;
        }

        if (value >= coordinates.back()) {
            return coordinates.size() - 2;
        }

        const auto upper = std::upper_bound(
            coordinates.begin(),
            coordinates.end(),
            value
        );

        return static_cast<core::Size>(
            upper - coordinates.begin() - 1
        );
    }

    std::vector<core::Real> x_;
    std::vector<core::Real> y_;
    std::vector<std::vector<core::Real>> z_;
    ExtrapolationPolicy extrapolation_;
};

} // namespace nexusq::math
