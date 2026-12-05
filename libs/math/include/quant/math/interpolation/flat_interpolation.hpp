
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "quant/core/errors/exceptions.hpp"
#include "quant/core/types/numeric.hpp"
#include "quant/math/interpolation/interpolation_policy.hpp"

namespace nexusq::math {

class FlatInterpolation {
public:
    FlatInterpolation(
        std::vector<core::Real> x,
        std::vector<core::Real> y,
        FlatInterpolationMethod method = FlatInterpolationMethod::Left,
        ExtrapolationPolicy extrapolation = ExtrapolationPolicy::None
    )
        : x_(std::move(x)),
          y_(std::move(y)),
          method_(method),
          extrapolation_(extrapolation) {
        if (x_.size() != y_.size() || x_.size() < 2) {
            throw core::InvalidArgumentError(
                "FlatInterpolation requires at least two matching data points"
            );
        }

        if (method_ != FlatInterpolationMethod::Left &&
            method_ != FlatInterpolationMethod::Right) {
            throw core::InvalidArgumentError(
                "Invalid flat interpolation method"
            );
        }

        if (extrapolation_ != ExtrapolationPolicy::None &&
            extrapolation_ != ExtrapolationPolicy::Flat) {
            throw core::InvalidArgumentError(
                "FlatInterpolation supports only None or Flat extrapolation"
            );
        }

        for (core::Size i = 0; i < x_.size(); ++i) {
            if (!std::isfinite(x_[i]) || !std::isfinite(y_[i])) {
                throw core::InvalidArgumentError(
                    "Interpolation data must be finite"
                );
            }

            if (i > 0 && x_[i] <= x_[i - 1]) {
                throw core::InvalidArgumentError(
                    "Interpolation abscissas must be strictly increasing"
                );
            }
        }
    }

    [[nodiscard]]
    core::Real operator()(core::Real value) const {
        if (!std::isfinite(value)) {
            throw core::InvalidArgumentError(
                "Interpolation argument must be finite"
            );
        }

        if (value < x_.front()) {
            return extrapolate(y_.front());
        }

        if (value > x_.back()) {
            return extrapolate(y_.back());
        }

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

        return method_ == FlatInterpolationMethod::Left
            ? y_[i]
            : y_[i + 1];
    }

    [[nodiscard]]
    core::Size size() const noexcept {
        return x_.size();
    }

private:
    [[nodiscard]]
    core::Real extrapolate(core::Real endpoint_value) const {
        if (extrapolation_ == ExtrapolationPolicy::None) {
            throw core::InvalidArgumentError(
                "Interpolation argument is outside the data range"
            );
        }

        return endpoint_value;
    }

    std::vector<core::Real> x_;
    std::vector<core::Real> y_;
    FlatInterpolationMethod method_;
    ExtrapolationPolicy extrapolation_;
};

} // namespace nexusq::math
