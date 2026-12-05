
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "quant/core/errors/exceptions.hpp"
#include "quant/core/types/numeric.hpp"
#include "quant/math/interpolation/interpolation_policy.hpp"

namespace nexusq::math {

class LogLinearInterpolation {
public:
    LogLinearInterpolation(
        std::vector<core::Real> x,
        std::vector<core::Real> y,
        ExtrapolationPolicy extrapolation = ExtrapolationPolicy::None
    )
        : x_(std::move(x)),
          y_(std::move(y)),
          extrapolation_(extrapolation) {
        if (x_.size() != y_.size() || x_.size() < 2) {
            throw core::InvalidArgumentError(
                "LogLinearInterpolation requires at least two matching data points"
            );
        }

        if (extrapolation_ != ExtrapolationPolicy::None &&
            extrapolation_ != ExtrapolationPolicy::Flat &&
            extrapolation_ != ExtrapolationPolicy::Linear) {
            throw core::InvalidArgumentError(
                "Invalid extrapolation policy"
            );
        }

        log_y_.reserve(y_.size());

        for (core::Size i = 0; i < x_.size(); ++i) {
            if (!std::isfinite(x_[i]) || !std::isfinite(y_[i]) ||
                y_[i] <= 0.0) {
                throw core::InvalidArgumentError(
                    "Log-linear interpolation requires finite abscissas and positive finite ordinates"
                );
            }

            if (i > 0 && x_[i] <= x_[i - 1]) {
                throw core::InvalidArgumentError(
                    "Interpolation abscissas must be strictly increasing"
                );
            }

            log_y_.push_back(std::log(y_[i]));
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
            return extrapolate(value, 0);
        }

        if (value > x_.back()) {
            return extrapolate(value, x_.size() - 2);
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

        return interpolate_segment(value, i);
    }

    [[nodiscard]]
    core::Size size() const noexcept {
        return x_.size();
    }

private:
    [[nodiscard]]
    core::Real interpolate_segment(
        core::Real value,
        core::Size i
    ) const {
        const core::Real weight =
            (value - x_[i]) / (x_[i + 1] - x_[i]);

        const core::Real log_value =
            log_y_[i] + weight * (log_y_[i + 1] - log_y_[i]);

        return checked_exp(log_value);
    }

    [[nodiscard]]
    core::Real extrapolate(
        core::Real value,
        core::Size i
    ) const {
        switch (extrapolation_) {
            case ExtrapolationPolicy::None:
                throw core::InvalidArgumentError(
                    "Interpolation argument is outside the data range"
                );

            case ExtrapolationPolicy::Flat:
                return value < x_.front() ? y_.front() : y_.back();

            case ExtrapolationPolicy::Linear:
                return interpolate_segment(value, i);
        }

        throw core::InvalidArgumentError(
            "Invalid extrapolation policy"
        );
    }

    [[nodiscard]]
    static core::Real checked_exp(core::Real value) {
        const core::Real result = std::exp(value);

        if (!std::isfinite(result) || result <= 0.0) {
            throw core::NumericalError(
                "Log-linear interpolation produced a non-finite or non-positive result"
            );
        }

        return result;
    }

    std::vector<core::Real> x_;
    std::vector<core::Real> y_;
    std::vector<core::Real> log_y_;
    ExtrapolationPolicy extrapolation_;
};
} // namespace nexusq::math
