
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "quant/core/errors/exceptions.hpp"
#include "quant/core/types/numeric.hpp"
#include "quant/math/interpolation/interpolation_policy.hpp"

namespace nexusq::math {

class PchipInterpolation {
public:
    PchipInterpolation(
        std::vector<core::Real> x,
        std::vector<core::Real> y,
        ExtrapolationPolicy extrapolation = ExtrapolationPolicy::None)
        
        : x_(std::move(x)),
          y_(std::move(y)),
          extrapolation_(extrapolation) {
        if (x_.size() != y_.size() || x_.size() < 2) {
            throw core::InvalidArgumentError(
                "Pchip requires at least two matching data points"
            );
        }

        if (extrapolation_ != ExtrapolationPolicy::None &&
            extrapolation_ != ExtrapolationPolicy::Flat &&
            extrapolation_ != ExtrapolationPolicy::Linear) {
            throw core::InvalidArgumentError(
                "Invalid extrapolation policy"
            );
        }

        for (core::Size i = 0; i < x_.size(); ++i) {
            if (!std::isfinite(x_[i]) || !std::isfinite(y_[i])) {
                throw core::InvalidArgumentError(
                    "PCHIP data must be finite"
                );
            }

            if (i > 0 && x_[i] <= x_[i - 1]) {
                throw core::InvalidArgumentError(
                    "PCHIP abscissas must be strictly increasing"
                );
            }
        }

        calculate_slopes();
    }

    [[nodiscard]]
    core::Real operator()(core::Real value) const {
        if (!std::isfinite(value)) {
            throw core::InvalidArgumentError(
                "Interpolation argument must be finite"
            );
        }

        if (value < x_.front()) {
            return extrapolate(value, false);
        }

        if (value > x_.back()) {
            return extrapolate(value, true);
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
    static core::Real endpoint_slope(
        core::Real h0,
        core::Real h1,
        core::Real delta0,
        core::Real delta1
    ) {
        core::Real slope =
            ((2.0 * h0 + h1) * delta0 - h0 * delta1) /
            (h0 + h1);

        if ((slope > 0.0 && delta0 <= 0.0) ||
            (slope < 0.0 && delta0 >= 0.0)) {
            return 0.0;
        }

        if ((delta0 > 0.0 && delta1 < 0.0) ||
            (delta0 < 0.0 && delta1 > 0.0)) {
            if (std::abs(slope) > 3.0 * std::abs(delta0)) {
                slope = 3.0 * delta0;
            }
        }

        return slope;
    }

    void calculate_slopes() {
        const core::Size n = x_.size();

        std::vector<core::Real> h(n - 1);
        std::vector<core::Real> delta(n - 1);

        slopes_.resize(n);

        for (core::Size i = 0; i < n - 1; ++i) {
            h[i] = x_[i + 1] - x_[i];
            delta[i] = (y_[i + 1] - y_[i]) / h[i];
        }

        if (n == 2) {
            slopes_[0] = delta[0];
            slopes_[1] = delta[0];
            return;
        }

        slopes_[0] = endpoint_slope(
            h[0], h[1], delta[0], delta[1]
        );

        slopes_[n - 1] = endpoint_slope(
            h[n - 2],
            h[n - 3],
            delta[n - 2],
            delta[n - 3]
        );

        for (core::Size i = 1; i < n - 1; ++i) {
            const core::Real previous = delta[i - 1];
            const core::Real next = delta[i];

            if ((previous > 0.0 && next > 0.0) ||
                (previous < 0.0 && next < 0.0)) {
                const core::Real w1 = 2.0 * h[i] + h[i - 1];
                const core::Real w2 = h[i] + 2.0 * h[i - 1];

                slopes_[i] = (w1 + w2) /
                    (w1 / previous + w2 / next);
            } else {
                slopes_[i] = 0.0;
            }
        }
    }

    [[nodiscard]]
    core::Real interpolate_segment(
        core::Real value,
        core::Size i
    ) const {
        const core::Real h = x_[i + 1] - x_[i];
        const core::Real t = (value - x_[i]) / h;

        const core::Real t2 = t * t;
        const core::Real t3 = t2 * t;

        const core::Real h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        const core::Real h10 = t3 - 2.0 * t2 + t;
        const core::Real h01 = -2.0 * t3 + 3.0 * t2;
        const core::Real h11 = t3 - t2;

        return h00 * y_[i]
             + h10 * h * slopes_[i]
             + h01 * y_[i + 1]
             + h11 * h * slopes_[i + 1];
    }

    [[nodiscard]]
    core::Real extrapolate(
        core::Real value,
        bool right
    ) const {
        switch (extrapolation_) {
            case ExtrapolationPolicy::None:
                throw core::InvalidArgumentError(
                    "Interpolation argument is outside the data range"
                );

            case ExtrapolationPolicy::Flat:
                return right ? y_.back() : y_.front();

            case ExtrapolationPolicy::Linear: {
                const core::Size i = right ? x_.size() - 1 : 0;
                const core::Real result =
                    y_[i] + slopes_[i] * (value - x_[i]);

                if (!std::isfinite(result)) {
                    throw core::NumericalError(
                        "PCHIP extrapolation produced a non-finite result"
                    );
                }

                return result;
            }
        }

        throw core::InvalidArgumentError(
            "Invalid extrapolation policy"
        );
    }

    std::vector<core::Real> x_;
    std::vector<core::Real> y_;
    std::vector<core::Real> slopes_;
    ExtrapolationPolicy extrapolation_;
};

} // namespace nexusq::math
