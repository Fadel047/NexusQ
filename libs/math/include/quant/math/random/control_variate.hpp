
#pragma once

#include <cmath>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::math {

class ControlVariate {
public:
    explicit ControlVariate(core::Real control_mean)
        : control_mean_(control_mean) {
        if (!std::isfinite(control_mean_)) {
            throw core::InvalidArgumentError(
                "ControlVariate: control mean must be finite"
            );
        }
    }

    [[nodiscard]]
    core::Real estimate(
        const std::vector<core::Real>& observations,
        const std::vector<core::Real>& controls
    ) const {
        if (observations.size() != controls.size() ||
            observations.empty()) {
            throw core::InvalidArgumentError(
                "ControlVariate: samples must have equal non-zero sizes"
            );
        }

        const core::Size count = observations.size();

        core::Real mean_x = 0.0;
        core::Real mean_y = 0.0;

        for (core::Size i = 0; i < count; ++i) {
            if (!std::isfinite(observations[i]) ||
                !std::isfinite(controls[i])) {
                throw core::InvalidArgumentError(
                    "ControlVariate: samples must be finite"
                );
            }

            mean_x += observations[i];
            mean_y += controls[i];
        }

        mean_x /= static_cast<core::Real>(count);
        mean_y /= static_cast<core::Real>(count);

        core::Real covariance = 0.0;
        core::Real variance_y = 0.0;

        for (core::Size i = 0; i < count; ++i) {
            const core::Real dx = observations[i] - mean_x;
            const core::Real dy = controls[i] - mean_y;

            covariance += dx * dy;
            variance_y += dy * dy;
        }

        if (variance_y == 0.0) {
            return mean_x;
        }

        const core::Real beta = covariance / variance_y;

        return mean_x - beta * (mean_y - control_mean_);
    }

private:
    core::Real control_mean_;
};

} // namespace nexusq::math
