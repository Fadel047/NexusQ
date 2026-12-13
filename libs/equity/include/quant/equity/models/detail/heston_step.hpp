#pragma once

#include <algorithm>
#include <cmath>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/equity/models/heston.hpp>
#include <quant/math/random/distributions/normal_distribution.hpp>

namespace nexusq::equity::detail {

struct HestonState {
    core::Real log_relative_price;
    core::Real variance;
};

// Full truncation Euler keeps the raw variance for the next drift update.
class HestonStep {
public:
    HestonStep(const HestonModel& model, core::Real dt)
        : model_(model), dt_(dt),
          orthogonal_(std::sqrt(1.0 - model.correlation * model.correlation)),
          decay_(model.vol_of_variance == 0.0 ? std::exp(-model.mean_reversion * dt) : 0.0) {}

    [[nodiscard]]
    core::Real deterministic_variance(core::Real variance) const {
        return std::lerp(model_.long_run_variance, variance, decay_);
    }

    [[nodiscard]]
    core::Real next_variance(
        core::Real variance, core::Real positive, core::Real deviation,
        core::Real spot_shock, core::Real independent_shock
    ) const {
        if (model_.vol_of_variance == 0.0) {
            return deterministic_variance(variance);
        }
        const auto next = variance + model_.mean_reversion * (model_.long_run_variance - positive) * dt_
                        + model_.vol_of_variance * deviation
                        * (model_.correlation * spot_shock + orthogonal_ * independent_shock);
        if (!core::is_finite(next)) {
            throw core::NumericalError("Non-finite simulated Heston variance");
        }
        return next;
    }

    void advance(
        HestonState& state,
        core::Real leverage,
        math::NormalDistribution& normal,
        bool terminal = false
    ) const {
        const auto positive = std::max(state.variance, 0.0);
        const auto deviation = std::sqrt(positive * dt_);
        const auto scaled = leverage * deviation;
        const auto z = normal.sample();
        state.log_relative_price += scaled * (z - 0.5 * scaled);
        if (!core::is_finite(state.log_relative_price)) {
            throw core::NumericalError("Non-finite simulated log price");
        }
        if (terminal) {
            return;
        }
        const auto shock = model_.vol_of_variance == 0.0 ? 0.0 : normal.sample();
        state.variance = next_variance(state.variance, positive, deviation, z, shock);
    }

private:
    HestonModel model_;
    core::Real dt_;
    core::Real orthogonal_;
    core::Real decay_;
};

} // namespace nexusq::equity::detail
