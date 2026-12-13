#pragma once

#include <cmath>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::equity {

struct HestonModel {
    core::Real initial_variance;
    core::Real mean_reversion;
    core::Real long_run_variance;
    core::Real vol_of_variance;
    core::Real correlation;

    void validate() const {
        if (!core::is_finite(initial_variance) || initial_variance < 0.0 ||
            !core::is_finite(mean_reversion) || mean_reversion < 0.0 ||
            !core::is_finite(long_run_variance) || long_run_variance < 0.0 ||
            !core::is_finite(vol_of_variance) || vol_of_variance < 0.0 ||
            !core::is_finite(correlation) || std::abs(correlation) > 1.0) {
            throw core::InvalidArgumentError("Invalid Heston variance dynamics or correlation");
        }
    }

    [[nodiscard]]
    core::Real expected_integrated_variance(core::Real time) const {
        validate();
        if (!core::is_finite(time) || time < 0.0) {
            throw core::InvalidArgumentError("Invalid Heston time");
        }
        const auto x = mean_reversion * time;
        const auto weight = x == 0.0 ? 1.0 : -std::expm1(-x) / x;
        const auto total = time * std::lerp(long_run_variance, initial_variance, weight);
        if (!core::is_finite(total)) {
            throw core::NumericalError("Non-finite Heston expected variance");
        }
        return total;
    }
};

} // namespace nexusq::equity
