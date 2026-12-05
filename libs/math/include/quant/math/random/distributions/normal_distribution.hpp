
#pragma once

#include <cmath>
#include <numbers>
#include <stdexcept>

#include "quant/core/types/numeric.hpp"
#include "quant/math/random/random_number_generator.hpp"

namespace nexusq::math {

class NormalDistribution {
public:
    explicit NormalDistribution(
        RandomNumberGenerator& generator,
        core::Real mean = 0.0,
        core::Real standard_deviation = 1.0
    )
        : generator_(generator),
          mean_(mean),
          standard_deviation_(standard_deviation) {
        if (!std::isfinite(mean_)) {
            throw std::invalid_argument(
                "NormalDistribution: mean must be finite"
            );
        }

        if (!std::isfinite(standard_deviation_) ||
            standard_deviation_ < 0.0) {
            throw std::invalid_argument(
                "NormalDistribution: standard deviation must be finite and non-negative"
            );
        }
    }

    [[nodiscard]]
    core::Real sample() {
        if (has_spare_) {
            has_spare_ = false;
            return mean_ + standard_deviation_ * spare_;
        }

        core::Real u1;
        do {
            u1 = generator_.uniform();
        } while (u1 <= 0.0);

        const core::Real u2 = generator_.uniform();

        const core::Real radius = std::sqrt(-2.0 * std::log(u1));
        const core::Real angle = 2.0 * std::numbers::pi_v<core::Real> * u2;

        const core::Real z1 = radius * std::cos(angle);
        spare_ = radius * std::sin(angle);
        has_spare_ = true;

        return mean_ + standard_deviation_ * z1;
    }

private:
    RandomNumberGenerator& generator_;
    core::Real mean_;
    core::Real standard_deviation_;

    core::Real spare_ = 0.0;
    bool has_spare_ = false;
};

} // namespace nexusq::math