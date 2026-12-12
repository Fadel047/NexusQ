
#pragma once

#include <cmath>
#include <numbers>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_number_generator.hpp>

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
            throw core::InvalidArgumentError(
                "NormalDistribution: mean must be finite"
            );
        }

        if (!std::isfinite(standard_deviation_) ||
            standard_deviation_ < 0.0) {
            throw core::InvalidArgumentError(
                "NormalDistribution: standard deviation must be finite and non-negative"
            );
        }
    }

    [[nodiscard]]
    core::Real sample() {
        if (has_spare_ && spare_generation_ == generator_.seed_generation()) {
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
        spare_generation_ = generator_.seed_generation();
        has_spare_ = true;

        return mean_ + standard_deviation_ * z1;
    }

private:
    RandomNumberGenerator& generator_;
    core::Real mean_;
    core::Real standard_deviation_;

    core::Real spare_ = 0.0;
    core::UInt64 spare_generation_ = 0;
    bool has_spare_ = false;
};

} // namespace nexusq::math
