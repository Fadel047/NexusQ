
#pragma once

#include <cmath>
#include <random>
#include <stdexcept>

#include "quant/core/types/numeric.hpp"
#include "quant/math/random/random_engine_adapter.hpp"

namespace nexusq::math {

class LognormalDistribution {
public:
    explicit LognormalDistribution(
        RandomNumberGenerator& generator,
        core::Real log_mean = 0.0,
        core::Real log_standard_deviation = 1.0
    )
        : engine_(generator),
          log_mean_(log_mean),
          log_standard_deviation_(log_standard_deviation) {
        if (!std::isfinite(log_mean_) ||
            !std::isfinite(log_standard_deviation_) ||
            log_standard_deviation_ <= 0.0) {
            throw std::invalid_argument("Invalid lognormal parameters");
        }
    }

    [[nodiscard]]
    core::Real sample() {
        std::lognormal_distribution<core::Real> distribution(
            log_mean_, log_standard_deviation_
        );
        return distribution(engine_);
    }

private:
    RandomEngineAdapter engine_;
    core::Real log_mean_;
    core::Real log_standard_deviation_;
};

} // namespace nexusq::math