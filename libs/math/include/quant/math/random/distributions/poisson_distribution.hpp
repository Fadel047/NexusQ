
#pragma once

#include <cmath>
#include <random>
#include <stdexcept>

#include "quant/core/types/numeric.hpp"
#include "quant/math/random/random_engine_adapter.hpp"

namespace nexusq::math {

class PoissonDistribution {
public:
    explicit PoissonDistribution(
        RandomNumberGenerator& generator,
        core::Real rate
    )
        : engine_(generator),
          rate_(rate) {
        if (!std::isfinite(rate_) || rate_ < 0.0) {
            throw std::invalid_argument("Invalid Poisson rate");
        }
    }

    [[nodiscard]]
    core::Integer sample() {
        if (rate_ == 0.0) {
            return 0;
        }

        std::poisson_distribution<core::Integer> distribution(rate_);
        return distribution(engine_);
    }

private:
    RandomEngineAdapter engine_;
    core::Real rate_;
};

} // namespace nexusq::math
