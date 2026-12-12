
#pragma once

#include <cmath>
#include <random>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_engine_adapter.hpp>

namespace nexusq::math {

class GeometricDistribution {
public:
    explicit GeometricDistribution(
        RandomNumberGenerator& generator,
        core::Real probability
    )
        : engine_(generator),
          probability_(probability) {
        if (!std::isfinite(probability_) ||
            probability_ <= 0.0 ||
            probability_ > 1.0) {
            throw core::InvalidArgumentError("Invalid geometric probability");
        }
    }

    [[nodiscard]]
    core::Integer sample() {
        std::geometric_distribution<core::Integer> distribution(
            probability_
        );
        return distribution(engine_);
    }

private:
    RandomEngineAdapter engine_;
    core::Real probability_;
};

} // namespace nexusq::math
