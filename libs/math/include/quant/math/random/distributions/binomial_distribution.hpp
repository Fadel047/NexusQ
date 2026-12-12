
#pragma once

#include <cmath>
#include <limits>
#include <random>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_engine_adapter.hpp>

namespace nexusq::math {

class BinomialDistribution {
public:
    explicit BinomialDistribution(
        RandomNumberGenerator& generator,
        core::Size trials,
        core::Real probability
    )
        : engine_(generator),
          trials_(trials),
          probability_(probability) {
        if (trials_ > static_cast<core::Size>(
                std::numeric_limits<core::Integer>::max()) ||
            !std::isfinite(probability_) ||
            probability_ < 0.0 ||
            probability_ > 1.0) {
            throw core::InvalidArgumentError("Invalid binomial parameters");
        }
    }

    [[nodiscard]]
    core::Integer sample() {
        std::binomial_distribution<core::Integer> distribution(
            static_cast<core::Integer>(trials_), probability_
        );
        return distribution(engine_);
    }

private:
    RandomEngineAdapter engine_;
    core::Size trials_;
    core::Real probability_;
};

} // namespace nexusq::math
