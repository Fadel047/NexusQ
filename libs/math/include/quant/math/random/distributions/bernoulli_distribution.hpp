
#pragma once

#include <cmath>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::math {

class BernoulliDistribution {
public:
    explicit BernoulliDistribution(
        RandomNumberGenerator& generator,
        core::Real probability
    )
        : generator_(generator),
          probability_(probability) {
        if (!std::isfinite(probability_) ||
            probability_ < 0.0 ||
            probability_ > 1.0) {
            throw core::InvalidArgumentError(
                "BernoulliDistribution: probability must be in [0, 1]"
            );
        }
    }

    [[nodiscard]]
    bool sample() {
        return generator_.uniform() < probability_;
    }

private:
    RandomNumberGenerator& generator_;
    core::Real probability_;
};

} // namespace nexusq::math
