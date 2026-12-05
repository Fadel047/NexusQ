
#pragma once

#include <stdexcept>

#include "quant/core/types/numeric.hpp"
#include "quant/math/random/random_number_generator.hpp"

namespace nexusq::math {

class UniformDistribution {
public:
    explicit UniformDistribution(
        RandomNumberGenerator& generator,
        core::Real lower = 0.0,
        core::Real upper = 1.0
    )
        : generator_(generator),
          lower_(lower),
          upper_(upper) {
        if (!(lower_ < upper_)) {
            throw std::invalid_argument(
                "UniformDistribution: lower bound must be less than upper bound"
            );
        }
    }

    [[nodiscard]]
    core::Real sample() {
        return lower_ + (upper_ - lower_) * generator_.uniform();
    }

private:
    RandomNumberGenerator& generator_;
    core::Real lower_;
    core::Real upper_;
};

} // namespace nexusq::math