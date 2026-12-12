
#pragma once

#include <cmath>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::math {

class ExponentialDistribution {
public:
    explicit ExponentialDistribution(
        RandomNumberGenerator& generator,
        core::Real rate = 1.0
    )
        : generator_(generator),
          rate_(rate) {
        if (!std::isfinite(rate_) || rate_ <= 0.0) {
            throw core::InvalidArgumentError(
                "ExponentialDistribution: rate must be finite and positive"
            );
        }
    }

    [[nodiscard]]
    core::Real sample() {
        const core::Real u = generator_.uniform();
        return -std::log1p(-u) / rate_;
    }

private:
    RandomNumberGenerator& generator_;
    core::Real rate_;
};

} // namespace nexusq::math
