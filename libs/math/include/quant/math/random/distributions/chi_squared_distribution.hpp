
#pragma once

#include <cmath>
#include <random>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_engine_adapter.hpp>

namespace nexusq::math {

class ChiSquaredDistribution {
public:
    explicit ChiSquaredDistribution(
        RandomNumberGenerator& generator,
        core::Real degrees_of_freedom
    )
        : engine_(generator),
          degrees_of_freedom_(degrees_of_freedom) {
        if (!std::isfinite(degrees_of_freedom_) ||
            degrees_of_freedom_ <= 0.0) {
            throw core::InvalidArgumentError(
                "Invalid chi-squared degrees of freedom"
            );
        }
    }

    [[nodiscard]]
    core::Real sample() {
        std::chi_squared_distribution<core::Real> distribution(
            degrees_of_freedom_
        );
        return distribution(engine_);
    }

private:
    RandomEngineAdapter engine_;
    core::Real degrees_of_freedom_;
};

} // namespace nexusq::math
