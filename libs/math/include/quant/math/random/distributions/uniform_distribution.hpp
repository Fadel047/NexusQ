
#pragma once

#include <cmath>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_number_generator.hpp>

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
        if (!std::isfinite(lower_) || !std::isfinite(upper_) || lower_ >= upper_) {
            throw core::InvalidArgumentError(
                "UniformDistribution requires finite bounds with lower < upper"
            );
        }
    }

    [[nodiscard]]
    core::Real sample() {
        const auto u = generator_.uniform();
        if (!(u >= 0.0 && u < 1.0)) {
            throw core::NumericalError("Uniform variate outside [0, 1)");
        }

        const auto value = std::lerp(lower_, upper_, u);
        // A valid draw can round to the excluded endpoint.
        return value == upper_ ? std::nextafter(upper_, lower_) : value;
    }

private:
    RandomNumberGenerator& generator_;
    core::Real lower_;
    core::Real upper_;
};

} // namespace nexusq::math
