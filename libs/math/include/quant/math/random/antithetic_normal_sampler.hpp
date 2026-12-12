
#pragma once

#include <quant/core/types/numeric.hpp>
#include <quant/math/random/distributions/normal_distribution.hpp>

namespace nexusq::math {

struct AntitheticNormalPair {
    core::Real first;
    core::Real second;
};

class AntitheticNormalSampler {
public:
    explicit AntitheticNormalSampler(
        RandomNumberGenerator& generator,
        core::Real mean = 0.0,
        core::Real standard_deviation = 1.0
    )
        : distribution_(generator, mean, standard_deviation),
          mean_(mean),
          standard_deviation_(standard_deviation) {}

    [[nodiscard]]
    AntitheticNormalPair sample() {
        const core::Real value = distribution_.sample();

        return {
            value,
            2.0 * mean_ - value
        };
    }

private:
    NormalDistribution distribution_;
    core::Real mean_;
    core::Real standard_deviation_;
};

} // namespace nexusq::math
