
#pragma once

#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::math {

struct AntitheticPair {
    core::Real first;
    core::Real second;
};

class AntitheticSampler {
public:
    explicit AntitheticSampler(RandomNumberGenerator& generator)
        : generator_(generator) {}

    [[nodiscard]]
    AntitheticPair sample_uniform() {
        const core::Real value = generator_.uniform();

        return {
            value,
            1.0 - value
        };
    }

private:
    RandomNumberGenerator& generator_;
};

} // namespace nexusq::math
