
#pragma once

#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::math {

class StratifiedSampler {
public:
    explicit StratifiedSampler(RandomNumberGenerator& generator)
        : generator_(generator) {}

    [[nodiscard]]
    std::vector<core::Real> sample(core::Size count) {
        if (count == 0) {
            throw core::InvalidArgumentError(
                "StratifiedSampler: sample count must be positive"
            );
        }

        std::vector<core::Real> samples;
        samples.reserve(count);

        const core::Real inverse_count =
            1.0 / static_cast<core::Real>(count);

        for (core::Size i = 0; i < count; ++i) {
            const core::Real lower =
                static_cast<core::Real>(i) * inverse_count;

            const core::Real value =
                lower + generator_.uniform() * inverse_count;

            samples.push_back(value);
        }

        return samples;
    }

private:
    RandomNumberGenerator& generator_;
};

} // namespace nexusq::math
