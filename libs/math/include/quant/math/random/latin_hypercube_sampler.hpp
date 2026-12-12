
#pragma once

#include <algorithm>
#include <numeric>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_engine_adapter.hpp>

namespace nexusq::math {

class LatinHypercubeSampler {
public:
    explicit LatinHypercubeSampler(RandomNumberGenerator& generator)
        : generator_(generator) {}

    [[nodiscard]]
    std::vector<std::vector<core::Real>> sample(
        core::Size sample_count,
        core::Size dimension
    ) {
        if (sample_count == 0 || dimension == 0) {
            throw core::InvalidArgumentError(
                "LatinHypercubeSampler: sample count and dimension must be positive"
            );
        }

        std::vector<std::vector<core::Real>> samples(
            sample_count,
            std::vector<core::Real>(dimension)
        );

        std::vector<core::Size> strata(sample_count);
        std::iota(strata.begin(), strata.end(), 0);

        RandomEngineAdapter engine(generator_);

        const core::Real inverse_count =
            1.0 / static_cast<core::Real>(sample_count);

        for (core::Size d = 0; d < dimension; ++d) {
            std::shuffle(strata.begin(), strata.end(), engine);

            for (core::Size i = 0; i < sample_count; ++i) {
                samples[i][d] =
                    (static_cast<core::Real>(strata[i]) +
                     generator_.uniform()) * inverse_count;
            }
        }

        return samples;
    }

private:
    RandomNumberGenerator& generator_;
};

} // namespace nexusq::math
