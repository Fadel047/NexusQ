
#pragma once

#include <limits>

#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::math {

class RandomEngineAdapter {
public:
    using result_type = core::UInt64;

    explicit RandomEngineAdapter(RandomNumberGenerator& generator)
        : generator_(generator) {}

    [[nodiscard]]
    result_type operator()() {
        return generator_.next_uint64();
    }

    [[nodiscard]]
    static constexpr result_type min() {
        return std::numeric_limits<result_type>::min();
    }

    [[nodiscard]]
    static constexpr result_type max() {
        return std::numeric_limits<result_type>::max();
    }

private:
    RandomNumberGenerator& generator_;
};

} // namespace nexusq::math
