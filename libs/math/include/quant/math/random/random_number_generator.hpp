
#pragma once

#include "quant/core/types/numeric.hpp"

namespace nexusq::math {

class RandomNumberGenerator {
public:
    virtual ~RandomNumberGenerator() = default;

    virtual void seed(core::UInt64 value) = 0;

    [[nodiscard]]
    virtual core::UInt64 next_uint64() = 0;

    [[nodiscard]]
    virtual core::Real uniform() = 0;
};

} // namespace nexusq::math
