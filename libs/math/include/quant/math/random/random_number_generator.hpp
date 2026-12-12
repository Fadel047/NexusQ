
#pragma once

#include <quant/core/types/numeric.hpp>

namespace nexusq::math {

class RandomNumberGenerator {
public:
    virtual ~RandomNumberGenerator() = default;

    // Implementations must call mark_reseeded() after every successful seed,
    // including when the same seed is applied again.
    virtual void seed(core::UInt64 value) = 0;

    [[nodiscard]]
    core::UInt64 seed_generation() const noexcept {
        return seed_generation_;
    }

    [[nodiscard]]
    virtual core::UInt64 next_uint64() = 0;

    // Uniform variate in [0, 1).
    [[nodiscard]]
    virtual core::Real uniform() = 0;

protected:
    void mark_reseeded() noexcept {
        ++seed_generation_;
    }

private:
    core::UInt64 seed_generation_ = 0;
};

} // namespace nexusq::math
