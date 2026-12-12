
#pragma once

#include <cstdint>
#include <random>
#include <limits>

#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::math {

class PseudoRandomGenerator final : public RandomNumberGenerator {
public:
    explicit PseudoRandomGenerator(core::UInt64 value = 5489u)
        : engine_(value) {}

    void seed(core::UInt64 value) override {
        engine_.seed(value);
        mark_reseeded();
    }

    [[nodiscard]]
    core::UInt64 next_uint64() override {
        return engine_();
    }

    [[nodiscard]]
    core::Real uniform() override {
        return std::generate_canonical<
            core::Real,
            std::numeric_limits<core::Real>::digits
        >(engine_);
    }

private:
    std::mt19937_64 engine_;
};

} // namespace nexusq::math
