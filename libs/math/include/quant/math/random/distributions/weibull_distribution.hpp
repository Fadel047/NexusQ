
#pragma once

#include <cmath>
#include <random>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_engine_adapter.hpp>

namespace nexusq::math {

class WeibullDistribution {
public:
    explicit WeibullDistribution(
        RandomNumberGenerator& generator,
        core::Real shape,
        core::Real scale = 1.0
    )
        : engine_(generator),
          shape_(shape),
          scale_(scale) {
        if (!std::isfinite(shape_) || shape_ <= 0.0 ||
            !std::isfinite(scale_) || scale_ <= 0.0) {
            throw core::InvalidArgumentError("Invalid Weibull parameters");
        }
    }

    [[nodiscard]]
    core::Real sample() {
        std::weibull_distribution<core::Real> distribution(shape_, scale_);
        return distribution(engine_);
    }

private:
    RandomEngineAdapter engine_;
    core::Real shape_;
    core::Real scale_;
};

} // namespace nexusq::math
