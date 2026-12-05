
#pragma once

#include <cmath>
#include <random>
#include <stdexcept>

#include "quant/core/types/numeric.hpp"
#include "quant/math/random/random_engine_adapter.hpp"

namespace nexusq::math {

class BetaDistribution {
public:
    explicit BetaDistribution(
        RandomNumberGenerator& generator,
        core::Real alpha,
        core::Real beta
    )
        : engine_(generator),
          alpha_(alpha),
          beta_(beta) {
        if (!std::isfinite(alpha_) || alpha_ <= 0.0 ||
            !std::isfinite(beta_) || beta_ <= 0.0) {
            throw std::invalid_argument("Invalid beta parameters");
        }
    }

    [[nodiscard]]
    core::Real sample() {
        std::gamma_distribution<core::Real> first(alpha_, 1.0);
        std::gamma_distribution<core::Real> second(beta_, 1.0);

        const core::Real x = first(engine_);
        const core::Real y = second(engine_);

        return x / (x + y);
    }

private:
    RandomEngineAdapter engine_;
    core::Real alpha_;
    core::Real beta_;
};

} // namespace nexusq::math
