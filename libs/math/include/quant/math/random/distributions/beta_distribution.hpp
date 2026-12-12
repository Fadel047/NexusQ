
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_engine_adapter.hpp>
#include <quant/math/random/random_number_generator.hpp>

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
            throw core::InvalidArgumentError("Invalid beta parameters");
        }
    }

    [[nodiscard]]
    core::Real sample() {
        const auto x = gamma_sample(alpha_);
        const auto y = gamma_sample(beta_);

        if (alpha_ >= 1.0 && beta_ >= 1.0) {
            if (x > y) {
                return 1.0 / (1.0 + y / x);
            }
            const auto ratio = x / y;
            return ratio / (1.0 + ratio);
        }

        // For a < 1, Gamma(a) = Gamma(a + 1) * U^(1/a) in distribution.
        // Subtract the scaled logs before dividing, even for subnormal shapes.
        const auto scale = std::min(alpha_, beta_);
        const auto log_x = scaled_log_factor(alpha_, scale);
        const auto log_y = scaled_log_factor(beta_, scale);
        const auto log_odds = std::log(x) - std::log(y) + (log_x - log_y) / scale;
        const auto ratio = std::exp(-std::abs(log_odds));
        return log_odds >= 0.0 ? 1.0 / (1.0 + ratio) : ratio / (1.0 + ratio);
    }

private:
    [[nodiscard]]
    core::Real gamma_sample(core::Real shape) {
        // At this scale sqrt(shape) is far below one ulp, and 2*shape
        // can overflow inside the standard library's gamma sampler.
        if (shape > std::numeric_limits<core::Real>::max() / 2.0) {
            return shape;
        }

        std::gamma_distribution<core::Real> gamma(shape < 1.0 ? shape + 1.0 : shape);
        const auto value = gamma(engine_);
        if (!std::isfinite(value) || value <= 0.0) {
            throw core::NumericalError("Invalid gamma draw for beta distribution");
        }
        return value;
    }

    [[nodiscard]]
    core::Real scaled_log_factor(core::Real shape, core::Real scale) {
        if (shape >= 1.0) {
            return 0.0;
        }
        const auto u = std::generate_canonical<
            core::Real, std::numeric_limits<core::Real>::digits
        >(engine_);
        return std::log1p(-u) * (scale / shape);
    }

    RandomEngineAdapter engine_;
    core::Real alpha_;
    core::Real beta_;
};

} // namespace nexusq::math
