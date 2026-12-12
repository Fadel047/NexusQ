
#pragma once

#include <cmath>
#include <random>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/random/random_engine_adapter.hpp>

namespace nexusq::math {

class CategoricalDistribution {
public:
    explicit CategoricalDistribution(
        RandomNumberGenerator& generator,
        const std::vector<core::Real>& weights
    )
        : engine_(generator),
          weights_(weights) {
        if (weights_.empty()) {
            throw core::InvalidArgumentError(
                "Categorical weights cannot be empty"
            );
        }

        bool has_positive_weight = false;

        for (const auto weight : weights_) {
            if (!std::isfinite(weight) || weight < 0.0) {
                throw core::InvalidArgumentError("Invalid categorical weight");
            }

            has_positive_weight = has_positive_weight || weight > 0.0;
        }

        if (!has_positive_weight) {
            throw core::InvalidArgumentError(
                "At least one categorical weight must be positive"
            );
        }
    }

    [[nodiscard]]
    core::Size sample() {
        std::discrete_distribution<core::Size> distribution(
            weights_.begin(), weights_.end()
        );
        return distribution(engine_);
    }

private:
    RandomEngineAdapter engine_;
    std::vector<core::Real> weights_;
};

} // namespace nexusq::math
