
#pragma once

#include <cmath>
#include <random>
#include <stdexcept>

#include "quant/core/types/numeric.hpp"
#include "quant/math/random/random_engine_adapter.hpp"

namespace nexusq::math {

class StudentTDistribution {
public:
    explicit StudentTDistribution(
        RandomNumberGenerator& generator,
        core::Real degrees_of_freedom
    )
        : engine_(generator),
          degrees_of_freedom_(degrees_of_freedom) {
        if (!std::isfinite(degrees_of_freedom_) ||
            degrees_of_freedom_ <= 0.0) {
            throw std::invalid_argument("Invalid Student's t degrees of freedom");
        }
    }

    [[nodiscard]]
    core::Real sample() {
        std::student_t_distribution<core::Real> distribution(
            degrees_of_freedom_
        );
        return distribution(engine_);
    }

private:
    RandomEngineAdapter engine_;
    core::Real degrees_of_freedom_;
};

} // namespace nexusq::math
