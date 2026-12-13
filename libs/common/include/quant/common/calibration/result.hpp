#pragma once

#include <cmath>

#include <quant/core/types/numeric.hpp>
#include <quant/math/linear_algebra.hpp>

namespace nexusq::common {

template <typename Model>
struct CalibrationResult {
    Model model;
    math::Vector residuals;
    core::Size iterations;
    core::Real scaled_pivot_ratio = 0.0;

    [[nodiscard]]
    core::Real rmse() const {
        return std::sqrt(residuals.squaredNorm() / residuals.size());
    }
};

} // namespace nexusq::common
