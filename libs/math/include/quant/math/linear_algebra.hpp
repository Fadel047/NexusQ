
#pragma once

#include <Eigen/Core>

#include <quant/core/types/numeric.hpp>

namespace nexusq::math {

using Vector = Eigen::Matrix<core::Real, Eigen::Dynamic, 1>;
using RowVector = Eigen::Matrix<core::Real, 1, Eigen::Dynamic>;
using Matrix = Eigen::Matrix<
    core::Real,
    Eigen::Dynamic,
    Eigen::Dynamic
>;

} // namespace nexusq::math
