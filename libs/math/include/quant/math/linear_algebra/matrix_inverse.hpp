
#pragma once

#include <Eigen/LU>

#include "quant/core/errors/exceptions.hpp"
#include "quant/math/linear_algebra.hpp"

namespace nexusq::math {

[[nodiscard]]
inline Matrix inverse(const Matrix& matrix) {
    if (matrix.rows() != matrix.cols()) {
        throw core::InvalidArgumentError(
            "Matrix inverse requires a square matrix"
        );
    }

    if (matrix.rows() == 0) {
        throw core::InvalidArgumentError(
            "Matrix inverse requires a non-empty matrix"
        );
    }

    if (!matrix.allFinite()) {
        throw core::InvalidArgumentError(
            "Matrix inverse requires finite matrix entries"
        );
    }

    Eigen::FullPivLU<Matrix> decomposition(matrix);

    if (!decomposition.isInvertible()) {
        throw core::NumericalError(
            "Matrix inverse failed: matrix is singular"
        );
    }

    return decomposition.inverse();
}

} // namespace nexusq::math
