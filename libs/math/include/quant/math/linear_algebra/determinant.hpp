
#pragma once

#include <Eigen/LU>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/linear_algebra.hpp>

namespace nexusq::math {

[[nodiscard]]
inline core::Real determinant(const Matrix& matrix) {
    if (matrix.rows() != matrix.cols()) {
        throw core::InvalidArgumentError(
            "Determinant requires a square matrix"
        );
    }

    if (matrix.rows() == 0) {
        throw core::InvalidArgumentError(
            "Determinant requires a non-empty matrix"
        );
    }

    if (!matrix.allFinite()) {
        throw core::InvalidArgumentError(
            "Determinant requires finite matrix entries"
        );
    }

    Eigen::PartialPivLU<Matrix> decomposition(matrix);

    return decomposition.determinant();
}

} // namespace nexusq::math
