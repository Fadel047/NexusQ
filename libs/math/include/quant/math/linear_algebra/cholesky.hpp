#pragma once

#include <Eigen/Cholesky>

#include "quant/core/errors/exceptions.hpp"
#include "quant/math/linear_algebra.hpp"

namespace nexusq::math {

[[nodiscard]]
inline Matrix cholesky(const Matrix& matrix) {
    if (matrix.rows() != matrix.cols()) {
        throw core::InvalidArgumentError(
            "Cholesky decomposition requires a square matrix"
        );
    }

    if (matrix.rows() == 0) {
        throw core::InvalidArgumentError(
            "Cholesky decomposition requires a non-empty matrix"
        );
    }

    if (!matrix.allFinite()) {
        throw core::InvalidArgumentError(
            "Cholesky decomposition requires finite matrix entries"
        );
    }

    if (!matrix.isApprox(matrix.transpose())) {
        throw core::InvalidArgumentError(
            "Cholesky decomposition requires a symmetric matrix"
        );
    }

    // Remove small numerical asymmetries before factorization.
    const Matrix symmetric_matrix =
        0.5 * matrix + 0.5 * matrix.transpose();

    Eigen::LLT<Matrix> decomposition(symmetric_matrix);

    if (decomposition.info() != Eigen::Success) {
        throw core::NumericalError(
            "Cholesky decomposition failed: matrix is not positive definite"
        );
    }

    return decomposition.matrixL().toDenseMatrix();
}

} // namespace nexusq::math
