
#pragma once

#include <Eigen/Cholesky>

#include "quant/math/linear_algebra.hpp"
#include "quant/core/errors/exceptions.hpp"

namespace nexusq::math {

[[nodiscard]]
inline Matrix cholesky(const Matrix& matrix) {
    if (matrix.rows() != matrix.cols()) {
        throw core::InvalidArgumentError(
            "Cholesky decomposition requires a square matrix"
        );
    }

    if (!matrix.isApprox(matrix.transpose())) {
        throw core::InvalidArgumentError(
            "Cholesky decomposition requires a symmetric matrix"
        );
    }

    Eigen::LLT<Matrix> decomposition(matrix);

    if (decomposition.info() != Eigen::Success) {
        throw core::NumericalError(
            "Cholesky decomposition failed: matrix is not positive definite"
        );
    }

    return decomposition.matrixL().toDenseMatrix();
}

} // namespace nexusq::math