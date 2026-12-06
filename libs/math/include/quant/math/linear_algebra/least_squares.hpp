
#pragma once

#include <Eigen/QR>

#include "quant/core/errors/exceptions.hpp"
#include "quant/math/linear_algebra.hpp"

namespace nexusq::math {

[[nodiscard]]
inline Vector solve_least_squares(
    const Matrix& matrix,
    const Vector& rhs
) {
    if (matrix.rows() == 0 || matrix.cols() == 0) {
        throw core::InvalidArgumentError(
            "Least squares requires a non-empty matrix"
        );
    }

    if (matrix.rows() < matrix.cols()) {
        throw core::InvalidArgumentError(
            "Least squares requires at least as many rows as columns"
        );
    }

    if (matrix.rows() != rhs.size() || rhs.size() == 0) {
        throw core::InvalidArgumentError(
            "Least squares dimension mismatch"
        );
    }

    if (!matrix.allFinite() || !rhs.allFinite()) {
        throw core::InvalidArgumentError(
            "Least squares requires finite inputs"
        );
    }

    Eigen::ColPivHouseholderQR<Matrix> decomposition(matrix);

    if (decomposition.rank() < matrix.cols()) {
        throw core::NumericalError(
            "Least squares matrix is rank deficient"
        );
    }

    return decomposition.solve(rhs);
}

} // namespace nexusq::math
