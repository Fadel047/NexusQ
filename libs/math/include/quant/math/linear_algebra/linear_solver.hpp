
#pragma once

#include <Eigen/LU>

#include <quant/core/errors/exceptions.hpp>
#include <quant/math/linear_algebra.hpp>

namespace nexusq::math {

[[nodiscard]]
inline Vector solve_linear_system(
    const Matrix& matrix,
    const Vector& rhs
) {
    if (matrix.rows() != matrix.cols()) {
        throw core::InvalidArgumentError(
            "Linear system requires a square matrix"
        );
    }

    if (matrix.rows() == 0 || rhs.size() == 0) {
        throw core::InvalidArgumentError(
            "Linear system requires non-empty inputs"
        );
    }

    if (matrix.rows() != rhs.size()) {
        throw core::InvalidArgumentError(
            "Matrix and right-hand side dimensions do not match"
        );
    }

    if (!matrix.allFinite() || !rhs.allFinite()) {
        throw core::InvalidArgumentError(
            "Linear system requires finite inputs"
        );
    }

    Eigen::FullPivLU<Matrix> decomposition(matrix);

    if (!decomposition.isInvertible()) {
        throw core::NumericalError(
            "Linear system cannot be solved: matrix is singular"
        );
    }

    return decomposition.solve(rhs);
}

} // namespace nexusq::math
