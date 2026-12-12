
#pragma once

#include <Eigen/Eigenvalues>

#include <quant/core/errors/exceptions.hpp>
#include <quant/math/linear_algebra.hpp>

namespace nexusq::math {

struct EigenDecomposition {
    Vector eigenvalues;
    Matrix eigenvectors;
};

[[nodiscard]]
inline EigenDecomposition eigen_decomposition(const Matrix& matrix) {
    if (matrix.rows() != matrix.cols()) {
        throw core::InvalidArgumentError(
            "Eigen decomposition requires a square matrix"
        );
    }

    if (matrix.rows() == 0) {
        throw core::InvalidArgumentError(
            "Eigen decomposition requires a non-empty matrix"
        );
    }

    if (!matrix.allFinite()) {
        throw core::InvalidArgumentError(
            "Eigen decomposition requires finite matrix entries"
        );
    }

    if (!matrix.isApprox(matrix.transpose())) {
        throw core::InvalidArgumentError(
            "Eigen decomposition requires a symmetric matrix"
        );
    }

    Eigen::SelfAdjointEigenSolver<Matrix> solver(matrix);

    if (solver.info() != Eigen::Success) {
        throw core::NumericalError(
            "Eigenvalue decomposition failed"
        );
    }

    return {
        solver.eigenvalues(),
        solver.eigenvectors()
    };
}

} // namespace nexusq::math
