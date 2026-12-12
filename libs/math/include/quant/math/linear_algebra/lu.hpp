
#pragma once

#include <Eigen/LU>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/linear_algebra.hpp>

namespace nexusq::math {

struct LUDecomposition {
    Matrix lower;
    Matrix upper;
    Matrix permutation;
};

[[nodiscard]]
inline LUDecomposition lu(const Matrix& matrix) {
    if (matrix.rows() != matrix.cols()) {
        throw core::InvalidArgumentError(
            "LU decomposition requires a square matrix"
        );
    }

    if (matrix.rows() == 0) {
        throw core::InvalidArgumentError(
            "LU decomposition requires a non-empty matrix"
        );
    }

    if (!matrix.allFinite()) {
        throw core::InvalidArgumentError(
            "LU decomposition requires finite matrix entries"
        );
    }

    Eigen::PartialPivLU<Matrix> decomposition(matrix);

    const auto& lu_matrix = decomposition.matrixLU();

    return {
        lu_matrix.triangularView<Eigen::UnitLower>().toDenseMatrix(),
        lu_matrix.triangularView<Eigen::Upper>().toDenseMatrix(),
        decomposition.permutationP().toDenseMatrix().cast<core::Real>()
    };
}

} // namespace nexusq::math
