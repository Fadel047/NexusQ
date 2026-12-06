
#pragma once

#include <Eigen/Cholesky>

#include "quant/core/errors/exceptions.hpp"
#include "quant/math/linear_algebra.hpp"

namespace nexusq::math {

struct LDLTDecomposition {
    Matrix lower;
    Matrix diagonal;
    Matrix permutation;
};

[[nodiscard]]
inline LDLTDecomposition ldlt(const Matrix& matrix) {
    if (matrix.rows() != matrix.cols()) {
        throw core::InvalidArgumentError(
            "LDLT decomposition requires a square matrix"
        );
    }

    if (matrix.rows() == 0) {
        throw core::InvalidArgumentError(
            "LDLT decomposition requires a non-empty matrix"
        );
    }

    if (!matrix.allFinite()) {
        throw core::InvalidArgumentError(
            "LDLT decomposition requires finite matrix entries"
        );
    }

    if (!matrix.isApprox(matrix.transpose())) {
        throw core::InvalidArgumentError(
            "LDLT decomposition requires a symmetric matrix"
        );
    }

    Eigen::LDLT<Matrix> decomposition(matrix);

    if (decomposition.info() != Eigen::Success) {
        throw core::NumericalError("LDLT decomposition failed");
    }

    const Matrix lower = decomposition.matrixL().toDenseMatrix();

    const Matrix diagonal = decomposition.vectorD().asDiagonal();

    Matrix permutation = Matrix::Identity(matrix.rows(), matrix.cols());

    const auto& transpositions = decomposition.transpositionsP();

    for (Eigen::Index i = 0; i < transpositions.size(); ++i) {
        permutation.row(i).swap(
            permutation.row(transpositions.indices()(i)));
    }

    return {lower, diagonal, permutation};
}

} // namespace nexusq::math
