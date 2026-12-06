
#pragma once

#include <algorithm>
#include <Eigen/QR>

#include "quant/core/errors/exceptions.hpp"
#include "quant/math/linear_algebra.hpp"

namespace nexusq::math {

struct QRDecomposition {
    Matrix orthogonal;
    Matrix upper;
    Matrix permutation;
};

[[nodiscard]]
inline QRDecomposition qr(const Matrix& matrix) {
    if (matrix.rows() == 0 || matrix.cols() == 0) {
        throw core::InvalidArgumentError(
            "QR decomposition requires a non-empty matrix"
        );
    }

    if (!matrix.allFinite()) {
        throw core::InvalidArgumentError(
            "QR decomposition requires finite matrix entries"
        );
    }

    Eigen::ColPivHouseholderQR<Matrix> decomposition(matrix);

    const Eigen::Index rows = matrix.rows();
    const Eigen::Index cols = matrix.cols();
    const Eigen::Index diagonal_size = std::min(rows, cols);

    Matrix orthogonal =
        decomposition.householderQ() * Matrix::Identity(rows, rows);

    Matrix upper = decomposition.matrixR();
    upper.triangularView<Eigen::StrictlyLower>().setZero();

    Matrix permutation =
        decomposition.colsPermutation().toDenseMatrix().cast<core::Real>();

    return {orthogonal, upper, permutation};
}

} // namespace nexusq::math
