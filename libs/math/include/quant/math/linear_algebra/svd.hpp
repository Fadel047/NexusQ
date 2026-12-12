
#pragma once

#include <Eigen/SVD>

#include <quant/core/errors/exceptions.hpp>
#include <quant/math/linear_algebra.hpp>

namespace nexusq::math {

struct SVDDecomposition {
    Matrix left;
    Vector singular_values;
    Matrix right;
};

[[nodiscard]]
inline SVDDecomposition svd(const Matrix& matrix) {
    if (matrix.rows() == 0 || matrix.cols() == 0) {
        throw core::InvalidArgumentError(
            "SVD requires a non-empty matrix"
        );
    }

    if (!matrix.allFinite()) {
        throw core::InvalidArgumentError(
            "SVD requires finite matrix entries"
        );
    }

    Eigen::JacobiSVD<Matrix> decomposition(
        matrix,
        Eigen::ComputeFullU | Eigen::ComputeFullV
    );

    if (decomposition.info() != Eigen::Success) {
        throw core::NumericalError("SVD computation failed");
    }

    return {
        decomposition.matrixU(),
        decomposition.singularValues(),
        decomposition.matrixV()
    };
}

} // namespace nexusq::math
