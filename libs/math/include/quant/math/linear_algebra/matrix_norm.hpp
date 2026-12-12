
#pragma once

#include <Eigen/SVD>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/linear_algebra.hpp>

namespace nexusq::math {

enum class MatrixNorm {
    Frobenius,
    One,
    Infinity,
    Spectral
};

[[nodiscard]]
inline core::Real matrix_norm(
    const Matrix& matrix,
    MatrixNorm norm
) {
    if (matrix.rows() == 0 || matrix.cols() == 0) {
        throw core::InvalidArgumentError(
            "Matrix norm requires a non-empty matrix"
        );
    }

    if (!matrix.allFinite()) {
        throw core::InvalidArgumentError(
            "Matrix norm requires finite matrix entries"
        );
    }

    switch (norm) {
        case MatrixNorm::Frobenius:
            return matrix.norm();

        case MatrixNorm::One:
            return matrix.cwiseAbs().colwise().sum().maxCoeff();

        case MatrixNorm::Infinity:
            return matrix.cwiseAbs().rowwise().sum().maxCoeff();

        case MatrixNorm::Spectral: {
            Eigen::JacobiSVD<Matrix> decomposition(matrix);
            return decomposition.singularValues()(0);
        }
    }

    throw core::InvalidArgumentError("Unknown matrix norm");
}

} // namespace nexusq::math
