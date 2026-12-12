
#pragma once

#include <cmath>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/linear_algebra.hpp>

namespace nexusq::math {

using SparseMatrix = Eigen::SparseMatrix<core::Real>;

[[nodiscard]]
inline Vector solve_sparse_system(
    const SparseMatrix& matrix,
    const Vector& rhs
) {
    if (matrix.rows() == 0 ||
        matrix.rows() != matrix.cols() ||
        rhs.size() != matrix.rows()) {
        throw core::InvalidArgumentError(
            "Invalid sparse linear system dimensions"
        );
    }

    if (!rhs.allFinite()) {
        throw core::InvalidArgumentError(
            "Sparse linear system requires finite right-hand side"
        );
    }

    for (Eigen::Index outer = 0; outer < matrix.outerSize(); ++outer) {
        for (SparseMatrix::InnerIterator it(matrix, outer); it; ++it) {
            if (!std::isfinite(it.value())) {
                throw core::InvalidArgumentError(
                    "Sparse matrix requires finite entries"
                );
            }
        }
    }

    Eigen::SparseLU<SparseMatrix> decomposition;

    decomposition.compute(matrix);

    if (decomposition.info() != Eigen::Success) {
        throw core::NumericalError(
            "Sparse LU factorization failed"
        );
    }

    Vector solution = decomposition.solve(rhs);

    if (decomposition.info() != Eigen::Success ||
        !solution.allFinite()) {
        throw core::NumericalError(
            "Sparse linear system solution failed"
        );
    }

    return solution;
}

} // namespace nexusq::math
