
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include "quant/core/errors/exceptions.hpp"
#include "quant/math/linear_algebra.hpp"

namespace nexusq::math {

[[nodiscard]]
inline Vector solve_tridiagonal(
    const Vector& lower,
    const Vector& diagonal,
    const Vector& upper,
    const Vector& rhs
) {
    const Eigen::Index n = diagonal.size();

    if (n == 0 || rhs.size() != n ||
        lower.size() != n - 1 || upper.size() != n - 1) {
        throw core::InvalidArgumentError(
            "Invalid tridiagonal system dimensions"
        );
    }

    if (!lower.allFinite() || !diagonal.allFinite() ||
        !upper.allFinite() || !rhs.allFinite()) {
        throw core::InvalidArgumentError(
            "Tridiagonal system requires finite inputs"
        );
    }

    const core::Real scale = std::max({
        diagonal.cwiseAbs().maxCoeff(),
        lower.size() ? lower.cwiseAbs().maxCoeff() : 0.0,
        upper.size() ? upper.cwiseAbs().maxCoeff() : 0.0
    });

    const core::Real tolerance =
        std::numeric_limits<core::Real>::epsilon() * scale * n;

    Vector modified_upper(n - 1);
    Vector modified_rhs(n);

    core::Real pivot = diagonal(0);

    if (std::abs(pivot) <= tolerance) {
        throw core::NumericalError(
            "Tridiagonal solver encountered a zero or unstable pivot"
        );
    }

    if (n > 1) {
        modified_upper(0) = upper(0) / pivot;
    }

    modified_rhs(0) = rhs(0) / pivot;

    for (Eigen::Index i = 1; i < n; ++i) {
        pivot = diagonal(i) - lower(i - 1) * modified_upper(i - 1);

        if (std::abs(pivot) <= tolerance) {
            throw core::NumericalError(
                "Tridiagonal solver encountered a zero or unstable pivot"
            );
        }

        if (i < n - 1) {
            modified_upper(i) = upper(i) / pivot;
        }

        modified_rhs(i) =
            (rhs(i) - lower(i - 1) * modified_rhs(i - 1)) / pivot;
    }

    Vector solution(n);
    solution(n - 1) = modified_rhs(n - 1);

    for (Eigen::Index i = n - 1; i > 0; --i) {
        solution(i - 1) =
            modified_rhs(i - 1) -
            modified_upper(i - 1) * solution(i);
    }

    return solution;
}

} // namespace nexusq::math
