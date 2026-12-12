
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/linear_algebra.hpp>

namespace nexusq::math {

// Partial pivoting between adjacent rows preserves linear time and storage.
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

    const auto check_pivot = [tolerance](core::Real pivot) {
        if (!std::isfinite(pivot) || std::abs(pivot) <= tolerance) {
            throw core::NumericalError(
                "Tridiagonal solver encountered a non-finite or unstable pivot"
            );
        }
    };

    Vector pivots = diagonal;
    Vector first_upper = upper;
    Vector second_upper = Vector::Zero(std::max<Eigen::Index>(0, n - 2));
    Vector solution = rhs;

    for (Eigen::Index i = 0; i < n - 1; ++i) {
        auto below = lower(i);
        const bool swap_rows = std::abs(below) > std::abs(pivots(i));
        if (swap_rows) {
            std::swap(pivots(i), below);
            std::swap(first_upper(i), pivots(i + 1));
            std::swap(solution(i), solution(i + 1));
        }

        check_pivot(pivots(i));
        const auto factor = below / pivots(i);
        pivots(i + 1) -= factor * first_upper(i);
        solution(i + 1) -= factor * solution(i);

        // A row swap moves the next superdiagonal entry two columns right of the pivot.
        if (swap_rows && i + 2 < n) {
            second_upper(i) = first_upper(i + 1);
            first_upper(i + 1) = -factor * second_upper(i);
        }
    }
    check_pivot(pivots(n - 1));

    for (Eigen::Index i = n - 1; i >= 0; --i) {
        if (i + 1 < n) {
            solution(i) -= first_upper(i) * solution(i + 1);
        }
        if (i + 2 < n) {
            solution(i) -= second_upper(i) * solution(i + 2);
        }

        solution(i) /= pivots(i);
        if (!std::isfinite(solution(i))) {
            throw core::NumericalError(
                "Tridiagonal solver produced a non-finite solution"
            );
        }
    }

    return solution;
}

} // namespace nexusq::math
