#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/lognormal/exercise_grid.hpp>
#include <quant/math/linear_algebra.hpp>
#include <quant/math/linear_algebra/tridiagonal_solver.hpp>

namespace nexusq::engines {

// On an evenly spaced log-forward grid, lambda is the variance accrued in
// one time step divided by squared grid spacing at each interior point.
class LognormalRollback {
public:
    LognormalRollback(core::Real dx, const math::Vector& lambda) {
        if (!core::is_finite(dx) || dx <= 0.0 || lambda.size() < 2 ||
            !lambda.allFinite() || lambda.minCoeff() < 0.0) {
            throw core::InvalidArgumentError("Invalid lognormal finite difference coefficients");
        }
        // Exponentially fitted weights preserve both constants and exp(x).
        up_ = 1.0 / (1.0 + detail::relative_price(dx));
        const auto n = lambda.size();
        // Increase implicit weight on coarse grids to keep the stencil non-negative.
        explicit_weight_ = (0.5 * lambda.array()).min(1.0);
        const math::Vector implicit = lambda - explicit_weight_;
        lower_ = -(1.0 - up_) * implicit.tail(n - 1);
        upper_ = -up_ * implicit.head(n - 1);
        diagonal_ = 1.0 + implicit.array();
        left_ = (1.0 - up_) * implicit[0];
        right_ = up_ * implicit[n - 1];
        rhs_.resize(n);
    }

    void step(math::Vector& values) {
        const auto n = rhs_.size();
        if (values.size() != n + 2) {
            throw core::InvalidArgumentError("Inconsistent lognormal mesh size");
        }
        // Discounted far-field values stay fixed between exercise opportunities.
        rhs_.array() = (1.0 - explicit_weight_.array()) * values.segment(1, n).array()
                     + explicit_weight_.array() * ((1.0 - up_) * values.head(n)
                                                 + up_ * values.tail(n)).array();
        rhs_[0] += left_ * values[0];
        rhs_[n - 1] += right_ * values[n + 1];
        values.segment(1, n) = math::solve_tridiagonal(lower_, diagonal_, upper_, rhs_);
    }

private:
    core::Real up_, left_, right_;
    math::Vector explicit_weight_, lower_, upper_, diagonal_, rhs_;
};

// In log relative price x and remaining variance v, u_v = (u_xx - u_x) / 2.
[[nodiscard]]
inline core::Real finite_difference_price(
    const LognormalExerciseGrid& grid,
    core::Size space_steps = 400
) {
    grid.validate();
    if (space_steps < 4 || space_steps % 2 != 0 ||
        space_steps >= static_cast<core::Size>(std::numeric_limits<core::Index>::max())) {
        throw core::InvalidArgumentError("An even number of at least four space steps is required");
    }
    const auto deviation = grid.total_deviation;
    if (deviation == 0.0) {
        return grid.deterministic_price();
    }

    const auto steps = grid.exercise.size() - 1;
    const auto n = static_cast<core::Index>(space_steps);
    // Cover both the cash and asset weighted tails. The initial state is exactly central.
    const auto radius = deviation * (8.0 + 0.5 * deviation);
    const auto dx = radius / (n / 2);
    if (!core::is_finite(radius) || dx == 0.0) {
        throw core::NumericalError("Invalid lognormal mesh spacing");
    }
    const auto ratio = deviation / dx;
    LognormalRollback rollback{dx, math::Vector::Constant(n - 1, ratio * ratio / steps)};

    math::Vector prices(n + 1);
    math::Vector values(n + 1);
    const auto& terminal = *grid.exercise.back();
    for (core::Index j = 0; j <= n; ++j) {
        prices[j] = detail::relative_price((j - n / 2) * dx);
        values[j] = terminal(prices[j]);
    }

    for (core::Size i = steps; i-- > 0;) {
        rollback.step(values);
        if (const auto& payoff = grid.exercise[i]) {
            for (core::Index j = 0; j <= n; ++j) {
                values[j] = std::max(values[j], (*payoff)(prices[j]));
            }
        }
    }
    return values[n / 2];
}

} // namespace nexusq::engines
