#pragma once

#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include <Eigen/QR>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/lognormal/exercise_grid.hpp>
#include <quant/engines/monte_carlo/monte_carlo.hpp>
#include <quant/math/linear_algebra.hpp>
#include <quant/math/random/distributions/normal_distribution.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::engines {

namespace detail {

struct ExerciseDecision {
    DiscountedExercise payoff;
    core::Real deviation;
    std::optional<Eigen::Vector3d> coefficients;

    [[nodiscard]]
    core::Real advance(core::Real log_price, math::NormalDistribution& normal) const {
        return log_price + deviation * (normal.sample() - 0.5 * deviation);
    }

    [[nodiscard]]
    bool exercise(core::Real price, core::Real intrinsic) const {
        if (!coefficients || intrinsic == 0.0) {
            return false;
        }
        const auto x = price - 1.0;
        const auto& c = *coefficients;
        const auto continuation = (c[2] * x + c[1]) * x + c[0];
        if (!core::is_finite(continuation)) {
            throw core::NumericalError("Non-finite continuation estimate");
        }
        return intrinsic > continuation;
    }
};

// Columns are exercise dates. Only training paths need to be stored.
[[nodiscard]]
inline core::Real train_exercise_policy(
    std::vector<ExerciseDecision>& decisions,
    math::NormalDistribution& normal,
    core::Size training_samples
) {
    const auto count = decisions.size() - 1;
    const auto limit = static_cast<core::Size>(std::numeric_limits<core::Index>::max());
    if (training_samples > limit / (count + 3) / sizeof(core::Real)) {
        throw core::InvalidArgumentError("Exercise training grid is too large");
    }
    const auto n = static_cast<core::Index>(training_samples);
    math::Matrix states(n, count);
    math::Vector cash(n);
    for (core::Index path = 0; path < n; ++path) {
        core::Real log_price = 0.0;
        for (core::Size i = 0; i < count; ++i) {
            log_price = decisions[i].advance(log_price, normal);
            states(path, i) = relative_price(log_price);
        }
        const auto& last = decisions.back();
        cash[path] = last.payoff(relative_price(last.advance(log_price, normal)));
    }

    math::Matrix basis(n, 3);
    math::Vector target(n);
    std::vector<core::Index> indices(n);
    for (core::Size i = count; i-- > 0;) {
        auto& decision = decisions[i];
        core::Index rows = 0;
        for (core::Index path = 0; path < n; ++path) {
            const auto price = states(path, i);
            if (decision.payoff(price) > 0.0) {
                const auto x = price - 1.0;
                if (!core::is_finite(x * x)) {
                    throw core::NumericalError("Non-finite regression basis");
                }
                basis.row(rows) << 1.0, x, x * x;
                target[rows] = cash[path];
                indices[rows++] = path;
            }
        }
        if (rows == 0) {
            continue;
        }
        // A sparse or degenerate in-the-money sample only supports a constant fit.
        Eigen::ColPivHouseholderQR<math::Matrix> qr(basis.topRows(rows));
        if (qr.rank() < 3) {
            decision.coefficients = Eigen::Vector3d{target.head(rows).mean(), 0.0, 0.0};
        } else {
            decision.coefficients = qr.solve(target.head(rows));
        }
        for (core::Index row = 0; row < rows; ++row) {
            const auto path = indices[row];
            const auto price = states(path, i);
            const auto intrinsic = decision.payoff(price);
            if (decision.exercise(price, intrinsic)) {
                cash[path] = intrinsic;
            }
        }
    }
    return cash.mean();
}

} // namespace detail

[[nodiscard]]
inline MonteCarloResult longstaff_schwartz_price(
    const LognormalExerciseGrid& grid,
    math::RandomNumberGenerator& generator,
    core::Size samples,
    core::Size training_samples
) {
    grid.validate();
    if (samples < 2 || training_samples < 3) {
        throw core::InvalidArgumentError("Longstaff-Schwartz needs two pricing and three training paths");
    }
    if (grid.total_deviation == 0.0) {
        return {grid.deterministic_price(), 0.0, 0};
    }

    std::vector<detail::ExerciseDecision> decisions;
    const auto steps = grid.exercise.size() - 1;
    // Y is a martingale. By convexity, waiting dominates whenever the
    // terminal affine payoff dominates today's for every positive Y.
    const auto& terminal = *grid.exercise.back();
    const auto can_improve = [&](core::Size i) {
        const auto& payoff = grid.exercise[i];
        return payoff && (payoff->slope > terminal.slope || payoff->intercept > terminal.intercept);
    };
    core::Size previous = 0;
    for (core::Size i = 1; i <= steps; ++i) {
        if (i == steps || can_improve(i)) {
            const auto fraction = static_cast<core::Real>(i - previous) / steps;
            decisions.push_back({*grid.exercise[i], grid.total_deviation * std::sqrt(fraction), {}});
            previous = i;
        }
    }

    math::NormalDistribution normal{generator};
    const auto immediate = can_improve(0) ? (*grid.exercise.front())(1.0) : 0.0;
    if (decisions.size() > 1 || immediate > 0.0) {
        const auto continuation = detail::train_exercise_policy(decisions, normal, training_samples);
        if (immediate > continuation) {
            return {immediate, 0.0, 0};
        }
    }

    MonteCarloStatistics statistics;
    for (core::Size path = 0; path < samples; ++path) {
        core::Real log_price = 0.0;
        for (core::Size i = 0; i < decisions.size(); ++i) {
            const auto& decision = decisions[i];
            log_price = decision.advance(log_price, normal);
            const auto price = detail::relative_price(log_price);
            const auto intrinsic = decision.payoff(price);
            if (i + 1 == decisions.size() || decision.exercise(price, intrinsic)) {
                statistics.add(intrinsic);
                break;
            }
        }
    }
    return statistics.result();
}

} // namespace nexusq::engines
