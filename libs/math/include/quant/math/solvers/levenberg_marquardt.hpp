#pragma once

#include <algorithm>
#include <cmath>
#include <utility>

#include <Eigen/QR>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/linear_algebra.hpp>
#include <quant/math/linear_algebra/least_squares.hpp>

namespace nexusq::math {

struct LeastSquaresSettings {
    core::Size max_iterations = 100;
    core::Real tolerance = 1e-9;
    core::Real difference_step = 1e-4;
};

struct LeastSquaresResult {
    Vector parameters;
    Vector residuals;
    core::Size iterations;
    core::Real scaled_pivot_ratio = 0.0;
};

// Solve the damped linearization by QR on the augmented system. Scaling
// each column makes the damping insensitive to the units of the parameters.
template <typename Residual>
[[nodiscard]]
inline LeastSquaresResult levenberg_marquardt(
    Residual&& residual, Vector x, LeastSquaresSettings settings = {}
) {
    if (x.size() == 0 || !x.allFinite() || settings.max_iterations == 0 ||
        !core::is_finite(settings.tolerance) || settings.tolerance <= 0.0 ||
        !core::is_finite(settings.difference_step) || settings.difference_step <= 0.0) {
        throw core::InvalidArgumentError("Invalid least squares initial point or settings");
    }
    Vector errors = residual(x);
    const auto n = x.size();
    const auto m = errors.size();
    if (m < n || !errors.allFinite()) {
        throw core::InvalidArgumentError("Least squares requires enough finite observations");
    }
    const auto evaluate = [&](const Vector& point) -> Vector {
        Vector result = residual(point);
        if (result.size() != m) {
            throw core::InvalidArgumentError("Least squares residual dimension changed");
        }
        if (!result.allFinite()) {
            throw core::NumericalError("Non-finite least squares residual");
        }
        return result;
    };

    Matrix system = Matrix::Zero(m + n, n);
    auto jacobian = system.topRows(m);
    Vector rhs = Vector::Zero(m + n);
    auto damping = 1e-3;
    const auto scale = std::sqrt(static_cast<core::Real>(m));
    for (core::Size iteration = 0; iteration <= settings.max_iterations; ++iteration) {
        Vector bumped = x;
        for (core::Index j = 0; j < n; ++j) {
            const auto h = settings.difference_step * std::max(1.0, std::abs(x[j]));
            bumped[j] = x[j] + h;
            const auto high = evaluate(bumped);
            bumped[j] = x[j] - h;
            jacobian.col(j) = (high - evaluate(bumped)) / (2.0 * h);
            bumped[j] = x[j];
        }
        const Vector norms = jacobian.colwise().norm().transpose();
        if (!norms.allFinite() || norms.minCoeff() == 0.0) {
            throw core::NumericalError("Least squares has an insensitive parameter");
        }
        jacobian.array().rowwise() /= norms.transpose().array();
        const auto stationarity = (jacobian.transpose() * errors).cwiseAbs().maxCoeff() / scale;
        if (stationarity <= settings.tolerance) {
            Eigen::ColPivHouseholderQR<Matrix> qr(jacobian);
            qr.setThreshold(std::sqrt(core::constants::machine_epsilon));
            if (qr.rank() != n) {
                throw core::NumericalError("Least squares parameters are not locally identifiable");
            }
            const auto pivots = qr.matrixR().diagonal().cwiseAbs();
            return {std::move(x), std::move(errors), iteration, pivots.minCoeff() / qr.maxPivot()};
        }
        if (iteration == settings.max_iterations) {
            break;
        }

        rhs.head(m) = -errors;
        const auto cost = errors.squaredNorm();
        bool accepted = false;
        while (damping <= 1e14) {
            system.bottomRows(n).diagonal().setConstant(std::sqrt(damping));
            const Vector trial = x + solve_least_squares(system, rhs).cwiseQuotient(norms);
            if (trial.allFinite()) {
                try {
                    auto next = evaluate(trial);
                    if (next.squaredNorm() < cost) {
                        x = trial;
                        errors = std::move(next);
                        damping = std::max(1e-14, damping * 0.25);
                        accepted = true;
                        break;
                    }
                } catch (const core::NumericalError&) {
                    // A shorter trial can return to the function's numerical domain.
                }
            }
            damping *= 10.0;
        }
        if (!accepted) {
            throw core::NumericalError("Least squares failed to find a decreasing step");
        }
    }
    throw core::NumericalError("Least squares exceeded its iteration limit");
}

} // namespace nexusq::math
