#include <cmath>

#include <gtest/gtest.h>

#include <quant/core/errors/exceptions.hpp>
#include <quant/math/solvers/levenberg_marquardt.hpp>

using namespace nexusq::math;

TEST(LevenbergMarquardtTest, RankIsInvariantToParameterUnits) {
    const auto fit = levenberg_marquardt([](const Vector& x) {
        Vector errors(2);
        errors << x[0] - 2.0, 1e-9 * x[1] - 1.0;
        return errors;
    }, Vector::Zero(2));
    EXPECT_NEAR(fit.parameters[0], 2.0, 1e-9);
    EXPECT_NEAR(fit.parameters[1] * 1e-9, 1.0, 1e-9);
    EXPECT_NEAR(fit.scaled_pivot_ratio, 1.0, 1e-14);
}

TEST(LevenbergMarquardtTest, FitsNonlinearResidualsAndRejectsOversizedTrials) {
    const auto fit = levenberg_marquardt([](const Vector& x) {
        if (x[0] > 3.0) {
            throw nexusq::core::NumericalError("Trial outside domain");
        }
        const auto y = std::exp(x[0]);
        Vector errors(3);
        errors << y - 1.0, y - 3.0, 1000.0 * x[1] - 5.0;
        return errors;
    }, (Vector(2) << -2.0, 1.0).finished());
    EXPECT_NEAR(fit.parameters[0], std::log(2.0), 1e-9);
    EXPECT_NEAR(fit.parameters[1], 0.005, 1e-11);
    EXPECT_NEAR(fit.residuals.squaredNorm(), 2.0, 1e-12);
    EXPECT_GT(fit.iterations, 0u);
}

TEST(LevenbergMarquardtTest, RejectsNonIdentifiableFitsAndFailedConvergence) {
    const auto redundant = [](const Vector& x) {
        return Vector::Constant(2, x.sum());
    };
    EXPECT_THROW(static_cast<void>(levenberg_marquardt(redundant, Vector::Zero(2))),
                 nexusq::core::NumericalError);
    EXPECT_THROW(static_cast<void>(levenberg_marquardt(redundant, Vector::Zero(3))),
                 nexusq::core::InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(levenberg_marquardt(
        [](const Vector& x) { return Vector::Constant(1, x[0] * x[0] - 2.0); },
        Vector::Ones(1), {.max_iterations = 1}
    )), nexusq::core::NumericalError);
    EXPECT_THROW(static_cast<void>(levenberg_marquardt(
        redundant, Vector::Zero(2), {.difference_step = 0.0}
    )), nexusq::core::InvalidArgumentError);
}
