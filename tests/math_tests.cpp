
#include <gtest/gtest.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <utility>
#include <limits>
#include <stdexcept>
#include <Eigen/Sparse>


#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/linear_algebra.hpp>
#include <quant/math/linear_algebra/cholesky.hpp>
#include <quant/math/solvers/bisection.hpp>
#include <quant/math/solvers/newton_raphson.hpp>
#include <quant/math/solvers/brent.hpp>
#include <quant/math/integration/trapezoidal.hpp>
#include <quant/math/integration/simpson.hpp>
#include <quant/math/integration/gauss_legendre.hpp>
#include <quant/math/integration/adaptive_simpson.hpp>
#include <quant/math/interpolation/linear_interpolation.hpp>
#include <quant/math/interpolation/cubic_spline.hpp>
#include <quant/math/interpolation/pchip.hpp>
#include <quant/math/interpolation/log_linear_interpolation.hpp>
#include <quant/math/interpolation/flat_interpolation.hpp>
#include <quant/math/interpolation/bilinear_interpolation.hpp>
#include <quant/math/random/random_number_generator.hpp>
#include <quant/math/random/pseudo_random_generator.hpp>
#include <quant/math/random/distributions/uniform_distribution.hpp>
#include <quant/math/random/distributions/normal_distribution.hpp>
#include <quant/math/random/distributions/exponential_distribution.hpp>
#include <quant/math/random/distributions/bernoulli_distribution.hpp>
#include <quant/math/random/distributions/binomial_distribution.hpp>
#include <quant/math/random/distributions/geometric_distribution.hpp>
#include <quant/math/random/distributions/poisson_distribution.hpp>
#include <quant/math/random/distributions/gamma_distribution.hpp>
#include <quant/math/random/distributions/chi_squared_distribution.hpp>
#include <quant/math/random/distributions/beta_distribution.hpp>
#include <quant/math/random/distributions/lognormal_distribution.hpp>
#include <quant/math/random/distributions/student_t_distribution.hpp>
#include <quant/math/random/distributions/weibull_distribution.hpp>
#include <quant/math/random/distributions/categorical_distribution.hpp>
#include <quant/math/random/antithetic_sampler.hpp>
#include <quant/math/random/antithetic_normal_sampler.hpp>
#include <quant/math/random/control_variate.hpp>
#include <quant/math/random/stratified_sampler.hpp>
#include <quant/math/random/latin_hypercube_sampler.hpp>
#include <quant/math/random/van_der_corput_sequence.hpp>
#include <quant/math/random/sobol_sequence.hpp>
#include <quant/math/linear_algebra/lu.hpp>
#include <quant/math/linear_algebra/qr.hpp>
#include <quant/math/linear_algebra/ldlt.hpp>
#include <quant/math/linear_algebra/eigen_decomposition.hpp>
#include <quant/math/linear_algebra/svd.hpp>
#include <quant/math/linear_algebra/matrix_inverse.hpp>
#include <quant/math/linear_algebra/determinant.hpp>
#include <quant/math/linear_algebra/matrix_norm.hpp>
#include <quant/math/linear_algebra/linear_solver.hpp>
#include <quant/math/linear_algebra/least_squares.hpp>
#include <quant/math/linear_algebra/tridiagonal_solver.hpp>
#include <quant/math/linear_algebra/sparse_solver.hpp>


using namespace nexusq::math;

TEST(LinearAlgebraTests, VectorOperations) {
    Vector a(2);
    Vector b(2);

    a << 1.0, 2.0;
    b << 3.0, 4.0;

    EXPECT_DOUBLE_EQ(a.dot(b), 11.0);}

TEST(LinearAlgebraTests, MatrixMultiplication) {
    Matrix A(2, 2);
    Matrix B(2, 2);

    A << 1.0, 2.0,
         3.0, 4.0;

    B << 5.0, 6.0,
         7.0, 8.0;

    Matrix C = A * B;

    EXPECT_DOUBLE_EQ(C(0, 0), 19.0);
    EXPECT_DOUBLE_EQ(C(1, 1), 50.0);}

TEST(CholeskyTests, ReconstructsPositiveDefiniteMatrix) {
    Matrix matrix(3, 3);

    matrix << 4.0, 2.0, 2.0,
              2.0, 5.0, 1.0,
              2.0, 1.0, 3.0;

    const Matrix lower = cholesky(matrix);

    EXPECT_TRUE(
        (lower * lower.transpose()).isApprox(matrix, 1e-12)
    );
}

TEST(CholeskyTests, ReturnsLowerTriangularMatrix) {
    Matrix matrix(3, 3);

    matrix << 4.0, 2.0, 2.0,
              2.0, 5.0, 1.0,
              2.0, 1.0, 3.0;

    const Matrix lower = cholesky(matrix);

    EXPECT_NEAR(lower(0, 1), 0.0, 1e-14);
    EXPECT_NEAR(lower(0, 2), 0.0, 1e-14);
    EXPECT_NEAR(lower(1, 2), 0.0, 1e-14);
}

TEST(CholeskyTests, HandlesDiagonalMatrix) {
    Matrix matrix = Matrix::Zero(3, 3);

    matrix.diagonal() << 4.0, 9.0, 16.0;

    const Matrix lower = cholesky(matrix);

    EXPECT_NEAR(lower(0, 0), 2.0, 1e-14);
    EXPECT_NEAR(lower(1, 1), 3.0, 1e-14);
    EXPECT_NEAR(lower(2, 2), 4.0, 1e-14);

    EXPECT_TRUE(
        (lower * lower.transpose()).isApprox(matrix, 1e-12)
    );
}

TEST(CholeskyTests, HandlesOneByOneMatrix) {
    Matrix matrix(1, 1);
    matrix(0, 0) = 25.0;

    const Matrix lower = cholesky(matrix);

    ASSERT_EQ(lower.rows(), 1);
    ASSERT_EQ(lower.cols(), 1);

    EXPECT_DOUBLE_EQ(lower(0, 0), 5.0);
}

TEST(CholeskyTests, RejectsNonSquareMatrix) {
    Matrix matrix(2, 3);
    matrix.setOnes();

    EXPECT_THROW(
        static_cast<void>(cholesky(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(CholeskyTests, RejectsEmptyMatrix) {
    const Matrix matrix(0, 0);

    EXPECT_THROW(
        static_cast<void>(cholesky(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(CholeskyTests, RejectsNonSymmetricMatrix) {
    Matrix matrix(2, 2);

    matrix << 4.0, 1.0,
              2.0, 5.0;

    EXPECT_THROW(
        static_cast<void>(cholesky(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(CholeskyTests, RejectsNonFiniteMatrix) {
    Matrix matrix(2, 2);

    matrix << 4.0, 1.0,
              1.0, std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        static_cast<void>(cholesky(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(CholeskyTests, RejectsNaNEntries) {
    Matrix matrix(2, 2);

    matrix << 4.0, 1.0,
              1.0, std::numeric_limits<double>::quiet_NaN();

    EXPECT_THROW(
        static_cast<void>(cholesky(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(CholeskyTests, RejectsIndefiniteMatrix) {
    Matrix matrix(2, 2);

    matrix << 1.0, 0.0,
              0.0, -1.0;

    EXPECT_THROW(
        static_cast<void>(cholesky(matrix)),
        nexusq::core::NumericalError
    );
}

TEST(CholeskyTests, RejectsSingularMatrix) {
    Matrix matrix(2, 2);

    matrix << 1.0, 0.0,
              0.0, 0.0;

    EXPECT_THROW(
        static_cast<void>(cholesky(matrix)),
        nexusq::core::NumericalError
    );
}

TEST(CholeskyTests, ValidDecomposition) {
    Matrix A(2, 2);
    A << 4.0, 2.0,
         2.0, 3.0;

    Matrix L = cholesky(A);

    EXPECT_NEAR(L(0, 0), 2.0, 1e-12);
    EXPECT_NEAR(L(1, 0), 1.0, 1e-12);
    EXPECT_NEAR(L(1, 1), std::sqrt(2.0), 1e-12);
    EXPECT_DOUBLE_EQ(L(0, 1), 0.0);

    Matrix reconstructed = L * L.transpose();
    EXPECT_TRUE(reconstructed.isApprox(A));}

TEST(CholeskyTests, NonSymmetricMatrix) {
    Matrix A(2, 2);
    A << 1.0, 2.0,
         3.0, 4.0;

    EXPECT_THROW(
        static_cast<void>(cholesky(A)),
        nexusq::core::InvalidArgumentError
    );}

TEST(CholeskyTests, NonPositiveDefiniteMatrix) {
    Matrix A(2, 2);
    A << 1.0, 2.0,
         2.0, 1.0;

    EXPECT_THROW(
        static_cast<void>(cholesky(A)),
        nexusq::core::NumericalError
    );}

TEST(BisectionTests, FindsRoot) {
    const auto function = [](double x) {
        return x * x - 2.0;
    };

    const double root = bisection(function, 1.0, 2.0);

    EXPECT_NEAR(root, std::sqrt(2.0), 1e-12);}

TEST(BisectionTests, RootAtEndpoint) {
    const auto function = [](double x) {
        return x - 1.0;
    };

    EXPECT_DOUBLE_EQ(bisection(function, 1.0, 2.0), 1.0);}

TEST(BisectionTests, PropagatesCallbackException) {
    const auto function = [](double) -> double {
        throw std::domain_error("Function outside its domain");
    };
    EXPECT_THROW(
        static_cast<void>(bisection(function, -1.0, 1.0)),
        std::domain_error
    );
}

TEST(BisectionTests, InvalidInterval) {
    const auto function = [](double x) {
        return x * x + 1.0;
    };

    EXPECT_THROW(
        static_cast<void>(bisection(function, -1.0, 1.0)),
        nexusq::core::InvalidArgumentError
    );}

TEST(NewtonRaphsonTests, FindsRoot) {
    const auto function = [](double x) {
        return x * x - 2.0;
    };

    const auto derivative = [](double x) {
        return 2.0 * x;
    };

    const double root = newton_raphson(
        function,
        derivative,
        1.0
    );

    EXPECT_NEAR(root, std::sqrt(2.0), 1e-12);}

TEST(NewtonRaphsonTests, ZeroDerivative) {
    const auto function = [](double x) {
        return x * x + 1.0;
    };

    const auto derivative = [](double x) {
        return 2.0 * x;
    };

    EXPECT_THROW(
        static_cast<void>(
            newton_raphson(function, derivative, 0.0)
        ),
        nexusq::core::NumericalError
    );}

TEST(BrentTests, FindsRoot) {
    const auto function = [](double x) {
        return x * x - 2.0;
    };

    const double root = brent(function, 1.0, 2.0);

    EXPECT_NEAR(root, std::sqrt(2.0), 1e-12);}

TEST(BrentTests, FindsRootWithoutDerivative) {
    const auto function = [](double x) {
        return std::cos(x) - x;
    };

    const double root = brent(function, 0.0, 1.0);

    EXPECT_NEAR(root, 0.7390851332151607, 1e-12);}

TEST(BrentTests, RootAtEndpoint) {
    const auto function = [](double x) {
        return x - 2.0;
    };

    EXPECT_DOUBLE_EQ(brent(function, 2.0, 3.0), 2.0);}

TEST(BrentTests, InvalidInterval) {
    const auto function = [](double x) {
        return x * x + 1.0;
    };

    EXPECT_THROW(
        static_cast<void>(brent(function, -1.0, 1.0)),
        nexusq::core::InvalidArgumentError
    );}

TEST(TrapezoidalTests, IntegratesPolynomial) {
    const auto function = [](double x) {
        return x * x;
    };

    const double result = trapezoidal(function, 0.0, 1.0, 10000);

    EXPECT_NEAR(result, 1.0 / 3.0, 1e-8);
}

TEST(TrapezoidalTests, IntegratesConstantFunction) {
    const auto function = [](double) {
        return 5.0;
    };

    EXPECT_NEAR(trapezoidal(function, 0.0, 3.0), 15.0, 1e-12);
}

TEST(TrapezoidalTests, SupportsReversedBounds) {
    const auto function = [](double x) {
        return x;
    };

    EXPECT_NEAR(trapezoidal(function, 1.0, 0.0), -0.5, 1e-12);
}

TEST(TrapezoidalTests, ZeroWidthInterval) {
    const auto function = [](double x) {
        return x * x;
    };

    EXPECT_DOUBLE_EQ(trapezoidal(function, 2.0, 2.0), 0.0);}

TEST(TrapezoidalTests, RejectsZeroIntervals) {
    const auto function = [](double x) {
        return x;
    };

    EXPECT_THROW(
        static_cast<void>(trapezoidal(function, 0.0, 1.0, 0)),
        nexusq::core::InvalidArgumentError
    );}

TEST(SimpsonTests, IntegratesCubicPolynomial) {
    const auto function = [](double x) {
        return x * x * x + 2.0 * x * x - x + 1.0;
    };

    // Integral from 0 to 2 = 6
    const double result = simpson(function, 0.0, 2.0, 100);

    EXPECT_NEAR(result, 28.0 / 3.0, 1e-12);}

TEST(SimpsonTests, IntegratesConstantFunction) {
    const auto function = [](double) {
        return 5.0;
    };

    EXPECT_NEAR(simpson(function, 0.0, 3.0), 15.0, 1e-12);
}

TEST(SimpsonTests, SupportsReversedBounds) {
    const auto function = [](double x) {
        return x;
    };

    EXPECT_NEAR(simpson(function, 1.0, 0.0), -0.5, 1e-12);
}

TEST(SimpsonTests, RejectsOddNumberOfIntervals) {
    const auto function = [](double x) {
        return x * x;
    };

    EXPECT_THROW(
        static_cast<void>(simpson(function, 0.0, 1.0, 3)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(SimpsonTests, RejectsZeroIntervals) {
    const auto function = [](double x) {
        return x;
    };

    EXPECT_THROW(
        static_cast<void>(simpson(function, 0.0, 1.0, 0)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(GaussLegendreTests, IntegratesPolynomialExactly) {
    const auto function = [](double x) {
        return x * x * x * x * x;
    };

    const double result = gauss_legendre(function, 0.0, 1.0, 3);

    EXPECT_NEAR(result, 1.0 / 6.0, 1e-14);
}

TEST(GaussLegendreTests, IntegratesConstantFunction) {
    const auto function = [](double) {
        return 5.0;
    };

    EXPECT_NEAR(gauss_legendre(function, 0.0, 3.0, 4), 15.0, 1e-13);
}

TEST(GaussLegendreTests, SupportsOddOrder) {
    const auto function = [](double x) {
        return x * x;
    };

    EXPECT_NEAR(gauss_legendre(function, -1.0, 1.0, 3), 2.0 / 3.0, 1e-14);
}

TEST(GaussLegendreTests, SupportsOrderOne) {
    const auto function = [](double x) {
        return x + 2.0;
    };

    EXPECT_NEAR(gauss_legendre(function, -1.0, 1.0, 1), 4.0, 1e-14);
}

TEST(GaussLegendreTests, SupportsReversedBounds) {
    const auto function = [](double x) {
        return x;
    };

    EXPECT_NEAR(gauss_legendre(function, 1.0, 0.0, 4), -0.5, 1e-14);
}

TEST(GaussLegendreTests, RejectsInvalidOrder) {
    const auto function = [](double x) {
        return x;
    };

    EXPECT_THROW(
        static_cast<void>(gauss_legendre(function, 0.0, 1.0, 0)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(AdaptiveSimpsonTests, IntegratesPolynomial) {
    const auto function = [](double x) {
        return x * x * x * x;
    };

    const double result = adaptive_simpson(function, 0.0, 1.0);

    EXPECT_NEAR(result, 0.2, 1e-10);
}

TEST(AdaptiveSimpsonTests, IntegratesExponential) {
    const auto function = [](double x) {
        return std::exp(x);
    };

    const double result = adaptive_simpson(function, 0.0, 1.0);

    EXPECT_NEAR(result, std::exp(1.0) - 1.0, 1e-10);
}

TEST(AdaptiveSimpsonTests, IntegratesConstantFunction) {
    const auto function = [](double) {
        return 5.0;
    };

    EXPECT_NEAR(adaptive_simpson(function, 0.0, 3.0), 15.0, 1e-12);
}

TEST(AdaptiveSimpsonTests, SupportsReversedBounds) {
    const auto function = [](double x) {
        return x * x;
    };

    EXPECT_NEAR(adaptive_simpson(function, 1.0, 0.0), -1.0 / 3.0, 1e-10);
}

TEST(AdaptiveSimpsonTests, ZeroWidthInterval) {
    const auto function = [](double x) {
        return x * x;
    };

    EXPECT_DOUBLE_EQ(adaptive_simpson(function, 2.0, 2.0), 0.0);
}

TEST(AdaptiveSimpsonTests, RejectsInsufficientDepth) {
    const auto function = [](double x) {
        return x * x * x * x;
    };

    EXPECT_THROW(
        static_cast<void>(
            adaptive_simpson(function, 0.0, 1.0, 1e-16, 0)
        ),
        nexusq::core::NumericalError
    );
}

TEST(LinearInterpolationTests, InterpolatesBetweenPoints) {
    const LinearInterpolation interpolation(
        {0.0, 1.0, 2.0},
        {0.0, 2.0, 4.0}
    );

    EXPECT_DOUBLE_EQ(interpolation(0.5), 1.0);
    EXPECT_DOUBLE_EQ(interpolation(1.5), 3.0);
}

TEST(LinearInterpolationTests, ReturnsExactDataPoints) {
    const LinearInterpolation interpolation(
        {0.0, 1.0, 2.0},
        {3.0, 5.0, 8.0}
    );

    EXPECT_DOUBLE_EQ(interpolation(0.0), 3.0);
    EXPECT_DOUBLE_EQ(interpolation(1.0), 5.0);
    EXPECT_DOUBLE_EQ(interpolation(2.0), 8.0);
}

TEST(LinearInterpolationTests, SupportsNonUniformSpacing) {
    const LinearInterpolation interpolation(
        {0.0, 2.0, 5.0},
        {0.0, 4.0, 10.0}
    );

    EXPECT_DOUBLE_EQ(interpolation(3.5), 7.0);
}

TEST(LinearInterpolationTests, HandlesOppositeExtremeValuesAndCoordinates) {
    const auto max = std::numeric_limits<double>::max();
    const LinearInterpolation values({0.0, 1.0}, {-max, max});
    EXPECT_DOUBLE_EQ(values(0.0), -max);
    EXPECT_DOUBLE_EQ(values(0.5), 0.0);
    EXPECT_DOUBLE_EQ(values(1.0), max);

    const LinearInterpolation coordinates({-max, max}, {0.0, 4.0});
    EXPECT_DOUBLE_EQ(coordinates(0.0), 2.0);
    EXPECT_DOUBLE_EQ(coordinates(max / 2.0), 3.0);
}

TEST(LinearInterpolationTests, RejectsUnrepresentableExtrapolation) {
    const LinearInterpolation interpolation(
        {0.0, 1.0}, {0.0, 2.0}, ExtrapolationPolicy::Linear
    );
    EXPECT_THROW(
        static_cast<void>(interpolation(std::numeric_limits<double>::max())),
        nexusq::core::NumericalError
    );
}

TEST(LinearInterpolationTests, RejectsMismatchedData) {
    EXPECT_THROW(
        LinearInterpolation({0.0, 1.0}, {0.0}),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LinearInterpolationTests, RejectsUnsortedAbscissas) {
    EXPECT_THROW(
        LinearInterpolation({0.0, 2.0, 1.0}, {0.0, 2.0, 1.0}),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LinearInterpolationTests, RejectsOutOfRangeArguments) {
    const LinearInterpolation interpolation(
        {0.0, 1.0},
        {0.0, 1.0}
    );

    EXPECT_THROW(
    static_cast<void>(interpolation(-0.1)),
    nexusq::core::InvalidArgumentError);

    EXPECT_THROW(
        static_cast<void>(interpolation(1.1)),
        nexusq::core::InvalidArgumentError);
}

TEST(LinearInterpolationTests, FlatExtrapolation) {
    const LinearInterpolation interpolation(
        {1.0, 2.0, 3.0},
        {2.0, 5.0, 4.0},
        ExtrapolationPolicy::Flat
    );

    EXPECT_DOUBLE_EQ(interpolation(0.0), 2.0);
    EXPECT_DOUBLE_EQ(interpolation(4.0), 4.0);
}

TEST(LinearInterpolationTests, LinearExtrapolation) {
    const LinearInterpolation interpolation(
        {1.0, 2.0, 3.0},
        {2.0, 5.0, 4.0},
        ExtrapolationPolicy::Linear
    );

    EXPECT_NEAR(interpolation(0.0), -1.0, 1e-12);
    EXPECT_NEAR(interpolation(4.0), 3.0, 1e-12);
}

TEST(LinearInterpolationTests, NoExtrapolationByDefault) {
    const LinearInterpolation interpolation(
        {1.0, 2.0},
        {2.0, 5.0}
    );

    EXPECT_THROW(
        static_cast<void>(interpolation(0.0)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LinearInterpolationTests, RejectsInvalidExtrapolationPolicy) {
    EXPECT_THROW(
        LinearInterpolation(
            {0.0, 1.0},
            {0.0, 1.0},
            static_cast<ExtrapolationPolicy>(99)
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(CubicSplineTests, InterpolatesAllDataPoints) {
    const CubicSpline spline(
        {0.0, 1.0, 2.0, 3.0},
        {0.0, 1.0, 0.0, 1.0}
    );

    EXPECT_NEAR(spline(0.0), 0.0, 1e-12);
    EXPECT_NEAR(spline(1.0), 1.0, 1e-12);
    EXPECT_NEAR(spline(2.0), 0.0, 1e-12);
    EXPECT_NEAR(spline(3.0), 1.0, 1e-12);
}

TEST(CubicSplineTests, ReproducesLinearFunction) {
    const CubicSpline spline(
        {0.0, 1.0, 2.0, 3.0},
        {2.0, 5.0, 8.0, 11.0}
    );

    EXPECT_NEAR(spline(0.5), 3.5, 1e-12);
    EXPECT_NEAR(spline(1.5), 6.5, 1e-12);
    EXPECT_NEAR(spline(2.5), 9.5, 1e-12);
}

TEST(CubicSplineTests, SupportsTwoDataPoints) {
    const CubicSpline spline(
        {0.0, 2.0},
        {1.0, 5.0}
    );

    EXPECT_NEAR(spline(1.0), 3.0, 1e-12);
}

TEST(CubicSplineTests, SupportsNonUniformSpacing) {
    const CubicSpline spline(
        {0.0, 1.0, 3.0},
        {0.0, 1.0, 9.0}
    );

    EXPECT_NEAR(spline(2.0), 4.25, 1e-12);
}

TEST(CubicSplineTests, PreservesCurvatureAcrossScales) {
    // The natural spline through (0,0), (1,1), (2,0) gives 11/16 at 1/2.
    for (const double h : {1e-200, 1.0, 1e200}) {
        const CubicSpline spline({0.0, h, 2.0 * h}, {0.0, 1.0, 0.0});
        EXPECT_DOUBLE_EQ(spline(h / 2.0), 11.0 / 16.0);
        EXPECT_DOUBLE_EQ(spline(h), 1.0);
    }
}

TEST(CubicSplineTests, HandlesLargeOrdinatesAndDetectsOvershootOverflow) {
    const auto max = std::numeric_limits<double>::max();
    const CubicSpline spline({0.0, 1.0, 2.0}, {0.0, max, max});
    EXPECT_DOUBLE_EQ(spline(1.0), max);
    EXPECT_DOUBLE_EQ(spline(0.5), max * (19.0 / 32.0));
    EXPECT_THROW(static_cast<void>(spline(1.5)), nexusq::core::NumericalError);
}

TEST(CubicSplineTests, ChecksOriginalDomainBeforeRescaling) {
    const CubicSpline spline({0.0, 1e300}, {1.0, 2.0});
    EXPECT_THROW(
        static_cast<void>(spline(-1e-200)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(CubicSplineTests, RejectsMismatchedData) {
    EXPECT_THROW(
        CubicSpline({0.0, 1.0}, {0.0}),
        nexusq::core::InvalidArgumentError
    );
}

TEST(CubicSplineTests, RejectsUnsortedAbscissas) {
    EXPECT_THROW(
        CubicSpline({0.0, 2.0, 1.0}, {0.0, 2.0, 1.0}),
        nexusq::core::InvalidArgumentError
    );
}

TEST(CubicSplineTests, RejectsOutOfRangeArguments) {
    const CubicSpline spline(
        {0.0, 1.0, 2.0},
        {0.0, 1.0, 4.0}
    );

    EXPECT_THROW(
        static_cast<void>(spline(-0.1)),
        nexusq::core::InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(spline(2.1)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(CubicSplineTests, FlatExtrapolation) {
    const CubicSpline interpolation(
        {0.0, 1.0, 2.0},
        {0.0, 1.0, 4.0},
        ExtrapolationPolicy::Flat
    );

    EXPECT_DOUBLE_EQ(interpolation(-1.0), 0.0);
    EXPECT_DOUBLE_EQ(interpolation(3.0), 4.0);
}

TEST(CubicSplineTests, LinearExtrapolation) {
    const CubicSpline interpolation(
        {0.0, 1.0, 2.0},
        {0.0, 1.0, 4.0},
        ExtrapolationPolicy::Linear
    );

    EXPECT_NEAR(interpolation(-1.0), -0.5, 1e-12);
    EXPECT_NEAR(interpolation(3.0), 7.5, 1e-12);
}

TEST(CubicSplineTests, RejectsInvalidExtrapolationPolicy) {
    EXPECT_THROW(
        CubicSpline(
            {0.0, 1.0},
            {0.0, 1.0},
            static_cast<ExtrapolationPolicy>(99)
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(PchipTests, ReproducesLinearFunction) {
    const PchipInterpolation interpolation(
        {0.0, 1.0, 2.0, 3.0},
        {2.0, 5.0, 8.0, 11.0}
    );

    EXPECT_NEAR(interpolation(0.5), 3.5, 1e-12);
    EXPECT_NEAR(interpolation(1.5), 6.5, 1e-12);
    EXPECT_NEAR(interpolation(2.5), 9.5, 1e-12);
}

TEST(PchipTests, PassesThroughDataPoints) {
    const PchipInterpolation interpolation(
        {0.0, 1.0, 2.0, 3.0},
        {0.0, 1.0, 1.5, 3.0}
    );

    EXPECT_NEAR(interpolation(0.0), 0.0, 1e-12);
    EXPECT_NEAR(interpolation(1.0), 1.0, 1e-12);
    EXPECT_NEAR(interpolation(2.0), 1.5, 1e-12);
    EXPECT_NEAR(interpolation(3.0), 3.0, 1e-12);
}

TEST(PchipTests, PreservesMonotonicity) {
    const PchipInterpolation interpolation(
        {0.0, 1.0, 2.0, 3.0},
        {0.0, 1.0, 1.5, 3.0}
    );

    for (int i = 0; i <= 30; ++i) {
        const double value = interpolation(i / 10.0);

        EXPECT_GE(value, 0.0);
        EXPECT_LE(value, 3.0);
    }

    for (int i = 0; i < 30; ++i) {
        EXPECT_LE(
            interpolation(i / 10.0),
            interpolation((i + 1) / 10.0)
        );
    }
}

TEST(PchipTests, SupportsNonUniformSpacing) {
    const PchipInterpolation interpolation(
        {0.0, 1.0, 3.0},
        {0.0, 1.0, 3.0}
    );

    EXPECT_NEAR(interpolation(2.0), 2.0, 1e-12);
}

TEST(PchipTests, SupportsTwoDataPoints) {
    const PchipInterpolation interpolation(
        {0.0, 2.0},
        {1.0, 5.0}
    );

    EXPECT_NEAR(interpolation(1.0), 3.0, 1e-12);
}

TEST(PchipTests, HandlesFlatSegments) {
    const PchipInterpolation interpolation(
        {0.0, 1.0, 2.0, 3.0},
        {1.0, 2.0, 2.0, 3.0}
    );

    EXPECT_NEAR(interpolation(1.5), 2.0, 1e-12);
}

TEST(PchipTests, HandlesExtremeLinearData) {
    const auto max = std::numeric_limits<double>::max();
    const PchipInterpolation two_points({0.0, 1.0}, {-max, max});
    EXPECT_DOUBLE_EQ(two_points(0.5), 0.0);

    const PchipInterpolation three_points({-max, 0.0, max}, {-max, 0.0, max});
    EXPECT_DOUBLE_EQ(three_points(-max / 2.0), -max / 2.0);
    EXPECT_DOUBLE_EQ(three_points(0.0), 0.0);
    EXPECT_DOUBLE_EQ(three_points(max / 2.0), max / 2.0);
}

TEST(PchipTests, PreservesSmallNonzeroSlopes) {
    const PchipInterpolation interpolation(
        {0.0, 1.0, 2.0, 3.0}, {0.0, 1e-308, 2e-308, 1.0}
    );
    EXPECT_DOUBLE_EQ(interpolation(0.5), 0.5e-308);
}

TEST(PchipTests, UsesWeightedHarmonicMeanOnUnevenIntervals) {
    const PchipInterpolation forward({0.0, 1.0, 3.0}, {0.0, 1.0, 5.0});
    const PchipInterpolation reversed({0.0, 2.0, 3.0}, {5.0, 1.0, 0.0});

    // The slopes on the unit interval are 2/3 and 9/7.
    constexpr double midpoint = 0.5 + (2.0 / 3.0 - 9.0 / 7.0) / 8.0;
    EXPECT_DOUBLE_EQ(forward(0.5), midpoint);
    EXPECT_DOUBLE_EQ(reversed(2.5), midpoint);
}

TEST(PchipTests, ChecksOriginalDomainBeforeRescaling) {
    const PchipInterpolation interpolation({-1e300, 0.0}, {1.0, 2.0});
    EXPECT_THROW(
        static_cast<void>(interpolation(1e-200)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(PchipTests, RejectsMismatchedData) {
    EXPECT_THROW(
        PchipInterpolation({0.0, 1.0}, {0.0}),
        nexusq::core::InvalidArgumentError
    );
}

TEST(PchipTests, RejectsUnsortedAbscissas) {
    EXPECT_THROW(
        PchipInterpolation(
            {0.0, 2.0, 1.0},
            {0.0, 2.0, 1.0}
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(PchipTests, RejectsOutOfRangeArguments) {
    const PchipInterpolation interpolation(
        {0.0, 1.0, 2.0},
        {0.0, 1.0, 4.0}
    );

    EXPECT_THROW(
        static_cast<void>(interpolation(-0.1)),
        nexusq::core::InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(interpolation(2.1)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(PchipTests, FlatExtrapolation) {
    const PchipInterpolation interpolation(
        {0.0, 1.0, 2.0},
        {0.0, 1.0, 4.0},
        ExtrapolationPolicy::Flat
    );

    EXPECT_DOUBLE_EQ(interpolation(-1.0), 0.0);
    EXPECT_DOUBLE_EQ(interpolation(3.0), 4.0);
}

TEST(PchipTests, LinearExtrapolation) {
    const PchipInterpolation interpolation(
        {0.0, 1.0, 2.0},
        {0.0, 1.0, 4.0},
        ExtrapolationPolicy::Linear
    );

    EXPECT_NEAR(interpolation(-1.0), 0.0, 1e-12);
    EXPECT_NEAR(interpolation(3.0), 8.0, 1e-12);
}

TEST(PchipTests, RejectsInvalidExtrapolationPolicy) {
    EXPECT_THROW(
        PchipInterpolation(
            {0.0, 1.0},
            {0.0, 1.0},
            static_cast<ExtrapolationPolicy>(99)
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LogLinearInterpolationTests, InterpolatesGeometrically) {
    const LogLinearInterpolation interpolation(
        {0.0, 2.0},
        {1.0, 9.0}
    );

    EXPECT_NEAR(interpolation(1.0), 3.0, 1e-12);
}

TEST(LogLinearInterpolationTests, ReturnsExactDataPoints) {
    const LogLinearInterpolation interpolation(
        {0.0, 1.0, 2.0},
        {0.25, 0.5, 1.0}
    );

    EXPECT_NEAR(interpolation(0.0), 0.25, 1e-12);
    EXPECT_NEAR(interpolation(1.0), 0.5, 1e-12);
    EXPECT_NEAR(interpolation(2.0), 1.0, 1e-12);
}

TEST(LogLinearInterpolationTests, SupportsNonUniformSpacing) {
    const LogLinearInterpolation interpolation(
        {0.0, 1.0, 3.0},
        {1.0, 2.0, 8.0}
    );

    EXPECT_NEAR(interpolation(2.0), 4.0, 1e-12);
}

TEST(LogLinearInterpolationTests, PreservesPositivity) {
    const LogLinearInterpolation interpolation(
        {0.0, 1.0, 2.0},
        {0.01, 0.5, 10.0}
    );

    for (int i = 0; i <= 20; ++i) {
        EXPECT_GT(interpolation(i / 10.0), 0.0);
    }
}

TEST(LogLinearInterpolationTests, RejectsNonPositiveValues) {
    EXPECT_THROW(
        LogLinearInterpolation({0.0, 1.0}, {1.0, 0.0}),
        nexusq::core::InvalidArgumentError
    );

    EXPECT_THROW(
        LogLinearInterpolation({0.0, 1.0}, {1.0, -1.0}),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LogLinearInterpolationTests, RejectsMismatchedData) {
    EXPECT_THROW(
        LogLinearInterpolation({0.0, 1.0}, {1.0}),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LogLinearInterpolationTests, RejectsOutOfRangeArguments) {
    const LogLinearInterpolation interpolation(
        {0.0, 1.0},
        {1.0, 2.0}
    );

    EXPECT_THROW(
        static_cast<void>(interpolation(-0.1)),
        nexusq::core::InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(interpolation(1.1)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(FlatInterpolationTests, UsesLeftValues) {
    const FlatInterpolation interpolation(
        {1.0, 2.0, 3.0},
        {2.0, 5.0, 4.0},
        FlatInterpolationMethod::Left
    );

    EXPECT_DOUBLE_EQ(interpolation(1.5), 2.0);
    EXPECT_DOUBLE_EQ(interpolation(2.5), 5.0);
}

TEST(FlatInterpolationTests, UsesRightValues) {
    const FlatInterpolation interpolation(
        {1.0, 2.0, 3.0},
        {2.0, 5.0, 4.0},
        FlatInterpolationMethod::Right
    );

    EXPECT_DOUBLE_EQ(interpolation(1.5), 5.0);
    EXPECT_DOUBLE_EQ(interpolation(2.5), 4.0);
}

TEST(FlatInterpolationTests, ReturnsExactDataPoints) {
    const FlatInterpolation interpolation(
        {1.0, 2.0, 3.0},
        {2.0, 5.0, 4.0},
        FlatInterpolationMethod::Left
    );

    EXPECT_DOUBLE_EQ(interpolation(1.0), 2.0);
    EXPECT_DOUBLE_EQ(interpolation(2.0), 5.0);
    EXPECT_DOUBLE_EQ(interpolation(3.0), 4.0);
}

TEST(FlatInterpolationTests, FlatExtrapolation) {
    const FlatInterpolation interpolation(
        {1.0, 2.0, 3.0},
        {2.0, 5.0, 4.0},
        FlatInterpolationMethod::Left,
        ExtrapolationPolicy::Flat
    );

    EXPECT_DOUBLE_EQ(interpolation(0.0), 2.0);
    EXPECT_DOUBLE_EQ(interpolation(4.0), 4.0);
}

TEST(FlatInterpolationTests, RejectsExtrapolationByDefault) {
    const FlatInterpolation interpolation(
        {1.0, 2.0},
        {2.0, 5.0}
    );

    EXPECT_THROW(
        static_cast<void>(interpolation(0.0)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(FlatInterpolationTests, RejectsLinearExtrapolation) {
    EXPECT_THROW(
        FlatInterpolation(
            {0.0, 1.0},
            {0.0, 1.0},
            FlatInterpolationMethod::Left,
            ExtrapolationPolicy::Linear
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(FlatInterpolationTests, RejectsInvalidMethod) {
    EXPECT_THROW(
        FlatInterpolation(
            {0.0, 1.0},
            {0.0, 1.0},
            static_cast<FlatInterpolationMethod>(99)
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(FlatInterpolationTests, RejectsNonFiniteArgument) {
    const FlatInterpolation interpolation(
        {0.0, 1.0},
        {0.0, 1.0}
    );

    EXPECT_THROW(
        static_cast<void>(
            interpolation(std::numeric_limits<double>::infinity())
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LogLinearInterpolationTests, FlatExtrapolation) {
    const LogLinearInterpolation interpolation(
        {1.0, 2.0, 3.0},
        {2.0, 4.0, 8.0},
        ExtrapolationPolicy::Flat
    );

    EXPECT_DOUBLE_EQ(interpolation(0.0), 2.0);
    EXPECT_DOUBLE_EQ(interpolation(4.0), 8.0);
}

TEST(LogLinearInterpolationTests, LinearExtrapolation) {
    const LogLinearInterpolation interpolation(
        {1.0, 2.0, 3.0},
        {2.0, 4.0, 8.0},
        ExtrapolationPolicy::Linear
    );

    EXPECT_NEAR(interpolation(0.0), 1.0, 1e-12);
    EXPECT_NEAR(interpolation(4.0), 16.0, 1e-12);
}

TEST(LogLinearInterpolationTests, RejectsExtrapolationByDefault) {
    const LogLinearInterpolation interpolation(
        {1.0, 2.0},
        {2.0, 4.0}
    );

    EXPECT_THROW(
        static_cast<void>(interpolation(0.0)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LogLinearInterpolationTests, RejectsInvalidExtrapolationPolicy) {
    EXPECT_THROW(
        LogLinearInterpolation(
            {1.0, 2.0},
            {2.0, 4.0},
            static_cast<ExtrapolationPolicy>(99)
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(BilinearInterpolationTests, InterpolatesBilinearFunction) {
    const BilinearInterpolation interpolation(
        {0.0, 2.0},
        {0.0, 2.0},
        {
            {1.0, 5.0},
            {4.0, 8.0}
        }
    );

    EXPECT_DOUBLE_EQ(interpolation(1.0, 1.0), 4.5);
}

TEST(BilinearInterpolationTests, ReproducesLinearFunction) {
    const BilinearInterpolation interpolation(
        {0.0, 1.0, 2.0},
        {0.0, 1.0, 2.0},
        {
            {2.0, 4.0, 6.0},
            {5.0, 7.0, 9.0},
            {8.0, 10.0, 12.0}
        }
    );

    EXPECT_DOUBLE_EQ(interpolation(0.5, 0.5), 4.5);
    EXPECT_DOUBLE_EQ(interpolation(1.5, 1.5), 9.5);
}

TEST(BilinearInterpolationTests, SupportsNonUniformGrid) {
    const BilinearInterpolation interpolation(
        {0.0, 2.0, 5.0},
        {0.0, 4.0},
        {
            {0.0, 2.0, 5.0},
            {4.0, 6.0, 9.0}
        }
    );

    EXPECT_DOUBLE_EQ(interpolation(3.5, 2.0), 5.5);
}

TEST(BilinearInterpolationTests, ReturnsExactGridPoints) {
    const BilinearInterpolation interpolation(
        {0.0, 1.0},
        {0.0, 1.0},
        {
            {1.0, 2.0},
            {3.0, 4.0}
        }
    );

    EXPECT_EQ(interpolation.x_coordinates(), (std::vector<double>{0.0, 1.0}));
    EXPECT_DOUBLE_EQ(interpolation(0.0, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(interpolation(1.0, 0.0), 2.0);
    EXPECT_DOUBLE_EQ(interpolation(0.0, 1.0), 3.0);
    EXPECT_DOUBLE_EQ(interpolation(1.0, 1.0), 4.0);
}

TEST(BilinearInterpolationTests, HandlesExtremeGridOnBothAxes) {
    const auto max = std::numeric_limits<double>::max();
    const BilinearInterpolation interpolation(
        {-max, max}, {-max, max}, {{-max, max}, {max, -max}}
    );
    EXPECT_DOUBLE_EQ(interpolation(-max, -max), -max);
    EXPECT_DOUBLE_EQ(interpolation(max, max), -max);
    EXPECT_DOUBLE_EQ(interpolation(0.0, -max), 0.0);
    EXPECT_DOUBLE_EQ(interpolation(max, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(interpolation(0.0, 0.0), 0.0);
}

TEST(BilinearInterpolationTests, IgnoresUnusedRowDuringExtrapolation) {
    const auto max = std::numeric_limits<double>::max();
    const BilinearInterpolation interpolation(
        {0.0, 1.0}, {0.0, 1.0}, {{1.0, 2.0}, {0.0, max}},
        ExtrapolationPolicy::Linear
    );
    EXPECT_DOUBLE_EQ(interpolation(2.0, 0.0), 3.0);
    EXPECT_THROW(
        static_cast<void>(interpolation(2.0, 1.0)),
        nexusq::core::NumericalError
    );
}

TEST(BilinearInterpolationTests, RejectsOutOfRangeArguments) {
    const BilinearInterpolation interpolation(
        {0.0, 1.0},
        {0.0, 1.0},
        {
            {1.0, 2.0},
            {3.0, 4.0}
        }
    );

    EXPECT_THROW(
        static_cast<void>(interpolation(-0.1, 0.5)),
        nexusq::core::InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(interpolation(0.5, 1.1)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(BilinearInterpolationTests, RejectsInvalidGridDimensions) {
    EXPECT_THROW(
        BilinearInterpolation(
            {0.0, 1.0},
            {0.0, 1.0},
            {{1.0, 2.0}}
        ),
        nexusq::core::InvalidArgumentError
    );

    EXPECT_THROW(
        BilinearInterpolation(
            {0.0, 1.0},
            {0.0, 1.0},
            {
                {1.0, 2.0},
                {3.0}
            }
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(BilinearInterpolationTests, RejectsNonFiniteValues) {
    EXPECT_THROW(
        BilinearInterpolation(
            {0.0, 1.0},
            {0.0, 1.0},
            {
                {1.0, 2.0},
                {3.0, std::numeric_limits<double>::infinity()}
            }
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(BilinearInterpolationTests, FlatExtrapolation) {
    const BilinearInterpolation interpolation(
        {0.0, 1.0, 2.0},
        {0.0, 1.0, 2.0},
        {
            {2.0, 4.0, 6.0},
            {5.0, 7.0, 9.0},
            {8.0, 10.0, 12.0}
        },
        ExtrapolationPolicy::Flat
    );

    EXPECT_DOUBLE_EQ(interpolation(-1.0, 0.5), 3.5);
    EXPECT_DOUBLE_EQ(interpolation(0.5, 3.0), 9.0);
    EXPECT_DOUBLE_EQ(interpolation(-1.0, 3.0), 8.0);
}

TEST(BilinearInterpolationTests, LinearExtrapolation) {
    const BilinearInterpolation interpolation(
        {0.0, 1.0, 2.0},
        {0.0, 1.0, 2.0},
        {
            {2.0, 4.0, 6.0},
            {5.0, 7.0, 9.0},
            {8.0, 10.0, 12.0}
        },
        ExtrapolationPolicy::Linear
    );

    EXPECT_NEAR(interpolation(-1.0, 0.5), 1.5, 1e-12);
    EXPECT_NEAR(interpolation(0.5, 3.0), 12.0, 1e-12);
    EXPECT_NEAR(interpolation(-1.0, 3.0), 9.0, 1e-12);
}

TEST(BilinearInterpolationTests, RejectsInvalidExtrapolationPolicy) {
    EXPECT_THROW(
        BilinearInterpolation(
            {0.0, 1.0},
            {0.0, 1.0},
            {
                {1.0, 2.0},
                {3.0, 4.0}
            },
            static_cast<ExtrapolationPolicy>(99)
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(RandomNumberGeneratorTests, SupportsPolymorphicUsage) {
    PseudoRandomGenerator generator(42);
    RandomNumberGenerator& rng = generator;

    PseudoRandomGenerator reference(42);

    EXPECT_EQ(rng.next_uint64(), reference.next_uint64());
    EXPECT_DOUBLE_EQ(rng.uniform(), reference.uniform());
}

TEST(PseudoRandomGeneratorTests, ProducesDeterministicSequence) {
    PseudoRandomGenerator first(42);
    PseudoRandomGenerator second(42);

    for (int i = 0; i < 100; ++i) {
        EXPECT_EQ(first.next_uint64(), second.next_uint64());
    }
}

TEST(PseudoRandomGeneratorTests, DifferentSeedsProduceDifferentSequences) {
    PseudoRandomGenerator first(42);
    PseudoRandomGenerator second(123);

    EXPECT_NE(first.next_uint64(), second.next_uint64());
}

TEST(PseudoRandomGeneratorTests, SeedResetsSequence) {
    PseudoRandomGenerator generator(42);

    const auto first = generator.next_uint64();

    generator.seed(42);

    EXPECT_EQ(generator.next_uint64(), first);
}

TEST(PseudoRandomGeneratorTests, UniformValuesAreInUnitInterval) {
    PseudoRandomGenerator generator(42);

    for (int i = 0; i < 10000; ++i) {
        const nexusq::core::Real value = generator.uniform();

        EXPECT_GE(value, 0.0);
        EXPECT_LT(value, 1.0);
    }
}

TEST(RandomNumberGeneratorTests, DistributionErrorsShareNexusQBase) {
    PseudoRandomGenerator generator(42);
    EXPECT_THROW(GammaDistribution(generator, -1.0), nexusq::core::NexusQError);
    EXPECT_THROW(PoissonDistribution(generator, -1.0), nexusq::core::NexusQError);
    EXPECT_THROW(
        CategoricalDistribution(generator, {0.0, 0.0}),
        nexusq::core::NexusQError
    );
}

TEST(UniformDistributionTests, SamplesWithinBounds) {
    PseudoRandomGenerator generator(42);
    UniformDistribution distribution(generator, 2.0, 5.0);

    for (int i = 0; i < 10000; ++i) {
        const auto value = distribution.sample();

        EXPECT_GE(value, 2.0);
        EXPECT_LT(value, 5.0);
    }
}

TEST(UniformDistributionTests, ReproducesSequenceWithSameSeed) {
    PseudoRandomGenerator firstGenerator(42);
    PseudoRandomGenerator secondGenerator(42);

    UniformDistribution first(firstGenerator, -1.0, 1.0);
    UniformDistribution second(secondGenerator, -1.0, 1.0);

    for (int i = 0; i < 100; ++i) {
        EXPECT_DOUBLE_EQ(first.sample(), second.sample());
    }
}

TEST(UniformDistributionTests, RejectsInvalidBounds) {
    PseudoRandomGenerator generator(42);

    EXPECT_THROW(
        UniformDistribution(generator, 5.0, 2.0),
        nexusq::core::InvalidArgumentError
    );

    EXPECT_THROW(
        UniformDistribution(generator, 2.0, 2.0),
        nexusq::core::InvalidArgumentError
    );
}

TEST(UniformDistributionTests, RejectsNonFiniteBounds) {
    PseudoRandomGenerator generator(42);
    const auto infinity = std::numeric_limits<double>::infinity();
    const auto nan = std::numeric_limits<double>::quiet_NaN();

    EXPECT_THROW(
        UniformDistribution(generator, -infinity, 1.0),
        nexusq::core::InvalidArgumentError
    );
    EXPECT_THROW(
        UniformDistribution(generator, 0.0, infinity),
        nexusq::core::InvalidArgumentError
    );
    EXPECT_THROW(
        UniformDistribution(generator, nan, 1.0),
        nexusq::core::InvalidArgumentError
    );
    EXPECT_THROW(
        UniformDistribution(generator, 0.0, nan),
        nexusq::core::InvalidArgumentError
    );
}

TEST(UniformDistributionTests, SupportsExtremeAndAdjacentBounds) {
    PseudoRandomGenerator generator(42);
    const auto max = std::numeric_limits<double>::max();
    UniformDistribution wide(generator, -max, max);
    UniformDistribution narrow(generator, 1.0, std::nextafter(1.0, 2.0));

    for (int i = 0; i < 32; ++i) {
        const auto value = wide.sample();
        ASSERT_GE(value, -max);
        ASSERT_LT(value, max);
        ASSERT_EQ(narrow.sample(), 1.0);
    }
}

TEST(NormalDistributionTests, ReseedingRestartsAllSharedDistributions) {
    PseudoRandomGenerator generator(42);
    RandomNumberGenerator& rng = generator;
    NormalDistribution first(rng);
    NormalDistribution second(rng, 3.0, 2.0);
    const auto a = first.sample();
    const auto b = second.sample();

    rng.seed(42);
    EXPECT_DOUBLE_EQ(first.sample(), a);
    EXPECT_DOUBLE_EQ(second.sample(), b);

    PseudoRandomGenerator reference(123);
    NormalDistribution expected(reference);
    rng.seed(123);
    EXPECT_DOUBLE_EQ(first.sample(), expected.sample());
    EXPECT_DOUBLE_EQ(first.sample(), expected.sample());
    EXPECT_EQ(rng.next_uint64(), reference.next_uint64());
}

TEST(NormalDistributionTests, ReproducesSequenceWithSameSeed) {
    PseudoRandomGenerator firstGenerator(42);
    PseudoRandomGenerator secondGenerator(42);

    NormalDistribution first(firstGenerator);
    NormalDistribution second(secondGenerator);

    for (int i = 0; i < 100; ++i) {
        EXPECT_DOUBLE_EQ(first.sample(), second.sample());
    }
}

TEST(NormalDistributionTests, ProducesExpectedMeanAndVariance) {
    PseudoRandomGenerator generator(42);
    NormalDistribution distribution(generator, 3.0, 2.0);

    constexpr int sampleCount = 100000;
    double sum = 0.0;
    double sumSquared = 0.0;

    for (int i = 0; i < sampleCount; ++i) {
        const double value = distribution.sample();
        sum += value;
        sumSquared += value * value;
    }

    const double sampleMean = sum / sampleCount;
    const double sampleVariance =
        sumSquared / sampleCount - sampleMean * sampleMean;

    EXPECT_NEAR(sampleMean, 3.0, 0.03);
    EXPECT_NEAR(sampleVariance, 4.0, 0.08);
}

TEST(NormalDistributionTests, SupportsZeroStandardDeviation) {
    PseudoRandomGenerator generator(42);
    NormalDistribution distribution(generator, 5.0, 0.0);

    for (int i = 0; i < 100; ++i) {
        EXPECT_DOUBLE_EQ(distribution.sample(), 5.0);
    }
}

TEST(NormalDistributionTests, RejectsInvalidParameters) {
    PseudoRandomGenerator generator(42);

    EXPECT_THROW(
        NormalDistribution(generator, 0.0, -1.0),
        nexusq::core::InvalidArgumentError
    );

    EXPECT_THROW(
        NormalDistribution(generator, 0.0,
                           std::numeric_limits<double>::infinity()),
        nexusq::core::InvalidArgumentError
    );
}

TEST(ExponentialDistributionTests, ProducesNonNegativeSamples) {
    PseudoRandomGenerator generator(42);
    ExponentialDistribution distribution(generator, 2.0);

    for (int i = 0; i < 10000; ++i) {
        EXPECT_GE(distribution.sample(), 0.0);
    }
}

TEST(ExponentialDistributionTests, ReproducesSequenceWithSameSeed) {
    PseudoRandomGenerator firstGenerator(42);
    PseudoRandomGenerator secondGenerator(42);

    ExponentialDistribution first(firstGenerator, 2.0);
    ExponentialDistribution second(secondGenerator, 2.0);

    for (int i = 0; i < 100; ++i) {
        EXPECT_DOUBLE_EQ(first.sample(), second.sample());
    }
}

TEST(ExponentialDistributionTests, ProducesExpectedMeanAndVariance) {
    PseudoRandomGenerator generator(42);
    ExponentialDistribution distribution(generator, 2.0);

    constexpr int sampleCount = 100000;
    double sum = 0.0;
    double sumSquared = 0.0;

    for (int i = 0; i < sampleCount; ++i) {
        const double value = distribution.sample();
        sum += value;
        sumSquared += value * value;
    }

    const double sampleMean = sum / sampleCount;
    const double sampleVariance =
        sumSquared / sampleCount - sampleMean * sampleMean;

    EXPECT_NEAR(sampleMean, 0.5, 0.01);
    EXPECT_NEAR(sampleVariance, 0.25, 0.01);
}

TEST(ExponentialDistributionTests, RejectsInvalidRate) {
    PseudoRandomGenerator generator(42);

    EXPECT_THROW(
        ExponentialDistribution(generator, 0.0),
        nexusq::core::InvalidArgumentError
    );

    EXPECT_THROW(
        ExponentialDistribution(generator, -1.0),
        nexusq::core::InvalidArgumentError
    );
}

TEST(BernoulliDistributionTests, ProducesOnlyZeroOrOne) {
    PseudoRandomGenerator generator(42);
    BernoulliDistribution distribution(generator, 0.3);

    for (int i = 0; i < 10000; ++i) {
        const bool value = distribution.sample();
        EXPECT_TRUE(value == false || value == true);
    }
}

TEST(BernoulliDistributionTests, EstimatesExpectedProbability) {
    PseudoRandomGenerator generator(42);
    BernoulliDistribution distribution(generator, 0.3);

    constexpr int sampleCount = 100000;
    int successes = 0;

    for (int i = 0; i < sampleCount; ++i) {
        if (distribution.sample()) {
            ++successes;
        }
    }

    const double estimatedProbability =
        static_cast<double>(successes) / sampleCount;

    EXPECT_NEAR(estimatedProbability, 0.3, 0.005);
}

TEST(BernoulliDistributionTests, HandlesBoundaryProbabilities) {
    PseudoRandomGenerator generator(42);

    BernoulliDistribution alwaysFalse(generator, 0.0);
    BernoulliDistribution alwaysTrue(generator, 1.0);

    for (int i = 0; i < 100; ++i) {
        EXPECT_FALSE(alwaysFalse.sample());
        EXPECT_TRUE(alwaysTrue.sample());
    }
}

TEST(BernoulliDistributionTests, RejectsInvalidProbabilities) {
    PseudoRandomGenerator generator(42);

    EXPECT_THROW(
        BernoulliDistribution(generator, -0.1),
        nexusq::core::InvalidArgumentError
    );

    EXPECT_THROW(
        BernoulliDistribution(generator, 1.1),
        nexusq::core::InvalidArgumentError
    );

    EXPECT_THROW(
        BernoulliDistribution(generator,
            std::numeric_limits<double>::quiet_NaN()),
        nexusq::core::InvalidArgumentError
    );
}

TEST(BinomialDistributionTests, EstimatesExpectedMean) {
    PseudoRandomGenerator generator(42);
    BinomialDistribution distribution(generator, 100, 0.3);

    constexpr int count = 100000;
    double sum = 0.0;

    for (int i = 0; i < count; ++i) {
        sum += distribution.sample();
    }

    EXPECT_NEAR(sum / count, 30.0, 0.1);
}

TEST(GeometricDistributionTests, EstimatesExpectedMean) {
    PseudoRandomGenerator generator(42);
    GeometricDistribution distribution(generator, 0.25);

    constexpr int count = 100000;
    double sum = 0.0;

    for (int i = 0; i < count; ++i) {
        sum += distribution.sample();
    }

    EXPECT_NEAR(sum / count, 3.0, 0.1);
}

TEST(PoissonDistributionTests, EstimatesExpectedMean) {
    PseudoRandomGenerator generator(42);
    PoissonDistribution distribution(generator, 4.0);

    constexpr int count = 100000;
    double sum = 0.0;

    for (int i = 0; i < count; ++i) {
        sum += distribution.sample();
    }

    EXPECT_NEAR(sum / count, 4.0, 0.03);
}

TEST(GammaDistributionTests, EstimatesExpectedMean) {
    PseudoRandomGenerator generator(42);
    GammaDistribution distribution(generator, 2.0, 3.0);

    constexpr int count = 100000;
    double sum = 0.0;

    for (int i = 0; i < count; ++i) {
        sum += distribution.sample();
    }

    EXPECT_NEAR(sum / count, 6.0, 0.05);
}

TEST(ChiSquaredDistributionTests, EstimatesExpectedMean) {
    PseudoRandomGenerator generator(42);
    ChiSquaredDistribution distribution(generator, 5.0);

    constexpr int count = 100000;
    double sum = 0.0;

    for (int i = 0; i < count; ++i) {
        sum += distribution.sample();
    }

    EXPECT_NEAR(sum / count, 5.0, 0.05);
}

TEST(BetaDistributionTests, SamplesWithinUnitInterval) {
    PseudoRandomGenerator generator(42);
    BetaDistribution distribution(generator, 2.0, 5.0);

    for (int i = 0; i < 10000; ++i) {
        const auto value = distribution.sample();
        EXPECT_GE(value, 0.0);
        EXPECT_LE(value, 1.0);
    }
}

TEST(BetaDistributionTests, RejectsInvalidShapes) {
    PseudoRandomGenerator generator(42);
    const auto infinity = std::numeric_limits<double>::infinity();
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(
        BetaDistribution(generator, 0.0, 1.0),
        nexusq::core::InvalidArgumentError
    );
    EXPECT_THROW(
        BetaDistribution(generator, 1.0, -1.0),
        nexusq::core::InvalidArgumentError
    );
    EXPECT_THROW(
        BetaDistribution(generator, infinity, 1.0),
        nexusq::core::InvalidArgumentError
    );
    EXPECT_THROW(
        BetaDistribution(generator, 1.0, nan),
        nexusq::core::InvalidArgumentError
    );
}

TEST(BetaDistributionTests, HandlesShapesWhoseSumOverflows) {
    PseudoRandomGenerator generator(42);
    const auto max = std::numeric_limits<double>::max();
    BetaDistribution distribution(generator, max, 0.75 * max);
    EXPECT_DOUBLE_EQ(distribution.sample(), 4.0 / 7.0);
}

TEST(BetaDistributionTests, ReplaysSmallShapesAfterReseeding) {
    PseudoRandomGenerator generator(42);
    BetaDistribution distribution(generator, 0.25, 0.75);
    const auto first = distribution.sample();
    generator.seed(42);
    EXPECT_DOUBLE_EQ(distribution.sample(), first);
}

TEST(BetaDistributionTests, PreservesMeanForTinyAndMixedShapes) {
    PseudoRandomGenerator generator(42);
    const auto tiny = std::numeric_limits<double>::denorm_min();
    const auto check_mean = [&](double alpha, double beta, double expected) {
        BetaDistribution distribution(generator, alpha, beta);
        constexpr int count = 20000;
        double sum = 0.0;
        for (int i = 0; i < count; ++i) {
            const auto value = distribution.sample();
            ASSERT_GE(value, 0.0);
            ASSERT_LE(value, 1.0);
            sum += value;
        }

        // Six standard errors for a beta variate with mean alpha / (alpha + beta).
        const auto variance = expected * (1.0 - expected) / (alpha + beta + 1.0);
        EXPECT_NEAR(sum / count, expected, 6.0 * std::sqrt(variance / count));
    };

    check_mean(1e-6, 3e-6, 0.25);
    check_mean(3.0 * tiny, tiny, 0.75);
    check_mean(0.25, 0.75, 0.25);
    check_mean(0.5, 2.0, 0.2);
    check_mean(2.0, 0.5, 0.8);
    check_mean(2.0, 5.0, 2.0 / 7.0);
}

TEST(LognormalDistributionTests, ProducesPositiveSamples) {
    PseudoRandomGenerator generator(42);
    LognormalDistribution distribution(generator, 0.0, 0.5);

    for (int i = 0; i < 10000; ++i) {
        EXPECT_GT(distribution.sample(), 0.0);
    }
}

TEST(StudentTDistributionTests, EstimatesExpectedMean) {
    PseudoRandomGenerator generator(42);
    StudentTDistribution distribution(generator, 10.0);

    constexpr int count = 100000;
    double sum = 0.0;

    for (int i = 0; i < count; ++i) {
        sum += distribution.sample();
    }

    EXPECT_NEAR(sum / count, 0.0, 0.02);
}

TEST(WeibullDistributionTests, ProducesNonNegativeSamples) {
    PseudoRandomGenerator generator(42);
    WeibullDistribution distribution(generator, 2.0, 3.0);

    for (int i = 0; i < 10000; ++i) {
        EXPECT_GE(distribution.sample(), 0.0);
    }
}

TEST(CategoricalDistributionTests, SamplesValidIndices) {
    PseudoRandomGenerator generator(42);
    CategoricalDistribution distribution(generator, {0.2, 0.3, 0.5});

    for (int i = 0; i < 10000; ++i) {
        EXPECT_LT(distribution.sample(), 3);
    }
}

TEST(AntitheticSamplerTests, ProducesComplementaryValues) {
    PseudoRandomGenerator generator(42);
    AntitheticSampler sampler(generator);

    for (int i = 0; i < 10000; ++i) {
        const auto pair = sampler.sample_uniform();

        EXPECT_GE(pair.first, 0.0);
        EXPECT_LT(pair.first, 1.0);

        EXPECT_GT(pair.second, 0.0);
        EXPECT_LE(pair.second, 1.0);

        EXPECT_DOUBLE_EQ(pair.first + pair.second, 1.0);
    }
}

TEST(AntitheticSamplerTests, ProducesDeterministicPairs) {
    PseudoRandomGenerator firstGenerator(42);
    PseudoRandomGenerator secondGenerator(42);

    AntitheticSampler first(firstGenerator);
    AntitheticSampler second(secondGenerator);

    for (int i = 0; i < 100; ++i) {
        const auto firstPair = first.sample_uniform();
        const auto secondPair = second.sample_uniform();

        EXPECT_DOUBLE_EQ(firstPair.first, secondPair.first);
        EXPECT_DOUBLE_EQ(firstPair.second, secondPair.second);
    }
}

TEST(AntitheticNormalSamplerTests, ProducesSymmetricValues) {
    PseudoRandomGenerator generator(42);
    AntitheticNormalSampler sampler(generator, 3.0, 2.0);

    for (int i = 0; i < 10000; ++i) {
        const auto pair = sampler.sample();

        EXPECT_DOUBLE_EQ(
            pair.first + pair.second,
            6.0
        );
    }
}

TEST(AntitheticNormalSamplerTests, ProducesDeterministicPairs) {
    PseudoRandomGenerator firstGenerator(42);
    PseudoRandomGenerator secondGenerator(42);

    AntitheticNormalSampler first(firstGenerator);
    AntitheticNormalSampler second(secondGenerator);

    for (int i = 0; i < 100; ++i) {
        const auto firstPair = first.sample();
        const auto secondPair = second.sample();

        EXPECT_DOUBLE_EQ(firstPair.first, secondPair.first);
        EXPECT_DOUBLE_EQ(firstPair.second, secondPair.second);
    }
}

TEST(AntitheticNormalSamplerTests, ReseedingRestartsPairs) {
    PseudoRandomGenerator generator(42);
    AntitheticNormalSampler sampler(generator, 3.0, 2.0);
    const auto first = sampler.sample();
    generator.seed(42);
    const auto replay = sampler.sample();
    EXPECT_DOUBLE_EQ(replay.first, first.first);
    EXPECT_DOUBLE_EQ(replay.second, first.second);
}

TEST(AntitheticNormalSamplerTests, PairAverageEqualsMean) {
    PseudoRandomGenerator generator(42);
    AntitheticNormalSampler sampler(generator, 5.0, 1.5);

    for (int i = 0; i < 1000; ++i) {
        const auto pair = sampler.sample();

        EXPECT_NEAR(
            (pair.first + pair.second) / 2.0,
            5.0,
            1e-14
        );
    }
}

TEST(ControlVariateTests, CorrectsEstimateUsingKnownControlMean) {
    ControlVariate estimator(10.0);

    const std::vector<double> observations{
        12.0, 14.0, 16.0, 18.0, 20.0
    };

    const std::vector<double> controls{
        11.0, 12.0, 13.0, 14.0, 15.0
    };

    EXPECT_NEAR(estimator.estimate(observations, controls), 10.0, 1e-12);
}

TEST(ControlVariateTests, ReturnsSampleMeanWhenControlIsConstant) {
    ControlVariate estimator(5.0);

    const std::vector<double> observations{
        2.0, 4.0, 6.0, 8.0
    };

    const std::vector<double> controls{
        3.0, 3.0, 3.0, 3.0
    };

    EXPECT_DOUBLE_EQ(estimator.estimate(observations, controls), 5.0);
}

TEST(ControlVariateTests, RejectsEmptySamples) {
    ControlVariate estimator(0.0);

    EXPECT_THROW(
        (void)estimator.estimate({}, {}),
        nexusq::core::InvalidArgumentError
    );
}

TEST(ControlVariateTests, RejectsDifferentSampleSizes) {
    ControlVariate estimator(0.0);

    EXPECT_THROW(
        (void)estimator.estimate({1.0, 2.0}, {1.0}),
        nexusq::core::InvalidArgumentError
    );
}

TEST(ControlVariateTests, RejectsNonFiniteSamples) {
    ControlVariate estimator(0.0);

    EXPECT_THROW(
        (void)estimator.estimate(
            {1.0, std::numeric_limits<double>::infinity()},
            {1.0, 2.0}
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(StratifiedSamplerTests, ProducesRequestedNumberOfSamples) {
    PseudoRandomGenerator generator(42);
    StratifiedSampler sampler(generator);

    const auto samples = sampler.sample(1000);

    EXPECT_EQ(samples.size(), 1000);
}

TEST(StratifiedSamplerTests, PlacesOneSampleInEachStratum) {
    PseudoRandomGenerator generator(42);
    StratifiedSampler sampler(generator);

    constexpr nexusq::core::Size count = 1000;
    const auto samples = sampler.sample(count);

    for (nexusq::core::Size i = 0; i < count; ++i) {
        const double lower = static_cast<double>(i) / count;
        const double upper = static_cast<double>(i + 1) / count;

        EXPECT_GE(samples[i], lower);
        EXPECT_LT(samples[i], upper);
    }
}

TEST(StratifiedSamplerTests, ProducesDeterministicSamples) {
    PseudoRandomGenerator firstGenerator(42);
    PseudoRandomGenerator secondGenerator(42);

    StratifiedSampler first(firstGenerator);
    StratifiedSampler second(secondGenerator);

    const auto firstSamples = first.sample(100);
    const auto secondSamples = second.sample(100);

    EXPECT_EQ(firstSamples, secondSamples);
}

TEST(StratifiedSamplerTests, RejectsZeroSampleCount) {
    PseudoRandomGenerator generator(42);
    StratifiedSampler sampler(generator);

    EXPECT_THROW(
        (void)sampler.sample(0),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LatinHypercubeSamplerTests, ProducesRequestedDimensions) {
    PseudoRandomGenerator generator(42);
    LatinHypercubeSampler sampler(generator);

    constexpr nexusq::core::Size sample_count = 100;
    constexpr nexusq::core::Size dimension = 5;

    const auto samples = sampler.sample(sample_count, dimension);

    ASSERT_EQ(samples.size(), sample_count);

    for (const auto& row : samples) {
        EXPECT_EQ(row.size(), dimension);
    }
}

TEST(LatinHypercubeSamplerTests, PlacesOneSampleInEachStratumPerDimension) {
    PseudoRandomGenerator generator(42);
    LatinHypercubeSampler sampler(generator);

    constexpr nexusq::core::Size sample_count = 1000;
    constexpr nexusq::core::Size dimension = 5;

    const auto samples = sampler.sample(sample_count, dimension);

    for (nexusq::core::Size d = 0; d < dimension; ++d) {
        std::vector<bool> visited(sample_count, false);

        for (nexusq::core::Size i = 0; i < sample_count; ++i) {
            const double value = samples[i][d];

            ASSERT_GE(value, 0.0);
            ASSERT_LT(value, 1.0);

            const auto stratum = static_cast<nexusq::core::Size>(
                value * static_cast<double>(sample_count)
            );

            ASSERT_LT(stratum, sample_count);
            EXPECT_FALSE(visited[stratum]);

            visited[stratum] = true;
        }

        for (const bool was_visited : visited) {
            EXPECT_TRUE(was_visited);
        }
    }
}

TEST(LatinHypercubeSamplerTests, ProducesDeterministicSamples) {
    PseudoRandomGenerator first_generator(42);
    PseudoRandomGenerator second_generator(42);

    LatinHypercubeSampler first(first_generator);
    LatinHypercubeSampler second(second_generator);

    EXPECT_EQ(first.sample(100, 5), second.sample(100, 5));
}

TEST(LatinHypercubeSamplerTests, RejectsZeroSampleCount) {
    PseudoRandomGenerator generator(42);
    LatinHypercubeSampler sampler(generator);

    EXPECT_THROW(
        (void)sampler.sample(0, 5),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LatinHypercubeSamplerTests, RejectsZeroDimension) {
    PseudoRandomGenerator generator(42);
    LatinHypercubeSampler sampler(generator);

    EXPECT_THROW(
        (void)sampler.sample(100, 0),
        nexusq::core::InvalidArgumentError
    );
}

TEST(VanDerCorputSequenceTests, ProducesKnownBaseTwoValues) {
    VanDerCorputSequence sequence(2);

    const std::vector<double> expected{
        0.0,
        0.5,
        0.25,
        0.75,
        0.125,
        0.625,
        0.375,
        0.875
    };

    for (const double value : expected) {
        EXPECT_DOUBLE_EQ(sequence.next(), value);
    }
}

TEST(VanDerCorputSequenceTests, SupportsDifferentBases) {
    VanDerCorputSequence sequence(3);

    EXPECT_DOUBLE_EQ(sequence.next(), 0.0);
    EXPECT_NEAR(sequence.next(), 1.0 / 3.0, 1e-15);
    EXPECT_NEAR(sequence.next(), 2.0 / 3.0, 1e-15);
    EXPECT_NEAR(sequence.next(), 1.0 / 9.0, 1e-15);
    EXPECT_NEAR(sequence.next(), 4.0 / 9.0, 1e-15);
}

TEST(VanDerCorputSequenceTests, ResetsSequence) {
    VanDerCorputSequence sequence(2);

    const double first = sequence.next();

    (void)sequence.next();
    (void)sequence.next();

    sequence.reset();

    EXPECT_DOUBLE_EQ(sequence.next(), first);
}

TEST(VanDerCorputSequenceTests, RejectsInvalidBase) {
    EXPECT_THROW(
        VanDerCorputSequence sequence(1),
        nexusq::core::InvalidArgumentError
    );
}

TEST(SobolSequenceTests, ProducesKnownFirstDimensionValues) {
    SobolSequence sequence(1);

    const std::vector<double> expected{
        0.0,
        0.5,
        0.75,
        0.25,
        0.375,
        0.875,
        0.625,
        0.125
    };

    for (const double value : expected) {
        const auto point = sequence.next();

        ASSERT_EQ(point.size(), 1);
        EXPECT_DOUBLE_EQ(point[0], value);
    }
}

TEST(SobolSequenceTests, ProducesKnownTwoDimensionalPoints) {
    SobolSequence sequence(2);

    const std::vector<std::vector<double>> expected{
        {0.0,   0.0},
        {0.5,   0.5},
        {0.75,  0.25},
        {0.25,  0.75},
        {0.375, 0.375},
        {0.875, 0.875},
        {0.625, 0.125},
        {0.125, 0.625}
    };

    for (const auto& expected_point : expected) {
        const auto point = sequence.next();

        ASSERT_EQ(point.size(), 2);

        for (nexusq::core::Size d = 0; d < 2; ++d) {
            EXPECT_DOUBLE_EQ(point[d], expected_point[d]);
        }
    }
}

TEST(SobolSequenceTests, SupportsRequestedDimension) {
    SobolSequence sequence(5);

    const auto point = sequence.next();

    EXPECT_EQ(point.size(), 5);

    for (const double value : point) {
        EXPECT_GE(value, 0.0);
        EXPECT_LT(value, 1.0);
    }
}

TEST(SobolSequenceTests, ResetsSequence) {
    SobolSequence sequence(3);

    const auto first = sequence.next();

    (void)sequence.next();
    (void)sequence.next();

    sequence.reset();

    EXPECT_EQ(sequence.next(), first);
}

TEST(SobolSequenceTests, RejectsInvalidDimensions) {
    EXPECT_THROW(
        SobolSequence sequence(0),
        nexusq::core::InvalidArgumentError
    );

    EXPECT_THROW(
        SobolSequence sequence(11),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LUDecompositionTests, ReconstructsMatrix) {
    Matrix matrix(3, 3);

    matrix << 2.0, 1.0, 1.0,
              4.0, 3.0, 3.0,
              8.0, 7.0, 9.0;

    const auto decomposition = lu(matrix);

    EXPECT_TRUE(
        (decomposition.permutation * matrix).isApprox(
            decomposition.lower * decomposition.upper,
            1e-12
        )
    );
}

TEST(LUDecompositionTests, ReturnsLowerTriangularMatrix) {
    Matrix matrix(3, 3);

    matrix << 2.0, 1.0, 1.0,
              4.0, 3.0, 3.0,
              8.0, 7.0, 9.0;

    const auto decomposition = lu(matrix);
    const Matrix& lower = decomposition.lower;

    EXPECT_NEAR(lower(0, 1), 0.0, 1e-14);
    EXPECT_NEAR(lower(0, 2), 0.0, 1e-14);
    EXPECT_NEAR(lower(1, 2), 0.0, 1e-14);

    EXPECT_DOUBLE_EQ(lower(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(lower(1, 1), 1.0);
    EXPECT_DOUBLE_EQ(lower(2, 2), 1.0);
}

TEST(LUDecompositionTests, ReturnsUpperTriangularMatrix) {
    Matrix matrix(3, 3);

    matrix << 2.0, 1.0, 1.0,
              4.0, 3.0, 3.0,
              8.0, 7.0, 9.0;

    const auto decomposition = lu(matrix);
    const Matrix& upper = decomposition.upper;

    EXPECT_NEAR(upper(1, 0), 0.0, 1e-14);
    EXPECT_NEAR(upper(2, 0), 0.0, 1e-14);
    EXPECT_NEAR(upper(2, 1), 0.0, 1e-14);
}

TEST(LUDecompositionTests, PerformsPartialPivoting) {
    Matrix matrix(2, 2);

    matrix << 1.0, 2.0,
              3.0, 4.0;

    const auto decomposition = lu(matrix);

    EXPECT_TRUE(
        decomposition.permutation.isApprox(
            (Matrix(2, 2) << 0.0, 1.0,
                              1.0, 0.0).finished()
        )
    );

    EXPECT_TRUE(
        (decomposition.permutation * matrix).isApprox(
            decomposition.lower * decomposition.upper,
            1e-12
        )
    );
}

TEST(LUDecompositionTests, HandlesDiagonalMatrix) {
    Matrix matrix = Matrix::Zero(3, 3);

    matrix.diagonal() << 2.0, 3.0, 4.0;

    const auto decomposition = lu(matrix);

    EXPECT_TRUE(
        (decomposition.permutation * matrix).isApprox(
            decomposition.lower * decomposition.upper,
            1e-12
        )
    );

    EXPECT_TRUE(decomposition.lower.isApprox(Matrix::Identity(3, 3)));
    EXPECT_TRUE(decomposition.upper.isApprox(matrix));
}

TEST(LUDecompositionTests, HandlesOneByOneMatrix) {
    Matrix matrix(1, 1);
    matrix(0, 0) = 5.0;

    const auto decomposition = lu(matrix);

    ASSERT_EQ(decomposition.lower.rows(), 1);
    ASSERT_EQ(decomposition.upper.rows(), 1);

    EXPECT_DOUBLE_EQ(decomposition.lower(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(decomposition.upper(0, 0), 5.0);
}

TEST(LUDecompositionTests, RejectsNonSquareMatrix) {
    Matrix matrix(2, 3);
    matrix.setOnes();

    EXPECT_THROW(
        static_cast<void>(lu(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LUDecompositionTests, RejectsEmptyMatrix) {
    const Matrix matrix(0, 0);

    EXPECT_THROW(
        static_cast<void>(lu(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LUDecompositionTests, RejectsNonFiniteMatrix) {
    Matrix matrix(2, 2);

    matrix << 1.0, 2.0,
              3.0, std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        static_cast<void>(lu(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LUDecompositionTests, RejectsNaNEntries) {
    Matrix matrix(2, 2);

    matrix << 1.0, 2.0,
              3.0, std::numeric_limits<double>::quiet_NaN();

    EXPECT_THROW(
        static_cast<void>(lu(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(QRDecompositionTests, ReconstructsSquareMatrix) {
    Matrix matrix(3, 3);
    matrix << 12.0, -51.0, 4.0,
              6.0, 167.0, -68.0,
              -4.0, 24.0, -41.0;

    const auto decomposition = qr(matrix);

    EXPECT_TRUE(
        (decomposition.orthogonal * decomposition.upper).isApprox(
            matrix * decomposition.permutation, 1e-12
        )
    );
}

TEST(QRDecompositionTests, ProducesOrthogonalMatrix) {
    Matrix matrix(3, 3);
    matrix << 2.0, 1.0, 3.0,
              4.0, 5.0, 6.0,
              7.0, 8.0, 10.0;

    const auto decomposition = qr(matrix);

    EXPECT_TRUE(
        (decomposition.orthogonal.transpose() *
         decomposition.orthogonal).isApprox(
            Matrix::Identity(3, 3), 1e-12
        )
    );
}

TEST(QRDecompositionTests, ProducesUpperTriangularMatrix) {
    Matrix matrix(3, 3);
    matrix << 2.0, 1.0, 3.0,
              4.0, 5.0, 6.0,
              7.0, 8.0, 10.0;

    const auto decomposition = qr(matrix);
    const Matrix& upper = decomposition.upper;

    EXPECT_NEAR(upper(1, 0), 0.0, 1e-14);
    EXPECT_NEAR(upper(2, 0), 0.0, 1e-14);
    EXPECT_NEAR(upper(2, 1), 0.0, 1e-14);
}

TEST(QRDecompositionTests, ReconstructsRectangularMatrix) {
    Matrix matrix(4, 3);
    matrix << 1.0, 2.0, 3.0,
              4.0, 5.0, 6.0,
              7.0, 8.0, 10.0,
              2.0, 3.0, 5.0;

    const auto decomposition = qr(matrix);

    EXPECT_TRUE(
        (decomposition.orthogonal * decomposition.upper).isApprox(
            matrix * decomposition.permutation, 1e-12
        )
    );
}

TEST(QRDecompositionTests, ReconstructsWideMatrix) {
    Matrix matrix(2, 3);
    matrix << 1.0, 2.0, 3.0,
              4.0, 5.0, 6.0;

    const auto decomposition = qr(matrix);

    EXPECT_TRUE(
        (decomposition.orthogonal * decomposition.upper).isApprox(
            matrix * decomposition.permutation, 1e-12
        )
    );
}

TEST(QRDecompositionTests, RejectsEmptyMatrix) {
    const Matrix matrix(0, 0);

    EXPECT_THROW(
        static_cast<void>(qr(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(QRDecompositionTests, RejectsNonFiniteMatrix) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              3.0, std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        static_cast<void>(qr(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(QRDecompositionTests, RejectsNaNEntries) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              3.0, std::numeric_limits<double>::quiet_NaN();

    EXPECT_THROW(
        static_cast<void>(qr(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LDLTDecompositionTests, ReconstructsPositiveDefiniteMatrix) {
    Matrix matrix(3, 3);
    matrix << 4.0, 2.0, 2.0,
              2.0, 5.0, 1.0,
              2.0, 1.0, 3.0;

    const auto decomposition = ldlt(matrix);

    EXPECT_TRUE(
        (decomposition.permutation * matrix *
         decomposition.permutation.transpose()).isApprox(
            decomposition.lower * decomposition.diagonal *
            decomposition.lower.transpose(), 1e-12
        )
    );
}

TEST(LDLTDecompositionTests, ReconstructsPositiveSemidefiniteMatrix) {
    Matrix matrix(3, 3);
    matrix << 1.0, 1.0, 0.0,
              1.0, 1.0, 0.0,
              0.0, 0.0, 0.0;

    const auto decomposition = ldlt(matrix);

    EXPECT_TRUE(
        (decomposition.permutation * matrix *
         decomposition.permutation.transpose()).isApprox(
            decomposition.lower * decomposition.diagonal *
            decomposition.lower.transpose(), 1e-12
        )
    );
}

TEST(LDLTDecompositionTests, ReturnsUnitLowerTriangularMatrix) {
    Matrix matrix(3, 3);
    matrix << 4.0, 2.0, 2.0,
              2.0, 5.0, 1.0,
              2.0, 1.0, 3.0;

    const auto decomposition = ldlt(matrix);
    const Matrix& lower = decomposition.lower;

    EXPECT_DOUBLE_EQ(lower(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(lower(1, 1), 1.0);
    EXPECT_DOUBLE_EQ(lower(2, 2), 1.0);

    EXPECT_NEAR(lower(0, 1), 0.0, 1e-14);
    EXPECT_NEAR(lower(0, 2), 0.0, 1e-14);
    EXPECT_NEAR(lower(1, 2), 0.0, 1e-14);
}

TEST(LDLTDecompositionTests, ReturnsDiagonalMatrix) {
    Matrix matrix(3, 3);
    matrix << 4.0, 2.0, 2.0,
              2.0, 5.0, 1.0,
              2.0, 1.0, 3.0;

    const auto decomposition = ldlt(matrix);
    const Matrix& diagonal = decomposition.diagonal;

    EXPECT_NEAR(diagonal(0, 1), 0.0, 1e-14);
    EXPECT_NEAR(diagonal(0, 2), 0.0, 1e-14);
    EXPECT_NEAR(diagonal(1, 0), 0.0, 1e-14);
    EXPECT_NEAR(diagonal(1, 2), 0.0, 1e-14);
    EXPECT_NEAR(diagonal(2, 0), 0.0, 1e-14);
    EXPECT_NEAR(diagonal(2, 1), 0.0, 1e-14);
}

TEST(LDLTDecompositionTests, HandlesDiagonalMatrix) {
    Matrix matrix = Matrix::Zero(3, 3);
    matrix.diagonal() << 2.0, 3.0, 4.0;

    const auto decomposition = ldlt(matrix);

    EXPECT_TRUE(
        (decomposition.permutation * matrix *
         decomposition.permutation.transpose()).isApprox(
            decomposition.lower * decomposition.diagonal *
            decomposition.lower.transpose(), 1e-12
        )
    );
}

TEST(LDLTDecompositionTests, HandlesOneByOneMatrix) {
    Matrix matrix(1, 1);
    matrix(0, 0) = 5.0;

    const auto decomposition = ldlt(matrix);

    EXPECT_DOUBLE_EQ(decomposition.lower(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(decomposition.diagonal(0, 0), 5.0);
}

TEST(LDLTDecompositionTests, RejectsNonSquareMatrix) {
    Matrix matrix(2, 3);
    matrix.setOnes();

    EXPECT_THROW(
        static_cast<void>(ldlt(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LDLTDecompositionTests, RejectsEmptyMatrix) {
    const Matrix matrix(0, 0);

    EXPECT_THROW(
        static_cast<void>(ldlt(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LDLTDecompositionTests, RejectsNonSymmetricMatrix) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              3.0, 4.0;

    EXPECT_THROW(
        static_cast<void>(ldlt(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LDLTDecompositionTests, RejectsNonFiniteMatrix) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              2.0, std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        static_cast<void>(ldlt(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LDLTDecompositionTests, RejectsNaNEntries) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              2.0, std::numeric_limits<double>::quiet_NaN();

    EXPECT_THROW(
        static_cast<void>(ldlt(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(EigenDecompositionTests, ReconstructsSymmetricMatrix) {
    Matrix matrix(3, 3);
    matrix << 4.0, 1.0, 2.0,
              1.0, 3.0, 0.0,
              2.0, 0.0, 5.0;

    const auto decomposition = eigen_decomposition(matrix);

    const Matrix diagonal =
        decomposition.eigenvalues.asDiagonal();

    EXPECT_TRUE(
        (decomposition.eigenvectors * diagonal *
         decomposition.eigenvectors.transpose()).isApprox(
            matrix, 1e-12
        )
    );
}

TEST(EigenDecompositionTests, ProducesOrthogonalEigenvectors) {
    Matrix matrix(3, 3);
    matrix << 4.0, 1.0, 2.0,
              1.0, 3.0, 0.0,
              2.0, 0.0, 5.0;

    const auto decomposition = eigen_decomposition(matrix);

    EXPECT_TRUE(
        (decomposition.eigenvectors.transpose() *
         decomposition.eigenvectors).isApprox(
            Matrix::Identity(3, 3), 1e-12
        )
    );
}

TEST(EigenDecompositionTests, ProducesAscendingEigenvalues) {
    Matrix matrix = Matrix::Zero(3, 3);
    matrix.diagonal() << 5.0, 1.0, 3.0;

    const auto decomposition = eigen_decomposition(matrix);

    EXPECT_LE(
        decomposition.eigenvalues(0),
        decomposition.eigenvalues(1)
    );

    EXPECT_LE(
        decomposition.eigenvalues(1),
        decomposition.eigenvalues(2)
    );
}

TEST(EigenDecompositionTests, HandlesDiagonalMatrix) {
    Matrix matrix = Matrix::Zero(3, 3);
    matrix.diagonal() << 2.0, 5.0, 8.0;

    const auto decomposition = eigen_decomposition(matrix);

    EXPECT_TRUE(
        decomposition.eigenvalues.isApprox(
            (Vector(3) << 2.0, 5.0, 8.0).finished(), 1e-12
        )
    );
}

TEST(EigenDecompositionTests, HandlesRepeatedEigenvalues) {
    Matrix matrix = Matrix::Identity(3, 3) * 4.0;

    const auto decomposition = eigen_decomposition(matrix);

    EXPECT_TRUE(
        decomposition.eigenvalues.isApprox(
            Vector::Constant(3, 4.0), 1e-12
        )
    );
}

TEST(EigenDecompositionTests, HandlesOneByOneMatrix) {
    Matrix matrix(1, 1);
    matrix(0, 0) = 7.0;

    const auto decomposition = eigen_decomposition(matrix);

    ASSERT_EQ(decomposition.eigenvalues.size(), 1);
    EXPECT_DOUBLE_EQ(decomposition.eigenvalues(0), 7.0);
    EXPECT_DOUBLE_EQ(decomposition.eigenvectors(0, 0), 1.0);
}

TEST(EigenDecompositionTests, RejectsNonSquareMatrix) {
    Matrix matrix(2, 3);
    matrix.setOnes();

    EXPECT_THROW(
        static_cast<void>(eigen_decomposition(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(EigenDecompositionTests, RejectsEmptyMatrix) {
    const Matrix matrix(0, 0);

    EXPECT_THROW(
        static_cast<void>(eigen_decomposition(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(EigenDecompositionTests, RejectsNonSymmetricMatrix) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              3.0, 4.0;

    EXPECT_THROW(
        static_cast<void>(eigen_decomposition(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(EigenDecompositionTests, RejectsNonFiniteMatrix) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              2.0, std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        static_cast<void>(eigen_decomposition(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(EigenDecompositionTests, RejectsNaNEntries) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              2.0, std::numeric_limits<double>::quiet_NaN();

    EXPECT_THROW(
        static_cast<void>(eigen_decomposition(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(SVDTests, ReconstructsSquareMatrix) {
    Matrix matrix(3, 3);
    matrix << 1.0, 2.0, 3.0,
              4.0, 5.0, 6.0,
              7.0, 8.0, 10.0;

    const auto decomposition = svd(matrix);

    const Matrix diagonal =
        decomposition.singular_values.asDiagonal();

    EXPECT_TRUE(
        (decomposition.left * diagonal *
         decomposition.right.transpose()).isApprox(
            matrix, 1e-12
        )
    );
}

TEST(SVDTests, ReconstructsTallMatrix) {
    Matrix matrix(4, 2);
    matrix << 1.0, 2.0,
              3.0, 4.0,
              5.0, 6.0,
              7.0, 8.0;

    const auto decomposition = svd(matrix);

    const Matrix diagonal =
        decomposition.singular_values.asDiagonal();

    EXPECT_TRUE(
        (decomposition.left.leftCols(2) * diagonal *
         decomposition.right.leftCols(2).transpose()).isApprox(
            matrix, 1e-12
        )
    );
}

TEST(SVDTests, ReconstructsWideMatrix) {
    Matrix matrix(2, 4);
    matrix << 1.0, 2.0, 3.0, 4.0,
              5.0, 6.0, 7.0, 8.0;

    const auto decomposition = svd(matrix);

    const Matrix diagonal =
        decomposition.singular_values.asDiagonal();

    EXPECT_TRUE(
        (decomposition.left.leftCols(2) * diagonal *
         decomposition.right.leftCols(2).transpose()).isApprox(
            matrix, 1e-12
        )
    );
}

TEST(SVDTests, ProducesOrthogonalLeftVectors) {
    Matrix matrix(3, 2);
    matrix << 1.0, 2.0,
              3.0, 4.0,
              5.0, 6.0;

    const auto decomposition = svd(matrix);

    EXPECT_TRUE(
        (decomposition.left.transpose() *
         decomposition.left).isApprox(
            Matrix::Identity(3, 3), 1e-12
        )
    );
}

TEST(SVDTests, ProducesOrthogonalRightVectors) {
    Matrix matrix(3, 2);
    matrix << 1.0, 2.0,
              3.0, 4.0,
              5.0, 6.0;

    const auto decomposition = svd(matrix);

    EXPECT_TRUE(
        (decomposition.right.transpose() *
         decomposition.right).isApprox(
            Matrix::Identity(2, 2), 1e-12
        )
    );
}

TEST(SVDTests, ProducesDescendingSingularValues) {
    Matrix matrix = Matrix::Zero(3, 3);
    matrix.diagonal() << 2.0, 5.0, 3.0;

    const auto decomposition = svd(matrix);

    EXPECT_GE(
        decomposition.singular_values(0),
        decomposition.singular_values(1)
    );

    EXPECT_GE(
        decomposition.singular_values(1),
        decomposition.singular_values(2)
    );
}

TEST(SVDTests, HandlesRankDeficientMatrix) {
    Matrix matrix(3, 3);
    matrix << 1.0, 2.0, 3.0,
              2.0, 4.0, 6.0,
              3.0, 6.0, 9.0;

    const auto decomposition = svd(matrix);

    const Matrix diagonal =
        decomposition.singular_values.asDiagonal();

    EXPECT_TRUE(
        (decomposition.left * diagonal *
         decomposition.right.transpose()).isApprox(
            matrix, 1e-12
        )
    );

    EXPECT_NEAR(decomposition.singular_values(2), 0.0, 1e-12);
}

TEST(SVDTests, HandlesOneByOneMatrix) {
    Matrix matrix(1, 1);
    matrix(0, 0) = 5.0;

    const auto decomposition = svd(matrix);

    ASSERT_EQ(decomposition.singular_values.size(), 1);
    EXPECT_DOUBLE_EQ(decomposition.singular_values(0), 5.0);
}

TEST(SVDTests, RejectsEmptyMatrix) {
    const Matrix matrix(0, 0);

    EXPECT_THROW(
        static_cast<void>(svd(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(SVDTests, RejectsNonFiniteMatrix) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              3.0, std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        static_cast<void>(svd(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(SVDTests, RejectsNaNEntries) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              3.0, std::numeric_limits<double>::quiet_NaN();

    EXPECT_THROW(
        static_cast<void>(svd(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(MatrixInverseTests, InvertsSquareMatrix) {
    Matrix matrix(3, 3);
    matrix << 4.0, 2.0, 1.0,
              0.0, 3.0, 2.0,
              1.0, 0.0, 2.0;

    const Matrix result = inverse(matrix);

    EXPECT_TRUE(
        (matrix * result).isApprox(Matrix::Identity(3, 3), 1e-12)
    );
}

TEST(MatrixInverseTests, ProducesCorrectInverseFromBothSides) {
    Matrix matrix(3, 3);
    matrix << 2.0, 1.0, 0.0,
              1.0, 3.0, 1.0,
              0.0, 1.0, 2.0;

    const Matrix result = inverse(matrix);

    EXPECT_TRUE(
        (result * matrix).isApprox(Matrix::Identity(3, 3), 1e-12)
    );
}

TEST(MatrixInverseTests, HandlesDiagonalMatrix) {
    Matrix matrix = Matrix::Zero(3, 3);
    matrix.diagonal() << 2.0, 4.0, 5.0;

    const Matrix result = inverse(matrix);

    Matrix expected = Matrix::Zero(3, 3);
    expected.diagonal() << 0.5, 0.25, 0.2;

    EXPECT_TRUE(result.isApprox(expected, 1e-12));
}

TEST(MatrixInverseTests, HandlesOneByOneMatrix) {
    Matrix matrix(1, 1);
    matrix(0, 0) = 4.0;

    EXPECT_DOUBLE_EQ(inverse(matrix)(0, 0), 0.25);
}

TEST(MatrixInverseTests, RejectsNonSquareMatrix) {
    Matrix matrix(2, 3);
    matrix.setOnes();

    EXPECT_THROW(
        static_cast<void>(inverse(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(MatrixInverseTests, RejectsEmptyMatrix) {
    const Matrix matrix(0, 0);

    EXPECT_THROW(
        static_cast<void>(inverse(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(MatrixInverseTests, RejectsSingularMatrix) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              2.0, 4.0;

    EXPECT_THROW(
        static_cast<void>(inverse(matrix)),
        nexusq::core::NumericalError
    );
}

TEST(MatrixInverseTests, RejectsNonFiniteMatrix) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              3.0, std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        static_cast<void>(inverse(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(DeterminantTests, ComputesTwoByTwoDeterminant) {
    Matrix matrix(2, 2);
    matrix << 4.0, 7.0,
              2.0, 6.0;

    EXPECT_NEAR(determinant(matrix), 10.0, 1e-12);
}

TEST(DeterminantTests, ComputesThreeByThreeDeterminant) {
    Matrix matrix(3, 3);
    matrix << 6.0, 1.0, 1.0,
              4.0, -2.0, 5.0,
              2.0, 8.0, 7.0;

    EXPECT_NEAR(determinant(matrix), -306.0, 1e-12);
}

TEST(DeterminantTests, HandlesIdentityMatrix) {
    const Matrix matrix = Matrix::Identity(4, 4);

    EXPECT_DOUBLE_EQ(determinant(matrix), 1.0);
}

TEST(DeterminantTests, HandlesDiagonalMatrix) {
    Matrix matrix = Matrix::Zero(3, 3);
    matrix.diagonal() << 2.0, 3.0, 4.0;

    EXPECT_DOUBLE_EQ(determinant(matrix), 24.0);
}

TEST(DeterminantTests, ReturnsZeroForSingularMatrix) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              2.0, 4.0;

    EXPECT_NEAR(determinant(matrix), 0.0, 1e-12);
}

TEST(DeterminantTests, HandlesOneByOneMatrix) {
    Matrix matrix(1, 1);
    matrix(0, 0) = 7.0;

    EXPECT_DOUBLE_EQ(determinant(matrix), 7.0);
}

TEST(DeterminantTests, RejectsNonSquareMatrix) {
    Matrix matrix(2, 3);
    matrix.setOnes();

    EXPECT_THROW(
        static_cast<void>(determinant(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(DeterminantTests, RejectsEmptyMatrix) {
    const Matrix matrix(0, 0);

    EXPECT_THROW(
        static_cast<void>(determinant(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(DeterminantTests, RejectsNonFiniteMatrix) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              3.0, std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        static_cast<void>(determinant(matrix)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(MatrixNormTests, ComputesFrobeniusNorm) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              3.0, 4.0;

    EXPECT_NEAR(
        matrix_norm(matrix, MatrixNorm::Frobenius),
        std::sqrt(30.0),
        1e-12
    );
}

TEST(MatrixNormTests, ComputesOneNorm) {
    Matrix matrix(2, 2);
    matrix << 1.0, -2.0,
              3.0, 4.0;

    EXPECT_DOUBLE_EQ(
        matrix_norm(matrix, MatrixNorm::One),
        6.0
    );
}

TEST(MatrixNormTests, ComputesInfinityNorm) {
    Matrix matrix(2, 2);
    matrix << 1.0, -2.0,
              3.0, 4.0;

    EXPECT_DOUBLE_EQ(
        matrix_norm(matrix, MatrixNorm::Infinity),
        7.0
    );
}

TEST(MatrixNormTests, ComputesSpectralNorm) {
    Matrix matrix(2, 2);
    matrix << 3.0, 0.0,
              0.0, 4.0;

    EXPECT_NEAR(
        matrix_norm(matrix, MatrixNorm::Spectral),
        4.0,
        1e-12
    );
}

TEST(MatrixNormTests, HandlesRectangularMatrix) {
    Matrix matrix(2, 3);
    matrix << 1.0, 2.0, 2.0,
              0.0, 0.0, 0.0;

    EXPECT_NEAR(
        matrix_norm(matrix, MatrixNorm::Frobenius),
        3.0,
        1e-12
    );
}

TEST(MatrixNormTests, HandlesZeroMatrix) {
    const Matrix matrix = Matrix::Zero(3, 3);

    EXPECT_DOUBLE_EQ(
        matrix_norm(matrix, MatrixNorm::Spectral),
        0.0
    );
}

TEST(MatrixNormTests, RejectsEmptyMatrix) {
    const Matrix matrix(0, 0);

    EXPECT_THROW(
        static_cast<void>(
            matrix_norm(matrix, MatrixNorm::Frobenius)
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(MatrixNormTests, RejectsNonFiniteMatrix) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              3.0, std::numeric_limits<double>::infinity();

    EXPECT_THROW(
        static_cast<void>(
            matrix_norm(matrix, MatrixNorm::Frobenius)
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LinearSolverTests, SolvesTwoByTwoSystem) {
    Matrix matrix(2, 2);
    matrix << 2.0, 1.0,
              1.0, 3.0;

    Vector rhs(2);
    rhs << 5.0, 7.0;

    const Vector solution = solve_linear_system(matrix, rhs);

    Vector expected(2);
    expected << 1.6, 1.8;

    EXPECT_TRUE(solution.isApprox(expected, 1e-12));
}

TEST(LinearSolverTests, SolvesThreeByThreeSystem) {
    Matrix matrix(3, 3);
    matrix << 3.0, 2.0, -1.0,
              2.0, -2.0, 4.0,
              -1.0, 0.5, -1.0;

    Vector rhs(3);
    rhs << 1.0, -2.0, 0.0;

    const Vector solution = solve_linear_system(matrix, rhs);

    Vector expected(3);
    expected << 1.0, -2.0, -2.0;

    EXPECT_TRUE(solution.isApprox(expected, 1e-12));
}

TEST(LinearSolverTests, ReconstructsRightHandSide) {
    Matrix matrix(3, 3);
    matrix << 4.0, 1.0, 2.0,
              1.0, 3.0, 0.0,
              2.0, 0.0, 5.0;

    Vector rhs(3);
    rhs << 7.0, 4.0, 9.0;

    const Vector solution = solve_linear_system(matrix, rhs);

    EXPECT_TRUE((matrix * solution).isApprox(rhs, 1e-12));
}

TEST(LinearSolverTests, HandlesDiagonalMatrix) {
    Matrix matrix = Matrix::Zero(3, 3);
    matrix.diagonal() << 2.0, 4.0, 5.0;

    Vector rhs(3);
    rhs << 4.0, 8.0, 15.0;

    Vector expected(3);
    expected << 2.0, 2.0, 3.0;

    EXPECT_TRUE(
        solve_linear_system(matrix, rhs).isApprox(expected, 1e-12)
    );
}

TEST(LinearSolverTests, HandlesOneByOneSystem) {
    Matrix matrix(1, 1);
    matrix(0, 0) = 4.0;

    Vector rhs(1);
    rhs(0) = 12.0;

    EXPECT_DOUBLE_EQ(solve_linear_system(matrix, rhs)(0), 3.0);
}

TEST(LinearSolverTests, RejectsNonSquareMatrix) {
    Matrix matrix(2, 3);
    matrix.setOnes();

    Vector rhs = Vector::Ones(2);

    EXPECT_THROW(
        static_cast<void>(solve_linear_system(matrix, rhs)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LinearSolverTests, RejectsSingularMatrix) {
    Matrix matrix(2, 2);
    matrix << 1.0, 2.0,
              2.0, 4.0;

    Vector rhs = Vector::Ones(2);

    EXPECT_THROW(
        static_cast<void>(solve_linear_system(matrix, rhs)),
        nexusq::core::NumericalError
    );
}

TEST(LinearSolverTests, RejectsDimensionMismatch) {
    Matrix matrix = Matrix::Identity(3, 3);
    Vector rhs = Vector::Ones(2);

    EXPECT_THROW(
        static_cast<void>(solve_linear_system(matrix, rhs)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LeastSquaresTests, SolvesOverdeterminedSystem) {
    Matrix matrix(3, 2);
    matrix << 1.0, 1.0,
              1.0, 2.0,
              1.0, 3.0;

    Vector rhs(3);
    rhs << 1.0, 2.0, 2.0;

    Vector expected(2);
    expected << 2.0 / 3.0, 0.5;

    EXPECT_TRUE(
        solve_least_squares(matrix, rhs).isApprox(expected, 1e-12)
    );
}

TEST(LeastSquaresTests, SolvesExactlyDeterminedSystem) {
    Matrix matrix(2, 2);
    matrix << 2.0, 1.0,
              1.0, 3.0;

    Vector rhs(2);
    rhs << 5.0, 7.0;

    Vector expected(2);
    expected << 1.6, 1.8;

    EXPECT_TRUE(
        solve_least_squares(matrix, rhs).isApprox(expected, 1e-12)
    );
}

TEST(LeastSquaresTests, MinimizesResidualNorm) {
    Matrix matrix(4, 2);
    matrix << 1.0, 0.0,
              1.0, 1.0,
              1.0, 2.0,
              1.0, 3.0;

    Vector rhs(4);
    rhs << 1.0, 2.0, 2.0, 4.0;

    const Vector solution = solve_least_squares(matrix, rhs);
    const Vector residual = matrix * solution - rhs;

    EXPECT_NEAR(
        (matrix.transpose() * residual).norm(),
        0.0,
        1e-12
    );
}

TEST(LeastSquaresTests, HandlesSingleColumnMatrix) {
    Matrix matrix(3, 1);
    matrix << 1.0, 2.0, 3.0;

    Vector rhs(3);
    rhs << 2.0, 4.0, 6.0;

    EXPECT_NEAR(
        solve_least_squares(matrix, rhs)(0),
        2.0,
        1e-12
    );
}

TEST(LeastSquaresTests, RejectsUnderdeterminedSystem) {
    Matrix matrix(2, 3);
    matrix.setOnes();

    Vector rhs = Vector::Ones(2);

    EXPECT_THROW(
        static_cast<void>(solve_least_squares(matrix, rhs)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LeastSquaresTests, RejectsRankDeficientMatrix) {
    Matrix matrix(3, 2);
    matrix << 1.0, 2.0,
              2.0, 4.0,
              3.0, 6.0;

    Vector rhs = Vector::Ones(3);

    EXPECT_THROW(
        static_cast<void>(solve_least_squares(matrix, rhs)),
        nexusq::core::NumericalError
    );
}

TEST(LeastSquaresTests, RejectsDimensionMismatch) {
    Matrix matrix = Matrix::Identity(3, 2);
    Vector rhs = Vector::Ones(2);

    EXPECT_THROW(
        static_cast<void>(solve_least_squares(matrix, rhs)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(LeastSquaresTests, RejectsNonFiniteInputs) {
    Matrix matrix = Matrix::Identity(2, 2);
    matrix(0, 0) = std::numeric_limits<double>::infinity();

    Vector rhs = Vector::Ones(2);

    EXPECT_THROW(
        static_cast<void>(solve_least_squares(matrix, rhs)),
        nexusq::core::InvalidArgumentError
    );
}


TEST(TridiagonalSolverTests, SolvesThreeByThreeSystem) {
    Vector lower = Vector::Constant(2, -1.0);
    Vector diagonal = Vector::Constant(3, 2.0);
    Vector upper = Vector::Constant(2, -1.0);
    Vector rhs(3);
    rhs << 1.0, 0.0, 1.0;

    EXPECT_TRUE(
        solve_tridiagonal(lower, diagonal, upper, rhs)
            .isApprox(Vector::Ones(3), 1e-12)
    );
}

TEST(TridiagonalSolverTests, SolvesSingleEquation) {
    Vector lower(0);
    Vector diagonal(1);
    Vector upper(0);
    Vector rhs(1);

    diagonal(0) = 4.0;
    rhs(0) = 12.0;

    EXPECT_DOUBLE_EQ(
        solve_tridiagonal(lower, diagonal, upper, rhs)(0),
        3.0
    );
}

TEST(TridiagonalSolverTests, ReconstructsRightHandSide) {
    Vector lower(2);
    lower << 1.0, 2.0;

    Vector diagonal(3);
    diagonal << 4.0, 5.0, 6.0;

    Vector upper(2);
    upper << 2.0, 1.0;

    Vector rhs(3);
    rhs << 8.0, 17.0, 20.0;

    const Vector solution =
        solve_tridiagonal(lower, diagonal, upper, rhs);

    Vector reconstructed(3);
    reconstructed(0) =
        diagonal(0) * solution(0) + upper(0) * solution(1);
    reconstructed(1) =
        lower(0) * solution(0) + diagonal(1) * solution(1)
        + upper(1) * solution(2);
    reconstructed(2) =
        lower(1) * solution(1) + diagonal(2) * solution(2);

    EXPECT_TRUE(reconstructed.isApprox(rhs, 1e-12));
}

TEST(TridiagonalSolverTests, HandlesDiagonalSystem) {
    Vector lower = Vector::Zero(2);
    Vector diagonal(3);
    diagonal << 2.0, 4.0, 5.0;
    Vector upper = Vector::Zero(2);
    Vector rhs(3);
    rhs << 4.0, 8.0, 15.0;

    Vector expected(3);
    expected << 2.0, 2.0, 3.0;

    EXPECT_TRUE(
        solve_tridiagonal(lower, diagonal, upper, rhs)
            .isApprox(expected, 1e-12)
    );
}

TEST(TridiagonalSolverTests, RejectsInvalidDimensions) {
    Vector lower = Vector::Ones(2);
    Vector diagonal = Vector::Ones(3);
    Vector upper = Vector::Ones(1);
    Vector rhs = Vector::Ones(3);

    EXPECT_THROW(
        static_cast<void>(
            solve_tridiagonal(lower, diagonal, upper, rhs)
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(TridiagonalSolverTests, SolvesWithZeroLeadingDiagonal) {
    const Vector off_diagonal = Vector::Ones(1);
    Vector diagonal(2);
    diagonal << 0.0, 2.0;
    const Vector rhs = Vector::Ones(2);
    const Vector solution =
        solve_tridiagonal(off_diagonal, diagonal, off_diagonal, rhs);

    EXPECT_DOUBLE_EQ(solution(0), -1.0);
    EXPECT_DOUBLE_EQ(solution(1), 1.0);
}

TEST(TridiagonalSolverTests, AvoidsCancellationWithTinyLeadingPivot) {
    const Vector off_diagonal = Vector::Ones(1);
    Vector diagonal(2);
    diagonal << std::ldexp(1.0, -50), 1.0;
    Vector rhs(2);
    rhs << 1.0, 1.0625;

    const Vector solution =
        solve_tridiagonal(off_diagonal, diagonal, off_diagonal, rhs);

    EXPECT_DOUBLE_EQ(diagonal(0) * solution(0) + solution(1), rhs(0));
    EXPECT_DOUBLE_EQ(solution(0) + solution(1), rhs(1));
}

TEST(TridiagonalSolverTests, HandlesConsecutiveRowSwaps) {
    Vector lower(3), diagonal(4), upper(3), rhs(4), expected(4);
    lower << 4.0, -5.0, 1.0;
    diagonal << 1.0, 1.0, 2.0, 3.0;
    upper << 2.0, 3.0, 4.0;
    rhs << -3.0, 11.0, 32.0, 15.0;
    expected << 1.0, -2.0, 3.0, 4.0;

    EXPECT_TRUE(
        solve_tridiagonal(lower, diagonal, upper, rhs).isApprox(expected, 1e-14)
    );
}

TEST(TridiagonalSolverTests, PivotsAfterEliminationCreatesZero) {
    Vector lower(3), diagonal(4), rhs(4), expected(4);
    lower << 2.0, 2.0, 0.0;
    diagonal << 2.0, 1.0, 2.0, 1.0;
    const Vector upper = Vector::Ones(3);
    rhs << 4.0, 7.0, 14.0, 4.0;
    expected << 1.0, 2.0, 3.0, 4.0;

    EXPECT_TRUE(
        solve_tridiagonal(lower, diagonal, upper, rhs).isApprox(expected, 1e-14)
    );
}

TEST(TridiagonalSolverTests, RejectsSingularSystem) {
    const Vector off_diagonal = Vector::Ones(1);
    const Vector diagonal = Vector::Ones(2);
    const Vector rhs = Vector::Ones(2);

    EXPECT_THROW(
        static_cast<void>(
            solve_tridiagonal(off_diagonal, diagonal, off_diagonal, rhs)
        ),
        nexusq::core::NumericalError
    );
}

TEST(TridiagonalSolverTests, RejectsNonFiniteSolution) {
    const Vector empty(0);
    const Vector diagonal = Vector::Constant(1, 0.5);
    const Vector rhs = Vector::Constant(1, std::numeric_limits<double>::max());

    EXPECT_THROW(
        static_cast<void>(
            solve_tridiagonal(empty, diagonal, empty, rhs)
        ),
        nexusq::core::NumericalError
    );
}

TEST(TridiagonalSolverTests, RejectsNonFiniteInputs) {
    Vector lower = Vector::Ones(1);
    Vector diagonal(2);
    diagonal << 2.0, std::numeric_limits<double>::infinity();
    Vector upper = Vector::Ones(1);
    Vector rhs = Vector::Ones(2);

    EXPECT_THROW(
        static_cast<void>(
            solve_tridiagonal(lower, diagonal, upper, rhs)
        ),
        nexusq::core::InvalidArgumentError
    );
}

TEST(SparseSolverTests, SolvesSparseSystem) {
    SparseMatrix matrix(2, 2);

    matrix.insert(0, 0) = 4.0;
    matrix.insert(0, 1) = 1.0;
    matrix.insert(1, 0) = 1.0;
    matrix.insert(1, 1) = 3.0;

    Vector rhs(2);
    rhs << 1.0, 2.0;

    Vector expected(2);
    expected << 1.0 / 11.0, 7.0 / 11.0;

    EXPECT_TRUE(
        solve_sparse_system(matrix, rhs).isApprox(expected, 1e-12)
    );
}

TEST(SparseSolverTests, ReconstructsRightHandSide) {
    SparseMatrix matrix(3, 3);

    matrix.insert(0, 0) = 4.0;
    matrix.insert(0, 1) = 1.0;
    matrix.insert(1, 0) = 1.0;
    matrix.insert(1, 1) = 4.0;
    matrix.insert(1, 2) = 1.0;
    matrix.insert(2, 1) = 1.0;
    matrix.insert(2, 2) = 4.0;

    Vector rhs(3);
    rhs << 6.0, 12.0, 14.0;

    const Vector solution = solve_sparse_system(matrix, rhs);

    EXPECT_TRUE((matrix * solution).isApprox(rhs, 1e-12));
}

TEST(SparseSolverTests, HandlesDiagonalMatrix) {
    SparseMatrix matrix(3, 3);

    matrix.insert(0, 0) = 2.0;
    matrix.insert(1, 1) = 4.0;
    matrix.insert(2, 2) = 5.0;

    Vector rhs(3);
    rhs << 4.0, 8.0, 15.0;

    Vector expected(3);
    expected << 2.0, 2.0, 3.0;

    EXPECT_TRUE(
        solve_sparse_system(matrix, rhs).isApprox(expected, 1e-12)
    );
}

TEST(SparseSolverTests, HandlesOneByOneMatrix) {
    SparseMatrix matrix(1, 1);
    matrix.insert(0, 0) = 4.0;

    Vector rhs(1);
    rhs(0) = 12.0;

    EXPECT_DOUBLE_EQ(solve_sparse_system(matrix, rhs)(0), 3.0);
}

TEST(SparseSolverTests, RejectsNonSquareMatrix) {
    SparseMatrix matrix(2, 3);
    matrix.insert(0, 0) = 1.0;
    matrix.insert(1, 1) = 1.0;

    Vector rhs = Vector::Ones(2);

    EXPECT_THROW(
        static_cast<void>(solve_sparse_system(matrix, rhs)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(SparseSolverTests, RejectsSingularMatrix) {
    SparseMatrix matrix(2, 2);

    matrix.insert(0, 0) = 1.0;
    matrix.insert(0, 1) = 2.0;
    matrix.insert(1, 0) = 2.0;
    matrix.insert(1, 1) = 4.0;

    Vector rhs = Vector::Ones(2);

    EXPECT_THROW(
        static_cast<void>(solve_sparse_system(matrix, rhs)),
        nexusq::core::NumericalError
    );
}

TEST(SparseSolverTests, RejectsDimensionMismatch) {
    SparseMatrix matrix(3, 3);
    matrix.insert(0, 0) = 1.0;
    matrix.insert(1, 1) = 1.0;
    matrix.insert(2, 2) = 1.0;

    Vector rhs = Vector::Ones(2);

    EXPECT_THROW(
        static_cast<void>(solve_sparse_system(matrix, rhs)),
        nexusq::core::InvalidArgumentError
    );
}

TEST(SparseSolverTests, RejectsNonFiniteEntries) {
    SparseMatrix matrix(2, 2);

    matrix.insert(0, 0) = 1.0;
    matrix.insert(1, 1) = std::numeric_limits<double>::infinity();

    Vector rhs = Vector::Ones(2);

    EXPECT_THROW(
        static_cast<void>(solve_sparse_system(matrix, rhs)),
        nexusq::core::InvalidArgumentError
    );
}
