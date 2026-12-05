
#include <gtest/gtest.h>
#include <cmath>
#include <vector>
#include <algorithm> 
#include <utility>
#include <limits>


#include "quant/core/errors/exceptions.hpp"
#include "quant/math/linear_algebra.hpp"
#include "quant/math/linear_algebra/cholesky.hpp"
#include "quant/math/solvers/bisection.hpp"
#include "quant/math/solvers/newton_raphson.hpp"
#include "quant/math/solvers/brent.hpp"
#include "quant/math/integration/trapezoidal.hpp"
#include "quant/math/integration/simpson.hpp"
#include "quant/math/integration/gauss_legendre.hpp"
#include "quant/math/integration/adaptive_simpson.hpp"
#include "quant/math/interpolation/linear_interpolation.hpp"
#include "quant/math/interpolation/cubic_spline.hpp"
#include "quant/math/interpolation/pchip.hpp"
#include "quant/math/interpolation/log_linear_interpolation.hpp"
#include "quant/math/interpolation/flat_interpolation.hpp"
#include "quant/math/interpolation/bilinear_interpolation.hpp"
#include "quant/math/random/random_number_generator.hpp"
#include "quant/math/random/pseudo_random_generator.hpp"
#include "quant/math/random/distributions/uniform_distribution.hpp"
#include "quant/math/random/distributions/normal_distribution.hpp"
#include "quant/math/random/distributions/exponential_distribution.hpp"
#include "quant/math/random/distributions/bernoulli_distribution.hpp"
#include "quant/math/random/distributions/binomial_distribution.hpp"
#include "quant/math/random/distributions/geometric_distribution.hpp"
#include "quant/math/random/distributions/poisson_distribution.hpp"
#include "quant/math/random/distributions/gamma_distribution.hpp"
#include "quant/math/random/distributions/chi_squared_distribution.hpp"
#include "quant/math/random/distributions/beta_distribution.hpp"
#include "quant/math/random/distributions/lognormal_distribution.hpp"
#include "quant/math/random/distributions/student_t_distribution.hpp"
#include "quant/math/random/distributions/weibull_distribution.hpp"
#include "quant/math/random/distributions/categorical_distribution.hpp"
#include "quant/math/random/antithetic_sampler.hpp"
#include "quant/math/random/antithetic_normal_sampler.hpp"
#include "quant/math/random/control_variate.hpp"
#include "quant/math/random/stratified_sampler.hpp"
#include "quant/math/random/latin_hypercube_sampler.hpp"
#include "quant/math/random/van_der_corput_sequence.hpp"
#include "quant/math/random/sobol_sequence.hpp"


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

    EXPECT_DOUBLE_EQ(interpolation(0.0, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(interpolation(1.0, 0.0), 2.0);
    EXPECT_DOUBLE_EQ(interpolation(0.0, 1.0), 3.0);
    EXPECT_DOUBLE_EQ(interpolation(1.0, 1.0), 4.0);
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
        std::invalid_argument
    );

    EXPECT_THROW(
        UniformDistribution(generator, 2.0, 2.0),
        std::invalid_argument
    );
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
        std::invalid_argument
    );

    EXPECT_THROW(
        NormalDistribution(generator, 0.0,
                           std::numeric_limits<double>::infinity()),
        std::invalid_argument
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
        std::invalid_argument
    );

    EXPECT_THROW(
        ExponentialDistribution(generator, -1.0),
        std::invalid_argument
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
        std::invalid_argument
    );

    EXPECT_THROW(
        BernoulliDistribution(generator, 1.1),
        std::invalid_argument
    );

    EXPECT_THROW(
        BernoulliDistribution(generator,
            std::numeric_limits<double>::quiet_NaN()),
        std::invalid_argument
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
        std::invalid_argument
    );
}

TEST(ControlVariateTests, RejectsDifferentSampleSizes) {
    ControlVariate estimator(0.0);

    EXPECT_THROW(
        (void)estimator.estimate({1.0, 2.0}, {1.0}),
        std::invalid_argument
    );
}

TEST(ControlVariateTests, RejectsNonFiniteSamples) {
    ControlVariate estimator(0.0);

    EXPECT_THROW(
        (void)estimator.estimate(
            {1.0, std::numeric_limits<double>::infinity()},
            {1.0, 2.0}
        ),
        std::invalid_argument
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
        std::invalid_argument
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
        std::invalid_argument
    );
}

TEST(LatinHypercubeSamplerTests, RejectsZeroDimension) {
    PseudoRandomGenerator generator(42);
    LatinHypercubeSampler sampler(generator);

    EXPECT_THROW(
        (void)sampler.sample(100, 0),
        std::invalid_argument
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
        std::invalid_argument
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
        std::invalid_argument
    );

    EXPECT_THROW(
        SobolSequence sequence(11),
        std::invalid_argument
    );
}
