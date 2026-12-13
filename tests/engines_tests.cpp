#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>

#include <gtest/gtest.h>

#include <quant/common/curves/discount_curve.hpp>
#include <quant/common/day_count/day_count.hpp>
#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/marketdata/strike.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/common/payoffs/digital_payoff.hpp>
#include <quant/common/payoffs/forward_payoff.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/currency.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/analytic/digital.hpp>
#include <quant/engines/analytic/greeks.hpp>
#include <quant/engines/analytic/implied_volatility.hpp>
#include <quant/engines/analytic/vanilla.hpp>
#include <quant/engines/lognormal/exercise_grid.hpp>
#include <quant/engines/lognormal/finite_difference.hpp>
#include <quant/engines/lognormal/tree.hpp>
#include <quant/engines/monte_carlo/monte_carlo.hpp>
#include <quant/math/integration/gauss_legendre.hpp>
#include <quant/math/random/distributions/normal_distribution.hpp>
#include <quant/math/random/pseudo_random_generator.hpp>

using namespace nexusq::common;
using namespace nexusq::core;
using namespace nexusq::engines;

namespace {

Real density(Real z) {
    return std::exp(-z * z / 2.0) / std::sqrt(2.0 * std::numbers::pi);
}

const VanillaPayoff call{OptionType::Call, 100.0};
const VanillaPayoff put{OptionType::Put, 100.0};

} // namespace

TEST(LognormalGridTest, OneStepTreesMatchRiskNeutralReplication) {
    const LognormalExerciseGrid grid{0.2, {std::nullopt, DiscountedExercise{100.0, -100.0}}};
    const auto u = std::exp(0.2);
    const auto probability = (1.0 - 1.0 / u) / (u - 1.0 / u);
    EXPECT_NEAR(binomial_price(grid), probability * 100.0 * (u - 1.0), 2e-14);

    const auto half = std::exp(0.2 / std::sqrt(2.0));
    const auto p = (1.0 - 1.0 / half) / (half - 1.0 / half);
    EXPECT_NEAR(trinomial_price(grid), p * p * 100.0 * (half * half - 1.0), 2e-14);
}

TEST(LognormalGridTest, ConvergesToBlackAtTheForwardStrike) {
    const auto exact = black76_price(call, 100.0, 0.2, 1.0, 1.0);
    const auto grid = [](Size steps) {
        LognormalExerciseGrid result{0.2, {}};
        result.exercise.resize(steps + 1);
        result.exercise.back() = DiscountedExercise{100.0, -100.0};
        return result;
    };
    const auto coarse = grid(50);
    const auto fine = grid(1000);
    for (const auto tree : {binomial_price, trinomial_price}) {
        const auto price = tree(fine);
        EXPECT_LT(std::abs(price - exact), std::abs(tree(coarse) - exact));
        EXPECT_NEAR(price, exact, 0.0021);
    }
    const auto price = finite_difference_price(fine, 640);
    EXPECT_LT(std::abs(price - exact), std::abs(finite_difference_price(coarse, 120) - exact));
    EXPECT_NEAR(price, exact, 0.001);
}

TEST(LognormalGridTest, RejectsInvalidMeshesAndOverflow) {
    LognormalExerciseGrid grid{0.2, {std::nullopt, std::nullopt}};
    EXPECT_THROW(static_cast<void>(binomial_price(grid)), InvalidArgumentError);
    grid.exercise.back() = DiscountedExercise{100.0, -100.0};
    EXPECT_THROW(static_cast<void>(finite_difference_price(grid, 3)), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(finite_difference_price(grid, 101)), InvalidArgumentError);
    grid.total_deviation = constants::quiet_nan;
    EXPECT_THROW(static_cast<void>(trinomial_price(grid)), InvalidArgumentError);
    grid.total_deviation = 1000.0;
    EXPECT_THROW(static_cast<void>(binomial_price(grid)), NumericalError);
    EXPECT_THROW(static_cast<void>(finite_difference_price(grid)), NumericalError);
}

TEST(VanillaGreeksTest, MatchesCentralPriceDifferencesForBothModelsAndSides) {
    constexpr Real t = 1.25;
    constexpr Real r = -0.025;
    for (const auto type : {VolatilityType::Lognormal, VolatilityType::Normal}) {
        const bool black = type == VolatilityType::Lognormal;
        const Real f = black ? 104.0 : -0.005;
        const Real k = black ? 100.0 : -0.008;
        const Real sigma = black ? 0.21 : 0.012;
        const Real h = black ? 0.002 : 1e-6;
        const Real dv = sigma * 1e-5;
        constexpr Real dt = 1e-5;
        constexpr Real dr = 1e-5;
        for (const auto side : {OptionType::Call, OptionType::Put}) {
            const VanillaPayoff option{side, k};
            const auto price = [&](Real forward, Real vol, Real time, Real rate) {
                return european_vanilla_price(
                    option, forward, {vol, type}, time, std::exp(-rate * time)
                );
            };
            const auto g = european_vanilla_greeks(option, f, {sigma, type}, t, std::exp(-r * t));
            const auto up = price(f + h, sigma, t, r);
            const auto down = price(f - h, sigma, t, r);
            EXPECT_DOUBLE_EQ(g.price, price(f, sigma, t, r));
            EXPECT_NEAR(g.forward_delta, (up - down) / (2 * h), 2e-9);
            EXPECT_NEAR(g.forward_gamma, (up - 2 * g.price + down) / (h * h),
                        1e-6 * g.forward_gamma);
            EXPECT_NEAR(g.vega, (price(f, sigma + dv, t, r) - price(f, sigma - dv, t, r))
                                / (2 * dv), 1e-9 * g.vega);
            EXPECT_NEAR(g.theta, (price(f, sigma, t - dt, r) - price(f, sigma, t + dt, r))
                                 / (2 * dt), 1e-9 * std::abs(g.theta));
            EXPECT_NEAR(g.rho, (price(f, sigma, t, r + dr) - price(f, sigma, t, r - dr))
                               / (2 * dr), 1e-9 * std::abs(g.rho));
        }
    }
}

TEST(VanillaGreeksTest, HandlesDeterministicPayoffsAndRejectsSingularCases) {
    const auto zero = FlatVolatility{0.0, VolatilityType::Normal};
    const auto g = european_vanilla_greeks(put, 90.0, zero, 2.0, 0.95);
    EXPECT_DOUBLE_EQ(g.forward_delta, -0.95);
    EXPECT_DOUBLE_EQ(g.forward_gamma, 0.0);
    EXPECT_DOUBLE_EQ(g.vega, 0.0);
    EXPECT_DOUBLE_EQ(g.theta, -std::log(0.95) * 9.5 / 2.0);
    EXPECT_DOUBLE_EQ(g.rho, -19.0);
    const auto black = FlatVolatility{0.2, VolatilityType::Lognormal};
    EXPECT_DOUBLE_EQ(european_vanilla_greeks(
        {OptionType::Call, 0.0}, 90.0, black, 1.0, 1.02
    ).forward_delta, 1.02);
    EXPECT_THROW(static_cast<void>(european_vanilla_greeks(call, 100.0, zero, 1.0, 1.0)),
                 InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(european_vanilla_greeks(put, 95.0, black, 0.0, 1.0)),
                 InvalidArgumentError);
}

TEST(ImpliedVolatilityTest, RecoversAnnualVolatilityAndRepricesCallsAndPuts) {
    const auto check = [](Real f, Real k, FlatVolatility volatility, Real t, Real discount) {
        for (const auto side : {OptionType::Call, OptionType::Put}) {
            const VanillaPayoff option{side, k};
            const auto premium = european_vanilla_price(option, f, volatility, t, discount);
            const auto implied = implied_volatility(option, f, premium, volatility.type, t, discount);
            EXPECT_NEAR(implied, volatility.value, 1e-11 * volatility.value);
            EXPECT_NEAR(
                european_vanilla_price(option, f, {implied, volatility.type}, t, discount),
                premium, 1e-12 * premium
            );
        }
    };
    check(88.0, 100.0, {0.21, VolatilityType::Lognormal}, 0.5, 1.02);
    check(110.0, 100.0, {2.0, VolatilityType::Lognormal}, 2.0, 0.94);
    check(100.0, 100.0, {1e-16, VolatilityType::Lognormal}, 1.0, 1.0);
    check(-0.01, -0.008, {0.006, VolatilityType::Normal}, 1.5, 1.02);
    check(0.0, 0.0, {1e-9, VolatilityType::Normal}, 0.25, 1.0);
    check(110.0, 100.0, {200.0, VolatilityType::Normal}, 2.0, 0.95);
}

TEST(ImpliedVolatilityTest, EnforcesPriceBoundsAndIdentifiability) {
    constexpr auto black = VolatilityType::Lognormal;
    for (const auto type : {black, VolatilityType::Normal}) {
        EXPECT_DOUBLE_EQ(implied_volatility(call, 110.0, 9.5, type, 2.0, 0.95), 0.0);
        EXPECT_THROW(static_cast<void>(implied_volatility(call, 110.0, 9.4, type, 2.0, 0.95)),
                     InvalidArgumentError);
        EXPECT_THROW(static_cast<void>(implied_volatility(call, 100.0, 0.0, type, 0.0, 1.0)),
                     InvalidArgumentError);
        EXPECT_THROW(static_cast<void>(implied_volatility(
            put, 100.0, constants::quiet_nan, type, 1.0, 1.0
        )), InvalidArgumentError);
    }
    EXPECT_THROW(static_cast<void>(implied_volatility(call, 90.0, 81.0, black, 1.0, 0.9)),
                 InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(implied_volatility(put, 90.0, 91.0, black, 1.0, 0.9)),
                 InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(implied_volatility(
        {OptionType::Call, 0.0}, 90.0, 90.0, black, 1.0, 1.0
    )), InvalidArgumentError);
}

TEST(DigitalPriceTest, RecoversVanillaAndComplementaryPayoffs) {
    const auto check = [](Real f, Real k, FlatVolatility vol) {
        constexpr Real discount = 0.96;
        constexpr Real t = 1.25;
        Real cash_sum = 0.0;
        Real asset_sum = 0.0;
        for (const auto side : {OptionType::Call, OptionType::Put}) {
            const auto cash = european_digital_price(
                CashOrNothingPayoff{side, k, 2.0}, f, vol, t, discount
            );
            const auto asset = european_digital_price(
                AssetOrNothingPayoff{side, k}, f, vol, t, discount
            );
            const auto sign = side == OptionType::Call ? 1.0 : -1.0;
            const auto vanilla = european_vanilla_price({side, k}, f, vol, t, discount);
            EXPECT_NEAR(sign * (asset - k * cash / 2.0), vanilla, 1e-14 * std::abs(f));
            cash_sum += cash;
            asset_sum += asset;
        }
        EXPECT_NEAR(cash_sum, 2.0 * discount, 1e-15);
        EXPECT_NEAR(asset_sum, f * discount, 1e-15 * std::abs(f));
    };
    check(95.0, 100.0, {0.25, VolatilityType::Lognormal});
    check(-0.005, -0.01, {0.015, VolatilityType::Normal});
}

TEST(DigitalPriceTest, PreservesStrictExerciseAndSignedAssetValues) {
    const CashOrNothingPayoff cash{OptionType::Call, 100.0, 5.0};
    const AssetOrNothingPayoff asset{OptionType::Put, 100.0};
    for (const auto type : {VolatilityType::Normal, VolatilityType::Lognormal}) {
        EXPECT_DOUBLE_EQ(european_digital_price(cash, 100.0, {0.0, type}, 1.0, 0.95), 0.0);
        EXPECT_DOUBLE_EQ(european_digital_price(asset, 100.0, {0.2, type}, 0.0, 1.0), 0.0);
    }
    EXPECT_DOUBLE_EQ(european_digital_price(
        AssetOrNothingPayoff{OptionType::Put, 0.0}, 0.0, {1.0, VolatilityType::Normal}, 1.0, 1.0
    ), -density(0.0));
    EXPECT_DOUBLE_EQ(european_digital_price(
        CashOrNothingPayoff{OptionType::Call, 0.0}, 10.0, {0.2, VolatilityType::Lognormal}, 1.0, 0.95
    ), 0.95);
    EXPECT_THROW(static_cast<void>(european_digital_price(
        cash, -1.0, {0.2, VolatilityType::Lognormal}, 1.0, 1.0
    )), InvalidArgumentError);
}

TEST(VarianceReductionTest, FitsSignedControlAndHandlesConstantControls) {
    Size draws = 0;
    const auto sample = [&] {
        const auto x = static_cast<Real>(++draws);
        return ControlledObservation{8.0 - 3.0 * x, x};
    };
    const auto beta = fit_control_variate(sample, 8);
    EXPECT_EQ(draws, 8u);
    EXPECT_DOUBLE_EQ(beta, -3.0);
    EXPECT_DOUBLE_EQ(sample().adjusted(beta), 8.0);
    EXPECT_DOUBLE_EQ(fit_control_variate([] { return ControlledObservation{1.0, 0.0}; }, 3), 0.0);
    EXPECT_THROW(static_cast<void>(fit_control_variate(sample, 1)), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(fit_control_variate([] {
        return ControlledObservation{constants::infinity, 1.0};
    }, 2)), NumericalError);
}

TEST(MonteCarloTest, DiscountsSignedPayoffsAndComputesSampleError) {
    Real next = 97.0;
    auto sampler = [&] { return next += 1.0; };
    const auto result = monte_carlo_price(ForwardPayoff{100.0}, sampler, 3, 0.5);
    EXPECT_EQ(result.samples, 3u);
    EXPECT_DOUBLE_EQ(next, 100.0);
    EXPECT_DOUBLE_EQ(result.price, -0.5);
    EXPECT_DOUBLE_EQ(result.standard_error, 0.5 / std::sqrt(3.0));
}

TEST(MonteCarloTest, AcceptsStructuredStatesAndZeroVariance) {
    const auto sample = [] { return std::pair{102.0, 108.0}; };
    const auto payoff = [](const auto& state) { return state.second - state.first; };
    const auto result = monte_carlo_price(payoff, sample, 2, 1.02);
    EXPECT_DOUBLE_EQ(result.price, 1.02 * 6.0);
    EXPECT_DOUBLE_EQ(result.standard_error, 0.0);
}

TEST(MonteCarloTest, MatchesBlack76AndBachelierWithSeededStreams) {
    nexusq::math::PseudoRandomGenerator generator{4173};
    nexusq::math::NormalDistribution z{generator};
    constexpr Size samples = 100000;
    constexpr Real discount = 0.97;
    const auto black = monte_carlo_price(
        call, [&] { return 100.0 * std::exp(0.2 * z.sample() - 0.02); }, samples, discount
    );
    const auto normal = monte_carlo_price(
        put, [&] { return 100.0 + 20.0 * z.sample(); }, samples, discount
    );

    // Five standard errors allow for sampling noise in the two independent estimates.
    EXPECT_GT(black.standard_error, 0.0);
    EXPECT_NEAR(black.price, black76_price(call, 100.0, 0.2, 1.0, discount),
                5.0 * black.standard_error);
    EXPECT_NEAR(normal.price, bachelier_price(put, 100.0, 20.0, 1.0, discount),
                5.0 * normal.standard_error);

    // For the ATM normal put, the second raw moment is half the variance of the forward.
    const auto variance = 400.0 * (0.5 - 0.5 / std::numbers::pi);
    const auto expected_error = discount * std::sqrt(variance / samples);
    EXPECT_NEAR(normal.standard_error, expected_error, 0.03 * expected_error);
}

TEST(MonteCarloTest, RejectsBadInputsBeforeSamplingAndDetectsNonFiniteValues) {
    Size draws = 0;
    const auto sample = [&] {
        ++draws;
        return 100.0;
    };
    EXPECT_THROW(static_cast<void>(monte_carlo_price(call, sample, 1, 1.0)), InvalidArgumentError);
    for (const auto bad : {0.0, -1.0, constants::quiet_nan, constants::infinity}) {
        EXPECT_THROW(static_cast<void>(monte_carlo_price(call, sample, 2, bad)), InvalidArgumentError);
    }
    EXPECT_EQ(draws, 0u);
    const auto invalid = [](Real) { return constants::quiet_nan; };
    EXPECT_THROW(static_cast<void>(monte_carlo_price(invalid, sample, 2, 1.0)), NumericalError);
    EXPECT_EQ(draws, 1u);
}

TEST(Black76Test, MatchesIntegratedLognormalPayoff) {
    const Real forward = 92.0;
    const Real deviation = 0.30 * std::sqrt(1.5);
    const Real drift = -0.5 * deviation * deviation;
    const Real threshold = (std::log(call.strike() / forward) - drift) / deviation;
    const auto expected = 0.94 * nexusq::math::gauss_legendre(
        [&](Real z) {
            return call(forward * std::exp(drift + deviation * z)) * density(z);
        },
        threshold, 12.0, 64
    );
    EXPECT_NEAR(black76_price(call, forward, 0.30, 1.5, 0.94), expected, 1e-12);
}

TEST(BachelierTest, MatchesIntegratedPutWithNegativeForwardAndStrike) {
    const VanillaPayoff option{OptionType::Put, -0.012};
    const Real forward = -0.005;
    const Real deviation = 0.01 * std::sqrt(0.75);
    const auto expected = 1.02 * nexusq::math::gauss_legendre(
        [&](Real z) {
            return option(forward + deviation * z) * density(z);
        },
        -12.0, (option.strike() - forward) / deviation, 64
    );
    EXPECT_NEAR(bachelier_price(option, forward, 0.01, 0.75, 1.02), expected, 1e-16);
}

TEST(EuropeanVanillaTest, SatisfiesDiscountedPutCallParity) {
    for (const auto forward : {80.0, 100.0, 120.0}) {
        const auto parity = 1.03 * (forward - call.strike());
        EXPECT_NEAR(
            black76_price(call, forward, 0.2, 2.0, 1.03)
                - black76_price(put, forward, 0.2, 2.0, 1.03),
            parity, 2e-14
        );
        EXPECT_NEAR(
            bachelier_price(call, forward, 20.0, 2.0, 1.03)
                - bachelier_price(put, forward, 20.0, 2.0, 1.03),
            parity, 2e-14
        );
    }
}

TEST(EuropeanVanillaTest, DiscountsIntrinsicValueAtZeroTimeOrVolatility) {
    for (const auto price : {black76_price, bachelier_price}) {
        EXPECT_DOUBLE_EQ(price(call, 110.0, 0.0, 1.0, 0.95), 9.5);
        EXPECT_DOUBLE_EQ(price(put, 90.0, 0.2, 0.0, 1.0), 10.0);
        EXPECT_DOUBLE_EQ(price(call, 90.0, 0.0, 0.0, 1.0), 0.0);
    }
}

TEST(Black76Test, HandlesZeroStrikeAndTinyAtTheMoneyVolatility) {
    EXPECT_DOUBLE_EQ(black76_price({OptionType::Call, 0.0}, 100.0, 0.2, 1.0, 0.9), 90.0);
    EXPECT_DOUBLE_EQ(black76_price({OptionType::Put, 0.0}, 100.0, 0.2, 1.0, 0.9), 0.0);
    EXPECT_DOUBLE_EQ(
        black76_price(call, 100.0, 1e-16, 1.0, 1.0),
        1e-14 / std::sqrt(2.0 * std::numbers::pi)
    );
}

TEST(Black76Test, PreservesTimeValueOneTickOutOfTheMoney) {
    constexpr auto step = constants::machine_epsilon;
    const VanillaPayoff option{OptionType::Call, 1.0 + step};
    // In units of one tick the payoff tends to max(Z - 1, 0).
    const auto expected = nexusq::math::gauss_legendre(
        [](Real z) { return (z - 1.0) * density(z); }, 1.0, 12.0, 64
    );
    EXPECT_NEAR(black76_price(option, 1.0, step, 1.0, 1.0) / step, expected, 2e-15);
}

TEST(BachelierTest, AtTheMoneyUsesAbsoluteVolatility) {
    EXPECT_DOUBLE_EQ(
        bachelier_price({OptionType::Put, 0.0}, 0.0, 0.01, 4.0, 0.97),
        0.97 * 0.02 / std::sqrt(2.0 * std::numbers::pi)
    );
}

TEST(Black76Test, RejectsInvalidForwardAndStrikeEvenAtExpiry) {
    EXPECT_THROW(static_cast<void>(black76_price(call, 0.0, 0.2, 1.0, 0.9)), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(black76_price(put, -1.0, 0.0, 0.0, 1.0)), InvalidArgumentError);
    EXPECT_THROW(
        static_cast<void>(black76_price({OptionType::Call, -1.0}, 10.0, 0.0, 0.0, 1.0)),
        InvalidArgumentError
    );
}

TEST(EuropeanVanillaTest, RejectsInvalidParametersAndOverflow) {
    const auto max = std::numeric_limits<Real>::max();
    for (const auto price : {black76_price, bachelier_price}) {
        for (const auto bad : {-1.0, constants::infinity, constants::quiet_nan}) {
            EXPECT_THROW(static_cast<void>(price(call, 100.0, bad, 0.0, 1.0)), InvalidArgumentError);
            EXPECT_THROW(static_cast<void>(price(call, 100.0, 0.0, bad, 1.0)), InvalidArgumentError);
            EXPECT_THROW(static_cast<void>(price(call, 100.0, 0.0, 1.0, bad)), InvalidArgumentError);
        }
        EXPECT_THROW(static_cast<void>(price(call, 100.0, 0.2, 1.0, 0.0)), InvalidArgumentError);
        EXPECT_THROW(
            static_cast<void>(price(call, constants::quiet_nan, 0.0, 0.0, 1.0)),
            InvalidArgumentError
        );
        EXPECT_THROW(static_cast<void>(price(call, 100.0, max, 4.0, 1.0)), NumericalError);
        EXPECT_THROW(static_cast<void>(price(call, max, 0.0, 1.0, 2.0)), NumericalError);
    }
}

TEST(EuropeanVanillaTest, UsesMarketVolatilityConventionAndAbsolutePayoffStrike) {
    const Date today{2025, 1, 1};
    const auto expiry = today.add_years(1);
    MarketData market{today};
    market.add_discount_curve("ois", Currency::EUR, {today, {expiry}, {0.95}});
    market.add_flat_volatility("normal", 20.0, VolatilityType::Normal);
    market.add_volatility_surface("smile", {
        today, {expiry, today.add_years(2)}, {-0.1, 0.1},
        {{0.18, 0.22}, {0.20, 0.24}}, VolatilityType::Lognormal,
        StrikeType::LogForwardMoneyness
    });

    const auto& surface = market.volatility_surface("smile");
    const auto discount = market.discount_curve("ois").discount_factor(expiry);
    const auto time = year_fraction(today, expiry, surface.day_count());
    const Real forward = 100.0;
    const auto vol = surface.volatility(
        expiry, call.strike(), StrikeType::Absolute, {.forward = forward}
    );
    EXPECT_DOUBLE_EQ(
        european_vanilla_price(call, forward, {vol, surface.type()}, time, discount),
        black76_price(call, forward, 0.20, 1.0, 0.95)
    );
    EXPECT_DOUBLE_EQ(
        european_vanilla_price(put, forward, market.flat_volatility("normal"), time, discount),
        bachelier_price(put, forward, 20.0, 1.0, 0.95)
    );
    EXPECT_THROW(
        static_cast<void>(european_vanilla_price(
            call, forward, {0.2, static_cast<VolatilityType>(99)}, time, discount
        )),
        InvalidArgumentError
    );
}
