#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/common/payoffs/payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/currency.hpp>
#include <quant/core/types/date.hpp>
#include <quant/equity/instruments/barrier_option.hpp>
#include <quant/equity/instruments/early_exercise_option.hpp>
#include <quant/equity/instruments/european_option.hpp>
#include <quant/equity/models/dupire.hpp>
#include <quant/equity/models/heston.hpp>
#include <quant/equity/models/lsv.hpp>
#include <quant/equity/pricers/black_scholes.hpp>
#include <quant/equity/pricers/dupire.hpp>
#include <quant/equity/pricers/early_exercise.hpp>
#include <quant/equity/pricers/heston.hpp>
#include <quant/equity/pricers/longstaff_schwartz.hpp>
#include <quant/equity/pricers/lsv.hpp>
#include <quant/math/interpolation/interpolation_policy.hpp>
#include <quant/math/random/pseudo_random_generator.hpp>

using namespace nexusq::common;
using namespace nexusq::core;
using namespace nexusq::equity;

namespace {

const Date today{2025, 1, 1};
const Date expiry = today.add_days(365);
const Date middle = today.add_days(180);
const Equity stock{"ABC", Currency::EUR};
const EuropeanOption call{stock, expiry, {OptionType::Call, 100.0}};
const EuropeanOption put{stock, expiry, {OptionType::Put, 100.0}};
constexpr FlatVolatility flat{0.20, VolatilityType::Lognormal};

MarketData make_market(Real spot = 100.0) {
    MarketData market{today};
    market.add_spot(stock.spot_id, spot);
    market.add_discount_curve("ois", Currency::EUR, {today, {expiry}, {std::exp(-0.05)}});
    return market;
}

DupireLocalVolatility local_surface(
    const MarketData& market,
    DayCountConvention basis = DayCountConvention::Actual365Fixed,
    Real slope = 0.0
) {
    const std::vector<Real> row{0.2 - slope, 0.2 + slope};
    const VolatilitySurface surface{today, {middle, expiry}, {-1.0, 1.0},
        {row, row}, VolatilityType::Lognormal, StrikeType::LogForwardMoneyness, basis};
    return {stock, market, "ois", surface, {middle, expiry},
        {-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8}, DividendYield{0.02},
        nexusq::math::ExtrapolationPolicy::Flat};
}

} // namespace

TEST(LsvTest, DeterministicVarianceRecoversLocalVolatilityOnDifferentClock) {
    const auto market = make_market();
    const auto local = local_surface(market, DayCountConvention::Actual360);
    const HestonModel heston{0.09, 2.0, 0.04, 0.0, -0.6};
    nexusq::math::PseudoRandomGenerator rng{441};
    const LsvModel model{local, heston, rng, {100, 4, 4}};
    const auto slices = model.through(expiry);
    ASSERT_EQ(slices.size(), 2u);
    const auto sigma = 0.2 * std::sqrt(365.0 / 360.0);
    EXPECT_NEAR(slices[0].leverage(0, 0.0) * 0.3, sigma, 1e-14);
    const auto variance = 0.04 + 0.05 * std::exp(-2.0 * 180.0 / 365.0);
    EXPECT_NEAR(slices[1].leverage(0, 0.1) * std::sqrt(variance), sigma, 1e-14);
    const auto expected = black_scholes_price(
        call, market, "ois", FlatVolatility{sigma, VolatilityType::Lognormal}, DividendYield{0.02}
    );
    const auto result = lsv_monte_carlo_price(call, model, rng, 40000);
    EXPECT_NEAR(result.price, expected, 4.0 * result.standard_error);
}

TEST(LsvTest, FitsConditionalVarianceAndRepricesSkewOnIndependentPaths) {
    const auto market = make_market();
    const auto local = local_surface(market, DayCountConvention::Actual365Fixed, -0.025);
    const HestonModel heston{0.04, 2.0, 0.04, 0.25, -0.7};
    nexusq::math::PseudoRandomGenerator calibration{1357};
    const LsvModel model{local, heston, calibration, {20000, 32, 32}};
    const auto& second = model.through(expiry).back();
    EXPECT_GT(second.leverage(0, 0.1), second.leverage(0, -0.1));
    nexusq::math::PseudoRandomGenerator pricing{2468};
    for (const auto& option : {EuropeanOption{stock, middle, {OptionType::Put, 95.0}},
                               EuropeanOption{stock, expiry, {OptionType::Call, 110.0}}}) {
        const auto estimate = lsv_monte_carlo_price(option, model, pricing, 40000);
        const auto target = dupire_price(option, local, 1.6, 480, 300);
        EXPECT_EQ(estimate.samples, 40000u);
        EXPECT_GT(estimate.standard_error, 0.0);
        EXPECT_NEAR(estimate.price, target, 4.0 * estimate.standard_error);
    }
}

TEST(LsvTest, BarrierParityUsesOnlyScheduledObservationsAndPaysRebateAtExpiry) {
    nexusq::math::PseudoRandomGenerator rng{77};
    const LsvModel model{local_surface(make_market()), {0.04, 2.0, 0.04, 0.2, -0.6},
                         rng, {4000, 12, 8}};
    BarrierOption barrier{stock, expiry, call.payoff, {middle}, BarrierType::UpAndIn, 115.0, 1.5};
    const auto price = [&](const auto& option) {
        rng.seed(888);
        return lsv_monte_carlo_price(option, model, rng, 10000).price;
    };
    const auto in = price(barrier);
    barrier.type = BarrierType::UpAndOut;
    const auto out = price(barrier);
    EXPECT_NEAR(in + out, price(call) + 1.5 * std::exp(-0.05), 5e-12);
    barrier.monitoring_dates.push_back(expiry);
    EXPECT_LT(price(barrier), out);
    barrier.monitoring_dates = {middle.add_days(1)};
    EXPECT_THROW(price(barrier), InvalidArgumentError);
}

TEST(LsvTest, RejectsInvalidCalibrationAndIncompatibleContracts) {
    const auto local = local_surface(make_market());
    nexusq::math::PseudoRandomGenerator rng{89};
    const HestonModel heston{0.04, 2.0, 0.04, 0.25, -0.7};
    EXPECT_THROW(LsvModel(local, heston, rng, {100, 4, 0}), InvalidArgumentError);
    EXPECT_THROW(LsvModel(local, heston, rng, {10, 6, 4}), InvalidArgumentError);
    EXPECT_THROW(LsvModel(local, {0.0, 2.0, 0.04, 0.25, -0.7}, rng), InvalidArgumentError);
    const LsvModel model{local, heston, rng, {100, 4, 2}};
    EXPECT_THROW(static_cast<void>(model.through(today)), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(model.through(middle).back().leverage(2, 0.0)), OutOfRangeError);
    const EuropeanOption other{{"XYZ", Currency::EUR}, expiry, call.payoff};
    EXPECT_THROW(static_cast<void>(lsv_monte_carlo_price(other, model, rng, 10)), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(lsv_monte_carlo_price(call, model, rng, 1)), InvalidArgumentError);
}

TEST(LsvTest, HandlesTiedParticlesAndExactBarrierTouches) {
    const auto market = make_market();
    const VolatilitySurface zero{today, {middle, expiry}, {-1.0, 1.0},
        {{0.0, 0.0}, {0.0, 0.0}}, VolatilityType::Lognormal, StrikeType::LogForwardMoneyness};
    const DupireLocalVolatility local{stock, market, "ois", zero, {middle, expiry},
                                       {-0.4, -0.2, 0.2, 0.4}};
    nexusq::math::PseudoRandomGenerator rng{997};
    const LsvModel model{local, {0.04, 2.0, 0.04, 0.3, -0.7}, rng, {101, 7, 8}};
    const auto level = local.through(middle).back().forward;
    const BarrierOption option{stock, expiry, call.payoff, {middle}, BarrierType::DownAndOut,
                               level, 3.0};
    const auto result = lsv_monte_carlo_price(option, model, rng, 100);
    EXPECT_NEAR(result.price, 3.0 * std::exp(-0.05), 1e-14);
    EXPECT_DOUBLE_EQ(result.standard_error, 0.0);
}

TEST(HestonTest, ResolvesShortDatedWingTimeValues) {
    MarketData market{today};
    market.add_spot(stock.spot_id, 100.0);
    market.add_discount_curve("ois", Currency::EUR, {today, {expiry}, {1.0}});
    const HestonModel model{0.04, 1.5, 0.04, 0.3, -0.7};
    const auto price = [&](Real strike) {
        const EuropeanOption option{stock, today.add_days(7), {OptionType::Call, strike}};
        return heston_price(option, market, "ois", model);
    };
    EXPECT_GT(price(120.0), price(125.0));
    EXPECT_GT(price(125.0), 0.0);

    // rho = 1, kappa = theta = xi/2. V(T) is a squared normal and
    // log(S/F) = (V(T) - v0 - kappa*theta*T)/xi. Tilting by S/F
    // divides the normal mean and variance by the decay factor.
    const HestonModel special{0.04, 0.15, 0.15, 0.3, 1.0};
    const auto t = 7.0 / 365.0;
    const auto decay = std::exp(-0.15 * t);
    const auto cutoff = std::sqrt(0.04 + 0.15 * 0.15 * t + 0.3 * std::log(1.25));
    const auto tail = [&](Real scale) {
        const auto mean = 0.2 * std::sqrt(decay) / scale;
        const auto width = std::sqrt(0.3 * (-std::expm1(-0.15 * t)) / scale);
        return 0.5 * (std::erfc((cutoff - mean) / width) + std::erfc((cutoff + mean) / width));
    };
    const auto expected = 100.0 * tail(decay) - 125.0 * tail(1.0);
    const EuropeanOption option{stock, today.add_days(7), {OptionType::Call, 125.0}};
    EXPECT_NEAR(heston_price(option, market, "ois", special), expected, 1e-8 * expected);
}

TEST(HestonTest, MatchesIndependentFourierBenchmarks) {
    // QuantLib test-suite/hestonmodel.cpp, testAnalyticVsCached.
    // Scale rates and variance dynamics from 0.7 years to one year.
    constexpr Real t = 0.7;
    MarketData market{today};
    market.add_spot(stock.spot_id, std::exp(-0.03 * t));
    market.add_discount_curve("ois", Currency::EUR, {today, {expiry}, {std::exp(-0.05 * t)}});
    const HestonModel model{0.09 * t, 1.2 * t, 0.08 * t, 1.8 * t, -0.45};
    const auto price = [&](Real strike) {
        const EuropeanOption option{stock, expiry, {OptionType::Call, strike}};
        return heston_price(option, market, "ois", model, DividendYield{0.02 * t});
    };
    // Recomputed with unshifted P1/P2 inversion and midpoint quadrature.
    // Halving du from 0.05 to 0.025 and doubling the cutoff from 2000
    // to 4000 left all quoted digits unchanged.
    EXPECT_NEAR(price(0.9), 0.133036975995074, 5e-11);
    EXPECT_NEAR(price(1.0), 0.064101650884346, 5e-11);
    EXPECT_NEAR(price(1.1), 0.027065002526706, 5e-11);
}

TEST(HestonTest, MatchesQuantLibCachedCall) {
    // Actual/Actual from 27 December 2004 to 28 March 2005.
    constexpr Real t = 5.0 / 366.0 + 86.0 / 365.0;
    MarketData market{today};
    market.add_spot(stock.spot_id, 1.0);
    market.add_discount_curve("ois", Currency::EUR, {today, {expiry}, {std::exp(-0.0225 * t)}});
    const HestonModel model{0.1 * t, 3.16 * t, 0.09 * t, 0.4 * t, -0.2};
    const EuropeanOption option{stock, expiry, {OptionType::Call, 1.05}};
    EXPECT_NEAR(heston_price(option, market, "ois", model, DividendYield{0.02 * t}),
                0.0404774515, 1e-10);
}

TEST(HestonTest, MatchesDeterministicVarianceLimitAndParity) {
    const auto market = make_market();
    const DividendYield yield{0.03};
    HestonModel model{0.09, 2.0, 0.04, 0.0, -0.6};
    const auto variance = 0.04 + 0.05 * (1.0 - std::exp(-2.0)) / 2.0;
    const FlatVolatility effective{std::sqrt(variance), VolatilityType::Lognormal};
    const auto exact = black_scholes_price(call, market, "ois", effective, yield);
    EXPECT_NEAR(heston_price(call, market, "ois", model, yield), exact, 1e-13);
    model.vol_of_variance = 1e-9;
    EXPECT_NEAR(heston_price(call, market, "ois", model, yield), exact, 1e-7);
    model.vol_of_variance = 0.5;
    const auto c = heston_price(call, market, "ois", model, yield);
    const auto p = heston_price(put, market, "ois", model, yield);
    EXPECT_NEAR(c - p, 100.0 * (std::exp(-0.03) - std::exp(-0.05)), 1e-12);
}

TEST(HestonTest, FullTruncationAgreesWithFourier) {
    const auto market = make_market();
    const HestonModel model{0.04, 2.0, 0.04, 0.3, -0.7};
    nexusq::math::PseudoRandomGenerator rng{1147};
    const auto result = heston_monte_carlo_price(put, market, "ois", model, rng, 40000, 128);
    EXPECT_GT(result.standard_error, 0.0);
    EXPECT_NEAR(result.price, heston_price(put, market, "ois", model), 4.0 * result.standard_error);
}

TEST(HestonTest, DeterministicMeanReversionIsExactEvenWithOneSimulationStep) {
    const auto market = make_market();
    const HestonModel model{0.0, 3.0, 0.09, 0.0, 0.5};
    nexusq::math::PseudoRandomGenerator rng{91};
    const auto result = heston_monte_carlo_price(call, market, "ois", model, rng, 40000, 1);
    EXPECT_NEAR(result.price, heston_price(call, market, "ois", model), 4.0 * result.standard_error);
    EXPECT_THROW(static_cast<void>(heston_monte_carlo_price(
        call, market, "ois", model, rng, 100, 0
    )), InvalidArgumentError);
}

TEST(HestonTest, HandlesExpiryZeroVarianceAndInvalidInputs) {
    const auto market = make_market(110.0);
    HestonModel model{0.0, 0.0, 0.1, 0.3, -1.0};
    EXPECT_NEAR(heston_price(call, market, "ois", model), 110.0 - 100.0 * std::exp(-0.05), 3e-14);
    model.initial_variance = 0.04;
    EXPECT_DOUBLE_EQ(heston_price({stock, today, call.payoff}, market, "ois", model), 10.0);
    model.correlation = 1.01;
    EXPECT_THROW(static_cast<void>(heston_price(call, market, "ois", model)), InvalidArgumentError);
    model.correlation = 1.0;
    model.vol_of_variance = -0.1;
    EXPECT_THROW(static_cast<void>(heston_price(call, market, "ois", model)), InvalidArgumentError);
}

TEST(DupireTest, RepricesFlatSmileWithTermVarianceAndYield) {
    const auto market = make_market();
    const DividendYield yield{0.03};
    const VolatilitySurface implied{today, {middle, expiry}, {10.0, 700.0},
        {{0.18, 0.18}, {0.22, 0.22}}, VolatilityType::Lognormal,
        DayCountConvention::Actual360};
    const DupireLocalVolatility model{stock, market, "ois", implied, {middle, expiry},
        {-1.8, -1.6, 0.0, 1.6, 1.8}, yield};
    const auto slices = model.through(expiry);
    ASSERT_EQ(slices.size(), 2u);
    EXPECT_NEAR(slices[0].local_volatility(0.1), 0.18, 1e-14);
    const auto expected = (0.22 * 0.22 * 365.0 - 0.18 * 0.18 * 180.0) / 185.0;
    EXPECT_NEAR(slices[1].variance(-0.12), expected, 1e-14);
    for (const auto& option : {call, put}) {
        const auto exact = black_scholes_price(option, market, "ois", implied, yield);
        EXPECT_NEAR(dupire_price(option, model, 1.6, 640, 600), exact, 0.001);
    }
}

TEST(DupireTest, UsesSmileCurvatureAndExplicitWings) {
    const auto market = make_market();
    const VolatilitySurface smile{today, {middle, expiry}, {-0.2, 0.0, 0.2, 0.4},
        {{0.21, 0.2, 0.21, 0.24}, {0.21, 0.2, 0.21, 0.24}},
        VolatilityType::Lognormal, StrikeType::LogForwardMoneyness};
    const DupireLocalVolatility model{stock, market, "ois", smile, {expiry},
        {-0.2, 0.0, 0.2, 0.4}, {}, nexusq::math::ExtrapolationPolicy::Flat};
    const auto& slice = model.through(expiry).back();
    const auto curvature = (0.21 * 0.21 - 0.2 * 0.2) / (0.2 * 0.2);
    EXPECT_NEAR(slice.variance(0.0), 0.04 / (1.0 + 0.5 * curvature), 1e-14);
    EXPECT_EQ(slice.variance(-1.0), slice.variance(0.0));
    EXPECT_THROW(static_cast<void>(DupireLocalVolatility(
        stock, market, "ois", smile, {expiry}, {-0.3, 0.0, 0.2, 0.4}
    )), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(model.through(middle)), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(dupire_price(call, model, 1.5, 101)), InvalidArgumentError);
    const EuropeanOption otm{stock, expiry, {OptionType::Call, 130.0}};
    EXPECT_THROW(static_cast<void>(dupire_price(otm, model, 0.1)), InvalidArgumentError);
}

TEST(DupireTest, RepricesSmoothForwardSkewAcrossStrikes) {
    const auto market = make_market();
    const VolatilitySurface skew{today, {today.add_days(1), expiry}, {-2.0, 2.0},
        {{0.25, 0.15}, {0.25, 0.15}}, VolatilityType::Lognormal, StrikeType::LogForwardMoneyness};
    std::vector<Date> dates;
    for (int month = 1; month <= 12; ++month) {
        dates.push_back(today.add_months(month));
    }
    std::vector<Real> strikes;
    for (int i = -34; i <= 34; ++i) {
        strikes.push_back(i * 0.05);
    }
    const DupireLocalVolatility model{stock, market, "ois", skew, dates, strikes};
    for (const auto strike : {85.0, 100.0, 115.0}) {
        const EuropeanOption option{stock, expiry, {OptionType::Call, strike}};
        const auto exact = black_scholes_price(option, market, "ois", skew);
        EXPECT_NEAR(dupire_price(option, model, 1.6, 640, 100), exact, 0.002);
    }
}

TEST(DupireTest, RejectsButterflyAtExpiryEvenWhenMidpointDensityIsPositive) {
    const std::vector<Real> k{-0.1, 0.0, 0.1, 0.2};
    const std::vector<Real> row{0.16, 0.20, 0.16, 0.16};
    const VolatilitySurface implied{today, {middle, expiry}, k, {row, row},
        VolatilityType::Lognormal, StrikeType::LogForwardMoneyness};
    EXPECT_THROW(DupireLocalVolatility(stock, make_market(), "ois", implied, {expiry}, k),
                 InvalidArgumentError);
}

TEST(DupireTest, RejectsCalendarAndButterflyViolations) {
    const auto market = make_market();
    const auto build = [&](const VolatilitySurface& surface) {
        return DupireLocalVolatility{stock, market, "ois", surface, {middle, expiry},
            {-0.1, 0.0, 0.1, 0.2}};
    };
    const VolatilitySurface calendar{today, {middle, expiry}, {-0.1, 0.2},
        {{0.5, 0.5}, {0.1, 0.1}}, VolatilityType::Lognormal, StrikeType::LogForwardMoneyness};
    const VolatilitySurface butterfly{today, {middle, expiry}, {-0.1, 0.0, 0.1, 0.2},
        {{0.1, 0.5, 0.1, 0.1}, {0.1, 0.5, 0.1, 0.1}},
        VolatilityType::Lognormal, StrikeType::LogForwardMoneyness};
    EXPECT_THROW(build(calendar), InvalidArgumentError);
    EXPECT_THROW(build(butterfly), InvalidArgumentError);
}

TEST(LongstaffSchwartzTest, PricesOnFreshPathsAgainstTreeAndBermudanExercise) {
    const auto market = make_market();
    const AmericanOption american{stock, expiry, put.payoff};
    const BermudanOption bermudan{stock, expiry, put.payoff, {middle}};
    nexusq::math::PseudoRandomGenerator rng{7321};
    const auto check = [&](const auto& option) {
        const auto result = longstaff_schwartz_price(
            option, market, "ois", flat, rng, 80000, 40000, 50
        );
        const auto tree = trinomial_price(option, market, "ois", flat, 1460);
        EXPECT_EQ(result.samples, 80000u);
        EXPECT_GT(result.standard_error, 0.0);
        EXPECT_NEAR(result.price, tree, 4.0 * result.standard_error);
        EXPECT_GT(result.price, black_scholes_price(put, market, "ois", flat));
    };
    check(american);
    check(bermudan);
}

TEST(LongstaffSchwartzTest, HandlesImmediateExerciseAndDeterministicPayoffs) {
    nexusq::math::PseudoRandomGenerator rng{765};
    const BermudanOption option{stock, expiry, put.payoff, {today}};
    const auto immediate = longstaff_schwartz_price(option, make_market(20.0), "ois", flat, rng, 500, 500);
    EXPECT_DOUBLE_EQ(immediate.price, 80.0);
    EXPECT_DOUBLE_EQ(immediate.standard_error, 0.0);
    const AmericanOption american{stock, expiry, put.payoff};
    const auto known = longstaff_schwartz_price(
        american, make_market(90.0), "ois", {0.0, VolatilityType::Lognormal}, rng, 100, 100
    );
    EXPECT_DOUBLE_EQ(known.price, 10.0);
    EXPECT_EQ(known.samples, 0u);
    EXPECT_THROW(static_cast<void>(longstaff_schwartz_price(
        option, make_market(), "ois", flat, rng, 100, 2
    )), InvalidArgumentError);
}

TEST(LongstaffSchwartzTest, SkipsDominatedExerciseForNonDividendPayingCall) {
    const auto market = make_market();
    const AmericanOption american{stock, expiry, call.payoff};
    nexusq::math::PseudoRandomGenerator rng{487};
    const auto estimate = longstaff_schwartz_price(american, market, "ois", flat, rng, 10000, 1000);
    rng.seed(487);
    const auto european = longstaff_schwartz_price(call, market, "ois", flat, rng, 10000, 1000);
    EXPECT_DOUBLE_EQ(estimate.price, european.price);
    EXPECT_DOUBLE_EQ(estimate.standard_error, european.standard_error);
}
