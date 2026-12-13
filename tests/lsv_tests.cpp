#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/common/payoffs/digital_payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/currency.hpp>
#include <quant/equity/instruments/european_option.hpp>
#include <quant/equity/models/lsv.hpp>
#include <quant/equity/pricers/black_scholes.hpp>
#include <quant/equity/pricers/lsv.hpp>
#include <quant/ir/models/gaussian_rates.hpp>
#include <quant/math/random/pseudo_random_generator.hpp>

using namespace nexusq::common;
using namespace nexusq::core;
using namespace nexusq::equity;
using namespace nexusq::ir;
using nexusq::math::PseudoRandomGenerator;

namespace {

const Date today{2025, 1, 1};
const Date middle = today.add_days(180);
const Date expiry = today.add_days(365);
const Equity stock{"ABC", Currency::EUR};
const EuropeanOption call{stock, expiry, {OptionType::Call, 100.0}};
constexpr HestonModel fixed{0.04, 0.0, 0.04, 0.0, 0.0};

MarketData market_data() {
    MarketData market{today};
    market.add_spot(stock.spot_id, 100.0);
    market.add_discount_curve("ois", Currency::EUR, {today, {middle, expiry}, {1.01, 0.96}});
    return market;
}

DupireLocalVolatility target() {
    const VolatilitySurface implied{today, {middle, expiry}, {-2.0, 2.0},
        {{0.2, 0.2}, {0.2, 0.2}}, VolatilityType::Lognormal, StrikeType::LogForwardMoneyness};
    return {stock, market_data(), "ois", implied, {middle, expiry},
            {-1.8, -1.6, 0.0, 1.6, 1.8}, {}, nexusq::math::ExtrapolationPolicy::Flat};
}

void check_vanilla(const LsvModel& model) {
    PseudoRandomGenerator rng{341};
    const auto result = lsv_monte_carlo_price(call, model, rng, 30000);
    const auto exact = black_scholes_price(
        call, market_data(), "ois", FlatVolatility{0.2, VolatilityType::Lognormal}
    );
    EXPECT_NEAR(result.price, exact, 4.0 * result.standard_error);
}

} // namespace

TEST(HybridLsvTest, ZeroRateVolatilityAddsNoDispersionOnOddGrids) {
    const LsvDynamics dynamics{{fixed}, Lgm1f{0.0, 0.0}, {0.6}};
    const LsvModel model{target(), dynamics, LsvPdeSettings{.rate = {-0.08, 0.08, 3}}};
    EXPECT_NEAR(model.through(expiry).back().leverage(15, 0.0), 1.0, 1e-14);
    const LsvDynamics mixed{{fixed}, GaussianHjm{{{0.2, 0.0}, {0.1, 0.01}}}, {0.6, -0.3}};
    const LsvDynamics single{{fixed}, GaussianHjm{{{0.1, 0.01}}}, {-0.3}};
    const LsvPdeSettings grid{.steps_per_slice = 8, .rate = {-0.1, 0.1, 40}};
    const LsvModel two{target(), mixed, grid};
    const LsvModel one{target(), single, grid};
    EXPECT_NEAR(two.through(expiry).back().leverage(7, 0.1),
                one.through(expiry).back().leverage(7, 0.1), 1e-13);
}

TEST(HybridLsvTest, RepricingReusesPathsAcrossDatesAndPreservesQuoteOrder) {
    const LsvDynamics dynamics{{fixed}, Lgm1f{0.1, 0.01}, {-0.2}};
    PseudoRandomGenerator training{729}, pricing{341};
    const LsvModel model{target(), dynamics, training, {10000, 20, 12}};
    const EuropeanOption put{stock, middle, {OptionType::Put, 95.0}};
    const EuropeanOption wing{stock, expiry, {OptionType::Call, 125.0}};
    std::vector<LsvRepricingQuote> quotes;
    for (const auto& option : {wing, put, call}) {
        const auto target_price = black_scholes_price(
            option, market_data(), "ois", FlatVolatility{0.2, VolatilityType::Lognormal}
        );
        quotes.push_back({option, target_price});
    }
    const auto report = lsv_repricing(model, quotes, pricing, 30000);
    ASSERT_EQ(report.size(), quotes.size());
    for (Size i = 0; i < report.size(); ++i) {
        const auto& row = report[i];
        EXPECT_EQ(row.expiry, quotes[i].option.expiry);
        EXPECT_EQ(row.strike, quotes[i].option.payoff.strike());
        EXPECT_EQ(row.type, quotes[i].option.payoff.type());
        EXPECT_EQ(row.target_price, quotes[i].target_price);
        ASSERT_TRUE(row.standardized_error());
        EXPECT_LT(std::abs(*row.standardized_error()), 4.0);
    }
    pricing.seed(341);
    const auto single = lsv_monte_carlo_price(wing, model, pricing, 30000);
    EXPECT_NEAR(report.front().estimate.price, single.price, 1e-13);
    EXPECT_NEAR(report.front().estimate.standard_error, single.standard_error, 1e-13);
    EXPECT_THROW(static_cast<void>(lsv_repricing(model, {}, pricing, 10)), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(lsv_repricing(model, quotes, pricing, 1)), InvalidArgumentError);
    quotes.front().target_price = -1.0;
    EXPECT_THROW(static_cast<void>(lsv_repricing(model, quotes, pricing, 10)), InvalidArgumentError);
}

TEST(HybridLsvTest, RepricesFlatWingUnderJointMeshAndParticleRefinement) {
    MarketData market{today};
    market.add_spot(stock.spot_id, 100.0);
    market.add_discount_curve("ois", Currency::EUR, {today, {expiry}, {1.0}});
    const VolatilitySurface implied{today, {middle, expiry}, {-1.0, 1.0},
        {{0.2, 0.2}, {0.2, 0.2}}, VolatilityType::Lognormal, StrikeType::LogForwardMoneyness};
    const DupireLocalVolatility local{stock, market, "ois", implied, {expiry},
        {-0.1, 0.0, 0.1, 0.2}, {}, nexusq::math::ExtrapolationPolicy::Flat};
    const LsvDynamics dynamics{{{0.04, 2.0, 0.04, 0.3, -0.8}}};
    const EuropeanOption wing{stock, expiry, {OptionType::Call, 140.0}};
    const auto exact = black_scholes_price(wing, market, "ois", implied);
    const auto check = [&](const LsvModel& model) {
        PseudoRandomGenerator pricing{341};
        const auto result = lsv_monte_carlo_price(wing, model, pricing, 100000);
        EXPECT_NEAR(result.price, exact, 4.0 * result.standard_error);
    };
    check(LsvModel{local, dynamics, LsvPdeSettings{}});
    check(LsvModel{local, dynamics, LsvPdeSettings{32, {-1.2, 1.2, 320}, {-0.04, 0.28, 64}}});
    PseudoRandomGenerator training{729};
    check(LsvModel{local, dynamics, training});
    training.seed(921);
    check(LsvModel{local, dynamics, training, {40000, 64, 32}});
}

TEST(HybridLsvTest, RejectsZeroConditionalVarianceOnLastStepDuringCalibration) {
    const LsvDynamics dynamics{{{0.04, 2.0, 0.04, 0.3, -0.8}}};
    const LsvPdeSettings grid{1, {-2.0, 2.0, 200}, {-0.2, 1.0, 120}};
    EXPECT_THROW(LsvModel(target(), dynamics, grid), NumericalError);
}

TEST(HybridLsvTest, FirstPdeStepTransportsCorrelatedSpotAndVariance) {
    const LsvDynamics dynamics{{{0.04, 1.0, 0.04, 0.1, -0.5}}};
    const LsvModel pde{target(), dynamics, LsvPdeSettings{
        .steps_per_slice = 1, .log_price = {-1.0, 1.0, 200}
    }};
    // After one two-dimensional stencil step the rightmost mass has spot
    // shock sqrt(2) and zero independent variance shock.
    const auto dt = 180.0 / 365.0;
    const auto x = 0.2 * std::sqrt(2.0 * dt) - 0.02 * dt;
    const auto variance = 0.04 - 0.5 * 0.1 * 0.2 * std::sqrt(2.0 * dt);
    EXPECT_NEAR(pde.through(expiry).back().leverage(0, x), 0.2 / std::sqrt(variance), 1e-12);
}

TEST(HybridLsvTest, StochasticRateCorrectionMatchesGaussianCovariance) {
    const LsvDynamics dynamics{{fixed}, Lgm1f{0.0, 0.025}, {0.6}};
    const auto local = target();
    const auto dt = 180.0 / 365.0 / 16;
    Real covariance = 0.0;
    Real rate_variance = 0.0;
    for (int i = 0; i < 16; ++i) {
        const auto diffusion = std::sqrt(0.04 - 2.0 * covariance);
        covariance += dt * (rate_variance + 0.6 * 0.025 * diffusion);
        rate_variance += dt * 0.025 * 0.025;
    }
    const auto expected = std::sqrt(1.0 - 2.0 * covariance / 0.04);
    PseudoRandomGenerator rng{729};
    const LsvModel particles{local, dynamics, rng, {30000, 24, 16}};
    const LsvModel pde{local, dynamics, LsvPdeSettings{
        .steps_per_slice = 16, .log_price = {-1.2, 1.2, 240}, .rate = {-0.14, 0.14, 140}
    }};
    for (const auto* model : {&particles, &pde}) {
        const auto leverage = model->through(expiry).back().leverage(0, 0.0);
        EXPECT_NEAR(leverage, expected, 0.012);
        check_vanilla(*model);
    }
}

TEST(HybridLsvTest, BothSolversSupportTwoVarianceFactorsAndStochasticFunding) {
    const LsvDynamics dynamics{
        {{0.02, 2.0, 0.02, 0.10, -0.6}, {0.02, 1.0, 0.02, 0.08, -0.35}},
        GaussianHjm{{{0.15, 0.007}}}, {-0.2}
    };
    const auto local = target();
    PseudoRandomGenerator rng{921};
    const LsvModel particles{local, dynamics, rng, {12000, 24, 8}};
    const LsvModel pde{local, dynamics, LsvPdeSettings{
        .steps_per_slice = 8, .log_price = {-1.2, 1.2, 60},
        .variance = {-0.04, 0.16, 20}, .rate = {-0.06, 0.06, 12}
    }};
    EXPECT_LT(pde.lost_mass(), 1e-4);
    for (const auto* model : {&particles, &pde}) {
        const auto& last = model->through(expiry).back();
        EXPECT_GT(last.leverage(0, 0.1), last.leverage(0, -0.1));
        check_vanilla(*model);
    }
}

TEST(HybridLsvTest, TwoRateFactorsPreserveInitialDiscountsAndDiscountedStock) {
    const LsvDynamics dynamics{{fixed}, GaussianHjm{{{0.1, 0.02}, {0.5, 0.015}}}, {0.3, -0.4}};
    PseudoRandomGenerator rng{273};
    const LsvModel model{target(), dynamics, rng, {10000, 16, 12}};
    const EuropeanDigital bond{stock, expiry, CashOrNothingPayoff{OptionType::Call, 0.0}};
    const EuropeanDigital share{stock, expiry, AssetOrNothingPayoff{OptionType::Call, 0.0}};
    const auto df = lsv_monte_carlo_price(bond, model, rng, 50000);
    const auto prepaid = lsv_monte_carlo_price(share, model, rng, 50000);
    EXPECT_GT(df.standard_error, 0.0);
    EXPECT_NEAR(df.price, 0.96, 4.0 * df.standard_error);
    EXPECT_NEAR(prepaid.price, 100.0, 4.0 * prepaid.standard_error);
}

TEST(HybridLsvTest, RejectsInvalidCorrelationAndExcessiveMeshLoss) {
    const auto local = target();
    const LsvDynamics invalid{{fixed}, GaussianHjm{{{0.1, 0.02}, {0.2, 0.02}}}, {0.9, 0.9}};
    EXPECT_THROW(LsvModel(local, invalid, LsvPdeSettings{}), InvalidArgumentError);
    const LsvDynamics model{{{0.04, 1.0, 0.04, 0.2, -0.5}}};
    LsvPdeSettings mesh;
    mesh.log_price = {-0.01, 0.01, 10};
    EXPECT_THROW(LsvModel(local, model, mesh), NumericalError);
    mesh.log_price.intervals = 0;
    EXPECT_THROW(LsvModel(local, model, mesh), InvalidArgumentError);
}

TEST(HybridLsvTest, FiveDimensionalGridSupportsTwoHjmAndTwoVarianceFactors) {
    const LsvDynamics dynamics{
        {{0.02, 0.5, 0.02, 0.04, -0.5}, {0.02, 1.0, 0.02, 0.05, -0.3}},
        GaussianHjm{{{0.1, 0.005}, {0.4, 0.004}}}, {0.15, -0.1}
    };
    const LsvModel pde{target(), dynamics, LsvPdeSettings{
        .steps_per_slice = 2, .log_price = {-1.5, 1.5, 60},
        .variance = {-0.02, 0.1, 12}, .rate = {-0.04, 0.04, 8}
    }};
    EXPECT_NEAR(pde.through(middle).front().leverage(0, 0.0), 1.0, 1e-14);
    EXPECT_GT(pde.through(expiry).back().leverage(1, 0.0), 0.0);
    check_vanilla(pde);
}
