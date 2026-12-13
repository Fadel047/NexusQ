#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include <quant/core/errors/exceptions.hpp>
#include <quant/ir/calibration/gaussian_rates.hpp>
#include <quant/ir/models/gaussian_rates.hpp>

using namespace nexusq::ir;

namespace {

using namespace nexusq::core;
using namespace nexusq::common;

const Date today{2025, 1, 1};
const DiscountCurve curve{today, {today.add_years(20)}, {std::exp(-0.03 * 20)}};

template <GaussianRateModel Model>
std::vector<CapletQuote> atm_quotes(const Model& model, VolatilityType type) {
    std::vector<CapletQuote> quotes;
    for (const auto months : {3, 6, 12, 24, 48, 72, 120, 180}) {
        const auto fixing = today.add_months(months);
        const auto payment = fixing.add_months(6);
        const auto accrual = year_fraction(fixing, payment, DayCountConvention::Actual360);
        const auto df = curve.discount_factor(payment);
        const auto atm = (curve.discount_factor(fixing) / df - 1.0) / accrual;
        const Caplet caplet{fixing, payment, atm};
        const auto value = gaussian_caplet_price(caplet, curve, model);
        const auto time = year_fraction(today, fixing, DayCountConvention::Actual360);
        const auto vol = type == VolatilityType::Normal
            ? value * std::sqrt(2.0 * constants::pi / time) / (df * accrual)
            : nexusq::engines::implied_volatility(
                  {OptionType::Call, atm}, atm, value, type, time, df * accrual
              );
        quotes.push_back({caplet, {vol, type}, DayCountConvention::Actual360});
    }
    return quotes;
}

} // namespace

TEST(RateCalibrationTest, ZeroReversionMatchesAtmBondOptionWithNegativeRates) {
    const auto fixing = today.add_days(365);
    const auto payment = fixing.add_days(180);
    const DiscountCurve negative{today, {fixing, payment}, {1.02, 1.03}};
    const auto atm = (1.02 / 1.03 - 1.0) / 0.5;
    const Caplet caplet{fixing, payment, atm};
    const auto deviation = 0.01 * 180.0 / 365.0;
    const auto expected = 1.02 * std::erf(deviation / std::sqrt(8.0));
    EXPECT_NEAR(gaussian_caplet_price(caplet, negative, GaussianHjm{{{0.0, 0.01}}}), expected, 1e-15);
    EXPECT_NEAR(gaussian_caplet_price(caplet, negative, Lgm1f{0.0, 0.01}), expected, 1e-15);
}

TEST(RateCalibrationTest, RecoversLgmFromNormalAndHjmFromBlackQuotes) {
    const Lgm1f lgm{0.09, 0.012};
    const auto fit = calibrate_gaussian_rates(
        curve, atm_quotes(lgm, VolatilityType::Normal), Lgm1f{0.04, 0.015}
    );
    EXPECT_NEAR(fit.model.kappa, lgm.kappa, 1e-8);
    EXPECT_NEAR(fit.model.alpha, lgm.alpha, 1e-9);
    EXPECT_LT(fit.rmse(), 2e-9);
    const GaussianHjm hjm{{{0.2, 0.014}}};
    const auto result = calibrate_gaussian_rates(
        curve, atm_quotes(hjm, VolatilityType::Lognormal), GaussianHjm{{{0.1, 0.01}}}
    );
    EXPECT_LT(result.rmse(), 2e-9);
    EXPECT_NEAR(result.model.factors[0].mean_reversion, 0.2, 1e-8);
    EXPECT_NEAR(result.model.factors[0].volatility, 0.014, 1e-9);
}

TEST(RateCalibrationTest, RecoversTwoFactorsInInitialOrder) {
    const GaussianHjm hjm{{{0.04, 0.008}, {0.8, 0.015}}};
    const auto quotes = atm_quotes(hjm, VolatilityType::Normal);
    const GaussianHjm start{{{0.5, 0.013}, {0.07, 0.01}}};
    const auto fit = calibrate_gaussian_rates(curve, quotes, start);
    ASSERT_EQ(fit.model.factors.size(), 2u);
    EXPECT_NEAR(fit.model.factors[0].mean_reversion, 0.8, 1e-6);
    EXPECT_NEAR(fit.model.factors[0].volatility, 0.015, 1e-8);
    EXPECT_NEAR(fit.model.factors[1].mean_reversion, 0.04, 1e-6);
    EXPECT_NEAR(fit.model.factors[1].volatility, 0.008, 1e-8);
    EXPECT_LT(fit.rmse(), 2e-9);
}

TEST(RateCalibrationTest, FitsNormalQuotesOnNegativeForwards) {
    const DiscountCurve negative{today, {today.add_years(10)}, {1.1}};
    std::vector<CapletQuote> quotes;
    // ATM compounded forwards under LGM have log deviation
    // alpha sqrt(T) (H(T + tenor) - H(T)).
    for (const auto years : {1, 2, 4, 7}) {
        const auto fixing = today.add_days(365 * years);
        const auto payment = fixing.add_days(365);
        const auto ratio = negative.discount_factor(fixing) / negative.discount_factor(payment);
        const auto loading = std::exp(-0.1 * years) * (1.0 - std::exp(-0.1)) / 0.1;
        const auto sd = 0.015 * std::sqrt(years) * loading;
        const auto normal = ratio * std::erf(sd / std::sqrt(8.0)) * std::sqrt(2.0 * constants::pi / years);
        quotes.push_back({{fixing, payment, ratio - 1.0, DayCountConvention::Actual365Fixed},
                          {normal, VolatilityType::Normal}});
    }
    const auto fit = calibrate_gaussian_rates(negative, quotes, Lgm1f{0.05, 0.012});
    EXPECT_NEAR(fit.model.kappa, 0.1, 1e-8);
    EXPECT_NEAR(fit.model.alpha, 0.015, 1e-9);
    quotes.front().volatility.type = VolatilityType::Lognormal;
    EXPECT_THROW(static_cast<void>(calibrate_gaussian_rates(negative, quotes, fit.model)),
                 InvalidArgumentError);
}

TEST(RateCalibrationTest, RejectsInvalidQuotesAndRedundantFactors) {
    const Lgm1f lgm{0.1, 0.015};
    auto quotes = atm_quotes(lgm, VolatilityType::Normal);
    const GaussianHjm duplicate{{{0.1, 0.01}, {0.1, 0.02}}};
    EXPECT_THROW(static_cast<void>(calibrate_gaussian_rates(curve, quotes, duplicate)), InvalidArgumentError);
    quotes[0].volatility.value = -0.01;
    EXPECT_THROW(static_cast<void>(calibrate_gaussian_rates(curve, quotes, lgm)), InvalidArgumentError);
    quotes[0] = quotes[1];
    quotes.erase(quotes.begin() + 2, quotes.end());
    EXPECT_THROW(static_cast<void>(calibrate_gaussian_rates(curve, quotes, lgm)), NumericalError);
    quotes.pop_back();
    EXPECT_THROW(static_cast<void>(calibrate_gaussian_rates(curve, quotes, lgm)), InvalidArgumentError);
}

TEST(GaussianRateTest, HjmAndLgmUseDistinctVolatilityClocks) {
    GaussianRateGrid hjm{GaussianHjm{{{0.3, 0.02}, {0.0, 0.01}}}};
    GaussianRateGrid lgm{Lgm1f{0.3, 0.02}};
    const auto h = hjm.next(0.25);
    const auto l = lgm.next(0.25);
    EXPECT_NEAR(h.deviation[0], 0.02 * std::sqrt((1.0 - std::exp(-0.15)) / 0.6), 1e-16);
    EXPECT_DOUBLE_EQ(h.deviation[1], 0.005);
    EXPECT_NEAR(l.deviation[0], 0.01 * std::exp(-0.075), 1e-16);
    EXPECT_NEAR(lgm.next(0.5).deviation[0], 0.02 * std::exp(-0.225) * std::sqrt(0.5), 1e-16);
}

TEST(GaussianRateTest, DiscountNormalizationMatchesIntegratedGaussianVariance) {
    GaussianRateGrid grid{GaussianHjm{{{0.0, 0.03}}}};
    constexpr double dt = 0.125;
    double shift = 0.0;
    for (int i = 0; i < 8; ++i) {
        shift += dt * grid.next(dt).shift;
    }
    // Each Brownian increment appears in 7, 6, ..., 0 left-point observations.
    const auto variance = 0.03 * 0.03 * dt * dt * dt * (7.0 * 8.0 * 15.0 / 6.0);
    EXPECT_NEAR(shift, 0.5 * variance, 1e-18);
}

TEST(GaussianRateTest, RejectsInvalidFactorsAndDurations) {
    using nexusq::core::InvalidArgumentError;
    RateState state{};
    EXPECT_THROW(GaussianRateStep{3}.advance(state, {}), InvalidArgumentError);
    EXPECT_THROW(GaussianRateGrid(GaussianHjm{}), InvalidArgumentError);
    EXPECT_THROW(GaussianRateGrid(Lgm1f{0.1, -0.01}), InvalidArgumentError);
    GaussianRateGrid grid{Lgm1f{0.1, 0.01}};
    EXPECT_THROW(static_cast<void>(grid.next(0.0)), InvalidArgumentError);
    EXPECT_DOUBLE_EQ(grid.next(0.5).shift, 0.0);
}
