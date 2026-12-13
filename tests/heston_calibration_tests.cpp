#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include <quant/equity/calibration/heston.hpp>
#include <quant/equity/pricers/black_scholes.hpp>

using namespace nexusq::common;
using namespace nexusq::core;
using namespace nexusq::equity;

namespace {

const Date today{2025, 1, 1};
const std::vector<Date> dates{today.add_days(90), today.add_days(365), today.add_days(730)};
const std::vector<Real> strikes{0.85, 1.0, 1.15};
const Equity stock{"ABC", Currency::EUR};
const DividendYield yield{0.02};
const HestonModel truth{0.04, 1.5, 0.055, 0.35, -0.6};
const HestonModel start{0.05, 1.0, 0.045, 0.28, -0.4};

MarketData make_market() {
    MarketData market{today};
    market.add_spot(stock.spot_id, 100.0);
    market.add_discount_curve("ois", Currency::EUR, {today, {dates.back()}, {0.93}});
    return market;
}

void check_parameters(const CalibrationResult<HestonModel>& result) {
    EXPECT_GT(result.scaled_pivot_ratio, 0.0);
    EXPECT_LE(result.scaled_pivot_ratio, 1.0);
    EXPECT_EQ(result.residuals.size(), 9);
    EXPECT_LT(result.rmse(), 2e-9);
    EXPECT_NEAR(result.model.initial_variance, truth.initial_variance, 1e-7);
    EXPECT_NEAR(result.model.mean_reversion, truth.mean_reversion, 1e-5);
    EXPECT_NEAR(result.model.long_run_variance, truth.long_run_variance, 1e-7);
    EXPECT_NEAR(result.model.vol_of_variance, truth.vol_of_variance, 1e-6);
    EXPECT_NEAR(result.model.correlation, truth.correlation, 1e-6);
}

} // namespace

TEST(HestonCalibrationTest, RecoversParametersFromSmileAndPutPremiums) {
    const auto market = make_market();
    constexpr auto basis = DayCountConvention::Actual360;
    std::vector<std::vector<Real>> prices, implied;
    for (const auto& expiry : dates) {
        const auto forward = equity_forward(stock, expiry, market, "ois", yield);
        auto& price_row = prices.emplace_back();
        auto& vol_row = implied.emplace_back();
        for (const auto k : strikes) {
            const EuropeanOption put{stock, expiry, {OptionType::Put, k * forward}};
            const auto price = heston_price(put, market, "ois", truth, yield);
            price_row.push_back(price);
            vol_row.push_back(black_scholes_implied_volatility(put, market, "ois", price, yield, basis));
        }
    }
    const VolatilitySurface surface{today, dates, strikes, implied, VolatilityType::Lognormal,
                                    StrikeType::ForwardMoneyness, basis};
    const OptionPriceGrid grid{today, Currency::EUR, OptionType::Put, dates, strikes,
                               prices, StrikeType::ForwardMoneyness};
    EXPECT_EQ(surface.expiries(), dates);
    check_parameters(calibrate_heston(stock, market, "ois", surface, start, yield));
    check_parameters(calibrate_heston(stock, market, "ois", grid, start, yield));
    EXPECT_DOUBLE_EQ(start.initial_variance, 0.05);
    EXPECT_THROW(static_cast<void>(calibrate_heston(
        stock, market, "ois", grid, start, yield, {.max_iterations = 1}
    )), NumericalError);

    // A single displaced quote produces a nonzero best-fit residual.
    implied[1][2] += 0.002;
    const VolatilitySurface noisy{today, dates, strikes, implied, VolatilityType::Lognormal,
                                  StrikeType::ForwardMoneyness, basis};
    const auto fit = calibrate_heston(stock, market, "ois", noisy, start, yield);
    EXPECT_GT(fit.rmse(), 0.0);
    EXPECT_LT(fit.rmse(), 0.002 / 3.0);
    const auto strike = strikes[2] * equity_forward(stock, dates[1], market, "ois", yield);
    const EuropeanOption option{stock, dates[1], {OptionType::Call, strike}};
    const auto price = heston_price(option, market, "ois", fit.model, yield);
    const auto vol = black_scholes_implied_volatility(option, market, "ois", price, yield, basis);
    EXPECT_NEAR(fit.residuals[5], vol - implied[1][2], 1e-13);
}

TEST(HestonCalibrationTest, FitsShortDatedWingsAlongsideLongerExpiries) {
    MarketData market{today};
    market.add_spot(stock.spot_id, 100.0);
    market.add_discount_curve("ois", Currency::EUR, {today, {dates.back()}, {1.0}});
    const std::vector<Date> grid{today.add_days(7), today.add_days(180), today.add_days(365)};
    const std::vector<Real> axis{95.0, 100.0, 105.0, 125.0};
    const HestonModel model{0.04, 1.5, 0.04, 0.3, -0.7};
    std::vector<std::vector<Real>> values;
    for (const auto& date : grid) {
        auto& row = values.emplace_back();
        for (const auto strike : axis) {
            const auto side = strike < 100.0 ? OptionType::Put : OptionType::Call;
            const EuropeanOption option{stock, date, {side, strike}};
            const auto price = heston_price(option, market, "ois", model);
            row.push_back(black_scholes_implied_volatility(option, market, "ois", price));
        }
    }
    const VolatilitySurface surface{today, grid, axis, values, VolatilityType::Lognormal};
    const auto fit = calibrate_heston(stock, market, "ois", surface, start);
    EXPECT_LT(fit.rmse(), 2e-9);
    EXPECT_NEAR(fit.model.vol_of_variance, 0.3, 1e-6);
}

TEST(HestonCalibrationTest, RejectsInvalidInitialPointQuotesAndCurrency) {
    const auto market = make_market();
    const std::vector<Real> invalid_row{0.10, 0.50, 0.10};
    const VolatilitySurface butterfly{today, dates, strikes, {invalid_row, invalid_row, invalid_row},
                                      VolatilityType::Lognormal, StrikeType::ForwardMoneyness};
    EXPECT_THROW(static_cast<void>(calibrate_heston(stock, market, "ois", butterfly, start)),
                 InvalidArgumentError);
    const VolatilitySurface calendar{today, dates, strikes,
        {{0.5, 0.5, 0.5}, {0.1, 0.1, 0.1}, {0.1, 0.1, 0.1}},
        VolatilityType::Lognormal, StrikeType::ForwardMoneyness};
    EXPECT_THROW(static_cast<void>(calibrate_heston(stock, market, "ois", calendar, start)),
                 InvalidArgumentError);
    const std::vector<std::vector<Real>> values(3, std::vector<Real>(3, 0.2));
    const VolatilitySurface normal{today, dates, strikes, values, VolatilityType::Normal};
    EXPECT_THROW(static_cast<void>(calibrate_heston(stock, market, "ois", normal, start)),
                 InvalidArgumentError);
    const OptionPriceGrid usd{today, Currency::USD, OptionType::Call, dates, strikes, values};
    EXPECT_THROW(static_cast<void>(calibrate_heston(stock, market, "ois", usd, start)),
                 InvalidArgumentError);
    const OptionPriceGrid below_floor{today, Currency::EUR, OptionType::Call, dates, strikes, values};
    EXPECT_THROW(static_cast<void>(calibrate_heston(stock, market, "ois", below_floor, start)),
                 InvalidArgumentError);
    const VolatilitySurface small{today, {dates[0], dates[1]}, {90.0, 100.0},
                                  {{0.2, 0.2}, {0.2, 0.2}}, VolatilityType::Lognormal};
    EXPECT_THROW(static_cast<void>(calibrate_heston(stock, market, "ois", small, start)),
                 InvalidArgumentError);
    auto initial = start;
    initial.correlation = 1.0;
    EXPECT_THROW(static_cast<void>(calibrate_heston(stock, market, "ois", small, initial)),
                 InvalidArgumentError);
}
