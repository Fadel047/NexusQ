#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <quant/common/curves/discount_curve.hpp>
#include <quant/common/day_count/day_count.hpp>
#include <quant/common/marketdata/dividend_schedule.hpp>
#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/marketdata/strike.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/common/payoffs/digital_payoff.hpp>
#include <quant/common/payoffs/forward_payoff.hpp>
#include <quant/common/payoffs/payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/currency.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/analytic/vanilla.hpp>
#include <quant/engines/monte_carlo/monte_carlo.hpp>
#include <quant/equity/instruments/asian_option.hpp>
#include <quant/equity/instruments/barrier_option.hpp>
#include <quant/equity/instruments/early_exercise_option.hpp>
#include <quant/equity/instruments/equity.hpp>
#include <quant/equity/instruments/equity_forward.hpp>
#include <quant/equity/instruments/european_option.hpp>
#include <quant/equity/instruments/lookback_option.hpp>
#include <quant/equity/models/gbm.hpp>
#include <quant/equity/pricers/black_scholes.hpp>
#include <quant/equity/pricers/early_exercise.hpp>
#include <quant/equity/pricers/forward.hpp>
#include <quant/equity/pricers/greeks.hpp>
#include <quant/equity/pricers/monte_carlo.hpp>
#include <quant/equity/pricers/monte_carlo_greeks.hpp>
#include <quant/math/integration/gauss_legendre.hpp>
#include <quant/math/random/distributions/normal_distribution.hpp>
#include <quant/math/random/pseudo_random_generator.hpp>
#include <quant/math/solvers/bisection.hpp>

using namespace nexusq::common;
using namespace nexusq::core;
using namespace nexusq::equity;

namespace {

const Date today{2025, 1, 1};
const Date expiry{2026, 1, 1};
const Date later{2027, 1, 1};
const Equity stock{"ABC", Currency::EUR};
const EuropeanOption call{stock, expiry, {OptionType::Call, 100.0}};
const EuropeanOption put{stock, expiry, {OptionType::Put, 100.0}};
constexpr FlatVolatility flat{0.20, VolatilityType::Lognormal};

MarketData make_market(Real discount = 0.95, Real spot = 100.0) {
    MarketData market{today};
    market.add_spot(stock.spot_id, spot);
    market.add_discount_curve("ois", Currency::EUR, {
        today, {expiry, later}, {discount, 0.90}
    });
    return market;
}

template <VanillaOption Option>
std::array<Real, 3> grid_prices(
    const Option& option,
    const MarketData& market,
    FlatVolatility vol = flat,
    const Dividends& dividends = DividendYield{},
    Size steps = 1095
) {
    return {
        binomial_price(option, market, "ois", vol, steps, dividends),
        trinomial_price(option, market, "ois", vol, steps, dividends),
        finite_difference_price(option, market, "ois", vol, steps, 640, dividends)
    };
}

} // namespace

TEST(EarlyExerciseTest, MatchesEuropeanPricesWithYieldAndNegativeRates) {
    const auto market = make_market(1.02);
    const DividendYield yield{0.03, DayCountConvention::Actual360};
    for (const auto& option : {call, put}) {
        const auto exact = black_scholes_price(option, market, "ois", flat, yield);
        for (const auto price : grid_prices(option, market, flat, yield)) {
            EXPECT_NEAR(price, exact, 0.003);
        }
    }
}

TEST(EarlyExerciseTest, AmericanCallWithoutDividendsHasNoEarlyExercisePremium) {
    const auto market = make_market();
    const AmericanOption american{stock, expiry, call.payoff};
    const auto exact = black_scholes_price(call, market, "ois", flat);
    for (const auto price : grid_prices(american, market)) {
        EXPECT_NEAR(price, exact, 0.003);
    }
}

TEST(EarlyExerciseTest, ValuesBermudanPutAgainstConditionalBlackAndAmericanBounds) {
    const auto market = make_market(std::exp(-0.05));
    const auto first = today.add_days(151);
    const BermudanOption bermudan{stock, expiry, put.payoff, {today.add_days(-1), first}};
    const AmericanOption american{stock, expiry, put.payoff};
    const auto european = black_scholes_price(put, market, "ois", flat);
    // Integrate the exercise premium at the only remaining early decision date.
    const auto t = 151.0 / 365.0;
    const auto discount = std::exp(-0.05 * (1.0 - t));
    const auto advantage = [&](Real z) {
        const auto spot = 100.0 * std::exp(0.03 * t + 0.2 * std::sqrt(t) * z);
        return put.payoff(spot) - nexusq::engines::black76_price(
            put.payoff, spot / discount, 0.2, 1.0 - t, discount
        );
    };
    const auto boundary = nexusq::math::bisection(advantage, -10.0, 0.0);
    const auto expected = european + std::exp(-0.05 * t) * nexusq::math::gauss_legendre(
        [&](Real z) { return advantage(z) * std::exp(-0.5 * z * z) / std::sqrt(2.0 * constants::pi); },
        -10.0, boundary, 64
    );
    const auto dated = grid_prices(bermudan, market);
    const auto continuous = grid_prices(american, market);
    for (Size i = 0; i < dated.size(); ++i) {
        EXPECT_NEAR(dated[i], expected, 0.003);
        EXPECT_GT(dated[i], european);
        EXPECT_GT(continuous[i], dated[i]);
        EXPECT_NEAR(continuous[i], continuous.front(), 0.003);
    }
}

TEST(EarlyExerciseTest, UsesExactExerciseDatesAndIntermediateDiscountsAtZeroVolatility) {
    const auto first = today.add_days(137);
    MarketData market{today};
    market.add_spot(stock.spot_id, 90.0);
    market.add_discount_curve("ois", Currency::EUR, {today, {first, expiry}, {1.1, 0.98}});
    const BermudanOption option{stock, expiry, put.payoff, {first}};
    constexpr FlatVolatility zero{0.0, VolatilityType::Lognormal};
    for (const auto price : grid_prices(option, market, zero, DividendYield{}, 2)) {
        EXPECT_NEAR(price, 20.0, 3e-14);
    }
}

TEST(EarlyExerciseTest, DistinguishesExerciseBeforeAndAfterCashDetachment) {
    auto market = make_market(0.95);
    const auto ex = today.add_days(91);
    market.add_dividend_schedule("cash", DividendSchedule{Currency::EUR, {
        {today, today, 12.0}, {ex, later, 7.0}, {ex, later, 3.0}
    }});
    const CashDividends cash{"cash"};
    const VanillaPayoff payoff{OptionType::Call, 80.0};
    const AmericanOption american{stock, expiry, payoff};
    const BermudanOption bermudan{stock, expiry, payoff, {ex}};
    constexpr FlatVolatility zero{0.0, VolatilityType::Lognormal};
    for (const auto price : grid_prices(american, market, zero, cash, 10)) {
        EXPECT_NEAR(price, 100.0 - 80.0 * std::pow(0.95, 91.0 / 365.0), 3e-14);
    }
    for (const auto price : grid_prices(bermudan, market, zero, cash, 10)) {
        EXPECT_NEAR(price, 100.0 - 10.0 * 0.90 - 80.0 * 0.95, 3e-14);
    }
    const auto exact = black_scholes_price(put, market, "ois", flat, cash);
    for (const auto price : grid_prices(put, market, flat, cash)) {
        EXPECT_NEAR(price, exact, 0.003);
    }
}

TEST(EarlyExerciseTest, AmericanCallCanCaptureDividendDetachingAtExpiry) {
    auto market = make_market();
    market.add_dividend_schedule("cash", DividendSchedule{Currency::EUR, {
        {expiry, later, 10.0}
    }});
    // Before detachment the stock includes the remaining receivable. With
    // positive rates, exercise any earlier sacrifices interest on the strike.
    const auto discount = 0.95;
    const auto pv = 10.0 * 0.90;
    const VanillaPayoff adjusted{OptionType::Call, 100.0 - pv / discount};
    const auto expected = nexusq::engines::black76_price(
        adjusted, (100.0 - pv) / discount, 0.2, 1.0, discount
    );
    const AmericanOption american{stock, expiry, call.payoff};
    for (const auto price : grid_prices(american, market, flat, CashDividends{"cash"})) {
        EXPECT_NEAR(price, expected, 0.003);
    }
}

TEST(EarlyExerciseTest, SupportsExpiryImmediateExerciseAndZeroStrike) {
    const auto market = make_market(0.95, 60.0);
    for (const auto price : grid_prices(AmericanOption{stock, today, put.payoff}, market)) {
        EXPECT_DOUBLE_EQ(price, 40.0);
    }
    const BermudanOption immediate{stock, expiry, put.payoff, {today}};
    for (const auto price : grid_prices(immediate, market)) {
        EXPECT_DOUBLE_EQ(price, 40.0);
    }
    const EuropeanOption zero_strike{stock, expiry, {OptionType::Call, 0.0}};
    for (const auto price : grid_prices(zero_strike, market)) {
        EXPECT_NEAR(price, 60.0, 1e-10);
    }
}

TEST(EarlyExerciseTest, RejectsInvalidContractsAndModelInputs) {
    const auto market = make_market();
    const auto first = today.add_days(30);
    for (const auto& dates : std::vector<std::vector<Date>>{
             {first, first}, {first, today}, {expiry}, {later}}) {
        EXPECT_THROW(grid_prices(BermudanOption{stock, expiry, put.payoff, dates}, market),
                     InvalidArgumentError);
    }
    EXPECT_THROW(grid_prices(AmericanOption{stock, today.add_days(-1), put.payoff}, market),
                 InvalidArgumentError);
    EXPECT_THROW(grid_prices(AmericanOption{stock, expiry, {OptionType::Call, -1.0}}, market),
                 InvalidArgumentError);
    EXPECT_THROW(grid_prices(call, market, {0.2, VolatilityType::Normal}), InvalidArgumentError);
    EXPECT_THROW(grid_prices(call, market, {-0.2, VolatilityType::Lognormal}), InvalidArgumentError);
    EXPECT_THROW(grid_prices(call, market, flat, DividendYield{}, 0), InvalidArgumentError);
}

TEST(EquityForwardTest, UsesFundingAndIndependentDividendDayCount) {
    const auto market = make_market(1.02);
    EXPECT_DOUBLE_EQ(equity_forward(stock, today, market, "ois"), 100.0);
    EXPECT_DOUBLE_EQ(equity_forward(stock, expiry, market, "ois"), 100.0 / 1.02);
    const DividendYield yield{0.03, DayCountConvention::Actual360};
    EXPECT_NEAR(equity_forward(stock, expiry, market, "ois", yield),
                100.0 * std::exp(-0.03 * 365.0 / 360.0) / 1.02, 3e-14);
}

TEST(EquityForwardTest, DeterminesEntitlementByExDateAndDiscountsByPaymentDate) {
    auto market = make_market();
    market.add_dividend_schedule("cash", DividendSchedule{Currency::EUR, {
        {today.add_days(-1), expiry, 5.0},
        {today, expiry, 4.0},
        {today.add_days(90), expiry, 1.0},
        {today.add_days(90), expiry, 0.5},
        {expiry, later, 2.0},
        {later, later.add_days(1), 8.0}
    }});
    const auto expected = (100.0 - 1.5 * 0.95 - 2.0 * 0.90) / 0.95;
    EXPECT_NEAR(equity_forward(stock, expiry, market, "ois", CashDividends{"cash"}),
                expected, 3e-14);
    EXPECT_DOUBLE_EQ(equity_forward(stock, today, market, "ois", CashDividends{"cash"}), 100.0);
}

TEST(EquityForwardTest, ValuesLongContractAtAndAwayFromFairDeliveryPrice) {
    const auto market = make_market();
    const DividendYield yield{0.03};
    const auto fair = equity_forward(stock, expiry, market, "ois", yield);
    const EquityForward contract{stock, expiry, ForwardPayoff{fair}};
    EXPECT_DOUBLE_EQ(npv(contract, market, "ois", yield), 0.0);
    const EquityForward off_market{stock, expiry, ForwardPayoff{110.0}};
    EXPECT_NEAR(npv(off_market, market, "ois", yield),
                100.0 * std::exp(-0.03) - 110.0 * 0.95, 3e-14);
}

TEST(EquityForwardTest, RejectsMissingDataCurrencyMismatchAndInvalidCarry) {
    auto market = make_market();
    market.add_dividend_schedule("usd", DividendSchedule{Currency::USD});
    market.add_dividend_schedule("large", DividendSchedule{Currency::EUR, {
        {expiry, expiry, 110.0}
    }});
    market.add_dividend_schedule("late", DividendSchedule{Currency::EUR, {
        {expiry, later.add_days(1), 1.0}
    }});
    const auto forward = [&](const Dividends& dividends) {
        return equity_forward(stock, expiry, market, "ois", dividends);
    };
    EXPECT_THROW(forward(CashDividends{"missing"}), InvalidArgumentError);
    EXPECT_THROW(forward(CashDividends{"usd"}), InvalidArgumentError);
    EXPECT_THROW(forward(CashDividends{"large"}), InvalidArgumentError);
    EXPECT_THROW(forward(CashDividends{"late"}), InvalidArgumentError);
    EXPECT_THROW(forward(DividendYield{constants::quiet_nan}), InvalidArgumentError);
    EXPECT_THROW(forward(DividendYield{-1000.0}), NumericalError);
    EXPECT_THROW(static_cast<void>(equity_forward(
        {"ABC", Currency::USD}, expiry, market, "ois"
    )), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(equity_forward(stock, today.add_days(-1), market, "ois")),
                 InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(equity_forward(stock, expiry, make_market(0.95, 0.0), "ois")),
                 InvalidArgumentError);
}

TEST(BlackScholesTest, RecoversVolatilityAndDecomposesVanillaIntoDigitals) {
    auto market = make_market();
    market.add_dividend_schedule("ABC", DividendSchedule{Currency::EUR, {
        {expiry.add_days(-30), later, 3.0}
    }});
    const CashDividends cash{"ABC"};
    const VolatilityCurve vol{
        today, {expiry, later}, {0.25, 0.3}, VolatilityType::Lognormal,
        DayCountConvention::Actual360
    };
    const EuropeanDigital asset{stock, expiry, AssetOrNothingPayoff{OptionType::Call, 100.0}};
    const EuropeanDigital money{stock, expiry, CashOrNothingPayoff{OptionType::Call, 100.0, 100.0}};
    const auto premium = black_scholes_price(call, market, "ois", vol, cash);
    EXPECT_NEAR(black_scholes_implied_volatility(
        call, market, "ois", premium, cash, vol.day_count()
    ), 0.25, 1e-13);
    EXPECT_NEAR(black_scholes_price(asset, market, "ois", vol, cash)
                - black_scholes_price(money, market, "ois", vol, cash), premium, 2e-14);
    EXPECT_THROW(static_cast<void>(black_scholes_implied_volatility(
        call, market, "ois", 101.0, cash
    )), InvalidArgumentError);
    const EuropeanDigital atm{stock, today, CashOrNothingPayoff{OptionType::Put, 100.0}};
    EXPECT_DOUBLE_EQ(black_scholes_price(atm, market, "ois", flat), 0.0);
}

TEST(BlackScholesTest, SpotGreeksMatchContinuousYieldBenchmark) {
    const auto market = make_market(std::exp(-0.05));
    const auto g = black_scholes_greeks(call, market, "ois", flat, DividendYield{0.02});
    const auto cdf = [](Real x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
    const auto density = std::exp(-0.5 * 0.25 * 0.25) / std::sqrt(2.0 * constants::pi);
    const auto delta = std::exp(-0.02) * cdf(0.25);
    const auto vega = 100.0 * std::exp(-0.02) * density;
    const auto rho = 100.0 * std::exp(-0.05) * cdf(0.05);
    EXPECT_NEAR(g.spot_delta, delta, 1e-14);
    EXPECT_NEAR(g.spot_gamma, vega / 2000.0, 1e-15);
    EXPECT_NEAR(g.vega, vega, 1e-12);
    EXPECT_NEAR(g.rho, rho, 1e-12);
    EXPECT_NEAR(g.theta, -0.1 * vega + 2.0 * delta - 0.05 * rho, 1e-12);
}

TEST(BlackScholesTest, CashDividendGreeksIncludePaymentDateDiscounting) {
    const auto scenario = [](Real spot, Real rate) {
        MarketData market{today};
        market.add_spot("ABC", spot);
        market.add_discount_curve("ois", Currency::EUR, {
            today, {expiry, later}, {std::exp(-rate), std::exp(-2 * rate)}
        });
        market.add_dividend_schedule("ABC", DividendSchedule{Currency::EUR, {
            {expiry, later, 7.0}
        }});
        return market;
    };
    const CashDividends cash{"ABC"};
    const auto g = black_scholes_greeks(put, scenario(100.0, 0.03), "ois", flat, cash);
    const auto pv = [&](Real s, Real r) {
        return black_scholes_price(put, scenario(s, r), "ois", flat, cash);
    };
    const auto up = pv(100.01, 0.03);
    const auto down = pv(99.99, 0.03);
    EXPECT_NEAR(g.spot_delta, (up - down) / 0.02, 2e-8);
    EXPECT_NEAR(g.spot_gamma, (up - 2 * g.price + down) / 1e-4, 2e-9);
    EXPECT_NEAR(g.rho, (pv(100, 0.03001) - pv(100, 0.02999)) / 2e-5, 1e-7);
}

TEST(BlackScholesTest, MovesSmileWithSpotOrForwardMoneyness) {
    auto market = make_market(1.0);
    market.add_dividend_schedule("ABC", DividendSchedule{Currency::EUR, {
        {expiry, expiry, 10.0}
    }});
    const CashDividends cash{"ABC"};
    const VolatilitySurface smile{
        today, {expiry, later}, {90.0, 110.0}, {{0.30, 0.20}, {0.30, 0.20}},
        VolatilityType::Lognormal
    };
    const auto frozen = black_scholes_greeks(call, market, "ois", smile, cash);
    for (const auto mode : {SmileDynamics::StickySpotMoneyness,
                            SmileDynamics::StickyForwardMoneyness}) {
        const auto g = black_scholes_greeks(call, market, "ois", smile, cash, mode);
        const auto base = mode == SmileDynamics::StickySpotMoneyness ? 100.0 : 90.0;
        const auto pv = [&](Real shift) {
            const auto strike = 100.0 * base / (base + shift);
            const auto sigma = 0.25 - 0.005 * (strike - 100.0);
            return nexusq::engines::black76_price(call.payoff, 90.0 + shift, sigma, 1.0, 1.0);
        };
        EXPECT_DOUBLE_EQ(g.price, frozen.price);
        EXPECT_GT(g.spot_delta, frozen.spot_delta);
        EXPECT_NEAR(g.spot_delta, (pv(0.01) - pv(-0.01)) / 0.02, 2e-12);
        EXPECT_NEAR(g.spot_gamma, (pv(0.01) + pv(-0.01) - 2 * pv(0.0)) / 1e-4, 1e-9);
    }
    EXPECT_THROW(static_cast<void>(black_scholes_greeks(
        call, market, "ois", smile, cash, SmileDynamics::StickySpotMoneyness, 0.0
    )), InvalidArgumentError);
}

TEST(EquityGbmTest, MatchesBlackScholesForTerminalAndMultiDateDraws) {
    auto market = make_market();
    market.add_dividend_schedule("cash", DividendSchedule{Currency::EUR, {
        {today.add_days(90), expiry, 2.0}, {expiry, later, 1.0}
    }});
    const VolatilityCurve curve{
        today, {today.add_days(90), expiry}, {0.24, 0.18}, VolatilityType::Lognormal
    };
    nexusq::math::PseudoRandomGenerator rng{7284};
    constexpr Size count = 80000;
    const Dividends cases[] = {DividendYield{0.04}, CashDividends{"cash"}};
    for (const auto& dividends : cases) {
        const auto exact = black_scholes_price(call, market, "ois", curve, dividends);
        const auto terminal = monte_carlo_price(call, market, "ois", curve, rng, count, dividends);
        EquityGbm model{stock, {today.add_days(90), today.add_days(180), expiry},
                        market, "ois", curve, rng, dividends};
        const auto paths = nexusq::engines::monte_carlo_price(
            call.payoff, [&] { return model.sample_path().back(); }, count, model.discount_factor()
        );
        for (const auto& result : {terminal, paths}) {
            EXPECT_EQ(result.samples, count);
            EXPECT_GT(result.standard_error, 0.0);
            EXPECT_NEAR(result.price, exact, 5.0 * result.standard_error);
        }
    }
}

TEST(EquityGbmTest, DetachesDividendsOnExDateEvenWithDelayedPayment) {
    auto market = make_market();
    const auto ex = today.add_days(90);
    market.add_dividend_schedule("cash", DividendSchedule{Currency::EUR, {
        {today, expiry, 8.0}, {ex, expiry, 2.0}, {ex, later, 1.0},
        {expiry, later, 3.0}, {later, later, 5.0}
    }});
    const CashDividends cash{"cash"};
    const FlatVolatility zero{0.0, VolatilityType::Lognormal};
    nexusq::math::PseudoRandomGenerator rng{445};
    EquityGbm model{stock, {ex.add_days(-1), ex, expiry}, market, "ois", zero, rng, cash};
    const auto path = model.sample_path();
    ASSERT_EQ(path.size(), 3u);
    const auto& curve = market.discount_curve("ois");
    EXPECT_NEAR(path[0] * curve.discount_factor(ex.add_days(-1)), 100.0, 3e-14);
    EXPECT_NEAR(path[1] * curve.discount_factor(ex), 100.0 - 2.0 * 0.95 - 0.90, 3e-14);
    EXPECT_NEAR(path[2] * 0.95, 100.0 - 2.0 * 0.95 - 4.0 * 0.90, 3e-14);
    const auto mc = monte_carlo_price(call, market, "ois", zero, rng, 4, cash);
    EXPECT_DOUBLE_EQ(mc.price, black_scholes_price(call, market, "ois", zero, cash));
    EXPECT_DOUBLE_EQ(mc.standard_error, 0.0);
}

TEST(EquityGbmTest, KeepsEarlierRandomIncrementsWhenTotalVarianceIsFlat) {
    const auto market = make_market();
    const auto short_date = today.add_days(90);
    const auto long_date = today.add_days(360);
    const VolatilityCurve vol{
        today, {short_date, long_date}, {0.4, 0.2}, VolatilityType::Lognormal
    };
    nexusq::math::PseudoRandomGenerator rng{87};
    EquityGbm model{stock, {short_date, long_date}, market, "ois", vol, rng};
    const auto path = model.sample_path();
    const auto& curve = market.discount_curve("ois");
    EXPECT_NEAR(path.front() * curve.discount_factor(short_date),
                path.back() * curve.discount_factor(long_date), 5e-14);
}

TEST(EquityGbmTest, EscrowIsDeterministicBeforeDetachment) {
    auto market = make_market();
    market.add_dividend_schedule("cash", DividendSchedule{Currency::EUR, {
        {expiry, later, 10.0}
    }});
    const auto before = today.add_days(120);
    const auto adjusted = make_market(0.95, 100.0 - 10.0 * 0.90);
    nexusq::math::PseudoRandomGenerator first{321};
    nexusq::math::PseudoRandomGenerator second{321};
    EquityGbm with_cash{stock, {before, expiry}, market, "ois", flat, first, CashDividends{"cash"}};
    EquityGbm risky{stock, {before, expiry}, adjusted, "ois", flat, second};
    const auto actual = with_cash.sample_path();
    const auto net = risky.sample_path();
    const auto discount = market.discount_curve("ois").discount_factor(before);
    EXPECT_NEAR((actual[0] - net[0]) * discount, 9.0, 5e-14);
    EXPECT_DOUBLE_EQ(actual[1], net[1]);
}

TEST(EquityGbmTest, TerminalSurfaceUsesTheOptionQuote) {
    const auto market = make_market();
    const VolatilitySurface smile{
        today, {expiry, later}, {0.90, 1.10}, {{0.30, 0.22}, {0.24, 0.23}},
        VolatilityType::Lognormal, StrikeType::ForwardMoneyness
    };
    nexusq::math::PseudoRandomGenerator rng{54};
    const auto result = monte_carlo_price(put, market, "ois", smile, rng, 80000);
    EXPECT_NEAR(result.price, black_scholes_price(put, market, "ois", smile),
                5.0 * result.standard_error);
    rng.seed(54);
    EXPECT_DOUBLE_EQ(result.price, monte_carlo_price(put, market, "ois", smile, rng, 80000).price);
}

TEST(EquityGbmTest, RejectsInvalidDatesVolatilitiesAndSampleCounts) {
    const auto market = make_market();
    nexusq::math::PseudoRandomGenerator rng{1234};
    const VolatilityCurve decreasing{
        today, {expiry, later}, {0.4, 0.1}, VolatilityType::Lognormal
    };
    EXPECT_THROW(EquityGbm(stock, {}, market, "ois", flat, rng), InvalidArgumentError);
    EXPECT_THROW(EquityGbm(stock, {today}, market, "ois", flat, rng), InvalidArgumentError);
    EXPECT_THROW(EquityGbm(stock, {expiry, expiry}, market, "ois", flat, rng), InvalidArgumentError);
    EXPECT_THROW(EquityGbm(stock, {expiry, later}, market, "ois", decreasing, rng),
                 InvalidArgumentError);
    EXPECT_THROW(EquityGbm(stock, {expiry}, market, "ois",
                           FlatVolatility{0.1, VolatilityType::Normal}, rng), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(monte_carlo_price(call, market, "ois", flat, rng, 1)),
                 InvalidArgumentError);
}

TEST(VarianceReductionTest, CountsPairsAndEstimatesErrorOnTheirMeans) {
    const auto market = make_market(1.0);
    nexusq::math::PseudoRandomGenerator rng{542};
    const auto result = monte_carlo_price(call, market, "ois", flat, rng, 2, {}, {true});
    rng.seed(542);
    nexusq::math::NormalDistribution normal{rng};
    const auto pair = [&] {
        const auto z = normal.sample();
        return 0.5 * (call.payoff(100.0 * std::exp(0.2 * z - 0.02))
                    + call.payoff(100.0 * std::exp(-0.2 * z - 0.02)));
    };
    const auto first = pair();
    const auto second = pair();
    EXPECT_EQ(result.samples, 2u);
    EXPECT_NEAR(result.price, 0.5 * (first + second), 2e-14);
    EXPECT_NEAR(result.standard_error, 0.5 * std::abs(first - second), 2e-14);
}

TEST(VarianceReductionTest, ImprovesVanillaPrecisionAtEqualPathBudget) {
    const auto market = make_market();
    const auto expected = black_scholes_price(call, market, "ois", flat);
    nexusq::math::PseudoRandomGenerator rng{42};
    const auto plain = monte_carlo_price(call, market, "ois", flat, rng, 40000);
    using nexusq::engines::VarianceReduction;
    for (const VarianceReduction settings : {VarianceReduction{true, 0}, {false, 500}, {true, 500}}) {
        const auto count = (settings.antithetic ? 20000 : 40000) - settings.control_pilot_samples;
        rng.seed(42);
        const auto estimate = monte_carlo_price(call, market, "ois", flat, rng, count, {}, settings);
        EXPECT_EQ(estimate.samples, count);
        EXPECT_LT(estimate.standard_error, plain.standard_error);
        EXPECT_NEAR(estimate.price, expected, 5.0 * estimate.standard_error);
    }
}

TEST(VarianceReductionTest, ControlsLastFixingAndDiscountsToPaymentDate) {
    const auto market = make_market();
    const auto first = today.add_days(146);
    const AsianOption asian{stock, expiry, VanillaPayoff{OptionType::Call, 0.0}, {first}};
    const auto exact = 0.95 * equity_forward(stock, first, market, "ois");
    nexusq::math::PseudoRandomGenerator rng{63};
    const auto price = monte_carlo_price(asian, market, "ois", flat, rng, 1000, {}, {true, 200});
    EXPECT_NEAR(price.price, exact, 5e-14);
    EXPECT_LT(price.standard_error, 1e-14);
    EXPECT_THROW(static_cast<void>(monte_carlo_price(asian, market, "ois", flat, rng, 10, {}, {false, 1})),
                 InvalidArgumentError);
}

TEST(MonteCarloGreeksTest, MatchesBlackScholesWithYieldAndDeferredCashDividends) {
    auto market = make_market(std::exp(-0.03));
    market.add_dividend_schedule("cash", DividendSchedule{Currency::EUR, {{expiry, later, 7.0}}});
    const auto check = [&](const EuropeanOption& option, const Dividends& dividends) {
        const auto exact = black_scholes_greeks(option, market, "ois", flat, dividends);
        nexusq::math::PseudoRandomGenerator rng{819};
        const auto g = monte_carlo_greeks(option, market, "ois", flat, rng, 60000, dividends, {true, 1024});
        const auto compare = [](GreekEstimate estimate, Real benchmark) {
            EXPECT_GT(estimate.standard_error, 0.0);
            EXPECT_NEAR(estimate.value, benchmark, 5.0 * estimate.standard_error);
        };
        compare(g.spot_delta, exact.spot_delta);
        compare(g.spot_gamma, exact.spot_gamma);
        compare(g.vega, exact.vega);
        compare(g.theta, exact.theta);
        compare(g.rho, exact.rho);
        rng.seed(819);
        const auto pv = monte_carlo_price(option, market, "ois", flat, rng, 60000, dividends, {true, 1024});
        EXPECT_DOUBLE_EQ(g.valuation.price, pv.price);
        EXPECT_DOUBLE_EQ(g.valuation.standard_error, pv.standard_error);
    };
    check(call, DividendYield{0.02, DayCountConvention::Actual360});
    check(put, CashDividends{"cash"});
}

TEST(MonteCarloGreeksTest, FreezesTheEuropeanSurfaceQuoteAcrossScenarios) {
    const auto market = make_market(1.0);
    const VolatilitySurface surface{
        today, {expiry, later}, {0.9, 1.1}, {{0.30, 0.20}, {0.25, 0.19}},
        VolatilityType::Lognormal, StrikeType::ForwardMoneyness
    };
    const FlatVolatility quote{
        surface.volatility(expiry, 1.0), VolatilityType::Lognormal
    };
    nexusq::math::PseudoRandomGenerator rng{27};
    const auto smile = monte_carlo_greeks(call, market, "ois", surface, rng, 1000);
    rng.seed(27);
    const auto fixed = monte_carlo_greeks(call, market, "ois", quote, rng, 1000);
    EXPECT_DOUBLE_EQ(smile.valuation.price, fixed.valuation.price);
    EXPECT_DOUBLE_EQ(smile.spot_delta.value, fixed.spot_delta.value);
    EXPECT_DOUBLE_EQ(smile.spot_gamma.value, fixed.spot_gamma.value);
    EXPECT_DOUBLE_EQ(smile.vega.value, fixed.vega.value);
    EXPECT_DOUBLE_EQ(smile.rho.value, fixed.rho.value);
    EXPECT_DOUBLE_EQ(smile.theta.value, fixed.theta.value);
}

TEST(MonteCarloGreeksTest, ReusesDrawsForAsianWithHistoryAndIntermediateDividends) {
    const auto first = today.add_days(100);
    const auto last = today.add_days(260);
    const auto past = today.add_days(-1);
    const AsianOption asian{stock, expiry, call.payoff, {past, today, first, last}};
    const auto scenario = [&](Real spot, Real rate) {
        MarketData market{today};
        market.add_spot("ABC", spot);
        market.add_discount_curve("ois", Currency::EUR, {
            today, {expiry, later}, {std::exp(-rate), std::exp(-2 * rate)}
        });
        market.add_fixing("ABC", past, 106.0);
        market.add_fixing("ABC", today, 101.0);
        market.add_dividend_schedule("cash", DividendSchedule{Currency::EUR, {
            {first, first, 2.0}, {last, later, 3.0}
        }});
        return market;
    };
    const auto vol = [&](Real bump) {
        return VolatilityCurve{today, {first, last}, {0.18 + bump, 0.21 + bump}, VolatilityType::Lognormal};
    };
    const CashDividends cash{"cash"};
    const MonteCarloBumps bumps{0.02, 0.005, 0.001, 0.001};
    nexusq::math::PseudoRandomGenerator rng{21};
    const auto g = monte_carlo_greeks(
        asian, scenario(100.0, 0.03), "ois", vol(0.0), rng, 1500, cash, {true}, bumps
    );
    const auto pv = [&](Real spot, Real rate, Real shift) {
        rng.seed(21);
        return monte_carlo_price(
            asian, scenario(spot, rate), "ois", vol(shift), rng, 1500, cash, {true}
        ).price;
    };
    const auto up = pv(102.0, 0.03, 0.0);
    const auto down = pv(98.0, 0.03, 0.0);
    EXPECT_NEAR(g.spot_delta.value, (up - down) / 4.0, 1e-13);
    EXPECT_NEAR(g.spot_gamma.value, (up + down - 2.0 * g.valuation.price) / 4.0, 1e-13);
    EXPECT_NEAR(g.vega.value, (pv(100, 0.03, 0.005) - pv(100, 0.03, -0.005)) / 0.01, 1e-10);
    EXPECT_NEAR(g.rho.value, (pv(100, 0.031, 0) - pv(100, 0.029, 0)) / 0.002, 1e-10);
}

TEST(MonteCarloGreeksTest, PreservesBarrierParityAndFloatingLookbackIdentity) {
    const auto market = make_market();
    const std::vector<Date> dates{today.add_days(160), expiry};
    const auto estimate = [&](const auto& option) {
        nexusq::math::PseudoRandomGenerator rng{421};
        return monte_carlo_greeks(option, market, "ois", flat, rng, 4096, {}, {true, 256});
    };
    const auto knock_in = estimate(BarrierOption{stock, expiry, call.payoff, dates, BarrierType::UpAndIn, 120});
    const auto knock_out = estimate(BarrierOption{stock, expiry, call.payoff, dates, BarrierType::UpAndOut, 120});
    // Keep both dates in the simulation grid for the terminal-only payments.
    const auto vanilla = estimate(BarrierOption{stock, expiry, call.payoff, dates, BarrierType::DownAndOut, 1e-8});
    // For two dates, floating put = maximum - terminal spot.
    const auto floating = estimate(LookbackOption{stock, expiry, FloatingLookbackPayoff{OptionType::Put}, dates});
    const VanillaPayoff linear{OptionType::Call, 0.0};
    const auto maximum = estimate(LookbackOption{stock, expiry, linear, dates});
    const auto terminal = estimate(BarrierOption{stock, expiry, linear, dates, BarrierType::DownAndOut, 1e-8});
    for (auto member : {&MonteCarloGreeks::spot_delta, &MonteCarloGreeks::spot_gamma,
                        &MonteCarloGreeks::vega, &MonteCarloGreeks::theta, &MonteCarloGreeks::rho}) {
        EXPECT_NEAR((knock_in.*member).value + (knock_out.*member).value, (vanilla.*member).value, 1e-9);
        EXPECT_NEAR((floating.*member).value + (terminal.*member).value, (maximum.*member).value, 1e-9);
    }
}

TEST(MonteCarloGreeksTest, KnownRebateHasOnlyDiscountRiskAndConsumesNoDraws) {
    const auto market = make_market(1.02);
    const BarrierOption knocked_out{stock, expiry, call.payoff, {today}, BarrierType::UpAndOut, 100.0, 4.0};
    nexusq::math::PseudoRandomGenerator rng{12};
    nexusq::math::PseudoRandomGenerator untouched{12};
    const auto g = monte_carlo_greeks(knocked_out, market, "ois", flat, rng, 10, {}, {true, 20});
    EXPECT_EQ(rng.next_uint64(), untouched.next_uint64());
    EXPECT_EQ(g.valuation.samples, 0u);
    EXPECT_DOUBLE_EQ(g.valuation.price, 4.08);
    EXPECT_DOUBLE_EQ(g.theta.value, 4.08 * std::log(1.02));
    EXPECT_DOUBLE_EQ(g.rho.value, -4.08);
    EXPECT_DOUBLE_EQ(g.rho.standard_error, 0.0);
    EXPECT_DOUBLE_EQ(g.spot_delta.value, 0.0);
    EXPECT_DOUBLE_EQ(g.spot_gamma.value, 0.0);
    EXPECT_DOUBLE_EQ(g.vega.value, 0.0);
}

TEST(MonteCarloGreeksTest, HandlesZeroVolatilityAndRejectsInvalidBumpsBeforeDrawing) {
    const auto market = make_market(1.0);
    nexusq::math::PseudoRandomGenerator rng{185};
    const auto check = [&](MonteCarloBumps bumps) {
        return monte_carlo_greeks(call, market, "ois", flat, rng, 10, {}, {}, bumps);
    };
    EXPECT_THROW(check({.relative_spot = 1.0}), InvalidArgumentError);
    EXPECT_THROW(check({.volatility = -0.1}), InvalidArgumentError);
    EXPECT_THROW(check({.rate = constants::quiet_nan}), InvalidArgumentError);
    EXPECT_THROW(check({.time = 1.0}), InvalidArgumentError);
    nexusq::math::PseudoRandomGenerator untouched{185};
    EXPECT_EQ(rng.next_uint64(), untouched.next_uint64());
    const FlatVolatility zero{0.0, VolatilityType::Lognormal};
    const auto g = monte_carlo_greeks(call, market, "ois", zero, rng, 20000, {}, {true, 100});
    EXPECT_DOUBLE_EQ(g.valuation.price, 0.0);
    EXPECT_DOUBLE_EQ(g.valuation.standard_error, 0.0);
    EXPECT_NEAR(g.vega.value, 100.0 / std::sqrt(2 * constants::pi), 5.0 * g.vega.standard_error);
}

TEST(AsianOptionTest, KnownAverageFixesThePaymentOrTheStrike) {
    const auto yesterday = today.add_days(-1);
    auto market = make_market();
    market.add_fixing("ABC", yesterday, 80.0);
    market.add_fixing("ABC", today, 90.0);
    nexusq::math::PseudoRandomGenerator rng{17};
    const AsianOption fixed{stock, expiry, put.payoff, {yesterday, today}};
    const auto known = monte_carlo_price(fixed, market, "ois", flat, rng, 100);
    EXPECT_DOUBLE_EQ(known.price, 15.0 * 0.95);
    EXPECT_DOUBLE_EQ(known.standard_error, 0.0);
    EXPECT_EQ(known.samples, 0u);

    const AsianOption floating{
        stock, expiry, FloatingAsianPayoff{OptionType::Call}, {yesterday, today}
    };
    const EuropeanOption vanilla{stock, expiry, {OptionType::Call, 85.0}};
    const auto simulated = monte_carlo_price(floating, market, "ois", flat, rng, 500);
    rng.seed(17);
    const auto reference = monte_carlo_price(vanilla, market, "ois", flat, rng, 500);
    EXPECT_DOUBLE_EQ(simulated.price, reference.price);
    EXPECT_DOUBLE_EQ(simulated.standard_error, reference.standard_error);
}

TEST(AsianOptionTest, ExcludesUnscheduledTerminalPriceFromBothAverages) {
    const auto yesterday = today.add_days(-1);
    auto market = make_market(1.0);
    market.add_fixing("ABC", yesterday, 144.0);
    const FlatVolatility zero{0.0, VolatilityType::Lognormal};
    nexusq::math::PseudoRandomGenerator rng{31};
    for (const auto method : {AsianAverage::Arithmetic, AsianAverage::Geometric}) {
        const auto average = method == AsianAverage::Arithmetic ? 122.0 : 120.0;
        const auto first = today.add_days(90);
        const AsianOption fixed{stock, expiry, call.payoff, {yesterday, first}, method};
        const AsianOption floating{
            stock, expiry, FloatingAsianPayoff{OptionType::Put}, {yesterday, first}, method
        };
        EXPECT_NEAR(monte_carlo_price(fixed, market, "ois", zero, rng, 4).price,
                    average - 100.0, 2e-13);
        EXPECT_NEAR(monte_carlo_price(floating, market, "ois", zero, rng, 4).price,
                    average - 100.0, 2e-13);
    }
}

TEST(AsianOptionTest, OnlyExpiryFixingRecoversVanillaOrZero) {
    const auto market = make_market();
    nexusq::math::PseudoRandomGenerator rng{21};
    const AsianOption fixed{stock, expiry, call.payoff, {expiry}, AsianAverage::Geometric};
    const auto price = monte_carlo_price(fixed, market, "ois", flat, rng, 1000);
    rng.seed(21);
    EXPECT_DOUBLE_EQ(price.price, monte_carlo_price(call, market, "ois", flat, rng, 1000).price);
    const AsianOption floating{
        stock, expiry, FloatingAsianPayoff{OptionType::Put}, {expiry}, AsianAverage::Geometric
    };
    EXPECT_DOUBLE_EQ(monte_carlo_price(floating, market, "ois", flat, rng, 1000).price, 0.0);
}

TEST(AsianOptionTest, FixingAndPaymentDatesHaveSeparateRolesWithDividends) {
    auto market = make_market(1.0);
    const auto first = today.add_days(90);
    market.add_dividend_schedule("ABC", DividendSchedule{Currency::EUR, {
        {first, expiry, 4.0}, {expiry, expiry, 6.0}
    }});
    const CashDividends cash{"ABC"};
    const FlatVolatility zero{0.0, VolatilityType::Lognormal};
    nexusq::math::PseudoRandomGenerator rng{71};
    const AsianOption floating{
        stock, expiry, FloatingAsianPayoff{OptionType::Put}, {today, first}
    };
    // The average is (100 + 96) / 2. The final price is 90.
    EXPECT_DOUBLE_EQ(monte_carlo_price(floating, market, "ois", zero, rng, 2, cash).price, 8.0);

    const AsianOption fixed{stock, later, put.payoff, {today, first}};
    EXPECT_DOUBLE_EQ(monte_carlo_price(fixed, market, "ois", zero, rng, 2, cash).price, 1.8);
}

TEST(AsianOptionTest, AtExpiryUsesTheOfficialFixingForFloatingSettlement) {
    auto market = make_market();
    market.add_fixing("ABC", today.add_days(-1), 81.0);
    market.add_fixing("ABC", today, 121.0);
    const AsianOption floating{
        stock, today, FloatingAsianPayoff{OptionType::Call},
        {today.add_days(-1), today}, AsianAverage::Geometric
    };
    nexusq::math::PseudoRandomGenerator rng{42};
    const auto result = monte_carlo_price(floating, market, "ois", flat, rng, 100);
    EXPECT_NEAR(result.price, 121.0 - 99.0, 2e-13);
    EXPECT_EQ(result.samples, 0u);
}

TEST(AsianOptionTest, GeometricFixedAndFloatingCallsMatchLognormalBenchmarks) {
    const auto market = make_market(1.0);
    const auto first = today.add_days(146);
    const AsianOption fixed{stock, expiry, call.payoff, {first, expiry}, AsianAverage::Geometric};
    const AsianOption floating{
        stock, expiry, FloatingAsianPayoff{OptionType::Call}, {first, expiry}, AsianAverage::Geometric
    };
    // At zero carry, log(G) = (log(S_0.4) + log(S_1)) / 2.
    const auto variance = 0.04 * (3.0 * 0.4 + 1.0) / 4.0;
    const auto mean = 100.0 * std::exp(-0.04 * 1.4 / 4.0 + variance / 2.0);
    const auto fixed_exact = nexusq::engines::black76_price(
        call.payoff, mean, std::sqrt(variance), 1.0, 1.0
    );
    // Exchange S_1 for G. The log ratio has variance sigma^2 * (1 - 0.4) / 4.
    const auto floating_exact = nexusq::engines::black76_price(
        {OptionType::Call, mean}, 100.0, std::sqrt(0.04 * 0.6 / 4.0), 1.0, 1.0
    );
    nexusq::math::PseudoRandomGenerator rng{345};
    const auto a = monte_carlo_price(fixed, market, "ois", flat, rng, 80000);
    const auto b = monte_carlo_price(floating, market, "ois", flat, rng, 80000);
    EXPECT_NEAR(a.price, fixed_exact, 5.0 * a.standard_error);
    EXPECT_NEAR(b.price, floating_exact, 5.0 * b.standard_error);
}

TEST(AsianOptionTest, RejectsInvalidSchedulesAndMissingOrInvalidFixings) {
    auto market = make_market();
    nexusq::math::PseudoRandomGenerator rng{12};
    const auto price = [&](const std::vector<Date>& dates) {
        const AsianOption asian{stock, expiry, call.payoff, dates};
        return monte_carlo_price(asian, market, "ois", flat, rng, 100);
    };
    EXPECT_THROW(price({}), InvalidArgumentError);
    EXPECT_THROW(price({today, today}), InvalidArgumentError);
    EXPECT_THROW(price({expiry, today}), InvalidArgumentError);
    EXPECT_THROW(price({later}), InvalidArgumentError);
    const auto yesterday = today.add_days(-1);
    EXPECT_THROW(price({yesterday, expiry}), InvalidArgumentError);
    market.add_fixing("ABC", yesterday, -1.0);
    EXPECT_THROW(price({yesterday, expiry}), InvalidArgumentError);
}

TEST(LookbackOptionTest, PricesAllFourPayoffsFromRealisedFixings) {
    auto market = make_market();
    const std::vector<Date> dates{today.add_days(-2), today.add_days(-1), today};
    market.add_fixing("ABC", dates[0], 82.0);
    market.add_fixing("ABC", dates[1], 125.0);
    market.add_fixing("ABC", today, 108.0);
    nexusq::math::PseudoRandomGenerator rng{47};
    const auto price = [&](const LookbackOption& option) {
        const auto result = monte_carlo_price(option, market, "ois", flat, rng, 100);
        EXPECT_EQ(result.samples, 0u);
        EXPECT_DOUBLE_EQ(result.standard_error, 0.0);
        return result.price;
    };

    EXPECT_DOUBLE_EQ(price({stock, expiry, call.payoff, dates}), 25.0 * 0.95);
    EXPECT_DOUBLE_EQ(price({stock, expiry, put.payoff, dates}), 18.0 * 0.95);
    EXPECT_DOUBLE_EQ(price({stock, today, FloatingLookbackPayoff{OptionType::Call}, dates}), 26.0);
    EXPECT_DOUBLE_EQ(price({stock, today, FloatingLookbackPayoff{OptionType::Put}, dates}), 17.0);
}

TEST(LookbackOptionTest, CombinesHistoryAndFutureObservationsWithCashDividends) {
    auto market = make_market(1.0);
    const auto past = today.add_days(-1);
    const auto first = today.add_days(90);
    market.add_fixing("ABC", past, 120.0);
    market.add_dividend_schedule("cash", DividendSchedule{Currency::EUR, {
        {first, expiry, 4.0}, {expiry, expiry, 6.0}
    }});
    const FlatVolatility zero{0.0, VolatilityType::Lognormal};
    nexusq::math::PseudoRandomGenerator rng{124};
    const auto price = [&](const LookbackOption& option) {
        return monte_carlo_price(option, market, "ois", zero, rng, 2, CashDividends{"cash"}).price;
    };
    // Observed prices are 120 and 96. The terminal price of 90 is outside the window.
    EXPECT_DOUBLE_EQ(price({stock, expiry, call.payoff, {past, first}}), 20.0);
    EXPECT_DOUBLE_EQ(price({stock, expiry, put.payoff, {past, first}}), 4.0);
    EXPECT_DOUBLE_EQ(price({
        stock, expiry, FloatingLookbackPayoff{OptionType::Put}, {past, first}
    }), 30.0);
    EXPECT_DOUBLE_EQ(price({
        stock, expiry, FloatingLookbackPayoff{OptionType::Call}, {past, first}
    }), 0.0);
}

TEST(LookbackOptionTest, ExpiryOnlyRecoversVanillaOrZero) {
    const auto market = make_market();
    nexusq::math::PseudoRandomGenerator rng{49};
    for (const auto side : {OptionType::Call, OptionType::Put}) {
        const VanillaPayoff payoff{side, 100.0};
        const EuropeanOption vanilla{stock, expiry, payoff};
        const LookbackOption fixed{stock, expiry, payoff, {expiry}};
        const LookbackOption floating{stock, expiry, FloatingLookbackPayoff{side}, {expiry}};
        rng.seed(49);
        const auto reference = monte_carlo_price(vanilla, market, "ois", flat, rng, 1000);
        rng.seed(49);
        const auto result = monte_carlo_price(fixed, market, "ois", flat, rng, 1000);
        EXPECT_DOUBLE_EQ(result.price, reference.price);
        EXPECT_DOUBLE_EQ(result.standard_error, reference.standard_error);
        EXPECT_DOUBLE_EQ(monte_carlo_price(floating, market, "ois", flat, rng, 1000).price, 0.0);
    }
}

TEST(LookbackOptionTest, RealisedFloatingStrikeReducesToVanilla) {
    auto market = make_market();
    const auto past = today.add_days(-1);
    market.add_fixing("ABC", past, 86.0);
    const LookbackOption floating{
        stock, expiry, FloatingLookbackPayoff{OptionType::Call}, {past, today}
    };
    const EuropeanOption vanilla{stock, expiry, {OptionType::Call, 86.0}};
    nexusq::math::PseudoRandomGenerator rng{73};
    const auto result = monte_carlo_price(floating, market, "ois", flat, rng, 500);
    rng.seed(73);
    EXPECT_DOUBLE_EQ(result.price, monte_carlo_price(vanilla, market, "ois", flat, rng, 500).price);
}

TEST(LookbackOptionTest, TwoDateExtremaMatchForwardStartBenchmark) {
    const auto market = make_market(1.0);
    const auto first = today.add_days(146);
    const VolatilityCurve vol{
        today, {first, expiry}, {0.15, 0.20}, VolatilityType::Lognormal
    };
    // At zero carry, condition on the first fixing and price the ATM remaining term.
    const auto variance = 0.20 * 0.20 - 0.15 * 0.15 * 0.4;
    const auto expected = 100.0 * std::erf(std::sqrt(variance / 8.0));
    nexusq::math::PseudoRandomGenerator rng{1234};
    for (const auto side : {OptionType::Call, OptionType::Put}) {
        const LookbackOption option{stock, expiry, FloatingLookbackPayoff{side}, {first, expiry}};
        const auto result = monte_carlo_price(option, market, "ois", vol, rng, 80000);
        EXPECT_GT(result.standard_error, 0.0);
        EXPECT_NEAR(result.price, expected, 5.0 * result.standard_error);
    }

    // max(S1, ST) = S1 + max(ST - S1, 0).
    const LookbackOption fixed{
        stock, expiry, VanillaPayoff{OptionType::Call, 0.0}, {first, expiry}
    };
    const auto result = monte_carlo_price(fixed, market, "ois", vol, rng, 80000);
    EXPECT_NEAR(result.price, 100.0 + expected, 5.0 * result.standard_error);
}

TEST(LookbackOptionTest, RejectsInvalidSchedulesPayoffsAndMissingHistory) {
    const auto market = make_market();
    nexusq::math::PseudoRandomGenerator rng{31};
    const auto price = [&](const LookbackOption& option) {
        return monte_carlo_price(option, market, "ois", flat, rng, 500);
    };
    EXPECT_THROW(price({stock, expiry, call.payoff, {}}), InvalidArgumentError);
    EXPECT_THROW(price({stock, expiry, call.payoff, {expiry, expiry}}), InvalidArgumentError);
    EXPECT_THROW(price({stock, expiry, call.payoff, {later}}), InvalidArgumentError);
    EXPECT_THROW(price({stock, expiry, put.payoff, {today.add_days(-1)}}), InvalidArgumentError);
    EXPECT_THROW(price({stock, expiry, VanillaPayoff{OptionType::Put, -1.0}, {expiry}}),
                 InvalidArgumentError);
    EXPECT_THROW(price({stock, expiry, FloatingLookbackPayoff{static_cast<OptionType>(99)}, {expiry}}),
                 InvalidArgumentError);
}

TEST(BarrierOptionTest, KnockInPlusKnockOutMatchesVanillaOnIdenticalPaths) {
    const auto market = make_market();
    const auto first = today.add_days(90);
    constexpr Size samples = 15000;
    nexusq::math::PseudoRandomGenerator rng{324};
    EquityGbm paths{stock, {first, expiry}, market, "ois", flat, rng};
    const auto vanilla = nexusq::engines::monte_carlo_price(
        call.payoff, [&] { return paths.sample_path().back(); }, samples, paths.discount_factor()
    );
    const auto price = [&](BarrierType type, Real level) {
        rng.seed(324);
        const BarrierOption barrier{stock, expiry, call.payoff, {first, expiry}, type, level};
        return monte_carlo_price(barrier, market, "ois", flat, rng, samples).price;
    };
    using enum BarrierType;
    const auto up = price(UpAndIn, 115.0);
    const auto down = price(DownAndIn, 95.0);
    EXPECT_GT(up, 0.0);
    EXPECT_GT(down, 0.0);
    EXPECT_NEAR(up + price(UpAndOut, 115.0), vanilla.price, 1e-12);
    EXPECT_NEAR(down + price(DownAndOut, 95.0), vanilla.price, 1e-12);
}

TEST(BarrierOptionTest, IncludesTouchesAndPaysKnownRebateAtExpiry) {
    const auto market = make_market();
    nexusq::math::PseudoRandomGenerator rng{765};
    for (const auto type : {BarrierType::UpAndOut, BarrierType::DownAndOut}) {
        const BarrierOption barrier{stock, expiry, call.payoff, {today, expiry}, type, 100.0, 3.0};
        const auto result = monte_carlo_price(barrier, market, "ois", flat, rng, 100);
        EXPECT_EQ(result.samples, 0u);
        EXPECT_DOUBLE_EQ(result.price, 3.0 * 0.95);
    }
}

TEST(BarrierOptionTest, DoesNotMonitorExpiryUnlessScheduled) {
    const auto market = make_market(0.80);
    nexusq::math::PseudoRandomGenerator rng{86};
    const FlatVolatility zero{0.0, VolatilityType::Lognormal};
    const auto first = today.add_days(10);
    BarrierOption barrier{
        stock, expiry, call.payoff, {first}, BarrierType::UpAndIn, 110.0, 5.0
    };
    EXPECT_DOUBLE_EQ(monte_carlo_price(barrier, market, "ois", zero, rng, 2).price, 4.0);
    barrier.monitoring_dates.push_back(expiry);
    EXPECT_NEAR(monte_carlo_price(barrier, market, "ois", zero, rng, 2).price, 20.0, 3e-14);
}

TEST(BarrierOptionTest, ResolvesPastHitsAndRejectsBadTerms) {
    auto market = make_market();
    const auto yesterday = today.add_days(-1);
    nexusq::math::PseudoRandomGenerator rng{15};
    BarrierOption barrier{
        stock, expiry, call.payoff, {yesterday, expiry}, BarrierType::DownAndIn, 80.0
    };
    const auto price = [&] { return monte_carlo_price(barrier, market, "ois", flat, rng, 100); };
    EXPECT_THROW(price(), InvalidArgumentError);
    market.add_fixing("ABC", yesterday, 79.0);
    const auto activated = price();
    rng.seed(15);
    EXPECT_DOUBLE_EQ(activated.price, monte_carlo_price(call, market, "ois", flat, rng, 100).price);
    barrier.barrier = 0.0;
    EXPECT_THROW(price(), InvalidArgumentError);
    barrier.barrier = 80.0;
    barrier.rebate = -1.0;
    EXPECT_THROW(price(), InvalidArgumentError);
    barrier.rebate = 0.0;
    barrier.type = static_cast<BarrierType>(99);
    EXPECT_THROW(price(), InvalidArgumentError);
}

TEST(BlackScholesTest, MatchesContinuousDividendBenchmark) {
    auto market = make_market(std::exp(-0.05));
    market.add_flat_volatility("ABC", 0.20);
    const auto& volatility = market.flat_volatility("ABC");
    const DividendYield yield{0.02};
    // S = K = 100, T = 1, r = 5%, q = 2%, sigma = 20%, d1 = 0.25, d2 = 0.05.
    EXPECT_NEAR(black_scholes_price(call, market, "ois", volatility, yield),
                9.227005508154036, 1e-12);
    EXPECT_NEAR(black_scholes_price(put, market, "ois", volatility, yield),
                6.330080627549918, 1e-12);
}

TEST(BlackScholesTest, PreservesCashDividendPutCallParity) {
    auto market = make_market();
    market.add_dividend_schedule("ABC", DividendSchedule{Currency::EUR, {
        {expiry.add_days(-30), later, 4.0}
    }});
    const CashDividends cash{"ABC"};
    const auto c = black_scholes_price(call, market, "ois", flat, cash);
    const auto p = black_scholes_price(put, market, "ois", flat, cash);
    EXPECT_NEAR(c - p, 100.0 - 4.0 * 0.90 - 100.0 * 0.95, 3e-14);
}

TEST(BlackScholesTest, UsesVolatilityCurveTimeBasis) {
    auto market = make_market(1.0);
    market.add_volatility_curve("ABC", {
        today, {expiry, later}, {0.2, 0.3}, VolatilityType::Lognormal,
        DayCountConvention::Actual360
    });
    const auto expected = 100.0 * std::erf(0.1 * std::sqrt(365.0 / 720.0));
    EXPECT_NEAR(black_scholes_price(call, market, "ois", market.volatility_curve("ABC")),
                expected, 3e-14);
}

TEST(BlackScholesTest, UsesQuotedSpotAndAdjustedForwardForAllStrikeAxes) {
    auto market = make_market(0.80);
    market.add_dividend_schedule("ABC", DividendSchedule{Currency::EUR, {
        {expiry, expiry, 5.0}
    }});
    const EuropeanOption option{stock, expiry, {OptionType::Call, 108.0}};
    // F = (100 - 5 * 0.80) / 0.80 = 120.
    const std::pair<StrikeType, Real> axes[] = {
        {StrikeType::Absolute, 108.0},
        {StrikeType::Moneyness, 1.08},
        {StrikeType::ForwardMoneyness, 0.90},
        {StrikeType::LogMoneyness, std::log(1.08)},
        {StrikeType::LogForwardMoneyness, std::log(0.90)}
    };
    const auto expected = nexusq::engines::black76_price(option.payoff, 120.0, 0.25, 1.0, 0.80);
    for (const auto& [type, center] : axes) {
        const VolatilitySurface smile{
            today, {expiry, later}, {center - 0.02, center + 0.02},
            {{0.20, 0.30}, {0.23, 0.32}}, VolatilityType::Lognormal, type
        };
        EXPECT_NEAR(black_scholes_price(option, market, "ois", smile, CashDividends{"ABC"}),
                    expected, 1e-12);
    }
}

TEST(BlackScholesTest, HandlesExpiryZeroStrikeAndZeroVolatility) {
    const auto market = make_market();
    const VolatilitySurface smile{
        today, {expiry, later}, {95.0, 105.0},
        {{0.20, 0.30}, {0.23, 0.32}}, VolatilityType::Lognormal
    };
    EXPECT_DOUBLE_EQ(black_scholes_price(
        {stock, today, {OptionType::Put, 110.0}}, market, "ois", smile
    ), 10.0);
    EXPECT_NEAR(black_scholes_price(
        {stock, expiry, {OptionType::Call, 0.0}}, market, "ois", smile
    ), 100.0, 3e-14);
    EXPECT_NEAR(black_scholes_price(
        call, market, "ois", FlatVolatility{0.0, VolatilityType::Lognormal}
    ), 5.0, 3e-14);
}

TEST(BlackScholesTest, RejectsModelAndDateMismatches) {
    const auto market = make_market();
    const FlatVolatility normal{20.0, VolatilityType::Normal};
    const VolatilityCurve other{
        today.add_days(-1), {expiry, later}, {0.2, 0.3}, VolatilityType::Lognormal
    };
    EXPECT_THROW(static_cast<void>(black_scholes_price(call, market, "ois", normal)),
                 InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(black_scholes_price(call, market, "ois", other)),
                 InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(black_scholes_price(
        {stock, expiry, {OptionType::Call, -1.0}}, market, "ois", flat
    )), InvalidArgumentError);
}
