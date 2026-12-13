#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <quant/core/errors/exceptions.hpp>
#include <quant/common/day_count/day_count.hpp>
#include <quant/common/curves/discount_curve.hpp>
#include <quant/common/curves/curve_bootstrap.hpp>
#include <quant/common/marketdata/dividend_schedule.hpp>
#include <quant/common/marketdata/strike.hpp>
#include <quant/common/marketdata/option_price_grid.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/cashflows/discounting.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/common/payoffs/digital_payoff.hpp>
#include <quant/common/payoffs/forward_payoff.hpp>

using namespace nexusq::core;
using namespace nexusq::common;

using DC = DayCountConvention;
using nexusq::math::ExtrapolationPolicy;

namespace {

const Date reference{2025, 1, 1};
const Date one_year{2026, 1, 1};
const Date two_years{2027, 1, 1};

constexpr auto dc = DC::Actual365Fixed;

DiscountCurve make_curve(
    ExtrapolationPolicy extrapolation = ExtrapolationPolicy::None
) {
    return DiscountCurve{
        reference,
        {one_year, two_years},
        {0.96, 0.90},
        dc,
        extrapolation
    };
}

Schedule fixed_schedule(
    const Date& maturity,
    const Period& tenor = Period::months(6),
    int lag = 0
) {
    ScheduleSettings settings;

    settings.rule = DateGenerationRule::Forward;
    settings.convention = BusinessDayConvention::Unadjusted;
    settings.payment_convention = BusinessDayConvention::Unadjusted;
    settings.payment_lag = lag;

    return Schedule{
        reference,
        maturity,
        tenor,
        Calendar{},
        settings
    };
}

Real par_rate(
    const DiscountCurve& curve,
    const Schedule& schedule
) {
    const auto& periods = schedule.periods();

    const auto annuity = std::accumulate(
        periods.begin(),
        periods.end(),
        0.0,
        [&](Real sum, const SchedulePeriod& period) {
            return sum
                + year_fraction(
                    period.accrual_start,
                    period.accrual_end,
                    dc
                ) * curve.discount_factor(period.payment_date);
        }
    );

    return (
        1.0 - curve.discount_factor(periods.back().accrual_end)
    ) / annuity;
}

} // namespace

// Day count tests

TEST(DayCountTests, ActualActual) {
    EXPECT_NEAR(
        year_fraction(
            Date{2023, 12, 31},
            Date{2024, 1, 2},
            DC::ActualActual
        ),
        1.0 / 365.0 + 1.0 / 366.0,
        1e-12
    );

    EXPECT_DOUBLE_EQ(
        year_fraction(
            Date{2020, 1, 1},
            Date{2025, 1, 1},
            DC::ActualActual
        ),
        5.0
    );
}

TEST(DayCountTests, ActualFebruary29) {
    EXPECT_DOUBLE_EQ(
        year_fraction(
            Date{2024, 2, 28},
            Date{2024, 3, 1},
            DC::ActualFebruary29
        ),
        2.0 / 366.0
    );

    EXPECT_DOUBLE_EQ(
        year_fraction(
            Date{2024, 2, 28},
            Date{2024, 2, 29},
            DC::ActualFebruary29
        ),
        1.0 / 365.0
    );

    EXPECT_DOUBLE_EQ(
        year_fraction(
            Date{2024, 2, 29},
            Date{2024, 3, 1},
            DC::ActualFebruary29
        ),
        1.0 / 366.0
    );

    EXPECT_DOUBLE_EQ(
        year_fraction(
            Date{2099, 1, 1},
            Date{2101, 1, 1},
            DC::ActualFebruary29
        ),
        2.0
    );
}

TEST(DayCountTests, ActualFixedConventions) {
    const Date start{2024, 1, 1};
    const Date end{2025, 1, 1};

    EXPECT_DOUBLE_EQ(
        year_fraction(start, end, DC::Actual360),
        366.0 / 360.0
    );

    EXPECT_DOUBLE_EQ(
        year_fraction(start, end, DC::Actual365Fixed),
        366.0 / 365.0
    );

    EXPECT_DOUBLE_EQ(
        year_fraction(start, end, DC::Actual365E),
        366.0 / 365.25
    );
}

TEST(DayCountTests, Thirty360) {
    EXPECT_DOUBLE_EQ(
        year_fraction(
            Date{2024, 5, 18},
            Date{2024, 8, 18},
            DC::Thirty360
        ),
        90.0 / 360.0
    );

    EXPECT_DOUBLE_EQ(
        year_fraction(
            Date{2024, 1, 29},
            Date{2024, 1, 31},
            DC::Thirty360
        ),
        2.0 / 360.0
    );

    EXPECT_DOUBLE_EQ(
        year_fraction(
            Date{2024, 1, 30},
            Date{2024, 1, 31},
            DC::Thirty360
        ),
        0.0
    );
}

TEST(DayCountTests, ThirtyE360) {
    EXPECT_DOUBLE_EQ(
        year_fraction(
            Date{2024, 1, 29},
            Date{2024, 1, 31},
            DC::ThirtyE360
        ),
        1.0 / 360.0
    );

    EXPECT_DOUBLE_EQ(
        year_fraction(
            Date{2024, 1, 31},
            Date{2024, 3, 31},
            DC::ThirtyE360
        ),
        60.0 / 360.0
    );
}

TEST(DayCountTests, Business252) {
    const Calendar calendar{{
        Date{2024, 1, 1},
        Date{2024, 1, 1},
        Date{2024, 1, 6}
    }};

    const Date start{2024, 1, 1};
    const Date end{2024, 1, 8};

    EXPECT_EQ(
        calendar.business_days_between(start, end),
        4
    );

    EXPECT_DOUBLE_EQ(
        business252_year_fraction(start, end, calendar),
        4.0 / 252.0
    );

    EXPECT_DOUBLE_EQ(
        business252_year_fraction(end, start, calendar),
        -4.0 / 252.0
    );
}

TEST(DayCountTests, Coupon) {
    EXPECT_DOUBLE_EQ(coupon_year_fraction(1), 1.0);
    EXPECT_DOUBLE_EQ(coupon_year_fraction(2), 0.5);
    EXPECT_DOUBLE_EQ(coupon_year_fraction(4), 0.25);

    EXPECT_THROW(
        static_cast<void>(coupon_year_fraction(0)),
        InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(coupon_year_fraction(-1)),
        InvalidArgumentError
    );
}

TEST(DayCountTests, ReversedAndEqualDates) {
    const Date start{2024, 1, 1};
    const Date end{2025, 1, 1};

    EXPECT_DOUBLE_EQ(
        year_fraction(start, start, DC::Actual360),
        0.0
    );

    EXPECT_DOUBLE_EQ(
        year_fraction(end, start, DC::Actual360),
        -366.0 / 360.0
    );

    EXPECT_THROW(
        static_cast<void>(
            year_fraction(start, end, static_cast<DC>(99))
        ),
        InvalidArgumentError
    );
}

// Discount curve tests

TEST(DiscountCurveTest, ReferenceAndPillars) {
    const auto curve = make_curve();

    EXPECT_EQ(curve.reference_date(), reference);

    EXPECT_DOUBLE_EQ(curve.time(one_year), 1.0);
    EXPECT_DOUBLE_EQ(curve.discount_factor(reference), 1.0);
    EXPECT_DOUBLE_EQ(curve.discount_factor(one_year), 0.96);
    EXPECT_DOUBLE_EQ(curve.discount_factor(two_years), 0.90);
}

TEST(DiscountCurveTest, RejectsTimeReversalBetweenPillars) {
    const Date start{2020, 3, 1};
    const Date leap_day{2024, 2, 29};
    const Date march{2024, 3, 1};
    const Date maturity{2025, 3, 1};

    ASSERT_GT(
        year_fraction(start, leap_day, DC::ActualFebruary29),
        year_fraction(start, march, DC::ActualFebruary29)
    );
    EXPECT_THROW(
        (DiscountCurve{start, {maturity}, {0.80}, DC::ActualFebruary29}),
        InvalidArgumentError
    );
}

TEST(DiscountCurveTest, RejectsCollapsedMonthEndAndUnknownDayCounts) {
    const Date start{2024, 1, 30};
    for (const auto convention : {DC::Thirty360, DC::ThirtyE360}) {
        ASSERT_DOUBLE_EQ(year_fraction(start, start.add_days(1), convention), 0.0);
        EXPECT_THROW(
            (DiscountCurve{start, {reference}, {0.96}, convention}),
            InvalidArgumentError
        );
    }

    EXPECT_THROW(
        (DiscountCurve{reference, {one_year}, {0.96}, static_cast<DC>(99)}),
        InvalidArgumentError
    );
}

TEST(DiscountCurveTest, SupportedAxesAdvanceThroughLeapDayAndMonthEnd) {
    const Date start{2020, 3, 1};
    const Date leap_day{2024, 2, 29};
    const Date month_end{2024, 3, 31};

    for (const auto convention : {
        DC::ActualActual, DC::Actual360, DC::Actual365Fixed, DC::Actual365E
    }) {
        const DiscountCurve curve{start, {reference}, {0.80}, convention};
        EXPECT_EQ(curve.day_count(), convention);
        EXPECT_LT(curve.time(leap_day), curve.time(leap_day.add_days(1)));
        EXPECT_LT(curve.time(month_end.add_days(-1)), curve.time(month_end));
        EXPECT_GT(curve.forward_rate(leap_day, leap_day.add_days(1), dc), 0.0);
    }
}

TEST(DiscountCurveTest, LogLinearInterpolation) {
    const auto curve = make_curve();

    EXPECT_NEAR(
        curve.discount_factor(0.5),
        std::sqrt(0.96),
        1e-12
    );

    EXPECT_NEAR(
        curve.discount_factor(1.5),
        std::sqrt(0.96 * 0.90),
        1e-12
    );
}

TEST(DiscountCurveTest, ContinuousZeroRate) {
    const auto curve = make_curve();

    EXPECT_NEAR(
        curve.zero_rate(1.0),
        -std::log(0.96),
        1e-12
    );

    EXPECT_NEAR(
        curve.zero_rate(two_years),
        -std::log(0.90) / 2.0,
        1e-12
    );
}

TEST(DiscountCurveTest, SimpleForwardRate) {
    const auto curve = make_curve();

    const auto accrual = 365.0 / 365.25;

    EXPECT_NEAR(
        curve.forward_rate(
            one_year,
            two_years,
            DC::Actual365E
        ),
        (0.96 / 0.90 - 1.0) / accrual,
        1e-12
    );
}

TEST(DiscountCurveTest, PropagatesInvalidAccrualAsNexusQError) {
    EXPECT_THROW(
        static_cast<void>(make_curve().forward_rate(
            reference, one_year, static_cast<DC>(99)
        )),
        NexusQError
    );
}

TEST(DiscountCurveTest, NegativeRates) {
    const DiscountCurve curve{
        reference,
        {one_year},
        {1.02}
    };

    EXPECT_NEAR(
        curve.zero_rate(one_year),
        -std::log(1.02),
        1e-12
    );

    EXPECT_GT(curve.discount_factor(0.5), 1.0);
}

TEST(DiscountCurveTest, ExtrapolationPolicies) {
    EXPECT_THROW(
        static_cast<void>(make_curve().discount_factor(3.0)),
        InvalidArgumentError
    );

    EXPECT_NEAR(
        make_curve(
            ExtrapolationPolicy::Linear
        ).discount_factor(3.0),
        0.90 * 0.90 / 0.96,
        1e-12
    );

    EXPECT_DOUBLE_EQ(
        make_curve(
            ExtrapolationPolicy::Flat
        ).discount_factor(3.0),
        0.90
    );
}

TEST(DiscountCurveTest, RejectsInvalidPillars) {
    EXPECT_THROW(
        (DiscountCurve{reference, {}, {}}),
        InvalidArgumentError
    );

    EXPECT_THROW(
        (DiscountCurve{reference, {one_year}, {0.96, 0.90}}),
        InvalidArgumentError
    );

    EXPECT_THROW(
        (DiscountCurve{reference, {reference}, {1.0}}),
        InvalidArgumentError
    );

    EXPECT_THROW(
        (DiscountCurve{
            reference,
            {two_years, one_year},
            {0.90, 0.96}
        }),
        InvalidArgumentError
    );

    EXPECT_THROW(
        (DiscountCurve{reference, {one_year}, {0.0}}),
        InvalidArgumentError
    );
}

TEST(DiscountCurveTest, RejectsInvalidQueries) {
    const auto curve = make_curve();

    EXPECT_THROW(
        static_cast<void>(curve.discount_factor(-1.0)),
        InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(curve.discount_factor(
            std::numeric_limits<double>::quiet_NaN()
        )),
        InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(
            curve.discount_factor(Date{2024, 12, 31})
        ),
        InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(curve.zero_rate(0.0)),
        InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(curve.forward_rate(
            two_years,
            one_year,
            dc
        )),
        InvalidArgumentError
    );
}

// Curve bootstrap tests

TEST(CurveBootstrapTest, Deposits) {
    const Date maturity{2025, 4, 1};

    const auto curve = bootstrap_discount_curve(
        reference,
        {{maturity, 0.04, dc}},
        {}
    );

    const auto accrual = year_fraction(
        reference,
        maturity,
        dc
    );

    EXPECT_NEAR(
        curve.discount_factor(maturity),
        1.0 / (1.0 + 0.04 * accrual),
        1e-12
    );
}

TEST(CurveBootstrapTest, SeparatesCurveTimeFromInstrumentAccrual) {
    const Date start{2024, 2, 28};
    const Date maturity{2024, 3, 31};
    const auto curve = bootstrap_discount_curve(
        start,
        {{maturity, 0.04, DC::Thirty360}},
        {},
        DC::Actual360
    );

    EXPECT_DOUBLE_EQ(curve.time(maturity), 32.0 / 360.0);
    EXPECT_DOUBLE_EQ(
        curve.discount_factor(maturity),
        1.0 / (1.0 + 0.04 * (33.0 / 360.0))
    );
    EXPECT_NEAR(curve.forward_rate(start, maturity, DC::Thirty360), 0.04, 1e-14);
    EXPECT_NEAR(
        curve.forward_rate(start, maturity, DC::ThirtyE360),
        0.04 * (33.0 / 32.0),
        1e-14
    );
    EXPECT_NEAR(
        curve.forward_rate(start, maturity, DC::ActualFebruary29),
        0.04 * (33.0 / 360.0) / (32.0 / 366.0),
        1e-14
    );
}

TEST(CurveBootstrapTest, RejectsNonIncreasingCurveDayCount) {
    EXPECT_THROW(
        static_cast<void>(bootstrap_discount_curve(
            reference, {{one_year, 0.04, dc}}, {}, DC::ThirtyE360
        )),
        InvalidArgumentError
    );
}

TEST(CurveBootstrapTest, SingleCouponSwap) {
    const auto schedule = fixed_schedule(
        one_year,
        Period::years(1)
    );

    const auto curve = bootstrap_discount_curve(
        reference,
        {},
        {{schedule, 0.05, dc}}
    );

    EXPECT_NEAR(
        curve.discount_factor(one_year),
        1.0 / 1.05,
        1e-12
    );
}

TEST(CurveBootstrapTest, RepricesMultipleInstruments) {
    const Date deposit_maturity{2025, 4, 1};

    const auto one_year_schedule = fixed_schedule(one_year);

    const auto three_year_schedule = fixed_schedule(
        Date{2028, 1, 1}
    );

    const auto curve = bootstrap_discount_curve(
        reference,
        {{deposit_maturity, 0.03, dc}},
        {
            {one_year_schedule, 0.04, dc},
            {three_year_schedule, 0.045, dc}
        }
    );

    EXPECT_NEAR(
        curve.forward_rate(reference, deposit_maturity, dc),
        0.03,
        1e-10
    );

    EXPECT_NEAR(
        par_rate(curve, one_year_schedule),
        0.04,
        1e-10
    );

    EXPECT_NEAR(
        par_rate(curve, three_year_schedule),
        0.045,
        1e-10
    );
}

TEST(CurveBootstrapTest, NegativeRates) {
    const auto schedule = fixed_schedule(one_year);

    const auto curve = bootstrap_discount_curve(
        reference,
        {},
        {{schedule, -0.01, dc}}
    );

    EXPECT_GT(curve.discount_factor(one_year), 1.0);

    EXPECT_NEAR(
        par_rate(curve, schedule),
        -0.01,
        1e-10
    );
}

TEST(CurveBootstrapTest, RejectsInvalidQuotes) {
    EXPECT_THROW(
        static_cast<void>(bootstrap_discount_curve(
            reference,
            {},
            {}
        )),
        InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(bootstrap_discount_curve(
            reference,
            {{one_year, -1.0, dc}},
            {}
        )),
        InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(bootstrap_discount_curve(
            reference,
            {
                {one_year, 0.04, dc},
                {one_year, 0.05, dc}
            },
            {}
        )),
        InvalidArgumentError
    );
}

TEST(CurveBootstrapTest, RejectsPaymentLag) {
    const auto schedule = fixed_schedule(
        one_year,
        Period::months(6),
        2
    );

    EXPECT_THROW(
        static_cast<void>(bootstrap_discount_curve(
            reference,
            {},
            {{schedule, 0.05, dc}}
        )),
        InvalidArgumentError
    );
}

// Cash flow and discounting tests

TEST(CashFlowTest, StoresSignedAmounts) {
    const CashFlow receipt{one_year, 100.0, Currency::USD};
    const CashFlow payment{two_years, -50.0, Currency::USD};
    const CashFlow zero{reference, 0.0, Currency::EUR};

    EXPECT_EQ(receipt.payment_date(), one_year);
    EXPECT_DOUBLE_EQ(receipt.amount(), 100.0);
    EXPECT_EQ(receipt.currency(), Currency::USD);
    EXPECT_DOUBLE_EQ(payment.amount(), -50.0);
    EXPECT_DOUBLE_EQ(zero.amount(), 0.0);
}

TEST(CashFlowTest, RejectsNonFiniteAmounts) {
    EXPECT_THROW(
        (CashFlow{
            one_year,
            std::numeric_limits<Real>::quiet_NaN(),
            Currency::USD
        }),
        InvalidArgumentError
    );

    EXPECT_THROW(
        (CashFlow{
            one_year,
            std::numeric_limits<Real>::infinity(),
            Currency::USD
        }),
        InvalidArgumentError
    );
}

TEST(CashFlowLegTest, StoresCashFlows) {
    const CashFlowLeg leg{
        Currency::USD,
        {
            {one_year, 100.0, Currency::USD},
            {two_years, -50.0, Currency::USD}
        }
    };

    EXPECT_EQ(leg.currency(), Currency::USD);
    EXPECT_EQ(leg.size(), 2u);
    EXPECT_FALSE(leg.empty());
    EXPECT_DOUBLE_EQ(leg.cashflows().front().amount(), 100.0);
}

TEST(CashFlowLegTest, RejectsMixedCurrencies) {
    EXPECT_THROW(
        (CashFlowLeg{
            Currency::USD,
            {
                {one_year, 100.0, Currency::USD},
                {two_years, -50.0, Currency::EUR}
            }
        }),
        InvalidArgumentError
    );
}

TEST(DiscountingTest, SingleCashFlow) {
    const auto curve = make_curve();

    EXPECT_NEAR(
        npv(CashFlow{one_year, 100.0, Currency::USD},
            curve, Currency::USD),
        96.0,
        1e-12
    );

    EXPECT_NEAR(
        npv(CashFlow{two_years, -50.0, Currency::USD},
            curve, Currency::USD),
        -45.0,
        1e-12
    );
}

TEST(DiscountingTest, CashFlowLeg) {
    const CashFlowLeg leg{
        Currency::USD,
        {
            {two_years, 1050.0, Currency::USD},
            {one_year, 50.0, Currency::USD},
            {one_year, -10.0, Currency::USD}
        }
    };

    EXPECT_NEAR(
        npv(leg, make_curve(), Currency::USD),
        983.4,
        1e-12
    );
}

TEST(DiscountingTest, EmptyLeg) {
    const CashFlowLeg leg{Currency::USD};

    EXPECT_TRUE(leg.empty());
    EXPECT_EQ(leg.size(), 0u);
    EXPECT_DOUBLE_EQ(
        npv(leg, make_curve(), Currency::USD),
        0.0
    );
}

TEST(DiscountingTest, PastAndReferenceDateCashFlows) {
    const auto curve = make_curve();

    const CashFlow past{
        reference.add_days(-1), 100.0, Currency::USD
    };

    const CashFlow today{reference, 50.0, Currency::USD};

    EXPECT_DOUBLE_EQ(npv(past, curve, Currency::USD), 0.0);

    EXPECT_DOUBLE_EQ(
        npv(past, curve, Currency::USD,
            ReferenceDateCashFlows::Include),
        0.0
    );

    EXPECT_DOUBLE_EQ(npv(today, curve, Currency::USD), 0.0);

    EXPECT_DOUBLE_EQ(
        npv(today, curve, Currency::USD,
            ReferenceDateCashFlows::Include),
        50.0
    );

    const CashFlowLeg leg{
        Currency::USD,
        {past, today, {one_year, 100.0, Currency::USD}}
    };

    EXPECT_NEAR(npv(leg, curve, Currency::USD), 96.0, 1e-12);

    EXPECT_NEAR(
        npv(leg, curve, Currency::USD,
            ReferenceDateCashFlows::Include),
        146.0,
        1e-12
    );
}

TEST(DiscountingTest, RejectsCurrencyMismatch) {
    const auto curve = make_curve();
    const CashFlow cashflow{one_year, 100.0, Currency::EUR};
    const CashFlowLeg leg{Currency::EUR, {cashflow}};

    EXPECT_THROW(
        static_cast<void>(npv(cashflow, curve, Currency::USD)),
        InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(npv(leg, curve, Currency::USD)),
        InvalidArgumentError
    );

    EXPECT_THROW(
        static_cast<void>(
            npv(CashFlowLeg{Currency::EUR}, curve, Currency::USD)
        ),
        InvalidArgumentError
    );
}

TEST(DiscountingTest, RespectsCurveExtrapolation) {
    const CashFlow cashflow{
        Date{2028, 1, 1}, 100.0, Currency::USD
    };

    EXPECT_THROW(
        static_cast<void>(
            npv(cashflow, make_curve(), Currency::USD)
        ),
        InvalidArgumentError
    );

    EXPECT_NEAR(
        npv(cashflow, make_curve(ExtrapolationPolicy::Flat),
            Currency::USD),
        90.0,
        1e-12
    );
}

TEST(DiscountingTest, NegativeRates) {
    const DiscountCurve curve{reference, {one_year}, {1.02}};

    EXPECT_NEAR(
        npv(CashFlow{one_year, 100.0, Currency::USD},
            curve, Currency::USD),
        102.0,
        1e-12
    );
}

TEST(DiscountingTest, RejectsNonFiniteNpv) {
    const DiscountCurve curve{reference, {one_year}, {2.0}};
    const auto max = std::numeric_limits<Real>::max();

    EXPECT_THROW(
        static_cast<void>(
            npv(CashFlow{one_year, max, Currency::USD},
                curve, Currency::USD)
        ),
        NumericalError
    );

    const CashFlowLeg leg{
        Currency::USD,
        {
            {reference, max, Currency::USD},
            {reference, max, Currency::USD}
        }
    };

    EXPECT_THROW(
        static_cast<void>(
            npv(leg, curve, Currency::USD,
                ReferenceDateCashFlows::Include)
        ),
        NumericalError
    );
}

TEST(DiscountingTest, RejectsInvalidReferenceDatePolicy) {
    const CashFlowLeg leg{Currency::USD};

    EXPECT_THROW(
        static_cast<void>(
            npv(leg, make_curve(), Currency::USD,
                static_cast<ReferenceDateCashFlows>(99))
        ),
        InvalidArgumentError
    );
}

// Market data and discounting tests

TEST(DividendScheduleTest, KeepsSeparateEventsAndPaymentDates) {
    const auto payment = one_year.add_days(10);
    const DividendSchedule schedule{Currency::EUR, {
        {one_year, payment, 0.75},
        {one_year, one_year, 0.25},
        {two_years, two_years, 1.10}
    }};

    EXPECT_EQ(schedule.currency(), Currency::EUR);
    const auto& dividends = schedule.dividends();
    ASSERT_EQ(dividends.size(), 3u);
    EXPECT_EQ(dividends[0].ex_date, one_year);
    EXPECT_EQ(dividends[0].payment_date, payment);
    EXPECT_DOUBLE_EQ(dividends[1].amount, 0.25);
    EXPECT_EQ(dividends[2].ex_date, two_years);
    EXPECT_TRUE(DividendSchedule{Currency::USD}.dividends().empty());
}

TEST(DividendScheduleTest, RejectsInvalidEvents) {
    EXPECT_THROW(DividendSchedule(static_cast<Currency>(99)), InvalidArgumentError);
    EXPECT_THROW(DividendSchedule(Currency::EUR, {
        {two_years, two_years, 1.0}, {one_year, one_year, 1.0}
    }), InvalidArgumentError);
    EXPECT_THROW(DividendSchedule(Currency::EUR, {
        {two_years, one_year, 1.0}
    }), InvalidArgumentError);
    for (const auto amount : {-1.0, constants::quiet_nan, constants::infinity}) {
        EXPECT_THROW(DividendSchedule(Currency::EUR, {
            {one_year, two_years, amount}
        }), InvalidArgumentError);
    }
}

TEST(StrikeTest, ParsesCodesAndAliases) {
    EXPECT_EQ(strike_type_from_code("ABS"), StrikeType::Absolute);
    EXPECT_EQ(strike_type_from_code("absolute"), StrikeType::Absolute);
    EXPECT_EQ(strike_type_from_code("MN"), StrikeType::Moneyness);
    EXPECT_EQ(strike_type_from_code("MN FWD"), StrikeType::ForwardMoneyness);
    EXPECT_EQ(strike_type_from_code("log_mn"), StrikeType::LogMoneyness);
    EXPECT_EQ(strike_type_from_code("LOG"), StrikeType::LogForwardMoneyness);
    EXPECT_EQ(strike_type_from_code("log-mn-fwd"), StrikeType::LogForwardMoneyness);
    EXPECT_THROW(static_cast<void>(strike_type_from_code("delta")), InvalidArgumentError);
}

TEST(StrikeTest, ConvertsEveryPairOfConventions) {
    const StrikeContext context{.spot = 100.0, .forward = 125.0};
    const std::pair<StrikeType, Real> coordinates[] = {
        {StrikeType::Absolute, 110.0},
        {StrikeType::Moneyness, 1.10},
        {StrikeType::ForwardMoneyness, 0.88},
        {StrikeType::LogMoneyness, std::log(1.10)},
        {StrikeType::LogForwardMoneyness, std::log(0.88)}
    };

    for (const auto& [from, value] : coordinates) {
        for (const auto& [to, expected] : coordinates) {
            EXPECT_NEAR(
                convert_strike(value, from, to, context), expected,
                8.0 * constants::machine_epsilon * std::max(1.0, std::abs(expected))
            );
        }
    }
}

TEST(StrikeTest, RequiresOnlyTheReferencesUsed) {
    using enum StrikeType;
    EXPECT_DOUBLE_EQ(convert_strike(-5.0, Absolute, Absolute), -5.0);
    EXPECT_DOUBLE_EQ(convert_strike(1.0, Moneyness, LogMoneyness), 0.0);
    EXPECT_DOUBLE_EQ(convert_strike(0.0, LogForwardMoneyness, ForwardMoneyness), 1.0);
    EXPECT_DOUBLE_EQ(convert_strike(0.0, LogMoneyness, Absolute, {.spot = 90.0}), 90.0);
    EXPECT_DOUBLE_EQ(convert_strike(120.0, Absolute, ForwardMoneyness, {.forward = 120.0}), 1.0);

    EXPECT_THROW(
        static_cast<void>(convert_strike(1.0, Moneyness, ForwardMoneyness, {.spot = 90.0})),
        InvalidArgumentError
    );
    EXPECT_THROW(
        static_cast<void>(convert_strike(1.0, Absolute, Moneyness)),
        InvalidArgumentError
    );
}

TEST(StrikeTest, RejectsInvalidInputsAndUnrepresentableOutputs) {
    using enum StrikeType;
    for (const auto bad : {0.0, -1.0, constants::infinity, constants::quiet_nan}) {
        EXPECT_THROW(
            static_cast<void>(convert_strike(10.0, Absolute, Moneyness, {.spot = bad})),
            InvalidArgumentError
        );
        EXPECT_THROW(
            static_cast<void>(convert_strike(bad, Absolute, LogForwardMoneyness, {.forward = 10.0})),
            InvalidArgumentError
        );
        EXPECT_THROW(
            static_cast<void>(convert_strike(bad, Moneyness, LogMoneyness)),
            InvalidArgumentError
        );
    }
    EXPECT_THROW(
        static_cast<void>(convert_strike(1.0, Absolute, static_cast<StrikeType>(99))),
        InvalidArgumentError
    );
    EXPECT_THROW(
        static_cast<void>(convert_strike(1000.0, LogMoneyness, Moneyness)), NumericalError
    );
    EXPECT_THROW(
        static_cast<void>(convert_strike(-1000.0, LogMoneyness, Moneyness)), NumericalError
    );
}

TEST(StrikeTest, AvoidsOverflowInIntermediateRatiosAndAbsoluteStrikes) {
    using enum StrikeType;
    EXPECT_DOUBLE_EQ(
        convert_strike(1e300, Absolute, LogMoneyness, {.spot = 1e-300}),
        600.0 * std::log(10.0)
    );
    EXPECT_DOUBLE_EQ(
        convert_strike(1000.0, LogMoneyness, LogForwardMoneyness, {100.0, 125.0}),
        1000.0 + std::log(0.8)
    );
    EXPECT_DOUBLE_EQ(
        convert_strike(2.0, Moneyness, ForwardMoneyness, {1e308, 1e308}), 2.0
    );
    // The ratio is subnormal, but the absolute strike is representable.
    const auto strike = convert_strike(-740.0, LogMoneyness, Absolute, {.spot = 1e300});
    EXPECT_NEAR(std::log(strike) - std::log(1e300), -740.0, 2e-13);
}

TEST(OptionPriceGridTest, ConvertsBeforeLookingUpOnlyObservedStrikes) {
    using enum StrikeType;
    const OptionPriceGrid grid{
        reference, Currency::EUR, OptionType::Call,
        {one_year, two_years}, {0.9, 1.0}, {{12.0, 6.0}, {15.0, 9.0}},
        ForwardMoneyness
    };

    EXPECT_EQ(grid.strike_type(), ForwardMoneyness);
    EXPECT_DOUBLE_EQ(grid.price(one_year, 90.0, Absolute, {.forward = 100.0}), 12.0);
    EXPECT_DOUBLE_EQ(grid.price(two_years, 90.0, Absolute, {.forward = 90.0}), 9.0);
    EXPECT_DOUBLE_EQ(grid.price(one_year, 0.0, LogForwardMoneyness), 6.0);
    EXPECT_THROW(
        static_cast<void>(grid.price(one_year, 95.0, Absolute, {.forward = 100.0})),
        InvalidArgumentError
    );
    EXPECT_THROW(OptionPriceGrid(
        reference, Currency::EUR, OptionType::Call, {one_year}, {0.0}, {{1.0}}, Moneyness
    ), InvalidArgumentError);
}

TEST(VolatilitySurfaceTest, InterpolatesInTheQuotedLogCoordinate) {
    using enum StrikeType;
    const VolatilitySurface surface{
        reference, {one_year, two_years}, {std::log(0.5), std::log(2.0)},
        {{0.20, 0.30}, {0.30, 0.40}}, VolatilityType::Lognormal, LogForwardMoneyness
    };

    EXPECT_EQ(surface.strike_type(), LogForwardMoneyness);
    EXPECT_DOUBLE_EQ(surface.strikes().front(), std::log(0.5));
    EXPECT_DOUBLE_EQ(surface.volatility(one_year, 0.0), 0.25);
    EXPECT_DOUBLE_EQ(surface.volatility(one_year, 120.0, Absolute, {.forward = 120.0}), 0.25);
    EXPECT_DOUBLE_EQ(surface.volatility(two_years, 1.2, Moneyness, {100.0, 120.0}), 0.35);
    EXPECT_DOUBLE_EQ(surface.volatility(one_year, 0.5, ForwardMoneyness), 0.20);
    EXPECT_THROW(
        static_cast<void>(surface.volatility(one_year, 120.0, Absolute)), InvalidArgumentError
    );
    EXPECT_THROW(VolatilitySurface(
        reference, {one_year, two_years}, {-1.0, 1.0}, {{0.1, 0.2}, {0.2, 0.3}},
        VolatilityType::Lognormal, ForwardMoneyness
    ), InvalidArgumentError);
}

TEST(StrikeTest, AllowsConversionRoundoffOnlyOnConvertedQueries) {
    const OptionPriceGrid grid{
        reference, Currency::USD, OptionType::Put, {one_year}, {110.0}, {{12.0}}
    };
    const VolatilitySurface surface{
        reference, {one_year, two_years}, {100.0, 110.0},
        {{0.1, 0.2}, {0.2, 0.3}}, VolatilityType::Lognormal
    };
    const StrikeContext context{.spot = 100.0};

    EXPECT_EQ(grid.strike_type(), StrikeType::Absolute);
    EXPECT_EQ(surface.strike_type(), StrikeType::Absolute);
    EXPECT_DOUBLE_EQ(grid.price(one_year, 1.1, StrikeType::Moneyness, context), 12.0);
    EXPECT_DOUBLE_EQ(surface.volatility(one_year, 1.1, StrikeType::Moneyness, context), 0.2);
    EXPECT_THROW(
        static_cast<void>(grid.price(one_year, std::nextafter(110.0, 111.0))),
        InvalidArgumentError
    );
    EXPECT_THROW(
        static_cast<void>(surface.volatility(one_year, 1.1001, StrikeType::Moneyness, context)),
        InvalidArgumentError
    );
}

TEST(OptionPriceGridTest, RejectsAmbiguousConvertedQuotes) {
    const OptionPriceGrid grid{
        reference, Currency::USD, OptionType::Put,
        {one_year}, {std::nextafter(110.0, 109.0), 110.0}, {{11.0, 12.0}}
    };
    EXPECT_DOUBLE_EQ(grid.price(one_year, 110.0), 12.0);
    EXPECT_THROW(
        static_cast<void>(grid.price(one_year, 1.1, StrikeType::Moneyness, {.spot = 100.0})),
        InvalidArgumentError
    );
}

TEST(OptionPriceGridTest, LooksUpOnlyObservedPremiums) {
    const OptionPriceGrid grid{
        reference, Currency::USD, OptionType::Put,
        {one_year, two_years}, {-5.0, 0.0, 5.0},
        {{0.0, 1.5, 5.2}, {0.1, 2.0, 5.6}}
    };

    EXPECT_EQ(grid.currency(), Currency::USD);
    EXPECT_EQ(grid.type(), OptionType::Put);
    EXPECT_EQ(grid.expiries().back(), two_years);
    EXPECT_DOUBLE_EQ(grid.strikes().front(), -5.0);
    EXPECT_DOUBLE_EQ(grid.price(one_year, -5.0), 0.0);
    EXPECT_DOUBLE_EQ(grid.price(two_years, 0.0), 2.0);
    EXPECT_DOUBLE_EQ(grid.price(one_year, 5.0), 5.2);
    EXPECT_THROW(static_cast<void>(grid.price(one_year, 1.0)), InvalidArgumentError);
    EXPECT_THROW(
        static_cast<void>(grid.price(one_year.add_days(1), 0.0)),
        InvalidArgumentError
    );
    EXPECT_THROW(
        static_cast<void>(grid.price(two_years, constants::quiet_nan)),
        InvalidArgumentError
    );
}

TEST(OptionPriceGridTest, RejectsInvalidAxesAndPrices) {
    const auto grid = [](
        std::vector<Date> expiries,
        std::vector<Real> strikes,
        std::vector<std::vector<Real>> prices
    ) {
        return OptionPriceGrid{
            reference, Currency::USD, OptionType::Call,
            std::move(expiries), std::move(strikes), std::move(prices)
        };
    };

    EXPECT_THROW(grid({}, {}, {}), InvalidArgumentError);
    EXPECT_THROW(grid({one_year}, {}, {{}}), InvalidArgumentError);
    EXPECT_THROW(grid({reference}, {1.0}, {{1.0}}), InvalidArgumentError);
    EXPECT_THROW(grid({one_year, one_year}, {1.0}, {{1.0}, {2.0}}), InvalidArgumentError);
    EXPECT_THROW(grid({one_year}, {2.0, 1.0}, {{1.0, 2.0}}), InvalidArgumentError);
    EXPECT_THROW(grid({one_year}, {constants::infinity}, {{1.0}}), InvalidArgumentError);
    EXPECT_THROW(grid({one_year}, {1.0}, {}), InvalidArgumentError);
    EXPECT_THROW(grid({one_year}, {1.0}, {{1.0, 2.0}}), InvalidArgumentError);
    EXPECT_THROW(grid({one_year}, {1.0}, {{-0.1}}), InvalidArgumentError);
    EXPECT_THROW(grid({one_year}, {1.0}, {{constants::quiet_nan}}), InvalidArgumentError);
}

TEST(VolatilityCurveTest, InterpolatesAnnualizedVolatilityByExpiryTime) {
    const VolatilityCurve curve{
        reference, {one_year, two_years}, {0.10, 0.30}, VolatilityType::Lognormal
    };

    EXPECT_EQ(curve.type(), VolatilityType::Lognormal);
    EXPECT_EQ(curve.day_count(), DC::Actual365Fixed);
    EXPECT_DOUBLE_EQ(curve.volatility(one_year), 0.10);
    EXPECT_DOUBLE_EQ(curve.volatility(two_years), 0.30);
    EXPECT_DOUBLE_EQ(curve.volatility(one_year.add_days(73)), 0.14);
    EXPECT_THROW(static_cast<void>(curve.volatility(reference.add_days(1))), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(curve.volatility(two_years.add_days(1))), InvalidArgumentError);
}

TEST(VolatilityCurveTest, UsesActualActualAcrossLeapYear) {
    const VolatilityCurve curve{
        reference, {Date{2027, 1, 1}, Date{2029, 1, 1}}, {0.1, 0.3},
        VolatilityType::Lognormal, DC::ActualActual
    };
    // 2027 and 2028 each span one curve year despite their different lengths.
    EXPECT_DOUBLE_EQ(curve.volatility(Date{2028, 1, 1}), 0.2);
}

TEST(VolatilityCurveTest, ChecksExtrapolatedVolatilityAndExpiry) {
    const VolatilityCurve curve{
        reference, {one_year, two_years}, {0.01, 0.0},
        VolatilityType::Normal, DC::Actual360, ExtrapolationPolicy::Linear
    };
    EXPECT_DOUBLE_EQ(curve.volatility(two_years), 0.0);
    EXPECT_DOUBLE_EQ(curve.volatility(one_year.add_days(-73)), 0.012);
    EXPECT_THROW(static_cast<void>(curve.volatility(reference)), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(curve.volatility(two_years.add_days(1))), NumericalError);
}

TEST(VolatilityCurveTest, RejectsInvalidPillarsAndConventions) {
    constexpr auto type = VolatilityType::Normal;
    EXPECT_THROW(VolatilityCurve(reference, {one_year}, {0.1}, type), InvalidArgumentError);
    EXPECT_THROW(VolatilityCurve(
        reference, {one_year, one_year}, {0.1, 0.2}, type
    ), InvalidArgumentError);
    EXPECT_THROW(VolatilityCurve(
        reference, {reference, one_year}, {0.1, 0.2}, type
    ), InvalidArgumentError);
    EXPECT_THROW(VolatilityCurve(
        reference, {one_year, two_years}, {0.1, -0.2}, type
    ), InvalidArgumentError);
    EXPECT_THROW(VolatilityCurve(
        reference, {one_year, two_years}, {0.1, 0.2}, type, DC::Thirty360
    ), InvalidArgumentError);
    EXPECT_THROW(VolatilityCurve(
        reference, {one_year, two_years}, {0.1, 0.2}, static_cast<VolatilityType>(99)
    ), InvalidArgumentError);
}

TEST(VolatilitySurfaceTest, InterpolatesByAbsoluteStrikeAndExpiry) {
    const VolatilitySurface surface{
        reference, {one_year, two_years}, {90.0, 100.0, 120.0},
        {{0.30, 0.20, 0.24}, {0.35, 0.30, 0.38}}, VolatilityType::Lognormal
    };
    EXPECT_EQ(surface.type(), VolatilityType::Lognormal);
    EXPECT_DOUBLE_EQ(surface.volatility(one_year, 120.0), 0.24);
    EXPECT_DOUBLE_EQ(surface.volatility(two_years, 90.0), 0.35);
    // At strike 105 the two rows give 21% and 32%, 73 days is 1/5 year.
    EXPECT_DOUBLE_EQ(surface.volatility(one_year.add_days(73), 105.0), 0.232);
    EXPECT_THROW(static_cast<void>(surface.volatility(one_year, 89.0)), InvalidArgumentError);
}

TEST(VolatilitySurfaceTest, FlatExtrapolationRespectsStrikeAndExpiryDomains) {
    const VolatilitySurface normal{
        reference, {one_year, two_years}, {-0.01, 0.01},
        {{0.0, 0.02}, {0.02, 0.04}}, VolatilityType::Normal,
        DC::Actual360, ExtrapolationPolicy::Flat
    };
    EXPECT_EQ(normal.day_count(), DC::Actual360);
    EXPECT_DOUBLE_EQ(normal.volatility(one_year, 0.0), 0.01);
    EXPECT_DOUBLE_EQ(normal.volatility(reference.add_days(1), -0.05), 0.0);
    EXPECT_DOUBLE_EQ(normal.volatility(two_years.add_days(1), 0.03), 0.04);
    EXPECT_THROW(static_cast<void>(normal.volatility(reference, 0.0)), InvalidArgumentError);

    const VolatilitySurface lognormal{
        reference, {one_year, two_years}, {1.0, 2.0},
        {{0.1, 0.2}, {0.2, 0.3}}, VolatilityType::Lognormal,
        dc, ExtrapolationPolicy::Flat
    };
    EXPECT_THROW(static_cast<void>(lognormal.volatility(one_year, 0.0)), InvalidArgumentError);
}

TEST(VolatilitySurfaceTest, RejectsInvalidGrids) {
    constexpr auto type = VolatilityType::Lognormal;
    EXPECT_THROW(VolatilitySurface(
        reference, {one_year, two_years}, {0.0, 1.0}, {{0.1, 0.2}, {0.2, 0.3}}, type
    ), InvalidArgumentError);
    EXPECT_THROW(VolatilitySurface(
        reference, {one_year, two_years}, {1.0, 1.0}, {{0.1, 0.2}, {0.2, 0.3}}, type
    ), InvalidArgumentError);
    EXPECT_THROW(VolatilitySurface(
        reference, {one_year, two_years}, {1.0, 2.0}, {{0.1, 0.2}, {0.2}}, type
    ), InvalidArgumentError);
    EXPECT_THROW(VolatilitySurface(
        reference, {one_year, two_years}, {1.0, 2.0},
        {{0.1, 0.2}, {0.2, constants::infinity}}, type
    ), InvalidArgumentError);
}

TEST(MarketDataTest, KeepsQuotesAndVolatilityModelsSeparate) {
    MarketData market{reference};
    market.add_flat_volatility("ABC", 0.15);
    market.add_dividend_schedule("ABC", DividendSchedule{
        Currency::EUR, {{one_year, one_year, 0.75}}
    });
    market.add_option_price_grid("ABC", {
        reference, Currency::EUR, OptionType::Call, {one_year}, {100.0}, {{8.0}}
    });
    market.add_volatility_curve("ABC", {
        reference, {one_year, two_years}, {0.18, 0.22}, VolatilityType::Lognormal
    });
    market.add_volatility_surface("ABC", {
        reference, {one_year, two_years}, {90.0, 100.0},
        {{0.21, 0.20}, {0.25, 0.22}}, VolatilityType::Lognormal
    });

    EXPECT_TRUE(market.has_dividend_schedule("ABC"));
    EXPECT_TRUE(market.has_option_price_grid("ABC"));
    EXPECT_TRUE(market.has_volatility_curve("ABC"));
    EXPECT_TRUE(market.has_volatility_surface("ABC"));
    EXPECT_THROW(market.add_option_price_grid("ABC", {
        reference, Currency::USD, OptionType::Put, {one_year}, {100.0}, {{5.0}}
    }), InvalidArgumentError);
    EXPECT_DOUBLE_EQ(market.option_price_grid("ABC").price(one_year, 100.0), 8.0);
    EXPECT_DOUBLE_EQ(market.dividend_schedule("ABC").dividends().front().amount, 0.75);
    EXPECT_DOUBLE_EQ(market.flat_volatility("ABC").value, 0.15);
    EXPECT_DOUBLE_EQ(market.volatility_curve("ABC").volatility(one_year), 0.18);
    EXPECT_DOUBLE_EQ(market.volatility_surface("ABC").volatility(one_year, 100.0), 0.20);
}

TEST(MarketDataTest, RejectsMismatchedReferenceDatesBeforeInsertion) {
    MarketData market{one_year};
    EXPECT_THROW(market.add_volatility_curve("x", {
        reference, {one_year, two_years}, {0.1, 0.2}, VolatilityType::Normal
    }), InvalidArgumentError);
    EXPECT_THROW(market.add_volatility_surface("x", {
        reference, {one_year, two_years}, {1.0, 2.0},
        {{0.1, 0.2}, {0.2, 0.3}}, VolatilityType::Normal
    }), InvalidArgumentError);
    EXPECT_THROW(market.add_option_price_grid("x", {
        reference, Currency::USD, OptionType::Call, {two_years}, {1.0}, {{0.1}}
    }), InvalidArgumentError);
    EXPECT_THROW(market.add_dividend_schedule("", DividendSchedule{Currency::EUR}),
                 InvalidArgumentError);

    EXPECT_FALSE(market.has_dividend_schedule(""));
    EXPECT_FALSE(market.has_volatility_curve("x"));
    EXPECT_FALSE(market.has_volatility_surface("x"));
    EXPECT_FALSE(market.has_option_price_grid("x"));
    EXPECT_THROW(static_cast<void>(market.dividend_schedule("x")), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(market.volatility_curve("x")), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(market.volatility_surface("x")), InvalidArgumentError);
    EXPECT_THROW(static_cast<void>(market.option_price_grid("x")), InvalidArgumentError);
}

TEST(MarketDataTest, KeepsDiscountAndProjectionCurvesSeparate) {
    MarketData market{reference};
    EXPECT_EQ(market.reference_date(), reference);
    EXPECT_FALSE(market.has_discount_curve("rates"));

    market.add_discount_curve("rates", Currency::USD, make_curve());
    EXPECT_FALSE(market.has_forward_curve("rates"));
    market.add_forward_curve(
        "rates", Currency::EUR, DiscountCurve{reference, {one_year}, {1.01}}
    );

    EXPECT_TRUE(market.has_discount_curve("rates"));
    EXPECT_TRUE(market.has_forward_curve("rates"));
    EXPECT_EQ(market.discount_curve_currency("rates"), Currency::USD);
    EXPECT_EQ(market.forward_curve_currency("rates"), Currency::EUR);
    EXPECT_DOUBLE_EQ(
        market.discount_curve("rates").discount_factor(one_year),
        0.96
    );
    EXPECT_DOUBLE_EQ(
        market.forward_curve("rates").discount_factor(one_year),
        1.01
    );
}

TEST(MarketDataTest, RejectsInvalidCurvesBeforeInsertion) {
    MarketData market{reference};
    EXPECT_THROW(
        market.add_discount_curve("bad", static_cast<Currency>(99), make_curve()),
        InvalidArgumentError
    );
    EXPECT_THROW(
        market.add_forward_curve(
            "bad", Currency::EUR, DiscountCurve{one_year, {two_years}, {0.97}}
        ),
        InvalidArgumentError
    );
    EXPECT_FALSE(market.has_discount_curve("bad"));
    EXPECT_FALSE(market.has_forward_curve("bad"));
}

TEST(MarketDataTest, DuplicateCurvePreservesCurrencyAndFactors) {
    MarketData market{reference};
    market.add_discount_curve("ois", Currency::USD, make_curve());
    EXPECT_THROW(
        market.add_discount_curve(
            "ois", Currency::EUR, DiscountCurve{reference, {one_year}, {0.98}}
        ),
        InvalidArgumentError
    );

    const auto& entry = market.discount_curve_entry("ois");
    EXPECT_EQ(entry.currency, Currency::USD);
    EXPECT_EQ(&entry.curve, &market.discount_curve("ois"));
    EXPECT_DOUBLE_EQ(entry.curve.discount_factor(one_year), 0.96);
}

TEST(MarketDataTest, AcceptsSignedSpotsAndPreservesExistingQuotes) {
    MarketData market{reference};
    market.add_spot("positive", 100.0);
    market.add_spot("zero", 0.0);
    market.add_spot("negative", -5.0);
    EXPECT_THROW(market.add_spot("positive", 90.0), InvalidArgumentError);
    EXPECT_THROW(
        market.add_spot("bad", constants::infinity),
        InvalidArgumentError
    );
    EXPECT_THROW(
        market.add_spot("bad", constants::quiet_nan),
        InvalidArgumentError
    );

    EXPECT_TRUE(market.has_spot("positive"));
    EXPECT_FALSE(market.has_spot("bad"));
    EXPECT_DOUBLE_EQ(market.spot("positive"), 100.0);
    EXPECT_DOUBLE_EQ(market.spot("zero"), 0.0);
    EXPECT_DOUBLE_EQ(market.spot("negative"), -5.0);
}

TEST(MarketDataTest, StoresVolatilityTypeAndAllowsZero) {
    MarketData market{reference};
    market.add_spot("equity", 100.0);
    market.add_flat_volatility("equity", 0.20);
    market.add_flat_volatility("rate", 0.0, VolatilityType::Normal);

    EXPECT_TRUE(market.has_flat_volatility("rate"));
    EXPECT_EQ(market.flat_volatility("rate").type, VolatilityType::Normal);
    EXPECT_DOUBLE_EQ(market.flat_volatility("rate").value, 0.0);
    EXPECT_EQ(market.flat_volatility("equity").type, VolatilityType::Lognormal);
    EXPECT_DOUBLE_EQ(market.flat_volatility("equity").value, 0.20);
}

TEST(MarketDataTest, RejectsInvalidVolatilities) {
    MarketData market{reference};
    EXPECT_THROW(
        market.add_flat_volatility("vol", -0.01),
        InvalidArgumentError
    );
    EXPECT_THROW(
        market.add_flat_volatility("vol", constants::quiet_nan),
        InvalidArgumentError
    );
    EXPECT_THROW(
        market.add_flat_volatility("vol", constants::infinity),
        InvalidArgumentError
    );
    EXPECT_THROW(
        market.add_flat_volatility("vol", 0.2, static_cast<VolatilityType>(99)),
        InvalidArgumentError
    );
    EXPECT_FALSE(market.has_flat_volatility("vol"));
}

TEST(MarketDataTest, StoresFixingsBySeriesAndDate) {
    MarketData market{reference};
    const auto yesterday = reference.add_days(-1);
    market.add_fixing("index", yesterday, -0.01);
    market.add_fixing("index", reference, 0.02);
    market.add_fixing("other", reference, 0.03);
    EXPECT_THROW(
        market.add_fixing("index", reference, 0.04),
        InvalidArgumentError
    );

    EXPECT_TRUE(market.has_fixing("index", yesterday));
    EXPECT_DOUBLE_EQ(market.fixing("index", yesterday), -0.01);
    EXPECT_DOUBLE_EQ(market.fixing("index", reference), 0.02);
    EXPECT_DOUBLE_EQ(market.fixing("other", reference), 0.03);
    EXPECT_FALSE(market.has_fixing("other", yesterday));
    EXPECT_THROW(
        static_cast<void>(market.fixing("other", yesterday)),
        InvalidArgumentError
    );
}

TEST(MarketDataTest, RejectsFutureAndNonFiniteFixings) {
    MarketData market{reference};
    const auto tomorrow = reference.add_days(1);
    EXPECT_THROW(
        market.add_fixing("rate", tomorrow, 0.01),
        InvalidArgumentError
    );
    EXPECT_THROW(
        market.add_fixing("rate", reference, constants::quiet_nan),
        InvalidArgumentError
    );
    EXPECT_FALSE(market.has_fixing("rate", tomorrow));
    EXPECT_FALSE(market.has_fixing("rate", reference));
}

TEST(MarketDataTest, RejectsEmptyIdentifiers) {
    MarketData market{reference};
    EXPECT_THROW(
        market.add_discount_curve("", Currency::USD, make_curve()),
        InvalidArgumentError
    );
    EXPECT_THROW(market.add_spot("", 1.0), InvalidArgumentError);
    EXPECT_THROW(market.add_flat_volatility("", 0.2), InvalidArgumentError);
    EXPECT_THROW(market.add_fixing("", reference, 1.0), InvalidArgumentError);
}

TEST(MarketDataTest, MissingDataThrows) {
    const MarketData market{reference};
    EXPECT_THROW(
        static_cast<void>(market.discount_curve("x")),
        InvalidArgumentError
    );
    EXPECT_THROW(
        static_cast<void>(market.forward_curve("x")),
        InvalidArgumentError
    );
    EXPECT_THROW(static_cast<void>(market.spot("x")), InvalidArgumentError);
    EXPECT_THROW(
        static_cast<void>(market.flat_volatility("x")),
        InvalidArgumentError
    );
    EXPECT_THROW(
        static_cast<void>(market.fixing("x", reference)),
        InvalidArgumentError
    );
}

TEST(MarketDataTest, DiscountsCashFlowAndLegUsingOnlyTheDiscountCurve) {
    MarketData market{reference};
    market.add_discount_curve("usd", Currency::USD, make_curve());
    market.add_forward_curve(
        "usd", Currency::USD, DiscountCurve{reference, {one_year}, {0.80}}
    );

    const CashFlow future{one_year, 100.0, Currency::USD};
    const CashFlow today{reference, -10.0, Currency::USD};
    const CashFlowLeg leg{
        Currency::USD,
        {today, future, {two_years, -50.0, Currency::USD}}
    };
    const auto include = ReferenceDateCashFlows::Include;

    EXPECT_DOUBLE_EQ(npv(future, market, "usd"), 96.0);
    EXPECT_DOUBLE_EQ(npv(today, market, "usd"), 0.0);
    EXPECT_DOUBLE_EQ(npv(today, market, "usd", include), -10.0);
    EXPECT_DOUBLE_EQ(npv(leg, market, "usd"), 51.0);
    EXPECT_DOUBLE_EQ(npv(leg, market, "usd", include), 41.0);
}

TEST(MarketDataTest, RejectsWrongCurrencyEvenForEmptyLeg) {
    MarketData market{reference};
    market.add_discount_curve("eur", Currency::EUR, make_curve());
    const CashFlow flow{one_year, 100.0, Currency::USD};
    const CashFlowLeg leg{Currency::USD};

    EXPECT_THROW(
        static_cast<void>(npv(flow, market, "eur")),
        InvalidArgumentError
    );
    EXPECT_THROW(
        static_cast<void>(npv(leg, market, "eur")),
        InvalidArgumentError
    );
}

TEST(MarketDataTest, ProjectionCurveCannotReplaceMissingDiscountCurve) {
    MarketData market{reference};
    market.add_forward_curve("usd", Currency::USD, make_curve());
    const CashFlow flow{one_year, 100.0, Currency::USD};
    const CashFlowLeg leg{Currency::USD, {flow}};

    EXPECT_THROW(
        static_cast<void>(npv(flow, market, "usd")),
        InvalidArgumentError
    );
    EXPECT_THROW(
        static_cast<void>(npv(leg, market, "usd")),
        InvalidArgumentError
    );
}

// Payoff tests

static_assert(Payoff<VanillaPayoff>);
static_assert(Payoff<CashOrNothingPayoff>);
static_assert(Payoff<AssetOrNothingPayoff>);
static_assert(Payoff<ForwardPayoff>);
static_assert(!Payoff<Real>);

TEST(PayoffTest, VanillaCall) {
    const VanillaPayoff call{OptionType::Call, 100.0};

    EXPECT_EQ(call.type(), OptionType::Call);
    EXPECT_DOUBLE_EQ(call.strike(), 100.0);
    EXPECT_DOUBLE_EQ(call(80.0), 0.0);
    EXPECT_DOUBLE_EQ(call(100.0), 0.0);
    EXPECT_DOUBLE_EQ(call(120.0), 20.0);
}

TEST(PayoffTest, VanillaPut) {
    const VanillaPayoff put{OptionType::Put, 100.0};

    EXPECT_EQ(put.type(), OptionType::Put);
    EXPECT_DOUBLE_EQ(put(80.0), 20.0);
    EXPECT_DOUBLE_EQ(put(100.0), 0.0);
    EXPECT_DOUBLE_EQ(put(120.0), 0.0);
}

TEST(PayoffTest, CashOrNothingCall) {
    const CashOrNothingPayoff call{OptionType::Call, 100.0, 10.0};

    EXPECT_EQ(call.type(), OptionType::Call);
    EXPECT_DOUBLE_EQ(call.strike(), 100.0);
    EXPECT_DOUBLE_EQ(call.cash_amount(), 10.0);
    EXPECT_DOUBLE_EQ(call(80.0), 0.0);
    EXPECT_DOUBLE_EQ(call(100.0), 0.0);
    EXPECT_DOUBLE_EQ(call(120.0), 10.0);
}

TEST(PayoffTest, CashOrNothingPut) {
    const CashOrNothingPayoff put{OptionType::Put, 100.0};

    EXPECT_EQ(put.type(), OptionType::Put);
    EXPECT_DOUBLE_EQ(put.cash_amount(), 1.0);
    EXPECT_DOUBLE_EQ(put(80.0), 1.0);
    EXPECT_DOUBLE_EQ(put(100.0), 0.0);
    EXPECT_DOUBLE_EQ(put(120.0), 0.0);
}

TEST(PayoffTest, AssetOrNothingCall) {
    const AssetOrNothingPayoff call{OptionType::Call, 100.0};

    EXPECT_EQ(call.type(), OptionType::Call);
    EXPECT_DOUBLE_EQ(call.strike(), 100.0);
    EXPECT_DOUBLE_EQ(call(80.0), 0.0);
    EXPECT_DOUBLE_EQ(call(100.0), 0.0);
    EXPECT_DOUBLE_EQ(call(120.0), 120.0);
}

TEST(PayoffTest, AssetOrNothingPut) {
    const AssetOrNothingPayoff put{OptionType::Put, 100.0};

    EXPECT_EQ(put.type(), OptionType::Put);
    EXPECT_DOUBLE_EQ(put(80.0), 80.0);
    EXPECT_DOUBLE_EQ(put(100.0), 0.0);
    EXPECT_DOUBLE_EQ(put(120.0), 0.0);
}

TEST(PayoffTest, Forward) {
    const ForwardPayoff forward{100.0};

    EXPECT_DOUBLE_EQ(forward.strike(), 100.0);
    EXPECT_DOUBLE_EQ(forward(80.0), -20.0);
    EXPECT_DOUBLE_EQ(forward(100.0), 0.0);
    EXPECT_DOUBLE_EQ(forward(120.0), 20.0);
}

TEST(PayoffTest, SignedUnderlyingAndStrike) {
    const VanillaPayoff call{OptionType::Call, -10.0};
    const VanillaPayoff put{OptionType::Put, -10.0};
    const ForwardPayoff forward{-10.0};
    const AssetOrNothingPayoff asset{OptionType::Put, -10.0};

    EXPECT_DOUBLE_EQ(call(-5.0), 5.0);
    EXPECT_DOUBLE_EQ(put(-15.0), 5.0);
    EXPECT_DOUBLE_EQ(forward(-15.0), -5.0);
    EXPECT_DOUBLE_EQ(asset(-15.0), -15.0);
}

TEST(PayoffTest, PutCallPayoffIdentity) {
    const VanillaPayoff call{OptionType::Call, 100.0};
    const VanillaPayoff put{OptionType::Put, 100.0};
    const ForwardPayoff forward{100.0};

    for (const Real underlying : {-20.0, 80.0, 100.0, 120.0}) {
        EXPECT_DOUBLE_EQ(call(underlying) - put(underlying),
            forward(underlying));
    }
}

TEST(PayoffTest, DigitalDecomposition) {
    for (const auto type : {OptionType::Call, OptionType::Put}) {
        const VanillaPayoff vanilla{type, 100.0};
        const CashOrNothingPayoff cash{type, 100.0, 100.0};
        const AssetOrNothingPayoff asset{type, 100.0};

        for (const Real underlying : {80.0, 100.0, 120.0}) {
            const auto decomposition = type == OptionType::Call
                ? asset(underlying) - cash(underlying)
                : cash(underlying) - asset(underlying);

            EXPECT_DOUBLE_EQ(vanilla(underlying), decomposition);
        }
    }
}

TEST(PayoffTest, ZeroStrikeAndCashAmount) {
    const VanillaPayoff call{OptionType::Call, 0.0};
    const CashOrNothingPayoff cash{OptionType::Call, 0.0, 0.0};

    EXPECT_DOUBLE_EQ(call(10.0), 10.0);
    EXPECT_DOUBLE_EQ(cash(10.0), 0.0);
}

TEST(PayoffTest, RejectsInvalidOptionType) {
    const auto invalid = static_cast<OptionType>(99);

    EXPECT_THROW((VanillaPayoff{invalid, 100.0}),
        InvalidArgumentError);
    EXPECT_THROW((CashOrNothingPayoff{invalid, 100.0}),
        InvalidArgumentError);
    EXPECT_THROW((AssetOrNothingPayoff{invalid, 100.0}),
        InvalidArgumentError);
}

TEST(PayoffTest, RejectsNonFiniteParameters) {
    const auto nan = std::numeric_limits<Real>::quiet_NaN();
    const auto inf = std::numeric_limits<Real>::infinity();

    for (const auto invalid : {nan, inf, -inf}) {
        EXPECT_THROW((VanillaPayoff{OptionType::Call, invalid}),
            InvalidArgumentError);
        EXPECT_THROW((CashOrNothingPayoff{OptionType::Call, invalid}),
            InvalidArgumentError);
        EXPECT_THROW((AssetOrNothingPayoff{OptionType::Call, invalid}),
            InvalidArgumentError);
        EXPECT_THROW((ForwardPayoff{invalid}), InvalidArgumentError);
        EXPECT_THROW((CashOrNothingPayoff{
            OptionType::Call, 100.0, invalid
        }), InvalidArgumentError);
    }

    EXPECT_THROW((CashOrNothingPayoff{OptionType::Call, 100.0, -1.0}),
        InvalidArgumentError);
}

TEST(PayoffTest, RejectsNonFiniteUnderlying) {
    const VanillaPayoff vanilla{OptionType::Call, 100.0};
    const CashOrNothingPayoff cash{OptionType::Put, 100.0};
    const AssetOrNothingPayoff asset{OptionType::Call, 100.0};
    const ForwardPayoff forward{100.0};

    for (const auto invalid : {
        std::numeric_limits<Real>::quiet_NaN(),
        std::numeric_limits<Real>::infinity(),
        -std::numeric_limits<Real>::infinity()
    }) {
        EXPECT_THROW(static_cast<void>(vanilla(invalid)), InvalidArgumentError);
        EXPECT_THROW(static_cast<void>(cash(invalid)), InvalidArgumentError);
        EXPECT_THROW(static_cast<void>(asset(invalid)), InvalidArgumentError);
        EXPECT_THROW(static_cast<void>(forward(invalid)), InvalidArgumentError);
    }
}

TEST(PayoffTest, DetectsOverflow) {
    const auto max = std::numeric_limits<Real>::max();
    const VanillaPayoff call{OptionType::Call, -max};
    const VanillaPayoff put{OptionType::Put, max};
    const ForwardPayoff forward{-max};

    EXPECT_THROW(static_cast<void>(call(max)), NumericalError);
    EXPECT_THROW(static_cast<void>(put(-max)), NumericalError);
    EXPECT_THROW(static_cast<void>(forward(max)), NumericalError);

    // Deep out-of-the-money options should not overflow.
    const VanillaPayoff otm_call{OptionType::Call, max};
    const VanillaPayoff otm_put{OptionType::Put, -max};

    EXPECT_DOUBLE_EQ(otm_call(-max), 0.0);
    EXPECT_DOUBLE_EQ(otm_put(max), 0.0);
}
