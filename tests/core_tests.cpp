#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include <gtest/gtest.h>

#include <quant/core/types/numeric.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/time.hpp>
#include <quant/core/types/identifiers.hpp>
#include <quant/core/types/period.hpp>
#include <quant/core/types/currency.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/calendar/calendar.hpp>
#include <quant/core/calendar/business_day_convention.hpp>
#include <quant/core/schedule/schedule.hpp>

using namespace nexusq::core;

namespace {

ScheduleSettings unadjusted(
    DateGenerationRule rule = DateGenerationRule::Forward
) {
    ScheduleSettings settings;

    settings.rule = rule;
    settings.convention = BusinessDayConvention::Unadjusted;
    settings.payment_convention = BusinessDayConvention::Unadjusted;

    return settings;
}

} // namespace

// Numeric tests

TEST(NumericTests, ApproximateComparison) {
    EXPECT_TRUE(approximately_equal(0.1 + 0.2, 0.3));
    EXPECT_FALSE(approximately_equal(0.1, 0.2));
}

// Date tests

TEST(DateTests, ValidDate) {
    const Date date{2024, 2, 29};

    EXPECT_EQ(date.year(), 2024);
    EXPECT_EQ(date.month(), 2);
    EXPECT_EQ(date.day(), 29);
}

TEST(DateTests, InvalidDate) {
    EXPECT_THROW(
        (Date{2025, 2, 29}),
        InvalidArgumentError
    );
}

TEST(DateTests, AddsDays) {
    const Date date{2024, 2, 28};

    EXPECT_EQ(date.add_days(1), (Date{2024, 2, 29}));
    EXPECT_EQ(date.add_days(2), (Date{2024, 3, 1}));
}

TEST(DateTests, SubtractsDays) {
    const Date date{2024, 3, 1};

    EXPECT_EQ(date.add_days(-1), (Date{2024, 2, 29}));
    EXPECT_EQ(date.add_days(-2), (Date{2024, 2, 28}));
}

TEST(DateTests, AddsMonths) {
    const Date date{2024, 11, 15};

    EXPECT_EQ(date.add_months(3), (Date{2025, 2, 15}));
    EXPECT_EQ(date.add_months(0), date);
}

TEST(DateTests, AdjustsInvalidMonthEnd) {
    EXPECT_EQ(
        (Date{2024, 1, 31}.add_months(1)),
        (Date{2024, 2, 29})
    );

    EXPECT_EQ(
        (Date{2023, 1, 31}.add_months(1)),
        (Date{2023, 2, 28})
    );
}

TEST(DateTests, SubtractsMonths) {
    const Date date{2024, 1, 31};

    EXPECT_EQ(date.add_months(-2), (Date{2023, 11, 30}));
}

TEST(DateTests, AddsAndSubtractsYears) {
    const Date date{2024, 2, 29};

    EXPECT_EQ(date.add_years(1), (Date{2025, 2, 28}));
    EXPECT_EQ(date.add_years(-4), (Date{2020, 2, 29}));
}

TEST(DateTests, ComputesSignedDayDifference) {
    const Date first{2024, 2, 28};
    const Date second{2024, 3, 1};

    EXPECT_EQ(second - first, 2);
    EXPECT_EQ(first - second, -2);
    EXPECT_EQ(first - first, 0);
}

TEST(DateTests, RejectsOutOfRangeArithmetic) {
    const Date maximum{32767, 12, 31};
    const Date minimum{-32767, 1, 1};

    EXPECT_THROW(
        static_cast<void>(maximum.add_days(1)),
        OutOfRangeError
    );

    EXPECT_THROW(
        static_cast<void>(minimum.add_months(-1)),
        OutOfRangeError
    );
}

// Time tests

TEST(TimeTests, ValidTime) {
    const Time time{14, 30, 45};

    EXPECT_EQ(time.hour(), 14);
    EXPECT_EQ(time.minute(), 30);
    EXPECT_EQ(time.second(), 45);
}

TEST(TimeTests, InvalidTime) {
    EXPECT_THROW(
        (Time{25, 0, 0}),
        InvalidArgumentError
    );
}

// Identifier tests

TEST(IdentifierTests, StrongTyping) {
    static_assert(!std::is_convertible_v<ModelId, InstrumentId>);

    const InstrumentId id{42};

    EXPECT_EQ(id.value(), 42);
}

TEST(IdentifierTests, Hashing) {
    std::unordered_set<InstrumentId> ids;

    ids.insert(InstrumentId{42});

    EXPECT_TRUE(ids.contains(InstrumentId{42}));
}

// Exception tests

TEST(ExceptionTests, Inheritance) {
    static_assert(std::is_convertible_v<NexusQError*, std::runtime_error*>);
    static_assert(std::is_convertible_v<OutOfRangeError*, InvalidArgumentError*>);
    static_assert(std::is_convertible_v<InvalidStateError*, NexusQError*>);
    static_assert(std::is_convertible_v<NumericalError*, NexusQError*>);
    static_assert(std::is_convertible_v<NotImplementedError*, NexusQError*>);

    EXPECT_THROW((Date{2025, 2, 29}), NexusQError);
    EXPECT_THROW(
        static_cast<void>(Date{32767, 12, 31}.add_days(1)),
        InvalidArgumentError
    );
}

// Period tests

TEST(PeriodTests, Construction) {
    constexpr auto period = Period::months(3);

    EXPECT_EQ(period.length(), 3);
    EXPECT_EQ(period.unit(), PeriodUnit::Months);
}

TEST(PeriodTests, Equality) {
    EXPECT_EQ(Period::months(3), Period::months(3));
    EXPECT_NE(Period::months(3), Period::months(6));
    EXPECT_NE(Period::months(3), Period::years(3));
}

TEST(PeriodTests, AddsDays) {
    const Date date{2024, 2, 28};

    EXPECT_EQ(
        date + Period::days(2),
        (Date{2024, 3, 1})
    );
}

TEST(PeriodTests, AddsWeeks) {
    const Date date{2024, 1, 1};

    EXPECT_EQ(
        date + Period::weeks(2),
        (Date{2024, 1, 15})
    );
}

TEST(PeriodTests, AddsMonths) {
    const Date date{2024, 1, 31};

    EXPECT_EQ(
        date + Period::months(1),
        (Date{2024, 2, 29})
    );
}

TEST(PeriodTests, AddsYears) {
    const Date date{2024, 2, 29};

    EXPECT_EQ(
        date + Period::years(1),
        (Date{2025, 2, 28})
    );
}

TEST(PeriodTests, NegativeAndZeroPeriods) {
    const Date date{2024, 1, 15};

    EXPECT_EQ(
        date + Period::weeks(-2),
        (Date{2024, 1, 1})
    );

    EXPECT_EQ(date + Period::days(0), date);
}

TEST(PeriodTests, RejectsOutOfRangePeriod) {
    const Date date{2024, 1, 1};

    EXPECT_THROW(
        static_cast<void>(
            date + Period::weeks(std::numeric_limits<int>::max())
        ),
        OutOfRangeError
    );
}

// Calendar tests

TEST(CalendarTests, RecognizesWeekends) {
    EXPECT_TRUE(Calendar::is_weekend(Date{2024, 6, 1}));
    EXPECT_TRUE(Calendar::is_weekend(Date{2024, 6, 2}));
}

TEST(CalendarTests, RecognizesWeekdays) {
    EXPECT_FALSE(Calendar::is_weekend(Date{2024, 6, 3}));
    EXPECT_FALSE(Calendar::is_weekend(Date{2024, 6, 7}));
}

TEST(CalendarTests, RecognizesHolidays) {
    const Calendar calendar{{Date{2024, 12, 25}}};

    EXPECT_TRUE(calendar.is_holiday(Date{2024, 12, 25}));
    EXPECT_FALSE(calendar.is_holiday(Date{2024, 12, 26}));
}

TEST(CalendarTests, RecognizesBusinessDays) {
    const Calendar calendar;

    EXPECT_TRUE(calendar.is_business_day(Date{2024, 6, 3}));
}

TEST(CalendarTests, ExcludesWeekends) {
    const Calendar calendar;

    EXPECT_FALSE(calendar.is_business_day(Date{2024, 6, 1}));
    EXPECT_FALSE(calendar.is_business_day(Date{2024, 6, 2}));
}

TEST(CalendarTests, ExcludesHolidays) {
    const Calendar calendar{{Date{2024, 12, 25}}};

    EXPECT_FALSE(calendar.is_business_day(Date{2024, 12, 25}));
    EXPECT_TRUE(calendar.is_business_day(Date{2024, 12, 26}));
}

TEST(CalendarTests, SupportsUnsortedHolidays) {
    const Calendar calendar{{
        Date{2024, 12, 25},
        Date{2024, 1, 1},
        Date{2024, 5, 1}
    }};

    EXPECT_TRUE(calendar.is_holiday(Date{2024, 1, 1}));
    EXPECT_TRUE(calendar.is_holiday(Date{2024, 5, 1}));
    EXPECT_TRUE(calendar.is_holiday(Date{2024, 12, 25}));
}

TEST(CalendarTests, SupportsDuplicateHolidays) {
    const Calendar calendar{{
        Date{2024, 12, 25},
        Date{2024, 12, 25}
    }};

    EXPECT_TRUE(calendar.is_holiday(Date{2024, 12, 25}));
    EXPECT_FALSE(calendar.is_business_day(Date{2024, 12, 25}));
}

TEST(CalendarTests, UnadjustedConvention) {
    const Calendar calendar;
    const Date date{2024, 6, 1};

    EXPECT_EQ(
        calendar.adjust(date, BusinessDayConvention::Unadjusted),
        date
    );
}

TEST(CalendarTests, FollowingConvention) {
    const Calendar calendar;

    EXPECT_EQ(
        calendar.adjust(
            Date{2024, 6, 1},
            BusinessDayConvention::Following
        ),
        (Date{2024, 6, 3})
    );
}

TEST(CalendarTests, PrecedingConvention) {
    const Calendar calendar;

    EXPECT_EQ(
        calendar.adjust(
            Date{2024, 6, 2},
            BusinessDayConvention::Preceding
        ),
        (Date{2024, 5, 31})
    );
}

TEST(CalendarTests, ModifiedFollowingConvention) {
    const Calendar calendar;

    EXPECT_EQ(
        calendar.adjust(
            Date{2024, 8, 31},
            BusinessDayConvention::ModifiedFollowing
        ),
        (Date{2024, 8, 30})
    );
}

TEST(CalendarTests, ModifiedPrecedingConvention) {
    const Calendar calendar;

    EXPECT_EQ(
        calendar.adjust(
            Date{2024, 6, 1},
            BusinessDayConvention::ModifiedPreceding
        ),
        (Date{2024, 6, 3})
    );
}

TEST(CalendarTests, AdjustsConsecutiveHolidays) {
    const Calendar calendar{{
        Date{2024, 6, 3},
        Date{2024, 6, 4}
    }};

    EXPECT_EQ(
        calendar.adjust(
            Date{2024, 6, 1},
            BusinessDayConvention::Following
        ),
        (Date{2024, 6, 5})
    );
}

TEST(CalendarTests, PreservesBusinessDay) {
    const Calendar calendar;
    const Date date{2024, 6, 3};

    EXPECT_EQ(
        calendar.adjust(date, BusinessDayConvention::Following),
        date
    );

    EXPECT_EQ(
        calendar.adjust(
            date,
            BusinessDayConvention::ModifiedPreceding
        ),
        date
    );
}

TEST(CalendarTests, RejectsInvalidConvention) {
    const Calendar calendar;

    EXPECT_THROW(
        static_cast<void>(
            calendar.adjust(
                Date{2024, 6, 1},
                static_cast<BusinessDayConvention>(99)
            )
        ),
        InvalidArgumentError
    );
}

// Currency tests

TEST(CurrencyTests, ConvertsToCode) {
    EXPECT_EQ(currency_code(Currency::USD), "USD");
    EXPECT_EQ(currency_code(Currency::EUR), "EUR");
    EXPECT_EQ(currency_code(Currency::HKD), "HKD");
}

TEST(CurrencyTests, ConvertsFromCode) {
    EXPECT_EQ(currency_from_code("GBP"), Currency::GBP);
    EXPECT_EQ(currency_from_code("JPY"), Currency::JPY);
    EXPECT_EQ(currency_from_code("SGD"), Currency::SGD);
}

TEST(CurrencyTests, RoundTrip) {
    EXPECT_EQ(
        currency_from_code(currency_code(Currency::CHF)),
        Currency::CHF
    );

    EXPECT_EQ(
        currency_from_code(currency_code(Currency::ZAR)),
        Currency::ZAR
    );
}

TEST(CurrencyTests, DistinguishesCurrencyCodes) {
    EXPECT_NE(Currency::USD, Currency::EUR);
    EXPECT_NE(Currency::CNY, Currency::CNH);
}

TEST(CurrencyTests, RejectsUnsupportedCode) {
    EXPECT_THROW(
        static_cast<void>(currency_from_code("XYZ")),
        InvalidArgumentError
    );
}

TEST(CurrencyTests, RejectsEmptyCode) {
    EXPECT_THROW(
        static_cast<void>(currency_from_code("")),
        InvalidArgumentError
    );
}

TEST(CurrencyTests, RejectsLowercaseCode) {
    EXPECT_THROW(
        static_cast<void>(currency_from_code("usd")),
        InvalidArgumentError
    );
}

TEST(CurrencyTests, RejectsInvalidCurrency) {
    EXPECT_THROW(
        static_cast<void>(
            currency_code(static_cast<Currency>(99))
        ),
        InvalidArgumentError
    );
}

// Schedule tests

TEST(ScheduleTest, RejectsIndexPastLastPeriod) {
    const Schedule schedule{
        Date{2024, 1, 15}, Date{2024, 4, 15},
        Period::months(3), Calendar{}, unadjusted()
    };

    EXPECT_THROW(static_cast<void>(schedule[schedule.size()]), OutOfRangeError);
}

TEST(ScheduleTest, RegularTenors) {
    const Schedule schedule{
        Date{2024, 1, 15},
        Date{2025, 1, 15},
        Period::months(3),
        Calendar{},
        unadjusted()
    };

    EXPECT_EQ(schedule.size(), 4u);

    EXPECT_EQ(
        schedule.dates(),
        (std::vector<Date>{
            {2024, 1, 15},
            {2024, 4, 15},
            {2024, 7, 15},
            {2024, 10, 15},
            {2025, 1, 15}
        })
    );

    EXPECT_TRUE(
        std::ranges::all_of(
            schedule.periods(),
            &SchedulePeriod::is_regular
        )
    );

    const Schedule weekly{
        Date{2024, 1, 1},
        Date{2024, 1, 15},
        Period::weeks(1),
        Calendar{},
        unadjusted()
    };

    EXPECT_EQ(
        weekly.dates(),
        (std::vector<Date>{
            {2024, 1, 1},
            {2024, 1, 8},
            {2024, 1, 15}
        })
    );

    const Schedule yearly{
        Date{2024, 2, 29},
        Date{2028, 2, 29},
        Period::years(1),
        Calendar{},
        unadjusted()
    };

    EXPECT_EQ(
        yearly.dates(),
        (std::vector<Date>{
            {2024, 2, 29},
            {2025, 2, 28},
            {2026, 2, 28},
            {2027, 2, 28},
            {2028, 2, 29}
        })
    );
}

TEST(ScheduleTest, ForwardShortAndLongStub) {
    auto settings = unadjusted();

    const Date start{2024, 1, 15};
    const Date end{2024, 8, 15};

    const Schedule short_stub{
        start,
        end,
        Period::months(3),
        Calendar{},
        settings
    };

    EXPECT_EQ(
        short_stub.unadjusted_dates(),
        (std::vector<Date>{
            start,
            {2024, 4, 15},
            {2024, 7, 15},
            end
        })
    );

    EXPECT_FALSE(short_stub[2].is_regular);

    settings.stub = StubConvention::Long;

    const Schedule long_stub{
        start,
        end,
        Period::months(3),
        Calendar{},
        settings
    };

    EXPECT_EQ(
        long_stub.unadjusted_dates(),
        (std::vector<Date>{
            start,
            {2024, 4, 15},
            end
        })
    );

    EXPECT_FALSE(long_stub[1].is_regular);
}

TEST(ScheduleTest, BackwardShortAndLongStub) {
    auto settings = unadjusted(
        DateGenerationRule::Backward
    );

    const Date start{2024, 1, 15};
    const Date end{2024, 8, 15};

    const Schedule short_stub{
        start,
        end,
        Period::months(3),
        Calendar{},
        settings
    };

    EXPECT_EQ(
        short_stub.unadjusted_dates(),
        (std::vector<Date>{
            start,
            {2024, 2, 15},
            {2024, 5, 15},
            end
        })
    );

    EXPECT_FALSE(short_stub[0].is_regular);
    EXPECT_TRUE(short_stub[1].is_regular);

    settings.stub = StubConvention::Long;

    const Schedule long_stub{
        start,
        end,
        Period::months(3),
        Calendar{},
        settings
    };

    EXPECT_EQ(
        long_stub.unadjusted_dates(),
        (std::vector<Date>{
            start,
            {2024, 5, 15},
            end
        })
    );

    EXPECT_FALSE(long_stub[0].is_regular);
}

TEST(ScheduleTest, EndOfMonthAndNoDrift) {
    auto settings = unadjusted();

    const Schedule no_eom{
        Date{2024, 1, 30},
        Date{2024, 4, 30},
        Period::months(1),
        Calendar{},
        settings
    };

    EXPECT_EQ(
        no_eom.dates(),
        (std::vector<Date>{
            {2024, 1, 30},
            {2024, 2, 29},
            {2024, 3, 30},
            {2024, 4, 30}
        })
    );

    settings.end_of_month = true;

    const Schedule eom{
        Date{2024, 2, 29},
        Date{2024, 5, 31},
        Period::months(1),
        Calendar{},
        settings
    };

    EXPECT_EQ(
        eom.dates(),
        (std::vector<Date>{
            {2024, 2, 29},
            {2024, 3, 31},
            {2024, 4, 30},
            {2024, 5, 31}
        })
    );

    settings.rule = DateGenerationRule::Backward;

    const Schedule backward{
        Date{2024, 2, 29},
        Date{2024, 5, 31},
        Period::months(1),
        Calendar{},
        settings
    };

    EXPECT_EQ(backward.dates(), eom.dates());
}

TEST(ScheduleTest, AdjustmentAndPaymentLag) {
    ScheduleSettings settings;

    settings.rule = DateGenerationRule::Forward;
    settings.convention = BusinessDayConvention::ModifiedFollowing;
    settings.payment_convention = BusinessDayConvention::Following;
    settings.payment_lag = 2;

    const Calendar calendar{{
        Date{2024, 7, 1}
    }};

    const Schedule schedule{
        Date{2024, 5, 30},
        Date{2024, 6, 30},
        Period::months(1),
        calendar,
        settings
    };

    EXPECT_EQ(
        schedule[0].unadjusted_end,
        (Date{2024, 6, 30})
    );

    EXPECT_EQ(
        schedule[0].accrual_end,
        (Date{2024, 6, 28})
    );

    EXPECT_EQ(
        schedule[0].payment_date,
        (Date{2024, 7, 4})
    );
}

TEST(ScheduleTest, TerminationConventionOverridesRegular) {
    auto settings = unadjusted();

    settings.termination_convention =
        BusinessDayConvention::Following;

    const Schedule schedule{
        Date{2024, 4, 30},
        Date{2024, 6, 30},
        Period::months(1),
        Calendar{},
        settings
    };

    EXPECT_EQ(
        schedule.dates().back(),
        (Date{2024, 7, 1})
    );

    EXPECT_EQ(
        schedule.unadjusted_dates().back(),
        (Date{2024, 6, 30})
    );
}

TEST(ScheduleTest, RejectsInvalidInputs) {
    auto settings = unadjusted();

    settings.stub = StubConvention::None;

    EXPECT_THROW(
        (Schedule{
            Date{2024, 1, 1},
            Date{2024, 4, 2},
            Period::months(3),
            Calendar{},
            settings
        }),
        InvalidArgumentError
    );

    EXPECT_NO_THROW(
        (Schedule{
            Date{2024, 1, 1},
            Date{2024, 4, 1},
            Period::months(3),
            Calendar{},
            settings
        })
    );

    const Date start{2024, 1, 1};
    const Date end{2024, 2, 1};

    EXPECT_THROW(
        (Schedule{
            end,
            start,
            Period::months(1),
            Calendar{}
        }),
        InvalidArgumentError
    );

    settings = unadjusted();
    settings.payment_lag = -1;

    EXPECT_THROW(
        (Schedule{
            start,
            end,
            Period::months(1),
            Calendar{},
            settings
        }),
        InvalidArgumentError
    );

    settings.payment_lag = 0;
    settings.stub = StubConvention::Long;

    EXPECT_THROW(
        (Schedule{
            start,
            end,
            Period::months(3),
            Calendar{},
            settings
        }),
        InvalidArgumentError
    );
}

TEST(ScheduleTest, RejectsCollapsedAdjustedDates) {
    auto settings = unadjusted();

    settings.convention = BusinessDayConvention::Following;

    EXPECT_THROW(
        (Schedule{
            Date{2024, 6, 28},
            Date{2024, 7, 1},
            Period::days(1),
            Calendar{},
            settings
        }),
        InvalidArgumentError
    );
}
