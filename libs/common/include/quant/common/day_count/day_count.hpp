#pragma once

#include <algorithm>
#include <chrono>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/calendar/calendar.hpp>

namespace nexusq::common {

using core::Date;

enum class DayCountConvention {
    ActualActual,
    ActualFebruary29,
    Actual360,
    Actual365Fixed,
    Actual365E,
    Thirty360,
    ThirtyE360
};

namespace detail {

// Curve time must increase strictly even between pillars.
inline void validate_curve_day_count(DayCountConvention day_count) {
    if (day_count != DayCountConvention::ActualActual &&
        day_count != DayCountConvention::Actual360 &&
        day_count != DayCountConvention::Actual365Fixed &&
        day_count != DayCountConvention::Actual365E) {
        throw core::InvalidArgumentError(
            "Curve time requires ActualActual, Actual360, "
            "Actual365Fixed or Actual365E"
        );
    }
}

[[nodiscard]] inline double days_in_year(int year) noexcept {
    return std::chrono::year{year}.is_leap()
        ? 366.0
        : 365.0;
}

[[nodiscard]] inline double actual_actual(
    const Date& start,
    const Date& end
) {
    const int y1 = start.year();
    const int y2 = end.year();

    if (y1 == y2) {
        return static_cast<double>(end - start)
            / days_in_year(y1);
    }

    return static_cast<double>(Date{y1 + 1, 1, 1} - start)
               / days_in_year(y1)
         + static_cast<double>(y2 - y1 - 1)
         + static_cast<double>(end - Date{y2, 1, 1})
               / days_in_year(y2);
}

[[nodiscard]] inline bool contains_feb29(
    const Date& start,
    const Date& end
) noexcept {
    const int year = start.year();

    const int candidate = year + (4 - year % 4) % 4;

    const int next = candidate
        + (candidate == year && start.month() > 2 ? 4 : 0);

    const int leap = next
        + (next % 100 == 0 && next % 400 != 0 ? 4 : 0);

    return leap < end.year() ||
           (leap == end.year() && end.month() > 2);
}

[[nodiscard]] inline double thirty_360(
    const Date& start,
    const Date& end,
    bool european
) noexcept {
    const int d1 = static_cast<int>(
        std::min(start.day(), 30u)
    );

    const int d2 = static_cast<int>(
        european || d1 == 30
            ? std::min(end.day(), 30u)
            : end.day()
    );

    return (
        360 * (end.year() - start.year())
        + 30 * (
            static_cast<int>(end.month())
            - static_cast<int>(start.month())
        )
        + d2 - d1
    ) / 360.0;
}

}

[[nodiscard]] inline double year_fraction(
    const Date& start,
    const Date& end,
    DayCountConvention convention
) {
    const auto [first, last] = std::minmax(start, end);

    const double days = static_cast<double>(last - first);
    const double sign = start <= end ? 1.0 : -1.0;

    switch (convention) {
        case DayCountConvention::ActualActual:
            return sign * detail::actual_actual(first, last);

        case DayCountConvention::ActualFebruary29:
            return sign * days /
                (detail::contains_feb29(first, last)
                    ? 366.0
                    : 365.0);

        case DayCountConvention::Actual360:
            return sign * days / 360.0;

        case DayCountConvention::Actual365Fixed:
            return sign * days / 365.0;

        case DayCountConvention::Actual365E:
            return sign * days / 365.25;

        case DayCountConvention::Thirty360:
            return sign * detail::thirty_360(first, last, false);

        case DayCountConvention::ThirtyE360:
            return sign * detail::thirty_360(first, last, true);
    }

    throw core::InvalidArgumentError("Invalid day count convention");
}

[[nodiscard]] inline double business252_year_fraction(
    const Date& start,
    const Date& end,
    const core::Calendar& calendar
) {
    return static_cast<double>(
        calendar.business_days_between(start, end)
    ) / 252.0;
}

[[nodiscard]] inline double coupon_year_fraction(
    int coupons_per_year
) {
    if (coupons_per_year <= 0) {
        throw core::InvalidArgumentError("Invalid coupon frequency");
    }

    return 1.0 / coupons_per_year;
}

} // namespace nexusq::common
