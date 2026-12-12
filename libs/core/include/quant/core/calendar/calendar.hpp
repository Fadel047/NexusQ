#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/calendar/business_day_convention.hpp>

namespace nexusq::core {

class Calendar {
public:
    explicit Calendar(std::vector<Date> holidays = {})
        : holidays_(std::move(holidays)) {
        std::ranges::sort(holidays_);

        holidays_.erase(
            std::unique(holidays_.begin(), holidays_.end()),
            holidays_.end()
        );
    }

    [[nodiscard]] static bool is_weekend(const Date& date) noexcept {
        const std::chrono::weekday weekday{date.to_sys_days()};

        return weekday == std::chrono::Saturday ||
               weekday == std::chrono::Sunday;
    }

    [[nodiscard]] bool is_holiday(const Date& date) const noexcept {
        return std::ranges::binary_search(holidays_, date);
    }

    [[nodiscard]] bool is_business_day(const Date& date) const noexcept {
        return !is_weekend(date) && !is_holiday(date);
    }

    [[nodiscard]] std::int64_t business_days_between(
        const Date& start,
        const Date& end
    ) const {
        const auto [first, last] = std::minmax(start, end);

        const auto days = last - first;
        const int remainder = static_cast<int>(days % 7);

        const int weekday = static_cast<int>(
            std::chrono::weekday{
                first.to_sys_days()
            }.iso_encoding()
        ) - 1;

        const auto weekdays = (days / 7) * 5
            + std::min(remainder, std::max(0, 5 - weekday))
            + std::max(0, remainder - (7 - weekday));

        const auto holidays = std::count_if(
            std::ranges::lower_bound(holidays_, first),
            std::ranges::lower_bound(holidays_, last),
            [](const Date& date) {
                return !is_weekend(date);
            }
        );

        const auto result = weekdays - holidays;

        return start <= end ? result : -result;
    }

    [[nodiscard]] Date adjust(
        const Date& date,
        BusinessDayConvention convention
    ) const {
        switch (convention) {
            case BusinessDayConvention::Unadjusted:
                return date;

            case BusinessDayConvention::Following:
                return shift(date, 1);

            case BusinessDayConvention::ModifiedFollowing:
                return modified_shift(date, 1);

            case BusinessDayConvention::Preceding:
                return shift(date, -1);

            case BusinessDayConvention::ModifiedPreceding:
                return modified_shift(date, -1);
        }

        throw InvalidArgumentError(
            "Invalid business day convention"
        );
    }

private:
    [[nodiscard]] Date shift(Date date, int step) const {
        while (!is_business_day(date)) {
            date = date.add_days(step);
        }

        return date;
    }

    [[nodiscard]] Date modified_shift(
        const Date& date,
        int step
    ) const {
        const auto month_end = std::chrono::year{date.year()}
            / std::chrono::month{date.month()}
            / std::chrono::last;

        const unsigned boundary =
            step > 0 ? static_cast<unsigned>(month_end.day()) : 1;

        Date candidate = date;

        while (!is_business_day(candidate) &&
               candidate.day() != boundary) {
            candidate = candidate.add_days(step);
        }

        return is_business_day(candidate)
            ? candidate
            : shift(date, -step);
    }

    std::vector<Date> holidays_;
};

} // namespace nexusq::core
