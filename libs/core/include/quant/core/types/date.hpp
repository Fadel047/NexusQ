#pragma once

#include <algorithm>
#include <chrono>
#include <compare>
#include <cstdint>

#include <quant/core/errors/exceptions.hpp>

namespace nexusq::core {

class Date {
public:
    Date(int year, unsigned month, unsigned day) {
        if (year < min_year || year > max_year ||
            month < 1 || month > 12 ||
            day < 1 || day > 31) {
            throw InvalidArgumentError("Invalid calendar date");
        }

        const std::chrono::year_month_day date{
            std::chrono::year{year},
            std::chrono::month{month},
            std::chrono::day{day}
        };

        if (!date.ok()) {
            throw InvalidArgumentError("Invalid calendar date");
        }

        value_ = std::chrono::sys_days{date};
    }

    [[nodiscard]] int year() const noexcept {
        return static_cast<int>(
            std::chrono::year_month_day{value_}.year()
        );
    }

    [[nodiscard]] unsigned month() const noexcept {
        return static_cast<unsigned>(
            std::chrono::year_month_day{value_}.month()
        );
    }

    [[nodiscard]] unsigned day() const noexcept {
        return static_cast<unsigned>(
            std::chrono::year_month_day{value_}.day()
        );
    }

    [[nodiscard]] std::chrono::sys_days to_sys_days() const noexcept {
        return value_;
    }

    [[nodiscard]] Date add_days(std::int64_t days) const {
        using namespace std::chrono;

        const auto current =
            static_cast<std::int64_t>(
                value_.time_since_epoch().count()
            );

        const auto min_day = sys_days{
            std::chrono::year{min_year} / January / 1
        }.time_since_epoch().count();

        const auto max_day = sys_days{
            std::chrono::year{max_year} / December / 31
        }.time_since_epoch().count();

        if (days < min_day - current || days > max_day - current) {
            throw OutOfRangeError("Date arithmetic out of range");
        }

        const auto target = current + days;

        const year_month_day date{
            sys_days{std::chrono::days{
                static_cast<std::chrono::days::rep>(target)
            }}
        };

        return Date{
            static_cast<int>(date.year()),
            static_cast<unsigned>(date.month()),
            static_cast<unsigned>(date.day())
        };
    }

    [[nodiscard]] Date add_months(int months) const {
        return shift_months(months);
    }

    [[nodiscard]] Date add_years(int years) const {
        return shift_months(
            static_cast<std::int64_t>(years) * 12
        );
    }

    friend std::int64_t operator-(
        const Date& lhs,
        const Date& rhs
    ) noexcept {
        return static_cast<std::int64_t>(
            lhs.value_.time_since_epoch().count()
        ) - static_cast<std::int64_t>(
            rhs.value_.time_since_epoch().count()
        );
    }

    friend auto operator<=>(const Date&, const Date&) = default;

private:
    static constexpr int min_year =
        static_cast<int>(std::chrono::year::min());

    static constexpr int max_year =
        static_cast<int>(std::chrono::year::max());

    [[nodiscard]] Date shift_months(
        std::int64_t months
    ) const {
        const auto target =
            static_cast<std::int64_t>(year() - min_year) * 12
            + month() - 1 + months;

        constexpr auto max_month =
            static_cast<std::int64_t>(max_year - min_year) * 12
            + 11;

        if (target < 0 || target > max_month) {
            throw OutOfRangeError("Date arithmetic out of range");
        }

        const int target_year =
            min_year + static_cast<int>(target / 12);

        const unsigned target_month =
            static_cast<unsigned>(target % 12 + 1);

        const std::chrono::year_month_day_last month_end{
            std::chrono::year{target_year},
            std::chrono::month_day_last{
                std::chrono::month{target_month}
            }
        };

        return Date{
            target_year,
            target_month,
            std::min(
                day(),
                static_cast<unsigned>(month_end.day())
            )
        };
    }

    std::chrono::sys_days value_;
};

} // namespace nexusq::core
