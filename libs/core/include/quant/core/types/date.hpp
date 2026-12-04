
#pragma once

#include <chrono>
#include <compare>
#include <stdexcept>

namespace nexusq::core {

class Date {
public:
    Date(int year, unsigned month, unsigned day) {
        const std::chrono::year_month_day date{
            std::chrono::year{year},
            std::chrono::month{month},
            std::chrono::day{day}
        };

        if (!date.ok()) {
            throw std::invalid_argument("Invalid calendar date");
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

    friend auto operator<=>(const Date&, const Date&) = default;

private:
    std::chrono::sys_days value_;
};

} // namespace nexusq::core
