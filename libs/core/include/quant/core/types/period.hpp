#pragma once

#include <cstdint>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>

namespace nexusq::core {

enum class PeriodUnit {
    Days,
    Weeks,
    Months,
    Years
};

class Period {
public:
    [[nodiscard]] static constexpr Period days(int length) noexcept {
        return Period{length, PeriodUnit::Days};
    }

    [[nodiscard]] static constexpr Period weeks(int length) noexcept {
        return Period{length, PeriodUnit::Weeks};
    }

    [[nodiscard]] static constexpr Period months(int length) noexcept {
        return Period{length, PeriodUnit::Months};
    }

    [[nodiscard]] static constexpr Period years(int length) noexcept {
        return Period{length, PeriodUnit::Years};
    }

    [[nodiscard]] constexpr int length() const noexcept {
        return length_;
    }

    [[nodiscard]] constexpr PeriodUnit unit() const noexcept {
        return unit_;
    }

    friend constexpr bool operator==(
        const Period&, const Period&
    ) noexcept = default;

    friend Date operator+(const Date& date, const Period& period) {
        switch (period.unit_) {
            case PeriodUnit::Days:
                return date.add_days(period.length_);

            case PeriodUnit::Weeks:
                return date.add_days(
                    static_cast<std::int64_t>(period.length_) * 7
                );

            case PeriodUnit::Months:
                return date.add_months(period.length_);

            case PeriodUnit::Years:
                return date.add_years(period.length_);
        }

        throw InvalidStateError("Invalid period unit");
    }

private:
    constexpr Period(int length, PeriodUnit unit) noexcept
        : length_(length), unit_(unit) {}

    int length_;
    PeriodUnit unit_;
};

} // namespace nexusq::core
