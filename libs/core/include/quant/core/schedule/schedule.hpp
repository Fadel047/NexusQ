#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <optional>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/period.hpp>
#include <quant/core/calendar/calendar.hpp>
#include <quant/core/calendar/business_day_convention.hpp>

namespace nexusq::core {

enum class DateGenerationRule {
    Forward,
    Backward
};

enum class StubConvention {
    Short,
    Long,
    None
};

struct ScheduleSettings {
    DateGenerationRule rule = DateGenerationRule::Backward;

    StubConvention stub = StubConvention::Short;

    BusinessDayConvention convention =
        BusinessDayConvention::ModifiedFollowing;

    std::optional<BusinessDayConvention> termination_convention;

    BusinessDayConvention payment_convention =
        BusinessDayConvention::ModifiedFollowing;

    bool end_of_month = false;

    int payment_lag = 0;
};

struct SchedulePeriod {
    Date unadjusted_start;
    Date unadjusted_end;

    Date accrual_start;
    Date accrual_end;

    Date payment_date;

    bool is_regular;
};

class Schedule {
public:
    Schedule(
        const Date& start,
        const Date& end,
        const Period& tenor,
        const Calendar& calendar,
        const ScheduleSettings& settings = {}
    ) {
        if (!(start < end)) {
            throw InvalidArgumentError(
                "Schedule start must precede end"
            );
        }

        if (tenor.length() <= 0) {
            throw InvalidArgumentError(
                "Schedule tenor must be positive"
            );
        }

        if (settings.payment_lag < 0) {
            throw InvalidArgumentError(
                "Payment lag cannot be negative"
            );
        }

        const bool forward =
            settings.rule == DateGenerationRule::Forward;

        const Date& anchor = forward ? start : end;
        const Date& boundary = forward ? end : start;

        const bool eom =
            settings.end_of_month
            && is_end_of_month(anchor)
            && (
                tenor.unit() == PeriodUnit::Months
                || tenor.unit() == PeriodUnit::Years
            );

        unadjusted_dates_.push_back(anchor);

        std::vector<bool> regular;

        // Generate dates from the original anchor.
        for (long long i = 1; ; ++i) {
            const auto candidate = shifted_date(
                anchor,
                tenor,
                forward ? i : -i,
                eom
            );

            const bool reached =
                !candidate
                || (
                    forward
                        ? *candidate >= boundary
                        : *candidate <= boundary
                );

            if (reached) {
                const bool exact =
                    candidate && *candidate == boundary;

                if (!exact && settings.stub == StubConvention::None) {
                    throw InvalidArgumentError(
                        "Schedule requires an irregular stub"
                    );
                }

                if (!exact && settings.stub == StubConvention::Long) {
                    if (unadjusted_dates_.size() == 1) {
                        throw InvalidArgumentError(
                            "Long stub requires an adjacent regular period"
                        );
                    }

                    unadjusted_dates_.pop_back();
                    regular.pop_back();
                }

                unadjusted_dates_.push_back(boundary);
                regular.push_back(exact);

                break;
            }

            unadjusted_dates_.push_back(*candidate);
            regular.push_back(true);
        }

        if (!forward) {
            std::reverse(
                unadjusted_dates_.begin(),
                unadjusted_dates_.end()
            );

            std::reverse(
                regular.begin(),
                regular.end()
            );
        }

        // Adjust accrual dates.
        dates_.reserve(unadjusted_dates_.size());

        for (std::size_t i = 0; i < unadjusted_dates_.size(); ++i) {
            const auto convention =
                i + 1 == unadjusted_dates_.size()
                    ? settings.termination_convention.value_or(
                        settings.convention
                    )
                    : settings.convention;

            const Date adjusted = calendar.adjust(
                unadjusted_dates_[i],
                convention
            );

            if (!dates_.empty() && !(dates_.back() < adjusted)) {
                throw InvalidArgumentError(
                    "Adjusted schedule dates must be strictly increasing"
                );
            }

            dates_.push_back(adjusted);
        }

        // Build accrual periods and payment dates.
        periods_.reserve(regular.size());

        for (std::size_t i = 0; i < regular.size(); ++i) {
            Date payment = calendar.adjust(
                unadjusted_dates_[i + 1],
                settings.payment_convention
            );

            if (settings.payment_lag > 0) {
                payment = calendar.adjust(
                    payment,
                    BusinessDayConvention::Following
                );

                for (
                    int days_left = settings.payment_lag;
                    days_left > 0;
                ) {
                    payment = payment.add_days(1);

                    if (calendar.is_business_day(payment)) {
                        --days_left;
                    }
                }
            }

            periods_.push_back({
                unadjusted_dates_[i],
                unadjusted_dates_[i + 1],
                dates_[i],
                dates_[i + 1],
                payment,
                regular[i]
            });
        }
    }

    [[nodiscard]] const std::vector<Date>&
    unadjusted_dates() const noexcept {
        return unadjusted_dates_;
    }

    [[nodiscard]] const std::vector<Date>&
    dates() const noexcept {
        return dates_;
    }

    [[nodiscard]] const std::vector<SchedulePeriod>&
    periods() const noexcept {
        return periods_;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return periods_.size();
    }

    [[nodiscard]] const SchedulePeriod& operator[](
        std::size_t index
    ) const {
        if (index >= periods_.size()) {
            throw OutOfRangeError("Schedule period index out of range");
        }
        return periods_[index];
    }

private:
    [[nodiscard]] static bool is_end_of_month(
        const Date& date
    ) {
        const auto last =
            std::chrono::year{date.year()}
            / std::chrono::month{date.month()}
            / std::chrono::last;

        return date.day() ==
            static_cast<unsigned>(last.day());
    }

    [[nodiscard]] static std::optional<Date> shifted_date(
        const Date& anchor,
        const Period& tenor,
        long long multiple,
        bool eom
    ) {
        using namespace std::chrono;

        const long long amount =
            multiple * static_cast<long long>(tenor.length());

        if (
            tenor.unit() == PeriodUnit::Days
            || tenor.unit() == PeriodUnit::Weeks
        ) {
            const long long offset =
                amount * (
                    tenor.unit() == PeriodUnit::Weeks ? 7LL : 1LL
                );

            const auto min_date =
                sys_days{year::min() / January / 1};

            const auto max_date =
                sys_days{year::max() / December / 31};

            const auto origin = anchor.to_sys_days();

            if (
                offset < (min_date - origin).count()
                || offset > (max_date - origin).count()
            ) {
                return std::nullopt;
            }

            const year_month_day result{
                origin + days{static_cast<days::rep>(offset)}
            };

            return Date{
                static_cast<int>(result.year()),
                static_cast<unsigned>(result.month()),
                static_cast<unsigned>(result.day())
            };
        }

        if (
            tenor.unit() != PeriodUnit::Months
            && tenor.unit() != PeriodUnit::Years
        ) {
            throw InvalidArgumentError(
                "Unsupported schedule tenor unit"
            );
        }

        const long long offset =
            amount * (
                tenor.unit() == PeriodUnit::Years ? 12LL : 1LL
            );

        const long long month_index =
            static_cast<long long>(anchor.year()) * 12
            + anchor.month() - 1
            + offset;

        const long long year_number =
            (month_index >= 0 ? month_index : month_index - 11) / 12;

        if (
            year_number < static_cast<int>(year::min())
            || year_number > static_cast<int>(year::max())
        ) {
            return std::nullopt;
        }

        const auto ym =
            year{static_cast<int>(year_number)}
            / month{
                static_cast<unsigned>(
                    month_index - 12 * year_number + 1
                )
            };

        const auto last_day =
            static_cast<unsigned>((ym / last).day());

        return Date{
            static_cast<int>(year_number),
            static_cast<unsigned>(ym.month()),
            eom ? last_day : std::min(anchor.day(), last_day)
        };
    }

    std::vector<Date> unadjusted_dates_;
    std::vector<Date> dates_;
    std::vector<SchedulePeriod> periods_;
};

} // namespace nexusq::core
