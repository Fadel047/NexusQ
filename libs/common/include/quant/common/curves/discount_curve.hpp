#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <iterator>
#include <utility>
#include <vector>

#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/common/day_count/day_count.hpp>
#include <quant/math/interpolation/log_linear_interpolation.hpp>

namespace nexusq::common {

class DiscountCurve {
public:
    // Curve time must increase strictly with calendar dates, even between
    // pillars. Instruments may use separate day counts for accrual.
    DiscountCurve(
        const core::Date& reference_date,
        const std::vector<core::Date>& pillar_dates,
        std::vector<core::Real> discount_factors,
        DayCountConvention day_count = DayCountConvention::Actual365Fixed,
        math::ExtrapolationPolicy extrapolation = math::ExtrapolationPolicy::None
    )
        : reference_date_(reference_date),
          day_count_(day_count),
          interpolation_(make_interpolation(
              reference_date,
              pillar_dates,
              std::move(discount_factors),
              day_count,
              extrapolation
          )) {}

    [[nodiscard]]
    const core::Date& reference_date() const noexcept {
        return reference_date_;
    }

    [[nodiscard]]
    DayCountConvention day_count() const noexcept {
        return day_count_;
    }

    [[nodiscard]]
    core::Real time(const core::Date& date) const {
        if (date < reference_date_) {
            throw core::InvalidArgumentError(
                "Date precedes curve reference date"
            );
        }

        return year_fraction(reference_date_, date, day_count_);
    }

    [[nodiscard]]
    core::Real discount_factor(core::Real t) const {
        if (!std::isfinite(t) || t < 0.0) {
            throw core::InvalidArgumentError(
                "Curve time must be finite and non-negative"
            );
        }

        return interpolation_(t);
    }

    [[nodiscard]]
    core::Real discount_factor(const core::Date& date) const {
        return discount_factor(time(date));
    }

    // Continuously compounded zero rate.
    [[nodiscard]]
    core::Real zero_rate(core::Real t) const {
        if (t <= 0.0) {
            throw core::InvalidArgumentError(
                "Zero rate requires positive time"
            );
        }

        return checked_rate(
            -std::log(discount_factor(t)) / t
        );
    }

    [[nodiscard]]
    core::Real zero_rate(const core::Date& date) const {
        return zero_rate(time(date));
    }

    // Simple forward rate.
    [[nodiscard]]
    core::Real forward_rate(
        const core::Date& start,
        const core::Date& end,
        DayCountConvention accrual_day_count
    ) const {
        if (start < reference_date_ || end <= start) {
            throw core::InvalidArgumentError(
                "Invalid forward period"
            );
        }

        const auto accrual =
            year_fraction(start, end, accrual_day_count);

        if (!std::isfinite(accrual) || accrual <= 0.0) {
            throw core::InvalidArgumentError(
                "Forward accrual must be positive and finite"
            );
        }

        const auto log_ratio =
            std::log(discount_factor(start))
            - std::log(discount_factor(end));

        return checked_rate(
            std::expm1(log_ratio) / accrual
        );
    }

private:
    [[nodiscard]]
    static math::LogLinearInterpolation make_interpolation(
        const core::Date& reference_date,
        const std::vector<core::Date>& pillar_dates,
        std::vector<core::Real> discount_factors,
        DayCountConvention day_count,
        math::ExtrapolationPolicy extrapolation
    ) {
        if (day_count != DayCountConvention::ActualActual &&
            day_count != DayCountConvention::Actual360 &&
            day_count != DayCountConvention::Actual365Fixed &&
            day_count != DayCountConvention::Actual365E) {
            throw core::InvalidArgumentError(
                "Curve time requires ActualActual, Actual360, "
                "Actual365Fixed or Actual365E"
            );
        }

        if (
            pillar_dates.empty()
            || pillar_dates.size() != discount_factors.size()
        ) {
            throw core::InvalidArgumentError(
                "Curve requires matching non-empty pillars and discount factors"
            );
        }

        if (
            pillar_dates.front() <= reference_date
            || std::adjacent_find(
                pillar_dates.begin(),
                pillar_dates.end(),
                std::greater_equal<>{}
            ) != pillar_dates.end()
        ) {
            throw core::InvalidArgumentError(
                "Curve pillars must increase strictly after the reference date"
            );
        }

        // Anchor the curve at P(0) = 1.
        std::vector<core::Real> times;

        times.reserve(pillar_dates.size() + 1);
        times.push_back(0.0);

        std::transform(
            pillar_dates.begin(),
            pillar_dates.end(),
            std::back_inserter(times),
            [&](const core::Date& date) {
                return year_fraction(
                    reference_date,
                    date,
                    day_count
                );
            }
        );

        discount_factors.insert(
            discount_factors.begin(),
            1.0
        );

        return math::LogLinearInterpolation{
            std::move(times),
            std::move(discount_factors),
            extrapolation
        };
    }

    [[nodiscard]]
    static core::Real checked_rate(core::Real rate) {
        if (!std::isfinite(rate)) {
            throw core::NumericalError(
                "Curve produced a non-finite rate"
            );
        }

        return rate;
    }

    core::Date reference_date_;
    DayCountConvention day_count_;
    math::LogLinearInterpolation interpolation_;
};

} // namespace nexusq::common
