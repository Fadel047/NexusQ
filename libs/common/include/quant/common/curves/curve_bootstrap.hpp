#pragma once

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>
#include <utility>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/schedule/schedule.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/common/curves/discount_curve.hpp>
#include <quant/math/solvers/brent.hpp>

namespace nexusq::common {

struct DepositQuote {
    core::Date maturity;
    core::Real rate;
    DayCountConvention day_count;
};

struct SwapQuote {
    core::Schedule fixed_schedule;
    core::Real rate;
    DayCountConvention day_count;
};

namespace detail {

struct FixedCoupon {
    core::Date payment_date;
    core::Real accrual;
};

[[nodiscard]]
inline core::Real bootstrap_accrual(
    const core::Date& start,
    const core::Date& end,
    DayCountConvention day_count
) {
    const auto accrual = year_fraction(start, end, day_count);

    if (!std::isfinite(accrual) || accrual <= 0.0) {
        throw core::InvalidArgumentError(
            "Accrual must be positive and finite"
        );
    }

    return accrual;
}

[[nodiscard]]
inline std::vector<FixedCoupon> fixed_coupons(
    const core::Date& reference_date,
    const SwapQuote& quote
) {
    const auto& periods = quote.fixed_schedule.periods();

    if (
        periods.empty()
        || periods.front().accrual_start != reference_date
    ) {
        throw core::InvalidArgumentError(
            "Swap must start on the reference date"
        );
    }

    std::vector<FixedCoupon> coupons;
    coupons.reserve(periods.size());

    std::transform(
        periods.begin(),
        periods.end(),
        std::back_inserter(coupons),
        [&](const core::SchedulePeriod& period) {
            if (period.payment_date != period.accrual_end) {
                throw core::InvalidArgumentError(
                    "Swap payment dates must match accrual ends"
                );
            }

            return FixedCoupon{
                period.payment_date,
                bootstrap_accrual(
                    period.accrual_start,
                    period.accrual_end,
                    quote.day_count
                )
            };
        }
    );

    return coupons;
}

template <typename Function>
[[nodiscard]]
core::Real solve_log_discount(
    Function&& residual,
    core::Real center
) {
    core::Real width = 1.0;

    // Expand the bracket in log-discount space.
    for (core::Size i = 0; i < 7; ++i, width *= 2.0) {
        const auto lower = std::max(-700.0, center - width);
        const auto upper = std::min(700.0, center + width);

        const auto f_lower = residual(lower);
        const auto f_upper = residual(upper);

        if (
            f_lower == 0.0
            || f_upper == 0.0
            || std::signbit(f_lower) != std::signbit(f_upper)
        ) {
            return math::brent(residual, lower, upper);
        }
    }

    throw core::NumericalError(
        "Unable to bracket swap discount factor"
    );
}

} // namespace detail

[[nodiscard]]
inline DiscountCurve bootstrap_discount_curve(
    const core::Date& reference_date,
    const std::vector<DepositQuote>& deposits,
    const std::vector<SwapQuote>& swaps,
    DayCountConvention curve_day_count = DayCountConvention::Actual365Fixed,
    math::ExtrapolationPolicy extrapolation = math::ExtrapolationPolicy::None
) {
    std::vector<core::Date> pillar_dates;
    std::vector<core::Real> discount_factors;

    const auto count = deposits.size() + swaps.size();

    pillar_dates.reserve(count);
    discount_factors.reserve(count);

    const auto add_pillar = [&](
        const core::Date& maturity,
        core::Real rate
    ) {
        const auto& previous = pillar_dates.empty()
            ? reference_date
            : pillar_dates.back();

        if (maturity <= previous || !std::isfinite(rate)) {
            throw core::InvalidArgumentError(
                "Quotes must have finite rates and increasing maturities"
            );
        }

        pillar_dates.push_back(maturity);
    };

    // Bootstrap spot-starting deposits.
    for (const auto& quote : deposits) {
        add_pillar(quote.maturity, quote.rate);

        const auto accrual = detail::bootstrap_accrual(
            reference_date,
            quote.maturity,
            quote.day_count
        );

        const auto denominator = 1.0 + quote.rate * accrual;
        const auto discount = 1.0 / denominator;

        if (!std::isfinite(discount) || discount <= 0.0) {
            throw core::InvalidArgumentError(
                "Invalid deposit discount factor"
            );
        }

        discount_factors.push_back(discount);
    }

    // Bootstrap single-curve par swaps.
    for (const auto& quote : swaps) {
        const auto coupons = detail::fixed_coupons(
            reference_date,
            quote
        );

        const auto maturity = coupons.back().payment_date;

        add_pillar(maturity, quote.rate);

        const auto center = discount_factors.empty()
            ? 0.0
            : std::log(discount_factors.back());

        discount_factors.push_back(1.0);

        const auto residual = [&](core::Real log_discount) {
            const auto discount = std::exp(log_discount);

            discount_factors.back() = discount;

            const DiscountCurve curve{
                reference_date,
                pillar_dates,
                discount_factors,
                curve_day_count
            };

            const auto annuity = std::accumulate(
                coupons.begin(),
                coupons.end(),
                0.0,
                [&](core::Real sum, const detail::FixedCoupon& coupon) {
                    return sum + coupon.accrual
                        * curve.discount_factor(coupon.payment_date);
                }
            );

            return quote.rate * annuity - (1.0 - discount);
        };

        const auto log_discount = detail::solve_log_discount(
            residual,
            center
        );

        discount_factors.back() = std::exp(log_discount);
    }

    return DiscountCurve{
        reference_date,
        pillar_dates,
        std::move(discount_factors),
        curve_day_count,
        extrapolation
    };
}

} // namespace nexusq::common
