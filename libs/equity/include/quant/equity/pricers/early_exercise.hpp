#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <functional>
#include <limits>
#include <numeric>
#include <span>
#include <string_view>
#include <variant>

#include <quant/common/curves/discount_curve.hpp>
#include <quant/common/day_count/day_count.hpp>
#include <quant/common/marketdata/dividend_schedule.hpp>
#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/common/payoffs/payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/lognormal/exercise_grid.hpp>
#include <quant/engines/lognormal/finite_difference.hpp>
#include <quant/engines/lognormal/tree.hpp>
#include <quant/equity/instruments/early_exercise_option.hpp>
#include <quant/equity/instruments/european_option.hpp>
#include <quant/equity/pricers/forward.hpp>

namespace nexusq::equity {

template <typename Option>
concept VanillaOption = std::same_as<Option, EuropeanOption> ||
                        std::same_as<Option, AmericanOption> ||
                        std::same_as<Option, BermudanOption>;

namespace detail {

[[nodiscard]]
inline core::Real exercise_time(
    const core::Date& today,
    const core::Date& date,
    core::Real fraction,
    common::DayCountConvention basis
) {
    const auto t = common::year_fraction(today, date, basis);
    if (fraction == 0.0) {
        return t;
    }
    return std::lerp(t, common::year_fraction(today, date.add_days(1), basis), fraction);
}

template <VanillaOption Option>
[[nodiscard]]
inline engines::LognormalExerciseGrid exercise_grid(
    const Option& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    common::FlatVolatility volatility,
    core::Size time_steps,
    const Dividends& dividends
) {
    if (time_steps == 0 || option.payoff.strike() < 0.0 ||
        volatility.type != common::VolatilityType::Lognormal ||
        !core::is_finite(volatility.value) || volatility.value < 0.0) {
        throw core::InvalidArgumentError("Invalid step count, equity strike or lognormal volatility");
    }
    const auto& today = market.reference_date();
    const auto carry = forward_inputs(
        option.underlying, option.expiry, market, discount_curve_id, dividends
    );
    const auto days = static_cast<core::Size>(option.expiry - today);
    auto interval = days;
    std::span<const core::Date> early_dates;
    if constexpr (std::same_as<Option, BermudanOption>) {
        const auto& dates = option.exercise_dates;
        if (!dates.empty() && (dates.back() >= option.expiry ||
            std::ranges::adjacent_find(dates, std::greater_equal<>{}) != dates.end())) {
            throw core::InvalidArgumentError("Bermudan dates must increase strictly before expiry");
        }
        early_dates = {std::ranges::lower_bound(dates, today), dates.end()};
        for (const auto& date : early_dates) {
            interval = std::gcd(interval, static_cast<core::Size>(date - today));
        }
    }

    const auto is_call = option.payoff.type() == common::OptionType::Call;
    const auto sign = is_call ? 1.0 : -1.0;
    const auto strike = option.payoff.strike();
    if (days == 0) {
        return {0.0, {engines::DiscountedExercise{sign * carry.spot, -sign * strike}}};
    }

    std::span<const common::CashDividend> events;
    if (const auto* cash = std::get_if<CashDividends>(&dividends)) {
        const auto& schedule = market.dividend_schedule(cash->schedule_id).dividends();
        const auto ex = &common::CashDividend::ex_date;
        events = {std::ranges::upper_bound(schedule, today, {}, ex),
                  std::ranges::upper_bound(schedule, option.expiry, {}, ex)};
        if constexpr (std::same_as<Option, AmericanOption>) {
            for (const auto& event : events) {
                interval = std::gcd(interval, static_cast<core::Size>(event.ex_date - today));
            }
        }
    }

    // Round up to a uniform grid containing every required calendar date exactly.
    const auto multiple = days / interval;
    const auto limit = std::numeric_limits<core::Size>::max() / std::max(days, core::Size{2});
    if (time_steps > limit - multiple) {
        throw core::InvalidArgumentError("Too many exercise steps");
    }
    const auto steps = ((time_steps - 1) / multiple + 1) * multiple;
    const auto time = common::year_fraction(
        today, option.expiry, common::DayCountConvention::Actual365Fixed
    );
    engines::LognormalExerciseGrid grid{volatility.value * std::sqrt(time), {}};
    grid.exercise.resize(steps + 1);

    const auto* yield = std::get_if<DividendYield>(&dividends);
    const auto& curve = market.discount_curve(discount_curve_id);
    core::Real escrow = 0.0;
    // Visit exercise nodes backwards so each entitlement enters the escrow once.
    const auto set_exercise = [&](core::Size i) {
        const auto date = today.add_days(i * days / steps);
        const auto fraction = static_cast<core::Real>(i * days % steps) / steps;
        const auto funding_time = exercise_time(today, date, fraction, curve.day_count());
        const auto discount = curve.discount_factor(funding_time);
        auto prepaid = carry.forward * carry.discount_factor;
        if (yield) {
            const auto t = exercise_time(today, date, fraction, yield->day_count);
            prepaid = carry.spot * std::exp(-yield->rate * t);
        } else {
            // An American call can exercise immediately before detachment. For a put
            // the ex-dividend value dominates. Dated exercise is always ex-dividend.
            const bool before_ex = std::same_as<Option, AmericanOption> && is_call && fraction == 0.0;
            while (!events.empty() && (events.back().ex_date > date ||
                   (before_ex && events.back().ex_date == date))) {
                const auto& event = events.back();
                if (event.amount > 0.0) {
                    escrow += event.amount * curve.discount_factor(event.payment_date);
                }
                events = events.first(events.size() - 1);
            }
        }
        if (!core::is_finite(prepaid) || prepaid <= 0.0) {
            throw core::NumericalError("Invalid prepaid forward at exercise");
        }
        grid.exercise[i] = engines::DiscountedExercise{
            sign * prepaid, sign * (escrow - strike * discount)
        };
    };

    set_exercise(steps);
    if constexpr (std::same_as<Option, AmericanOption>) {
        for (core::Size i = steps; i-- > 0;) {
            set_exercise(i);
        }
    } else if constexpr (std::same_as<Option, BermudanOption>) {
        for (core::Size i = early_dates.size(); i-- > 0;) {
            set_exercise(static_cast<core::Size>(early_dates[i] - today) * steps / days);
        }
    }
    return grid;
}

} // namespace detail

template <VanillaOption Option>
[[nodiscard]]
inline core::Real binomial_price(
    const Option& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    common::FlatVolatility volatility,
    core::Size time_steps = 500,
    const Dividends& dividends = DividendYield{}
) {
    return engines::binomial_price(detail::exercise_grid(
        option, market, discount_curve_id, volatility, time_steps, dividends
    ));
}

template <VanillaOption Option>
[[nodiscard]]
inline core::Real trinomial_price(
    const Option& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    common::FlatVolatility volatility,
    core::Size time_steps = 500,
    const Dividends& dividends = DividendYield{}
) {
    return engines::trinomial_price(detail::exercise_grid(
        option, market, discount_curve_id, volatility, time_steps, dividends
    ));
}

template <VanillaOption Option>
[[nodiscard]]
inline core::Real finite_difference_price(
    const Option& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    common::FlatVolatility volatility,
    core::Size time_steps = 500,
    core::Size space_steps = 400,
    const Dividends& dividends = DividendYield{}
) {
    return engines::finite_difference_price(detail::exercise_grid(
        option, market, discount_curve_id, volatility, time_steps, dividends
    ), space_steps);
}

} // namespace nexusq::equity
