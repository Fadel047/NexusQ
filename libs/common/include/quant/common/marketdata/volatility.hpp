#pragma once

#include <algorithm>
#include <cmath>
#include <iterator>
#include <utility>
#include <vector>

#include <quant/common/day_count/day_count.hpp>
#include <quant/common/marketdata/strike.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/math/interpolation/bilinear_interpolation.hpp>
#include <quant/math/interpolation/interpolation_policy.hpp>
#include <quant/math/interpolation/linear_interpolation.hpp>

namespace nexusq::common {

// Per square root of a year, in decimal returns for lognormal volatility
// or in underlying quote units for normal volatility.
enum class VolatilityType {
    Lognormal,
    Normal
};

struct FlatVolatility {
    core::Real value;
    VolatilityType type;
};

namespace detail {

inline void validate_volatility_type(VolatilityType type) {
    if (type != VolatilityType::Lognormal && type != VolatilityType::Normal) {
        throw core::InvalidArgumentError("Invalid volatility type");
    }
}

inline void validate_volatility(core::Real value) {
    if (!core::is_finite(value) || value < 0.0) {
        throw core::InvalidArgumentError("Volatility must be finite and non-negative");
    }
}

[[nodiscard]]
inline core::Real checked_volatility(core::Real value) {
    if (value < 0.0) {
        throw core::NumericalError("Extrapolation produced a negative volatility");
    }
    return value;
}

[[nodiscard]]
inline core::Real volatility_time(
    const core::Date& reference_date,
    const core::Date& expiry,
    DayCountConvention day_count
) {
    if (expiry <= reference_date) {
        throw core::InvalidArgumentError("Volatility expiry must follow the reference date");
    }
    return year_fraction(reference_date, expiry, day_count);
}

[[nodiscard]]
inline std::vector<core::Real> volatility_times(
    const core::Date& reference_date,
    const std::vector<core::Date>& expiries,
    DayCountConvention day_count
) {
    validate_curve_day_count(day_count);
    std::vector<core::Real> times;
    times.reserve(expiries.size());
    std::ranges::transform(expiries, std::back_inserter(times), [&](const auto& expiry) {
        return volatility_time(reference_date, expiry, day_count);
    });
    return times;
}

inline void validate_volatility_strike(
    VolatilityType type,
    StrikeType strike_type,
    core::Real strike
) {
    validate_strike_coordinate(strike, strike_convention(strike_type));
    if (type == VolatilityType::Lognormal && strike_type == StrikeType::Absolute &&
        strike <= 0.0) {
        throw core::InvalidArgumentError("Unshifted lognormal strikes must be positive");
    }
}

} // namespace detail

// Linear interpolation of annualized volatility in expiry time.
class VolatilityCurve {
public:
    VolatilityCurve(
        core::Date reference_date,
        const std::vector<core::Date>& expiries,
        std::vector<core::Real> volatilities,
        VolatilityType type,
        DayCountConvention day_count = DayCountConvention::Actual365Fixed,
        math::ExtrapolationPolicy extrapolation = math::ExtrapolationPolicy::None
    )
        : reference_date_(reference_date),
          type_(type),
          day_count_(day_count),
          interpolation_(
              detail::volatility_times(reference_date, expiries, day_count),
              checked_quotes(type, std::move(volatilities)),
              extrapolation
          ) {}

    [[nodiscard]]
    const core::Date& reference_date() const noexcept {
        return reference_date_;
    }

    [[nodiscard]]
    VolatilityType type() const noexcept {
        return type_;
    }

    [[nodiscard]]
    DayCountConvention day_count() const noexcept {
        return day_count_;
    }

    [[nodiscard]]
    core::Real volatility(const core::Date& expiry) const {
        const auto t = detail::volatility_time(reference_date_, expiry, day_count_);
        return detail::checked_volatility(interpolation_(t));
    }

private:
    [[nodiscard]]
    static std::vector<core::Real> checked_quotes(
        VolatilityType type,
        std::vector<core::Real> quotes
    ) {
        detail::validate_volatility_type(type);
        std::ranges::for_each(quotes, detail::validate_volatility);
        return quotes;
    }

    core::Date reference_date_;
    VolatilityType type_;
    DayCountConvention day_count_;
    math::LinearInterpolation interpolation_;
};

// Bilinear interpolation of annualized volatility in expiry time (rows)
// and the original strike coordinate (columns).
class VolatilitySurface {
public:
    VolatilitySurface(
        core::Date reference_date,
        const std::vector<core::Date>& expiries,
        std::vector<core::Real> strikes,
        std::vector<std::vector<core::Real>> volatilities,
        VolatilityType type,
        DayCountConvention day_count = DayCountConvention::Actual365Fixed,
        math::ExtrapolationPolicy extrapolation = math::ExtrapolationPolicy::None
    )
        : VolatilitySurface(
              reference_date, expiries, std::move(strikes), std::move(volatilities),
              type, StrikeType::Absolute, day_count, extrapolation
          ) {}

    VolatilitySurface(
        core::Date reference_date,
        const std::vector<core::Date>& expiries,
        std::vector<core::Real> strikes,
        std::vector<std::vector<core::Real>> volatilities,
        VolatilityType type,
        StrikeType strike_type,
        DayCountConvention day_count = DayCountConvention::Actual365Fixed,
        math::ExtrapolationPolicy extrapolation = math::ExtrapolationPolicy::None
    )
        : reference_date_(reference_date),
          type_(type),
          strike_type_(strike_type),
          day_count_(day_count),
          expiries_(expiries),
          interpolation_(
              checked_strikes(type, strike_type, std::move(strikes)),
              detail::volatility_times(reference_date, expiries, day_count),
              checked_quotes(std::move(volatilities)),
              extrapolation
          ) {}

    [[nodiscard]]
    const core::Date& reference_date() const noexcept {
        return reference_date_;
    }

    [[nodiscard]]
    VolatilityType type() const noexcept {
        return type_;
    }

    [[nodiscard]]
    DayCountConvention day_count() const noexcept {
        return day_count_;
    }

    [[nodiscard]]
    StrikeType strike_type() const noexcept {
        return strike_type_;
    }

    [[nodiscard]]
    const std::vector<core::Date>& expiries() const noexcept {
        return expiries_;
    }

    [[nodiscard]]
    const std::vector<core::Real>& strikes() const noexcept {
        return interpolation_.x_coordinates();
    }

    [[nodiscard]]
    core::Real volatility(const core::Date& expiry, core::Real strike) const {
        detail::validate_volatility_strike(type_, strike_type_, strike);
        const auto t = detail::volatility_time(reference_date_, expiry, day_count_);
        return detail::checked_volatility(interpolation_(strike, t));
    }

    [[nodiscard]]
    core::Real volatility(
        const core::Date& expiry,
        core::Real strike,
        StrikeType from,
        const StrikeContext& context = {}
    ) const {
        if (from == strike_type_) {
            return volatility(expiry, strike);
        }
        auto value = convert_strike(strike, from, strike_type_, context);
        const auto& axis = strikes();
        // A conversion such as 1.1 * 100 can land one ULP outside the grid.
        if (value < axis.front() || value > axis.back()) {
            const auto edge = value < axis.front() ? axis.front() : axis.back();
            if (std::abs(value - edge) <= detail::strike_roundoff(value, strike_type_)) {
                value = edge;
            }
        }
        return volatility(expiry, value);
    }

private:
    [[nodiscard]]
    static std::vector<core::Real> checked_strikes(
        VolatilityType type,
        StrikeType strike_type,
        std::vector<core::Real> strikes
    ) {
        detail::validate_volatility_type(type);
        // The interpolator checks that the whole axis is finite and increasing.
        if (!strikes.empty()) {
            detail::validate_volatility_strike(type, strike_type, strikes.front());
        }
        return strikes;
    }

    [[nodiscard]]
    static std::vector<std::vector<core::Real>> checked_quotes(
        std::vector<std::vector<core::Real>> quotes
    ) {
        for (const auto& row : quotes) {
            std::ranges::for_each(row, detail::validate_volatility);
        }
        return quotes;
    }

    core::Date reference_date_;
    VolatilityType type_;
    StrikeType strike_type_;
    DayCountConvention day_count_;
    std::vector<core::Date> expiries_;
    math::BilinearInterpolation interpolation_;
};

} // namespace nexusq::common
