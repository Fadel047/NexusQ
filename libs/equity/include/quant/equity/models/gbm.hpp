#pragma once

#include <cmath>
#include <concepts>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

#include <quant/common/day_count/day_count.hpp>
#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/equity/instruments/equity.hpp>
#include <quant/equity/pricers/forward.hpp>
#include <quant/math/random/distributions/normal_distribution.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::equity {

template <typename Volatility>
concept GbmVolatility = std::same_as<Volatility, common::FlatVolatility> ||
                        std::same_as<Volatility, common::VolatilityCurve>;

namespace detail {

[[nodiscard]]
inline core::Real gbm_value(core::Real forward, core::Real brownian, core::Real variance) {
    const auto value = forward * std::exp(brownian - 0.5 * variance);
    if (!core::is_finite(value) || value <= 0.0) {
        throw core::NumericalError("GBM value outside representable range");
    }
    return value;
}

struct GbmStep {
    core::Real risky_forward;
    core::Real escrow = 0.0;
    core::Real time;
    core::Real sigma;
    core::Real variance;
    core::Real deviation;
};

struct GbmGrid {
    std::vector<GbmStep> steps;
    core::Real discount;

    void set_variances() {
        if (!core::is_finite(discount) || discount <= 0.0) {
            throw core::NumericalError("Invalid GBM discount factor");
        }
        core::Real previous = 0.0;
        for (auto& step : steps) {
            step.variance = step.sigma * step.sigma * step.time;
            if (!core::is_finite(step.variance) || !core::is_finite(step.risky_forward) ||
                step.risky_forward <= 0.0 || !core::is_finite(step.escrow)) {
                throw core::NumericalError("Invalid GBM step");
            }
            if (step.variance < previous) {
                throw core::InvalidArgumentError("Total variance must not decrease across GBM dates");
            }
            step.deviation = std::sqrt(step.variance - previous);
            previous = step.variance;
        }
    }

    template <typename Shock>
    void generate(std::span<core::Real> path, Shock&& shock) const {
        core::Real brownian = 0.0;
        for (core::Size i = 0; i < steps.size(); ++i) {
            const auto& step = steps[i];
            if (step.deviation > 0.0) {
                brownian += step.deviation * shock(i);
            }
            path[i] = gbm_value(step.risky_forward, brownian, step.variance) + step.escrow;
            if (!core::is_finite(path[i])) {
                throw core::NumericalError("GBM stock price outside representable range");
            }
        }
    }
};

template <GbmVolatility Volatility>
[[nodiscard]]
inline GbmGrid gbm_grid(
    const Equity& stock,
    const std::vector<core::Date>& dates,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const Volatility& volatility,
    const Dividends& dividends
) {
    const auto& reference = market.reference_date();
    if (dates.empty() || dates.front() <= reference) {
        throw core::InvalidArgumentError("GBM requires future observation dates");
    }

    auto day_count = common::DayCountConvention::Actual365Fixed;
    if constexpr (std::same_as<Volatility, common::FlatVolatility>) {
        if (volatility.type != common::VolatilityType::Lognormal ||
            !core::is_finite(volatility.value) || volatility.value < 0.0) {
            throw core::InvalidArgumentError("Invalid lognormal volatility for GBM");
        }
    } else {
        if (volatility.type() != common::VolatilityType::Lognormal ||
            volatility.reference_date() != reference) {
            throw core::InvalidArgumentError("Incompatible volatility curve for GBM");
        }
        day_count = volatility.day_count();
    }

    const auto carry = forward_inputs(
        stock, dates.back(), market, discount_curve_id, dividends
    );
    GbmGrid grid{std::vector<GbmStep>(dates.size()), carry.discount_factor};
    const auto& curve = market.discount_curve(discount_curve_id);
    const auto* cash = std::get_if<CashDividends>(&dividends);
    const auto* schedule = cash ? &market.dividend_schedule(cash->schedule_id) : nullptr;
    core::Real remaining_pv = 0.0;
    // Walk backwards so each cash event enters the remaining balance once.
    for (core::Size i = dates.size(); i-- > 0;) {
        if (i > 0 && dates[i] <= dates[i - 1]) {
            throw core::InvalidArgumentError("GBM observation dates must increase strictly");
        }
        auto& step = grid.steps[i];
        if (i + 1 == dates.size()) {
            step.risky_forward = carry.forward;
        } else if (schedule) {
            remaining_pv += cash_dividend_pv(
                *schedule, curve, dates[i], dates[i + 1]
            ).amount;
            const auto discount = curve.discount_factor(dates[i]);
            step.risky_forward = carry.forward * grid.discount / discount;
            step.escrow = remaining_pv / discount;
        } else {
            const auto& yield = std::get<DividendYield>(dividends);
            const auto time = common::year_fraction(reference, dates[i], yield.day_count);
            step.risky_forward = carry.spot * std::exp(-yield.rate * time)
                               / curve.discount_factor(dates[i]);
        }

        if constexpr (std::same_as<Volatility, common::FlatVolatility>) {
            step.sigma = volatility.value;
        } else {
            step.sigma = volatility.volatility(dates[i]);
        }
        step.time = common::year_fraction(reference, dates[i], day_count);
    }
    grid.set_variances();
    return grid;
}

} // namespace detail

// Risk-neutral lognormal evolution of the stock net of escrowed dividends.
// The generator must outlive the sampler.
class EquityGbm {
public:
    template <GbmVolatility Volatility>
    EquityGbm(
        const Equity& stock,
        const std::vector<core::Date>& dates,
        const common::MarketData& market,
        std::string_view discount_curve_id,
        const Volatility& volatility,
        math::RandomNumberGenerator& generator,
        const Dividends& dividends = DividendYield{}
    )
        : normal_(generator),
          grid_(detail::gbm_grid(stock, dates, market, discount_curve_id, volatility, dividends)),
          path_(dates.size()) {}

    [[nodiscard]]
    core::Real discount_factor() const noexcept {
        return grid_.discount;
    }

    // Views refer to the same buffer until the next draw.
    [[nodiscard]]
    std::span<const core::Real> sample_path() {
        grid_.generate(path_, [&](core::Size) { return normal_.sample(); });
        return path_;
    }

private:
    math::NormalDistribution normal_;
    detail::GbmGrid grid_;
    std::vector<core::Real> path_;
};

} // namespace nexusq::equity
