#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <initializer_list>
#include <span>
#include <string_view>
#include <variant>

#include <quant/common/curves/discount_curve.hpp>
#include <quant/common/day_count/day_count.hpp>
#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/monte_carlo/monte_carlo.hpp>
#include <quant/equity/instruments/equity.hpp>
#include <quant/equity/models/gbm.hpp>
#include <quant/equity/pricers/forward.hpp>
#include <quant/equity/pricers/monte_carlo.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::equity {

struct MonteCarloBumps {
    core::Real relative_spot = 0.01;
    core::Real volatility = 0.001;
    core::Real time = 0.1 / 365.0;
    core::Real rate = 0.0001;
};

struct GreekEstimate {
    core::Real value;
    core::Real standard_error;
};

struct MonteCarloGreeks {
    engines::MonteCarloResult valuation;
    GreekEstimate spot_delta;
    GreekEstimate spot_gamma;
    GreekEstimate vega;
    GreekEstimate theta;
    GreekEstimate rho;
};

namespace detail {

[[nodiscard]]
inline GreekEstimate sensitivity(const engines::MonteCarloStatistics& stats) {
    const auto result = stats.result();
    return {result.price, result.standard_error};
}

struct GreekSimulation {
    math::RandomNumberGenerator& generator;
    core::Size samples;
    engines::VarianceReduction reduction;
    MonteCarloBumps bumps;
    const common::MarketData& market;
    const common::DiscountCurve& curve;
    const Equity& stock;
    const Dividends& dividends;
    core::Real expiry_time;
    core::Real funding_time;
    core::Real yield_carry;

    [[nodiscard]]
    MonteCarloGreeks known(core::Real amount, core::Real discount) const {
        const auto pv = known_payment(amount, discount);
        const auto theta = pv.price * std::log(discount) / expiry_time;
        const auto rho = -funding_time * pv.price;
        if (!core::is_finite(theta) || !core::is_finite(rho)) {
            throw core::NumericalError("Non-finite known payment sensitivity");
        }
        return {pv, {}, {}, {}, {theta, 0.0}, {rho, 0.0}};
    }

    [[nodiscard]]
    GbmGrid shift_funding(GbmGrid grid, std::span<const core::Date> dates, core::Real shift) const {
        grid.discount *= std::exp(-shift * funding_time);
        if (!core::is_finite(grid.discount) || grid.discount <= 0.0) {
            throw core::NumericalError("Invalid shifted funding discount");
        }
        if (const auto* cash = std::get_if<CashDividends>(&dividends)) {
            const auto& schedule = market.dividend_schedule(cash->schedule_id);
            const auto pv = cash_dividend_pv(
                schedule, curve, market.reference_date(), dates.back(), shift
            ).amount;
            const auto prepaid = market.spot(stock.spot_id) - pv;
            if (prepaid <= 0.0) {
                throw core::InvalidArgumentError("Funding shift exhausts prepaid equity");
            }
            core::Real remaining = 0.0;
            for (core::Size i = dates.size(); i-- > 0;) {
                if (i + 1 < dates.size()) {
                    remaining += cash_dividend_pv(schedule, curve, dates[i], dates[i + 1], shift).amount;
                }
                const auto t = curve.time(dates[i]);
                const auto discount = curve.discount_factor(t) * std::exp(-shift * t);
                grid.steps[i].risky_forward = prepaid / discount;
                grid.steps[i].escrow = remaining / discount;
            }
        } else {
            for (core::Size i = 0; i < dates.size(); ++i) {
                grid.steps[i].risky_forward *= std::exp(shift * curve.time(dates[i]));
            }
        }
        return grid;
    }

    template <typename Payment>
    [[nodiscard]]
    MonteCarloGreeks operator()(
        std::span<const core::Date> dates, const GbmGrid& base, const Payment& payment
    ) const {
        const auto spot = market.spot(stock.spot_id);
        const auto h = spot * bumps.relative_spot;
        if (!core::is_finite(h * h) || spot + h == spot || h * h == 0.0 || h >= spot ||
            bumps.time >= base.steps.front().time) {
            throw core::InvalidArgumentError("Invalid spot bump or time bump reaches first fixing");
        }

        auto spot_up = base;
        auto spot_down = base;
        auto later = base;
        auto earlier = base;
        // Freeze expiry financing and yield. All cash PVs and funding discounts
        // roll by the same factor, so the escrow at each fixing stays constant.
        const auto log_roll = std::log(base.discount) * bumps.time / expiry_time;
        later.discount *= std::exp(-log_roll);
        earlier.discount *= std::exp(log_roll);
        const auto* yield = std::get_if<DividendYield>(&dividends);
        const auto carry_roll = log_roll + yield_carry * bumps.time / expiry_time;
        const auto later_change = spot * std::expm1(carry_roll);
        const auto earlier_change = spot * std::expm1(-carry_roll);
        for (core::Size i = 0; i < dates.size(); ++i) {
            const auto slope = yield ? base.steps[i].risky_forward / spot
                                     : 1.0 / curve.discount_factor(dates[i]);
            spot_up.steps[i].risky_forward += slope * h;
            spot_down.steps[i].risky_forward -= slope * h;
            if (spot_down.steps[i].risky_forward <= 0.0) {
                throw core::InvalidArgumentError("Spot bump exhausts prepaid equity");
            }
            later.steps[i].time -= bumps.time;
            earlier.steps[i].time += bumps.time;
            later.steps[i].risky_forward += slope * later_change;
            earlier.steps[i].risky_forward += slope * earlier_change;
        }
        later.set_variances();
        earlier.set_variances();

        const auto shift_vol = [&](core::Real shift) {
            auto grid = base;
            for (auto& step : grid.steps) {
                step.sigma += shift;
            }
            grid.set_variances();
            return grid;
        };
        const bool one_sided = std::ranges::any_of(base.steps, [&](const auto& step) {
            return step.sigma < bumps.volatility;
        });
        const auto vol_up = shift_vol(bumps.volatility);
        const auto vol_other = shift_vol((one_sided ? 2.0 : -1.0) * bumps.volatility);
        const auto rate_up = shift_funding(base, dates, bumps.rate);
        const auto rate_down = shift_funding(base, dates, -bumps.rate);

        GbmObservations observations{generator, dates.size(), reduction.antithetic};
        const auto beta = observations.fit(base, payment, reduction.control_pilot_samples);
        const auto value = [&](const GbmGrid& grid) {
            return observations.observe(grid, payment).adjusted(beta);
        };
        engines::MonteCarloStatistics price, delta, gamma, vega, theta, rho;
        for (core::Size i = 0; i < samples; ++i) {
            observations.draw();
            const auto p = value(base);
            const auto up = value(spot_up);
            const auto down = value(spot_down);
            const auto v1 = value(vol_up);
            const auto v2 = value(vol_other);
            price.add(p);
            delta.add((up - down) / (2.0 * h));
            gamma.add(((up - p) + (down - p)) / (h * h));
            const auto dv = one_sided ? 4.0 * (v1 - p) - (v2 - p) : v1 - v2;
            vega.add(dv / (2.0 * bumps.volatility));
            theta.add((value(later) - value(earlier)) / (2.0 * bumps.time));
            rho.add((value(rate_up) - value(rate_down)) / (2.0 * bumps.rate));
        }
        return {price.result(), sensitivity(delta), sensitivity(gamma), sensitivity(vega),
                sensitivity(theta), sensitivity(rho)};
    }
};

} // namespace detail

template <EquityVolatility Volatility, typename Option>
    requires detail::MonteCarloInputs<Option, Volatility>
[[nodiscard]]
inline MonteCarloGreeks monte_carlo_greeks(
    const Option& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const Volatility& volatility,
    math::RandomNumberGenerator& generator,
    core::Size samples,
    const Dividends& dividends = DividendYield{},
    engines::VarianceReduction reduction = {},
    MonteCarloBumps bumps = {}
) {
    reduction.validate();
    const auto& reference = market.reference_date();
    if (samples < 2 || option.expiry <= reference) {
        throw core::InvalidArgumentError("Greeks require at least two samples and a future expiry");
    }
    for (const auto bump : {bumps.relative_spot, bumps.volatility, bumps.time, bumps.rate}) {
        if (!core::is_finite(bump) || bump <= core::constants::machine_epsilon) {
            throw core::InvalidArgumentError("Invalid Monte Carlo Greek bump");
        }
    }
    auto basis = common::DayCountConvention::Actual365Fixed;
    if constexpr (!std::same_as<Volatility, common::FlatVolatility>) {
        basis = volatility.day_count();
    }
    const auto time = common::year_fraction(reference, option.expiry, basis);
    const auto& curve = market.discount_curve(discount_curve_id);
    const auto* yield = std::get_if<DividendYield>(&dividends);
    const auto yield_carry = yield
        ? yield->rate * common::year_fraction(reference, option.expiry, yield->day_count) : 0.0;
    const detail::GreekSimulation run{
        generator, samples, reduction, bumps, market, curve, option.underlying, dividends,
        time, curve.time(option.expiry), yield_carry
    };
    return detail::MonteCarloContract{
        market, discount_curve_id, volatility, dividends, run
    }.evaluate(option);
}

} // namespace nexusq::equity
