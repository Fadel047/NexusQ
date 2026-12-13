#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <functional>
#include <numeric>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/payoffs/payoff.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/monte_carlo/monte_carlo.hpp>
#include <quant/equity/instruments/asian_option.hpp>
#include <quant/equity/instruments/barrier_option.hpp>
#include <quant/equity/instruments/equity.hpp>
#include <quant/equity/instruments/european_option.hpp>
#include <quant/equity/instruments/lookback_option.hpp>
#include <quant/equity/models/gbm.hpp>
#include <quant/equity/pricers/black_scholes.hpp>
#include <quant/equity/pricers/forward.hpp>
#include <quant/math/random/antithetic_normal_sampler.hpp>
#include <quant/math/random/distributions/normal_distribution.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::equity {

namespace detail {

// Draw one shock vector per independent observation. Reuse it across bumps
// and negate the entire vector for the second member of an antithetic pair.
class GbmObservations {
public:
    GbmObservations(math::RandomNumberGenerator& generator, core::Size size, bool antithetic)
        : sampler_(generator), shocks_(size), path_(size), antithetic_(antithetic) {}

    void draw() {
        std::ranges::generate(shocks_, [&] { return sampler_.sample(); });
    }

    template <typename Payment>
    [[nodiscard]]
    engines::ControlledObservation observe(const GbmGrid& grid, const Payment& payment) {
        grid.generate(path_, [&](core::Size i) { return shocks_[i].first; });
        auto value = payment(path_);
        auto last = path_.back();
        if (antithetic_) {
            grid.generate(path_, [&](core::Size i) { return shocks_[i].second; });
            value = std::midpoint(value, payment(path_));
            last = std::midpoint(last, path_.back());
        }
        // No escrow remains at the last simulated date, even for early monitoring.
        return {grid.discount * value, grid.discount * (last - grid.steps.back().risky_forward)};
    }

    template <typename Payment>
    [[nodiscard]]
    core::Real fit(const GbmGrid& grid, const Payment& payment, core::Size pilot_samples) {
        if (pilot_samples == 0) {
            return 0.0;
        }
        return engines::fit_control_variate([&] {
            draw();
            return observe(grid, payment);
        }, pilot_samples);
    }

private:
    math::AntitheticNormalSampler sampler_;
    std::vector<math::AntitheticNormalPair> shocks_;
    std::vector<core::Real> path_;
    bool antithetic_;
};

[[nodiscard]]
inline core::Size validate_observations(
    const std::vector<core::Date>& dates,
    const core::Date& expiry,
    const Equity& stock,
    const common::MarketData& market,
    std::string_view discount_curve_id
) {
    if (expiry < market.reference_date()) {
        throw core::InvalidArgumentError("Observation pricing requires an unexpired option");
    }
    if (market.discount_curve_currency(discount_curve_id) != stock.currency) {
        throw core::InvalidArgumentError("Equity and funding currencies must match");
    }
    if (dates.empty() || dates.back() > expiry ||
        std::ranges::adjacent_find(dates, std::greater_equal<>{}) != dates.end()) {
        throw core::InvalidArgumentError(
            "Observation dates must be non-empty and strictly increasing through expiry"
        );
    }
    const auto first_future = std::ranges::upper_bound(dates, market.reference_date());
    return static_cast<core::Size>(first_future - dates.begin());
}

// Reuse the contractual dates unless a realised prefix or an extra terminal draw
// requires a different simulation grid.
[[nodiscard]]
inline const std::vector<core::Date>& simulation_dates(
    const std::vector<core::Date>& dates,
    core::Size known,
    bool needs_terminal,
    const core::Date& expiry,
    std::vector<core::Date>& buffer
) {
    const bool append = needs_terminal && dates.back() < expiry;
    if (known == 0 && !append) {
        return dates;
    }
    buffer.reserve(dates.size() - known + append);
    buffer.assign(dates.begin() + known, dates.end());
    if (append) {
        buffer.push_back(expiry);
    }
    return buffer;
}

[[nodiscard]]
inline core::Real observed_price(
    const Equity& stock,
    const core::Date& date,
    const common::MarketData& market
) {
    const bool use_spot = date == market.reference_date() && !market.has_fixing(stock.spot_id, date);
    const auto value = use_spot ? market.spot(stock.spot_id) : market.fixing(stock.spot_id, date);
    if (value <= 0.0) {
        throw core::InvalidArgumentError("Equity observations must be positive");
    }
    return value;
}

[[nodiscard]]
inline engines::MonteCarloResult known_payment(core::Real amount, core::Real discount) {
    const auto price = amount * discount;
    if (!core::is_finite(price)) {
        throw core::NumericalError("Non-finite discounted option payment");
    }
    return {price, 0.0, 0};
}

struct AsianAccumulator {
    AsianAverage average;
    core::Size count = 0;
    core::Real mean = 0.0;

    void add(core::Real price) {
        const auto value = average == AsianAverage::Geometric ? std::log(price) : price;
        mean += (value - mean) / static_cast<core::Real>(++count);
    }

    [[nodiscard]]
    core::Real value() const {
        return average == AsianAverage::Geometric ? std::exp(mean) : mean;
    }
};

struct LookbackAccumulator {
    bool maximum;
    core::Real extreme = maximum ? 0.0 : core::constants::infinity;

    void add(core::Real price) {
        extreme = maximum ? std::max(extreme, price) : std::min(extreme, price);
    }

    [[nodiscard]]
    core::Real value() const noexcept {
        return extreme;
    }
};

struct PriceSimulation {
    math::RandomNumberGenerator& generator;
    core::Size samples;
    engines::VarianceReduction reduction;

    [[nodiscard]]
    engines::MonteCarloResult known(core::Real amount, core::Real discount) const {
        return known_payment(amount, discount);
    }

    template <typename Payment>
    [[nodiscard]]
    engines::MonteCarloResult operator()(
        std::span<const core::Date> dates, const GbmGrid& grid, const Payment& payment
    ) const {
        if (!reduction.antithetic && !reduction.control_pilot_samples) {
            math::NormalDistribution normal{generator};
            std::vector<core::Real> path(dates.size());
            return engines::monte_carlo_price(payment, [&] {
                grid.generate(path, [&](core::Size) { return normal.sample(); });
                return std::span<const core::Real>{path};
            }, samples, grid.discount);
        }

        GbmObservations observations{generator, dates.size(), reduction.antithetic};
        const auto beta = observations.fit(grid, payment, reduction.control_pilot_samples);
        engines::MonteCarloStatistics statistics;
        for (core::Size i = 0; i < samples; ++i) {
            observations.draw();
            statistics.add(observations.observe(grid, payment).adjusted(beta));
        }
        return statistics.result();
    }
};

template <typename Option, typename Volatility>
concept MonteCarloInputs =
    (std::same_as<Option, EuropeanOption> && EquityVolatility<Volatility>) ||
    ((std::same_as<Option, AsianOption> || std::same_as<Option, LookbackOption> ||
      std::same_as<Option, BarrierOption>) && GbmVolatility<Volatility>);

// Prepare the contract once. Pricing and Greeks use exactly the same payment,
// historical observations and simulation dates.
template <EquityVolatility Volatility, typename Simulation>
struct MonteCarloContract {
    const common::MarketData& market;
    std::string_view discount_curve_id;
    const Volatility& volatility;
    const Dividends& dividends;
    const Simulation& run;

    [[nodiscard]]
    auto evaluate(const EuropeanOption& option) const {
        const auto [carry, vol, time] = black_scholes_inputs(
            option, market, discount_curve_id, volatility, dividends
        );
        if (!core::is_finite(vol.value) || vol.value < 0.0) {
            throw core::InvalidArgumentError("Invalid Monte Carlo volatility");
        }
        GbmGrid grid{{{carry.forward, 0.0, time, vol.value, 0.0, 0.0}}, carry.discount_factor};
        grid.set_variances();
        return run(std::span{&option.expiry, 1}, grid, [&](std::span<const core::Real> path) {
            return option.payoff(path.back());
        });
    }

    template <typename Option, typename Accumulator>
    [[nodiscard]]
    auto price_fixings(const Option& option, Accumulator history) const {
        const auto* fixed = std::get_if<common::VanillaPayoff>(&option.payoff);
        // A floating strike is a zero-strike option on the signed terminal spread.
        const auto payoff = fixed ? *fixed : common::VanillaPayoff{
            std::get<1>(option.payoff).type, 0.0
        };
        if (payoff.strike() < 0.0) {
            throw core::InvalidArgumentError("Equity option strike must be non-negative");
        }

        const auto& dates = option.fixing_dates;
        const auto known = validate_observations(
            dates, option.expiry, option.underlying, market, discount_curve_id
        );
        for (core::Size i = 0; i < known; ++i) {
            history.add(observed_price(option.underlying, dates[i], market));
        }
        const auto future_count = dates.size() - known;
        if (future_count == 0) {
            const auto realised = history.value();
            if (fixed) {
                const auto discount = market.discount_curve(discount_curve_id).discount_factor(option.expiry);
                return run.known(payoff(realised), discount);
            }
            if (option.expiry == market.reference_date()) {
                const auto terminal = observed_price(option.underlying, option.expiry, market);
                return run.known(payoff(terminal - realised), 1.0);
            }
            return evaluate(EuropeanOption{option.underlying, option.expiry, {payoff.type(), realised}});
        }

        std::vector<core::Date> buffer;
        const auto& future = simulation_dates(dates, known, !fixed, option.expiry, buffer);
        auto grid = gbm_grid(
            option.underlying, future, market, discount_curve_id, volatility, dividends
        );
        if (future.back() != option.expiry) {
            grid.discount = market.discount_curve(discount_curve_id).discount_factor(option.expiry);
        }
        const auto payment = [&](std::span<const core::Real> path) {
            auto accumulator = history;
            for (const auto price : path.first(future_count)) {
                accumulator.add(price);
            }
            const auto level = accumulator.value();
            return payoff(fixed ? level : path.back() - level);
        };
        return run(future, grid, payment);
    }

    [[nodiscard]]
    auto evaluate(const AsianOption& option) const {
        if (option.average != AsianAverage::Arithmetic && option.average != AsianAverage::Geometric) {
            throw core::InvalidArgumentError("Invalid Asian averaging method");
        }
        const auto method = option.fixing_dates.size() == 1 ? AsianAverage::Arithmetic : option.average;
        return price_fixings(option, AsianAccumulator{method});
    }

    [[nodiscard]]
    auto evaluate(const LookbackOption& option) const {
        const auto* fixed = std::get_if<common::VanillaPayoff>(&option.payoff);
        const bool maximum = fixed ? fixed->type() == common::OptionType::Call
            : std::get<FloatingLookbackPayoff>(option.payoff).type == common::OptionType::Put;
        return price_fixings(option, LookbackAccumulator{maximum});
    }

    [[nodiscard]]
    auto evaluate(const BarrierOption& option) const {
        if (option.payoff.strike() < 0.0 || !core::is_finite(option.barrier) ||
            option.barrier <= 0.0 || !core::is_finite(option.rebate) || option.rebate < 0.0) {
            throw core::InvalidArgumentError("Invalid barrier, rebate or equity strike");
        }
        using enum BarrierType;
        const auto type = option.type;
        if (type != UpAndIn && type != UpAndOut && type != DownAndIn && type != DownAndOut) {
            throw core::InvalidArgumentError("Invalid barrier type");
        }
        const bool up = type == UpAndIn || type == UpAndOut;
        const bool knock_in = type == UpAndIn || type == DownAndIn;
        const auto hit = [&](core::Real price) {
            return up ? price >= option.barrier : price <= option.barrier;
        };

        const auto& dates = option.monitoring_dates;
        const auto known = validate_observations(
            dates, option.expiry, option.underlying, market, discount_curve_id
        );
        const bool touched = std::any_of(dates.begin(), dates.begin() + known, [&](const auto& date) {
            return hit(observed_price(option.underlying, date, market));
        });
        if (touched || known == dates.size()) {
            if (touched != knock_in) {
                return run.known(
                    option.rebate, market.discount_curve(discount_curve_id).discount_factor(option.expiry)
                );
            }
            if (option.expiry == market.reference_date()) {
                const auto terminal = observed_price(option.underlying, option.expiry, market);
                return run.known(option.payoff(terminal), 1.0);
            }
            return evaluate(EuropeanOption{option.underlying, option.expiry, option.payoff});
        }

        const auto monitored = dates.size() - known;
        std::vector<core::Date> buffer;
        const auto& future = simulation_dates(dates, known, true, option.expiry, buffer);
        const auto grid = gbm_grid(
            option.underlying, future, market, discount_curve_id, volatility, dividends
        );
        const auto payment = [&](std::span<const core::Real> path) {
            const bool triggered = std::ranges::any_of(path.first(monitored), hit);
            return triggered == knock_in ? option.payoff(path.back()) : option.rebate;
        };
        return run(future, grid, payment);
    }
};

} // namespace detail

template <EquityVolatility Volatility, typename Option>
    requires detail::MonteCarloInputs<Option, Volatility>
[[nodiscard]]
inline engines::MonteCarloResult monte_carlo_price(
    const Option& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const Volatility& volatility,
    math::RandomNumberGenerator& generator,
    core::Size samples,
    const Dividends& dividends = DividendYield{},
    engines::VarianceReduction reduction = {}
) {
    reduction.validate();
    if (samples < 2) {
        throw core::InvalidArgumentError("Standard error requires at least two observations");
    }
    const detail::PriceSimulation run{generator, samples, reduction};
    return detail::MonteCarloContract{
        market, discount_curve_id, volatility, dividends, run
    }.evaluate(option);
}

} // namespace nexusq::equity
