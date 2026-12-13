#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <functional>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

#include <quant/common/payoffs/digital_payoff.hpp>
#include <quant/common/payoffs/payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/monte_carlo/monte_carlo.hpp>
#include <quant/equity/instruments/barrier_option.hpp>
#include <quant/equity/instruments/european_option.hpp>
#include <quant/equity/models/lsv.hpp>
#include <quant/equity/models/lsv_dynamics.hpp>
#include <quant/equity/pricers/detail/barrier_condition.hpp>
#include <quant/math/random/distributions/normal_distribution.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::equity {

namespace detail {

template <typename Option>
inline void validate_lsv_option(const Option& option, const LsvModel& model) {
    if (option.underlying.spot_id != model.underlying().spot_id ||
        option.underlying.currency != model.underlying().currency || option.payoff.strike() < 0.0) {
        throw core::InvalidArgumentError("Incompatible option for LSV pricing");
    }
}

inline void advance_lsv_slice(
    LsvState& state, const LsvSlice& slice, math::NormalDistribution& normal
) {
    for (core::Size j = 0; j < slice.steps.size(); ++j) {
        const auto factor = slice.leverage(j, state.x);
        slice.evolution.advance(state, slice.steps[j].rates, factor, slice.evolution.draw(normal));
    }
}

[[nodiscard]]
inline core::Real lsv_spot(const LsvState& state, const LsvSlice& slice) {
    const auto price = slice.local.forward * std::exp(state.x);
    if (!core::is_finite(price) || price <= 0.0) {
        throw core::NumericalError("Invalid simulated LSV stock price");
    }
    return price;
}

} // namespace detail

template <typename Option>
    requires (std::same_as<Option, EuropeanOption> || std::same_as<Option, BarrierOption> ||
              std::same_as<Option, EuropeanDigital<common::CashOrNothingPayoff>> ||
              std::same_as<Option, EuropeanDigital<common::AssetOrNothingPayoff>>)
[[nodiscard]]
inline engines::MonteCarloResult lsv_monte_carlo_price(
    const Option& option,
    const LsvModel& model,
    math::RandomNumberGenerator& generator,
    core::Size samples
) {
    detail::validate_lsv_option(option, model);
    const auto slices = model.through(option.expiry);
    std::vector<bool> monitored;
    detail::BarrierCondition barrier{};
    if constexpr (std::same_as<Option, BarrierOption>) {
        barrier = detail::barrier_condition(option);
        const auto& dates = option.monitoring_dates;
        if (dates.empty() || std::ranges::adjacent_find(dates, std::greater_equal<>{}) != dates.end()) {
            throw core::InvalidArgumentError("Invalid LSV observation dates");
        }
        monitored.resize(slices.size());
        core::Size next = 0;
        for (core::Size i = 0; i < slices.size() && next < dates.size(); ++i) {
            if (dates[next] == slices[i].local.expiry) {
                monitored[i] = true;
                ++next;
            }
        }
        if (next != dates.size()) {
            throw core::InvalidArgumentError("LSV monitoring requires future slice dates through expiry");
        }
    }

    struct Observation {
        core::Real terminal;
        core::Real discount;
        bool hit;
    };
    math::NormalDistribution normal{generator};
    const auto sample = [&] {
        detail::LsvState state{model.dynamics()};
        bool hit = false;
        core::Real price = 0.0;
        for (core::Size i = 0; i < slices.size(); ++i) {
            const auto& slice = slices[i];
            detail::advance_lsv_slice(state, slice, normal);
            if (i + 1 != slices.size() && (monitored.empty() || !monitored[i])) {
                continue;
            }
            price = detail::lsv_spot(state, slice);
            if constexpr (std::same_as<Option, BarrierOption>) {
                hit = hit || (monitored[i] && barrier(price));
            }
        }
        return Observation{price, state.discount, hit};
    };
    const auto payment = [&](const Observation& path) {
        if constexpr (std::same_as<Option, BarrierOption>) {
            if (path.hit != barrier.knock_in) {
                return path.discount * option.rebate;
            }
        }
        return path.discount * option.payoff(path.terminal);
    };
    return engines::monte_carlo_price(payment, sample, samples, slices.back().local.discount);
}

struct LsvRepricingQuote {
    EuropeanOption option;
    core::Real target_price;
};

struct LsvRepricingResult {
    core::Date expiry;
    core::Real strike;
    common::OptionType type;
    core::Real target_price;
    engines::MonteCarloResult estimate;

    [[nodiscard]]
    core::Real error() const noexcept { return estimate.price - target_price; }

    [[nodiscard]]
    std::optional<core::Real> standardized_error() const noexcept {
        if (estimate.standard_error == 0.0) {
            return std::nullopt;
        }
        return error() / estimate.standard_error;
    }
};

// Quotes are discounted premiums per share. Reuse one path across all expiries
// and strikes, preserving input order and reporting conditional pricing errors.
[[nodiscard]]
inline std::vector<LsvRepricingResult> lsv_repricing(
    const LsvModel& model, std::span<const LsvRepricingQuote> quotes,
    math::RandomNumberGenerator& generator, core::Size samples
) {
    if (quotes.empty() || samples < 2) {
        throw core::InvalidArgumentError("LSV repricing requires quotes and at least two paths");
    }
    std::vector<core::Size> order(quotes.size());
    std::iota(order.begin(), order.end(), core::Size{0});
    std::ranges::sort(order, {}, [&](core::Size i) { return quotes[i].option.expiry; });
    const auto slices = model.through(quotes[order.back()].option.expiry);
    for (const auto& [option, target] : quotes) {
        detail::validate_lsv_option(option, model);
        static_cast<void>(model.through(option.expiry));
        if (!core::is_finite(target) || target < 0.0) {
            throw core::InvalidArgumentError("Invalid LSV target premium");
        }
    }
    std::vector<engines::MonteCarloStatistics> statistics(quotes.size());
    math::NormalDistribution normal{generator};
    for (core::Size path = 0; path < samples; ++path) {
        detail::LsvState state{model.dynamics()};
        core::Size next = 0;
        for (const auto& slice : slices) {
            detail::advance_lsv_slice(state, slice, normal);
            if (quotes[order[next]].option.expiry != slice.local.expiry) {
                continue;
            }
            const auto spot = detail::lsv_spot(state, slice);
            const auto discount = slice.local.discount * state.discount;
            do {
                const auto i = order[next++];
                statistics[i].add(discount * quotes[i].option.payoff(spot));
            } while (next < order.size() && quotes[order[next]].option.expiry == slice.local.expiry);
        }
    }
    std::vector<LsvRepricingResult> results;
    results.reserve(quotes.size());
    for (core::Size i = 0; i < quotes.size(); ++i) {
        const auto& [option, target] = quotes[i];
        results.push_back({option.expiry, option.payoff.strike(), option.payoff.type(),
                           target, statistics[i].result()});
    }
    return results;
}

} // namespace nexusq::equity
