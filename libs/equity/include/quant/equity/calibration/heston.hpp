#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <quant/common/calibration/result.hpp>
#include <quant/common/day_count/day_count.hpp>
#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/marketdata/option_price_grid.hpp>
#include <quant/common/marketdata/strike.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/analytic/implied_volatility.hpp>
#include <quant/equity/instruments/equity.hpp>
#include <quant/equity/models/detail/black_smile.hpp>
#include <quant/equity/models/heston.hpp>
#include <quant/equity/pricers/forward.hpp>
#include <quant/equity/pricers/heston.hpp>
#include <quant/math/solvers/levenberg_marquardt.hpp>

namespace nexusq::equity {

namespace detail {

struct HestonQuote {
    common::VanillaPayoff payoff;
    core::Real implied;
};

struct HestonExpiry {
    ForwardInputs carry;
    core::Real model_time;
    core::Real quote_time;
    std::vector<HestonQuote> quotes;
};

[[nodiscard]]
inline HestonModel decode_heston(const math::Vector& x) {
    const auto values = x.head(4).array().exp().eval();
    const auto rho = std::tanh(x[4]);
    if (!values.allFinite() || values.minCoeff() == 0.0 || std::abs(rho) >= 1.0) {
        throw core::NumericalError("Heston trial outside the parameter domain");
    }
    return {values[0], values[1], values[2], values[3], rho};
}

} // namespace detail

// Equal-weight residuals in annualized Black implied volatility, expiry-major.
template <typename Quotes>
    requires (std::same_as<Quotes, common::VolatilitySurface> ||
              std::same_as<Quotes, common::OptionPriceGrid>)
[[nodiscard]]
inline common::CalibrationResult<HestonModel> calibrate_heston(
    const Equity& stock,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const Quotes& quotes,
    const HestonModel& initial,
    const Dividends& dividends = DividendYield{},
    math::LeastSquaresSettings settings = {}
) {
    initial.validate();
    const auto [v0, kappa, theta, xi, rho] = initial;
    if (v0 == 0.0 || kappa == 0.0 || theta == 0.0 || xi == 0.0 || std::abs(rho) == 1.0) {
        throw core::InvalidArgumentError("Heston calibration needs an interior starting point");
    }
    if (quotes.reference_date() != market.reference_date() ||
        quotes.expiries().size() * quotes.strikes().size() < 5) {
        throw core::InvalidArgumentError("Heston requires five or more quotes on the valuation date");
    }
    constexpr bool surface = std::same_as<Quotes, common::VolatilitySurface>;
    constexpr auto basis = common::DayCountConvention::Actual365Fixed;
    auto quote_basis = basis;
    if constexpr (surface) {
        if (quotes.type() != common::VolatilityType::Lognormal) {
            throw core::InvalidArgumentError("Heston calibration requires Black volatilities");
        }
        quote_basis = quotes.day_count();
    } else if (quotes.currency() != stock.currency) {
        throw core::InvalidArgumentError("Heston premium currency mismatch");
    }

    std::vector<detail::HestonExpiry> rows;
    rows.reserve(quotes.expiries().size());
    for (const auto& expiry : quotes.expiries()) {
        const auto carry = detail::forward_inputs(stock, expiry, market, discount_curve_id, dividends);
        const auto t = common::year_fraction(market.reference_date(), expiry, basis);
        const auto time = common::year_fraction(market.reference_date(), expiry, quote_basis);
        detail::HestonExpiry row{carry, t, time, {}};
        detail::BlackSmileCheck smile;
        row.quotes.reserve(quotes.strikes().size());
        for (const auto coordinate : quotes.strikes()) {
            const auto strike = common::convert_strike(
                coordinate, quotes.strike_type(), common::StrikeType::Absolute,
                {carry.spot, carry.forward}
            );
            if (strike <= 0.0) {
                throw core::InvalidArgumentError("Heston calibration requires positive strikes");
            }
            core::Real implied;
            if constexpr (surface) {
                implied = quotes.volatility(expiry, coordinate);
            } else {
                const common::VanillaPayoff payoff{quotes.type(), strike};
                const auto price = quotes.price(expiry, coordinate);
                const auto intrinsic = carry.discount_factor * payoff(carry.forward);
                if (price - intrinsic <= 8.0 * core::constants::machine_epsilon * price) {
                    throw core::InvalidArgumentError("Unresolved Heston quote time value at strike " +
                                                     std::to_string(strike));
                }
                implied = engines::implied_volatility(
                    payoff, carry.forward, price,
                    common::VolatilityType::Lognormal, time, carry.discount_factor
                );
            }
            if (implied <= 0.0) {
                throw core::InvalidArgumentError("Heston calibration requires positive time value");
            }
            const auto variance = implied * implied * time;
            smile.add(strike / carry.forward, variance);
            if (!rows.empty()) {
                const auto& last = rows.back();
                const auto& prior = last.quotes[row.quotes.size()];
                const auto previous = prior.implied * prior.implied * last.quote_time;
                const auto ratio = prior.payoff.strike() / last.carry.forward;
                if (std::abs((strike / carry.forward) / ratio - 1.0) <= 8.0 * core::constants::machine_epsilon &&
                    previous - variance > 64.0 * core::constants::machine_epsilon * previous) {
                    throw core::InvalidArgumentError("Heston quotes violate forward calendar bounds");
                }
            }
            // Out-of-the-money prices avoid cancellation when inverting deep ITM quotes.
            const auto side = strike < carry.forward ? common::OptionType::Put : common::OptionType::Call;
            row.quotes.push_back({{side, strike}, implied});
        }
        rows.push_back(std::move(row));
    }

    const auto residual = [&](const math::Vector& x) {
        const auto model = detail::decode_heston(x);
        math::Vector errors(rows.size() * quotes.strikes().size());
        core::Index i = 0;
        for (const auto& row : rows) {
            const auto& [carry, time, quote_time, nodes] = row;
            const detail::HestonInputs inputs{carry, time, model.expected_integrated_variance(time)};
            for (const auto& node : nodes) {
                const auto price = detail::heston_vanilla_price(node.payoff, inputs, model);
                const auto cap = carry.discount_factor * std::min(carry.forward, node.payoff.strike());
                if (price <= 0.0 || price >= cap) {
                    throw core::NumericalError("Unresolved Heston trial time value at quote " +
                                               std::to_string(i));
                }
                errors[i++] = engines::implied_volatility(
                    node.payoff, carry.forward, price, common::VolatilityType::Lognormal,
                    quote_time, carry.discount_factor
                ) - node.implied;
            }
        }
        return errors;
    };

    math::Vector x(5);
    x << std::log(v0), std::log(kappa), std::log(theta), std::log(xi), std::atanh(rho);
    auto fit = math::levenberg_marquardt(residual, std::move(x), settings);
    return {detail::decode_heston(fit.parameters), std::move(fit.residuals),
            fit.iterations, fit.scaled_pivot_ratio};
}

} // namespace nexusq::equity
