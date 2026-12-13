#pragma once

#include <cmath>
#include <concepts>
#include <string_view>
#include <variant>

#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/marketdata/strike.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/analytic/greeks.hpp>
#include <quant/engines/analytic/vanilla.hpp>
#include <quant/equity/instruments/european_option.hpp>
#include <quant/equity/pricers/black_scholes.hpp>
#include <quant/equity/pricers/forward.hpp>

namespace nexusq::equity {

enum class SmileDynamics {
    StickyStrike,
    StickySpotMoneyness,
    StickyForwardMoneyness
};

struct BlackScholesGreeks {
    core::Real price;
    core::Real spot_delta;
    core::Real spot_gamma;
    core::Real vega;
    core::Real theta;
    core::Real rho;
};

template <EquityVolatility Volatility>
[[nodiscard]]
inline BlackScholesGreeks black_scholes_greeks(
    const EuropeanOption& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const Volatility& volatility,
    const Dividends& dividends = DividendYield{},
    SmileDynamics dynamics = SmileDynamics::StickyStrike,
    core::Real relative_bump = 1e-4
) {
    if (dynamics != SmileDynamics::StickyStrike &&
        dynamics != SmileDynamics::StickySpotMoneyness &&
        dynamics != SmileDynamics::StickyForwardMoneyness) {
        throw core::InvalidArgumentError("Invalid equity smile dynamics");
    }
    const auto [carry, vol, time] = detail::black_scholes_inputs(
        option, market, discount_curve_id, volatility, dividends
    );
    const auto f = carry.forward;
    const auto discount = carry.discount_factor;
    const auto g = engines::european_vanilla_greeks(option.payoff, f, vol, time, discount);
    const bool cash = std::holds_alternative<CashDividends>(dividends);
    const auto slope = cash ? 1.0 / discount : f / carry.spot;
    auto delta = g.forward_delta * slope;
    auto gamma = g.forward_gamma * slope * slope;

    if constexpr (std::same_as<Volatility, common::VolatilitySurface>) {
        if (dynamics != SmileDynamics::StickyStrike && option.payoff.strike() > 0.0) {
            const auto h = carry.spot * relative_bump;
            if (!core::is_finite(h) || carry.spot + h <= carry.spot || f <= h * slope) {
                throw core::InvalidArgumentError("Invalid spot bump for equity smile");
            }
            const auto reprice = [&](core::Real shift) {
                const auto bumped_forward = f + slope * shift;
                // Map the bumped moneyness back to an absolute strike on the original smile.
                const auto ratio = dynamics == SmileDynamics::StickySpotMoneyness
                    ? carry.spot / (carry.spot + shift)
                    : f / bumped_forward;
                const auto sigma = volatility.volatility(
                    option.expiry, option.payoff.strike() * ratio,
                    common::StrikeType::Absolute, {carry.spot, f}
                );
                return engines::black76_price(option.payoff, bumped_forward, sigma, time, discount);
            };
            const auto up = reprice(h);
            const auto down = reprice(-h);
            delta = (up - down) / (2.0 * h);
            gamma = ((up - g.price) + (down - g.price)) / (h * h);
        }
    }

    // Freeze the expiry carry for theta. For rho shift the entire funding curve,
    // including discount factors at the individual dividend payment dates.
    const auto roll = cash ? std::log(discount) * carry.spot / discount
                           : -std::log(f / carry.spot) * f;
    const auto theta = g.theta + g.forward_delta * roll / time;
    const auto rho = carry.funding_time * (g.forward_delta * f - g.price)
                   + g.forward_delta * carry.dividend_duration_pv / discount;
    if (!core::is_finite(delta) || !core::is_finite(gamma) ||
        !core::is_finite(theta) || !core::is_finite(rho)) {
        throw core::NumericalError("Non-finite Black-Scholes sensitivity");
    }
    return {g.price, delta, gamma, g.vega, theta, rho};
}

} // namespace nexusq::equity
