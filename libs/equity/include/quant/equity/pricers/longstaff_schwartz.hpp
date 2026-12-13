#pragma once

#include <string_view>

#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/monte_carlo/longstaff_schwartz.hpp>
#include <quant/engines/monte_carlo/monte_carlo.hpp>
#include <quant/equity/pricers/early_exercise.hpp>
#include <quant/equity/pricers/forward.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::equity {

template <VanillaOption Option>
[[nodiscard]]
inline engines::MonteCarloResult longstaff_schwartz_price(
    const Option& option,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    common::FlatVolatility volatility,
    math::RandomNumberGenerator& generator,
    core::Size samples,
    core::Size training_samples,
    core::Size time_steps = 50,
    const Dividends& dividends = DividendYield{}
) {
    const auto grid = detail::exercise_grid(
        option, market, discount_curve_id, volatility, time_steps, dividends
    );
    return engines::longstaff_schwartz_price(grid, generator, samples, training_samples);
}

} // namespace nexusq::equity
