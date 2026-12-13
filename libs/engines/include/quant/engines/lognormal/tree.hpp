#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/lognormal/exercise_grid.hpp>

namespace nexusq::engines {

namespace detail {

template <bool Trinomial>
[[nodiscard]]
inline core::Real tree_price(const LognormalExerciseGrid& grid) {
    grid.validate();
    if (grid.total_deviation == 0.0) {
        return grid.deterministic_price();
    }

    const auto steps = grid.exercise.size() - 1;
    // A trinomial transition combines two binomial half steps without interim exercise.
    constexpr core::Size moves = Trinomial ? 2 : 1;
    const auto width = moves * steps;
    const auto h = grid.total_deviation / std::sqrt(static_cast<core::Real>(width));
    const auto up = 1.0 / (1.0 + relative_price(h));
    const auto down = 1.0 - up;
    const auto spacing = moves * h;
    std::vector<core::Real> prices(2 * steps + 1);
    for (core::Size j = 0; j < prices.size(); ++j) {
        prices[j] = relative_price((static_cast<core::Real>(j) - steps) * spacing);
    }

    std::vector<core::Real> values(width + 1);
    constexpr core::Size stride = Trinomial ? 1 : 2;
    const auto& terminal = *grid.exercise.back();
    for (core::Size j = 0; j <= width; ++j) {
        values[j] = terminal(prices[stride * j]);
    }
    for (core::Size i = steps; i-- > 0;) {
        const auto& payoff = grid.exercise[i];
        for (core::Size j = 0; j <= moves * i; ++j) {
            if constexpr (Trinomial) {
                values[j] = down * down * values[j] + 2.0 * down * up * values[j + 1]
                          + up * up * values[j + 2];
            } else {
                values[j] = down * values[j] + up * values[j + 1];
            }
            if (payoff) {
                values[j] = std::max(values[j], (*payoff)(prices[steps - i + stride * j]));
            }
        }
    }
    if (!core::is_finite(values.front())) {
        throw core::NumericalError("Non-finite tree price");
    }
    return values.front();
}

} // namespace detail

[[nodiscard]]
inline core::Real binomial_price(const LognormalExerciseGrid& grid) {
    return detail::tree_price<false>(grid);
}

[[nodiscard]]
inline core::Real trinomial_price(const LognormalExerciseGrid& grid) {
    return detail::tree_price<true>(grid);
}

} // namespace nexusq::engines
