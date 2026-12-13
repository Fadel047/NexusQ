#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <quant/common/day_count/day_count.hpp>
#include <quant/common/marketdata/market_data.hpp>
#include <quant/common/marketdata/strike.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/equity/instruments/equity.hpp>
#include <quant/equity/models/detail/black_smile.hpp>
#include <quant/equity/pricers/forward.hpp>
#include <quant/math/interpolation/interpolation_policy.hpp>
#include <quant/math/interpolation/linear_interpolation.hpp>

namespace nexusq::equity {

struct DupireSlice {
    core::Date expiry;
    core::Real duration;
    core::Real forward;
    core::Real discount;
    math::LinearInterpolation variance;

    [[nodiscard]]
    core::Real local_volatility(core::Real log_forward_moneyness) const {
        return std::sqrt(variance(log_forward_moneyness));
    }
};

// Piecewise constant in time, piecewise linear in local variance versus log(K/F).
class DupireLocalVolatility {
public:
    DupireLocalVolatility(
        const Equity& stock,
        const common::MarketData& market,
        std::string_view discount_curve_id,
        const common::VolatilitySurface& implied,
        const std::vector<core::Date>& expiries,
        const std::vector<core::Real>& log_strikes,
        const DividendYield& yield = {},
        math::ExtrapolationPolicy wings = math::ExtrapolationPolicy::None
    ) : stock_(stock), reference_date_(market.reference_date()) {
        const auto& today = market.reference_date();
        if (implied.type() != common::VolatilityType::Lognormal ||
            implied.reference_date() != today || expiries.empty() || log_strikes.size() < 4 ||
            (wings != math::ExtrapolationPolicy::None && wings != math::ExtrapolationPolicy::Flat)) {
            throw core::InvalidArgumentError("Invalid Dupire surface, grid or wing policy");
        }
        const auto n = log_strikes.size();
        for (core::Size j = 0; j < n; ++j) {
            if (!core::is_finite(log_strikes[j]) || (j && log_strikes[j] <= log_strikes[j - 1])) {
                throw core::InvalidArgumentError("Dupire log-forward strikes must increase strictly");
            }
        }

        std::vector<core::Real> previous(n, 0.0), current(n), midpoint(n);
        core::Real start = 0.0;
        slices_.reserve(expiries.size());
        for (const auto& date : expiries) {
            const auto end = common::year_fraction(today, date, implied.day_count());
            if (end <= start) {
                throw core::InvalidArgumentError("Dupire expiries must increase strictly after valuation");
            }
            const auto carry = detail::forward_inputs(stock, date, market, discount_curve_id, yield);
            detail::BlackSmileCheck smile;
            for (core::Size j = 0; j < n; ++j) {
                const auto sigma = implied.volatility(
                    date, log_strikes[j], common::StrikeType::LogForwardMoneyness,
                    {carry.spot, carry.forward}
                );
                current[j] = sigma * sigma * end;
                if (!core::is_finite(current[j]) || current[j] < previous[j]) {
                    throw core::InvalidArgumentError("Dupire total variance must be finite and non-decreasing");
                }
                smile.add(std::exp(log_strikes[j]), current[j]);
                midpoint[j] = std::midpoint(previous[j], current[j]);
            }

            std::vector<core::Real> local(n - 2);
            for (core::Size j = 1; j + 1 < n; ++j) {
                const auto k = log_strikes[j];
                const auto left = k - log_strikes[j - 1];
                const auto right = log_strikes[j + 1] - k;
                const auto w = midpoint[j];
                const auto backward = (w - midpoint[j - 1]) / left;
                const auto forward = (midpoint[j + 1] - w) / right;
                const auto wk = (right * backward + left * forward) / (left + right);
                const auto wkk = 2.0 * (forward - backward) / (left + right);
                if (w == 0.0) {
                    if (midpoint[j - 1] != 0.0 || midpoint[j + 1] != 0.0) {
                        throw core::InvalidArgumentError("Singular Dupire smile at zero total variance");
                    }
                    local[j - 1] = 0.0;
                    continue;
                }
                const auto a = 1.0 - 0.5 * k * wk / w;
                const auto density = a * a - 0.25 * wk * wk * (1.0 / w + 0.25) + 0.5 * wkk;
                if (!core::is_finite(density) || density <= 0.0) {
                    throw core::InvalidArgumentError("Non-positive Dupire density factor");
                }
                local[j - 1] = (current[j] - previous[j]) / (end - start) / density;
            }
            // The two outside quotes supply the stencil, not local volatility nodes.
            slices_.push_back({date, end - start, carry.forward, carry.discount_factor,
                math::LinearInterpolation{
                    {log_strikes.begin() + 1, log_strikes.end() - 1}, std::move(local), wings
                }});
            previous.swap(current);
            start = end;
        }
    }

    [[nodiscard]]
    const Equity& underlying() const noexcept {
        return stock_;
    }

    [[nodiscard]]
    const core::Date& reference_date() const noexcept {
        return reference_date_;
    }

    [[nodiscard]]
    std::span<const DupireSlice> slices() const noexcept {
        return slices_;
    }

    [[nodiscard]]
    std::span<const DupireSlice> through(const core::Date& expiry) const {
        const auto it = std::ranges::lower_bound(slices_, expiry, {}, &DupireSlice::expiry);
        if (it == slices_.end() || it->expiry != expiry) {
            throw core::InvalidArgumentError("Expiry is missing from the Dupire grid");
        }
        return {slices_.begin(), it + 1};
    }

private:
    Equity stock_;
    core::Date reference_date_;
    std::vector<DupireSlice> slices_;
};

} // namespace nexusq::equity
