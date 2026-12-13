#pragma once

#include <algorithm>
#include <functional>
#include <utility>
#include <vector>

#include <quant/common/marketdata/strike.hpp>
#include <quant/common/payoffs/payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/currency.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::common {

// Observed premiums per unit, indexed by expiry row and strike coordinate column.
class OptionPriceGrid {
public:
    OptionPriceGrid(
        core::Date reference_date,
        core::Currency currency,
        OptionType type,
        std::vector<core::Date> expiries,
        std::vector<core::Real> strikes,
        std::vector<std::vector<core::Real>> prices,
        StrikeType strike_type = StrikeType::Absolute
    )
        : reference_date_(reference_date),
          currency_(currency),
          type_(type),
          strike_type_(strike_type),
          expiries_(std::move(expiries)),
          strikes_(std::move(strikes)),
          prices_(std::move(prices)) {
        static_cast<void>(core::currency_code(currency_));
        detail::validate_option_type(type_);

        if (expiries_.empty() || expiries_.front() <= reference_date_ ||
            std::ranges::adjacent_find(
                expiries_, std::greater_equal<>{}
            ) != expiries_.end()) {
            throw core::InvalidArgumentError(
                "Option expiries must increase strictly after the reference date"
            );
        }
        if (strikes_.empty()) {
            throw core::InvalidArgumentError("Expected at least one strike");
        }
        const auto convention = detail::strike_convention(strike_type_);
        for (core::Size i = 0; i < strikes_.size(); ++i) {
            detail::validate_strike_coordinate(strikes_[i], convention);
            if (i > 0 && strikes_[i] <= strikes_[i - 1]) {
                throw core::InvalidArgumentError("Strikes must be strictly increasing");
            }
        }

        if (prices_.size() != expiries_.size()) {
            throw core::InvalidArgumentError("Expected one price row per expiry");
        }
        for (const auto& row : prices_) {
            if (row.size() != strikes_.size()) {
                throw core::InvalidArgumentError("Expected one price per strike");
            }
            if (!std::ranges::all_of(row, [](core::Real value) {
                return core::is_finite(value) && value >= 0.0;
            })) {
                throw core::InvalidArgumentError("Prices must be finite and non-negative");
            }
        }
    }

    [[nodiscard]]
    const core::Date& reference_date() const noexcept {
        return reference_date_;
    }

    [[nodiscard]]
    core::Currency currency() const noexcept {
        return currency_;
    }

    [[nodiscard]]
    OptionType type() const noexcept {
        return type_;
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
        return strikes_;
    }

    [[nodiscard]]
    core::Real price(const core::Date& expiry, core::Real strike) const {
        detail::validate_strike_coordinate(strike, detail::strike_convention(strike_type_));
        return lookup(expiry, strike, 0.0);
    }

    [[nodiscard]]
    core::Real price(
        const core::Date& expiry,
        core::Real strike,
        StrikeType from,
        const StrikeContext& context = {}
    ) const {
        if (from == strike_type_) {
            return price(expiry, strike);
        }
        const auto value = convert_strike(strike, from, strike_type_, context);
        return lookup(expiry, value, detail::strike_roundoff(value, strike_type_));
    }

private:
    [[nodiscard]]
    core::Real lookup(const core::Date& expiry, core::Real strike, core::Real tolerance) const {
        const auto row = std::ranges::lower_bound(expiries_, expiry);
        if (row == expiries_.end() || *row != expiry) {
            throw core::InvalidArgumentError("Missing option expiry");
        }
        const auto column = std::ranges::lower_bound(strikes_, strike - tolerance);
        if (column == strikes_.end() || *column > strike + tolerance) {
            throw core::InvalidArgumentError("Missing option strike");
        }
        if (column + 1 != strikes_.end() && column[1] <= strike + tolerance) {
            throw core::InvalidArgumentError("Ambiguous converted option strike");
        }
        return prices_[row - expiries_.begin()][column - strikes_.begin()];
    }

    core::Date reference_date_;
    core::Currency currency_;
    OptionType type_;
    StrikeType strike_type_;
    std::vector<core::Date> expiries_;
    std::vector<core::Real> strikes_;
    std::vector<std::vector<core::Real>> prices_;
};

} // namespace nexusq::common
