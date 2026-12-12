#pragma once

#include <quant/common/payoffs/payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::common {

class CashOrNothingPayoff {
public:
    CashOrNothingPayoff(
        OptionType type,
        core::Real strike,
        core::Real cash_amount = 1.0
    )
        : type_(type),
          strike_(strike),
          cash_amount_(cash_amount) {
        detail::validate_option_type(type_);
        detail::validate_strike(strike_);

        if (!core::is_finite(cash_amount_) || cash_amount_ < 0.0) {
            throw core::InvalidArgumentError(
                "Digital cash amount must be finite and non-negative"
            );
        }
    }

    [[nodiscard]]
    OptionType type() const noexcept {
        return type_;
    }

    [[nodiscard]]
    core::Real strike() const noexcept {
        return strike_;
    }

    [[nodiscard]]
    core::Real cash_amount() const noexcept {
        return cash_amount_;
    }

    [[nodiscard]]
    core::Real operator()(core::Real underlying) const {
        detail::validate_underlying(underlying);

        return detail::is_in_the_money(type_, underlying, strike_)
            ? cash_amount_
            : 0.0;
    }

private:
    OptionType type_;
    core::Real strike_;
    core::Real cash_amount_;
};

class AssetOrNothingPayoff {
public:
    AssetOrNothingPayoff(OptionType type, core::Real strike)
        : type_(type),
          strike_(strike) {
        detail::validate_option_type(type_);
        detail::validate_strike(strike_);
    }

    [[nodiscard]]
    OptionType type() const noexcept {
        return type_;
    }

    [[nodiscard]]
    core::Real strike() const noexcept {
        return strike_;
    }

    [[nodiscard]]
    core::Real operator()(core::Real underlying) const {
        detail::validate_underlying(underlying);

        return detail::is_in_the_money(type_, underlying, strike_)
            ? underlying
            : 0.0;
    }

private:
    OptionType type_;
    core::Real strike_;
};

} // namespace nexusq::common
