#pragma once

#include <quant/common/payoffs/payoff.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::common {

class VanillaPayoff {
public:
    VanillaPayoff(OptionType type, core::Real strike)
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

        if (!detail::is_in_the_money(type_, underlying, strike_)) {
            return 0.0;
        }

        return detail::checked_payoff(
            type_ == OptionType::Call
                ? underlying - strike_
                : strike_ - underlying
        );
    }

private:
    OptionType type_;
    core::Real strike_;
};

} // namespace nexusq::common
