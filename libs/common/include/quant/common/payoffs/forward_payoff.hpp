#pragma once

#include <quant/common/payoffs/payoff.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::common {

class ForwardPayoff {
public:
    explicit ForwardPayoff(core::Real strike)
        : strike_(strike) {
        detail::validate_strike(strike_);
    }

    [[nodiscard]]
    core::Real strike() const noexcept {
        return strike_;
    }

    // Per-unit payoff of a long forward at maturity.
    [[nodiscard]]
    core::Real operator()(core::Real underlying) const {
        detail::validate_underlying(underlying);

        return detail::checked_payoff(underlying - strike_);
    }

private:
    core::Real strike_;
};

} // namespace nexusq::common
