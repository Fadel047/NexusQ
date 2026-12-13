#pragma once

#include <cmath>

#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/analytic/vanilla.hpp>

namespace nexusq::equity::detail {

// Calls in units of the prepaid forward, including the known point C(0) = 1.
class BlackSmileCheck {
public:
    void add(core::Real moneyness, core::Real total_variance) {
        const auto width = moneyness - previous_strike_;
        if (!core::is_finite(moneyness) || width <= 0.0) {
            throw core::InvalidArgumentError("Unresolved or unordered forward strikes");
        }
        const auto call = engines::black76_price(
            {common::OptionType::Call, moneyness}, 1.0, std::sqrt(total_variance), 1.0, 1.0
        );
        const auto slope = (call - previous_call_) / width;
        const auto error = 32.0 * core::constants::machine_epsilon / width;
        if (!core::is_finite(slope) || slope > error || slope < -1.0 - error ||
            slope < previous_slope_ - previous_error_ - error) {
            throw core::InvalidArgumentError("Call prices violate vertical spread or butterfly bounds");
        }
        previous_strike_ = moneyness;
        previous_call_ = call;
        previous_slope_ = slope;
        previous_error_ = error;
    }

private:
    core::Real previous_strike_ = 0.0;
    core::Real previous_call_ = 1.0;
    core::Real previous_slope_ = -1.0;
    core::Real previous_error_ = 0.0;
};

} // namespace nexusq::equity::detail
