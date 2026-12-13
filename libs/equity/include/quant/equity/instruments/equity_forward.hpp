#pragma once

#include <quant/common/payoffs/forward_payoff.hpp>
#include <quant/core/types/date.hpp>
#include <quant/equity/instruments/equity.hpp>

namespace nexusq::equity {

// Long one share for the delivery price specified in the payoff.
struct EquityForward {
    Equity underlying;
    core::Date maturity;
    common::ForwardPayoff payoff;
};

} // namespace nexusq::equity
