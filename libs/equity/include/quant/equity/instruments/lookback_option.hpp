#pragma once

#include <variant>
#include <vector>

#include <quant/common/payoffs/payoff.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/types/date.hpp>
#include <quant/equity/instruments/equity.hpp>

namespace nexusq::equity {

// The strike is the observed minimum for a call or maximum for a put.
struct FloatingLookbackPayoff {
    common::OptionType type;
};

// A fixed-strike call pays on the observed maximum, a put on the minimum.
struct LookbackOption {
    Equity underlying;
    core::Date expiry;
    std::variant<common::VanillaPayoff, FloatingLookbackPayoff> payoff;
    std::vector<core::Date> fixing_dates;
};

} // namespace nexusq::equity
