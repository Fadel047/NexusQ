#pragma once

#include <vector>

#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/types/date.hpp>
#include <quant/equity/instruments/equity.hpp>

namespace nexusq::equity {

struct AmericanOption {
    Equity underlying;
    core::Date expiry;
    common::VanillaPayoff payoff;
};

// Expiry is always exercisable. Only list earlier dates here.
struct BermudanOption {
    Equity underlying;
    core::Date expiry;
    common::VanillaPayoff payoff;
    std::vector<core::Date> exercise_dates;
};

} // namespace nexusq::equity
