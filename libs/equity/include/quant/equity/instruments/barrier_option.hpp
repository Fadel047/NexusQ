#pragma once

#include <vector>

#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/equity/instruments/equity.hpp>

namespace nexusq::equity {

enum class BarrierType {
    UpAndIn,
    UpAndOut,
    DownAndIn,
    DownAndOut
};

// Touching the level on a monitoring date counts as a hit.
// The inactive leg pays the cash rebate per share at expiry.
struct BarrierOption {
    Equity underlying;
    core::Date expiry;
    common::VanillaPayoff payoff;
    std::vector<core::Date> monitoring_dates;
    BarrierType type;
    core::Real barrier;
    core::Real rebate = 0.0;
};

} // namespace nexusq::equity
