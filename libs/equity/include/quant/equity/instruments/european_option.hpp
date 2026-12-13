#pragma once

#include <concepts>

#include <quant/common/payoffs/digital_payoff.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/types/date.hpp>
#include <quant/equity/instruments/equity.hpp>

namespace nexusq::equity {

// One share, absolute strike, exercise and payment at expiry.
struct EuropeanOption {
    Equity underlying;
    core::Date expiry;
    common::VanillaPayoff payoff;
};

template <typename Payoff>
    requires (std::same_as<Payoff, common::CashOrNothingPayoff> ||
              std::same_as<Payoff, common::AssetOrNothingPayoff>)
struct EuropeanDigital {
    Equity underlying;
    core::Date expiry;
    Payoff payoff;
};

template <typename Payoff>
EuropeanDigital(Equity, core::Date, Payoff) -> EuropeanDigital<Payoff>;

} // namespace nexusq::equity
