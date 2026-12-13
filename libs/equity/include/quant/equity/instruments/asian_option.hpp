#pragma once

#include <variant>
#include <vector>

#include <quant/common/payoffs/payoff.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/types/date.hpp>
#include <quant/equity/instruments/equity.hpp>

namespace nexusq::equity {

enum class AsianAverage {
    Arithmetic,
    Geometric
};

// The average sets the strike against the terminal stock price.
struct FloatingAsianPayoff {
    common::OptionType type;
};

// A VanillaPayoff applies a fixed absolute strike to the average.
struct AsianOption {
    Equity underlying;
    core::Date expiry;
    std::variant<common::VanillaPayoff, FloatingAsianPayoff> payoff;
    std::vector<core::Date> fixing_dates;
    AsianAverage average = AsianAverage::Arithmetic;
};

} // namespace nexusq::equity
