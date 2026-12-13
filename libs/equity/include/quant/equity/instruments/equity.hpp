#pragma once

#include <string>

#include <quant/core/types/currency.hpp>

namespace nexusq::equity {

struct Equity {
    std::string spot_id;
    core::Currency currency;
};

} // namespace nexusq::equity
