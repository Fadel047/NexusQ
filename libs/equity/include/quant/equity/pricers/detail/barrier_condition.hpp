#pragma once

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/equity/instruments/barrier_option.hpp>

namespace nexusq::equity::detail {

struct BarrierCondition {
    core::Real level;
    bool up;
    bool knock_in;

    [[nodiscard]]
    bool operator()(core::Real spot) const noexcept {
        return up ? spot >= level : spot <= level;
    }
};

[[nodiscard]]
inline BarrierCondition barrier_condition(const BarrierOption& option) {
    if (option.payoff.strike() < 0.0 || !core::is_finite(option.barrier) ||
        option.barrier <= 0.0 || !core::is_finite(option.rebate) || option.rebate < 0.0) {
        throw core::InvalidArgumentError("Invalid barrier, rebate or equity strike");
    }
    using enum BarrierType;
    const auto type = option.type;
    if (type != UpAndIn && type != UpAndOut && type != DownAndIn && type != DownAndOut) {
        throw core::InvalidArgumentError("Invalid barrier type");
    }
    return {option.barrier, type == UpAndIn || type == UpAndOut,
            type == UpAndIn || type == DownAndIn};
}

} // namespace nexusq::equity::detail
