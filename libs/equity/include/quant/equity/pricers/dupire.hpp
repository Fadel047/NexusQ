#pragma once

#include <cmath>
#include <limits>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/lognormal/finite_difference.hpp>
#include <quant/equity/instruments/european_option.hpp>
#include <quant/equity/models/dupire.hpp>
#include <quant/math/linear_algebra.hpp>

namespace nexusq::equity {

[[nodiscard]]
inline core::Real dupire_price(
    const EuropeanOption& option,
    const DupireLocalVolatility& model,
    core::Real log_radius,
    core::Size space_steps = 400,
    core::Size steps_per_slice = 200
) {
    if (option.underlying.spot_id != model.underlying().spot_id ||
        option.underlying.currency != model.underlying().currency || option.payoff.strike() < 0.0) {
        throw core::InvalidArgumentError("Incompatible option for Dupire pricing");
    }
    if (!core::is_finite(log_radius) || log_radius <= 0.0 || steps_per_slice == 0 ||
        space_steps < 4 || space_steps % 2 || space_steps >= std::numeric_limits<core::Index>::max()) {
        throw core::InvalidArgumentError("Invalid Dupire pricing mesh");
    }
    const auto slices = model.through(option.expiry);
    const auto& terminal = slices.back();
    const auto strike = option.payoff.strike();
    if (strike > 0.0 && std::abs(std::log(strike) - std::log(terminal.forward)) >= log_radius) {
        throw core::InvalidArgumentError("Dupire pricing mesh must contain the strike in its interior");
    }
    const auto n = static_cast<core::Index>(space_steps);
    const auto dx = log_radius / (n / 2);
    math::Vector values(n + 1);
    for (core::Index j = 0; j <= n; ++j) {
        const auto price = terminal.forward * std::exp((j - n / 2) * dx);
        if (!core::is_finite(price) || price <= 0.0) {
            throw core::NumericalError("Invalid Dupire mesh price");
        }
        values[j] = terminal.discount * option.payoff(price);
    }
    math::Vector lambda(n - 1);
    for (core::Size i = slices.size(); i-- > 0;) {
        const auto& slice = slices[i];
        const auto scale = slice.duration / steps_per_slice / (dx * dx);
        for (core::Index j = 1; j < n; ++j) {
            lambda[j - 1] = scale * slice.variance((j - n / 2) * dx);
        }
        engines::LognormalRollback rollback{dx, lambda};
        for (core::Size step = 0; step < steps_per_slice; ++step) {
            rollback.step(values);
        }
    }
    return values[n / 2];
}

} // namespace nexusq::equity
