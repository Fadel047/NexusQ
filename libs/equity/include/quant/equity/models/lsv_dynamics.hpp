#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/equity/models/detail/heston_step.hpp>
#include <quant/equity/models/dupire.hpp>
#include <quant/equity/models/heston.hpp>
#include <quant/ir/models/gaussian_rates.hpp>
#include <quant/math/interpolation/linear_interpolation.hpp>
#include <quant/math/random/distributions/normal_distribution.hpp>

namespace nexusq::equity {

struct LsvDynamics {
    std::vector<HestonModel> variances;
    ir::GaussianRates rates = {};
    ir::RateState spot_rate_correlations{};

    void validate() const {
        if (variances.empty() || variances.size() > 2) {
            throw core::InvalidArgumentError("LSV requires one or two additive variance factors");
        }
        core::Real initial = 0.0;
        for (const auto& factor : variances) {
            factor.validate();
            initial += factor.initial_variance;
        }
        if (!core::is_finite(initial) || initial <= 0.0) {
            throw core::InvalidArgumentError("LSV requires positive total initial variance");
        }
        const auto n = ir::GaussianRateGrid{rates}.factors();
        const auto [r1, r2] = spot_rate_correlations;
        if (!core::is_finite(r1) || !core::is_finite(r2) || r1 * r1 + r2 * r2 > 1.0 ||
            (n < 2 && r2 != 0.0) || (n == 0 && r1 != 0.0)) {
            throw core::InvalidArgumentError("Invalid LSV spot-rate correlations");
        }
    }
};

namespace detail {

struct LsvState {
    core::Real x = 0.0; // log(S/F)
    std::array<core::Real, 2> variances{};
    ir::RateState rates{};
    core::Real discount = 1.0; // Relative to the initial curve.

    explicit LsvState(const LsvDynamics& model) {
        for (core::Size i = 0; i < model.variances.size(); ++i) {
            variances[i] = model.variances[i].initial_variance;
        }
    }

    [[nodiscard]]
    core::Real variance() const noexcept {
        return std::max(variances[0], 0.0) + std::max(variances[1], 0.0);
    }
};

using Shocks = std::array<core::Real, 5>;

// Independent coordinates are spot residual, two variance residuals and two rates.
struct LsvEvolution {
    core::Real dt;
    ir::RateState correlations;
    core::Real spot_residual;
    std::vector<HestonStep> variance_steps;
    std::vector<core::Size> drivers{0};

    LsvEvolution(const LsvDynamics& dynamics, core::Real duration, const ir::GaussianRateGrid& rates)
        : dt(duration), correlations(dynamics.spot_rate_correlations) {
        for (core::Size i = 0; i < dynamics.variances.size(); ++i) {
            const auto& factor = dynamics.variances[i];
            variance_steps.emplace_back(factor, dt);
            if (factor.vol_of_variance != 0.0) {
                drivers.push_back(i + 1);
            }
        }
        for (core::Size i = 0; i < rates.factors(); ++i) {
            if (rates.stochastic(i)) {
                drivers.push_back(i + 3);
            } else {
                correlations[i] = 0.0;
            }
        }
        const auto [r1, r2] = correlations;
        spot_residual = std::sqrt(1.0 - (r1 * r1 + r2 * r2));
    }

    [[nodiscard]]
    Shocks draw(math::NormalDistribution& normal) const {
        Shocks shocks{};
        for (const auto i : drivers) {
            shocks[i] = normal.sample();
        }
        return shocks;
    }

    void advance(
        LsvState& state, const ir::GaussianRateStep& rates,
        core::Real leverage, const Shocks& shocks
    ) const {
        const auto z = spot_residual * shocks[0] + correlations[0] * shocks[3]
                     + correlations[1] * shocks[4];
        const auto spread = rates.spread(state.rates) * dt;
        const auto deviation = leverage * std::sqrt(state.variance() * dt);
        state.x += spread + deviation * (z - 0.5 * deviation);
        if (rates.count != 0) {
            state.discount *= std::exp(-spread);
            rates.advance(state.rates, {shocks[3], shocks[4]});
        }
        if (!core::is_finite(state.x) || !core::is_finite(state.discount) || state.discount <= 0.0) {
            throw core::NumericalError("Invalid LSV log price or discount");
        }
        for (core::Size i = 0; i < variance_steps.size(); ++i) {
            const auto v = std::max(state.variances[i], 0.0);
            state.variances[i] = variance_steps[i].next_variance(
                state.variances[i], v, std::sqrt(v * dt), z, shocks[i + 1]
            );
        }
    }
};

struct LsvFit {
    std::variant<core::Real, math::LinearInterpolation> variance;
    std::optional<math::LinearInterpolation> rate_adjustment;
};

struct LsvStep {
    ir::GaussianRateStep rates;
    LsvFit fit;
};

} // namespace detail

struct LsvSlice {
    DupireSlice local;
    detail::LsvEvolution evolution;
    core::Real clock_ratio;
    std::vector<detail::LsvStep> steps;

    [[nodiscard]]
    core::Real leverage(core::Size step, core::Real x) const {
        if (step >= steps.size()) {
            throw core::OutOfRangeError("Missing LSV leverage step");
        }
        const auto& fit = steps[step].fit;
        const auto target = local.variance(x) * clock_ratio
                          + (fit.rate_adjustment ? (*fit.rate_adjustment)(x) : 0.0);
        if (target == 0.0) {
            return 0.0;
        }
        const auto* constant = std::get_if<core::Real>(&fit.variance);
        const auto mean = constant ? *constant : std::get<math::LinearInterpolation>(fit.variance)(x);
        if (!core::is_finite(target) || target < 0.0 || !core::is_finite(mean) || mean <= 0.0) {
            throw core::NumericalError("Invalid LSV projection at step " + std::to_string(step) +
                ", x=" + std::to_string(x) + ", target=" + std::to_string(target) +
                ", conditional variance=" + std::to_string(mean));
        }
        const auto factor = std::sqrt(target / mean);
        if (!core::is_finite(factor)) {
            throw core::NumericalError("Non-finite LSV leverage");
        }
        return factor;
    }

    void validate_projection(core::Size step) const {
        // The target and the denominator are piecewise linear on the union of the knots.
        const auto& fit = steps.at(step).fit;
        if (const auto* curve = std::get_if<math::LinearInterpolation>(&fit.variance)) {
            for (const auto x : curve->x_coordinates()) {
                static_cast<void>(leverage(step, x));
            }
        }
        for (const auto x : local.variance.x_coordinates()) {
            static_cast<void>(leverage(step, x));
        }
    }
};

} // namespace nexusq::equity
