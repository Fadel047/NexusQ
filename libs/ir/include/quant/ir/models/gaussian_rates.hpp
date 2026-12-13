#pragma once

#include <array>
#include <cmath>
#include <variant>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::ir {

namespace detail {

inline void validate_gaussian_factor(core::Real a, core::Real sigma) {
    if (!core::is_finite(a) || a < 0.0 || !core::is_finite(sigma) || sigma < 0.0) {
        throw core::InvalidArgumentError("Invalid Gaussian rate parameters");
    }
}

[[nodiscard]]
inline core::Real exponential_integral(core::Real a, core::Real time) {
    return a == 0.0 ? time : -std::expm1(-a * time) / a;
}

} // namespace detail

// Independent exponential forward-rate loadings sigma_i exp(-a_i (T-t)).
struct HjmFactor {
    core::Real mean_reversion;
    core::Real volatility;
};

struct GaussianHjm {
    std::vector<HjmFactor> factors;

    void validate() const {
        if (factors.empty() || factors.size() > 2) {
            throw core::InvalidArgumentError("Gaussian HJM requires one or two factors");
        }
        for (const auto& [a, sigma] : factors) {
            detail::validate_gaussian_factor(a, sigma);
        }
    }
};

// H'(t) = exp(-kappa t), zeta(t) = alpha^2 t.
struct Lgm1f {
    core::Real kappa;
    core::Real alpha;

    void validate() const {
        detail::validate_gaussian_factor(kappa, alpha);
    }
};

using GaussianRates = std::variant<std::monostate, GaussianHjm, Lgm1f>;
using RateState = std::array<core::Real, 2>;

struct GaussianRateStep {
    core::Size count = 0;
    RateState decay{};
    RateState deviation{};
    core::Real shift = 0.0;

    [[nodiscard]]
    core::Real spread(const RateState& state) const noexcept {
        return state[0] + state[1] + shift;
    }

    void advance(RateState& state, const RateState& shocks) const {
        if (count > state.size()) {
            throw core::InvalidArgumentError("Too many Gaussian rate factors");
        }
        for (core::Size i = 0; i < count; ++i) {
            state[i] = decay[i] * state[i] + deviation[i] * shocks[i];
            if (!core::is_finite(state[i])) {
                throw core::NumericalError("Non-finite Gaussian rate state");
            }
        }
    }
};

// Builds successive risk-neutral steps from time zero. The input discount
// curve supplies the base forward rate. Only the stochastic spread is simulated.
class GaussianRateGrid {
public:
    explicit GaussianRateGrid(const GaussianRates& model) {
        if (const auto* hjm = std::get_if<GaussianHjm>(&model)) {
            hjm->validate();
            factors_ = hjm->factors;
        } else if (const auto* lgm = std::get_if<Lgm1f>(&model)) {
            lgm->validate();
            factors_.push_back({lgm->kappa, lgm->alpha});
            lgm_ = true;
        }
    }

    [[nodiscard]]
    core::Size factors() const noexcept {
        return factors_.size();
    }

    [[nodiscard]]
    bool stochastic(core::Size i) const {
        if (i >= factors()) {
            throw core::OutOfRangeError("Missing Gaussian rate factor");
        }
        return factors_[i].volatility > 0.0;
    }

    [[nodiscard]]
    GaussianRateStep next(core::Real dt) {
        if (!core::is_finite(dt) || dt <= 0.0 || !core::is_finite(time_ + dt)) {
            throw core::InvalidArgumentError("Gaussian rate step must have finite positive duration");
        }
        GaussianRateStep step;
        step.count = factors();
        auto variance = variance_;
        auto covariance = covariance_;
        for (core::Size i = 0; i < factors(); ++i) {
            const auto [a, sigma] = factors_[i];
            const auto decay = std::exp(-a * dt);
            const auto clock = detail::exponential_integral(2.0 * a, dt);
            const auto sd = lgm_ ? sigma * std::exp(-a * (time_ + dt)) * std::sqrt(dt)
                                 : sigma * std::sqrt(clock);
            step.decay[i] = decay;
            step.deviation[i] = sd;
            // A is the left-point integral of the centered rate. The change
            // in Var(A)/2 offsets the Gaussian discount convexity exactly.
            step.shift += covariance_[i] + 0.5 * dt * variance_[i];
            covariance[i] = decay * (covariance_[i] + dt * variance_[i]);
            variance[i] = decay * decay * variance_[i] + sd * sd;
            if (!core::is_finite(variance[i]) || !core::is_finite(covariance[i]) ||
                !core::is_finite(step.shift)) {
                throw core::NumericalError("Non-finite Gaussian rate moments");
            }
        }
        time_ += dt;
        variance_ = variance;
        covariance_ = covariance;
        return step;
    }

private:
    std::vector<HjmFactor> factors_;
    bool lgm_ = false;
    core::Real time_ = 0.0;
    RateState variance_{};
    RateState covariance_{};
};

} // namespace nexusq::ir
