#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/equity/models/detail/lsv_projection.hpp>
#include <quant/equity/models/lsv_dynamics.hpp>

namespace nexusq::equity {

struct LsvPdeAxis {
    core::Real lower;
    core::Real upper;
    core::Size intervals;
};

struct LsvPdeSettings {
    core::Size steps_per_slice = 16;
    LsvPdeAxis log_price{-1.2, 1.2, 160};
    LsvPdeAxis variance{-0.04, 0.28, 32};
    LsvPdeAxis rate{-0.08, 0.08, 16};
    core::Real min_column_mass = 1e-7;
    core::Real max_lost_mass = 1e-4;
};

namespace detail {

// Semi-Lagrangian discretization of the forward Kolmogorov equation.
// Each independent diffusion direction contributes two opposite shifts.
// Multilinear hat functions deposit the discounted mass on the tensor mesh.
class LsvForwardPde {
public:
    LsvForwardPde(const LsvDynamics& model, const LsvPdeSettings& settings)
        : settings_(settings), base_(model) {
        if (!core::is_finite(settings.min_column_mass) || settings.min_column_mass < 0.0 ||
            settings.min_column_mass >= 1.0 || !core::is_finite(settings.max_lost_mass) ||
            settings.max_lost_mass < 0.0 || settings.max_lost_mass >= 1.0) {
            throw core::InvalidArgumentError("Invalid LSV density tolerances");
        }
        add_axis(0, settings.log_price);
        for (core::Size i = 0; i < model.variances.size(); ++i) {
            if (model.variances[i].vol_of_variance > 0.0) {
                add_axis(i + 1, settings.variance);
            } else {
                deterministic_[i] = true;
            }
        }
        const ir::GaussianRateGrid rates{model.rates};
        for (core::Size i = 0; i < rates.factors(); ++i) {
            if (rates.stochastic(i)) {
                add_axis(i + 3, settings.rate);
            }
        }
        mass_.resize(size_);
        next_.resize(size_);
        if (!deposit(base_, 1.0, mass_)) {
            throw core::InvalidArgumentError("Initial state outside LSV PDE mesh");
        }
        columns_.resize(settings.log_price.intervals + 1);
        leverage_.resize(columns_.size());
    }

    [[nodiscard]]
    LsvFit fit(bool rates) {
        std::ranges::fill(columns_, LsvMoments{});
        for (core::Size i = 0; i < size_; ++i) {
            if (mass_[i] > 0.0) {
                columns_[i % columns_.size()].add(node(i), mass_[i]);
            }
        }
        resolved_.clear();
        for (const auto& column : columns_) {
            if (column.mass > settings_.min_column_mass) {
                resolved_.push_back(column);
            }
        }
        return project_lsv(resolved_, rates, rate_bandwidth_);
    }

    void advance(const LsvSlice& slice, core::Size step) {
        const auto& evolution = slice.evolution;
        const auto& rates = slice.steps[step].rates;
        if (rates.count > 0) {
            const auto step_variance = slice.local.variance(0.0) * slice.clock_ratio * evolution.dt;
            rate_bandwidth_ = std::max(axes_.front().spacing, std::sqrt(step_variance));
        }
        const auto directions = evolution.drivers.size();
        const auto distance = std::sqrt(static_cast<core::Real>(directions));
        std::ranges::fill(next_, 0.0);
        // The initial Dirac mass is advanced before the first density fit.
        std::ranges::fill(leverage_, -1.0);
        Shocks shocks{};
        for (core::Size i = 0; i < size_; ++i) {
            if (mass_[i] == 0.0) {
                continue;
            }
            const auto state = node(i);
            auto& factor = leverage_[i % leverage_.size()];
            if (factor < 0.0) {
                factor = slice.leverage(step, state.x);
            }
            for (const auto driver : evolution.drivers) {
                for (const auto sign : {-1.0, 1.0}) {
                    auto shifted = state;
                    shocks[driver] = sign * distance;
                    evolution.advance(shifted, rates, factor, shocks);
                    const auto weight = mass_[i] * shifted.discount / (2 * directions);
                    if (!deposit(shifted, weight, next_)) {
                        lost_mass_ += weight;
                        if (lost_mass_ > settings_.max_lost_mass) {
                            throw core::NumericalError("LSV forward PDE lost too much mass at the boundary");
                        }
                    }
                }
                shocks[driver] = 0.0;
            }
        }
        for (core::Size i = 0; i < evolution.variance_steps.size(); ++i) {
            if (deterministic_[i]) {
                base_.variances[i] = evolution.variance_steps[i].deterministic_variance(base_.variances[i]);
            }
        }
        mass_.swap(next_);
    }

    [[nodiscard]]
    core::Real lost_mass() const noexcept { return lost_mass_; }

private:
    struct Axis {
        core::Size coordinate;
        core::Size stride;
        core::Size intervals;
        core::Real lower;
        core::Real spacing;
    };

    void add_axis(core::Size coordinate, const LsvPdeAxis& grid) {
        const auto [lower, upper, intervals] = grid;
        if (intervals < 2 || intervals >= mass_.max_size() / size_) {
            throw core::InvalidArgumentError("Invalid or oversized LSV PDE axis");
        }
        const auto spacing = (upper - lower) / intervals;
        if (!core::is_finite(spacing) || spacing <= 0.0) {
            throw core::InvalidArgumentError("Invalid or oversized LSV PDE axis");
        }
        axes_.push_back({coordinate, size_, intervals, lower, spacing});
        size_ *= intervals + 1;
    }

    template <typename State>
    static auto& coordinate(State& state, core::Size i) {
        if (i == 0) {
            return state.x;
        }
        return i <= 2 ? state.variances[i - 1] : state.rates[i - 3];
    }

    [[nodiscard]]
    LsvState node(core::Size index) const {
        auto state = base_;
        for (const auto& axis : axes_) {
            const auto j = index / axis.stride % (axis.intervals + 1);
            coordinate(state, axis.coordinate) = axis.lower + axis.spacing * j;
        }
        return state;
    }

    [[nodiscard]]
    bool deposit(const LsvState& state, core::Real mass, std::vector<core::Real>& output) const {
        std::array<core::Size, 32> indices;
        std::array<core::Real, 32> weights;
        indices[0] = 0;
        weights[0] = mass;
        core::Size count = 1;
        for (const auto& axis : axes_) {
            const auto u = (coordinate(state, axis.coordinate) - axis.lower) / axis.spacing;
            if (u < 0.0 || u > axis.intervals) {
                return false;
            }
            const auto left = static_cast<core::Size>(u);
            const auto fraction = u - left;
            for (core::Size j = 0; j < count; ++j) {
                indices[j] += left * axis.stride;
                if (fraction > 0.0) {
                    indices[j + count] = indices[j] + axis.stride;
                    weights[j + count] = fraction * weights[j];
                    weights[j] *= 1.0 - fraction;
                }
            }
            if (fraction > 0.0) {
                count *= 2;
            }
        }
        for (core::Size j = 0; j < count; ++j) {
            output[indices[j]] += weights[j];
        }
        return true;
    }

    LsvPdeSettings settings_;
    LsvState base_;
    std::array<bool, 2> deterministic_{};
    std::vector<Axis> axes_;
    core::Size size_ = 1;
    std::vector<core::Real> mass_, next_, leverage_;
    std::vector<LsvMoments> columns_, resolved_;
    core::Real lost_mass_ = 0.0;
    core::Real rate_bandwidth_ = 0.0;
};

} // namespace detail
} // namespace nexusq::equity
