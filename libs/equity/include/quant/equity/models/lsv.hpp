#pragma once

#include <algorithm>
#include <span>
#include <utility>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/equity/instruments/equity.hpp>
#include <quant/equity/models/detail/lsv_pde.hpp>
#include <quant/equity/models/detail/lsv_projection.hpp>
#include <quant/equity/models/dupire.hpp>
#include <quant/equity/models/heston.hpp>
#include <quant/equity/models/lsv_dynamics.hpp>
#include <quant/ir/models/gaussian_rates.hpp>
#include <quant/math/random/distributions/normal_distribution.hpp>
#include <quant/math/random/random_number_generator.hpp>

namespace nexusq::equity {

struct LsvSettings {
    core::Size particles = 20000;
    core::Size bins = 32;
    core::Size steps_per_slice = 16;
};

namespace detail {

class LsvParticles {
public:
    LsvParticles(const LsvDynamics& model, math::RandomNumberGenerator& generator, LsvSettings settings)
        : normal_(generator), bins_(settings.bins) {
        if (bins_ < 2 || bins_ > settings.particles / 2) {
            throw core::InvalidArgumentError("Invalid LSV particle or bin count");
        }
        states_.assign(settings.particles, LsvState{model});
        columns_.reserve(bins_);
    }

    [[nodiscard]]
    LsvFit fit(bool rates) {
        std::ranges::sort(states_, {}, &LsvState::x);
        columns_.clear();
        const auto width = states_.size() / bins_;
        const auto remainder = states_.size() % bins_;
        core::Size first = 0;
        for (core::Size bin = 0; bin < bins_; ++bin) {
            auto last = (bin + 1) * width + std::min(bin + 1, remainder);
            if (last <= first) {
                continue;
            }
            // Tied prices must contribute to the same conditional expectation.
            while (last < states_.size() && states_[last].x == states_[last - 1].x) {
                ++last;
            }
            auto& column = columns_.emplace_back();
            for (core::Size i = first; i < last; ++i) {
                column.add(states_[i], states_[i].discount);
            }
            first = last;
        }
        return project_lsv(columns_, rates);
    }

    void advance(const LsvSlice& slice, core::Size step) {
        for (auto& state : states_) {
            const auto leverage = slice.leverage(step, state.x);
            slice.evolution.advance(state, slice.steps[step].rates, leverage, slice.evolution.draw(normal_));
        }
    }

private:
    math::NormalDistribution normal_;
    core::Size bins_;
    std::vector<LsvState> states_;
    std::vector<LsvMoments> columns_;
};

} // namespace detail

class LsvModel {
public:
    LsvModel(
        const DupireLocalVolatility& local,
        const HestonModel& heston,
        math::RandomNumberGenerator& generator,
        LsvSettings settings = {}
    ) : LsvModel(local, LsvDynamics{{heston}}, generator, settings) {}

    LsvModel(
        const DupireLocalVolatility& local,
        const LsvDynamics& dynamics,
        math::RandomNumberGenerator& generator,
        LsvSettings settings = {}
    ) : stock_(local.underlying()), dynamics_(dynamics) {
        dynamics_.validate();
        detail::LsvParticles particles{dynamics_, generator, settings};
        calibrate(local, settings.steps_per_slice, particles);
    }

    LsvModel(
        const DupireLocalVolatility& local,
        const LsvDynamics& dynamics,
        const LsvPdeSettings& settings
    ) : stock_(local.underlying()), dynamics_(dynamics) {
        dynamics_.validate();
        detail::LsvForwardPde solver{dynamics_, settings};
        calibrate(local, settings.steps_per_slice, solver);
        lost_mass_ = solver.lost_mass();
    }

    [[nodiscard]]
    const Equity& underlying() const noexcept { return stock_; }

    [[nodiscard]]
    const LsvDynamics& dynamics() const noexcept { return dynamics_; }

    [[nodiscard]]
    core::Real lost_mass() const noexcept { return lost_mass_; }

    [[nodiscard]]
    std::span<const LsvSlice> through(const core::Date& expiry) const {
        const auto it = std::ranges::lower_bound(slices_, expiry, {}, [](const LsvSlice& slice) {
            return slice.local.expiry;
        });
        if (it == slices_.end() || it->local.expiry != expiry) {
            throw core::InvalidArgumentError("Expiry is missing from the LSV grid");
        }
        return {slices_.begin(), it + 1};
    }

private:
    template <typename Solver>
    void calibrate(
        const DupireLocalVolatility& local, core::Size steps, Solver& solver
    ) {
        if (steps == 0) {
            throw core::InvalidArgumentError("LSV requires positive steps per slice");
        }
        ir::GaussianRateGrid rates{dynamics_.rates};
        const auto stochastic_rates = (rates.factors() && rates.stochastic(0)) ||
                                      (rates.factors() == 2 && rates.stochastic(1));
        const auto deterministic = !stochastic_rates &&
            std::ranges::all_of(dynamics_.variances, [](const auto& v) {
                return v.vol_of_variance == 0.0;
            });
        detail::LsvState initial{dynamics_};
        auto start = local.reference_date();
        const auto targets = local.slices();
        slices_.reserve(targets.size());
        for (const auto& target : targets) {
            const auto duration = static_cast<core::Real>(target.expiry - start) / 365.0;
            const auto dt = duration / steps;
            LsvSlice slice{target, {dynamics_, dt, rates}, target.duration / duration, {}};
            slice.steps.reserve(steps);
            for (core::Size j = 0; j < steps; ++j) {
                const auto first = slices_.empty() && j == 0;
                auto fit = deterministic || first ? detail::LsvFit{initial.variance(), {}}
                                                  : solver.fit(stochastic_rates);
                slice.steps.push_back({stochastic_rates ? rates.next(dt) : ir::GaussianRateStep{},
                                       std::move(fit)});
                slice.validate_projection(j);
                if (deterministic) {
                    const auto& factors = slice.evolution.variance_steps;
                    for (core::Size i = 0; i < factors.size(); ++i) {
                        initial.variances[i] = factors[i].deterministic_variance(initial.variances[i]);
                    }
                } else if (target.expiry != targets.back().expiry || j + 1 < steps) {
                    solver.advance(slice, j);
                }
            }
            slices_.push_back(std::move(slice));
            start = target.expiry;
        }
    }

    Equity stock_;
    LsvDynamics dynamics_;
    std::vector<LsvSlice> slices_;
    core::Real lost_mass_ = 0.0;
};

} // namespace nexusq::equity
