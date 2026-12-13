#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/equity/models/lsv_dynamics.hpp>
#include <quant/math/interpolation/interpolation_policy.hpp>
#include <quant/math/interpolation/linear_interpolation.hpp>

namespace nexusq::equity::detail {

struct LsvMoments {
    core::Real mass = 0.0;
    core::Real x = 0.0;
    core::Real variance = 0.0;
    core::Real rate = 0.0;

    void add(const LsvState& state, core::Real weight) {
        mass += weight;
        x += weight * state.x;
        variance += weight * state.variance();
        rate += weight * (state.rates[0] + state.rates[1]);
    }
};

// Each column contains discounted state mass. Centering removes the curve
// shift and enforces zero total rate spread under the maturity forward measure.
[[nodiscard]]
inline LsvFit project_lsv(
    const std::vector<LsvMoments>& columns, bool stochastic_rates, core::Real rate_bandwidth = 0.0
) {
    if (columns.empty()) {
        throw core::NumericalError("No resolved LSV density columns");
    }
    if (columns.size() == 1) {
        return {columns.front().variance / columns.front().mass, {}};
    }
    const auto n = columns.size();
    std::vector<core::Real> x(n), variance(n);
    core::Real mass = 0.0;
    core::Real rate = 0.0;
    for (core::Size i = 0; i < n; ++i) {
        const auto& c = columns[i];
        x[i] = c.x / c.mass;
        variance[i] = c.variance / c.mass;
        mass += c.mass;
        rate += c.rate;
    }
    constexpr auto flat = math::ExtrapolationPolicy::Flat;
    LsvFit fit;
    if (stochastic_rates) {
        // For X=log(S/F), the forward equation adds 2 integral_{-inf}^x
        // (r-f) p dy / p(x) to Dupire variance. p is the discounted density.
        const auto mean = rate / mass;
        core::Real cumulative = 0.0;
        std::vector<core::Real> correction(n);
        for (core::Size i = 0; i < n; ++i) {
            if (rate_bandwidth > 0.0) {
                // Directional PDE shifts leave gaps in the initial point mass.
                // Convolve both the rate integral and density with the same kernel.
                core::Real integral = 0.0;
                core::Real density = 0.0;
                const auto side = x[i] > 0.0 ? -1.0 : 1.0;
                for (core::Size j = 0; j < n; ++j) {
                    const auto z = (x[i] - x[j]) / rate_bandwidth;
                    const auto cdf = 0.5 * std::erfc(-side * z / std::sqrt(2.0));
                    integral += (columns[j].rate - mean * columns[j].mass) * cdf;
                    density += columns[j].mass * std::exp(-0.5 * z * z);
                }
                correction[i] = 2.0 * side * integral * rate_bandwidth
                              * std::sqrt(2.0 * core::constants::pi) / density;
                continue;
            }
            const auto& c = columns[i];
            const auto centered = c.rate - mean * c.mass;
            const auto left = i == 0 ? 0 : i - 1;
            const auto right = std::min(i + 1, n - 1);
            const auto width = (x[right] - x[left]) / (right - left);
            correction[i] = (2.0 * cumulative + centered) * width / c.mass;
            cumulative += centered;
        }
        fit.rate_adjustment.emplace(x, std::move(correction), flat);
    }
    fit.variance = math::LinearInterpolation{std::move(x), std::move(variance), flat};
    return fit;
}

} // namespace nexusq::equity::detail
