#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <utility>
#include <vector>

#include <quant/common/calibration/result.hpp>
#include <quant/common/curves/discount_curve.hpp>
#include <quant/common/day_count/day_count.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/analytic/implied_volatility.hpp>
#include <quant/engines/analytic/vanilla.hpp>
#include <quant/ir/models/gaussian_rates.hpp>
#include <quant/ir/pricers/caplet.hpp>
#include <quant/math/solvers/levenberg_marquardt.hpp>

namespace nexusq::ir {

struct CapletQuote {
    Caplet caplet;
    common::FlatVolatility volatility;
    common::DayCountConvention volatility_day_count = common::DayCountConvention::Actual365Fixed;
};

namespace detail {

struct CapletTarget {
    CapletInputs inputs;
    core::Real deviation;
};

// Map normal and Black rate quotes to the same payment-measure quantity.
[[nodiscard]]
inline CapletTarget caplet_target(const CapletQuote& quote, const common::DiscountCurve& curve) {
    const auto& [caplet, vol, basis] = quote;
    const auto inputs = caplet_inputs(caplet, curve);
    const auto time = common::year_fraction(curve.reference_date(), caplet.fixing, basis);
    if (inputs.strike <= 0.0 || vol.value <= 0.0 || time <= 0.0) {
        throw core::InvalidArgumentError("Caplet calibration needs positive time value and compounded strike");
    }
    const auto forward = (inputs.ratio - 1.0) / inputs.accrual;
    const auto side = inputs.ratio <= inputs.strike ? common::OptionType::Call : common::OptionType::Put;
    const auto premium = engines::european_vanilla_price(
        {side, caplet.strike}, forward, vol, time, inputs.discount * inputs.accrual
    );
    const auto target = engines::implied_volatility(
        {side, inputs.strike}, inputs.ratio, premium, common::VolatilityType::Lognormal,
        1.0, inputs.discount
    );
    if (target <= 0.0) {
        throw core::InvalidArgumentError("Unresolved caplet time value");
    }
    return {inputs, target};
}

[[nodiscard]]
inline math::Vector rate_parameters(const Lgm1f& model) {
    math::Vector x(2);
    x << model.kappa, model.alpha;
    return x;
}

[[nodiscard]]
inline math::Vector rate_parameters(const GaussianHjm& model) {
    math::Vector x(2 * model.factors.size());
    const auto& first = model.factors.front();
    x[0] = first.mean_reversion;
    x[1] = first.volatility;
    if (model.factors.size() == 2) {
        const auto& second = model.factors.back();
        // Fit the positive gap to preserve the initial factor ordering.
        x[0] = std::min(first.mean_reversion, second.mean_reversion);
        x[2] = std::abs(second.mean_reversion - first.mean_reversion);
        x[3] = second.volatility;
    }
    return x;
}

template <GaussianRateModel Model>
[[nodiscard]]
inline Model decode_rates(const math::Vector& x, const Model& initial) {
    const math::Vector values = x.array().exp();
    if (!values.allFinite() || values.minCoeff() == 0.0) {
        throw core::NumericalError("Gaussian calibration trial outside parameter domain");
    }
    if constexpr (std::same_as<Model, Lgm1f>) {
        return {values[0], values[1]};
    } else {
        GaussianHjm result{{{values[0], values[1]}}};
        if (values.size() == 4) {
            const auto high = values[0] + values[2];
            if (!core::is_finite(high) || high <= values[0]) {
                throw core::NumericalError("Unresolved HJM factor separation");
            }
            result.factors.push_back({high, values[3]});
            if (initial.factors[0].mean_reversion > initial.factors[1].mean_reversion) {
                std::swap(result.factors[0].mean_reversion, result.factors[1].mean_reversion);
            }
        }
        return result;
    }
}

} // namespace detail

// Residuals are relative errors in the log standard deviation of 1 + accrual * L.
template <GaussianRateModel Model>
[[nodiscard]]
inline common::CalibrationResult<Model> calibrate_gaussian_rates(
    const common::DiscountCurve& curve,
    const std::vector<CapletQuote>& quotes,
    const Model& initial,
    math::LeastSquaresSettings settings = {}
) {
    initial.validate();
    auto x = detail::rate_parameters(initial);
    if (x.minCoeff() <= 0.0 || quotes.size() < static_cast<core::Size>(x.size())) {
        throw core::InvalidArgumentError(
            "Need positive parameters, distinct HJM reversions and enough caplet quotes"
        );
    }
    x = x.array().log();
    std::vector<detail::CapletTarget> targets;
    targets.reserve(quotes.size());
    for (const auto& quote : quotes) {
        targets.push_back(detail::caplet_target(quote, curve));
    }
    const auto residual = [&](const math::Vector& point) {
        const auto model = detail::decode_rates(point, initial);
        math::Vector errors(targets.size());
        for (core::Size i = 0; i < targets.size(); ++i) {
            const auto& [inputs, deviation] = targets[i];
            errors[i] = detail::caplet_deviation(inputs, model) / deviation - 1.0;
        }
        return errors;
    };
    auto fit = math::levenberg_marquardt(residual, std::move(x), settings);
    return {detail::decode_rates(fit.parameters, initial), std::move(fit.residuals),
            fit.iterations, fit.scaled_pivot_ratio};
}

} // namespace nexusq::ir
