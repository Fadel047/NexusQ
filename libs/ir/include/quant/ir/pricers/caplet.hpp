#pragma once

#include <cmath>
#include <concepts>

#include <quant/common/curves/discount_curve.hpp>
#include <quant/common/day_count/day_count.hpp>
#include <quant/common/payoffs/vanilla_payoff.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/engines/analytic/vanilla.hpp>
#include <quant/ir/models/gaussian_rates.hpp>

namespace nexusq::ir {

// Single curve, unit notional. The simple rate fixes at accrual start.
struct Caplet {
    core::Date fixing;
    core::Date payment;
    core::Real strike;
    common::DayCountConvention accrual = common::DayCountConvention::Actual360;
};

template <typename Model>
concept GaussianRateModel = std::same_as<Model, GaussianHjm> || std::same_as<Model, Lgm1f>;

namespace detail {

struct CapletInputs {
    core::Real time;
    core::Real tenor;
    core::Real accrual;
    core::Real ratio;
    core::Real strike;
    core::Real discount;
};

[[nodiscard]]
inline CapletInputs caplet_inputs(const Caplet& caplet, const common::DiscountCurve& curve) {
    const auto& [fixing, payment, strike, basis] = caplet;
    if (fixing <= curve.reference_date() || payment <= fixing || !core::is_finite(strike)) {
        throw core::InvalidArgumentError("Invalid caplet fixing, payment or strike");
    }
    const auto accrual = common::year_fraction(fixing, payment, basis);
    const auto discount = curve.discount_factor(payment);
    const auto ratio = curve.discount_factor(fixing) / discount;
    const auto compounded = std::fma(accrual, strike, 1.0);
    if (accrual <= 0.0 || !core::is_finite(compounded) || !core::is_finite(ratio) || ratio <= 0.0) {
        throw core::InvalidArgumentError("Invalid caplet accrual or compounded rate");
    }
    constexpr auto clock = common::DayCountConvention::Actual365Fixed;
    return {common::year_fraction(curve.reference_date(), fixing, clock),
            common::year_fraction(fixing, payment, clock), accrual, ratio, compounded, discount};
}

// Under the payment measure 1 + accrual * L is lognormal. Its log
// variance is the sum of squared bond loadings times factor variances.
[[nodiscard]]
inline core::Real caplet_deviation(const CapletInputs& inputs, const GaussianHjm& model) {
    core::Real variance = 0.0;
    for (const auto& [a, sigma] : model.factors) {
        const auto loading = exponential_integral(a, inputs.tenor);
        const auto clock = exponential_integral(2.0 * a, inputs.time);
        const auto scale = sigma * loading;
        variance += scale * scale * clock;
    }
    return std::sqrt(variance);
}

[[nodiscard]]
inline core::Real caplet_deviation(const CapletInputs& inputs, const Lgm1f& model) {
    const auto [a, alpha] = model;
    const auto loading = exponential_integral(a, inputs.tenor);
    return alpha * std::exp(-a * inputs.time) * std::sqrt(inputs.time) * loading;
}

} // namespace detail

template <GaussianRateModel Model>
[[nodiscard]]
inline core::Real gaussian_caplet_price(
    const Caplet& caplet, const common::DiscountCurve& curve, const Model& model
) {
    model.validate();
    const auto inputs = detail::caplet_inputs(caplet, curve);
    if (inputs.strike <= 0.0) {
        const auto value = inputs.discount * (inputs.ratio - inputs.strike);
        if (!core::is_finite(value)) {
            throw core::NumericalError("Non-finite caplet price");
        }
        return value;
    }
    return engines::black76_price(
        {common::OptionType::Call, inputs.strike}, inputs.ratio,
        detail::caplet_deviation(inputs, model), 1.0, inputs.discount
    );
}

} // namespace nexusq::ir
