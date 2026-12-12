#pragma once

#include <string_view>

#include <quant/common/cashflows/cashflow.hpp>
#include <quant/common/cashflows/cashflow_leg.hpp>
#include <quant/common/curves/discount_curve.hpp>
#include <quant/common/marketdata/market_data.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/currency.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::common {

enum class ReferenceDateCashFlows {
    Exclude,
    Include
};

namespace detail {

inline void validate_discounting(
    core::Currency cashflow_currency,
    core::Currency curve_currency,
    ReferenceDateCashFlows reference_date_cashflows
) {
    if (cashflow_currency != curve_currency) {
        throw core::InvalidArgumentError(
            "Cash flow currency must match discount curve currency"
        );
    }

    if (reference_date_cashflows != ReferenceDateCashFlows::Exclude &&
        reference_date_cashflows != ReferenceDateCashFlows::Include) {
        throw core::InvalidArgumentError(
            "Invalid reference date cash flow policy"
        );
    }
}

[[nodiscard]]
inline core::Real checked_npv(core::Real value) {
    if (!core::is_finite(value)) {
        throw core::NumericalError(
            "Cash flow discounting produced a non-finite value"
        );
    }

    return value;
}

} // namespace detail

// NPV at the curve reference date.
// The caller supplies the currency of the (currency-neutral) curve.
[[nodiscard]]
inline core::Real npv(
    const CashFlow& cashflow,
    const DiscountCurve& curve,
    core::Currency curve_currency,
    ReferenceDateCashFlows reference_date_cashflows =
        ReferenceDateCashFlows::Exclude
) {
    detail::validate_discounting(
        cashflow.currency(),
        curve_currency,
        reference_date_cashflows
    );

    const auto& payment_date = cashflow.payment_date();
    const auto& reference_date = curve.reference_date();

    if (payment_date < reference_date ||
        (payment_date == reference_date &&
         reference_date_cashflows == ReferenceDateCashFlows::Exclude)) {
        return 0.0;
    }

    return detail::checked_npv(
        cashflow.amount() * curve.discount_factor(payment_date)
    );
}

[[nodiscard]]
inline core::Real npv(
    const CashFlowLeg& leg,
    const DiscountCurve& curve,
    core::Currency curve_currency,
    ReferenceDateCashFlows reference_date_cashflows =
        ReferenceDateCashFlows::Exclude
) {
    detail::validate_discounting(
        leg.currency(),
        curve_currency,
        reference_date_cashflows
    );

    core::Real value = 0.0;

    for (const auto& cashflow : leg.cashflows()) {
        value = detail::checked_npv(
            value + npv(
                cashflow,
                curve,
                curve_currency,
                reference_date_cashflows
            )
        );
    }

    return value;
}

// Value at the market reference date in the registered discount curve currency.
[[nodiscard]]
inline core::Real npv(
    const CashFlow& cashflow,
    const MarketData& market,
    std::string_view discount_curve_id,
    ReferenceDateCashFlows reference_date_cashflows =
        ReferenceDateCashFlows::Exclude
) {
    const auto& entry = market.discount_curve_entry(discount_curve_id);
    return npv(cashflow, entry.curve, entry.currency, reference_date_cashflows);
}

[[nodiscard]]
inline core::Real npv(
    const CashFlowLeg& leg,
    const MarketData& market,
    std::string_view discount_curve_id,
    ReferenceDateCashFlows reference_date_cashflows =
        ReferenceDateCashFlows::Exclude
) {
    const auto& entry = market.discount_curve_entry(discount_curve_id);
    return npv(leg, entry.curve, entry.currency, reference_date_cashflows);
}

} // namespace nexusq::common
