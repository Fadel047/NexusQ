#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <variant>

#include <quant/common/curves/discount_curve.hpp>
#include <quant/common/day_count/day_count.hpp>
#include <quant/common/marketdata/dividend_schedule.hpp>
#include <quant/common/marketdata/market_data.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>
#include <quant/equity/instruments/equity.hpp>
#include <quant/equity/instruments/equity_forward.hpp>

namespace nexusq::equity {

struct DividendYield {
    core::Real rate = 0.0; // Continuously compounded annual yield.
    common::DayCountConvention day_count = common::DayCountConvention::Actual365Fixed;
};

struct CashDividends {
    std::string schedule_id;
};

using Dividends = std::variant<DividendYield, CashDividends>;

namespace detail {

struct ForwardInputs {
    core::Real spot;
    core::Real forward;
    core::Real discount_factor;
    core::Real funding_time;
    core::Real dividend_duration_pv;
};

struct DividendPV {
    core::Real amount = 0.0;
    core::Real duration_pv = 0.0;
};

[[nodiscard]]
inline DividendPV cash_dividend_pv(
    const common::DividendSchedule& schedule,
    const common::DiscountCurve& curve,
    const core::Date& start,
    const core::Date& maturity,
    core::Real funding_shift = 0.0
) {
    // Spot is already ex-dividend on the reference date. Entitlement is fixed
    // at the ex-date even when cash settlement occurs after maturity.
    const auto& events = schedule.dividends();
    auto it = std::ranges::upper_bound(
        events, start, {}, &common::CashDividend::ex_date
    );
    DividendPV pv;
    for (; it != events.end() && it->ex_date <= maturity; ++it) {
        if (it->amount != 0.0) {
            const auto t = curve.time(it->payment_date);
            const auto value = it->amount * curve.discount_factor(t) * std::exp(-funding_shift * t);
            pv.amount += value;
            pv.duration_pv = std::fma(t, value, pv.duration_pv);
        }
    }
    if (!core::is_finite(pv.amount)) {
        throw core::NumericalError("Non-finite dividend present value");
    }
    return pv;
}

[[nodiscard]]
inline ForwardInputs forward_inputs(
    const Equity& stock,
    const core::Date& maturity,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const Dividends& dividends
) {
    const auto spot = market.spot(stock.spot_id);
    if (spot <= 0.0) {
        throw core::InvalidArgumentError("Equity spot must be positive");
    }
    const auto& funding = market.discount_curve_entry(discount_curve_id);
    if (funding.currency != stock.currency) {
        throw core::InvalidArgumentError("Equity and funding currencies must match");
    }
    const auto funding_time = funding.curve.time(maturity);
    const auto discount = funding.curve.discount_factor(funding_time);
    core::Real duration_pv = 0.0;
    core::Real prepaid;
    if (const auto* yield = std::get_if<DividendYield>(&dividends)) {
        if (!core::is_finite(yield->rate)) {
            throw core::InvalidArgumentError("Dividend yield must be finite");
        }
        const auto time = common::year_fraction(
            market.reference_date(), maturity, yield->day_count
        );
        prepaid = spot * std::exp(-yield->rate * time);
    } else {
        const auto& cash = std::get<CashDividends>(dividends);
        const auto& schedule = market.dividend_schedule(cash.schedule_id);
        if (schedule.currency() != stock.currency) {
            throw core::InvalidArgumentError("Equity and dividend currencies must match");
        }
        const auto pv = cash_dividend_pv(schedule, funding.curve, market.reference_date(), maturity);
        prepaid = spot - pv.amount;
        duration_pv = pv.duration_pv;
        if (prepaid <= 0.0) {
            throw core::InvalidArgumentError("Dividend present value must be below the equity spot");
        }
    }
    const auto forward = prepaid / discount;
    if (!core::is_finite(forward) || forward <= 0.0) {
        throw core::NumericalError("Equity forward must be finite and positive");
    }
    return {spot, forward, discount, funding_time, duration_pv};
}

} // namespace detail

// Fair delivery price per share in the stock currency.
[[nodiscard]]
inline core::Real equity_forward(
    const Equity& stock,
    const core::Date& maturity,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const Dividends& dividends = DividendYield{}
) {
    return detail::forward_inputs(
        stock, maturity, market, discount_curve_id, dividends
    ).forward;
}

[[nodiscard]]
inline core::Real npv(
    const EquityForward& contract,
    const common::MarketData& market,
    std::string_view discount_curve_id,
    const Dividends& dividends = DividendYield{}
) {
    const auto inputs = detail::forward_inputs(
        contract.underlying, contract.maturity, market, discount_curve_id, dividends
    );
    const auto value = inputs.discount_factor * contract.payoff(inputs.forward);
    if (!core::is_finite(value)) {
        throw core::NumericalError("Non-finite equity forward value");
    }
    return value;
}

} // namespace nexusq::equity
