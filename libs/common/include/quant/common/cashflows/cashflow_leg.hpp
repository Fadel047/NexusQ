#pragma once

#include <utility>
#include <vector>

#include <quant/common/cashflows/cashflow.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/currency.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::common {

class CashFlowLeg {
public:
    explicit CashFlowLeg(
        core::Currency currency,
        std::vector<CashFlow> cashflows = {}
    )
        : currency_(currency),
          cashflows_(std::move(cashflows)) {
        for (const auto& cashflow : cashflows_) {
            if (cashflow.currency() != currency_) {
                throw core::InvalidArgumentError(
                    "Cash flow currency must match leg currency"
                );
            }
        }
    }

    [[nodiscard]]
    core::Currency currency() const noexcept {
        return currency_;
    }

    [[nodiscard]]
    const std::vector<CashFlow>& cashflows() const noexcept {
        return cashflows_;
    }

    [[nodiscard]]
    core::Size size() const noexcept {
        return cashflows_.size();
    }

    [[nodiscard]]
    bool empty() const noexcept {
        return cashflows_.empty();
    }

private:
    core::Currency currency_;
    std::vector<CashFlow> cashflows_;
};

} // namespace nexusq::common
