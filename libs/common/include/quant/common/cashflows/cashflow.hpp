#pragma once

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/currency.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::common {

class CashFlow {
public:
    CashFlow(
        const core::Date& payment_date,
        core::Real amount,
        core::Currency currency
    )
        : payment_date_(payment_date),
          amount_(amount),
          currency_(currency) {
        if (!core::is_finite(amount_)) {
            throw core::InvalidArgumentError(
                "Cash flow amount must be finite"
            );
        }
    }

    [[nodiscard]]
    const core::Date& payment_date() const noexcept {
        return payment_date_;
    }

    [[nodiscard]]
    core::Real amount() const noexcept {
        return amount_;
    }

    [[nodiscard]]
    core::Currency currency() const noexcept {
        return currency_;
    }

private:
    core::Date payment_date_;
    core::Real amount_;
    core::Currency currency_;
};

} // namespace nexusq::common