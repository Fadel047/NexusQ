#pragma once

#include <utility>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/currency.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::common {

struct CashDividend {
    core::Date ex_date;
    core::Date payment_date;
    core::Real amount; // Cash per share in the schedule currency.
};

class DividendSchedule {
public:
    explicit DividendSchedule(
        core::Currency currency,
        std::vector<CashDividend> dividends = {}
    )
        : currency_(currency),
          dividends_(std::move(dividends)) {
        static_cast<void>(core::currency_code(currency_));

        for (core::Size i = 0; i < dividends_.size(); ++i) {
            const auto& dividend = dividends_[i];
            // Regular and special dividends can share an ex-date.
            if (i > 0 && dividend.ex_date < dividends_[i - 1].ex_date) {
                throw core::InvalidArgumentError("Dividends must be ordered by ex-date");
            }
            if (dividend.payment_date < dividend.ex_date) {
                throw core::InvalidArgumentError("Dividend payment precedes ex-date");
            }
            if (!core::is_finite(dividend.amount) || dividend.amount < 0.0) {
                throw core::InvalidArgumentError(
                    "Dividend amount must be finite and non-negative"
                );
            }
        }
    }

    [[nodiscard]]
    core::Currency currency() const noexcept {
        return currency_;
    }

    [[nodiscard]]
    const std::vector<CashDividend>& dividends() const noexcept {
        return dividends_;
    }

private:
    core::Currency currency_;
    std::vector<CashDividend> dividends_;
};

} // namespace nexusq::common
