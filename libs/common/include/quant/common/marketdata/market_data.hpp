#pragma once

#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <utility>

#include <quant/common/curves/discount_curve.hpp>
#include <quant/common/marketdata/dividend_schedule.hpp>
#include <quant/common/marketdata/option_price_grid.hpp>
#include <quant/common/marketdata/volatility.hpp>
#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/currency.hpp>
#include <quant/core/types/date.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::common {

// Identifiers are unique within each category. Fixings are keyed by
// series identifier and date, up to and including the reference date.
class MarketData {
public:
    struct CurveEntry {
        core::Currency currency;
        DiscountCurve curve;
    };

    explicit MarketData(const core::Date& reference_date)
        : reference_date_(reference_date) {}

    [[nodiscard]]
    const core::Date& reference_date() const noexcept {
        return reference_date_;
    }

    void add_discount_curve(
        std::string_view id,
        core::Currency currency,
        DiscountCurve curve
    ) {
        add_curve(discount_curves_, id, currency, std::move(curve));
    }

    [[nodiscard]]
    const CurveEntry& discount_curve_entry(std::string_view id) const {
        return lookup(discount_curves_, id, "discount curve");
    }

    [[nodiscard]]
    const DiscountCurve& discount_curve(std::string_view id) const {
        return discount_curve_entry(id).curve;
    }

    [[nodiscard]]
    core::Currency discount_curve_currency(std::string_view id) const {
        return discount_curve_entry(id).currency;
    }

    [[nodiscard]]
    bool has_discount_curve(std::string_view id) const {
        return discount_curves_.contains(id);
    }

    // Projection curves use the existing pseudo-discount-factor representation.
    void add_forward_curve(
        std::string_view id,
        core::Currency currency,
        DiscountCurve curve
    ) {
        add_curve(forward_curves_, id, currency, std::move(curve));
    }

    [[nodiscard]]
    const DiscountCurve& forward_curve(std::string_view id) const {
        return lookup(forward_curves_, id, "forward curve").curve;
    }

    [[nodiscard]]
    core::Currency forward_curve_currency(std::string_view id) const {
        return lookup(forward_curves_, id, "forward curve").currency;
    }

    [[nodiscard]]
    bool has_forward_curve(std::string_view id) const {
        return forward_curves_.contains(id);
    }

    void add_spot(std::string_view id, core::Real value) {
        if (!core::is_finite(value)) {
            throw core::InvalidArgumentError("Spot must be finite");
        }

        insert_unique(spots_, id, value);
    }

    [[nodiscard]]
    core::Real spot(std::string_view id) const {
        return lookup(spots_, id, "spot");
    }

    [[nodiscard]]
    bool has_spot(std::string_view id) const {
        return spots_.contains(id);
    }

    void add_flat_volatility(
        std::string_view id,
        core::Real value,
        VolatilityType type = VolatilityType::Lognormal
    ) {
        detail::validate_volatility(value);
        detail::validate_volatility_type(type);

        insert_unique(
            flat_volatilities_,
            id,
            FlatVolatility{value, type}
        );
    }

    [[nodiscard]]
    const FlatVolatility& flat_volatility(std::string_view id) const {
        return lookup(flat_volatilities_, id, "flat volatility");
    }

    [[nodiscard]]
    bool has_flat_volatility(std::string_view id) const {
        return flat_volatilities_.contains(id);
    }

    void add_dividend_schedule(std::string_view id, DividendSchedule schedule) {
        insert_unique(dividend_schedules_, id, std::move(schedule));
    }

    [[nodiscard]]
    const DividendSchedule& dividend_schedule(std::string_view id) const {
        return lookup(dividend_schedules_, id, "dividend schedule");
    }

    [[nodiscard]]
    bool has_dividend_schedule(std::string_view id) const {
        return dividend_schedules_.contains(id);
    }

    void add_option_price_grid(std::string_view id, OptionPriceGrid grid) {
        validate_reference_date(grid.reference_date());
        insert_unique(option_price_grids_, id, std::move(grid));
    }

    [[nodiscard]]
    const OptionPriceGrid& option_price_grid(std::string_view id) const {
        return lookup(option_price_grids_, id, "option price grid");
    }

    [[nodiscard]]
    bool has_option_price_grid(std::string_view id) const {
        return option_price_grids_.contains(id);
    }

    void add_volatility_curve(std::string_view id, VolatilityCurve curve) {
        validate_reference_date(curve.reference_date());
        insert_unique(volatility_curves_, id, std::move(curve));
    }

    [[nodiscard]]
    const VolatilityCurve& volatility_curve(std::string_view id) const {
        return lookup(volatility_curves_, id, "volatility curve");
    }

    [[nodiscard]]
    bool has_volatility_curve(std::string_view id) const {
        return volatility_curves_.contains(id);
    }

    void add_volatility_surface(std::string_view id, VolatilitySurface surface) {
        validate_reference_date(surface.reference_date());
        insert_unique(volatility_surfaces_, id, std::move(surface));
    }

    [[nodiscard]]
    const VolatilitySurface& volatility_surface(std::string_view id) const {
        return lookup(volatility_surfaces_, id, "volatility surface");
    }

    [[nodiscard]]
    bool has_volatility_surface(std::string_view id) const {
        return volatility_surfaces_.contains(id);
    }

    void add_fixing(
        std::string_view id,
        const core::Date& date,
        core::Real value
    ) {
        validate_id(id);

        if (date > reference_date_) {
            throw core::InvalidArgumentError(
                "Fixing date must not exceed market data reference date"
            );
        }

        if (!core::is_finite(value)) {
            throw core::InvalidArgumentError("Fixing must be finite");
        }

        auto& series = fixings_[std::string{id}];

        if (!series.try_emplace(date, value).second) {
            throw core::InvalidArgumentError("Duplicate fixing");
        }
    }

    [[nodiscard]]
    core::Real fixing(
        std::string_view id,
        const core::Date& date
    ) const {
        const auto& series = lookup(fixings_, id, "fixing series");
        const auto it = series.find(date);

        if (it == series.end()) {
            throw core::InvalidArgumentError(
                "Missing fixing for requested date"
            );
        }

        return it->second;
    }

    [[nodiscard]]
    bool has_fixing(
        std::string_view id,
        const core::Date& date
    ) const {
        const auto it = fixings_.find(id);

        return it != fixings_.end() && it->second.contains(date);
    }

private:
    template <typename T>
    using Registry = std::map<std::string, T, std::less<>>;

    using CurveRegistry = Registry<CurveEntry>;
    using FixingSeries = std::map<core::Date, core::Real>;

    static void validate_id(std::string_view id) {
        if (id.empty()) {
            throw core::InvalidArgumentError(
                "Market data identifier must not be empty"
            );
        }
    }

    template <typename T>
    static void insert_unique(
        Registry<T>& registry,
        std::string_view id,
        T value
    ) {
        validate_id(id);

        if (!registry.try_emplace(
            std::string{id}, std::move(value)
        ).second) {
            throw core::InvalidArgumentError(
                "Duplicate market data identifier: " + std::string{id}
            );
        }
    }

    template <typename T>
    [[nodiscard]]
    static const T& lookup(
        const Registry<T>& registry,
        std::string_view id,
        std::string_view kind
    ) {
        const auto it = registry.find(id);

        if (it == registry.end()) {
            throw core::InvalidArgumentError(
                "Missing " + std::string{kind} + ": " + std::string{id}
            );
        }

        return it->second;
    }

    void validate_reference_date(const core::Date& date) const {
        if (date != reference_date_) {
            throw core::InvalidArgumentError(
                "Reference date must match market data reference date"
            );
        }
    }

    void add_curve(
        CurveRegistry& registry,
        std::string_view id,
        core::Currency currency,
        DiscountCurve curve
    ) {
        static_cast<void>(core::currency_code(currency));

        validate_reference_date(curve.reference_date());

        insert_unique(
            registry,
            id,
            CurveEntry{currency, std::move(curve)}
        );
    }

    core::Date reference_date_;
    CurveRegistry discount_curves_;
    CurveRegistry forward_curves_;
    Registry<core::Real> spots_;
    Registry<FlatVolatility> flat_volatilities_;
    Registry<DividendSchedule> dividend_schedules_;
    Registry<OptionPriceGrid> option_price_grids_;
    Registry<VolatilityCurve> volatility_curves_;
    Registry<VolatilitySurface> volatility_surfaces_;
    Registry<FixingSeries> fixings_;
};

} // namespace nexusq::common
