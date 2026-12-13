#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::common {

enum class StrikeType {
    Absolute,
    Moneyness,
    ForwardMoneyness,
    LogMoneyness,
    LogForwardMoneyness
};

struct StrikeContext {
    std::optional<core::Real> spot;
    std::optional<core::Real> forward; // Outright forward for the requested expiry.
};

[[nodiscard]]
inline StrikeType strike_type_from_code(std::string_view code) {
    std::string key;
    for (char c : code) {
        if (c == ' ' || c == '_' || c == '-') {
            continue;
        }
        key += c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c;
    }

    if (key == "ABS" || key == "ABSOLUTE") {
        return StrikeType::Absolute;
    }
    if (key == "MN" || key == "MONEYNESS") {
        return StrikeType::Moneyness;
    }
    if (key == "MNFWD" || key == "MONEYNESSFORWARD" || key == "FORWARDMONEYNESS") {
        return StrikeType::ForwardMoneyness;
    }
    if (key == "LOGMN" || key == "LOGMONEYNESS") {
        return StrikeType::LogMoneyness;
    }
    if (key == "LOG" || key == "LOGFWD" || key == "LOGMNFWD" ||
        key == "LOGFORWARDMONEYNESS" || key == "LOGMONEYNESSFORWARD") {
        return StrikeType::LogForwardMoneyness;
    }
    throw core::InvalidArgumentError("Unknown strike type code");
}

namespace detail {

enum class StrikeReference { Unit, Spot, Forward };

struct StrikeConvention {
    StrikeReference reference;
    bool logarithmic;
};

[[nodiscard]]
inline StrikeConvention strike_convention(StrikeType type) {
    switch (type) {
        case StrikeType::Absolute:
            return {StrikeReference::Unit, false};
        case StrikeType::Moneyness:
            return {StrikeReference::Spot, false};
        case StrikeType::ForwardMoneyness:
            return {StrikeReference::Forward, false};
        case StrikeType::LogMoneyness:
            return {StrikeReference::Spot, true};
        case StrikeType::LogForwardMoneyness:
            return {StrikeReference::Forward, true};
    }
    throw core::InvalidArgumentError("Invalid strike type");
}

inline void validate_strike_coordinate(core::Real value, StrikeConvention convention) {
    if (!core::is_finite(value)) {
        throw core::InvalidArgumentError("Strike coordinate must be finite");
    }
    if (!convention.logarithmic && convention.reference != StrikeReference::Unit &&
        value <= 0.0) {
        throw core::InvalidArgumentError("Moneyness ratio must be positive");
    }
}

[[nodiscard]]
inline core::Real strike_reference(StrikeReference reference, const StrikeContext& context) {
    if (reference == StrikeReference::Unit) {
        return 1.0;
    }
    const auto& price = reference == StrikeReference::Spot ? context.spot : context.forward;
    if (!price || !core::is_finite(*price) || *price <= 0.0) {
        throw core::InvalidArgumentError(reference == StrikeReference::Spot
            ? "Strike conversion requires a positive finite spot"
            : "Strike conversion requires a positive finite forward");
    }
    return *price;
}

[[nodiscard]]
inline core::Real strike_roundoff(core::Real value, StrikeType type) {
    // Log coordinates can be close to zero after subtracting two log ratios.
    const auto scale = strike_convention(type).logarithmic
        ? std::max(1.0, std::abs(value))
        : std::abs(value);
    return 8.0 * core::constants::machine_epsilon * scale;
}

[[nodiscard]]
inline core::Real log_ratio(core::Real numerator, core::Real denominator) {
    const auto ratio = numerator / denominator;
    if (std::isnormal(ratio)) {
        return std::log(ratio);
    }
    return std::log(numerator) - std::log(denominator);
}

} // namespace detail

// MN = K/S, MN FWD = K/F(T). The corresponding log coordinates use natural logs.
[[nodiscard]]
inline core::Real convert_strike(
    core::Real value,
    StrikeType from,
    StrikeType to,
    const StrikeContext& context = {}
) {
    const auto source = detail::strike_convention(from);
    const auto target = detail::strike_convention(to);
    detail::validate_strike_coordinate(value, source);
    if (from == to) {
        return value;
    }
    if (!source.logarithmic && value <= 0.0) {
        throw core::InvalidArgumentError("Moneyness requires a positive strike");
    }

    // A ratio and its logarithm share the same reference, which cancels.
    const bool same_reference = source.reference == target.reference;
    const auto base = same_reference ? 1.0 : detail::strike_reference(source.reference, context);
    const auto quote = same_reference ? 1.0 : detail::strike_reference(target.reference, context);
    if (source.logarithmic && target.logarithmic) {
        return value + detail::log_ratio(base, quote);
    }

    const auto linear = source.logarithmic ? std::exp(value) : value;
    const auto absolute = linear * base;
    if (target.logarithmic && std::isnormal(absolute)) {
        return detail::log_ratio(absolute, quote);
    }
    auto result = absolute / quote;
    if (!std::isnormal(linear) || !std::isnormal(absolute)) {
        // Intermediate ratios or strikes can overflow or lose precision near zero.
        const auto log_value = source.logarithmic ? value : std::log(value);
        const auto log_result = log_value + detail::log_ratio(base, quote);
        if (target.logarithmic) {
            return log_result;
        }
        result = std::exp(log_result);
    }
    if (!core::is_finite(result) || result <= 0.0) {
        throw core::NumericalError("Converted strike is outside the representable range");
    }
    return result;
}

} // namespace nexusq::common
