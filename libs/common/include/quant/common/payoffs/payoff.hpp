#pragma once

#include <concepts>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::common {

enum class OptionType {
    Call,
    Put
};

// A scalar, terminal-state payoff usable by generic pricing engines.
template <typename T>
concept Payoff = requires(const T& payoff, core::Real underlying) {
    { payoff(underlying) } -> std::convertible_to<core::Real>;
};

namespace detail {

inline void validate_option_type(OptionType type) {
    if (type != OptionType::Call && type != OptionType::Put) {
        throw core::InvalidArgumentError("Invalid option type");
    }
}

inline void validate_strike(core::Real strike) {
    if (!core::is_finite(strike)) {
        throw core::InvalidArgumentError("Strike must be finite");
    }
}

inline void validate_underlying(core::Real underlying) {
    if (!core::is_finite(underlying)) {
        throw core::InvalidArgumentError(
            "Underlying value must be finite"
        );
    }
}

// Strict exercise: a digital pays nothing at the strike.
[[nodiscard]]
inline bool is_in_the_money(
    OptionType type,
    core::Real underlying,
    core::Real strike
) noexcept {
    return type == OptionType::Call
        ? underlying > strike
        : underlying < strike;
}

[[nodiscard]]
inline core::Real checked_payoff(core::Real value) {
    if (!core::is_finite(value)) {
        throw core::NumericalError("Payoff is non-finite");
    }

    return value;
}
} // namespace detail

} // namespace nexusq::common