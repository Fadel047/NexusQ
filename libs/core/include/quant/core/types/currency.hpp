#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>

#include <quant/core/errors/exceptions.hpp>

namespace nexusq::core {

enum class Currency {
    USD, EUR, GBP, JPY, CHF,
    CAD, AUD, NZD, HKD, SGD,
    CNY, CNH, KRW, INR, SEK,
    NOK, DKK, BRL, MXN, ZAR
};

namespace detail {

inline constexpr std::array<std::string_view, 20> currency_codes{
    "USD", "EUR", "GBP", "JPY", "CHF",
    "CAD", "AUD", "NZD", "HKD", "SGD",
    "CNY", "CNH", "KRW", "INR", "SEK",
    "NOK", "DKK", "BRL", "MXN", "ZAR"
};

}

[[nodiscard]] constexpr std::string_view currency_code(
    Currency currency
) {
    const auto index = static_cast<std::size_t>(currency);
    if (index >= detail::currency_codes.size()) {
        throw InvalidArgumentError("Invalid currency");
    }
    return detail::currency_codes[index];
}

[[nodiscard]] constexpr Currency currency_from_code(
    std::string_view code
) {
    const auto it = std::ranges::find(
        detail::currency_codes, code
    );

    if (it == detail::currency_codes.end()) {
        throw InvalidArgumentError("Unsupported currency code");
    }

    return static_cast<Currency>(
        it - detail::currency_codes.begin()
    );
}

} // namespace nexusq::core
