
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <cstdint>


namespace nexusq::core {

using Real    = double;
using Integer = std::int64_t;
using Size    = std::size_t;
using Index   = std::ptrdiff_t;
using UInt64 = std::uint64_t;

namespace constants {

inline constexpr Real pi = 3.14159265358979323846;
inline constexpr Real e  = 2.71828182845904523536;

inline constexpr Real machine_epsilon =
    std::numeric_limits<Real>::epsilon();

inline constexpr Real infinity =
    std::numeric_limits<Real>::infinity();

inline constexpr Real quiet_nan =
    std::numeric_limits<Real>::quiet_NaN();

} // namespace constants

[[nodiscard]]
inline bool is_finite(Real value) noexcept {
    return std::isfinite(value);
}

[[nodiscard]]
inline bool approximately_equal(
    Real lhs,
    Real rhs,
    Real tolerance = 1e-12
) noexcept {
    if (lhs == rhs) {
        return true;
    }

    if (!is_finite(lhs) || !is_finite(rhs) || tolerance < 0.0) {
        return false;
    }

    return std::abs(lhs - rhs) <=
           tolerance * std::max({Real{1.0}, std::abs(lhs), std::abs(rhs)});
}

} // namespace nexusq::core
