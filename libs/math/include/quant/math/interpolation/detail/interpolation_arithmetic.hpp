#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::math::detail {

[[nodiscard]]
inline core::Real checked_interpolation(core::Real value) {
    if (!std::isfinite(value)) {
        throw core::NumericalError("Non-finite interpolation result");
    }
    return value;
}

[[nodiscard]]
inline core::Real interpolation_weight(
    core::Real value, core::Real left, core::Real right
) {
    const auto offset = value - left;
    const auto width = right - left;
    if (std::isfinite(offset) && std::isfinite(width)) {
        return checked_interpolation(offset / width);
    }

    // Halving before subtraction keeps opposite extremes representable.
    return checked_interpolation(
        (0.5 * value - 0.5 * left) / (0.5 * right - 0.5 * left)
    );
}

// Leave headroom for cubic coefficients and their intermediate products.
// A power of two preserves the original knots exactly on rescaling.
[[nodiscard]]
inline core::Real normalize_cubic_data(
    std::vector<core::Real>& data, core::Real magnitude
) {
    if (magnitude == 0.0) {
        return 1.0;
    }

    const int exponent = std::ilogb(magnitude);
    constexpr int limit = std::numeric_limits<core::Real>::max_exponent / 4;
    const int shift = exponent - std::clamp(exponent, -limit, limit);
    if (shift == 0) {
        return 1.0;
    }

    const auto scale = std::scalbn(1.0, shift);
    for (auto& value : data) {
        const auto scaled = value / scale;
        if (scaled * scale != value) {
            throw core::NumericalError("Loss of precision scaling cubic data");
        }
        value = scaled;
    }
    return scale;
}

} // namespace nexusq::math::detail
