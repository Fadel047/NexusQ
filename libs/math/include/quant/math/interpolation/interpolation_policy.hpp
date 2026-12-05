
#pragma once

namespace nexusq::math {

enum class ExtrapolationPolicy {
    None,
    Flat,
    Linear
};

enum class FlatInterpolationMethod {
    Left,
    Right
};

} // namespace nexusq::math
