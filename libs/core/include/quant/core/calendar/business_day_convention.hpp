#pragma once

namespace nexusq::core {

enum class BusinessDayConvention {
    Unadjusted,
    Following,
    ModifiedFollowing,
    Preceding,
    ModifiedPreceding
};

} // namespace nexusq::core