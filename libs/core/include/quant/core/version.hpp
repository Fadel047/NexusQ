#pragma once

namespace nexusq::core {

inline constexpr int version_major = 0;
inline constexpr int version_minor = 1;
inline constexpr int version_patch = 0;

} // namespace nexusq::core

// Keep the original version names available to existing consumers.
namespace quant {
using nexusq::core::version_major;
using nexusq::core::version_minor;
using nexusq::core::version_patch;
} // namespace quant
