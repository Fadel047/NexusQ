
#pragma once

#include <cmath>
#include <limits>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::math {

class VanDerCorputSequence {
public:
    explicit VanDerCorputSequence(core::Size base = 2)
        : base_(base) {
        if (base_ < 2) {
            throw core::InvalidArgumentError(
                "VanDerCorputSequence: base must be at least 2"
            );
        }
    }

    [[nodiscard]]
    core::Real at(core::UInt64 index) const {
        core::Real result = 0.0;
        core::Real factor =
            1.0 / static_cast<core::Real>(base_);

        while (index > 0) {
            const core::Size digit =
                static_cast<core::Size>(index % base_);

            result += static_cast<core::Real>(digit) * factor;

            index /= base_;
            factor /= static_cast<core::Real>(base_);
        }

        return result < 1.0
            ? result
            : std::nextafter(1.0, 0.0);
    }

    [[nodiscard]]
    core::Real next() {
        if (exhausted_) {
            throw core::InvalidStateError(
                "VanDerCorputSequence: sequence index exhausted"
            );
        }

        const core::Real result = at(index_);

        if (index_ == std::numeric_limits<core::UInt64>::max()) {
            exhausted_ = true;
        } else {
            ++index_;
        }

        return result;
    }

    void reset() noexcept {
        index_ = 0;
        exhausted_ = false;
    }

    [[nodiscard]]
    core::Size base() const noexcept {
        return base_;
    }

private:
    core::Size base_;
    core::UInt64 index_ = 0;
    bool exhausted_ = false;
};

} // namespace nexusq::math
