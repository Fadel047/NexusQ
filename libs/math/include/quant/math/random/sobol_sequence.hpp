
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <quant/core/errors/exceptions.hpp>
#include <quant/core/types/numeric.hpp>

namespace nexusq::math {

class SobolSequence {
public:
    static constexpr core::Size max_dimension = 10;

    explicit SobolSequence(core::Size dimension)
        : dimension_(dimension) {
        if (dimension_ == 0 || dimension_ > max_dimension) {
            throw core::InvalidArgumentError(
                "SobolSequence: dimension must be between 1 and 10"
            );
        }

        initialize_direction_numbers();
    }

    [[nodiscard]]
    std::vector<core::Real> point(core::UInt64 index) const {
        const core::UInt64 gray_code = index ^ (index >> 1);

        std::vector<core::Real> result(dimension_);

        for (core::Size d = 0; d < dimension_; ++d) {
            core::UInt64 coordinate = 0;

            for (core::Size bit = 0; bit < 64; ++bit) {
                if ((gray_code >> bit) & 1ULL) {
                    coordinate ^= directions_[d][bit];
                }
            }

            result[d] =
                static_cast<core::Real>(coordinate >> 11) *
                (1.0 / 9007199254740992.0);
        }

        return result;
    }

    [[nodiscard]]
    std::vector<core::Real> next() {
        if (exhausted_) {
            throw core::InvalidStateError(
                "SobolSequence: sequence index exhausted"
            );
        }

        auto result = point(index_);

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
    core::Size dimension() const noexcept {
        return dimension_;
    }

private:
    struct DirectionParameters {
        unsigned int degree;
        unsigned int coefficient;
        std::array<unsigned int, 5> initial;
    };

    static constexpr std::array<DirectionParameters, 9>
        parameters_{{
            {1, 0, {1, 0, 0, 0, 0}},
            {2, 1, {1, 3, 0, 0, 0}},
            {3, 1, {1, 3, 1, 0, 0}},
            {3, 2, {1, 1, 1, 0, 0}},
            {4, 1, {1, 1, 3, 3, 0}},
            {4, 4, {1, 3, 5, 13, 0}},
            {5, 2, {1, 1, 5, 5, 17}},
            {5, 4, {1, 1, 5, 5, 5}},
            {5, 7, {1, 1, 7, 11, 19}}
        }};

    void initialize_direction_numbers() {
        directions_[0] = {};

        for (core::Size bit = 0; bit < 64; ++bit) {
            directions_[0][bit] =
                core::UInt64{1} << (63 - bit);
        }

        for (core::Size d = 1; d < dimension_; ++d) {
            const auto& p = parameters_[d - 1];

            const unsigned int degree = p.degree;

            for (unsigned int i = 1; i <= degree; ++i) {
                directions_[d][i - 1] =
                    static_cast<core::UInt64>(p.initial[i - 1])
                    << (64 - i);
            }

            for (unsigned int i = degree + 1; i <= 64; ++i) {
                core::UInt64 value =
                    directions_[d][i - degree - 1] ^
                    (directions_[d][i - degree - 1] >> degree);

                for (unsigned int k = 1; k < degree; ++k) {
                    const unsigned int coefficient_bit =
                        degree - 1 - k;

                    if ((p.coefficient >> coefficient_bit) & 1U) {
                        value ^= directions_[d][i - k - 1];
                    }
                }

                directions_[d][i - 1] = value;
            }
        }
    }

    core::Size dimension_;
    std::array<std::array<core::UInt64, 64>, max_dimension>
        directions_{};

    core::UInt64 index_ = 0;
    bool exhausted_ = false;
};

} // namespace nexusq::math
