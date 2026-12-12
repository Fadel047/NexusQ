
#pragma once

#include <chrono>
#include <compare>

#include <quant/core/errors/exceptions.hpp>

namespace nexusq::core {

class Time {
public:
    using Duration = std::chrono::seconds;

    Time(unsigned hour, unsigned minute, unsigned second = 0)
        : value_(make_duration(hour, minute, second)) {}

    [[nodiscard]] unsigned hour() const noexcept {
        return static_cast<unsigned>(
            std::chrono::hh_mm_ss<Duration>{value_}.hours().count()
        );
    }

    [[nodiscard]] unsigned minute() const noexcept {
        return static_cast<unsigned>(
            std::chrono::hh_mm_ss<Duration>{value_}.minutes().count()
        );
    }

    [[nodiscard]] unsigned second() const noexcept {
        return static_cast<unsigned>(
            std::chrono::hh_mm_ss<Duration>{value_}.seconds().count()
        );
    }

    [[nodiscard]] Duration to_duration() const noexcept {
        return value_;
    }

    friend auto operator<=>(const Time&, const Time&) = default;

private:
    static Duration make_duration(
        unsigned hour,
        unsigned minute,
        unsigned second
    ) {
        if (hour > 23 || minute > 59 || second > 59) {
            throw InvalidArgumentError("Invalid time");
        }

        return std::chrono::hours{hour}
             + std::chrono::minutes{minute}
             + std::chrono::seconds{second};
    }

    Duration value_;
};

} // namespace nexusq::core
