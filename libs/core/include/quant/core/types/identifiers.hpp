
#pragma once

#include <cstdint>
#include <compare>
#include <functional>

namespace nexusq::core {

template <typename Tag>
class Identifier {
public:
    using ValueType = std::uint64_t;

    explicit constexpr Identifier(ValueType value) noexcept
        : value_(value) {}

    [[nodiscard]]
    constexpr ValueType value() const noexcept {
        return value_;
    }

    friend constexpr auto operator<=>(
        const Identifier&,
        const Identifier&
    ) = default;

private:
    ValueType value_;
};

struct InstrumentTag;
struct ModelTag;
struct TradeTag;
struct PortfolioTag;
struct CounterpartyTag;

using InstrumentId  = Identifier<InstrumentTag>;
using ModelId       = Identifier<ModelTag>;
using TradeId       = Identifier<TradeTag>;
using PortfolioId   = Identifier<PortfolioTag>;
using CounterpartyId = Identifier<CounterpartyTag>;

} // namespace nexusq::core

namespace std {

template <typename Tag>
struct hash<nexusq::core::Identifier<Tag>> {
    size_t operator()(
        const nexusq::core::Identifier<Tag>& id
    ) const noexcept {
        return hash<std::uint64_t>{}(id.value());
    }
};

} // namespace std
