
#include <gtest/gtest.h>

#include <type_traits>
#include <unordered_set>

#include "quant/core/types/numeric.hpp"
#include "quant/core/types/date.hpp"
#include "quant/core/types/time.hpp"
#include "quant/core/types/identifiers.hpp"
#include "quant/core/errors/exceptions.hpp"

using namespace nexusq::core;

TEST(NumericTests, ApproximateComparison) {
    EXPECT_TRUE(approximately_equal(0.1 + 0.2, 0.3));
    EXPECT_FALSE(approximately_equal(0.1, 0.2));}

TEST(DateTests, ValidDate) {
    Date date{2024, 2, 29};

    EXPECT_EQ(date.year(), 2024);
    EXPECT_EQ(date.month(), 2);
    EXPECT_EQ(date.day(), 29);}

TEST(DateTests, InvalidDate) {
    EXPECT_THROW((Date{2025, 2, 29}), std::invalid_argument);}

TEST(TimeTests, ValidTime) {
    Time time{14, 30, 45};

    EXPECT_EQ(time.hour(), 14);
    EXPECT_EQ(time.minute(), 30);
    EXPECT_EQ(time.second(), 45);}

TEST(TimeTests, InvalidTime) {
    EXPECT_THROW((Time{25, 0, 0}), std::invalid_argument);}

TEST(IdentifierTests, StrongTyping) {
    static_assert(!std::is_convertible_v<ModelId, InstrumentId>);

    InstrumentId id{42};
    EXPECT_EQ(id.value(), 42);}

TEST(IdentifierTests, Hashing) {
    std::unordered_set<InstrumentId> ids;

    ids.insert(InstrumentId{42});

    EXPECT_TRUE(ids.contains(InstrumentId{42}));}

TEST(ExceptionTests, Inheritance) {
    EXPECT_THROW(
        throw InvalidArgumentError("Invalid input"),
        NexusQError
    );
}