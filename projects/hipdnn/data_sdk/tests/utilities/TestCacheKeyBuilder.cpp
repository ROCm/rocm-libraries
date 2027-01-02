// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn_data_sdk/utilities/cache/CacheKeyBuilder.hpp>

#include <gtest/gtest.h>

/// @file TestCacheKeyBuilder.cpp
/// @brief RFC 0026 §7.1: different field lists and schema tags never give the same key, and
/// integers encode in fixed-width little-endian order.
namespace hipdnn_data_sdk::utilities::cache
{
namespace
{

TEST(TestCacheKeyBuilder, FieldBoundariesAreUnambiguous)
{
    const auto split1 = CacheKeyBuilder("schema.v1").addString("ab").addString("c").take();
    const auto split2 = CacheKeyBuilder("schema.v1").addString("a").addString("bc").take();
    const auto joined = CacheKeyBuilder("schema.v1").addString("abc").take();
    EXPECT_NE(split1, split2);
    EXPECT_NE(split1, joined);
    // An empty field is still a field.
    EXPECT_NE(CacheKeyBuilder("schema.v1").addString("").take(),
              CacheKeyBuilder("schema.v1").take());
}

TEST(TestCacheKeyBuilder, TheSchemaTagIsPartOfTheKey)
{
    EXPECT_NE(CacheKeyBuilder("schema.v1").addString("x").take(),
              CacheKeyBuilder("schema.v2").addString("x").take());
}

TEST(TestCacheKeyBuilder, IntegersAreFixedWidthLittleEndian)
{
    const auto key = CacheKeyBuilder("t").addUnsigned(0x0102).take();
    // Tag "t" framed (8 + 1 bytes), then the field length 8 and the value.
    ASSERT_EQ(key.size(), 9U + 8U + 8U);
    EXPECT_EQ(key[17], 0x02);
    EXPECT_EQ(key[18], 0x01);
    EXPECT_EQ(key[24], 0x00);
}

} // namespace
} // namespace hipdnn_data_sdk::utilities::cache
