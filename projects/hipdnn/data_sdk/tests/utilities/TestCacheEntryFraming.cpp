// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn_data_sdk/utilities/cache/CacheEntryFraming.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

/// @file TestCacheEntryFraming.cpp
/// @brief RFC 0026 §8.2: a framed entry is accepted only for the namespace, schema and full key
/// it was written under, and any damage to it is a miss.
namespace hipdnn_data_sdk::utilities::cache
{
namespace
{

const std::vector<uint8_t> KEY = {'k', 'e', 'y', 0, 1, 2};
const std::vector<uint8_t> VALUE = {'c', 'o', 'd', 'e', 0, 0xFF};

std::vector<uint8_t> frame(uint16_t flags = CACHE_ENTRY_PINNED)
{
    const auto framed = frameCacheEntry("plugins/test/code", 3, flags, KEY, VALUE);
    EXPECT_TRUE(framed.has_value());
    return framed.value_or(std::vector<uint8_t>{});
}

TEST(TestCacheEntryFraming, RoundTripsTheValueAndFlags)
{
    const auto framed = frame(CACHE_ENTRY_PINNED | CACHE_ENTRY_REPLACEABLE);
    const auto entry = readFramedCacheEntry(framed, "plugins/test/code", 3, KEY);

    ASSERT_EQ(entry.check, FrameCheck::OK);
    EXPECT_EQ(entry.flags, CACHE_ENTRY_PINNED | CACHE_ENTRY_REPLACEABLE);
    EXPECT_EQ(std::vector<uint8_t>(entry.value.data, entry.value.data + entry.value.size), VALUE);
}

TEST(TestCacheEntryFraming, AnEmptyValueIsAnEntry)
{
    // A negative entry may carry no value at all; it is still a hit.
    const auto framed = frameCacheEntry("ns", 1, CACHE_ENTRY_NEGATIVE, KEY, ConstBytes{});
    ASSERT_TRUE(framed.has_value());
    const auto entry = readFramedCacheEntry(*framed, "ns", 1, KEY);
    EXPECT_EQ(entry.check, FrameCheck::OK);
    EXPECT_EQ(entry.value.size, 0U);
}

TEST(TestCacheEntryFraming, EveryTruncationIsRefused)
{
    const auto framed = frame();
    for(size_t length = 0; length < framed.size(); ++length)
    {
        const auto entry
            = readFramedCacheEntry({framed.data(), length}, "plugins/test/code", 3, KEY);
        EXPECT_NE(entry.check, FrameCheck::OK) << "accepted a frame cut to " << length << " bytes";
    }
}

TEST(TestCacheEntryFraming, EveryFlippedBitIsRefused)
{
    const auto framed = frame();
    for(size_t byte = 0; byte < framed.size(); ++byte)
    {
        for(uint8_t bit = 0; bit < 8; ++bit)
        {
            auto damaged = framed;
            damaged[byte] = static_cast<uint8_t>(damaged[byte] ^ (1U << bit));
            const auto entry = readFramedCacheEntry(damaged, "plugins/test/code", 3, KEY);
            ASSERT_NE(entry.check, FrameCheck::OK) << "byte " << byte << " bit " << int{bit};
        }
    }
}

TEST(TestCacheEntryFraming, TrailingBytesAreRefused)
{
    auto framed = frame();
    framed.push_back(0);
    EXPECT_NE(readFramedCacheEntry(framed, "plugins/test/code", 3, KEY).check, FrameCheck::OK);
}

TEST(TestCacheEntryFraming, AnotherNamespaceSchemaOrKeyIsAMiss)
{
    const auto framed = frame();
    // An intact entry read under a different address, as after a digest collision.
    EXPECT_EQ(readFramedCacheEntry(framed, "plugins/other/code", 3, KEY).check,
              FrameCheck::NAMESPACE_MISMATCH);
    EXPECT_EQ(readFramedCacheEntry(framed, "plugins/test/code", 4, KEY).check,
              FrameCheck::SCHEMA_MISMATCH);
    auto otherKey = KEY;
    otherKey.back() = 3;
    EXPECT_EQ(readFramedCacheEntry(framed, "plugins/test/code", 3, otherKey).check,
              FrameCheck::KEY_MISMATCH);
    // A key that is a prefix of the stored one is not the stored key.
    const std::vector<uint8_t> prefix(KEY.begin(), KEY.end() - 1);
    EXPECT_EQ(readFramedCacheEntry(framed, "plugins/test/code", 3, prefix).check,
              FrameCheck::KEY_MISMATCH);
}

TEST(TestCacheEntryFraming, ForeignBytesAreRefused)
{
    const std::string_view foreign
        = R"({"not": "a cache entry"} padded to more than thirty-two bytes)";
    EXPECT_EQ(readFramedCacheEntry(foreign, "plugins/test/code", 3, KEY).check,
              FrameCheck::BAD_MAGIC);
}

TEST(TestCacheEntryFraming, ANewerFormatIsRefusedNotMisread)
{
    auto damaged = frame();
    damaged[4] = static_cast<uint8_t>(CACHE_FRAME_FORMAT_VERSION + 1);
    // A bit flip in the format field without a matching checksum is damage, not a newer build.
    EXPECT_EQ(readFramedCacheEntry(damaged, "plugins/test/code", 3, KEY).check,
              FrameCheck::BAD_CHECKSUM);
    EXPECT_TRUE(isCorruptFrameCheck(FrameCheck::BAD_CHECKSUM));

    auto newer = std::move(damaged);
    constexpr size_t CHECKSUM_BYTES = std::tuple_size_v<Sha256Digest>;
    const auto checksum = sha256(newer.data(), newer.size() - CHECKSUM_BYTES);
    std::copy(checksum.begin(), checksum.end(), newer.end() - CHECKSUM_BYTES);
    EXPECT_EQ(readFramedCacheEntry(newer, "plugins/test/code", 3, KEY).check,
              FrameCheck::UNSUPPORTED_FORMAT);
    EXPECT_FALSE(isCorruptFrameCheck(FrameCheck::UNSUPPORTED_FORMAT));
}

TEST(TestCacheEntryFraming, AnUnknownFlagIsRefusedNotMisread)
{
    // An intact entry from a newer build that defines another flag, such as a compressed value.
    // The writer refuses to frame it here, so build the frame by hand and fix up its checksum.
    auto framed = frame();
    constexpr size_t FLAGS_OFFSET = 6;
    constexpr uint16_t NEWER_FLAG = 1U << 3U;
    framed[FLAGS_OFFSET] = static_cast<uint8_t>(framed[FLAGS_OFFSET] | NEWER_FLAG);
    constexpr size_t CHECKSUM_BYTES = std::tuple_size_v<Sha256Digest>;
    const auto checksum = sha256(framed.data(), framed.size() - CHECKSUM_BYTES);
    std::copy(checksum.begin(), checksum.end(), framed.end() - CHECKSUM_BYTES);

    EXPECT_EQ(readFramedCacheEntry(framed, "plugins/test/code", 3, KEY).check,
              FrameCheck::UNSUPPORTED_FLAGS);
    EXPECT_FALSE(isCorruptFrameCheck(FrameCheck::UNSUPPORTED_FLAGS));
    EXPECT_FALSE(isCorruptFrameCheck(FrameCheck::OK));
    EXPECT_TRUE(isCorruptFrameCheck(FrameCheck::TRUNCATED));
    EXPECT_TRUE(isCorruptFrameCheck(FrameCheck::BAD_MAGIC));
    EXPECT_TRUE(isCorruptFrameCheck(FrameCheck::NAMESPACE_MISMATCH));
    EXPECT_TRUE(isCorruptFrameCheck(FrameCheck::SCHEMA_MISMATCH));
    EXPECT_TRUE(isCorruptFrameCheck(FrameCheck::KEY_MISMATCH));
}

TEST(TestCacheEntryFraming, AnUnknownFlagIsNotFramed)
{
    EXPECT_FALSE(frameCacheEntry("ns", 1, static_cast<uint16_t>(1U << 3U), KEY, VALUE).has_value());
}

TEST(TestCacheEntryFraming, AnOversizedNamespaceIsNotFramed)
{
    const std::string huge(70000, 'n');
    EXPECT_FALSE(frameCacheEntry(huge, 1, CACHE_ENTRY_FLAGS_NONE, KEY, VALUE).has_value());
}

TEST(TestCacheEntryFraming, TheDigestSeparatesEveryAddressField)
{
    const std::vector<uint8_t> c = {'c'};
    const std::vector<uint8_t> bc = {'b', 'c'};
    // Moving bytes between the namespace and the key must change the address.
    EXPECT_NE(cacheEntryDigest("ab", 1, c), cacheEntryDigest("a", 1, bc));
    EXPECT_NE(cacheEntryDigest("ns", 1, KEY), cacheEntryDigest("ns", 2, KEY));
    EXPECT_EQ(cacheEntryDigest("ns", 1, KEY), cacheEntryDigest("ns", 1, KEY));
}

TEST(TestCacheEntryFraming, ParsingWithoutTheKeyReturnsEveryFieldOfAWholeEntry)
{
    // Publish and import read entries without knowing their keys (RFC 0026 §8.6).
    const auto framed = frame(CACHE_ENTRY_PINNED | CACHE_ENTRY_REPLACEABLE);
    const auto fields = parseFramedCacheEntry(framed);
    ASSERT_EQ(fields.check, FrameCheck::OK);
    EXPECT_EQ(fields.flags, CACHE_ENTRY_PINNED | CACHE_ENTRY_REPLACEABLE);
    EXPECT_EQ(fields.schemaVersion, 3U);
    EXPECT_EQ(fields.nameSpace, "plugins/test/code");
    EXPECT_EQ(std::vector<uint8_t>(fields.key.data, fields.key.data + fields.key.size), KEY);
    EXPECT_EQ(std::vector<uint8_t>(fields.value.data, fields.value.data + fields.value.size),
              VALUE);

    // The last value byte, just before the 32-byte checksum.
    auto damaged = framed;
    damaged[damaged.size() - 33] ^= 0x10U;
    EXPECT_EQ(parseFramedCacheEntry(damaged).check, FrameCheck::BAD_CHECKSUM);
    EXPECT_EQ(parseFramedCacheEntry(ConstBytes(framed.data(), framed.size() - 1)).check,
              FrameCheck::TRUNCATED);
}

} // namespace
} // namespace hipdnn_data_sdk::utilities::cache
