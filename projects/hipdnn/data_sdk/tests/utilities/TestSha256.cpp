// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn_data_sdk/utilities/Sha256.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

/// @file TestSha256.cpp
/// @brief The in-tree SHA-256. UHD fingerprints must agree with Python's `hashlib.sha256`, so the
/// digests are checked against published FIPS 180-4 vectors, not against the implementation.
namespace hipdnn_data_sdk::utilities
{
namespace
{

TEST(TestSha256, MatchesThePublishedVectors)
{
    EXPECT_EQ(sha256Hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(sha256Hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_EQ(sha256Hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    // Many whole blocks ahead of the padded tail.
    EXPECT_EQ(sha256Hex(std::string(1000000, 'a')),
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST(TestSha256, HandlesTheLengthsWherePaddingChangesBlockCount)
{
    // 55 bytes fit the 0x80 marker and 8-byte length in one block; 56 need a second.
    EXPECT_EQ(sha256Hex(std::string(55, 'a')),
              "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318");
    EXPECT_EQ(sha256Hex(std::string(56, 'a')),
              "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
    EXPECT_EQ(sha256Hex(std::string(64, 'a')),
              "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb");
    EXPECT_EQ(sha256Hex(std::string(119, 'a')),
              "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb");
    EXPECT_EQ(sha256Hex(std::string(120, 'a')),
              "2f3d335432c70b580af0e8e1b3674a7c020d683aa5f73aaaedfdc55af904c21c");
}

TEST(TestSha256, TheRawDigestIsTheBigEndianHexDigest)
{
    const auto digest = sha256("abc");
    EXPECT_EQ(digest.front(), 0xbaU);
    EXPECT_EQ(digest.back(), 0xadU);
    EXPECT_EQ(toHex(digest), sha256Hex("abc"));
}

TEST(TestSha256, StreamedChunksGiveTheOneShotDigest)
{
    // Every split point around the 64-byte block and the 56-byte padding boundary, so a chunk
    // that fills, straddles or leaves the internal buffer is covered.
    std::string message;
    for(int i = 0; i < 200; ++i)
    {
        message.push_back(static_cast<char>('a' + i % 26));
    }
    const auto expected = sha256(message);

    for(size_t first = 0; first <= message.size(); ++first)
    {
        for(const size_t second : {size_t{0}, size_t{1}, size_t{55}, size_t{64}, size_t{65}})
        {
            const auto secondEnd = std::min(message.size(), first + second);
            Sha256 hasher;
            hasher.update(std::string_view(message).substr(0, first));
            hasher.update(std::string_view(message).substr(first, secondEnd - first));
            hasher.update(std::string_view(message).substr(secondEnd));
            ASSERT_EQ(hasher.finish(), expected) << "split at " << first << " then " << second;
        }
    }
}

TEST(TestSha256, EmbeddedNulsAreHashedRatherThanTerminating)
{
    // Truncating at a NUL would let two artifacts sharing a prefix hash identically.
    const std::vector<uint8_t> first{'a', 0, 'b'};
    const std::vector<uint8_t> second{'a', 0, 'c'};

    EXPECT_NE(sha256Hex(first.data(), first.size()), sha256Hex(second.data(), second.size()));
    EXPECT_NE(sha256Hex(first.data(), first.size()), sha256Hex("a"));
}

} // namespace
} // namespace hipdnn_data_sdk::utilities
