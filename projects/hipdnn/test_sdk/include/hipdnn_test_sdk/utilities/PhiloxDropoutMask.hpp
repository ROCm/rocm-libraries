// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace hipdnn_test_sdk::utilities
{

/// The words of one Philox4x32 output block.
using PhiloxWords = std::array<uint32_t, 4>;

/// Philox4x32 with @p rounds rounds over counter @p counter and key (@p key0, @p key1).
inline PhiloxWords philox4x32(PhiloxWords counter, uint32_t key0, uint32_t key1, int rounds = 10)
{
    constexpr uint64_t MULTIPLIER_0 = 0xD2511F53U;
    constexpr uint64_t MULTIPLIER_1 = 0xCD9E8D57U;
    constexpr uint32_t WEYL_0 = 0x9E3779B9U;
    constexpr uint32_t WEYL_1 = 0xBB67AE85U;
    for(int round = 0; round < rounds; ++round)
    {
        const uint64_t product0 = MULTIPLIER_0 * counter[0];
        const uint64_t product1 = MULTIPLIER_1 * counter[2];
        counter = {static_cast<uint32_t>(product1 >> 32) ^ counter[1] ^ key0,
                   static_cast<uint32_t>(product1),
                   static_cast<uint32_t>(product0 >> 32) ^ counter[3] ^ key1,
                   static_cast<uint32_t>(product0)};
        key0 += WEYL_0;
        key1 += WEYL_1;
    }
    return counter;
}

/// The four words of counter @p counter under @p seed: the counter's low and high 32 bits in
/// c0 and c1, c2 = c3 = 0, the seed's low and high 32 bits as the key.
inline PhiloxWords philoxWordsAt(uint64_t seed, uint64_t counter)
{
    return philox4x32(
        {static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32), 0U, 0U},
        static_cast<uint32_t>(seed),
        static_cast<uint32_t>(seed >> 32));
}

/// The keep threshold of drop probability @p p: an element is kept iff its word, read as
/// int32, is greater. The f32 expression `(p - 0.5) * 2^32` truncated toward zero, clamped to
/// int32.
inline int32_t philoxDropoutThreshold(float p)
{
    const float scaled = (p - 0.5F) * 4294967296.0F;
    if(!(scaled < 2147483648.0F))
    {
        return std::numeric_limits<int32_t>::max();
    }
    if(!(scaled > -2147483648.0F))
    {
        return std::numeric_limits<int32_t>::min();
    }
    return static_cast<int32_t>(scaled);
}

/// The extents a Philox keep mask is drawn over: the mask is [batch, heads, seqLenQ, seqLenKv],
/// heads being the query heads. seqLenQ and seqLenKv are the graph's declared extents
/// (dims[2] of Q and K).
struct PhiloxMaskShape
{
    int64_t batch = 1;
    int64_t heads = 1;
    int64_t seqLenQ = 1;
    int64_t seqLenKv = 1;
};

/// The counter that holds element (b, h, i, j): offset + ((b * heads + h) * seqLenQ + i) *
/// ceil(seqLenKv / 4) + j / 4, the products in 64 bits.
inline uint64_t philoxCounterOf(
    uint64_t offset, const PhiloxMaskShape& shape, int64_t b, int64_t h, int64_t i, int64_t j)
{
    const auto rowStride = static_cast<uint64_t>((shape.seqLenKv + 3) / 4);
    const auto plane
        = static_cast<uint64_t>(b) * static_cast<uint64_t>(shape.heads) + static_cast<uint64_t>(h);
    return offset
           + (plane * static_cast<uint64_t>(shape.seqLenQ) + static_cast<uint64_t>(i)) * rowStride
           + static_cast<uint64_t>(j / 4);
}

/// Whether element (b, h, i, j) is kept at drop probability @p p: word j mod 4 of its counter,
/// read as int32, exceeds philoxDropoutThreshold(p).
inline bool philoxKeeps(uint64_t seed,
                        uint64_t offset,
                        float p,
                        const PhiloxMaskShape& shape,
                        int64_t b,
                        int64_t h,
                        int64_t i,
                        int64_t j)
{
    const auto words = philoxWordsAt(seed, philoxCounterOf(offset, shape, b, h, i, j));
    return static_cast<int32_t>(words[static_cast<size_t>(j % 4)]) > philoxDropoutThreshold(p);
}

/// Fills @p mask, packed row-major [batch, heads, seqLenQ, seqLenKv], with 1.0F for a kept
/// element and 0.0F for a dropped one.
inline void fillPhiloxKeepMask(
    float* mask, uint64_t seed, uint64_t offset, float p, const PhiloxMaskShape& shape)
{
    const auto threshold = philoxDropoutThreshold(p);
    const int64_t groups = (shape.seqLenKv + 3) / 4;
    size_t out = 0;
    for(int64_t b = 0; b < shape.batch; ++b)
    {
        for(int64_t h = 0; h < shape.heads; ++h)
        {
            for(int64_t i = 0; i < shape.seqLenQ; ++i)
            {
                const auto rowCounter = philoxCounterOf(offset, shape, b, h, i, 0);
                for(int64_t g = 0; g < groups; ++g)
                {
                    const auto words = philoxWordsAt(seed, rowCounter + static_cast<uint64_t>(g));
                    for(int64_t r = 0; r < 4 && 4 * g + r < shape.seqLenKv; ++r)
                    {
                        mask[out++]
                            = static_cast<int32_t>(words[static_cast<size_t>(r)]) > threshold
                                  ? 1.0F
                                  : 0.0F;
                    }
                }
            }
        }
    }
}

} // namespace hipdnn_test_sdk::utilities
