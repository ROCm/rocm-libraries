/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

// The layout helpers of the complex contractions, which decompose each tensor into packed real
// and imaginary buffers. The strides below are normalized as normalizeTensorModes builds them:
// six M (or N) modes then six K modes, padded with modes of extent 1 that copy the stride of the
// mode before them.

#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "contraction/contraction_pack_util.hpp"

namespace
{
    using hiptensor::makeStridedLayoutMap;
    using hiptensor::packedStridesFor;

    // A rank-2 tensor X[i,j] of extents (I, J) in the normalized form: mode i first in the
    // first group, mode j first in the second group, both groups padded to six modes.
    std::vector<int32_t> normalizedLengths(int32_t I, int32_t J)
    {
        return {I, 1, 1, 1, 1, 1, J, 1, 1, 1, 1, 1};
    }
    std::vector<int32_t> normalizedStrides(int32_t strideI, int32_t strideJ)
    {
        return {strideI,
                strideI,
                strideI,
                strideI,
                strideI,
                strideI,
                strideJ,
                strideJ,
                strideJ,
                strideJ,
                strideJ,
                strideJ};
    }

    // The kernels find the contiguous mode of each group from the stride of its last mode.
    int32_t lastStrideOfFirstGroup(std::vector<int32_t> const& strides)
    {
        return strides[5];
    }
    int32_t lastStrideOfSecondGroup(std::vector<int32_t> const& strides)
    {
        return strides[11];
    }
} // namespace

TEST(ContractionPackUtilTest, PackedStridesAreKept)
{
    auto const lengths = normalizedLengths(12, 8);
    auto const strides = normalizedStrides(8, 1);
    EXPECT_EQ(packedStridesFor(lengths, strides), strides);
}

// A padded column-major tensor: the first group is contiguous, and stays so when packed.
TEST(ContractionPackUtilTest, PaddedLeadingStrideKeepsContiguousFirstGroup)
{
    auto const packed = packedStridesFor(normalizedLengths(12, 8), normalizedStrides(1, 15));
    EXPECT_EQ(packed, normalizedStrides(1, 12));
    EXPECT_EQ(lastStrideOfFirstGroup(packed), 1);
}

// A padded row-major tensor: the second group is contiguous, and stays so when packed.
TEST(ContractionPackUtilTest, PaddedRowMajorKeepsContiguousSecondGroup)
{
    auto const packed = packedStridesFor(normalizedLengths(12, 8), normalizedStrides(13, 1));
    EXPECT_EQ(packed, normalizedStrides(8, 1));
    EXPECT_EQ(lastStrideOfSecondGroup(packed), 1);
}

// A non-unit stride of the fastest mode becomes a unit stride.
TEST(ContractionPackUtilTest, NonUnitInnerStrideBecomesContiguous)
{
    auto const packed = packedStridesFor(normalizedLengths(12, 8), normalizedStrides(2, 29));
    EXPECT_EQ(packed, normalizedStrides(1, 12));
}

// A leading mode of extent 1 has no mode before it: it takes the unit stride.
TEST(ContractionPackUtilTest, LeadingModeOfExtentOne)
{
    EXPECT_EQ(packedStridesFor({1, 12, 8}, {7, 1, 20}), (std::vector<int32_t>{1, 1, 12}));
}

// The map keeps only the modes of extent greater than 1, and is the identity only between two
// equal layouts.
TEST(ContractionPackUtilTest, LayoutMapDropsModesOfExtentOne)
{
    auto const lengths = normalizedLengths(12, 8);
    auto const user    = normalizedStrides(1, 15);
    auto const packed  = packedStridesFor(lengths, user);

    auto const map = makeStridedLayoutMap<12>(lengths, user, packed);
    EXPECT_FALSE(map.mIdentity);
    ASSERT_EQ(map.mRank, 2);
    EXPECT_EQ(map.mLengths[0], 12);
    EXPECT_EQ(map.mLengths[1], 8);
    EXPECT_EQ(map.mSrcStrides[0], 1);
    EXPECT_EQ(map.mSrcStrides[1], 15);
    EXPECT_EQ(map.mDstStrides[0], 1);
    EXPECT_EQ(map.mDstStrides[1], 12);

    EXPECT_TRUE((makeStridedLayoutMap<12>(lengths, packed, packed).mIdentity));
}

// The map enumerates its modes in increasing order of their destination strides, so adjacent
// threads write adjacent elements of a padded row-major tensor (and read adjacent ones).
TEST(ContractionPackUtilTest, LayoutMapEnumeratesByDestinationStride)
{
    auto const lengths = normalizedLengths(64, 1024);
    auto const user    = normalizedStrides(1032, 1);
    auto const packed  = packedStridesFor(lengths, user);
    EXPECT_EQ(packed, normalizedStrides(1024, 1));

    auto const map = makeStridedLayoutMap<12>(lengths, user, packed);
    ASSERT_EQ(map.mRank, 2);
    EXPECT_EQ(map.mLengths[0], 1024);
    EXPECT_EQ(map.mSrcStrides[0], 1);
    EXPECT_EQ(map.mDstStrides[0], 1);
    EXPECT_EQ(map.mLengths[1], 64);
    EXPECT_EQ(map.mSrcStrides[1], 1032);
    EXPECT_EQ(map.mDstStrides[1], 1024);
}

// The offsets of a map visit every element of both layouts exactly once, and an element's source
// offset is its offset in the source layout given the indices of its modes: here a rank-4
// tensor with two modes of extent greater than 1 in each group, padding between them, and modes
// of extent 1 between them.
TEST(ContractionPackUtilTest, LayoutMapOffsetsVisitEveryElementOnce)
{
    std::vector<int32_t> const lengths = {3, 1, 5, 1, 1, 1, 4, 2, 1, 1, 1, 1};
    std::vector<int32_t> const user    = {7, 7, 1, 1, 1, 1, 160, 23, 23, 23, 23, 23};
    auto const                 packed  = packedStridesFor(lengths, user);
    auto const                 map     = makeStridedLayoutMap<12>(lengths, user, packed);
    ASSERT_FALSE(map.mIdentity);
    ASSERT_EQ(map.mRank, 4);

    // The user offset of every element, from the indices of its four modes of extent above 1.
    std::set<int64_t> userOffsets;
    for(int64_t i0 = 0; i0 < 3; i0++)
        for(int64_t i2 = 0; i2 < 5; i2++)
            for(int64_t i6 = 0; i6 < 4; i6++)
                for(int64_t i7 = 0; i7 < 2; i7++)
                    userOffsets.insert(i0 * 7 + i2 * 1 + i6 * 160 + i7 * 23);
    ASSERT_EQ(userOffsets.size(), 120u);

    std::set<int64_t> srcSeen, dstSeen;
    for(int32_t idx = 0; idx < 120; idx++)
    {
        int64_t src = -1, dst = -1;
        map.offsets(idx, src, dst);
        EXPECT_TRUE(userOffsets.count(src)) << "index " << idx << " reads offset " << src;
        EXPECT_TRUE(srcSeen.insert(src).second) << "offset " << src << " read twice";
        EXPECT_TRUE(dstSeen.insert(dst).second) << "offset " << dst << " written twice";
    }
    // The packed layout fills [0, 120) exactly.
    ASSERT_EQ(dstSeen.size(), 120u);
    EXPECT_EQ(*dstSeen.begin(), 0);
    EXPECT_EQ(*dstSeen.rbegin(), 119);

    // Adjacent indices write adjacent elements (the map enumerates by destination stride).
    for(int32_t idx = 0; idx + 1 < 120; idx++)
    {
        int64_t src0, dst0, src1, dst1;
        map.offsets(idx, src0, dst0);
        map.offsets(idx + 1, src1, dst1);
        EXPECT_EQ(dst1, dst0 + 1) << "index " << idx;
    }

    // An element keeps its indices: the packed offset of the element at a user offset is that
    // of the same mode indices in the packed layout.
    for(int32_t idx = 0; idx < 120; idx++)
    {
        int64_t src, dst;
        map.offsets(idx, src, dst);
        // Recover the indices from the user offset: each user stride (1, 7, 23, 160) exceeds
        // the span of the modes with smaller strides, so the remainders peel them off in turn.
        int64_t const i6 = src / 160;
        int64_t const r7 = src % 160;
        int64_t const i7 = r7 / 23;
        int64_t const r0 = r7 % 23;
        int64_t const i0 = r0 / 7;
        int64_t const i2 = r0 % 7;
        EXPECT_EQ(dst, i0 * packed[0] + i2 * packed[2] + i6 * packed[6] + i7 * packed[7])
            << "index " << idx;
    }
}

// The identity map gives both offsets equal to the linear index.
TEST(ContractionPackUtilTest, IdentityMapOffsetsAreTheIndex)
{
    auto const lengths = normalizedLengths(12, 8);
    auto const packed  = normalizedStrides(1, 12);
    auto const map     = makeStridedLayoutMap<12>(lengths, packed, packed);
    ASSERT_TRUE(map.mIdentity);
    for(int32_t idx = 0; idx < 96; idx++)
    {
        int64_t src, dst;
        map.offsets(idx, src, dst);
        EXPECT_EQ(src, idx);
        EXPECT_EQ(dst, idx);
    }
}
