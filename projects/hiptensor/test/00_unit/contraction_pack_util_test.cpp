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

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "contraction/contraction_pack_util.hpp"

namespace
{
    using hiptensor::isPackedLayout;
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

TEST(ContractionPackUtilTest, PackedLayoutsAreDetected)
{
    // Column-major and row-major packed tensors, and a packed tensor whose padding modes carry
    // arbitrary strides (they move no element).
    EXPECT_TRUE(isPackedLayout(normalizedLengths(12, 8), normalizedStrides(1, 12)));
    EXPECT_TRUE(isPackedLayout(normalizedLengths(12, 8), normalizedStrides(8, 1)));
    EXPECT_TRUE(isPackedLayout({12, 1, 8}, {1, 999, 12}));

    // Padded, non-unit inner stride, and overlapping modes.
    EXPECT_FALSE(isPackedLayout(normalizedLengths(12, 8), normalizedStrides(1, 15)));
    EXPECT_FALSE(isPackedLayout(normalizedLengths(12, 8), normalizedStrides(2, 29)));
    EXPECT_FALSE(isPackedLayout({2, 2, 2}, {1, 1, 5}));
}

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
