// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "hipblaslt_datatype2string.hpp"

#include <gtest/gtest.h>

namespace
{
    TEST(ScaleBufferSize, smoke_RocrollerLayoutRequiresKAlongRows)
    {
        // An NT operand has M or N rows and K columns. The preswizzled layout
        // accepts it; the rocRoller layout expects the TN orientation and debug
        // builds must reject this misuse.
        for(bool rocroller : {false, true})
        {
            SCOPED_TRACE(rocroller);
            EXPECT_EQ(
                blockScaleBufferSize(
                    256, 1, hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT, true, rocroller),
                256);
            EXPECT_EQ(
                blockScaleBufferSize(
                    1, 256, hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT, false, rocroller),
                256);
        }
        for(auto format : {hipblaslt_scaling_format::Block_32_UE8M0,
                           hipblaslt_scaling_format::Block_32_UE4M3,
                           hipblaslt_scaling_format::Block_32_UE5M3,
                           hipblaslt_scaling_format::Block_16_UE8M0,
                           hipblaslt_scaling_format::Block_16_UE4M3,
                           hipblaslt_scaling_format::Block_16_UE5M3})
        {
            SCOPED_TRACE(static_cast<int>(format));
            EXPECT_EQ(blockScaleBufferSize(256, 1, format, true, true),
                      blockSize(format) == 32 ? 256 : 512);
            // The alternate layout still accepts K along columns: one M or N element by the
            // K blocks padded to 128 / block.
            EXPECT_EQ(blockScaleBufferSize(1, 256, format, false, false),
                      blockSize(format) == 32 ? 8 : 16);
            EXPECT_DEBUG_DEATH(blockScaleBufferSize(1, 256, format, false, true),
                               "require K along the rows");
        }
    }

    TEST(ScaleBufferSize, smoke_PreswizzledPaddingDoesNotDependOnRocroller)
    {
        struct Case
        {
            int64_t k;
            int64_t mn;
            size_t  expected;
        };
        // The raw TN operand has K rows and M or N columns. Check both sides
        // of the 32-column and eight-scale-row boundaries, including empty work.
        Case const cases[] = {{0, 1, 0},
                              {256, 0, 0},
                              {32, 1, 256},
                              {224, 1, 256},
                              {255, 1, 256},
                              {256, 1, 256},
                              {256, 31, 256},
                              {256, 32, 256},
                              {256, 33, 512},
                              {257, 1, 512},
                              {288, 1, 512},
                              {288, 33, 1024}};

        for(auto const& c : cases)
        {
            SCOPED_TRACE(::testing::Message() << "K=" << c.k << ", M/N=" << c.mn);
            for(bool rocroller : {false, true})
            {
                SCOPED_TRACE(rocroller);
                EXPECT_EQ(blockScaleBufferSize(c.k,
                                               c.mn,
                                               hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT,
                                               true,
                                               rocroller),
                          c.expected);
                // The non-TN operand stores the same scales, so it needs the same bytes.
                EXPECT_EQ(blockScaleBufferSize(c.mn,
                                               c.k,
                                               hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT,
                                               false,
                                               rocroller),
                          c.expected);
            }
        }
    }

    // The generator gives a partial trailing K block its own scale, so the default layout
    // counts ceil(K / block) K blocks and pads them to 128 / block, the gfx1250 swizzle's group,
    // in either orientation. Rounding K down sized K = 17 along the columns at 0 bytes, and
    // padding MN instead undersized the swizzle (16 bytes for the 64 it writes at M 16, K 17).
    TEST(ScaleBufferSize, smoke_PartialKBlockHasItsOwnScale)
    {
        auto const format = hipblaslt_scaling_format::Block_32_UE8M0;
        // K along the columns: MN by ceil(K / 32) K blocks padded to 4.
        EXPECT_EQ(blockScaleBufferSize(16, 17, format, false, false), 64u);
        EXPECT_EQ(blockScaleBufferSize(3, 33, format, false, false), 12u);
        EXPECT_EQ(blockScaleBufferSize(64, 33, format, false, false), 256u);
        // K along the rows: MN by ceil(K / 32) K blocks padded to 4.
        EXPECT_EQ(blockScaleBufferSize(17, 16, format, true, false), 64u);
        EXPECT_EQ(blockScaleBufferSize(129, 2, format, true, false), 16u);
    }

    // One byte per 32 rows of M and 32 K elements, K blocks padded to a multiple of 8; rocRoller
    // never changes it.
    TEST(ScaleBufferSize, smoke_Block32x32IsADenseMBlockByPaddedKBlockMatrix)
    {
        hipblaslt_scaling_format const format = hipblaslt_scaling_format::Block_32x32_UE8M0_EXT;
        EXPECT_EQ(blockSize(format), 32);
        EXPECT_TRUE(isBlockScaling(format));
        EXPECT_EQ(scaleDataType(format), HIP_R_8F_UE8M0);
        EXPECT_STREQ(mxScaleFormatName(format), "UE8M0");
        // dataRow = K, dataCol = M.
        for(bool rocroller : {false, true})
        {
            SCOPED_TRACE(rocroller);
            EXPECT_EQ(blockScaleBufferSize(288, 96, format, true, rocroller), 48u);
            EXPECT_EQ(blockScaleBufferSize(32, 32, format, true, rocroller), 8u);
            EXPECT_EQ(blockScaleBufferSize(256, 64, format, true, rocroller), 16u);
            EXPECT_EQ(blockScaleBufferSize(4128, 128, format, true, rocroller), 544u);
            // A partial last K block still takes a whole scale: ceil(300 / 32) = 10, padded to 16.
            EXPECT_EQ(blockScaleBufferSize(300, 96, format, true, rocroller), 48u);
        }
    }

    TEST(ScaleBufferSize, smoke_OtherFormatsKeepTheirExistingPadding)
    {
        for(auto format : {hipblaslt_scaling_format::Block_32_UE8M0,
                           hipblaslt_scaling_format::Block_32_UE4M3,
                           hipblaslt_scaling_format::Block_32_UE5M3})
        {
            SCOPED_TRACE(static_cast<int>(format));
            EXPECT_EQ(blockScaleBufferSize(128, 3, format, true, false), 12);
            EXPECT_EQ(blockScaleBufferSize(3, 128, format, false, false), 12);
            EXPECT_EQ(blockScaleBufferSize(128, 3, format, true, true), 256);
        }
        for(auto format : {hipblaslt_scaling_format::Block_16_UE8M0,
                           hipblaslt_scaling_format::Block_16_UE4M3,
                           hipblaslt_scaling_format::Block_16_UE5M3})
        {
            SCOPED_TRACE(static_cast<int>(format));
            EXPECT_EQ(blockScaleBufferSize(128, 3, format, true, false), 24);
            EXPECT_EQ(blockScaleBufferSize(3, 128, format, false, false), 24);
            EXPECT_EQ(blockScaleBufferSize(128, 3, format, true, true), 256);
        }
        {
            // One scale per 128 elements along K already fills the 128-element K step of the
            // scaled WMMA (dimk = 1), so neither dimension is padded: K = 256 gives two
            // K blocks for each of the 3 rows or columns.
            auto const format = hipblaslt_scaling_format::Block_128_UE8M0;
            EXPECT_EQ(blockScaleBufferSize(256, 3, format, true, false), 6);
            EXPECT_EQ(blockScaleBufferSize(3, 256, format, false, false), 6);
        }
    }
}
