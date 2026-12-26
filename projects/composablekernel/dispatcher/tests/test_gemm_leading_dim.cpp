// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/// Unit tests for the leading-dimension handling of the single-problem GEMM ctypes
/// libraries (bindings/ctypes/gemm_leading_dim.hpp). Host-only: no kernel is launched.

#include "gemm_leading_dim.hpp"
#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

constexpr bool kRowMajor = true;
constexpr bool kColMajor = false;

} // anonymous namespace

TEST(GemmLeadingDimTest, PackedOperand)
{
    GemmOperandSpan span;
    ASSERT_TRUE(resolve_gemm_operand(4, 8, kRowMajor, 0, 2, span));
    EXPECT_EQ(span.stride, 8);
    EXPECT_EQ(span.inner, 8);
    EXPECT_EQ(span.outer, 4);
    EXPECT_EQ(span.bytes, 4u * 8u * 2u);
    EXPECT_TRUE(span.packed());

    // A ColumnMajor operand is contiguous along its rows.
    ASSERT_TRUE(resolve_gemm_operand(4, 8, kColMajor, 0, 2, span));
    EXPECT_EQ(span.stride, 4);
    EXPECT_EQ(span.inner, 4);
    EXPECT_EQ(span.outer, 8);
    EXPECT_EQ(span.bytes, 4u * 8u * 2u);
    EXPECT_TRUE(span.packed());
}

TEST(GemmLeadingDimTest, NonPositiveStrideSelectsPacked)
{
    GemmOperandSpan span;
    ASSERT_TRUE(resolve_gemm_operand(4, 8, kRowMajor, -3, 2, span));
    EXPECT_TRUE(span.packed());
    EXPECT_EQ(span.bytes, 4u * 8u * 2u);
}

TEST(GemmLeadingDimTest, StridedOperandSpansLastRowOnly)
{
    // The buffer ends with the last row: (outer - 1) * stride + inner elements.
    GemmOperandSpan span;
    ASSERT_TRUE(resolve_gemm_operand(4, 8, kRowMajor, 10, 2, span));
    EXPECT_EQ(span.stride, 10);
    EXPECT_FALSE(span.packed());
    EXPECT_EQ(span.bytes, (3u * 10u + 8u) * 2u);

    ASSERT_TRUE(resolve_gemm_operand(4, 8, kColMajor, 6, 4, span));
    EXPECT_EQ(span.stride, 6);
    EXPECT_EQ(span.inner, 4);
    EXPECT_EQ(span.outer, 8);
    EXPECT_EQ(span.bytes, (7u * 6u + 4u) * 4u);

    // Rows of 3535 padded to 3584, and an 8960-wide view of a 50112-wide buffer.
    ASSERT_TRUE(resolve_gemm_operand(100, 3535, kRowMajor, 3584, 2, span));
    EXPECT_EQ(span.bytes, (99u * 3584u + 3535u) * 2u);
    ASSERT_TRUE(resolve_gemm_operand(7, 8960, kRowMajor, 50112, 2, span));
    EXPECT_EQ(span.bytes, (6u * 50112u + 8960u) * 2u);
}

TEST(GemmLeadingDimTest, StrideEqualToInnerExtentIsPacked)
{
    GemmOperandSpan span;
    ASSERT_TRUE(resolve_gemm_operand(4, 8, kRowMajor, 8, 2, span));
    EXPECT_TRUE(span.packed());
}

TEST(GemmLeadingDimTest, RejectsInvalidOperands)
{
    GemmOperandSpan span;
    // Shorter than a row: consecutive rows would overlap.
    EXPECT_FALSE(resolve_gemm_operand(4, 8, kRowMajor, 7, 2, span));
    EXPECT_FALSE(resolve_gemm_operand(4, 8, kColMajor, 3, 2, span));
    // The kernel carries a leading dimension as int32.
    const std::int64_t int32_max = (std::int64_t{1} << 31) - 1;
    EXPECT_TRUE(resolve_gemm_operand(4, 8, kRowMajor, int32_max, 2, span));
    EXPECT_FALSE(resolve_gemm_operand(4, 8, kRowMajor, int32_max + 1, 2, span));
    // Empty operands.
    EXPECT_FALSE(resolve_gemm_operand(0, 8, kRowMajor, 0, 2, span));
    EXPECT_FALSE(resolve_gemm_operand(4, -1, kRowMajor, 0, 2, span));
    // Buffer size overflows size_t.
    const std::int64_t huge = std::int64_t{1} << 62;
    EXPECT_FALSE(resolve_gemm_operand(huge, huge, kRowMajor, 0, 8, span));
}

TEST(GemmLeadingDimTest, CopyLeavesDestinationGapsUntouched)
{
    GemmOperandSpan span;
    ASSERT_TRUE(resolve_gemm_operand(3, 4, kRowMajor, 6, sizeof(int), span));
    const std::size_t count = span.bytes / sizeof(int);
    ASSERT_EQ(count, 2u * 6u + 4u);

    std::vector<int> src(count);
    std::vector<int> dst(count, -7);
    for(std::size_t i = 0; i < count; ++i)
        src[i] = static_cast<int>(100 + i);

    copy_gemm_operand(dst.data(), src.data(), span, sizeof(int));

    for(std::size_t i = 0; i < count; ++i)
    {
        const bool in_row = (i % 6) < 4;
        EXPECT_EQ(dst[i], in_row ? src[i] : -7) << "element " << i;
    }
}

TEST(GemmLeadingDimTest, CopyOfPackedOperandCopiesEverything)
{
    GemmOperandSpan span;
    ASSERT_TRUE(resolve_gemm_operand(3, 4, kRowMajor, 0, sizeof(int), span));
    const std::vector<int> src(12, 5);
    std::vector<int> dst(12, 0);

    copy_gemm_operand(dst.data(), src.data(), span, sizeof(int));

    EXPECT_EQ(dst, src);
}
