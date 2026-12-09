// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only unit tests for generateMXInput (mxDataGen.cpp) with K along the stored columns
// (non-transposed A, transposed B). Scale blocks run along K in both orientations, so such an
// operand is the transpose of the same operand stored with K along the rows: the same codes and
// reference values, and the scales (mn, kBlock) at kBlock * MN + mn instead of
// mn * kBlocks + kBlock. A partial trailing K block gets its own scale. The GFX950 and GFX1250
// swizzles start from those natural scales.
// See README.md in this directory for the HostUnit/smoke_ naming.

#if HIPBLASLT_ENABLE_MXDATAGENERATOR

#include "mxDataGen.hpp"

#include <mxDataGenerator/PreSwizzle.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace
{
    constexpr uint8_t kUnwritten = 0xA5;
    constexpr size_t  kSlack     = 64;

    size_t elementBits(hipDataType type)
    {
        if(type == HIP_R_6F_E2M3 || type == HIP_R_6F_E3M2)
            return 6;
        if(type == static_cast<hipDataType>(HIP_R_4F_E2M1))
            return 4;
        return 8;
    }

    size_t packedBytes(size_t elements, size_t bits)
    {
        return (elements * bits + 7) / 8;
    }

    uint8_t codeAt(std::vector<uint8_t> const& packed, size_t idx, size_t bits)
    {
        size_t const bit  = idx * bits;
        uint16_t     word = packed[bit / 8];
        if(bit / 8 + 1 < packed.size())
            word |= uint16_t(packed[bit / 8 + 1]) << 8;
        return uint8_t((word >> (bit % 8)) & ((1u << bits) - 1));
    }

    size_t unwrittenFrom(std::vector<uint8_t> const& bytes, size_t from)
    {
        size_t written = 0;
        for(size_t i = from; i < bytes.size(); i++)
            written += bytes[i] != kUnwritten;
        return written;
    }

    struct Operand
    {
        std::vector<uint8_t> data;
        std::vector<uint8_t> scale;
        std::vector<float>   ref;
    };

    // A or B with mn free elements and k reduction elements, stored with K along the rows
    // (transposed A, non-transposed B) or along the columns, at leading dimension ld. Scales get
    // room for maxScales and kSlack unwritten bytes past them.
    Operand generate(hipDataType   type,
                     hipDataType   scaleType,
                     char const*   method,
                     bool          isMatrixA,
                     bool          kAlongRows,
                     uint64_t      mn,
                     uint64_t      k,
                     uint64_t      ld,
                     int           block,
                     size_t        maxScales,
                     MXScaleLayout layout = MXScaleLayout::None)
    {
        uint64_t const rows = kAlongRows ? k : mn;
        uint64_t const cols = kAlongRows ? mn : k;
        size_t const   bits = elementBits(type);
        Operand        o;
        o.data.assign(packedBytes(ld * (cols - 1) + rows, bits) + kSlack, kUnwritten);
        o.scale.assign(maxScales + kSlack, kUnwritten);
        o.ref = generateMXInput(type,
                                scaleType,
                                o.data.data(),
                                o.scale.data(),
                                rows,
                                cols,
                                ld,
                                /*isTranspose=*/isMatrixA == kAlongRows,
                                isMatrixA ? block : 1,
                                isMatrixA ? 1 : block,
                                isMatrixA,
                                layout,
                                method,
                                -1.0f,
                                1.0f,
                                "",
                                /*seedIndex=*/isMatrixA ? 0 : 1);
        return o;
    }

    bool sameFloat(float a, float b)
    {
        return a == b || (std::isnan(a) && std::isnan(b));
    }
}

// Every random-draw method, and a constant one: the K-along-columns operand, also at a padded leading dimension, is
// the transpose of the K-along-rows one, element for element, reference for reference and scale
// for scale, with exactly mn * ceil(k / block) scales written. Shapes include partial K blocks
// (k = 33, 17, 130) and MN that is not a multiple of the block (40, 16, 33).
TEST(HostUnitMXDataGenKAlongColumns, smoke_IsTheTransposeOfTheKAlongRowsOperand)
{
    struct Shape
    {
        uint64_t mn, k;
    };
    struct Type
    {
        hipDataType data, scale;
        int         block;
    };
    Shape const shapes[]  = {{64, 33}, {16, 17}, {40, 128}, {48, 128}, {33, 130}, {64, 64}};
    Type const  types[]   = {{HIP_R_8F_E4M3, HIP_R_8U, 32},
                             {HIP_R_8F_E5M2, HIP_R_8U, 32},
                             {HIP_R_6F_E2M3, HIP_R_8U, 32},
                             {HIP_R_6F_E3M2, HIP_R_8U, 32},
                             {static_cast<hipDataType>(HIP_R_4F_E2M1), HIP_R_8U, 32},
                             {static_cast<hipDataType>(HIP_R_4F_E2M1), HIP_R_8F_E4M3, 16}};
    char const* methods[] = {"hpl",
                             "norm_dist",
                             "rand_int",
                             "uniform_low_precision",
                             "trig_float",
                             "integer_exact",
                             "maf2_0",
                             "maf2_0_unit_scale",
                             "maf2_1",
                             "Ones"};
    for(Type t : types)
        for(char const* method : methods)
            for(Shape s : shapes)
                for(bool isMatrixA : {true, false})
                    for(uint64_t pad : {uint64_t(0), uint64_t(8)})
                    {
                        std::string const m    = method;
                        size_t const      bits = elementBits(t.data);
                        if(m == "integer_exact" && bits == 4)
                            continue; // integer_exact has no FP4 row
                        if(m == "maf2_0_unit_scale" && bits == 6)
                            continue; // unit scale has no FP6 row
                        SCOPED_TRACE(m + " type " + std::to_string(int(t.data)) + " scale "
                                     + std::to_string(int(t.scale)) + " mn " + std::to_string(s.mn)
                                     + " k " + std::to_string(s.k) + (isMatrixA ? " A" : " B")
                                     + " ld +" + std::to_string(pad));
                        size_t const   kBlocks = (s.k + t.block - 1) / t.block;
                        size_t const   scales  = s.mn * kBlocks;
                        uint64_t const ld      = s.mn + pad;
                        Operand const  kRows   = generate(t.data,
                                                       t.scale,
                                                       method,
                                                       isMatrixA,
                                                       true,
                                                       s.mn,
                                                       s.k,
                                                       s.k,
                                                       t.block,
                                                       scales);
                        Operand const  kCols   = generate(t.data,
                                                       t.scale,
                                                       method,
                                                       isMatrixA,
                                                       false,
                                                       s.mn,
                                                       s.k,
                                                       ld,
                                                       t.block,
                                                       scales);

                        ASSERT_EQ(unwrittenFrom(kRows.scale, scales), 0u);
                        ASSERT_EQ(unwrittenFrom(kCols.scale, scales), 0u)
                            << "scales written past the " << scales << " the operand has";
                        size_t const extent = ld * (s.k - 1) + s.mn;
                        ASSERT_EQ(unwrittenFrom(kCols.data, packedBytes(extent, bits)), 0u);
                        ASSERT_EQ(kCols.ref.size(), ld * s.k);

                        for(size_t mn = 0; mn < s.mn; mn++)
                            for(size_t b = 0; b < kBlocks; b++)
                                ASSERT_EQ(kCols.scale[b * s.mn + mn], kRows.scale[mn * kBlocks + b])
                                    << "scale (" << mn << ", " << b << ")";
                        for(size_t k = 0; k < s.k; k++)
                            for(size_t mn = 0; mn < ld; mn++)
                            {
                                size_t const at = k * ld + mn;
                                if(at >= extent)
                                    break; // the last column's padding is not allocated
                                if(mn >= s.mn)
                                {
                                    ASSERT_EQ(codeAt(kCols.data, at, bits), 0u)
                                        << "padding (" << mn << ", " << k << ")";
                                    ASSERT_EQ(kCols.ref[at], 0.0f);
                                    continue;
                                }
                                size_t const from = mn * s.k + k;
                                ASSERT_EQ(codeAt(kCols.data, at, bits),
                                          codeAt(kRows.data, from, bits))
                                    << "element (" << mn << ", " << k << ")";
                                ASSERT_TRUE(sameFloat(kCols.ref[at], kRows.ref[from]))
                                    << "reference (" << mn << ", " << k << "): " << kCols.ref[at]
                                    << " vs " << kRows.ref[from];
                            }
                    }
}

// RowIndex and ColIndex describe the stored matrix in either orientation: every stored row holds
// one value under RowIndex and every stored column one value under ColIndex, while the other
// direction varies. With K along the columns the generator runs on the transposed shape, so the
// two patterns trade places there.
TEST(HostUnitMXDataGenKAlongColumns, smoke_RowAndColumnIndicesDescribeTheStoredMatrix)
{
    uint64_t const mn = 40, k = 64;
    for(char const* method : {"RowIndex", "ColIndex"})
        for(bool isMatrixA : {true, false})
            for(bool kAlongRows : {true, false})
            {
                SCOPED_TRACE(std::string(method) + (isMatrixA ? " A" : " B")
                             + (kAlongRows ? " K rows" : " K cols"));
                uint64_t const rows = kAlongRows ? k : mn;
                uint64_t const cols = kAlongRows ? mn : k;
                Operand const  o    = generate(HIP_R_8F_E4M3,
                                           HIP_R_8U,
                                           method,
                                           isMatrixA,
                                           kAlongRows,
                                           mn,
                                           k,
                                           rows,
                                           32,
                                           mn * (k / 32));
                ASSERT_EQ(o.ref.size(), rows * cols);
                bool const byRow  = std::string(method) == "RowIndex";
                bool       varies = false;
                for(size_t c = 0; c < cols; c++)
                    for(size_t r = 0; r < rows; r++)
                    {
                        float const v      = o.ref[c * rows + r];
                        float const anchor = byRow ? o.ref[r] : o.ref[c * rows];
                        ASSERT_TRUE(sameFloat(v, anchor)) << "element (" << r << ", " << c << ")";
                        varies |= !sameFloat(v, o.ref[0]);
                    }
                EXPECT_TRUE(varies) << method << " gave one value for the whole matrix";
            }
}

// GFX950 swizzle of a partial K block with K along the columns (64 x 33 FP4 A, the
// Block_32_UE8M0_32_8_EXT format): the swizzle receives the [MN][K block] scales, so the output
// equals preSwizzleScalesGFX950 of the K-along-rows operand's natural scales, and fills exactly
// roundUp(64, 32) * roundUp(2, 8) bytes.
TEST(HostUnitMXDataGenKAlongColumns, smoke_Gfx950SwizzlesAPartialKBlock)
{
    uint64_t const    mn = 64, k = 33;
    size_t const      kBlocks = 2;
    size_t const      padded  = DGen::preSwizzleScalesGFX950PaddedSize(mn, kBlocks);
    hipDataType const fp4     = static_cast<hipDataType>(HIP_R_4F_E2M1);
    for(bool isMatrixA : {true, false})
        for(char const* method : {"hpl", "maf2_0", "maf2_1"})
        {
            SCOPED_TRACE(std::string(method) + (isMatrixA ? " A" : " B"));
            Operand const natural
                = generate(fp4, HIP_R_8U, method, isMatrixA, true, mn, k, k, 32, mn * kBlocks);
            Operand const              swizzled = generate(fp4,
                                              HIP_R_8U,
                                              method,
                                              isMatrixA,
                                              false,
                                              mn,
                                              k,
                                              mn,
                                              32,
                                              padded,
                                              MXScaleLayout::GFX950);
            std::vector<uint8_t> const mnMajor(natural.scale.begin(),
                                               natural.scale.begin() + mn * kBlocks);
            std::vector<uint8_t> const expected
                = DGen::preSwizzleScalesGFX950(mnMajor, {size_t(mn), kBlocks});
            ASSERT_EQ(expected.size(), padded);
            EXPECT_EQ(unwrittenFrom(swizzled.scale, padded), 0u);
            for(size_t i = 0; i < padded; i++)
                ASSERT_EQ(swizzled.scale[i], expected[i]) << "swizzled scale " << i;
        }
}

// GFX1250 swizzle: one lane's scale register holds the dimk = 128 / block K blocks of a WMMA K
// step, so in either orientation scale (mn, kBlock) lands at
// (kBlock / dimk) * MN * dimk + mn * dimk + kBlock % dimk, and the output fills
// MN * roundUp(K blocks, dimk) bytes with zero padding.
TEST(HostUnitMXDataGenKAlongColumns, smoke_Gfx1250SwizzleGroupsKBlocks)
{
    struct Shape
    {
        uint64_t mn, k;
    };
    for(char const* method : {"maf2_0", "maf2_1"})
        for(Shape s : {Shape{40, 64}, Shape{64, 33}, Shape{128, 512}})
            for(bool isMatrixA : {true, false})
                for(bool kAlongRows : {true, false})
                {
                    SCOPED_TRACE(std::string(method) + " mn " + std::to_string(s.mn) + " k "
                                 + std::to_string(s.k) + (isMatrixA ? " A" : " B")
                                 + (kAlongRows ? " K rows" : " K cols"));
                    size_t const   block    = 32;
                    size_t const   dimk     = 128 / block;
                    size_t const   kBlocks  = (s.k + block - 1) / block;
                    size_t const   padded   = s.mn * ((kBlocks + dimk - 1) / dimk * dimk);
                    uint64_t const ld       = kAlongRows ? s.k : s.mn;
                    Operand const  natural  = generate(HIP_R_8F_E4M3,
                                                     HIP_R_8U,
                                                     method,
                                                     isMatrixA,
                                                     kAlongRows,
                                                     s.mn,
                                                     s.k,
                                                     ld,
                                                     block,
                                                     s.mn * kBlocks);
                    Operand const  swizzled = generate(HIP_R_8F_E4M3,
                                                      HIP_R_8U,
                                                      method,
                                                      isMatrixA,
                                                      kAlongRows,
                                                      s.mn,
                                                      s.k,
                                                      ld,
                                                      block,
                                                      padded,
                                                      MXScaleLayout::GFX1250);
                    // Natural scales are [MN][K block] with K along the rows, [K block][MN] with K
                    // along the columns; padding scales are zero.
                    std::vector<uint8_t> expected(padded, 0);
                    for(size_t mn = 0; mn < s.mn; mn++)
                        for(size_t kb = 0; kb < kBlocks; kb++)
                            expected[(kb / dimk) * s.mn * dimk + mn * dimk + kb % dimk]
                                = natural.scale[kAlongRows ? mn * kBlocks + kb : kb * s.mn + mn];
                    EXPECT_EQ(unwrittenFrom(swizzled.scale, padded), 0u);
                    for(size_t i = 0; i < padded; i++)
                        ASSERT_EQ(swizzled.scale[i], expected[i]) << "swizzled scale " << i;
                }
}

#endif // HIPBLASLT_ENABLE_MXDATAGENERATOR
