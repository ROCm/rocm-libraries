// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

enum class MXScaleLayout
{
    None    = 0,
    GFX950  = 1,
    GFX1250 = 2,
    // 128-row by 4-K-block tiles (Block_32_UE8M0_128_4_EXT); K-contiguous operands only.
    Tile128x4 = 3,
};

#include "hipblaslt_scaling_format.hpp"
#include <cstdint>
#include <string_view>

MXScaleLayout mxScaleLayoutForArchName(std::string_view archName);

// Maps a block-scaling format and device arch to the client scale swizzle layout.
// Only Block_32_UE8M0_32_8_EXT uses GFX950 swizzle and only Block_32_UE8M0_128_4_EXT
// uses Tile128x4; gfx1250 uses GFX1250 for other block formats; everything else, including
// Block_32x32_UE8M0_EXT on every arch, stays natural-packed (None) because generateMXInputA32x32
// builds its own layout.
MXScaleLayout mxScaleLayoutForFormat(hipblaslt_scaling_format scalingFormat,
                                     std::string_view       archName);

// integer_exact MX elements are integers of magnitude at most kIntegerExactMXMaxElement, and their
// E8M0 scales at most kIntegerExactMXMaxScale, so each product of a dequantized A and B element is
// an integer of magnitude at most kIntegerExactMXMaxProduct. K of them bound every partial sum of
// D, in any summation order. fp32 holds every integer below 2^24 exactly, so the device and the
// host reference agree exactly while K * kIntegerExactMXMaxProduct < 2^24, that is K < 262144.
constexpr int     kIntegerExactMXMaxElement = 2;
constexpr int     kIntegerExactMXMaxScale   = 4;
constexpr int64_t kIntegerExactMXMaxProduct = int64_t(kIntegerExactMXMaxElement)
                                              * kIntegerExactMXMaxScale * kIntegerExactMXMaxElement
                                              * kIntegerExactMXMaxScale;
constexpr int64_t kIntegerExactMXExactLimit = int64_t(1) << 24;

constexpr int64_t integerExactMXSumBound(int64_t K)
{
    return K * kIntegerExactMXMaxProduct;
}

#if HIPBLASLT_ENABLE_MXDATAGENERATOR

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-export.h>
#include <hipblaslt/hipblaslt-types.h>
#include <stdint.h>

#include <vector>

// The seedIndex of A (isMatrixA) or B in batch `batch`: abc + 3 * batch, abc = 0 for A and 1 for
// B. A broadcast matrix (batch stride 0) is one matrix, so every batch takes batch 0's index and
// regenerates the same data, scales and reference.
inline uint32_t mxSeedIndex(bool isMatrixA, int64_t batch, int64_t batchStride)
{
    return static_cast<uint32_t>((isMatrixA ? 0 : 1) + 3 * (batchStride == 0 ? 0 : batch));
}

// seedIndex (mxSeedIndex) salts the maf2_0 seed and, for maf1_0,
// picks sin (A) or cos (B) and the batch's index offset batch * row * col; every other
// initMethod uses one fixed seed for all matrices and batches.
// integer_exact supports fp8 and fp6 data.
// Scale blocks always run along K, and a partial trailing K block gets its own scale, so the
// unswizzled output holds MN * ceil(K / block) scales: (mn, kBlock) at mn * kBlocks + kBlock with
// K along the stored rows (transposed A or non-transposed B), at kBlock * MN + mn with K along
// the stored columns (non-transposed A or transposed B). The GFX950 and GFX1250 swizzles both read
// [MN][K block] (mn * kBlocks + kBlock) in both orientations, so the GFX1250 swizzle groups
// 128 / block K blocks per MN element either way.
// Data and scales are generated from the logical dense dimensions, then data
// and reference values are placed at the requested leading dimension with zero padding. The
// leading dimension must be at least the stored row count, and non-positive dimensions throw
// before writing.
// With returnReference false the returned dequantized reference vector is not built, and
// an empty vector is returned; the data and scale bytes written are the same either way.
// Decoupled scale initialization can still use internal floats to generate those bytes.
std::vector<float> generateMXInput(hipDataType            dataType,
                                   hipDataType            scaleType,
                                   void*                  data,
                                   void*                  scale,
                                   uint64_t               row,
                                   uint64_t               col,
                                   uint64_t               stride,
                                   bool                   isTranspose,
                                   int const              scaleBlockRowSize,
                                   int const              scaleBlockColSize,
                                   bool                   isMatrixA,
                                   MXScaleLayout          scaleLayout = MXScaleLayout::None,
                                   std::string_view const initMethod  = "Bounded",
                                   float                  min_val     = -1.0f,
                                   float                  max_val     = 1.0f,
                                   std::string_view const scaleInitMethod = "",
                                   uint32_t               seedIndex       = 0,
                                   bool                   returnReference = true);

// Byte position of K block kb in the 32x32 A scale: within each group of 8 K blocks the order is
// [S0,S4,S1,S5,S2,S6,S3,S7], so one lane group reads the scales of its two MFMA K steps (K blocks
// c and 4 + c) as the adjacent bytes 2c and 2c + 1.
constexpr int64_t mxScale32x32SwizzledKb(int64_t kb)
{
    return (kb & ~int64_t(7)) + 2 * (kb % 4) + (kb % 8) / 4;
}

// A (K by M, K contiguous, lda == K) for the 32x32 A scale mode: one E8M0 scale per 32 rows of M
// and 32 K elements, written to `scale` as the [ceil(M / 32)][K blocks padded to 8] byte matrix
// with zero padding, in which the 8 K blocks of every 8-byte group are interleaved by MFMA K step
// (see mxScale32x32SwizzledKb). Elements are generated like the 32x1 scale and then requantized
// against the largest scale of the existing rows of each 32-row group, so the returned dense
// reference (index k + m * K) holds exactly the values the kernel computes with. Only fp8 E4M3 is
// supported; M may be any positive value.
std::vector<float> generateMXInputA32x32(hipDataType      dataType,
                                         void*            data,
                                         void*            scale,
                                         uint64_t         k,
                                         uint64_t         m,
                                         std::string_view initMethod,
                                         uint32_t         seedIndex);

// generateMXInput emits scales packed for the unpadded data K, but setMXScaleA/B
// on gfx950 pad ceil(K/mxBlock) up to a multiple of 8. K-fast layouts need this
// in-place restride before scale swizzle / H2D (see tensile DataInitialization).
void restrideMXScaleBufferKFast(uint8_t* buffer,
                                size_t   compactFreeDim,
                                size_t   compactKBlocks,
                                size_t   paddedKBlocks,
                                size_t   elemBytes);

void applyMXScaleLayoutInPlace(uint8_t*      scale,
                               size_t        scaleElemCount,
                               MXScaleLayout scaleLayout,
                               size_t        slowDim,
                               size_t        fastDim,
                               size_t        mxBlock);

// Permute the compact scale emitted by generateMXInput with MXScaleLayout::None.
// rows and cols describe the logical data matrix. kIsRows is true for transposed A
// and non-transposed B.
std::vector<uint8_t> swizzleScaleGFX950(std::vector<uint8_t> const& scaleBytes,
                                       size_t                     rows,
                                       size_t                     cols,
                                       bool                       kIsRows,
                                       size_t                     mxBlock);

#endif
