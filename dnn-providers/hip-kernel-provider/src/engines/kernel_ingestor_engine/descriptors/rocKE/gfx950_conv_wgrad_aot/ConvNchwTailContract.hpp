// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

/// @file ConvNchwTailContract.hpp
/// The launch contract of ConvNchwTail (ConvNchwTail.cpp), shared by the kernel and by the
/// conv AOT native packs (packs/ConvNchwTranspose.hpp) that launch it.
///
/// ConvNchwTail ends a convolution whose kernels leave fp32 partial sums of an NHWC output
/// in the workspace (a split-K or split-C fold, a two-stage wgrad cast) and whose graph
/// holds that output NCHW: it sums the partials, casts them to the output's 16-bit type and
/// stores them transposed into the graph's tensor, in one launch instead of a fold/cast and
/// an output transpose. Matrix b of the output is row-major [rows][cols] in each of the
/// @c slabs slabs of the source (slab s at s * slabStride elements, matrix b at
/// (b / perGroup) * groupStride + (b % perGroup) * batchStride elements) and is stored as
/// [cols][rows] at b * rows * cols elements of the destination. The slabs are summed in
/// order, the first one as the initial value (the order of the fold and cast kernels it
/// replaces), and the sum is rounded to nearest even. Its only argument is Args by value.
namespace hkp_conv_nchw_tail
{

/// The threads of one block.
constexpr int32_t BLOCK_THREADS = 256;
/// Output elements each thread owns at most; a block's tile is at most
/// BLOCK_THREADS * ELEMENTS_PER_THREAD elements.
constexpr int32_t ELEMENTS_PER_THREAD = 2;
constexpr int32_t TILE_ELEMENTS = BLOCK_THREADS * ELEMENTS_PER_THREAD;
/// The LDS tile in 16-bit elements: a tile at an odd line pitch (at most twice its lines).
constexpr int32_t LDS_ELEMENTS = 2 * TILE_ELEMENTS;

struct Args
{
    const float* src;
    void* dst;
    int64_t slabStride;
    int64_t groupStride;
    int64_t batchStride;
    int32_t slabs;
    int32_t batch;
    int32_t rows;
    int32_t cols;
    int32_t perGroup;
    /// The block tile: tileRows x tileCols elements of a matrix, tileRows * tileCols at most
    /// TILE_ELEMENTS; tilesRows x tilesCols tiles per matrix, one block each.
    int32_t tileRows;
    int32_t tileCols;
    int32_t tilesRows;
    int32_t tilesCols;
    /// 0: fp16 output, 1: bf16 output.
    int32_t bf16;
};

static_assert(sizeof(Args) == 80, "conv NCHW tail launch ABI");

} // namespace hkp_conv_nchw_tail
