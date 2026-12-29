// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include "ConvNchwTransposeContract.hpp"

/// @file ConvNchwPrepContract.hpp
/// The launch contract of the ConvNchwPrep kernels (ConvNchwPrep.cpp), shared by the
/// kernels and by the conv AOT native packs (packs/ConvNchwTranspose.hpp) that launch them.
///
/// ConvNchwTranspose16U8 is one more transpose shape of the ConvNchwTranspose16* family
/// (same arguments, same grid as the TILE shape): a TILE x TILE tile moved with 16-byte
/// vectors whatever rows and cols are. Each tile line is read or written as the aligned
/// 8-element slots that cover it; a slot wholly inside the line is one 16-byte access, a
/// partial slot is written element by element (a load of a partial slot stays within the
/// 16-byte granule of an element of the tensor). It needs 16-byte aligned src and dst; on
/// other pointers it runs element by element.
///
/// ConvNchwPrep runs up to MAX_TASKS independent tasks of a convolution's preparation in
/// one launch, each on its own range of workgroups (no workgroup waits for another): an
/// NCHW transpose of any shipped shape and width, a zero fill, or the copy of up to
/// TABLE_WORDS words carried in the argument block (a dgrad record table), or the flipped,
/// channel-swapped copy of a filter (FLIP_SWAP). Its only argument is Args by value.
namespace hkp_conv_nchw_prep
{

/// The threads of one block (every kind of task).
constexpr int32_t BLOCK_THREADS = 256;
/// Tasks one launch carries.
constexpr int32_t MAX_TASKS = 4;
/// Table words one launch carries; the argument block stays within 4 KiB.
constexpr int32_t TABLE_WORDS = 960;
/// The shape value (pipeline "tile_u") of ConvNchwTranspose16U8, after the contract's
/// TILE / NARROW_COLS / NARROW_ROWS.
constexpr int32_t SHAPE_TILE_U = 3;
/// The shape value (pipeline "tile_u_tall") of ConvNchwTranspose16U8Tall: the 16-byte tile
/// TALL_ROWS rows by TILE columns, for a transpose whose output lines (rows long) are not
/// 16-byte aligned: a longer output run per line leaves fewer partial slots.
constexpr int32_t SHAPE_TILE_U_TALL = 4;
constexpr int32_t TALL_ROWS = 256;
/// The 8-element slots one TILE line spans at most.
constexpr int32_t SLOTS_PER_LINE = hkp_conv_nchw_transpose::TILE / 8 + 1;
/// The bytes one unit of a ZERO task clears (one 16-byte store).
constexpr int32_t ZERO_UNIT_BYTES = 16;

/// Task::variant of a TRANSPOSE task: transpose shape @p shape (Shape, SHAPE_TILE_U) at
/// vector width @p width (below 16) of its global loads and stores, in elements.
constexpr int32_t taskVariant(int32_t shape, int32_t width)
{
    return shape * 16 + width;
}
constexpr int32_t taskVariant(hkp_conv_nchw_transpose::Shape shape, int32_t width)
{
    return taskVariant(static_cast<int32_t>(shape), width);
}

enum class Kind : int32_t
{
    NONE = 0,
    /// src -> dst, transpose (batch, rows, cols) at variant = taskVariant(shape, width), on
    /// blocksX * zcount workgroups (x = local % blocksX walks the shape's grid, z = local /
    /// blocksX walks the batch by zcount).
    TRANSPOSE = 1,
    /// dst zeroed: rows ZERO_UNIT_BYTES-byte units, then cols trailing bytes.
    ZERO = 2,
    /// dst[0, rows) = Args::words[0, rows).
    TABLE = 3,
    /// A dgrad filter as the filter of the forward problem over dY: the graph's KCYX
    /// (batch = K, rows = C, cols = Y*X, 16-bit elements) into [C][Y*X][K] with the taps
    /// reversed, dst[(c * cols + t) * batch + k] = src[(k * rows + c) * cols + cols - 1 - t],
    /// grid-strided over the task's own workgroup range (blockEnd - begin; blocksX and zcount
    /// are unused, except blocksX > 0: the K rows from blocksX up are zero, the source holding
    /// that many only). variant 1: the source is the NHWC filter KYXC,
    /// dst[(c * cols + t) * batch + k] = src[(k * cols + cols - 1 - t) * rows + c].
    FLIP_SWAP = 4,
    /// A 16-bit input zero-padded along its channels, then transposed: src [batch][rows][cols]
    /// into dst [batch][cols][variant] (variant >= rows channels, the extra ones zero), grid-
    /// strided over the task's own workgroup range; the element count stays within i32.
    PAD_TRANSPOSE = 5,
};

struct Task
{
    const void* src;
    void* dst;
    int32_t kind;
    int32_t variant;
    int32_t batch;
    int32_t rows;
    int32_t cols;
    int32_t blocksX;
    int32_t zcount;
    /// The task runs on workgroups [previous task's blockEnd, blockEnd).
    int32_t blockEnd;
};

struct Args
{
    // The kernel argument block is a plain struct of the launch ABI.
    // NOLINTNEXTLINE(modernize-avoid-c-arrays)
    Task tasks[MAX_TASKS];
    // NOLINTNEXTLINE(modernize-avoid-c-arrays)
    int32_t words[TABLE_WORDS];
};

static_assert(sizeof(Task) == 48, "conv NCHW prep launch ABI");
static_assert(sizeof(Args) == 4032, "conv NCHW prep launch ABI");

} // namespace hkp_conv_nchw_prep
