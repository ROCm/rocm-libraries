// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>

/// @file ConvNchwTransposeContract.hpp
/// The launch contract of the ConvNchwTranspose16* kernels, shared by the kernels
/// and by the conv AOT native packs (packs/ConvNchwTranspose.hpp) that launch them.
///
/// Each kernel transposes @c batch row-major [rows][cols] matrices of 16-bit elements into
/// [cols][rows]: NCHW to NHWC is (N, C, H*W), NHWC to NCHW is (N, H*W, C), and a KCYX
/// filter to KYXC is (K, C/G, Y*X). The element type does not matter to a copy, so one
/// kernel serves fp16 and bf16. A kernel is one shape (Shape) at one vector width of its
/// global loads and stores, in elements:
///
/// - TILE (ConvNchwTranspose16V<width>): a block moves a TILE x TILE tile through LDS. The
///   width must divide rows and cols. The grid is (tiles of rows * tiles of cols, 1, ...).
/// - NARROW_COLS (ConvNchwTranspose16NarrowColsV<width>): for cols <= NARROW_MAX. A block
///   loads narrowSpan(cols) whole rows, one contiguous run, and stores each column's part of
///   them. The width must divide rows only. The grid is (spans of rows, 1, ...).
/// - NARROW_ROWS (ConvNchwTranspose16NarrowRowsV<width>): for rows <= NARROW_MAX, the
///   mirror: a block loads narrowSpan(rows) columns of every row and stores them as one
///   contiguous run. The width must divide cols only. The grid is (spans of cols, 1, ...).
///
/// Width 1 of each shape serves every problem the shape admits.
///
/// Arguments: (const uint16_t* src, uint16_t* dst, int32_t batch, int32_t rows,
/// int32_t cols). gridDim.z is min(batch, MAX_GRID_Z); a block walks the batch by it.
namespace hkp_conv_nchw_transpose
{

/// The kernel shapes, as their metadata names them (pipeline).
enum class Shape : int32_t
{
    TILE = 0,
    NARROW_COLS = 1,
    NARROW_ROWS = 2,
};

/// The edge of the square tile a TILE block transposes, in elements.
constexpr int32_t TILE = 64;
/// The threads of one block.
constexpr int32_t BLOCK_THREADS = 256;
/// The largest gridDim.z a launch uses.
constexpr int32_t MAX_GRID_Z = 65535;
/// The vector widths shipped, widest first.
constexpr std::array<int32_t, 4> VECTOR_WIDTHS = {8, 4, 2, 1};
/// The 16-bit elements a narrow block stages in LDS.
constexpr int32_t NARROW_LDS_ELEMENTS = 8192;
/// The largest small extent a narrow shape admits: its span holds at least 64 lines.
constexpr int32_t NARROW_MAX = 128;

/// The rows (NARROW_COLS) or columns (NARROW_ROWS) one narrow block moves when the other
/// extent is @p small: as many as fit in LDS, a multiple of 64.
constexpr int32_t narrowSpan(int32_t small)
{
    return NARROW_LDS_ELEMENTS / small / 64 * 64;
}

} // namespace hkp_conv_nchw_transpose
