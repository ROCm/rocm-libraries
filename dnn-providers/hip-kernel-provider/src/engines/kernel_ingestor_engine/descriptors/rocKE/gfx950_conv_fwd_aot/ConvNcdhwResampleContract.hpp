// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

/// @file ConvNcdhwResampleContract.hpp
/// The launch contracts of ConvNcdhwGather16, ConvNcdhwScatter16 and ConvNcdhwPlanes16
/// (ConvNcdhwResample.cpp), shared by the kernels and by the conv AOT native packs
/// (packs/ConvNchwTranspose.hpp) that launch them. Every tensor holds 16-bit elements and is
/// 16-byte aligned; the arguments are src, dst, then the struct's fields in order as i32s, or
/// for ConvNcdhwPlanes16 one PlaneLaunch by value.
namespace hkp_conv_ncdhw_resample
{

/// The threads of one block.
constexpr int32_t BLOCK_THREADS = 256;
constexpr int64_t I32_LIMIT = int64_t{1} << 31;

/// A strided, unpadded 1x1x1 convolution reads every strideD-th plane, strideH-th row and
/// strideW-th column of X only. Between X (or dX) packed NCDHW and the dense samples packed
/// NDHWC, with od, oh, ow over [0, dout) x [0, ho) x [0, wo):
///   gather:  dst[n][od][oh][ow][c] = src[n][c][od * strideD][oh * strideH][ow * strideW]
///   scatter: dst[n][c][od * strideD][oh * strideH][ow * strideW] = src[n][od][oh][ow][c],
///            every other element of dst zeroed, each written once.
struct Args
{
    int32_t batch;
    int32_t channels;
    int32_t di;
    int32_t hi;
    int32_t wi;
    int32_t strideD;
    int32_t strideH;
    int32_t strideW;
    int32_t dout;
    int32_t ho;
    int32_t wo;
};
constexpr int32_t ARG_COUNT = 11;
/// A block moves TILE_CHANNELS channels by TILE_SAMPLES samples of one image.
constexpr int32_t TILE_CHANNELS = 64;
constexpr int32_t TILE_SAMPLES = 16;

/// The blocks along x a resample launch runs, every tile of every image; 0 when an image's
/// samples or the grid pass the i32 range.
constexpr int64_t gridBlocks(const Args& args)
{
    const int64_t plane = int64_t{args.ho} * args.wo;
    if(plane >= I32_LIMIT || plane * args.dout >= I32_LIMIT)
    {
        return 0;
    }
    const int64_t tiles = ((int64_t{args.channels} + TILE_CHANNELS - 1) / TILE_CHANNELS)
                          * ((plane * args.dout + TILE_SAMPLES - 1) / TILE_SAMPLES);
    return tiles >= I32_LIMIT || tiles * args.batch >= I32_LIMIT ? 0 : tiles * args.batch;
}

/// ConvNcdhwPlanes16 swaps the two middle axes of a [batch][rows][srcCols][run] tensor, of
/// which it reads the first cols columns, into a [batch][cols][dstRows][run] one:
///   dst[b][col][row][i] = row < rows ? src[b][row][col][i] : 0.
/// With rows = C, cols = D, run = H * W it stores an NCDHW volume's planes as packed NCHW
/// images; with rows = D, cols = C it stores such images back. dstRows > rows zero-pads the
/// channels of such images, srcCols > cols drops the last channels of the source.
///
/// taps > 1 stacks the depth taps of a filter as channels, so one image holds every plane an
/// output plane reads; lead is the depth padding, and planes outside the volume are zero:
///   gather (sum 0): rows = C * taps, cols = Do, srcCols = Di
///     dst[b][o][c * taps + t] = src[b][c][o - lead + t],
///   sum (sum 1), its adjoint, from fp32 images into fp16: rows = Do, cols = C, dstRows = Di
///     dst[b][c][d] = sum over t of src[b][d + lead - t][c * taps + t].
struct PlaneArgs
{
    int32_t batch;
    int32_t rows;
    int32_t cols;
    int32_t run;
    int32_t dstRows;
    int32_t srcCols;
    int32_t taps = 1;
    int32_t lead = 0;
    int32_t sum = 0;
};
/// The vectors each thread moves.
constexpr int32_t PLANE_VECTORS = 4;

/// The elements one access of ConvNcdhwPlanes16 moves: the widest vector dividing a run, so
/// every access is aligned.
constexpr int32_t planeWidth(int32_t run)
{
    return run % 8 == 0 ? 8 : (run % 4 == 0 ? 4 : 1);
}

/// The blocks along x a plane launch runs; 0 when its vectors pass the i32 range.
constexpr int64_t planeGridBlocks(const PlaneArgs& args)
{
    const int64_t matrix = int64_t{args.rows > args.dstRows ? args.rows : args.dstRows}
                           * (args.cols > args.srcCols ? args.cols : args.srcCols);
    const int64_t vectors = int64_t{args.batch} * (args.run / planeWidth(args.run));
    if(matrix >= I32_LIMIT || vectors >= I32_LIMIT || matrix * vectors >= I32_LIMIT)
    {
        return 0;
    }
    constexpr int64_t PER_BLOCK = int64_t{BLOCK_THREADS} * PLANE_VECTORS;
    return (int64_t{args.dstRows} * args.cols * vectors + PER_BLOCK - 1) / PER_BLOCK;
}

/// One plane copy of a launch, on the blocks from the previous task's blockEnd to its own.
struct PlaneTask
{
    const void* src;
    void* dst;
    PlaneArgs args;
    int32_t blockEnd;
};
constexpr int32_t PLANE_TASKS = 2;
constexpr int64_t PLANE_ZERO_UNIT_BYTES = 16;

/// ConvNcdhwPlanes16's argument: up to PLANE_TASKS copies (an absent one ends where the task
/// before it does), then on the blocks left zeroUnits 16-byte units zeroed at zero.
struct PlaneLaunch
{
    // The kernel argument block is a plain struct of the launch ABI.
    // NOLINTNEXTLINE(modernize-avoid-c-arrays)
    PlaneTask tasks[PLANE_TASKS];
    void* zero;
    int64_t zeroUnits;
};
static_assert(sizeof(PlaneTask) == 56 && sizeof(PlaneLaunch) == 128, "conv NCDHW plane launch ABI");

/// The blocks that zero @p units units.
constexpr int64_t planeZeroBlocks(int64_t units)
{
    constexpr int64_t PER_BLOCK = int64_t{BLOCK_THREADS} * PLANE_VECTORS;
    return (units + PER_BLOCK - 1) / PER_BLOCK;
}

} // namespace hkp_conv_ncdhw_resample
