/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

/**
 * @file hip.hpp
 * @brief HIP driver for per-image statistical reductions.
 *
 * Thread blocks accumulate partial results over ROI tiles. A second kernel merges the
 * partials in double precision and writes each image's results.
 */

#ifndef RPP_DRIVER_REDUCE_HIP_HPP
#define RPP_DRIVER_REDUCE_HIP_HPP

#include <hip/hip_runtime.h>

#include <algorithm>

#include "driver/core/hip/pixel_io.hpp"
#include "driver/core/hip/schedule.hpp"
#include "driver/reduce/ops.hpp"

namespace rpp {

// Keep the reduction tree fixed. Schedules can reshape its 256 threads and trade
// row reuse for more partials. Changing either can change floating-point summation order.
constexpr int kReduceThreads = 256;
/**
 * @brief Tuning of the HIP reduce driver (reduce_hip) for op Op.
 *
 * To override, specialize in the operator's kernel file and derive from HipBlockShape<X, Y>,
 * declaring all of:
 * - the block shape: X * Y must equal kReduceThreads (256).
 * - kTargetTiles: blocks to aim for per image.
 * - kMaxRows: most rows a thread folds into one partial, at most 32.
 *
 * @note The block shape and the other two settings can change floating-point summation order.
 *
 * @tparam Op The reduce op.
 */
template <typename Op>
struct HipReduceSchedule : HipBlockShape<> {
    /** @brief Blocks to aim for per image. More rows go to each thread once a row has this many. */
    static constexpr int kTargetTiles = 256;
    /** @brief Most rows a thread folds into one partial. Bounded so float partials stay exact. */
    static constexpr int kMaxRows = 32;
};

// Merges each thread's n values of v[j][threadIdx] into v[j][0]. Every thread of the block calls
// it.
template <ReduceCombine C, int N, typename V>
__device__ void block_reduce(V (&v)[N][kReduceThreads], int tid) {
    __syncthreads();
    for (int w = kReduceThreads / 2; w > 0; w /= 2) {
        if (tid < w)
            for (int j = 0; j < N; j++) v[j][tid] = reduce_combine<C>(v[j][tid], v[j][tid + w]);
        __syncthreads();
    }
}

// Stage 1: each thread folds 8 pixels of every gridDim.y * Schedule::kBlockY-th ROI row, and each
// block writes its merged terms to partials[tile * C * kTerms + j], tile counting blocks in the
// batch.
template <typename T, int C, bool Pkd3, typename MakeOp>
__global__ void __launch_bounds__(kReduceThreads)
    reduce_tiles_hip(T* src, uint3 srcNCH, RoiTensor rois, MakeOp makeOp, float* partials) {
    using Op = decltype(makeOp(0));
    using Schedule = HipReduceSchedule<Op>;
    constexpr int K = Op::kTerms, CK = C * K;
    constexpr ReduceCombine kC = Op::kCombine;
    const int tid = hipThreadIdx_y * Schedule::kBlockX + hipThreadIdx_x;
    const int b = hipBlockIdx_z;
    const int x = (hipBlockIdx_x * Schedule::kBlockX + hipThreadIdx_x) * 8;
    const int yStep = hipGridDim_y * Schedule::kBlockY;

    float acc[CK];
    for (float& a : acc) a = reduce_identity<kC>();
    const int2 size = rois.size(b);
    const Op op = makeOp(b);
    const int2 o = rois.origin(b);
    for (int y = hipBlockIdx_y * Schedule::kBlockY + hipThreadIdx_y; x < size.x && y < size.y;
         y += yStep) {
        T* row = src + b * srcNCH.x + (y + o.y) * srcNCH.z;
        if (x + 8 <= size.x) {
            d_float24 v;
            if constexpr (Pkd3)
                rpp_hip_load24_pkd3_and_unpack_to_float24_pln3(row + (o.x + x) * 3, &v);
            else
                for (int c = 0; c < C; c++)
                    rpp_hip_load8_and_unpack_to_float8(row + c * srcNCH.y + o.x + x, &v.f8[c]);
            for (int c = 0; c < C; c++)
                for (int i = 0; i < 8; i++) op.fold(acc + c * K, v.f8[c].f1[i], c);
        } else {
            // The row's last pixels: scalar loads, so nothing past the ROI is read.
            for (int i = x; i < size.x; i++)
                for (int c = 0; c < C; c++) {
                    const T e = Pkd3 ? row[(o.x + i) * 3 + c] : row[c * srcNCH.y + o.x + i];
                    op.fold(acc + c * K, static_cast<float>(e), c);
                }
        }
    }

    __shared__ float s[CK][kReduceThreads];
    for (int j = 0; j < CK; j++) s[j][tid] = acc[j];
    block_reduce<kC>(s, tid);
    if (tid == 0) {
        const int tile = (b * hipGridDim_y + hipBlockIdx_y) * hipGridDim_x + hipBlockIdx_x;
        for (int j = 0; j < CK; j++) partials[tile * CK + j] = s[j][0];
    }
}

// Stage 2: one block per image merges its tiles in double and writes the op's results.
template <int C, typename MakeOp, typename Out>
__global__ void __launch_bounds__(kReduceThreads)
    reduce_finish_hip(const float* partials, int tiles, RoiTensor rois, MakeOp makeOp, Out* dst) {
    using Op = decltype(makeOp(0));
    constexpr int CK = C * Op::kTerms;
    constexpr ReduceCombine kC = Op::kCombine;
    const int tid = hipThreadIdx_x;
    const int b = hipBlockIdx_x;

    double acc[CK];
    for (double& a : acc) a = reduce_identity<kC>();
    for (int t = tid; t < tiles; t += kReduceThreads)
        for (int j = 0; j < CK; j++)
            acc[j] =
                reduce_combine<kC>(acc[j], static_cast<double>(partials[(b * tiles + t) * CK + j]));

    __shared__ double s[CK][kReduceThreads];
    for (int j = 0; j < CK; j++) s[j][tid] = acc[j];
    block_reduce<kC>(s, tid);
    if (tid == 0) {
        for (int j = 0; j < CK; j++) acc[j] = s[j][0];
        const int2 size = rois.size(b);
        makeOp(b).template finish<C>(acc, static_cast<double>(size.x) * size.y,
                                     dst + b * reduce_results_per_image(C));
    }
}

template <int C, typename T, typename Out, typename MakeOp>
RppStatus reduce_hip_channels(T* src, RpptDescPtr srcDesc, Out* dst, RpptROIPtr roi,
                              RpptRoiType roiType, Handle& handle, MakeOp makeOp) {
    using Op = decltype(makeOp(0));
    using Schedule = HipReduceSchedule<Op>;
    constexpr int rows = Schedule::kMaxRows;
    static_assert(Schedule::kBlockX * Schedule::kBlockY == kReduceThreads);
    static_assert(Schedule::kTargetTiles > 0 && rows > 0);
    // A float partial must sum even the largest byte samples exactly.
    static_assert(255LL * 8 * kReduceThreads * rows <= (1 << 24));
    const dim3 block = Schedule::block();
    const int gridX = (srcDesc->w + 8 * Schedule::kBlockX - 1) / (8 * Schedule::kBlockX);
    const int rowTiles = (srcDesc->h + Schedule::kBlockY - 1) / Schedule::kBlockY;
    const int gridY = std::min(
        rowTiles, std::max({1, Schedule::kTargetTiles / gridX, (rowTiles + rows - 1) / rows}));
    const dim3 grid(gridX, gridY, srcDesc->n);
    const int tiles = gridX * gridY;
    RPP_RETURN_IF_ERROR(
        handle.EnsureAudioScratchBuffer(static_cast<size_t>(tiles) * srcDesc->n * C * Op::kTerms));
    const uint3 srcNCH =
        make_uint3(srcDesc->strides.nStride, srcDesc->strides.cStride, srcDesc->strides.hStride);
    float* partials = handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem;
    const RoiTensor rois = roi_tensor(roi, roiType, srcDesc);
    hipStream_t stream = handle.GetStream();

    if (C == 3 && srcDesc->layout == RpptLayout::NHWC)
        reduce_tiles_hip<T, C, true>
            <<<grid, block, 0, stream>>>(src, srcNCH, rois, makeOp, partials);
    else
        reduce_tiles_hip<T, C, false>
            <<<grid, block, 0, stream>>>(src, srcNCH, rois, makeOp, partials);
    HIP_CHECK_LAUNCH_RETURN();
    reduce_finish_hip<C>
        <<<srcDesc->n, kReduceThreads, 0, stream>>>(partials, tiles, rois, makeOp, dst);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

// Reduces each image b's ROI with makeOp(b) (built on the device) and writes its results to
// dst + b * (c == 3 ? 4 : 1). roi and dst must be device-accessible.
template <typename T, typename Out, typename MakeOp>
RppStatus reduce_hip(T* src, RpptDescPtr srcDesc, Out* dst, RpptROIPtr roi, RpptRoiType roiType,
                     Handle& handle, MakeOp makeOp) {
    if (srcDesc->c == 3)
        return reduce_hip_channels<3>(src, srcDesc, dst, roi, roiType, handle, makeOp);
    return reduce_hip_channels<1>(src, srcDesc, dst, roi, roiType, handle, makeOp);
}

}  // namespace rpp

#endif  // RPP_DRIVER_REDUCE_HIP_HPP
