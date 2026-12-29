/*
MIT License

Copyright (c) 2019 - 2026 Advanced Micro Devices, Inc.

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
 * @brief HIP driver for element-wise operations on N-dimensional tensors.
 *
 * One kernel covers every rank: z is the sample, y a row of its window, and each thread applies the
 * op to eight consecutive elements of that row, broadcasting either source.
 */

#ifndef RPP_DRIVER_ND_POINTWISE_HIP_HPP
#define RPP_DRIVER_ND_POINTWISE_HIP_HPP

#include <vector>

#include "driver/core/hip/pixel_io.hpp"
#include "driver/core/hip/schedule.hpp"
#include "driver/core/hip/stage.hpp"
#include "driver/core/nd.hpp"

namespace rpp {

// Loads the n elements, up to 8, that the row still holds. A repeated source holds one.
template <typename Full, typename T>
__device__ __forceinline__ void load_nd8(Full, const T* p, bool repeat, int n, T (&v)[8]) {
    if (repeat) {
        const T first = p[0];
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = first;
    } else if constexpr (Full::value) {
        __builtin_memcpy(v, p, sizeof(v));
    } else {
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (i < n) v[i] = p[i];
    }
}

template <typename Full, typename D>
__device__ __forceinline__ void store_nd8(Full, D* p, int n, const D (&v)[8]) {
    if constexpr (Full::value) {
        __builtin_memcpy(p, v, sizeof(v));
    } else {
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (i < n) p[i] = v[i];
    }
}

template <typename T, typename D, int N, typename Op>
__global__ void nd_pointwise_hip_kernel(Srcs<T, N> src, NdBatch<N> batch, D* dst, Op op) {
    const int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int id_y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int b = hipBlockIdx_z;
    const NdWindow<N> w = nd_window(batch, b);
    if (id_y >= w.rows() || id_x >= w.len[kNdAxes - 1]) return;
    const int n = w.len[kNdAxes - 1] - id_x;

    D* out = dst + b * batch.dst.nStride + w.dst_row(batch.dst, id_y) + id_x;
    with_row_end(n, [&](auto full) {
        T in[N][8] = {};
        for (int i = 0; i < N; i++) {
            const bool repeat = w.step[i][kNdAxes - 1] == 0;
            const T* row = src.p[i] + b * batch.src[i].nStride + w.src_row(i, id_y);
            load_nd8(full, repeat ? row : row + id_x, repeat, n, in[i]);
        }
        D result[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            if constexpr (N == 1)
                result[k] = op(in[0][k]);
            else
                result[k] = op(in[0][k], in[1][k]);
        }
        store_nd8(full, out, n, result);
    });
}

// dst = op(src) or op(src1, src2) over every sample's window. batch.roi may be in host or device
// memory. Nothing is written when two sources cannot be broadcast together.
template <typename T, typename D, int N, typename Op>
RppStatus nd_pointwise_hip(Srcs<T, N> src, NdBatch<N> batch, D* dst, bool broadcast,
                           Handle& handle, const Op& op) {
    const std::size_t n = batch.dst.n;
    // Reading ROIs kept on the device waits for the stream, so with one source it is only worth it
    // when the shape can fold.
    if (N == 2 || nd_foldable_axes(batch) > 0) {
        std::vector<Rpp32u> rois[N];
        NdBatch<N> onHost = batch;
        for (int i = 0; i < N; i++) {
            if (!batch.roi[i]) continue;
            RPP_RETURN_IF_ERROR(
                read_on_host(handle, batch.roi[i], n * 2 * batch.src[i].rank, rois[i]));
            onHost.roi[i] = rois[i].data();
        }
        if constexpr (N == 2) RPP_RETURN_IF_ERROR(nd_check_rois(onHost, broadcast));
        nd_fold(onHost);
        batch.folded = onHost.folded;
    }
    ScratchStage stage(handle);
    for (int i = 0; i < N; i++)
        batch.roi[i] = stage.device(batch.roi[i], n * 2 * batch.src[i].rank);
    RPP_RETURN_IF_ERROR(stage.status());

    using Schedule = HipBlockShape<>;
    unsigned rows = 1, length = 1;
    for (int a = 0; a < kNdAxes; a++)
        (a < kNdAxes - 1 - batch.folded ? rows : length) *= batch.dst.dims[a];
    const dim3 grid = Schedule::grid(length, rows, n, 8);
    nd_pointwise_hip_kernel<<<grid, Schedule::block(), 0, handle.GetStream()>>>(src, batch, dst, op);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_DRIVER_ND_POINTWISE_HIP_HPP
