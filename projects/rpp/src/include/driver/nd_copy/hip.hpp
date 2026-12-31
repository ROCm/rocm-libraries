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
 * @brief HIP driver for moving and filling boxes of N-dimensional tensors.
 *
 * One kernel covers every rank: z is the sample, y a row of its window, and each thread writes
 * eight consecutive elements of that row, each taken from the piece that covers it.
 */

#ifndef RPP_DRIVER_ND_COPY_HIP_HPP
#define RPP_DRIVER_ND_COPY_HIP_HPP

#include <algorithm>
#include <cstdint>
#include <vector>

#include "driver/core/hip/pixel_io.hpp"
#include "driver/core/hip/schedule.hpp"
#include "driver/core/hip/stage.hpp"
#include "driver/nd_copy/ops.hpp"

namespace rpp {

template <typename E, int N>
__global__ void nd_copy_hip_kernel(Srcs<const E, N> src, const std::size_t* srcStride, E* dst,
                                   std::size_t dstStride, const NdCopyWindow<N>* windows,
                                   const E* fill) {
    constexpr int in = kNdAxes - 1;
    const int x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int b = hipBlockIdx_z;
    const NdCopyWindow<N>& w = windows[b];
    const int length = w.len[in];
    if (x >= length || y >= w.rows()) return;
    const int c[in] = {y / (w.len[1] * w.len[2]), y / w.len[2] % w.len[1], y % w.len[2]};
    const int n = min(8, length - x);
    E* out = dst + b * dstStride + c[0] * w.dstStride[0] + c[1] * w.dstStride[1] +
             c[2] * w.dstStride[2] + x;

    // Where each piece's row starts, as the ROI-local range [from, to) of the window's row.
    int from[N], to[N];
    const E* row[N];
    std::size_t step[N];
    static_for<N>([&](auto i) {
        const NdPiece& p = w.piece[i];
        bool hit = true;
        std::size_t offset = p.origin;
        static_for<in>([&](auto a) {
            hit = hit && c[a] >= p.at[a] && c[a] < p.at[a] + p.len[a];
            offset += (c[a] - p.at[a]) * p.step[a];
        });
        from[i] = p.at[in];
        to[i] = hit ? p.at[in] + p.len[in] : p.at[in];
        step[i] = p.step[in];
        row[i] = src.p[i] + b * srcStride[i] + offset;
    });

    // A whole vector from one contiguous source moves at once.
    bool moved = false;
    static_for<N>([&](auto i) {
        if (moved || n < 8 || step[i] != 1 || x < from[i] || x + 8 > to[i]) return;
        E v[8];
        __builtin_memcpy(v, row[i] + (x - from[i]), sizeof(v));
        __builtin_memcpy(out, v, sizeof(v));
        moved = true;
    });
    if (moved) return;

    const E value = w.fill ? *fill : E{};
#pragma unroll
    for (int k = 0; k < 8; k++) {
        if (k >= n) continue;
        const int i = x + k;
        bool covered = false;
        static_for<N>([&](auto p) {
            if (i < from[p] || i >= to[p]) return;
            out[k] = row[p][(i - from[p]) * step[p]];
            covered = true;
        });
        if (!covered && w.fill) out[k] = value;
    }
}

// Runs the windows of a batch on elements of type E. windows is in host memory and is folded here;
// fill must be readable on the device and is used only when a window fills.
template <typename E, int N>
RppStatus nd_copy_hip_elements(Srcs<const E, N> src, const std::size_t (&srcStride)[N], E* dst,
                               std::size_t dstStride, std::vector<NdCopyWindow<N>>& windows,
                               const E* fill, Handle& handle) {
    const std::size_t n = windows.size();
    unsigned rows = 0, length = 0;
    for (NdCopyWindow<N>& w : windows) {
        nd_copy_fold(w);
        rows = std::max(rows, static_cast<unsigned>(w.rows()));
        length = std::max(length, static_cast<unsigned>(w.len[kNdAxes - 1]));
    }
    if (rows == 0 || length == 0) return RPP_SUCCESS;

    ScratchStage stage(handle);
    const NdCopyWindow<N>* staged = stage.device(windows.data(), n);
    const std::size_t* strides = stage.device(srcStride, N);
    RPP_RETURN_IF_ERROR(stage.status());

    using Schedule = HipBlockShape<>;
    const dim3 grid = Schedule::grid(length, rows, n, 8);
    nd_copy_hip_kernel<E, N><<<grid, Schedule::block(), 0, handle.GetStream()>>>(
        src, strides, dst, dstStride, staged, fill);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

// The HIP form of nd_copy_host.
template <typename T, int N>
RppStatus nd_copy_hip(const T* const (&src)[N], const NdDesc (&srcDesc)[N], T* dst,
                      const NdDesc& dstDesc, std::vector<NdCopyWindow<N>>& windows, const T* fill,
                      Handle& handle) {
    using E = std::conditional_t<sizeof(T) == 1, std::uint8_t,
                                 std::conditional_t<sizeof(T) == 2, std::uint16_t, std::uint32_t>>;
    static_assert(sizeof(T) == sizeof(E), "unsupported element size");
    Srcs<const E, N> in{};
    std::size_t stride[N];
    for (int i = 0; i < N; i++) {
        in.p[i] = reinterpret_cast<const E*>(src[i]);
        stride[i] = srcDesc[i].nStride;
    }
    return nd_copy_hip_elements(in, stride, reinterpret_cast<E*>(dst), dstDesc.nStride, windows,
                                reinterpret_cast<const E*>(fill), handle);
}

}  // namespace rpp

#endif  // RPP_DRIVER_ND_COPY_HIP_HPP
