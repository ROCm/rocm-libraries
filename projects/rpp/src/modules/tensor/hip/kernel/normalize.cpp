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
*/

#include <hip/hip_runtime.h>

#include <algorithm>
#include <limits>
#include <vector>

#include "driver/core/hip/pixel_io.hpp"
#include "driver/core/hip/schedule.hpp"
#include "driver/core/hip/stage.hpp"
#include "driver/nd_reduce/hip.hpp"
#include "hip_tensor_executors.hpp"

namespace {

// Integer outputs round to nearest and saturate; float outputs are stored unclamped.
template <typename D>
__device__ __forceinline__ D store1(float v) {
    if constexpr (std::is_integral_v<D>)
        v = rintf(fminf(fmaxf(v, static_cast<float>(std::numeric_limits<D>::lowest())),
                        static_cast<float>(std::numeric_limits<D>::max())));
    return static_cast<D>(v);
}

// z is the sample, y a row of it, and each thread writes eight elements of that row.
template <typename S, typename D>
__global__ void normalize_hip_kernel(const S* src, std::size_t srcStride, D* dst,
                                     std::size_t dstStride, const rpp::NdRows* rows,
                                     const float* mean, const float* stdDev, std::size_t slotStride,
                                     float scale, float shift) {
    const int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int id_y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int b = hipBlockIdx_z;
    const rpp::NdRows w = rows[b];
    const int length = w.len[rpp::kNdAxes - 1];
    if (id_y >= w.rows() || id_x >= length) return;

    const S* in = src + b * srcStride + w.origin + w.offset(id_y, w.srcStride) + id_x;
    const std::size_t step = w.dstStride[rpp::kNdAxes - 1];
    D* out = dst + b * dstStride + w.offset(id_y, w.dstStride) + id_x * step;
    const std::size_t slot = b * slotStride + w.offset(id_y, w.slotStride);
    const int n = length - id_x < 8 ? length - id_x : 8;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        if (i >= n) break;
        const std::size_t s = slot + (id_x + i) % w.period;
        const float mul = stdDev[s] != 0.0f ? scale / stdDev[s] : 0.0f;
        out[i * step] = store1<D>((static_cast<float>(in[i]) - mean[s]) * mul + shift);
    }
}

}  // namespace

template <typename S, typename D>
RppStatus hip_exec_normalize_tensor(S* srcPtr, RpptGenericDescPtr srcGenericDescPtr, D* dstPtr,
                                    RpptGenericDescPtr dstGenericDescPtr, Rpp32u axisMask,
                                    Rpp32f* meanTensor, Rpp32f* stdDevTensor,
                                    Rpp8u computeMeanStddev, Rpp32f scale, Rpp32f shift,
                                    Rpp32u* roiTensor, rpp::Handle& handle) {
    rpp::NdBatch<1> batch{};
    batch.src[0] = rpp::nd_desc(srcGenericDescPtr);
    batch.dst = rpp::nd_desc(dstGenericDescPtr);
    if (srcGenericDescPtr->layout != dstGenericDescPtr->layout)
        batch.dst = rpp::nd_packed_view(batch.dst);

    const int n = batch.dst.n;
    std::vector<Rpp32u> roi;
    if (roiTensor) {
        RPP_RETURN_IF_ERROR(rpp::read_on_host(
            handle, roiTensor, static_cast<std::size_t>(n) * 2 * batch.src[0].rank, roi));
        batch.roi[0] = roi.data();
    }
    std::vector<rpp::NdRows> rows(n);
    std::vector<rpp::NdSlots> slots(n);
    std::size_t slotStride = 0;
    unsigned height = 0, width = 0;
    for (int b = 0; b < n; b++) {
        const rpp::NdWindow<1> window = rpp::nd_window(batch, b);
        rows[b] = rpp::nd_rows(batch.src[0], batch.dst, window, axisMask);
        slots[b] = rpp::nd_slots(batch.src[0], window, axisMask);
        slotStride = std::max(slotStride, static_cast<std::size_t>(rows[b].volume));
        height = std::max(height, static_cast<unsigned>(rows[b].rows()));
        width = std::max(width, static_cast<unsigned>(rows[b].len[rpp::kNdAxes - 1]));
    }
    if (slotStride == 0 || height == 0 || width == 0) return RPP_SUCCESS;

    rpp::ScratchStage stage(handle);
    const rpp::NdRows* deviceRows = stage.device(rows.data(), n);
    const rpp::NdSlots* deviceSlots = stage.device(slots.data(), n);
    RPP_RETURN_IF_ERROR(stage.status());

    const std::size_t srcStride = batch.src[0].nStride;
    if (computeMeanStddev & 1)
        RPP_RETURN_IF_ERROR(rpp::nd_reduce_hip<false>(
            srcPtr, srcStride, slots, deviceSlots, nullptr, meanTensor, slotStride, stage, handle));
    if (computeMeanStddev & 2)
        RPP_RETURN_IF_ERROR(rpp::nd_reduce_hip<true>(srcPtr, srcStride, slots, deviceSlots,
                                                     meanTensor, stdDevTensor, slotStride, stage,
                                                     handle));

    using Schedule = rpp::HipBlockShape<>;
    normalize_hip_kernel<<<Schedule::grid(width, height, n, 8), Schedule::block(), 0,
                           handle.GetStream()>>>(srcPtr, srcStride, dstPtr, batch.dst.nStride,
                                                 deviceRows, meanTensor, stdDevTensor, slotStride,
                                                 scale, shift);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

#define RPP_INSTANTIATE_NORMALIZE(S, D)                                                          \
    template RppStatus hip_exec_normalize_tensor<S, D>(                                          \
        S*, RpptGenericDescPtr, D*, RpptGenericDescPtr, Rpp32u, Rpp32f*, Rpp32f*, Rpp8u, Rpp32f, \
        Rpp32f, Rpp32u*, rpp::Handle&);
RPP_INSTANTIATE_NORMALIZE(Rpp8u, Rpp8u)
RPP_INSTANTIATE_NORMALIZE(half, half)
RPP_INSTANTIATE_NORMALIZE(Rpp32f, Rpp32f)
RPP_INSTANTIATE_NORMALIZE(Rpp8s, Rpp8s)
RPP_INSTANTIATE_NORMALIZE(Rpp8u, Rpp32f)
RPP_INSTANTIATE_NORMALIZE(Rpp8s, Rpp32f)
