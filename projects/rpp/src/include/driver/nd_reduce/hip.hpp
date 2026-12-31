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

/**
 * @file hip.hpp
 * @brief HIP driver for reductions over chosen axes of N-dimensional tensors.
 *
 * The first kernel gives every slot up to kNdMaxSlotThreads threads, each summing its share of the
 * slot's elements into a float partial. The second merges a slot's partials in double and writes
 * its mean, or its population standard deviation.
 */

#ifndef RPP_DRIVER_ND_REDUCE_HIP_HPP
#define RPP_DRIVER_ND_REDUCE_HIP_HPP

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "driver/core/hip/stage.hpp"
#include "driver/nd_reduce/ops.hpp"

namespace rpp {

constexpr int kNdReduceBlock = 256;
constexpr int kNdMaxSlotThreads = 4096;
constexpr int kNdElementsPerThread = 64;

RPP_HOST_DEVICE inline int nd_slot_threads(int count) {
    const int t = (count + kNdElementsPerThread - 1) / kNdElementsPerThread;
    return t < 1 ? 1 : t > kNdMaxSlotThreads ? kNdMaxSlotThreads : t;
}

// Neighbouring threads take neighbouring elements: slots vary fastest, then the elements of a slot.
template <bool Deviation, typename T>
__global__ void __launch_bounds__(kNdReduceBlock)
    nd_reduce_partials_hip(const T* src, std::size_t srcStride, const NdSlots* slots,
                           const float* center, std::size_t slotStride, float* partials,
                           std::size_t partialStride) {
    const int b = hipBlockIdx_z;
    const int id = hipBlockIdx_x * kNdReduceBlock + hipThreadIdx_x;
    const NdSlots w = slots[b];
    const int threads = nd_slot_threads(w.count);
    if (id >= w.volume * threads) return;
    const int s = id % w.volume, t = id / w.volume;
    const T* base = src + b * srcStride + w.origin + w.kept.offset(s);
    const float mid = Deviation ? center[b * slotStride + s] : 0.0f;
    float sum = 0.0f;
    for (int i = t; i < w.count; i += threads) {
        const float x = static_cast<float>(base[w.reduced.offset(i)]);
        sum += Deviation ? (x - mid) * (x - mid) : x;
    }
    partials[b * partialStride + static_cast<std::size_t>(s) * threads + t] = sum;
}

template <bool Deviation>
__global__ void __launch_bounds__(kNdReduceBlock)
    nd_reduce_finish_hip(const float* partials, std::size_t partialStride, const NdSlots* slots,
                         float* out, std::size_t slotStride) {
    const int b = hipBlockIdx_z;
    const int s = hipBlockIdx_x * kNdReduceBlock + hipThreadIdx_x;
    const NdSlots w = slots[b];
    if (s >= w.volume) return;
    const int threads = nd_slot_threads(w.count);
    const float* p = partials + b * partialStride + static_cast<std::size_t>(s) * threads;
    double sum = 0.0;
    for (int t = 0; t < threads; t++) sum += p[t];
    double v = w.count > 0 ? sum / w.count : 0.0;
    if (Deviation) v = sqrt(v);
    out[b * slotStride + s] = static_cast<float>(v);
}

// Writes each slot's mean to out[b * slotStride + slot], or with Deviation its standard deviation
// about center[b * slotStride + slot]. slots is the host copy of deviceSlots; center and out must
// be device accessible. partials come from stage.
template <bool Deviation, typename T>
RppStatus nd_reduce_hip(const T* src, std::size_t srcStride, const std::vector<NdSlots>& slots,
                        const NdSlots* deviceSlots, const float* center, float* out,
                        std::size_t slotStride, ScratchStage& stage, Handle& handle) {
    std::size_t threads = 0, volume = 0;
    for (const NdSlots& w : slots) {
        threads = std::max(threads, static_cast<std::size_t>(w.volume) * nd_slot_threads(w.count));
        volume = std::max(volume, static_cast<std::size_t>(w.volume));
    }
    if (threads == 0) return RPP_SUCCESS;
    const int n = static_cast<int>(slots.size());
    float* partials = stage.reserve<float>(threads * n);
    RPP_RETURN_IF_ERROR(stage.status());

    const auto blocks = [](std::size_t count) {
        return static_cast<unsigned>((count + kNdReduceBlock - 1) / kNdReduceBlock);
    };
    hipStream_t stream = handle.GetStream();
    nd_reduce_partials_hip<Deviation><<<dim3(blocks(threads), 1, n), kNdReduceBlock, 0, stream>>>(
        src, srcStride, deviceSlots, center, slotStride, partials, threads);
    HIP_CHECK_LAUNCH_RETURN();
    nd_reduce_finish_hip<Deviation><<<dim3(blocks(volume), 1, n), kNdReduceBlock, 0, stream>>>(
        partials, threads, deviceSlots, out, slotStride);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_DRIVER_ND_REDUCE_HIP_HPP
