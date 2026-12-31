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

#include "tensor/op/histogram_equalize.hpp"

#include <hip/hip_runtime.h>

#include "driver/pixelwise/hip.hpp"
#include "driver/pointwise/hip.hpp"
#include "hip_tensor_executors.hpp"

namespace {

// Each block counts its tile in shared memory, then adds it to image z's histogram.
template <bool Rgb>
__global__ void histogram_hip_kernel(const Rpp8u* src, uint nStride, uint hStride, uint wStep,
                                     uint cStep, rpp::RoiTensor rois, unsigned int* hists) {
    __shared__ unsigned int tile[rpp::kHistogramBins];
    const int tid = hipThreadIdx_y * hipBlockDim_x + hipThreadIdx_x;
    for (int i = tid; i < rpp::kHistogramBins; i += hipBlockDim_x * hipBlockDim_y) tile[i] = 0;
    __syncthreads();

    const int x0 = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int b = hipBlockIdx_z;
    const int2 size = rois.size(b), o = rois.origin(b);
    if (y < size.y) {
        const Rpp8u* row = src + b * nStride + (o.y + y) * hStride + o.x * wStep;
        for (int x = x0; x < x0 + 8 && x < size.x; x++) {
            const Rpp8u* p = row + x * wStep;
            const int v =
                Rgb ? static_cast<int>(rpp::luma_byte<float>(p[0], p[cStep], p[2 * cStep])) : p[0];
            atomicAdd(&tile[v], 1u);
        }
    }
    __syncthreads();
    for (int i = tid; i < rpp::kHistogramBins; i += hipBlockDim_x * hipBlockDim_y)
        if (tile[i]) atomicAdd(&hists[b * rpp::kHistogramBins + i], tile[i]);
}

__global__ void equalize_table_hip_kernel(const unsigned int* hists, float* luts) {
    const int b = hipBlockIdx_x;
    rpp::equalize_table(hists + b * rpp::kHistogramBins, luts + b * rpp::kHistogramBins);
}

}  // namespace

RppStatus hip_exec_histogram_equalize_tensor(Rpp8u* srcPtr, RpptDescPtr srcDescPtr, Rpp8u* dstPtr,
                                             RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                             RpptRoiType roiType, rpp::Handle& handle) {
    const bool rgb = srcDescPtr->c == 3, pkd = srcDescPtr->layout == RpptLayout::NHWC;
    const std::size_t bins = static_cast<std::size_t>(dstDescPtr->n) * rpp::kHistogramBins;
    float* luts = handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem;
    unsigned int* hists = reinterpret_cast<unsigned int*>(luts + bins);
    hipStream_t stream = handle.GetStream();
    RPP_HIP_RETURN_IF_ERROR(hipMemsetAsync(hists, 0, bins * sizeof(unsigned int), stream));

    using Schedule = rpp::HipBlockShape<>;
    const dim3 grid = Schedule::grid(srcDescPtr->w, srcDescPtr->h, dstDescPtr->n, 8);
    const rpp::RoiTensor rois = rpp::roi_tensor(roiTensorPtrSrc, roiType, srcDescPtr);
    const uint nStride = srcDescPtr->strides.nStride, hStride = srcDescPtr->strides.hStride;
    const uint wStep = pkd ? srcDescPtr->c : 1, cStep = pkd ? 1 : srcDescPtr->strides.cStride;
    if (rgb)
        histogram_hip_kernel<true><<<grid, Schedule::block(), 0, stream>>>(
            srcPtr, nStride, hStride, wStep, cStep, rois, hists);
    else
        histogram_hip_kernel<false><<<grid, Schedule::block(), 0, stream>>>(
            srcPtr, nStride, hStride, wStep, cStep, rois, hists);
    HIP_CHECK_LAUNCH_RETURN();
    equalize_table_hip_kernel<<<dstDescPtr->n, 1, 0, stream>>>(hists, luts);
    HIP_CHECK_LAUNCH_RETURN();

    if (rgb)
        return rpp::pixelwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                                  handle, rpp::EqualizeParams<rpp::EqualizeRgb>{luts});
    return rpp::pointwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                              handle, rpp::EqualizeParams<rpp::EqualizeGray>{luts});
}
