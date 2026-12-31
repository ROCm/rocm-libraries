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

#include "driver/sampler/hip.hpp"
#include "hip_tensor_executors.hpp"

namespace rpp {

// Four adjacent pixels share a generator block, so a thread takes four.
template <>
struct HipSamplerSchedule<JitterMaps, NearestInterp> : HipBlockShape<> {
    static constexpr int kPixelsPerThread = 4;
};

template <int P>
__device__ __forceinline__ void sampler_coordinates(const JitterMap& map, int x, int y,
                                                    float (&sx)[P], float (&sy)[P]) {
    static_assert(P == 4, "a block covers 4 pixels");
    const Rpp32u block = static_cast<Rpp32u>(x / 4), row = static_cast<Rpp32u>(y);
    const RngBlock ux = philox4x32({{block, row, 0, 0}}, map.key.seed, map.key.image);
    const RngBlock uy = philox4x32({{block, row, 0, 1}}, map.key.seed, map.key.image);
#pragma unroll
    for (int i = 0; i < P; i++)
        map.shift(x + i, y, rng_uniform(ux.w[i]), rng_uniform(uy.w[i]), sx[i], sy[i]);
}

}  // namespace rpp

template <typename T>
RppStatus hip_exec_jitter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                 RpptDescPtr dstDescPtr, Rpp32u* kernelSizeTensor, Rpp32u seed,
                                 RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                 rpp::Handle& handle) {
    return rpp::sampler_hip<rpp::BorderMode::Replicate>(
        rpp::NearestInterp{}, srcPtr, srcDescPtr, dstPtr, dstDescPtr, rpp::RoiExtent{},
        roiTensorPtrSrc, roiType, handle, rpp::JitterMaps{seed, kernelSizeTensor},
        rpp::SameOp<rpp::SampleValue>{});
}

template RppStatus hip_exec_jitter_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32u*, Rpp32u,
                                          RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_jitter_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp32u*, Rpp32u,
                                          RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_jitter_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32u*,
                                          Rpp32u, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_jitter_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32u*, Rpp32u,
                                          RpptROIPtr, RpptRoiType, rpp::Handle&);
