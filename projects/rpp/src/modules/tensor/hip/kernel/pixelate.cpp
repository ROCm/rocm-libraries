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

#include "driver/resample/ops.hpp"
#include "driver/sampler/hip.hpp"
#include "hip_tensor_executors.hpp"

namespace rpp {

// Four pixels fill a word-sized store and share their y taps.
template <typename Interp>
struct HipSamplerSchedule<PixelateMaps, Interp> : HipBlockShape<16, 16> {
    static constexpr int kPixelsPerThread = 4;
};

}  // namespace rpp

template <typename T>
RppStatus hip_exec_pixelate_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                   RpptDescPtr dstDescPtr, Rpp32f pixelationPercentage,
                                   RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                   rpp::Handle& handle) {
    return rpp::sampler_hip<rpp::BorderMode::Replicate>(
        rpp::BilinearInterp{}, srcPtr, srcDescPtr, dstPtr, dstDescPtr, rpp::RoiExtent{},
        roiTensorPtrSrc, roiType, handle, rpp::PixelateMaps{pixelationPercentage},
        rpp::SameOp<rpp::SampleValue>{});
}

#define RPP_PIXELATE_HIP(T)                                                               \
    template RppStatus hip_exec_pixelate_tensor(T*, RpptDescPtr, T*, RpptDescPtr, Rpp32f, \
                                                RpptROIPtr, RpptRoiType, rpp::Handle&);
RPP_PIXELATE_HIP(Rpp8u)
RPP_PIXELATE_HIP(half)
RPP_PIXELATE_HIP(Rpp32f)
RPP_PIXELATE_HIP(Rpp8s)
#undef RPP_PIXELATE_HIP
