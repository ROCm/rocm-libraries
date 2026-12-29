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

#include <algorithm>

#include "driver/stencil/hip.hpp"
#include "driver/stencil/taps.hpp"
#include "hip_tensor_executors.hpp"

namespace {

// Strength scales every tap and is capped at 2.
struct EmbossHipParams {
    int k;
    const Rpp32f* strength;
    float taps[rpp::kMaxStencilSize * rpp::kMaxStencilSize];
    __host__ __device__ rpp::ConvolveOp operator()(int b) const {
        return rpp::make_convolve_op(k, fminf(strength[b], 2.0f), taps);
    }
};

}  // namespace

namespace rpp {

// Emboss reads its taps from registers at every kernel size.
template <typename T>
struct HipStencilSchedule<ConvolveOp, T> : HipStencilDefaultSchedule {
    static constexpr HipWindowSource window(int) {
        return HipWindowSource::Registers;
    }
};

}  // namespace rpp

template <typename T>
RppStatus hip_exec_emboss_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                 RpptDescPtr dstDescPtr, Rpp32f* strength, Rpp32u kernelSize,
                                 RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                 rpp::Handle& handle) {
    const int k = static_cast<int>(kernelSize);
    EmbossHipParams params{k, strength, {}};
    std::copy_n(rpp::emboss_taps(k), k * k, params.taps);
    return rpp::stencil_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, k, roiTensorPtrSrc, roiType,
                            handle, params);
}

template RppStatus hip_exec_emboss_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*, Rpp32u,
                                          RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_emboss_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp32f*, Rpp32u,
                                          RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_emboss_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                          Rpp32u, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_emboss_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*, Rpp32u,
                                          RpptROIPtr, RpptRoiType, rpp::Handle&);
