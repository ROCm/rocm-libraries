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

#include "host_tensor_executors.hpp"
#include "rpp_cpu_pointwise.hpp"
#include "solarize_op.hpp"

namespace {

// dst = src >= threshold ? hi - src : src in T's working range; threshold is already scaled to it.
template <typename T>
struct SolarizeOp {
    float threshold;
    template <typename V>
    V operator()(V x) const {
        return rpp::vselect_ge(x, threshold, rpp::PixelTraits<T>::kMax - x, x);
    }
};

// The [0, 1] threshold in T's working range; integer intensities compare against a whole level.
template <typename T>
float solarize_threshold(float t) {
    const float scaled = t * rpp::PixelTraits<T>::kMax;
    return rpp::PixelTraits<T>::kMax == 1.0f ? scaled : std::round(scaled);
}

}  // namespace

template <typename T>
RppStatus solarize_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                               Rpp32f* thresholdTensor, RpptROIPtr roiTensorPtrSrc,
                               RpptRoiType roiType, rpp::Handle& handle) {
    return rpp::pointwise_host(
        srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType, handle,
        [&](Rpp32u b) { return SolarizeOp<T>{solarize_threshold<T>(thresholdTensor[b])}; });
}

template RppStatus solarize_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*,
                                        RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus solarize_host_tensor(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr, Rpp32f*,
                                        RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus solarize_host_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                        RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus solarize_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*,
                                        RpptROIPtr, RpptRoiType, rpp::Handle&);
