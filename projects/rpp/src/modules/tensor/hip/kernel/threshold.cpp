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

#include "driver/pixelwise/hip.hpp"
#include "driver/pointwise/hip.hpp"
#include "hip_tensor_executors.hpp"

namespace {

// Per-channel cutoffs in T's working range (I8 shifted like the pixels).
struct Cutoffs {
    float lo, hi;
};

__device__ __forceinline__ bool in_range(float x, Cutoffs c) {
    return x >= c.lo && x <= c.hi;
}

// dst = white if every channel of the pixel is inside its cutoffs, else black.
template <typename T>
struct ThresholdHipOp {
    Cutoffs c[3];
    __device__ void operator()(float4& r, float4& g, float4& b) const {
        constexpr float kWhite = rpp::PixelTraits<T>::kMax;
        auto mask = [&](float rv, float gv, float bv) {
            return (in_range(rv, c[0]) && in_range(gv, c[1]) && in_range(bv, c[2])) ? kWhite : 0.0f;
        };
        r = make_float4(mask(r.x, g.x, b.x), mask(r.y, g.y, b.y), mask(r.z, g.z, b.z),
                        mask(r.w, g.w, b.w));
        g = r;
        b = r;
    }
};

template <typename T>
struct ThresholdGreyHipOp {
    Cutoffs c;
    __device__ float4 operator()(float4 x) const {
        constexpr float kWhite = rpp::PixelTraits<T>::kMax;
        auto mask = [&](float v) { return in_range(v, c) ? kWhite : 0.0f; };
        return make_float4(mask(x.x), mask(x.y), mask(x.z), mask(x.w));
    }
};

template <typename T>
__device__ Cutoffs cutoffs(const Rpp32f* minTensor, const Rpp32f* maxTensor, int i) {
    constexpr float off = rpp::PixelTraits<T>::kOffset;
    return {minTensor[i] + off, maxTensor[i] + off};
}

// Build image b's op on the device from the per-image, per-channel cutoff tensors.
template <typename T>
struct ThresholdHipParams {
    const Rpp32f *minTensor, *maxTensor;
    __device__ ThresholdHipOp<T> operator()(int b) const {
        ThresholdHipOp<T> op;
        for (int ch = 0; ch < 3; ch++) op.c[ch] = cutoffs<T>(minTensor, maxTensor, b * 3 + ch);
        return op;
    }
};
template <typename T>
struct ThresholdGreyHipParams {
    const Rpp32f *minTensor, *maxTensor;
    __device__ ThresholdGreyHipOp<T> operator()(int b) const {
        return {cutoffs<T>(minTensor, maxTensor, b)};
    }
};

}  // namespace

template <typename T>
RppStatus hip_exec_threshold_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                    RpptDescPtr dstDescPtr, Rpp32f* minTensor, Rpp32f* maxTensor,
                                    RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                    rpp::Handle& handle) {
    if (srcDescPtr->c == 1)
        return rpp::pointwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                                  handle, ThresholdGreyHipParams<T>{minTensor, maxTensor});
    return rpp::pixelwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                              handle, ThresholdHipParams<T>{minTensor, maxTensor});
}

template RppStatus hip_exec_threshold_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*,
                                             Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_threshold_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp32f*,
                                             Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_threshold_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                             Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_threshold_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*,
                                             Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
