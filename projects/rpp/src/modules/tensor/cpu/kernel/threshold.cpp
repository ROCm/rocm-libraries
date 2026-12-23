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

#include "driver/pixelwise/cpu.hpp"
#include "driver/pointwise/cpu.hpp"
#include "host_tensor_executors.hpp"

namespace {

// Per-channel cutoffs in T's working range (I8 shifted like the pixels).
struct Cutoffs {
    float lo, hi;
};

inline bool in_range(float x, Cutoffs c) {
    return x >= c.lo && x <= c.hi;
}
inline __m256 in_range(rpp::vfloat8 x, Cutoffs c) {
    return _mm256_and_ps(_mm256_cmp_ps(x.v, _mm256_set1_ps(c.lo), _CMP_GE_OQ),
                         _mm256_cmp_ps(x.v, _mm256_set1_ps(c.hi), _CMP_LE_OQ));
}

// dst = white if every channel of the pixel is inside its cutoffs, else black.
template <typename T>
struct ThresholdOp {
    Cutoffs c[3];
    static constexpr float kWhite = rpp::PixelTraits<T>::kMax;
    void operator()(float& r, float& g, float& b) const {
        r = g = b = (in_range(r, c[0]) && in_range(g, c[1]) && in_range(b, c[2])) ? kWhite : 0.0f;
    }
    void operator()(rpp::vfloat8& r, rpp::vfloat8& g, rpp::vfloat8& b) const {
        const __m256 in =
            _mm256_and_ps(_mm256_and_ps(in_range(r, c[0]), in_range(g, c[1])), in_range(b, c[2]));
        r.v = g.v = b.v = _mm256_and_ps(in, _mm256_set1_ps(kWhite));
    }
};

template <typename T>
struct ThresholdGreyOp {
    Cutoffs c;
    static constexpr float kWhite = rpp::PixelTraits<T>::kMax;
    float operator()(float x) const {
        return in_range(x, c) ? kWhite : 0.0f;
    }
    rpp::vfloat8 operator()(rpp::vfloat8 x) const {
        return {_mm256_and_ps(in_range(x, c), _mm256_set1_ps(kWhite))};
    }
};

template <typename T>
Cutoffs cutoffs(const Rpp32f* minTensor, const Rpp32f* maxTensor, Rpp32u i) {
    constexpr float off = rpp::PixelTraits<T>::kOffset;
    return {minTensor[i] + off, maxTensor[i] + off};
}

}  // namespace

namespace rpp {

// The mask of a byte is exact, so U8/I8 single-channel images look it up instead.
template <typename T>
struct HostByteLut<ThresholdGreyOp<T>> : std::true_type {};

}  // namespace rpp

template <typename T>
RppStatus threshold_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32f* minTensor, Rpp32f* maxTensor,
                                RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                rpp::Handle& handle) {
    if (srcDescPtr->c == 1)
        return rpp::pointwise_host(
            srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType, handle,
            [&](Rpp32u b) { return ThresholdGreyOp<T>{cutoffs<T>(minTensor, maxTensor, b)}; });
    return rpp::pixelwise_host(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                               handle, [&](Rpp32u b) {
                                   ThresholdOp<T> op;
                                   for (Rpp32u ch = 0; ch < 3; ch++)
                                       op.c[ch] = cutoffs<T>(minTensor, maxTensor, b * 3 + ch);
                                   return op;
                               });
}

template RppStatus threshold_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*, Rpp32f*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus threshold_host_tensor(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr, Rpp32f*,
                                         Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus threshold_host_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                         Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus threshold_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*, Rpp32f*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
