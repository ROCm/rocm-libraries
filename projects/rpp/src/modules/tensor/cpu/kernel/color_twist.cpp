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

#include "color_twist_op.hpp"
#include "host_tensor_executors.hpp"
#include "rpp_cpu_pixelwise.hpp"
#include "rpp_cpu_rgb_hsv_conversion.hpp"

namespace {

// The shared HSV conversions, for the driver's scalar and vector channel types.
inline void to_hsv(float& r, float& g, float& b, float& h, float& s, float& v, float& add) {
    rgb_to_hsv(r, g, b, h, s, v, add);
}
inline void to_hsv(rpp::vfloat8& r, rpp::vfloat8& g, rpp::vfloat8& b, rpp::vfloat8& h,
                   rpp::vfloat8& s, rpp::vfloat8& v, rpp::vfloat8& add) {
    rgb_to_hsv(r.v, g.v, b.v, h.v, s.v, v.v, add.v);
}
inline void to_rgb(float& r, float& g, float& b, float& h, float& s, float& v, float& add) {
    hsv_to_rgb(r, g, b, h, s, v, add);
}
inline void to_rgb(rpp::vfloat8& r, rpp::vfloat8& g, rpp::vfloat8& b, rpp::vfloat8& h,
                   rpp::vfloat8& s, rpp::vfloat8& v, rpp::vfloat8& add) {
    hsv_to_rgb(r.v, g.v, b.v, h.v, s.v, v.v, add.v);
}

// Rotates hue by `hue` sextants and scales saturation in [0, 1] RGB, then applies
// x * gain + bias back in T's working range.
struct ColorTwistOp {
    float toUnit, hue, sat, gain, bias;
    template <typename V>
    void operator()(V& r, V& g, V& b) const {
        r = r * toUnit;
        g = g * toUnit;
        b = b * toUnit;
        V h, s, v, add;
        to_hsv(r, g, b, h, s, v, add);
        h = h + (add + hue);
        h = rpp::vselect_ge(h, 6.0f, h - 6.0f, h);
        h = rpp::vselect_ge(h, 0.0f, h, h + 6.0f);
        s = rpp::vmax(rpp::vmin(s * sat, 1.0f), 0.0f);
        to_rgb(r, g, b, h, s, v, add);
        r = r * gain + bias;
        g = g * gain + bias;
        b = b * gain + bias;
    }
};

}  // namespace

template <typename T>
RppStatus color_twist_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                  RpptDescPtr dstDescPtr, Rpp32f* brightnessTensor,
                                  Rpp32f* contrastTensor, Rpp32f* hueTensor,
                                  Rpp32f* saturationTensor, RpptROIPtr roiTensorPtrSrc,
                                  RpptRoiType roiType, rpp::Handle& handle) {
    return rpp::pixelwise_host(
        srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType, handle, [&](Rpp32u b) {
            constexpr float kMax = rpp::PixelTraits<T>::kMax;
            float degrees = std::fmod(hueTensor[b], 360.0f);
            if (degrees < 0.0f) degrees += 360.0f;
            return ColorTwistOp{1.0f / kMax, degrees * (6.0f / 360.0f), saturationTensor[b],
                                brightnessTensor[b] * kMax,
                                contrastTensor[b] * rpp::intensity_scale<T>()};
        });
}

template RppStatus color_twist_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*,
                                           Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                           rpp::Handle&);
template RppStatus color_twist_host_tensor(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr, Rpp32f*,
                                           Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                           rpp::Handle&);
template RppStatus color_twist_host_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                           Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                           rpp::Handle&);
template RppStatus color_twist_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*,
                                           Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                           rpp::Handle&);
