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

#ifndef RPP_POSTERIZE_OP_HPP
#define RPP_POSTERIZE_OP_HPP

#include "rpp_op_spec.hpp"
#include "rpp_pixel_traits.hpp"
#include "rpp_pointwise_math.hpp"

namespace rpp {

struct PosterizeSpec {
    static constexpr auto supported =
        configs(config(src(DTypes{U8, F16, F32, I8}, Layouts{NCHW, NHWC}, Channels{1, 3}),
                       dst(kSameDType, Layouts{NCHW, NHWC}, kSameChannels)));

    static RppStatus check(const DescView* d, const Rpp8u* levelBits) {
        for (Rpp32u i = 0; i < d[0].n; i++)
            if (levelBits[i] > 8) return RPP_ERROR_INVALID_ARGUMENTS;
        return RPP_SUCCESS;
    }
};

// Keeps the top levelBits bits of each 8-bit intensity i: dst = i & mask, which is
// floor(i / step) * step for step = 2^(8 - levelBits). With i = round(v) of a working-range value
// scaled to 0-255 and rounded half up, floor(round(v) / step) == floor((v + 0.5) / step), so one
// multiply-add and one floor do it. Inputs above the range are capped here; below it the result is
// negative and the store's clamp makes it 0, as masking a clamped 0 would.
struct PosterizeOp {
    float hi;       // top of the working range
    float scale;    // working range -> units of step
    float bias;     // half an 8-bit level, in units of step
    float unscale;  // units of step -> working range
    Rpp32u mask;    // the same thing as a byte mask, for native 8-bit paths
    template <typename V>
    RPP_HOST_DEVICE V operator()(V x) const {
        return vfloor(vmin(x, hi) * scale + bias) * unscale;
    }
};

template <typename T>
struct PosterizeParams {
    const Rpp8u* levelBits;
    RPP_HOST_DEVICE PosterizeOp operator()(Rpp32u i) const {
        const float step = static_cast<float>(1u << (8 - levelBits[i]));
        const float toU8 = 1.0f / intensity_scale<T>();
        const Rpp32u mask = (0xFFu << (8 - levelBits[i])) & 0xFFu;
        return PosterizeOp{PixelTraits<T>::kMax, toU8 / step, 0.5f / step, step / toU8, mask};
    }
};

}  // namespace rpp

#endif  // RPP_POSTERIZE_OP_HPP
