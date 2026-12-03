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

#ifndef RPP_GAMMA_CORRECTION_OP_HPP
#define RPP_GAMMA_CORRECTION_OP_HPP

#include "rpp_op_spec.hpp"
#include "rpp_pixel_traits.hpp"
#include "rpp_pointwise_math.hpp"

namespace rpp {

struct GammaCorrectionSpec {
    static constexpr DTypeSet dtypes{U8, F16, F32, I8};
    static constexpr LayoutSet layouts{NCHW, NHWC};
    static constexpr ChannelSet channels{1, 3};
    static constexpr bool layoutToggle = true;  // PKD3 <-> PLN3
    static constexpr bool sameDType = true;
};

// dst = (src / hi)^gamma * hi, with src clamped to the working range [0, hi].
struct GammaCorrectionOp {
    float hi, gamma;
    template <typename V>
    RPP_HOST_DEVICE V operator()(V x) const {
        return vpow(vmax(vmin(x, hi), 0.0f) * (1.0f / hi), gamma) * hi;
    }
};

template <typename T>
struct GammaCorrectionParams {
    const Rpp32f* gamma;
    RPP_HOST_DEVICE GammaCorrectionOp operator()(Rpp32u i) const {
        return GammaCorrectionOp{PixelTraits<T>::kMax, gamma[i]};
    }
};

}  // namespace rpp

#endif  // RPP_GAMMA_CORRECTION_OP_HPP
