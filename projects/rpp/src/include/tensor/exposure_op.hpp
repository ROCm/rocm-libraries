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

#ifndef RPP_EXPOSURE_OP_HPP
#define RPP_EXPOSURE_OP_HPP

#include <cmath>

#include "rpp_op_spec.hpp"
#include "rpp_pixel_traits.hpp"

namespace rpp {

struct ExposureSpec {
    static constexpr DTypeSet dtypes{U8, F16, F32, I8};
    static constexpr LayoutSet layouts{NCHW, NHWC};
    static constexpr ChannelSet channels{1, 3};
    static constexpr bool layoutToggle = true;  // PKD3 <-> PLN3
    static constexpr bool sameDType = true;
};

// dst = src * 2^exposureFactor, in the working range.
struct ExposureOp {
    float mult;
    template <typename V>
    RPP_HOST_DEVICE V operator()(V x) const {
        return x * mult;
    }
};

struct ExposureParams {
    const Rpp32f* exposureFactor;
    RPP_HOST_DEVICE ExposureOp operator()(Rpp32u i) const {
        return ExposureOp{exp2f(exposureFactor[i])};
    }
};

}  // namespace rpp

#endif  // RPP_EXPOSURE_OP_HPP
