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

#ifndef RPP_YUV_TO_RGB_SPEC_HPP
#define RPP_YUV_TO_RGB_SPEC_HPP

#include "dispatch/op_spec.hpp"

namespace rpp {

// NV12 to packed RGB24. The kernel reads pitches and width/height, not the descriptors' shapes.
struct YuvToRgbSpec {
    static constexpr auto supported = configs(config(src(DTypes{U8}), dst(DTypes{U8})));
};

// yuv_to_rgb_cubic_v and yuv_to_rgb_linear_v interpolate between chroma rows.
struct YuvToRgbVerticalSpec {
    static constexpr auto supported = configs(config(src(DTypes{U8}), dst(DTypes{U8})));

    static RppStatus check(const DescView*, Rpp32u width, Rpp32u height) {
        if (height < 2 || width < 2) return RPP_ERROR_INVALID_ARGUMENTS;
        return RPP_SUCCESS;
    }
};

}  // namespace rpp

#endif  // RPP_YUV_TO_RGB_SPEC_HPP
