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

#ifndef RPP_SOBEL_FILTER_SPEC_HPP
#define RPP_SOBEL_FILTER_SPEC_HPP

#include "dispatch/op_spec.hpp"

namespace rpp {

// A 3-channel source is converted to greyscale first, so dst is always one-channel NCHW.
struct SobelFilterSpec {
    static constexpr auto supported =
        configs(config(src(DTypes{U8, F16, F32, I8}, Layouts{NCHW, NHWC}, Channels{1, 3}),
                       dst(kSameDType, Layouts{NCHW}, Channels{1})));

    // sobelType is 0 (X gradient), 1 (Y gradient) or 2 (XY gradient).
    static RppStatus check(const DescView*, Rpp32u sobelType, Rpp32u kernelSize) {
        if (kernelSize != 3 && kernelSize != 5 && kernelSize != 7)
            return RPP_ERROR_INVALID_ARGUMENTS;
        if (sobelType > 2) return RPP_ERROR_INVALID_ARGUMENTS;
        return RPP_SUCCESS;
    }
};

}  // namespace rpp

#endif  // RPP_SOBEL_FILTER_SPEC_HPP
