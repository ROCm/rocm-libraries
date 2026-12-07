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

#ifndef RPP_COLOR_JITTER_OP_HPP
#define RPP_COLOR_JITTER_OP_HPP

#include <cmath>

#include "rpp_op_spec.hpp"

namespace rpp {

struct ColorJitterSpec {
    static constexpr auto supported =
        configs(config(src(DTypes{U8, F16, F32, I8}, Layouts{NCHW, NHWC}, Channels{1, 3}),
                       dst(kSameDType, Layouts{NCHW, NHWC}, kSameChannels)));
};

// Row-major 3x3 color matrix, row c producing output channel c:
//   (contrast + 1) * (L + s*cos(h) * (I - L) + s*sin(h) * R)
// with L the Rec.601 luma matrix (every row the luma weights) and R Haeberli's hue rotation.
inline RPP_HOST_DEVICE void color_jitter_matrix(float contrast, float hueDegrees, float saturation,
                                                float m[9]) {
    constexpr float kLuma[3] = {0.299f, 0.587f, 0.114f};
    constexpr float kRot[9] = {0.168f, 0.330f, -0.497f, -0.328f, 0.035f,
                               0.292f, 1.250f, -1.050f, -0.203f};
    const float radians = hueDegrees * 0.017453292f;
    const float sch = saturation * cosf(radians), ssh = saturation * sinf(radians);
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) {
            const float identity = r == c ? 1.0f : 0.0f;
            m[r * 3 + c] = (contrast + 1.0f) *
                           (kLuma[c] + sch * (identity - kLuma[c]) + ssh * kRot[r * 3 + c]);
        }
}

}  // namespace rpp

#endif  // RPP_COLOR_JITTER_OP_HPP
