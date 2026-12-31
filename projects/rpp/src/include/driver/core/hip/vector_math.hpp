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

/**
 * @file vector_math.hpp
 * @brief Four-lane overloads of the math used by ops written once for both backends.
 */

#ifndef RPP_DRIVER_CORE_HIP_VECTOR_MATH_HPP
#define RPP_DRIVER_CORE_HIP_VECTOR_MATH_HPP

#include <hip/hip_runtime.h>

#include "driver/core/kernel_math.hpp"

namespace rpp {

RPP_HOST_DEVICE inline float4 wexp(float4 x) {
    return make_float4(expf(x.x), expf(x.y), expf(x.z), expf(x.w));
}

RPP_HOST_DEVICE inline float4 wsqrt(float4 x) {
    return make_float4(sqrtf(x.x), sqrtf(x.y), sqrtf(x.z), sqrtf(x.w));
}

RPP_HOST_DEVICE inline float4 wrint(float4 x) {
    return make_float4(rintf(x.x), rintf(x.y), rintf(x.z), rintf(x.w));
}

RPP_HOST_DEVICE inline float4 wfloor(float4 x) {
    return make_float4(floorf(x.x), floorf(x.y), floorf(x.z), floorf(x.w));
}

RPP_HOST_DEVICE inline float4 wmax(float4 x, float lo) {
    return make_float4(fmaxf(x.x, lo), fmaxf(x.y, lo), fmaxf(x.z, lo), fmaxf(x.w, lo));
}

RPP_HOST_DEVICE inline float4 wmin(float4 x, float hi) {
    return make_float4(fminf(x.x, hi), fminf(x.y, hi), fminf(x.z, hi), fminf(x.w, hi));
}

// p[i] per lane, i truncated to an index.
RPP_HOST_DEVICE inline float4 load_at(const float* p, float4 i) {
    return make_float4(p[static_cast<int>(i.x)], p[static_cast<int>(i.y)], p[static_cast<int>(i.z)],
                       p[static_cast<int>(i.w)]);
}

// a where x < t, else b.
RPP_HOST_DEVICE inline float4 vselect_lt(float4 x, float t, float4 a, float4 b) {
    return make_float4(x.x < t ? a.x : b.x, x.y < t ? a.y : b.y, x.z < t ? a.z : b.z,
                       x.w < t ? a.w : b.w);
}

template <>
struct Lanes<float4> {
    static constexpr int kWidth = 4;
    RPP_HOST_DEVICE static float4 x(int x) {
        const float f = static_cast<float>(x);
        return make_float4(f, f + 1, f + 2, f + 3);
    }
    RPP_HOST_DEVICE static float4 splat(float v) {
        return make_float4(v, v, v, v);
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_HIP_VECTOR_MATH_HPP
