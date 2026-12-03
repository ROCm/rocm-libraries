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

#ifndef RPP_POINTWISE_MATH_HPP
#define RPP_POINTWISE_MATH_HPP

#include <cfloat>
#include <cmath>

#include "rppdefs.h"  // RPP_HOST_DEVICE

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

// Math for op functors beyond + - *, overloaded for float (scalar tails) and float4 (HIP). The
// HOST vfloat8 overloads live in rpp_cpu_pointwise.hpp.
namespace rpp {

RPP_HOST_DEVICE inline float vfloor(float x) {
    return floorf(x);
}
RPP_HOST_DEVICE inline float vmin(float x, float hi) {
    return fminf(x, hi);
}
RPP_HOST_DEVICE inline float vmax(float x, float lo) {
    return fmaxf(x, lo);
}
// x^g for x >= 0.
RPP_HOST_DEVICE inline float vpow(float x, float g) {
    return powf(x, g);
}

#if defined(__HIPCC__)
__device__ inline float4 vfloor(float4 v) {
    return make_float4(floorf(v.x), floorf(v.y), floorf(v.z), floorf(v.w));
}
__device__ inline float4 vmin(float4 v, float hi) {
    return make_float4(fminf(v.x, hi), fminf(v.y, hi), fminf(v.z, hi), fminf(v.w, hi));
}
__device__ inline float4 vmax(float4 v, float lo) {
    return make_float4(fmaxf(v.x, lo), fmaxf(v.y, lo), fmaxf(v.z, lo), fmaxf(v.w, lo));
}
// x^g as exp2(g * log2(x)); x is raised to FLT_MIN so 0^g is 0 for g > 0 and 1 for g = 0.
__device__ inline float vpow1(float x, float g) {
    return exp2f(g * log2f(fmaxf(x, FLT_MIN)));
}
__device__ inline float4 vpow(float4 v, float g) {
    return make_float4(vpow1(v.x, g), vpow1(v.y, g), vpow1(v.z, g), vpow1(v.w, g));
}
#endif

}  // namespace rpp

#endif  // RPP_POINTWISE_MATH_HPP
