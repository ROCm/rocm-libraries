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
 * @file kernel_math.hpp
 * @brief Scalar math and lane helpers shared by HOST and HIP kernels.
 *
 * Provides scalar functions that vector types can overload, a common interface for lane
 * coordinates and loads, and a wrapper for reusing one operation across a batch.
 */

#ifndef RPP_DRIVER_CORE_KERNEL_MATH_HPP
#define RPP_DRIVER_CORE_KERNEL_MATH_HPP

#include <cmath>
#include <type_traits>
#include <utility>

#include "rppdefs.h"  // RPP_HOST_DEVICE

// Scalar math shared by HOST and HIP kernel code. Vector types overload these names in their own
// namespace-rpp headers (vfloat8 in driver/core/cpu/vector_math.hpp), so generic code finds them by
// ADL.

// Unrolled helpers that must not become out-of-line calls on arrays in memory.
#define RPP_FORCE_INLINE RPP_HOST_DEVICE inline __attribute__((always_inline))

namespace rpp {

template <typename Fn, int... I>
RPP_FORCE_INLINE void static_for(const Fn& fn, std::integer_sequence<int, I...>) {
    (fn(std::integral_constant<int, I>{}), ...);
}

// Calls fn(std::integral_constant<int, t>) for t in [0, N), unrolled.
template <int N, typename Fn>
RPP_FORCE_INLINE void static_for(const Fn& fn) {
    static_for(fn, std::make_integer_sequence<int, N>{});
}

// Nearest integer, ties to even.
RPP_HOST_DEVICE inline float wrint(float x) {
    return rintf(x);
}
// p[i], i truncated to an index.
RPP_HOST_DEVICE inline float load_at(const float* p, float i) {
    return p[static_cast<int>(i)];
}

RPP_HOST_DEVICE inline float wmin(float a, float b) {
    return a < b ? a : b;
}
RPP_HOST_DEVICE inline float wmax(float a, float b) {
    return a > b ? a : b;
}
RPP_HOST_DEVICE inline double wmin(double a, double b) {
    return a < b ? a : b;
}
RPP_HOST_DEVICE inline double wmax(double a, double b) {
    return a > b ? a : b;
}
// x * a + b, fused; vfloat8 and float4 overloads live with their drivers.
RPP_HOST_DEVICE inline float vfma(float x, float a, float b) {
    return fmaf(x, a, b);
}
RPP_HOST_DEVICE inline float wfloor(float x) {
    return floorf(x);
}
RPP_HOST_DEVICE inline float wabs(float x) {
    return fabsf(x);
}
RPP_HOST_DEVICE inline float wsqrt(float x) {
    return sqrtf(x);
}
RPP_HOST_DEVICE inline float wcos(float x) {
    return cosf(x);
}
RPP_HOST_DEVICE inline float wexp(float x) {
    return expf(x);
}

// a where x < t, else b.
RPP_HOST_DEVICE inline float vselect_lt(float x, float t, float a, float b) {
    return x < t ? a : b;
}

// A params functor giving every image the same op.
template <typename Op>
struct SameOp {
    Op op;
    RPP_HOST_DEVICE Op operator()(int) const {
        return op;
    }
};

// Lane helpers for code generic over V; vector types specialize this.
template <typename V>
struct Lanes;

template <>
struct Lanes<float> {
    RPP_HOST_DEVICE static float splat(float v) {
        return v;
    }
    RPP_HOST_DEVICE static float x(int x) {
        return static_cast<float>(x);
    }
    RPP_HOST_DEVICE static float load(const float* p) {
        return *p;
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_KERNEL_MATH_HPP
