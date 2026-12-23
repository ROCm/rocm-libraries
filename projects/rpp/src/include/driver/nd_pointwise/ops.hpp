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

/**
 * @file ops.hpp
 * @brief Value ops of the element-wise ND operators, shared by HOST and HIP.
 *
 * Each maps stored values of the source type to a stored value of the destination type, with no
 * intensity shift.
 */

#ifndef RPP_DRIVER_ND_POINTWISE_OPS_HPP
#define RPP_DRIVER_ND_POINTWISE_OPS_HPP

#include <cmath>
#include <limits>
#include <type_traits>

#include "driver/core/kernel_math.hpp"

namespace rpp {

// Wide enough that every in-range sum, difference and product of T is exact.
template <typename T>
using NdCompute = std::conditional_t<std::is_integral_v<T> && sizeof(T) == 4, double, float>;

// v as a T: integers saturate, floats are stored unclamped.
template <typename T, typename C>
RPP_FORCE_INLINE T nd_store(C v) {
    if constexpr (std::is_integral_v<T>)
        v = wmin(wmax(v, static_cast<C>(std::numeric_limits<T>::lowest())),
                 static_cast<C>(std::numeric_limits<T>::max()));
    return static_cast<T>(v);
}

template <typename T>
struct NdAdd {
    RPP_FORCE_INLINE T operator()(T a, T b) const {
        using C = NdCompute<T>;
        return nd_store<T>(static_cast<C>(a) + static_cast<C>(b));
    }
};

template <typename T>
struct NdSubtract {
    RPP_FORCE_INLINE T operator()(T a, T b) const {
        using C = NdCompute<T>;
        return nd_store<T>(static_cast<C>(a) - static_cast<C>(b));
    }
};

template <typename T>
struct NdMultiply {
    RPP_FORCE_INLINE T operator()(T a, T b) const {
        using C = NdCompute<T>;
        return nd_store<T>(static_cast<C>(a) * static_cast<C>(b));
    }
};

// a / b, or 0 where b is 0.
template <typename T>
struct NdDivide {
    RPP_FORCE_INLINE float operator()(T a, T b) const {
        using C = NdCompute<T>;
        const C divisor = static_cast<C>(b);
        return divisor == 0 ? 0.0f : static_cast<float>(static_cast<C>(a) / divisor);
    }
};

template <typename T>
struct NdAnd {
    RPP_FORCE_INLINE T operator()(T a, T b) const {
        return static_cast<T>(a & b);
    }
};

template <typename T>
struct NdOr {
    RPP_FORCE_INLINE T operator()(T a, T b) const {
        return static_cast<T>(a | b);
    }
};

template <typename T>
struct NdXor {
    RPP_FORCE_INLINE T operator()(T a, T b) const {
        return static_cast<T>(a ^ b);
    }
};

// log(nextafter(0.0f, 1.0f)), the value of log(0).
constexpr float kLogOfZero = -103.278929903f;

// log(|x|)
template <typename T, typename D>
struct NdLog {
    RPP_FORCE_INLINE D operator()(T x) const {
        const float v = fabsf(static_cast<float>(x));
        return static_cast<D>(v == 0.0f ? kLogOfZero : logf(v));
    }
};

// log(1 + |x|)
struct NdLog1p {
    RPP_FORCE_INLINE float operator()(Rpp16s x) const {
        return log1pf(fabsf(static_cast<float>(x)));
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_ND_POINTWISE_OPS_HPP
