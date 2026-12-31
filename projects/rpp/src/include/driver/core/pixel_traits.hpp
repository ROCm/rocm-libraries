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
 * @file pixel_traits.hpp
 * @brief Pixel value ranges and source pointers for HOST and HIP drivers.
 *
 * Defines storage offsets, intensity scaling and clamping conventions. Groups source tensors
 * with matching strides so their pointers can advance together.
 */

#ifndef RPP_DRIVER_CORE_PIXEL_TRAITS_HPP
#define RPP_DRIVER_CORE_PIXEL_TRAITS_HPP

#include <cstddef>
#include <type_traits>

#include "rppdefs.h"  // RPP_HOST_DEVICE

#if RPP_BACKEND_HIP
#include <hip/hip_fp16.h>
#endif

namespace rpp {

// Pixelwise ops that reduce a pixel to one value set this: V operator()(V r, V g, V b), written to
// a one-channel destination.
template <typename Op>
struct PixelwiseToOneChannel : std::false_type {};

// How a pixel type maps onto the working range op formulas use, shared by HOST and HIP.
//   kMax    : top of the working range, 255 for integer types and 1 for float types.
//   kOffset : added on load and removed on store; I8 works in the U8 range.
template <typename T>
struct PixelTraits;

template <>
struct PixelTraits<Rpp8u> {
    static constexpr float kMax = 255.0f;
    static constexpr float kOffset = 0.0f;
};

template <>
struct PixelTraits<Rpp8s> {
    static constexpr float kMax = 255.0f;
    static constexpr float kOffset = 128.0f;
};

template <>
struct PixelTraits<Rpp32f> {
    static constexpr float kMax = 1.0f;
    static constexpr float kOffset = 0.0f;
};

template <>
struct PixelTraits<Rpp16f> : PixelTraits<Rpp32f> {};

#if RPP_BACKEND_HIP
template <>
struct PixelTraits<half> : PixelTraits<Rpp32f> {};
#endif

// Scales a parameter given in 0-255 intensity units into T's working range.
template <typename T>
constexpr float intensity_scale() {
    return PixelTraits<T>::kMax / 255.0f;
}

// The stored value of 0 intensity: 0, or -128 for I8.
template <typename T>
RPP_HOST_DEVICE T zero_intensity() {
    return static_cast<T>(0.0f - PixelTraits<T>::kOffset);
}

// Ops whose results are stored as they are, without the clamp to dst's value range (lut writes
// its table entries unchanged). Specialize for the op type, HOST and HIP alike.
template <typename Op>
struct StoresUnclamped : std::false_type {};

// Value ops that return their input unchanged. Elements read exactly (copies, nearest neighbour)
// are then stored as they are, floats unclamped.
template <typename Value>
struct ReturnsInputUnchanged : std::false_type {};

// One or two source tensors with the same shape and strides, offset together.
template <typename T, int N>
struct Srcs {
    static_assert(N == 1 || N == 2, "Srcs takes one or two sources");
    T* p[N];
    RPP_HOST_DEVICE Srcs operator+(std::ptrdiff_t o) const {
        Srcs s = *this;
        for (int i = 0; i < N; i++) s.p[i] += o;
        return s;
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_PIXEL_TRAITS_HPP
