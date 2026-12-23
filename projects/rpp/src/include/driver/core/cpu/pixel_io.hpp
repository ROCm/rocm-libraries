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
 * @file pixel_io.hpp
 * @brief Pixel loads and stores for HOST image kernels.
 *
 * Converts packed and planar data to and from SIMD registers in the working
 * range. Provides mirrored loads and scalar conversions for row tails.
 */

#ifndef RPP_DRIVER_CORE_CPU_PIXEL_IO_HPP
#define RPP_DRIVER_CORE_CPU_PIXEL_IO_HPP

#include <algorithm>
#include <cmath>

#include "driver/core/pixel_traits.hpp"
#include "rpp_cpu_common.hpp"

namespace rpp {

// Per-dtype HOST loads and stores. Vector loads widen to f32 in the working range (I8 shifted
// into the U8 range); vector stores narrow back with rounding and saturation. Float stores clamp
// to [0, 1] unless Clamp is false.
//   kStep3 : elements per PKD3 <-> PLN3 step (3 channels), kStep : elements per same-layout step
//   kOverread3 : elements load_pkd3 reads past its kStep3; every other load and store is exact
// The _mirror loads return a step's pixels in reverse order and read no further than the others.
template <typename T>
struct HostPixelIO;

template <>
struct HostPixelIO<Rpp8u> {
    static constexpr int kStep3 = 48, kStep = 16, kOverread3 = 4;
    static void load_pkd3(Rpp8u* s, __m256* p) {
        rpp_load48_u8pkd3_to_f32pln3_avx(s, p);
    }
    static void load_pln3(Rpp8u* r, Rpp8u* g, Rpp8u* b, __m256* p) {
        rpp_load48_u8pln3_to_f32pln3_avx(r, g, b, p);
    }
    template <bool Clamp = true>
    static void store_pkd3(Rpp8u* d, __m256* p) {
        rpp_store48_f32pln3_to_u8pkd3_avx(d, p);
    }
    template <bool Clamp = true>
    static void store_pln3(Rpp8u* r, Rpp8u* g, Rpp8u* b, __m256* p) {
        rpp_store48_f32pln3_to_u8pln3_avx(r, g, b, p);
    }
    static void load(Rpp8u* s, __m256* p) {
        rpp_load16_u8_to_f32_avx(s, p);
    }
    static void load_pkd3_mirror(Rpp8u* s, __m256* p) {
        rpp_load48_u8pkd3_to_f32pln3_mirror_avx(s, p);
    }
    static void load_mirror(Rpp8u* s, __m256* p) {
        rpp_load16_u8_to_f32_mirror_avx(s, p);
    }
    template <bool Clamp = true>
    static void store(Rpp8u* d, __m256* p) {
        rpp_store16_f32_to_u8_avx(d, p);
    }
    static float to_float(Rpp8u v) {
        return v;
    }
    template <bool Clamp = true>
    static Rpp8u from_float(float v) {
        return static_cast<Rpp8u>(std::clamp(std::nearbyintf(v), 0.0f, 255.0f));
    }
};

template <>
struct HostPixelIO<Rpp8s> {
    static constexpr int kStep3 = 48, kStep = 16, kOverread3 = 4;
    static void load_pkd3(Rpp8s* s, __m256* p) {
        rpp_load48_i8pkd3_to_f32pln3_avx(s, p);
    }
    static void load_pln3(Rpp8s* r, Rpp8s* g, Rpp8s* b, __m256* p) {
        rpp_load48_i8pln3_to_f32pln3_avx(r, g, b, p);
    }
    template <bool Clamp = true>
    static void store_pkd3(Rpp8s* d, __m256* p) {
        rpp_store48_f32pln3_to_i8pkd3_avx(d, p);
    }
    template <bool Clamp = true>
    static void store_pln3(Rpp8s* r, Rpp8s* g, Rpp8s* b, __m256* p) {
        rpp_store48_f32pln3_to_i8pln3_avx(r, g, b, p);
    }
    static void load(Rpp8s* s, __m256* p) {
        rpp_load16_i8_to_f32_avx(s, p);
    }
    static void load_pkd3_mirror(Rpp8s* s, __m256* p) {
        rpp_load48_i8pkd3_to_f32pln3_mirror_avx(s, p);
    }
    static void load_mirror(Rpp8s* s, __m256* p) {
        rpp_load16_i8_to_f32_mirror_avx(s, p);
    }
    template <bool Clamp = true>
    static void store(Rpp8s* d, __m256* p) {
        rpp_store16_f32_to_i8_avx(d, p);
    }
    static float to_float(Rpp8s v) {
        return v + PixelTraits<Rpp8s>::kOffset;
    }
    template <bool Clamp = true>
    static Rpp8s from_float(float v) {
        return static_cast<Rpp8s>(std::clamp(std::nearbyintf(v), 0.0f, 255.0f) -
                                  PixelTraits<Rpp8s>::kOffset);
    }
};

template <>
struct HostPixelIO<Rpp32f> {
    static constexpr int kStep3 = 24, kStep = 8, kOverread3 = 1;
    static void load_pkd3(Rpp32f* s, __m256* p) {
        rpp_load24_f32pkd3_to_f32pln3_avx(s, p);
    }
    static void load_pln3(Rpp32f* r, Rpp32f* g, Rpp32f* b, __m256* p) {
        rpp_load24_f32pln3_to_f32pln3_avx(r, g, b, p);
    }
    template <bool Clamp = true>
    static void store_pkd3(Rpp32f* d, __m256* p) {
        if constexpr (Clamp) rpp_pixel_check_0to1(p, 3);
        rpp_store24_f32pln3_to_f32pkd3_avx(d, p);
    }
    template <bool Clamp = true>
    static void store_pln3(Rpp32f* r, Rpp32f* g, Rpp32f* b, __m256* p) {
        if constexpr (Clamp) rpp_pixel_check_0to1(p, 3);
        rpp_store24_f32pln3_to_f32pln3_avx(r, g, b, p);
    }
    static void load(Rpp32f* s, __m256* p) {
        rpp_load8_f32_to_f32_avx(s, p);
    }
    static void load_pkd3_mirror(Rpp32f* s, __m256* p) {
        rpp_load24_f32pkd3_to_f32pln3_mirror_avx(s, p);
    }
    static void load_mirror(Rpp32f* s, __m256* p) {
        rpp_load8_f32_to_f32_mirror_avx(s, p);
    }
    template <bool Clamp = true>
    static void store(Rpp32f* d, __m256* p) {
        if constexpr (Clamp) rpp_pixel_check_0to1(p, 1);
        rpp_store8_f32_to_f32_avx(d, p);
    }
    static float to_float(Rpp32f v) {
        return v;
    }
    template <bool Clamp = true>
    static Rpp32f from_float(float v) {
        return Clamp ? std::clamp(v, 0.0f, 1.0f) : v;
    }
};

template <>
struct HostPixelIO<Rpp16f> {
    static constexpr int kStep3 = 24, kStep = 8, kOverread3 = 5;
    static void load_pkd3(Rpp16f* s, __m256* p) {
        rpp_load24_f16pkd3_to_f32pln3_avx(s, p);
    }
    static void load_pln3(Rpp16f* r, Rpp16f* g, Rpp16f* b, __m256* p) {
        rpp_load24_f16pln3_to_f32pln3_avx(r, g, b, p);
    }
    template <bool Clamp = true>
    static void store_pkd3(Rpp16f* d, __m256* p) {
        if constexpr (Clamp) rpp_pixel_check_0to1(p, 3);
        rpp_store24_f32pln3_to_f16pkd3_avx(d, p);
    }
    template <bool Clamp = true>
    static void store_pln3(Rpp16f* r, Rpp16f* g, Rpp16f* b, __m256* p) {
        if constexpr (Clamp) rpp_pixel_check_0to1(p, 3);
        rpp_store24_f32pln3_to_f16pln3_avx(r, g, b, p);
    }
    static void load(Rpp16f* s, __m256* p) {
        rpp_load8_f16_to_f32_avx(s, p);
    }
    static void load_pkd3_mirror(Rpp16f* s, __m256* p) {
        rpp_load24_f16pkd3_to_f32pln3_mirror_avx(s, p);
    }
    static void load_mirror(Rpp16f* s, __m256* p) {
        rpp_load8_f16_to_f32_mirror_avx(s, p);
    }
    template <bool Clamp = true>
    static void store(Rpp16f* d, __m256* p) {
        if constexpr (Clamp) rpp_pixel_check_0to1(p, 1);
        rpp_store8_f32_to_f16_avx(d, p);
    }
    static float to_float(Rpp16f v) {
        return static_cast<float>(v);
    }
    template <bool Clamp = true>
    static Rpp16f from_float(float v) {
        return static_cast<Rpp16f>(Clamp ? std::clamp(v, 0.0f, 1.0f) : v);
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_CPU_PIXEL_IO_HPP
