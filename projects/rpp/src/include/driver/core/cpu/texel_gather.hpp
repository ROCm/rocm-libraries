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
 * @file texel_gather.hpp
 * @brief Gathers scattered texels into float vectors on HOST.
 */

#ifndef RPP_DRIVER_CORE_CPU_TEXEL_GATHER_HPP
#define RPP_DRIVER_CORE_CPU_TEXEL_GATHER_HPP

#include <cstring>
#include <type_traits>

#include "driver/core/cpu/iteration.hpp"
#include "driver/core/cpu/vector_math.hpp"

namespace rpp {

// Reads 8 texels of one image at element offsets off from img, as floats in the working range; a
// lane outside mask reads 0. Elements narrower than 4 bytes are gathered as 4-byte words from no
// further than lim, the last offset a word may start at, and shifted down.
template <typename T>
struct TexelGather {
    static constexpr int kSize = sizeof(T);
    static constexpr int kWordSlack = 4 / kSize - 1;  // elements a word reads past its first

    // Word lanes holding the element at off in their low bits.
    static __m256i words(const T* img, __m256i off, __m256i mask, __m256i lim) {
        const __m256i start = _mm256_min_epi32(off, lim);
        alignas(32) int o[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(o), _mm256_and_si256(start, mask));
        asm volatile("" : : "r"(o) : "memory");
        const auto word = [&](int l) {
            int w;
            std::memcpy(&w, img + o[l], 4);
            return w;
        };
        const __m256i w = _mm256_and_si256(_mm256_setr_epi32(word(0), word(1), word(2), word(3),
                                                             word(4), word(5), word(6), word(7)),
                                           mask);
        return _mm256_srlv_epi32(
            w, _mm256_slli_epi32(_mm256_sub_epi32(off, start), kSize == 1 ? 3 : 4));
    }

    // The low byte of each word lane in the working range.
    static vfloat8 byte_lanes(__m256i w, __m256i mask) {
        __m256i b = _mm256_and_si256(w, _mm256_set1_epi32(0xFF));
        if constexpr (std::is_same_v<T, Rpp8s>) b = _mm256_xor_si256(b, _mm256_set1_epi32(0x80));
        return {_mm256_and_ps(_mm256_cvtepi32_ps(b), _mm256_castsi256_ps(mask))};
    }

    // The element in the low bits of each word lane, as floats in the working range.
    static vfloat8 lanes(__m256i w, __m256i mask) {
        if constexpr (kSize == 2) {
            const __m256i h = _mm256_and_si256(w, _mm256_set1_epi32(0xFFFF));
            const __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi32(h, h), 0x08);
            return {_mm256_and_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(p)),
                                  _mm256_castsi256_ps(mask))};
        } else {
            return byte_lanes(w, mask);
        }
    }

    static vfloat8 read(const T* img, __m256i off, __m256i mask, __m256i lim) {
        if constexpr (std::is_same_v<T, Rpp32f>) {
            alignas(32) int o[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(o), _mm256_and_si256(off, mask));
            asm volatile("" : : "r"(o) : "memory");
            const __m256 v = _mm256_setr_ps(img[o[0]], img[o[1]], img[o[2]], img[o[3]], img[o[4]],
                                            img[o[5]], img[o[6]], img[o[7]]);
            return {_mm256_and_ps(v, _mm256_castsi256_ps(mask))};
        } else {
            return lanes(words(img, off, mask, lim), mask);
        }
    }

    // Every channel of 8 texels at off, the offset of channel 0. A packed byte pixel comes in one
    // word.
    template <int C, bool Pkd3>
    static void read_pixels(const T* img, PlaneSteps s, __m256i off, __m256i mask, __m256i lim,
                            vfloat8 (&v)[C]) {
        if constexpr (Pkd3 && kSize == 1) {
            const __m256i w = words(img, off, mask, lim);
            v[0] = byte_lanes(w, mask);
            v[1] = byte_lanes(_mm256_srli_epi32(w, 8), mask);
            v[2] = byte_lanes(_mm256_srli_epi32(w, 16), mask);
        } else {
            for (int c = 0; c < C; c++)
                v[c] = read(img, _mm256_add_epi32(off, _mm256_set1_epi32(c * s.c)), mask, lim);
        }
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_CPU_TEXEL_GATHER_HPP
