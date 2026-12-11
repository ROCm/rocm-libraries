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

#ifndef RPP_CPU_SIMD_FEATURES_HPP
#define RPP_CPU_SIMD_FEATURES_HPP

#include <immintrin.h>

#include <cmath>

#include "rppdefs.h"

// FAST circle offsets for radius 3 (16 pixels)
// Order: starting from top, going clockwise
static const int FAST_CIRCLE_OFFSETS_X[16] = {0, 1,  2,  3,  3,  3,  2,  1,
                                              0, -1, -2, -3, -3, -3, -2, -1};
static const int FAST_CIRCLE_OFFSETS_Y[16] = {-3, -3, -2, -1, 0, 1,  2,  3,
                                              3,  3,  2,  1,  0, -1, -2, -3};

// Compute linear offsets for FAST circle given row stride
inline void make_fast_circle_offsets(int* offsets, int rowStride) {
    for (int i = 0; i < 16; i++) {
        offsets[i] = FAST_CIRCLE_OFFSETS_Y[i] * rowStride + FAST_CIRCLE_OFFSETS_X[i];
    }
}

// High-speed FAST test: check pixels at positions 0, 4, 8, 12 (top, right, bottom, left)
inline bool fast_high_speed_test(const Rpp8u* center, const int* offsets, Rpp8u threshold) {
    Rpp8u centerVal = *center;
    Rpp8u p0 = center[offsets[0]];
    Rpp8u p4 = center[offsets[4]];
    Rpp8u p8 = center[offsets[8]];
    Rpp8u p12 = center[offsets[12]];

    int brightCount = (p0 > centerVal + threshold) + (p4 > centerVal + threshold) +
                      (p8 > centerVal + threshold) + (p12 > centerVal + threshold);
    int darkCount = (p0 < centerVal - threshold) + (p4 < centerVal - threshold) +
                    (p8 < centerVal - threshold) + (p12 < centerVal - threshold);

    return (brightCount >= 3) || (darkCount >= 3);
}

// Full FAST circle test: find longest contiguous sequence
inline int fast_contiguous_test(const Rpp8u* center, const int* offsets, Rpp8u threshold) {
    Rpp8u centerVal = *center;
    int maxContiguous = 0;
    int contiguousBright = 0;
    int contiguousDark = 0;

    for (int i = 0; i < 25; i++) {
        int idx = i % 16;
        Rpp8u pixel = center[offsets[idx]];

        if (pixel > centerVal + threshold) {
            contiguousBright++;
            contiguousDark = 0;
            maxContiguous = std::max(maxContiguous, contiguousBright);
        } else if (pixel < centerVal - threshold) {
            contiguousDark++;
            contiguousBright = 0;
            maxContiguous = std::max(maxContiguous, contiguousDark);
        } else {
            contiguousBright = 0;
            contiguousDark = 0;
        }
    }

    return maxContiguous;
}

// Compute FAST corner response (sum of absolute differences)
inline Rpp32f compute_fast_response(const Rpp8u* center, const int* offsets) {
    Rpp32f response = 0.0f;
    Rpp8u centerVal = *center;

    for (int i = 0; i < 16; i++) {
        response += std::abs(static_cast<Rpp32f>(center[offsets[i]]) - centerVal);
    }

    return response;
}

#ifdef __AVX2__
// AVX2 optimized Sobel gradient computation for Harris
inline void sobel_gradient_avx2(const Rpp8u* src, int stride, __m256& Ix, __m256& Iy) {
    // Sobel X: [-1 0 +1; -2 0 +2; -1 0 +1]
    // Sobel Y: [-1 -2 -1; 0 0 0; +1 +2 +1]
    __m256i row0 = _mm256_loadu_si256((__m256i*)(src - stride - 1));
    __m256i row1 = _mm256_loadu_si256((__m256i*)(src - 1));
    __m256i row2 = _mm256_loadu_si256((__m256i*)(src + stride - 1));

    // Extract 8-bit values and convert to 32-bit for computation
    // Simplified version - actual implementation needs proper unpacking
    (void)row0;
    (void)row1;
    (void)row2;
    Ix = _mm256_setzero_ps();
    Iy = _mm256_setzero_ps();
}

// AVX2 Hamming distance for binary descriptors
inline int hamming_distance_avx2(const Rpp8u* desc1, const Rpp8u* desc2) {
    __m256i a = _mm256_loadu_si256((__m256i*)desc1);
    __m256i b = _mm256_loadu_si256((__m256i*)desc2);
    __m256i xorResult = _mm256_xor_si256(a, b);

    // Popcount using lookup table method
    __m256i lookup = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1,
                                      2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    __m256i lowMask = _mm256_set1_epi8(0x0F);

    __m256i lo = _mm256_and_si256(xorResult, lowMask);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(xorResult, 4), lowMask);

    __m256i popcnt =
        _mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo), _mm256_shuffle_epi8(lookup, hi));

    __m256i sum8 = _mm256_sad_epu8(popcnt, _mm256_setzero_si256());
    __m128i sum128 =
        _mm_add_epi64(_mm256_extracti128_si256(sum8, 0), _mm256_extracti128_si256(sum8, 1));

    return _mm_extract_epi64(sum128, 0) + _mm_extract_epi64(sum128, 1);
}
#endif  // __AVX2__

// Scalar Sobel gradient computation
inline void sobel_gradient_scalar(const Rpp8u* src, int stride, Rpp32f& Ix, Rpp32f& Iy) {
    Rpp32f p00 = src[-stride - 1];
    Rpp32f p01 = src[-stride];
    Rpp32f p02 = src[-stride + 1];
    Rpp32f p10 = src[-1];
    Rpp32f p12 = src[+1];
    Rpp32f p20 = src[+stride - 1];
    Rpp32f p21 = src[+stride];
    Rpp32f p22 = src[+stride + 1];

    Ix = (-p00 + p02 - 2.0f * p10 + 2.0f * p12 - p20 + p22) / 8.0f;
    Iy = (-p00 - 2.0f * p01 - p02 + p20 + 2.0f * p21 + p22) / 8.0f;
}

// Intensity centroid for orientation computation
inline Rpp32f compute_intensity_centroid_orientation(const Rpp8u* center, int stride,
                                                     int patchRadius) {
    Rpp32f m01 = 0.0f;
    Rpp32f m10 = 0.0f;

    for (int dy = -patchRadius; dy <= patchRadius; dy++) {
        for (int dx = -patchRadius; dx <= patchRadius; dx++) {
            if (dx * dx + dy * dy > patchRadius * patchRadius) continue;

            Rpp32f intensity = static_cast<Rpp32f>(center[dy * stride + dx]);
            m10 += dx * intensity;
            m01 += dy * intensity;
        }
    }

    Rpp32f angle = std::atan2(m01, m10) * 180.0f / 3.14159265358979323846f;
    if (angle < 0.0f) angle += 360.0f;

    return angle;
}

#endif  // RPP_CPU_SIMD_FEATURES_HPP
