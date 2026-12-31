/*
MIT License

Copyright (c) 2019 - 2025 Advanced Micro Devices, Inc.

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

#include <type_traits>

#include "driver/core/cpu/float_rows.hpp"
#include "host_tensor_executors.hpp"
#include "rpp_cpu_simd_math.hpp"

namespace {

const Rpp32f dctCoeff1 = 1.387039845322148f;       // sqrt(2) * cos(pi / 16)
const Rpp32f dctCoeff2 = 1.306562964876377f;       // sqrt(2) * cos(pi / 8)
const Rpp32f dctCoeff3 = 1.175875602419359f;       // sqrt(2) * cos(3 * pi / 16)
const Rpp32f dctCoeff4 = 0.785694958387102f;       // sqrt(2) * cos(5 * pi / 16)
const Rpp32f dctCoeff5 = 0.541196100146197f;       // sqrt(2) * cos(3 * pi / 8)
const Rpp32f dctCoeff6 = 0.275899379282943f;       // sqrt(2) * cos(7 * pi / 16)
const Rpp32f dctNormFactor = 0.3535533905932737f;  // 1 / sqrt(8)

// Coefficients for Y channel
const __m256 pCoeffYR = _mm256_set1_ps(0.299f);
const __m256 pCoeffYG = _mm256_set1_ps(0.587f);
const __m256 pCoeffYB = _mm256_set1_ps(0.114f);

// Coefficients for Cb channel
const __m256 pCoeffCbR = _mm256_set1_ps(-0.168736f);
const __m256 pCoeffCbG = _mm256_set1_ps(-0.331264f);
const __m256 pCoeffCbB = _mm256_set1_ps(0.5f);

// Coefficients for Cr channel
const __m256 pCoeffCrR = _mm256_set1_ps(0.5f);
const __m256 pCoeffCrG = _mm256_set1_ps(-0.418688f);
const __m256 pCoeffCrB = _mm256_set1_ps(-0.081312f);

// Coefficients for YCbCr to RGB conversion
const __m256 pCoeffRCr = _mm256_set1_ps(1.402f);

const __m256 pCoeffGCb = _mm256_set1_ps(-0.344136f);
const __m256 pCoeffGCr = _mm256_set1_ps(-0.714136f);

const __m256 pCoeffBCb = _mm256_set1_ps(1.772f);

// 8-bit range of the level-shifted chroma
const __m256 pChromaMin = _mm256_set1_ps(-128.0f);
const __m256 pChromaMax = _mm256_set1_ps(127.0f);

const __m256i pxMask = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
const __m256 pQuarterFactor = _mm256_set1_ps(0.25f);

alignas(32) const Rpp32f chromaQuantTable[64] = {
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99,
    99, 99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99};

alignas(32) const Rpp32f lumaQuantTable[64] = {
    16, 11, 10, 16, 24,  40,  51,  61,  12, 12, 14, 19, 26,  58,  60,  55,
    14, 13, 16, 24, 40,  57,  69,  56,  14, 17, 22, 29, 51,  87,  80,  62,
    18, 22, 37, 56, 68,  109, 103, 77,  24, 35, 55, 64, 81,  104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99};

// Clamp a value between minVal and maxVal
template <typename T>
inline T clamp(T val, T minVal, T maxVal) {
    return (val < minVal) ? minVal : (val > maxVal) ? maxVal : val;
}

// Percentage the base tables are scaled by for a quality (libjpeg's jpeg_quality_scaling)
inline Rpp32s get_quality_scaling(Rpp32s quality) {
    quality = std::max(1, std::min(100, quality));
    return (quality < 50) ? 5000 / quality : 200 - quality * 2;
}

// libjpeg's (base * scale + 50) / 100 in integers, clamped to the baseline 8-bit range
inline Rpp32f get_quantizer(Rpp32f base, Rpp32s qualityScaling) {
    return clamp((static_cast<Rpp32s>(base) * qualityScaling + 50) / 100, 1, 255);
}

// Upsample 8 values in AVX2 register by duplicating adjacent pairs
inline void upsample_avx2(__m256 input, __m256* p) {
    p[0] = _mm256_permutevar8x32_ps(input, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
    p[1] = _mm256_permutevar8x32_ps(input, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7));
}

// Transpose an 8x8 matrix represented by 8 __m256 rows
inline void transpose_8x8_avx(__m256* p) {
    __m256 temp[16];

    temp[0] = _mm256_unpacklo_ps(p[0], p[2]);
    temp[1] = _mm256_unpackhi_ps(p[0], p[2]);
    temp[2] = _mm256_unpacklo_ps(p[1], p[3]);
    temp[3] = _mm256_unpackhi_ps(p[1], p[3]);
    temp[4] = _mm256_unpacklo_ps(p[4], p[6]);
    temp[5] = _mm256_unpackhi_ps(p[4], p[6]);
    temp[6] = _mm256_unpacklo_ps(p[5], p[7]);
    temp[7] = _mm256_unpackhi_ps(p[5], p[7]);

    temp[8] = _mm256_unpacklo_ps(temp[0], temp[2]);
    temp[9] = _mm256_unpackhi_ps(temp[0], temp[2]);
    temp[10] = _mm256_unpacklo_ps(temp[1], temp[3]);
    temp[11] = _mm256_unpackhi_ps(temp[1], temp[3]);
    temp[12] = _mm256_unpacklo_ps(temp[4], temp[6]);
    temp[13] = _mm256_unpackhi_ps(temp[4], temp[6]);
    temp[14] = _mm256_unpacklo_ps(temp[5], temp[7]);
    temp[15] = _mm256_unpackhi_ps(temp[5], temp[7]);

    // Rearrange for final transposed layout
    p[0] = _mm256_permute2f128_ps(temp[8], temp[12], (2 << 4) | 0);
    p[4] = _mm256_permute2f128_ps(temp[8], temp[12], (3 << 4) | 1);
    p[1] = _mm256_permute2f128_ps(temp[9], temp[13], (2 << 4) | 0);
    p[5] = _mm256_permute2f128_ps(temp[9], temp[13], (3 << 4) | 1);
    p[2] = _mm256_permute2f128_ps(temp[10], temp[14], (2 << 4) | 0);
    p[6] = _mm256_permute2f128_ps(temp[10], temp[14], (3 << 4) | 1);
    p[3] = _mm256_permute2f128_ps(temp[11], temp[15], (2 << 4) | 0);
    p[7] = _mm256_permute2f128_ps(temp[11], temp[15], (3 << 4) | 1);
}

template <typename T>
inline void dct_8x8_1d_core(T* x) {
    T temp[8];

    // Odd part
    temp[0] = x[0] - x[7];
    temp[1] = x[6] - x[1];
    temp[2] = x[2] - x[5];
    temp[3] = x[4] - x[3];

    // Even part
    temp[4] = (x[0] + x[7]) + (x[3] + x[4]);
    temp[5] = (x[0] + x[7]) - (x[3] + x[4]);
    temp[6] = (x[1] + x[6]) + (x[2] + x[5]);
    temp[7] = (x[1] + x[6]) - (x[2] + x[5]);

    // Final output coefficients
    x[0] = dctNormFactor * (temp[4] + temp[6]);
    x[2] = dctNormFactor * ((dctCoeff2 * temp[5]) + (dctCoeff5 * temp[7]));
    x[4] = dctNormFactor * (temp[4] - temp[6]);
    x[6] = dctNormFactor * ((dctCoeff5 * temp[5]) - (dctCoeff2 * temp[7]));

    x[1] = dctNormFactor * ((dctCoeff1 * temp[0]) - (dctCoeff3 * temp[1]) + (dctCoeff4 * temp[2]) -
                            (dctCoeff6 * temp[3]));
    x[3] = dctNormFactor * ((dctCoeff3 * temp[0]) + (dctCoeff6 * temp[1]) - (dctCoeff1 * temp[2]) +
                            (dctCoeff4 * temp[3]));
    x[5] = dctNormFactor * ((dctCoeff4 * temp[0]) + (dctCoeff1 * temp[1]) + (dctCoeff6 * temp[2]) -
                            (dctCoeff3 * temp[3]));
    x[7] = dctNormFactor * ((dctCoeff6 * temp[0]) + (dctCoeff4 * temp[1]) + (dctCoeff3 * temp[2]) +
                            (dctCoeff1 * temp[3]));
}

// 1D inverse DCT core used for reconstructing 8x8 blocks
template <typename T>
inline void dct_inv_8x8_1d_core(T* x) {
    T temp[12];

    // Even part
    temp[0] = x[0] + x[4];
    temp[1] = (dctCoeff2 * x[2]) + (dctCoeff5 * x[6]);
    temp[2] = temp[0] + temp[1];
    temp[3] = temp[0] - temp[1];
    temp[4] = (dctCoeff6 * x[7]) + (dctCoeff1 * x[1]) + (dctCoeff3 * x[3]) + (dctCoeff4 * x[5]);
    temp[5] = (dctCoeff1 * x[7]) - (dctCoeff6 * x[1]) + (dctCoeff4 * x[3]) - (dctCoeff3 * x[5]);

    // Odd part
    temp[6] = x[0] - x[4];
    temp[7] = (dctCoeff5 * x[2]) - (dctCoeff2 * x[6]);
    temp[8] = temp[6] + temp[7];
    temp[9] = temp[6] - temp[7];
    temp[10] = (dctCoeff3 * x[1]) - (dctCoeff4 * x[7]) - (dctCoeff6 * x[3]) - (dctCoeff1 * x[5]);
    temp[11] = (dctCoeff4 * x[1]) + (dctCoeff3 * x[7]) - (dctCoeff1 * x[3]) + (dctCoeff6 * x[5]);

    // Final reconstructed output
    x[0] = dctNormFactor * (temp[2] + temp[4]);
    x[7] = dctNormFactor * (temp[2] - temp[4]);
    x[4] = dctNormFactor * (temp[3] + temp[5]);
    x[3] = dctNormFactor * (temp[3] - temp[5]);

    x[1] = dctNormFactor * (temp[8] + temp[10]);
    x[5] = dctNormFactor * (temp[9] - temp[11]);
    x[2] = dctNormFactor * (temp[9] + temp[11]);
    x[6] = dctNormFactor * (temp[8] - temp[10]);
}

// Performs 1D forward DCT on an 8x8 block, using a specified stride
inline void dct_8x8_1d_avx2(__m256* pVecDct) {
    Rpp32f x[8];

    // Load from AVX register
    for (int i = 0; i < 8; i++)
        x[i] = _mm256_cvtss_f32(_mm256_permutevar8x32_ps(pVecDct[0], _mm256_set1_epi32(i)));

    // Apply DCT core
    dct_8x8_1d_core(x);

    // Pack results back into AVX register
    pVecDct[0] = _mm256_setr_ps(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
}

// Performs 1D inverse DCT on an 8x8 block, using a specified stride
inline void dct_inv_8x8_1d_avx2(__m256* pVecDct) {
    Rpp32f x[8];

    // Extract AVX values to array
    for (int i = 0; i < 8; i++)
        x[i] = _mm256_cvtss_f32(_mm256_permutevar8x32_ps(pVecDct[0], _mm256_set1_epi32(i)));

    // Compute inverse DCT
    dct_inv_8x8_1d_core(x);

    // Store result into AVX register
    pVecDct[0] = _mm256_setr_ps(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
}

inline __m256 accurate_quant_round(__m256 val, __m256 quant) {
    alignas(32) float valArr[8], quantArr[8];
    _mm256_store_ps(valArr, val);
    _mm256_store_ps(quantArr, quant);

    float result[8];
    for (int i = 0; i < 8; i++) {
        float quotient = valArr[i] / quantArr[i];
        float rounded = std::round(quotient);
        result[i] = rounded * quantArr[i];
    }
    return _mm256_setr_ps(result[0], result[1], result[2], result[3], result[4], result[5],
                          result[6], result[7]);
}

// Applies quantization
inline void quantize_block_avx2(__m256* p, const float* quantTable, int qualityParam) {
    Rpp32s qualityScaling = get_quality_scaling(qualityParam);

    for (int i = 0; i < 8; i++) {
        alignas(32) float quantRow[8];
        for (int j = 0; j < 8; j++)
            quantRow[j] = get_quantizer(quantTable[i * 8 + j], qualityScaling);
        p[i] = accurate_quant_round(p[i], _mm256_load_ps(quantRow));  // Quantize
    }
}

// convert rgb to ycbcr buffer
inline void rgb_to_ycbcr_subsampled(__m256* pRgb, __m256* pY, __m256* pCb, __m256* pCr) {
    __m256 pRavg[16], pGavg[16], pBavg[16];
    for (int idxY = 0, idxRGB = 0; idxY < 16; idxY++, idxRGB += 6) {
        // Compute Y
        pY[idxY] = _mm256_fmadd_ps(
            pRgb[idxRGB + 4], pCoeffYB,
            _mm256_fmadd_ps(pRgb[idxRGB + 2], pCoeffYG, _mm256_mul_ps(pRgb[idxRGB], pCoeffYR)));
        pY[idxY + 16] = _mm256_fmadd_ps(
            pRgb[idxRGB + 5], pCoeffYB,
            _mm256_fmadd_ps(pRgb[idxRGB + 3], pCoeffYG, _mm256_mul_ps(pRgb[idxRGB + 1], pCoeffYR)));

        pY[idxY] = _mm256_max_ps(avx_p0, _mm256_min_ps(pY[idxY], avx_p255));
        pY[idxY + 16] = _mm256_max_ps(avx_p0, _mm256_min_ps(pY[idxY + 16], avx_p255));
        pY[idxY] = _mm256_sub_ps(pY[idxY], avx_p128);
        pY[idxY + 16] = _mm256_sub_ps(pY[idxY + 16], avx_p128);

        pRavg[idxY] = _mm256_hadd_ps(pRgb[idxRGB], pRgb[idxRGB + 1]);
        pGavg[idxY] = _mm256_hadd_ps(pRgb[idxRGB + 2], pRgb[idxRGB + 3]);
        pBavg[idxY] = _mm256_hadd_ps(pRgb[idxRGB + 4], pRgb[idxRGB + 5]);

        pRavg[idxY] = _mm256_permutevar8x32_ps(pRavg[idxY], pxMask);
        pGavg[idxY] = _mm256_permutevar8x32_ps(pGavg[idxY], pxMask);
        pBavg[idxY] = _mm256_permutevar8x32_ps(pBavg[idxY], pxMask);
    }
    for (Rpp32s i = 0; i < 16; i += 2) {
        Rpp32s chromaIdx = i >> 1;
        pRavg[i] = _mm256_mul_ps(_mm256_add_ps(pRavg[i], pRavg[i + 1]), pQuarterFactor);
        pGavg[i] = _mm256_mul_ps(_mm256_add_ps(pGavg[i], pGavg[i + 1]), pQuarterFactor);
        pBavg[i] = _mm256_mul_ps(_mm256_add_ps(pBavg[i], pBavg[i + 1]), pQuarterFactor);
        pCb[chromaIdx] = _mm256_fmadd_ps(
            pBavg[i], pCoeffCbB,
            _mm256_fmadd_ps(pGavg[i], pCoeffCbG, _mm256_fmadd_ps(pRavg[i], pCoeffCbR, avx_p128)));
        pCr[chromaIdx] = _mm256_fmadd_ps(
            pBavg[i], pCoeffCrB,
            _mm256_fmadd_ps(pGavg[i], pCoeffCrG, _mm256_fmadd_ps(pRavg[i], pCoeffCrR, avx_p128)));
        pCb[chromaIdx] = _mm256_max_ps(avx_p0, _mm256_min_ps(pCb[chromaIdx], avx_p255));
        pCr[chromaIdx] = _mm256_max_ps(avx_p0, _mm256_min_ps(pCr[chromaIdx], avx_p255));
        pCb[chromaIdx] = _mm256_sub_ps(pCb[chromaIdx], avx_p128);
        pCr[chromaIdx] = _mm256_sub_ps(pCr[chromaIdx], avx_p128);
    }
}

// convert ycbcr buffer to rgb buffer
inline void ycbcr_to_rgb_subsampled(__m256* pY, __m256* pCb, __m256* pCr, __m256* pRgb) {
    for (Rpp32s i = 0; i < 8; i++) {
        // Clamp the reconstructed chroma to the 8-bit range, as for Y below
        pCb[i] = _mm256_min_ps(_mm256_max_ps(pCb[i], pChromaMin), pChromaMax);
        pCr[i] = _mm256_min_ps(_mm256_max_ps(pCr[i], pChromaMin), pChromaMax);
        __m256 cb[2];
        upsample_avx2(pCb[i], &cb[0]);
        __m256 cr[2];
        upsample_avx2(pCr[i], &cr[0]);
        for (Rpp32s j = 0; j < 4; j++) {
            Rpp32s idxY = (i << 1) + (j >> 1) + ((j & 1) << 4);
            Rpp32s idxRGB = i * 12 + ((j >> 1) * 6) + (j & 1);
            __m256 curCb = cb[j % 2];
            __m256 curCr = cr[j % 2];

            pY[idxY] = _mm256_add_ps(pY[idxY], avx_p128);
            pY[idxY] = _mm256_min_ps(_mm256_max_ps(pY[idxY], avx_p0), avx_p255);
            __m256 pR = _mm256_fmadd_ps(pCoeffRCr, curCr, pY[idxY]);

            __m256 pG =
                _mm256_fmadd_ps(pCoeffGCr, curCr, _mm256_fmadd_ps(pCoeffGCb, curCb, pY[idxY]));

            __m256 pB = _mm256_fmadd_ps(pCoeffBCb, curCb, pY[idxY]);

            pR = _mm256_max_ps(avx_p0, _mm256_min_ps(pR, avx_p255));
            pG = _mm256_max_ps(avx_p0, _mm256_min_ps(pG, avx_p255));
            pB = _mm256_max_ps(avx_p0, _mm256_min_ps(pB, avx_p255));

            // Store interleaved R, G, B
            pRgb[idxRGB] = pR;
            pRgb[idxRGB + 2] = pG;
            pRgb[idxRGB + 4] = pB;
        }
    }
}

// process JPEG compression by applying DCT, quantization, and inverse DCT to YCbCr image data.
inline void process_jpeg_compression_distortion(__m256* pRgb, __m256* pY, __m256* pCb, __m256* pCr,
                                                const Rpp32f* lumaQuantTable,
                                                const Rpp32f* chromaQuantTable,
                                                Rpp32s qualityParam) {
    rgb_to_ycbcr_subsampled(pRgb, pY, pCb, pCr);
    for (Rpp32s idxY = 0; idxY < 32; idxY += 8) {
        for (Rpp32s row = 0; row < 8; row++) dct_8x8_1d_avx2(&pY[idxY + row]);
        transpose_8x8_avx(&pY[idxY]);
        for (Rpp32s row = 0; row < 8; row++) dct_8x8_1d_avx2(&pY[idxY + row]);
        transpose_8x8_avx(&pY[idxY]);

        quantize_block_avx2(&pY[idxY], lumaQuantTable, qualityParam);

        transpose_8x8_avx(&pY[idxY]);
        for (Rpp32s row = 0; row < 8; row++) dct_inv_8x8_1d_avx2(&pY[idxY + row]);
        transpose_8x8_avx(&pY[idxY]);
        for (Rpp32s row = 0; row < 8; row++) dct_inv_8x8_1d_avx2(&pY[idxY + row]);
    }

    for (Rpp32s row = 0; row < 8; row++) dct_8x8_1d_avx2(&pCb[row]);
    transpose_8x8_avx(&pCb[0]);
    for (Rpp32s row = 0; row < 8; row++) dct_8x8_1d_avx2(&pCb[row]);
    transpose_8x8_avx(&pCb[0]);

    quantize_block_avx2(pCb, chromaQuantTable, qualityParam);

    transpose_8x8_avx(&pCb[0]);
    for (Rpp32s row = 0; row < 8; row++) dct_inv_8x8_1d_avx2(&pCb[row]);
    transpose_8x8_avx(&pCb[0]);
    for (Rpp32s row = 0; row < 8; row++) dct_inv_8x8_1d_avx2(&pCb[row]);

    for (Rpp32s row = 0; row < 8; row++) dct_8x8_1d_avx2(&pCr[row]);
    transpose_8x8_avx(&pCr[0]);
    for (Rpp32s row = 0; row < 8; row++) dct_8x8_1d_avx2(&pCr[row]);
    transpose_8x8_avx(&pCr[0]);

    quantize_block_avx2(pCr, chromaQuantTable, qualityParam);

    transpose_8x8_avx(&pCr[0]);
    for (Rpp32s row = 0; row < 8; row++) dct_inv_8x8_1d_avx2(&pCr[row]);
    transpose_8x8_avx(&pCr[0]);
    for (Rpp32s row = 0; row < 8; row++) dct_inv_8x8_1d_avx2(&pCr[row]);

    ycbcr_to_rgb_subsampled(pY, pCb, pCr, pRgb);
}

// The 8x8 DCT round trip of a grayscale block, level shifted by 128.
inline void process_gray_block(__m256* p, Rpp32s quality) {
    for (int row = 0; row < 8; row++) p[row] = _mm256_sub_ps(p[row], avx_p128);
    for (int row = 0; row < 8; row++) dct_8x8_1d_avx2(&p[row]);
    transpose_8x8_avx(p);
    for (int row = 0; row < 8; row++) dct_8x8_1d_avx2(&p[row]);
    transpose_8x8_avx(p);
    quantize_block_avx2(p, lumaQuantTable, quality);
    transpose_8x8_avx(p);
    for (int row = 0; row < 8; row++) dct_inv_8x8_1d_avx2(&p[row]);
    transpose_8x8_avx(p);
    for (int row = 0; row < 8; row++) dct_inv_8x8_1d_avx2(&p[row]);
    for (int row = 0; row < 8; row++)
        p[row] = _mm256_max_ps(avx_p0, _mm256_min_ps(_mm256_add_ps(p[row], avx_p128), avx_p255));
}

}  // namespace

// Works through each image one row of MCUs at a time (16x16 pixels for colour, one 8x8 block for
// grayscale): the rows are read as float planes, padded to whole MCUs by repeating the ROI's last
// column and row, processed in place in 0-255, and written back.
template <typename T>
RppStatus jpeg_compression_distortion_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                                  RpptDescPtr dstDescPtr, Rpp32s* qualityTensor,
                                                  RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                                  rpp::Handle& handle) {
    constexpr float kTo255 = std::is_integral_v<T> ? 1.0f : 255.0f;
    const rpp::PlaneSteps srcStep = rpp::plane_steps(srcDescPtr);
    const rpp::PlaneSteps dstStep = rpp::plane_steps(dstDescPtr);
    const int channels = srcDescPtr->c;
    const int mcu = channels == 3 ? 16 : 8;

    return rpp::for_each_image(
        handle, srcDescPtr, dstDescPtr, roiTensorPtrSrc, roiType,
        [&](int b, const RpptROI& roi, Rpp32u intraThreads) {
            const rpp::RoiXywh r{roi.xywhROI.xy.x, roi.xywhROI.xy.y, roi.xywhROI.roiWidth,
                                 roi.xywhROI.roiHeight};
            if (r.w <= 0 || r.h <= 0) return;
            const T* src =
                srcPtr + b * srcDescPtr->strides.nStride + r.y0 * srcStep.h + r.x0 * srcStep.w;
            T* dst = dstPtr + b * dstDescPtr->strides.nStride;
            const Rpp32s quality = qualityTensor[b];
            const int pitch = r.w + 2 * mcu;
            const std::ptrdiff_t plane = static_cast<std::ptrdiff_t>(mcu) * pitch;
            const __m256 to255 = _mm256_set1_ps(kTo255), from255 = _mm256_set1_ps(1.0f / kTo255);

            rpp::for_each_row_buffered(
                (r.h + mcu - 1) / mcu, intraThreads, channels * plane,
                [&](int band, float* buffer) {
                    const int y0 = band * mcu;
                    for (int k = 0; k < mcu; k++)
                        rpp::load_padded_row<rpp::BorderMode::Replicate>(
                            src, srcStep, channels, r, mcu, y0 + k, buffer + k * pitch, plane);
                    float* pixels = buffer + mcu;  // the ROI's first column
                    auto load = [&](int c, int y, int x) {
                        const __m256 v = _mm256_loadu_ps(pixels + c * plane + y * pitch + x);
                        return std::is_integral_v<T> ? v : _mm256_mul_ps(v, to255);
                    };
                    auto store = [&](int c, int y, int x, __m256 v) {
                        if (!std::is_integral_v<T>) v = _mm256_mul_ps(v, from255);
                        _mm256_storeu_ps(pixels + c * plane + y * pitch + x, v);
                    };

                    for (int x = 0; x < r.w; x += mcu) {
                        if (channels == 3) {
                            // R, G, B of each row as two registers each.
                            __m256 pRgb[96], pY[32], pCb[8], pCr[8];
                            for (int y = 0; y < 16; y++)
                                for (int k = 0; k < 6; k++)
                                    pRgb[y * 6 + k] = load(k / 2, y, x + 8 * (k % 2));
                            process_jpeg_compression_distortion(pRgb, pY, pCb, pCr, lumaQuantTable,
                                                                chromaQuantTable, quality);
                            for (int y = 0; y < 16; y++)
                                for (int k = 0; k < 6; k++)
                                    store(k / 2, y, x + 8 * (k % 2), pRgb[y * 6 + k]);
                        } else {
                            __m256 p[8];
                            for (int y = 0; y < 8; y++) p[y] = load(0, y, x);
                            process_gray_block(p, quality);
                            for (int y = 0; y < 8; y++) store(0, y, x, p[y]);
                        }
                    }

                    for (int k = 0; k < mcu && y0 + k < r.h; k++)
                        rpp::store_row_planes(pixels + k * pitch, plane, channels, r.w,
                                              dst + (y0 + k) * dstStep.h, dstStep);
                });
        });
}

#define RPP_INSTANTIATE_JPEG(T)                                    \
    template RppStatus jpeg_compression_distortion_host_tensor<T>( \
        T*, RpptDescPtr, T*, RpptDescPtr, Rpp32s*, RpptROIPtr, RpptRoiType, rpp::Handle&);
RPP_INSTANTIATE_JPEG(Rpp8u)
RPP_INSTANTIATE_JPEG(Rpp16f)
RPP_INSTANTIATE_JPEG(Rpp32f)
RPP_INSTANTIATE_JPEG(Rpp8s)
