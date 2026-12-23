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

/**
 * @file rpp_cpu_random.hpp
 * @brief Random number generation for HOST kernels.
 *
 * Initializes and advances XORWOW streams and produces uniform and Gaussian samples using
 * scalar, SSE and AVX routines.
 */

#ifndef RPP_CPU_RANDOM_HPP
#define RPP_CPU_RANDOM_HPP

#include "rpp_cpu_simd_load_store.hpp"
#include "rpp_cpu_simd_math.hpp"

#define XORWOW_COUNTER_INC 0x587C5  // Hex 0x587C5 = Dec 362437U - xorwow counter increment
#define XORWOW_EXPONENT_MASK \
    0x3F800000  // Hex 0x3F800000 = Bin 0b111111100000000000000000000000 - 23 bits of mantissa set
                // to 0, 01111111 for the exponent, 0 for the sign bit

alignas(64) const Rpp32u multiseedStreamOffset[8] = {
    0x15E975, 0x2359A3, 0x42CC61, 0x1925A7,
    0x123AA3, 0x21F149, 0x2DDE23, 0x2A93BB};  // Prime numbers for multiseed stream initialization

template <Rpp32s STREAM_SIZE>
inline void rpp_host_rng_xorwow_f32_initialize_multiseed_stream_boxmuller(
    RpptXorwowStateBoxMuller* xorwowInitialState, Rpp32u seed) {
    Rpp32u xorwowSeedStream[STREAM_SIZE];

    // Loop to initialize seed stream of size STREAM_SIZE based on user seed and offset
    for (int i = 0; i < STREAM_SIZE; i++) xorwowSeedStream[i] = seed + multiseedStreamOffset[i];

    // Loop to initialize STREAM_SIZE xorwow initial states for multi-stream random number
    // generation
    for (int i = 0; i < STREAM_SIZE; i++) {
        xorwowInitialState[i].x[0] =
            0x75BCD15 +
            xorwowSeedStream[i];  // state param x[0] offset 123456789U from Marsaglia, G. (2003).
                                  // Xorshift RNGs. Journal of Statistical Software, 8(14), 1–6.
                                  // https://doi.org/10.18637/jss.v008.i14
        xorwowInitialState[i].x[1] =
            0x159A55E5 +
            xorwowSeedStream[i];  // state param x[1] offset 362436069U from Marsaglia, G. (2003).
                                  // Xorshift RNGs. Journal of Statistical Software, 8(14), 1–6.
                                  // https://doi.org/10.18637/jss.v008.i14
        xorwowInitialState[i].x[2] =
            0x1F123BB5 +
            xorwowSeedStream[i];  // state param x[2] offset 521288629U from Marsaglia, G. (2003).
                                  // Xorshift RNGs. Journal of Statistical Software, 8(14), 1–6.
                                  // https://doi.org/10.18637/jss.v008.i14
        xorwowInitialState[i].x[3] =
            0x5491333 +
            xorwowSeedStream[i];  // state param x[3] offset 88675123U from Marsaglia, G. (2003).
                                  // Xorshift RNGs. Journal of Statistical Software, 8(14), 1–6.
                                  // https://doi.org/10.18637/jss.v008.i14
        xorwowInitialState[i].x[4] =
            0x583F19 +
            xorwowSeedStream[i];  // state param x[4] offset 5783321U from Marsaglia, G. (2003).
                                  // Xorshift RNGs. Journal of Statistical Software, 8(14), 1–6.
                                  // https://doi.org/10.18637/jss.v008.i14
        xorwowInitialState[i].counter =
            0x64F0C9 +
            xorwowSeedStream[i];  // state param counter offset 6615241U from Marsaglia, G. (2003).
                                  // Xorshift RNGs. Journal of Statistical Software, 8(14), 1–6.
                                  // https://doi.org/10.18637/jss.v008.i14
        xorwowInitialState[i].boxMullerFlag = 0;
        xorwowInitialState[i].boxMullerExtra = 0.0f;
    }
}

template <typename T>
inline void rpp_host_rng_xorwow_state_offsetted_avx(T* xorwowInitialStatePtr, T& xorwowState,
                                                    Rpp32u offset, __m256i* pxXorwowStateX,
                                                    __m256i* pxXorwowStateCounter) {
    xorwowState = xorwowInitialStatePtr[0];
    xorwowState.x[0] = xorwowInitialStatePtr[0].x[0] + offset;

    __m256i pxOffset = _mm256_set1_epi32(offset);
    pxXorwowStateX[0] = _mm256_add_epi32(
        _mm256_setr_epi32(xorwowInitialStatePtr[0].x[0], xorwowInitialStatePtr[1].x[0],
                          xorwowInitialStatePtr[2].x[0], xorwowInitialStatePtr[3].x[0],
                          xorwowInitialStatePtr[4].x[0], xorwowInitialStatePtr[5].x[0],
                          xorwowInitialStatePtr[6].x[0], xorwowInitialStatePtr[7].x[0]),
        pxOffset);
    pxXorwowStateX[1] = _mm256_setr_epi32(
        xorwowInitialStatePtr[0].x[1], xorwowInitialStatePtr[1].x[1], xorwowInitialStatePtr[2].x[1],
        xorwowInitialStatePtr[3].x[1], xorwowInitialStatePtr[4].x[1], xorwowInitialStatePtr[5].x[1],
        xorwowInitialStatePtr[6].x[1], xorwowInitialStatePtr[7].x[1]);
    pxXorwowStateX[2] = _mm256_setr_epi32(
        xorwowInitialStatePtr[0].x[2], xorwowInitialStatePtr[1].x[2], xorwowInitialStatePtr[2].x[2],
        xorwowInitialStatePtr[3].x[2], xorwowInitialStatePtr[4].x[2], xorwowInitialStatePtr[5].x[2],
        xorwowInitialStatePtr[6].x[2], xorwowInitialStatePtr[7].x[2]);
    pxXorwowStateX[3] = _mm256_setr_epi32(
        xorwowInitialStatePtr[0].x[3], xorwowInitialStatePtr[1].x[3], xorwowInitialStatePtr[2].x[3],
        xorwowInitialStatePtr[3].x[3], xorwowInitialStatePtr[4].x[3], xorwowInitialStatePtr[5].x[3],
        xorwowInitialStatePtr[6].x[3], xorwowInitialStatePtr[7].x[3]);
    pxXorwowStateX[4] = _mm256_setr_epi32(
        xorwowInitialStatePtr[0].x[4], xorwowInitialStatePtr[1].x[4], xorwowInitialStatePtr[2].x[4],
        xorwowInitialStatePtr[3].x[4], xorwowInitialStatePtr[4].x[4], xorwowInitialStatePtr[5].x[4],
        xorwowInitialStatePtr[6].x[4], xorwowInitialStatePtr[7].x[4]);
    *pxXorwowStateCounter =
        _mm256_setr_epi32(xorwowInitialStatePtr[0].counter, xorwowInitialStatePtr[1].counter,
                          xorwowInitialStatePtr[2].counter, xorwowInitialStatePtr[3].counter,
                          xorwowInitialStatePtr[4].counter, xorwowInitialStatePtr[5].counter,
                          xorwowInitialStatePtr[6].counter, xorwowInitialStatePtr[7].counter);
}

inline void rpp_host_rng_xorwow_8_state_update_avx(__m256i* pxXorwowStateXParam,
                                                   __m256i* pxXorwowStateCounterParam) {
    // Initialize avx-xorwow specific constants
    __m256i pxXorwowCounterInc = _mm256_set1_epi32(XORWOW_COUNTER_INC);

    // Save current first and last x-params of xorwow state and compute pxT
    __m256i pxT = pxXorwowStateXParam[0];                    // uint t  = xorwowState->x[0];
    __m256i pxS = pxXorwowStateXParam[4];                    // uint s  = xorwowState->x[4];
    pxT = _mm256_xor_si256(pxT, _mm256_srli_epi32(pxT, 2));  // t ^= t >> 2;
    pxT = _mm256_xor_si256(pxT, _mm256_slli_epi32(pxT, 1));  // t ^= t << 1;
    pxT = _mm256_xor_si256(pxT,
                           _mm256_xor_si256(pxS, _mm256_slli_epi32(pxS, 4)));  // t ^= s ^ (s << 4);

    // Update all 6 xorwow state params
    pxXorwowStateXParam[0] = pxXorwowStateXParam[1];  // xorwowState->x[0] = xorwowState->x[1];
    pxXorwowStateXParam[1] = pxXorwowStateXParam[2];  // xorwowState->x[1] = xorwowState->x[2];
    pxXorwowStateXParam[2] = pxXorwowStateXParam[3];  // xorwowState->x[2] = xorwowState->x[3];
    pxXorwowStateXParam[3] = pxXorwowStateXParam[4];  // xorwowState->x[3] = xorwowState->x[4];
    pxXorwowStateXParam[4] = pxT;                     // xorwowState->x[4] = t;
    *pxXorwowStateCounterParam =
        _mm256_add_epi32(*pxXorwowStateCounterParam,
                         pxXorwowCounterInc);  // xorwowState->counter += XORWOW_COUNTER_INC;
}

inline __m256 rpp_host_rng_xorwow_8_f32_avx(__m256i* pxXorwowStateXParam,
                                            __m256i* pxXorwowStateCounterParam) {
    // Update xorwow state
    rpp_host_rng_xorwow_8_state_update_avx(pxXorwowStateXParam, pxXorwowStateCounterParam);

    // Initialize avx-xorwow specific constants
    __m256i px7FFFFF = _mm256_set1_epi32(0x7FFFFF);
    __m256i pxExponentFloat = _mm256_set1_epi32(XORWOW_EXPONENT_MASK);

    // Create float representation and return 0 <= pxS < 1
    __m256i pxS = _mm256_or_si256(
        pxExponentFloat,
        _mm256_and_si256(_mm256_add_epi32(pxXorwowStateXParam[4], *pxXorwowStateCounterParam),
                         px7FFFFF));  // uint out = (XORWOW_EXPONENT_MASK | ((xorwowState->x[4] +
                                      // xorwowState->counter) & 0x7FFFFF));
    return _mm256_sub_ps(*(__m256*)&pxS, avx_p1);  // return  *(float *)&out - 1;
}

template <typename T>
inline void rpp_host_rng_xorwow_state_update(T* xorwowState) {
    // Save current first and last x-params of xorwow state and compute t
    Rpp32s t = xorwowState->x[0];
    Rpp32s s = xorwowState->x[4];
    t ^= t >> 2;
    t ^= t << 1;
    t ^= s ^ (s << 4);

    // Update all 6 xorwow state params
    xorwowState->x[0] = xorwowState->x[1];  // set new state param x[0]
    xorwowState->x[1] = xorwowState->x[2];  // set new state param x[1]
    xorwowState->x[2] = xorwowState->x[3];  // set new state param x[2]
    xorwowState->x[3] = xorwowState->x[4];  // set new state param x[3]
    xorwowState->x[4] = t;                  // set new state param x[4]
    xorwowState->counter =
        xorwowState->counter + XORWOW_COUNTER_INC;  // set new state param counter
}

template <typename T>
inline Rpp32f rpp_host_rng_xorwow_f32(T* xorwowState) {
    // Update xorwow state
    rpp_host_rng_xorwow_state_update(xorwowState);

    // Create float representation and return 0 <= outFloat < 1
    Rpp32u out = (XORWOW_EXPONENT_MASK | ((xorwowState->x[4] + xorwowState->counter) &
                                          0x7FFFFF));  // bitmask 23 mantissa bits, OR with exponent
    Rpp32f outFloat = *(Rpp32f*)&out;                  // reinterpret out as float
    return outFloat - 1;                               // return 0 <= outFloat < 1
}

#endif  // RPP_CPU_RANDOM_HPP
