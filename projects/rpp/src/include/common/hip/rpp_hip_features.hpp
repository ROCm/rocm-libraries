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

#ifndef RPP_HIP_FEATURES_HPP
#define RPP_HIP_FEATURES_HPP

#include "rppdefs.h"

#ifdef GPU_SUPPORT
#include <hip/hip_runtime.h>

// FAST circle offsets for radius 3 (16 pixels) - device constant memory
__constant__ int d_fastCircleOffsetsX[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
__constant__ int d_fastCircleOffsetsY[16] = {-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3};

// High-speed FAST test on GPU
__device__ __forceinline__ bool fast_high_speed_test_hip(const Rpp8u* center, int stride,
                                                         Rpp8u threshold) {
    Rpp8u centerVal = *center;
    Rpp8u p0 = center[d_fastCircleOffsetsY[0] * stride + d_fastCircleOffsetsX[0]];
    Rpp8u p4 = center[d_fastCircleOffsetsY[4] * stride + d_fastCircleOffsetsX[4]];
    Rpp8u p8 = center[d_fastCircleOffsetsY[8] * stride + d_fastCircleOffsetsX[8]];
    Rpp8u p12 = center[d_fastCircleOffsetsY[12] * stride + d_fastCircleOffsetsX[12]];

    int brightCount = (p0 > centerVal + threshold) + (p4 > centerVal + threshold) +
                      (p8 > centerVal + threshold) + (p12 > centerVal + threshold);
    int darkCount = (p0 < centerVal - threshold) + (p4 < centerVal - threshold) +
                    (p8 < centerVal - threshold) + (p12 < centerVal - threshold);

    return (brightCount >= 3) || (darkCount >= 3);
}

// Full FAST contiguous test on GPU
__device__ __forceinline__ int fast_contiguous_test_hip(const Rpp8u* center, int stride,
                                                        Rpp8u threshold) {
    Rpp8u centerVal = *center;
    int maxContiguous = 0;
    int contiguousBright = 0;
    int contiguousDark = 0;

#pragma unroll
    for (int i = 0; i < 25; i++) {
        int idx = i % 16;
        Rpp8u pixel = center[d_fastCircleOffsetsY[idx] * stride + d_fastCircleOffsetsX[idx]];

        if (pixel > centerVal + threshold) {
            contiguousBright++;
            contiguousDark = 0;
            maxContiguous = max(maxContiguous, contiguousBright);
        } else if (pixel < centerVal - threshold) {
            contiguousDark++;
            contiguousBright = 0;
            maxContiguous = max(maxContiguous, contiguousDark);
        } else {
            contiguousBright = 0;
            contiguousDark = 0;
        }
    }

    return maxContiguous;
}

// Compute FAST corner response on GPU
__device__ __forceinline__ Rpp32f compute_fast_response_hip(const Rpp8u* center, int stride) {
    Rpp32f response = 0.0f;
    Rpp8u centerVal = *center;

#pragma unroll
    for (int i = 0; i < 16; i++) {
        Rpp8u pixel = center[d_fastCircleOffsetsY[i] * stride + d_fastCircleOffsetsX[i]];
        response += fabsf(static_cast<Rpp32f>(pixel) - centerVal);
    }

    return response;
}

// Sobel gradient computation on GPU
__device__ __forceinline__ void sobel_gradient_hip(const Rpp8u* src, int stride, Rpp32f& Ix,
                                                   Rpp32f& Iy) {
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

// Harris corner response on GPU
__device__ __forceinline__ Rpp32f harris_response_hip(const Rpp8u* src, int stride, int blockSize,
                                                      Rpp32f k) {
    Rpp32f sumIx2 = 0.0f;
    Rpp32f sumIy2 = 0.0f;
    Rpp32f sumIxIy = 0.0f;
    int halfBlock = blockSize / 2;

    for (int dy = -halfBlock; dy <= halfBlock; dy++) {
        for (int dx = -halfBlock; dx <= halfBlock; dx++) {
            Rpp32f Ix, Iy;
            sobel_gradient_hip(src + dy * stride + dx, stride, Ix, Iy);

            sumIx2 += Ix * Ix;
            sumIy2 += Iy * Iy;
            sumIxIy += Ix * Iy;
        }
    }

    Rpp32f det = sumIx2 * sumIy2 - sumIxIy * sumIxIy;
    Rpp32f trace = sumIx2 + sumIy2;

    return det - k * trace * trace;
}

// Intensity centroid orientation on GPU
__device__ __forceinline__ Rpp32f compute_orientation_hip(const Rpp8u* center, int stride,
                                                          int patchRadius) {
    Rpp32f m01 = 0.0f;
    Rpp32f m10 = 0.0f;
    int radiusSq = patchRadius * patchRadius;

    for (int dy = -patchRadius; dy <= patchRadius; dy++) {
        for (int dx = -patchRadius; dx <= patchRadius; dx++) {
            if (dx * dx + dy * dy > radiusSq) continue;

            Rpp32f intensity = static_cast<Rpp32f>(center[dy * stride + dx]);
            m10 += dx * intensity;
            m01 += dy * intensity;
        }
    }

    Rpp32f angle = atan2f(m01, m10) * 180.0f / 3.14159265358979323846f;
    if (angle < 0.0f) angle += 360.0f;

    return angle;
}

// Warp-level reduction for keypoint counting
__device__ __forceinline__ int warp_reduce_sum(int val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down(val, offset);
    }
    return val;
}

// Popcount for Hamming distance
__device__ __forceinline__ int popcount32(unsigned int x) {
    return __popc(x);
}

// Hamming distance between two 256-bit (32-byte) descriptors
__device__ __forceinline__ int hamming_distance_hip(const Rpp8u* desc1, const Rpp8u* desc2) {
    int distance = 0;
    const unsigned int* d1 = reinterpret_cast<const unsigned int*>(desc1);
    const unsigned int* d2 = reinterpret_cast<const unsigned int*>(desc2);

#pragma unroll
    for (int i = 0; i < 8; i++) {
        distance += popcount32(d1[i] ^ d2[i]);
    }

    return distance;
}

#endif  // GPU_SUPPORT

#endif  // RPP_HIP_FEATURES_HPP
