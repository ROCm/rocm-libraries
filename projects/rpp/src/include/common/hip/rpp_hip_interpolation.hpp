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
 * @file rpp_hip_interpolation.hpp
 * @brief Nearest-neighbour loads that read zero outside the ROI, for glitch and jitter.
 */

#ifndef RPP_HIP_INTERPOLATION_HPP
#define RPP_HIP_INTERPOLATION_HPP

// /******************** DEVICE INTERPOLATION HELPER FUNCTIONS ********************/

// NEAREST NEIGHBOR INTERPOLATION LOAD HELPERS (separate load routines for each bit depth)

// U8 loads for nearest_neighbor interpolation (1 U8 pixel)

__device__ __forceinline__ void rpp_hip_interpolate1_nearest_neighbor_load_pln1(uchar* srcPtr,
                                                                                float* dstPtr) {
    *dstPtr = (float)*srcPtr;
}

// F32 loads for nearest_neighbor interpolation (1 F32 pixel)

__device__ __forceinline__ void rpp_hip_interpolate1_nearest_neighbor_load_pln1(float* srcPtr,
                                                                                float* dstPtr) {
    *dstPtr = *srcPtr;
}

// I8 loads for nearest_neighbor interpolation (1 I8 pixel)

__device__ __forceinline__ void rpp_hip_interpolate1_nearest_neighbor_load_pln1(schar* srcPtr,
                                                                                float* dstPtr) {
    *dstPtr = (float)*srcPtr;
}

// F16 loads for nearest_neighbor interpolation (1 F16 pixel)

__device__ __forceinline__ void rpp_hip_interpolate1_nearest_neighbor_load_pln1(half* srcPtr,
                                                                                float* dstPtr) {
    *dstPtr = __half2float(*srcPtr);
}

// U8 loads for nearest_neighbor interpolation (3 U8 pixels)

__device__ __forceinline__ void rpp_hip_interpolate3_nearest_neighbor_load_pkd3(uchar* srcPtr,
                                                                                float3* dstPtr_f3) {
    *dstPtr_f3 = make_float3((float)srcPtr[0], (float)srcPtr[1], (float)srcPtr[2]);
}

// F32 loads for nearest_neighbor interpolation (3 F32 pixels)

__device__ __forceinline__ void rpp_hip_interpolate3_nearest_neighbor_load_pkd3(float* srcPtr,
                                                                                float3* dstPtr_f3) {
    float3 src_f3 = *(float3*)srcPtr;
    *dstPtr_f3 = src_f3;
}

// I8 loads for nearest_neighbor interpolation (3 I8 pixels)

__device__ __forceinline__ void rpp_hip_interpolate3_nearest_neighbor_load_pkd3(schar* srcPtr,
                                                                                float3* dstPtr_f3) {
    *dstPtr_f3 = make_float3((float)srcPtr[0], (float)srcPtr[1], (float)srcPtr[2]);
}

// F16 loads for nearest_neighbor interpolation (3 F16 pixels)

__device__ __forceinline__ void rpp_hip_interpolate3_nearest_neighbor_load_pkd3(half* srcPtr,
                                                                                float3* dstPtr_f3) {
    d_half3_s src_h3 = *(d_half3_s*)srcPtr;
    dstPtr_f3->x = __half2float(src_h3.h1[0]);
    dstPtr_f3->y = __half2float(src_h3.h1[1]);
    dstPtr_f3->z = __half2float(src_h3.h1[2]);
}

// NEAREST NEIGHBOR INTERPOLATION EXECUTION HELPERS (templated execution routines for all bit
// depths)

// float nearest neighbor interpolation pln1

template <typename T>
__device__ __forceinline__ void rpp_hip_interpolate1_nearest_neighbor_pln1(
    T* srcPtr, uint srcStrideH, float locSrcX, float locSrcY, int4* roiPtrSrc_i4, float* dst) {
    int2 locSrc;
    locSrc.x = roundf(locSrcX);
    locSrc.y = roundf(locSrcY);

    if ((locSrc.x < roiPtrSrc_i4->x) || (locSrc.y < roiPtrSrc_i4->y) ||
        (locSrc.x > roiPtrSrc_i4->z) || (locSrc.y > roiPtrSrc_i4->w)) {
        *dst = 0.0f;
    } else {
        int srcIdx = locSrc.y * srcStrideH + locSrc.x;
        rpp_hip_interpolate1_nearest_neighbor_load_pln1(srcPtr + srcIdx, dst);
    }
}

// float3 nearest neighbor interpolation pkd3

template <typename T>
__device__ __forceinline__ void rpp_hip_interpolate3_nearest_neighbor_pkd3(
    T* srcPtr, uint srcStrideH, float locSrcX, float locSrcY, int4* roiPtrSrc_i4, float3* dst_f3) {
    int2 locSrc;
    locSrc.x = roundf(locSrcX);
    locSrc.y = roundf(locSrcY);

    if ((locSrc.x < roiPtrSrc_i4->x) || (locSrc.y < roiPtrSrc_i4->y) ||
        (locSrc.x > roiPtrSrc_i4->z) || (locSrc.y > roiPtrSrc_i4->w)) {
        *dst_f3 = MAKE_FLOAT3(0.0f);
    } else {
        int srcIdx = locSrc.y * srcStrideH + locSrc.x * 3;
        rpp_hip_interpolate3_nearest_neighbor_load_pkd3(srcPtr + srcIdx, dst_f3);
    }
}

// d_float8 nearest neighbor interpolation in pln1

template <typename T>
__device__ __forceinline__ void rpp_hip_interpolate8_nearest_neighbor_pln1(
    T* srcPtr, uint srcStrideH, d_float16* locPtrSrc_f16, int4* roiPtrSrc_i4, d_float8* dst_f8) {
    rpp_hip_interpolate1_nearest_neighbor_pln1(srcPtr, srcStrideH, locPtrSrc_f16->f1[0],
                                               locPtrSrc_f16->f1[8], roiPtrSrc_i4,
                                               &(dst_f8->f1[0]));
    rpp_hip_interpolate1_nearest_neighbor_pln1(srcPtr, srcStrideH, locPtrSrc_f16->f1[1],
                                               locPtrSrc_f16->f1[9], roiPtrSrc_i4,
                                               &(dst_f8->f1[1]));
    rpp_hip_interpolate1_nearest_neighbor_pln1(srcPtr, srcStrideH, locPtrSrc_f16->f1[2],
                                               locPtrSrc_f16->f1[10], roiPtrSrc_i4,
                                               &(dst_f8->f1[2]));
    rpp_hip_interpolate1_nearest_neighbor_pln1(srcPtr, srcStrideH, locPtrSrc_f16->f1[3],
                                               locPtrSrc_f16->f1[11], roiPtrSrc_i4,
                                               &(dst_f8->f1[3]));
    rpp_hip_interpolate1_nearest_neighbor_pln1(srcPtr, srcStrideH, locPtrSrc_f16->f1[4],
                                               locPtrSrc_f16->f1[12], roiPtrSrc_i4,
                                               &(dst_f8->f1[4]));
    rpp_hip_interpolate1_nearest_neighbor_pln1(srcPtr, srcStrideH, locPtrSrc_f16->f1[5],
                                               locPtrSrc_f16->f1[13], roiPtrSrc_i4,
                                               &(dst_f8->f1[5]));
    rpp_hip_interpolate1_nearest_neighbor_pln1(srcPtr, srcStrideH, locPtrSrc_f16->f1[6],
                                               locPtrSrc_f16->f1[14], roiPtrSrc_i4,
                                               &(dst_f8->f1[6]));
    rpp_hip_interpolate1_nearest_neighbor_pln1(srcPtr, srcStrideH, locPtrSrc_f16->f1[7],
                                               locPtrSrc_f16->f1[15], roiPtrSrc_i4,
                                               &(dst_f8->f1[7]));
}

// d_float24 nearest neighbor interpolation in pln3

template <typename T>
__device__ __forceinline__ void rpp_hip_interpolate24_nearest_neighbor_pln3(
    T* srcPtr, uint3* srcStridesNCH, d_float16* locPtrSrc_f16, int4* roiPtrSrc_i4,
    d_float24* dst_f24) {
    rpp_hip_interpolate8_nearest_neighbor_pln1(srcPtr, srcStridesNCH->z, locPtrSrc_f16,
                                               roiPtrSrc_i4, &(dst_f24->f8[0]));
    srcPtr += srcStridesNCH->y;
    rpp_hip_interpolate8_nearest_neighbor_pln1(srcPtr, srcStridesNCH->z, locPtrSrc_f16,
                                               roiPtrSrc_i4, &(dst_f24->f8[1]));
    srcPtr += srcStridesNCH->y;
    rpp_hip_interpolate8_nearest_neighbor_pln1(srcPtr, srcStridesNCH->z, locPtrSrc_f16,
                                               roiPtrSrc_i4, &(dst_f24->f8[2]));
}

template <typename T>
__device__ __forceinline__ void rpp_hip_interpolate24_nearest_neighbor_pln3(
    T* srcPtr, uint2* srcStridesCH, d_float16* locPtrSrc_f16, int4* roiPtrSrc_i4,
    d_float24* dst_f24) {
    rpp_hip_interpolate8_nearest_neighbor_pln1(srcPtr, srcStridesCH->y, locPtrSrc_f16, roiPtrSrc_i4,
                                               &(dst_f24->f8[0]));
    srcPtr += srcStridesCH->x;
    rpp_hip_interpolate8_nearest_neighbor_pln1(srcPtr, srcStridesCH->y, locPtrSrc_f16, roiPtrSrc_i4,
                                               &(dst_f24->f8[1]));
    srcPtr += srcStridesCH->x;
    rpp_hip_interpolate8_nearest_neighbor_pln1(srcPtr, srcStridesCH->y, locPtrSrc_f16, roiPtrSrc_i4,
                                               &(dst_f24->f8[2]));
}

// d_float24 nearest neighbor interpolation in pkd3

template <typename T>
__device__ __forceinline__ void rpp_hip_interpolate24_nearest_neighbor_pkd3(
    T* srcPtr, uint srcStrideH, d_float16* locPtrSrc_f16, int4* roiPtrSrc_i4, d_float24* dst_f24) {
    rpp_hip_interpolate3_nearest_neighbor_pkd3(srcPtr, srcStrideH, locPtrSrc_f16->f1[0],
                                               locPtrSrc_f16->f1[8], roiPtrSrc_i4,
                                               &(dst_f24->f3[0]));
    rpp_hip_interpolate3_nearest_neighbor_pkd3(srcPtr, srcStrideH, locPtrSrc_f16->f1[1],
                                               locPtrSrc_f16->f1[9], roiPtrSrc_i4,
                                               &(dst_f24->f3[1]));
    rpp_hip_interpolate3_nearest_neighbor_pkd3(srcPtr, srcStrideH, locPtrSrc_f16->f1[2],
                                               locPtrSrc_f16->f1[10], roiPtrSrc_i4,
                                               &(dst_f24->f3[2]));
    rpp_hip_interpolate3_nearest_neighbor_pkd3(srcPtr, srcStrideH, locPtrSrc_f16->f1[3],
                                               locPtrSrc_f16->f1[11], roiPtrSrc_i4,
                                               &(dst_f24->f3[3]));
    rpp_hip_interpolate3_nearest_neighbor_pkd3(srcPtr, srcStrideH, locPtrSrc_f16->f1[4],
                                               locPtrSrc_f16->f1[12], roiPtrSrc_i4,
                                               &(dst_f24->f3[4]));
    rpp_hip_interpolate3_nearest_neighbor_pkd3(srcPtr, srcStrideH, locPtrSrc_f16->f1[5],
                                               locPtrSrc_f16->f1[13], roiPtrSrc_i4,
                                               &(dst_f24->f3[5]));
    rpp_hip_interpolate3_nearest_neighbor_pkd3(srcPtr, srcStrideH, locPtrSrc_f16->f1[6],
                                               locPtrSrc_f16->f1[14], roiPtrSrc_i4,
                                               &(dst_f24->f3[6]));
    rpp_hip_interpolate3_nearest_neighbor_pkd3(srcPtr, srcStrideH, locPtrSrc_f16->f1[7],
                                               locPtrSrc_f16->f1[15], roiPtrSrc_i4,
                                               &(dst_f24->f3[7]));
}

#endif  // RPP_HIP_INTERPOLATION_HPP
