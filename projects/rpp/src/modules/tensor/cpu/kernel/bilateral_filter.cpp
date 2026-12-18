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

#include "host_tensor_executors.hpp"
#include "rpp_cpu_simd_math.hpp"

/*
bilateral_filter -- HOST kernel. Spec: utilities/test/src/reference/bilateral_filter_ref.hpp

  dst = sum(w * v) / sum(w) over a KxK window (K = 3/5/7/9), each channel on its own, with
  w = exp(-(dy^2 + dx^2) / (2 sigmaS^2)) * exp(-(v - v0)^2 / (2 sigmaR^2)), sigmas per image.
  REPLICATE border clamped to the ROI. U8/I8 round then clamp; F16/F32 clamp to [0, 1].

  Every layout pair runs through one planar F32 core:
    1. Load:   src row -> planar F32 rows padded with the edge pixel (F16 via F16C helpers).
    2. Filter: AVX2, 8 pixels per pass, w = 2^(diff^2 * negRangeExp2Factor + log2Spatial),
               floored at 2^-125 (no denormals). The scalar tail uses spatial * exp().
    3. Store:  planar F32 -> dst layout (F16 via F16C helpers).
  A per-thread ring of K rows converts each source row once. Threads: one per image for a
  batch, row bands (get_intra_image_threads) for a single image.

  Test: rpp_tests --gtest_filter='Image_Filter/BilateralFilter*HOST_*'
*/

namespace rpp_bilateral_filter {

constexpr int MAX_KERNEL_SIZE = 9;

constexpr Rpp64f LOG2E = 1.4426950408889634;

// Weight exponent floor: 2^-125 is still a normal float (no denormals) and is zero weight
constexpr Rpp32f RANGE_EXP2_FLOOR = -125.0f;

// 8-bit range table: one entry per |v - v0| in [0, 255]
constexpr int RANGE_LUT_SIZE = 256;

// F32 pixels in one __m256
constexpr int AVX2_PIXELS_PER_PASS = 8;

constexpr int RGB_CHANNELS = 3;

// rpp_load24_f16pkd3_to_f32pln3_avx reads 29 halves to load 24, so its loop stops
// ceil(29 / 3) = 10 pixels before the end of the row
constexpr int F16_PKD3_LOAD_HALVES = 29;
constexpr int F16_PKD3_LOAD_PIXELS = (F16_PKD3_LOAD_HALVES + RGB_CHANNELS - 1) / RGB_CHANNELS;

// Shifting an integer n left by the F32 mantissa width gives the exponent bits of 2^n
constexpr int F32_MANTISSA_BITS = 23;

// 2^f for f in [-0.5, 0.5]: degree-6 polynomial, highest power first (Horner order)
constexpr Rpp32f EXP2_POLY_C6 = 1.535336188319500e-4f;
constexpr Rpp32f EXP2_POLY_C5 = 1.339887440266574e-3f;
constexpr Rpp32f EXP2_POLY_C4 = 9.618437357674640e-3f;
constexpr Rpp32f EXP2_POLY_C3 = 5.550332471162809e-2f;
constexpr Rpp32f EXP2_POLY_C2 = 2.402264791363012e-1f;
constexpr Rpp32f EXP2_POLY_C1 = 6.931472028550421e-1f;
constexpr Rpp32f EXP2_POLY_C0 = 1.0f;

inline void create_bilateral_spatial_kernel_host(Rpp32f* spatialKernel, Rpp32f stdDevSpace,
                                                 int kernelSize) {
    int kernelHalfSize = kernelSize / 2;
    // double: in float a tiny sigma makes the factor inf, and 0 * inf = NaN at the centre
    Rpp64f mulFactor = 1.0 / (2.0 * (Rpp64f)stdDevSpace * stdDevSpace);

    for (int i = -kernelHalfSize; i <= kernelHalfSize; i++) {
        for (int j = -kernelHalfSize; j <= kernelHalfSize; j++) {
            spatialKernel[(i + kernelHalfSize) * kernelSize + (j + kernelHalfSize)] =
                std::exp(-(i * i + j * j) * mulFactor);
        }
    }
}

// log2 of the spatial weights for the AVX2 path, in double and clamped (no -inf for tiny sigma)
inline void create_bilateral_spatial_log2_kernel_host(Rpp32f* log2SpatialKernel, Rpp32f stdDevSpace,
                                                      int kernelSize) {
    int kernelHalfSize = kernelSize / 2;
    Rpp64f mulFactor = LOG2E / (2.0 * (Rpp64f)stdDevSpace * stdDevSpace);
    for (int i = -kernelHalfSize; i <= kernelHalfSize; i++) {
        for (int j = -kernelHalfSize; j <= kernelHalfSize; j++) {
            Rpp64f exponent = -(i * i + j * j) * mulFactor;
            log2SpatialKernel[(i + kernelHalfSize) * kernelSize + (j + kernelHalfSize)] =
                (Rpp32f)std::max(exponent, (Rpp64f)RANGE_EXP2_FLOOR);
        }
    }
}

// Range weights for 8-bit |v - v0| in [0, 255] (scalar path)
inline void create_bilateral_range_lut_host(Rpp32f* rangeLut, Rpp64f mulFactor) {
    for (int i = 0; i < RANGE_LUT_SIZE; i++) rangeLut[i] = std::exp(-(i * i) * mulFactor);
}

template <typename T>
constexpr bool is_8bit() {
    return std::is_same<T, Rpp8u>::value || std::is_same<T, Rpp8s>::value;
}

// Store range: the full U8/I8 range, F16/F32 [0,1]
template <typename T>
constexpr Rpp32f store_min() {
    if constexpr (is_8bit<T>()) return (Rpp32f)std::numeric_limits<T>::min();
    return 0.0f;
}
template <typename T>
constexpr Rpp32f store_max() {
    if constexpr (is_8bit<T>()) return (Rpp32f)std::numeric_limits<T>::max();
    return 1.0f;
}

template <typename T>
inline Rpp32f finalize_scalar(Rpp32f value) {
    if constexpr (is_8bit<T>()) value = nearbyintf(value);
    return std::min(std::max(value, store_min<T>()), store_max<T>());
}

#if __AVX2__
// 2^x for x in [-125, 0]: 2^round(x) via the exponent bits, 2^frac via a degree-6 polynomial
inline __m256 bilateral_exp2_avx2(__m256 x) {
    __m256 n = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 f = _mm256_sub_ps(x, n);
    __m256 p = _mm256_set1_ps(EXP2_POLY_C6);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(EXP2_POLY_C5));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(EXP2_POLY_C4));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(EXP2_POLY_C3));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(EXP2_POLY_C2));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(EXP2_POLY_C1));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(EXP2_POLY_C0));
    __m256i exponent = _mm256_slli_epi32(_mm256_cvtps_epi32(n), F32_MANTISSA_BITS);
    return _mm256_castsi256_ps(_mm256_add_epi32(exponent, _mm256_castps_si256(p)));
}
#endif

// -------------------- Stage 1 - src layout -> planar F32 --------------------

// One source row -> planar F32 rows, padded by padLength edge pixels on each side
template <typename T>
inline void load_row_to_f32pln(T* srcRow, RpptDescPtr srcDescPtr, Rpp32s roiWidth, Rpp32s padLength,
                               Rpp32s channels, Rpp32s paddedWidth, Rpp32f* dstRows) {
    if (srcDescPtr->layout == RpptLayout::NHWC) {
        // PKD -> PLN: deinterleave
        Rpp32u wStride = srcDescPtr->strides.wStride;
        if (channels == RGB_CHANNELS) {
            Rpp32f* dstR = dstRows + padLength;
            Rpp32f* dstG = dstR + paddedWidth;
            Rpp32f* dstB = dstG + paddedWidth;
            int x = 0;
#if __AVX2__
            if constexpr (std::is_same<T, Rpp16f>::value) {
                if (wStride == RGB_CHANNELS) {
                    for (; x + F16_PKD3_LOAD_PIXELS <= roiWidth; x += AVX2_PIXELS_PER_PASS) {
                        __m256 p[RGB_CHANNELS];
                        rpp_load24_f16pkd3_to_f32pln3_avx(srcRow + RGB_CHANNELS * x, p);
                        _mm256_storeu_ps(dstR + x, p[0]);
                        _mm256_storeu_ps(dstG + x, p[1]);
                        _mm256_storeu_ps(dstB + x, p[2]);
                    }
                }
            }
#endif
            for (; x < roiWidth; x++) {
                T* px = srcRow + x * wStride;
                dstR[x] = (Rpp32f)px[0];
                dstG[x] = (Rpp32f)px[1];
                dstB[x] = (Rpp32f)px[2];
            }
        } else {
            for (int c = 0; c < channels; c++) {
                Rpp32f* dst = dstRows + c * paddedWidth + padLength;
                for (int x = 0; x < roiWidth; x++) dst[x] = (Rpp32f)srcRow[x * wStride + c];
            }
        }
    } else {
        // PLN -> PLN: contiguous per-channel copy
        for (int c = 0; c < channels; c++) {
            T* src = srcRow + c * srcDescPtr->strides.cStride;
            Rpp32f* dst = dstRows + c * paddedWidth + padLength;
            int x = 0;
#if __AVX2__
            if constexpr (std::is_same<T, Rpp16f>::value) {
                // F16C, reads exactly 8 halves
                for (; x + AVX2_PIXELS_PER_PASS <= roiWidth; x += AVX2_PIXELS_PER_PASS) {
                    __m256 p;
                    rpp_load8_f16_to_f32_avx(src + x, &p);
                    _mm256_storeu_ps(dst + x, p);
                }
            }
#endif
            for (; x < roiWidth; x++) dst[x] = (Rpp32f)src[x];
        }
    }

    // Replicate the ROI edge into the padding
    for (int c = 0; c < channels; c++) {
        Rpp32f* row = dstRows + c * paddedWidth;
        std::fill(row, row + padLength, row[padLength]);
        std::fill(row + padLength + roiWidth, row + paddedWidth, row[padLength + roiWidth - 1]);
    }
}

// -------------------- Stage 2 - planar F32 bilateral core --------------------

// Filters one channel's row; srcRows[k] is padded window row k. Output is rounded and clamped.
template <int kernelSize, typename T>
inline void bilateral_filter_row_f32pln(Rpp32f** srcRows, Rpp32f* dstRow, Rpp32s roiWidth,
                                        const Rpp32f* spatialKernel,
                                        const Rpp32f* log2SpatialKernel, Rpp32f rangeMulFactor,
                                        Rpp32f negRangeExp2Factor, const Rpp32f* rangeLut) {
    constexpr int padLength = kernelSize / 2;
    int x = 0;
#if __AVX2__
    // The padding covers the last vector's window, so there is no overread
    Rpp32s alignedLength = roiWidth & ~(AVX2_PIXELS_PER_PASS - 1);
    __m256 pNegRangeExp2Factor = _mm256_set1_ps(negRangeExp2Factor);
    __m256 pExp2Floor = _mm256_set1_ps(RANGE_EXP2_FLOOR);
    __m256 pMin = _mm256_set1_ps(store_min<T>());
    __m256 pMax = _mm256_set1_ps(store_max<T>());
    for (; x < alignedLength; x += AVX2_PIXELS_PER_PASS) {
        __m256 pCentre = _mm256_loadu_ps(srcRows[padLength] + x + padLength);
        __m256 pSum = avx_p0, pWeightSum = avx_p0;
        for (int i = 0; i < kernelSize; i++) {
            Rpp32f* srcRow = srcRows[i] + x;
            // Not unrolled: unrolled, it spills to the stack on every tap (up to 2x slower)
#pragma nounroll
            for (int j = 0; j < kernelSize; j++) {
                __m256 pPixel = _mm256_loadu_ps(srcRow + j);
                __m256 pDiff = _mm256_sub_ps(pPixel, pCentre);
                // log2(spatial * range weight), floored
                __m256 pExponent = _mm256_max_ps(
                    _mm256_fmadd_ps(_mm256_mul_ps(pDiff, pDiff), pNegRangeExp2Factor,
                                    _mm256_set1_ps(log2SpatialKernel[i * kernelSize + j])),
                    pExp2Floor);
                __m256 pWeight = bilateral_exp2_avx2(pExponent);
                pSum = _mm256_fmadd_ps(pWeight, pPixel, pSum);
                pWeightSum = _mm256_add_ps(pWeightSum, pWeight);
            }
        }
        // The centre weight is 1, so pWeightSum >= 1
        __m256 pResult = _mm256_div_ps(pSum, pWeightSum);
        if constexpr (is_8bit<T>())
            pResult = _mm256_round_ps(pResult, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        pResult = _mm256_min_ps(_mm256_max_ps(pResult, pMin), pMax);
        _mm256_storeu_ps(dstRow + x, pResult);
    }
#endif
    // Scalar tail (and the whole row without AVX2)
    for (; x < roiWidth; x++) {
        Rpp32f centre = srcRows[padLength][x + padLength];
        Rpp32f sum = 0.0f, weightSum = 0.0f;
        for (int i = 0; i < kernelSize; i++) {
            Rpp32f* srcRow = srcRows[i] + x;
            for (int j = 0; j < kernelSize; j++) {
                Rpp32f pixel = srcRow[j];
                Rpp32f diff = pixel - centre;
                Rpp32f rangeWeight;
                if constexpr (is_8bit<T>())
                    rangeWeight = rangeLut[(Rpp32s)std::abs(diff)];
                else
                    rangeWeight = std::exp(-(diff * diff) * rangeMulFactor);
                Rpp32f weight = spatialKernel[i * kernelSize + j] * rangeWeight;
                sum += weight * pixel;
                weightSum += weight;
            }
        }
        dstRow[x] = finalize_scalar<T>(sum / weightSum);
    }
}

// -------------------- Stage 3 - planar F32 -> dst layout --------------------

// Finalized planar F32 rows -> dst layout (exact: values are already rounded and clamped)
template <typename T>
inline void store_row_from_f32pln(Rpp32f* srcRows, T* dstRow, RpptDescPtr dstDescPtr,
                                  Rpp32s roiWidth, Rpp32s channels) {
    if (dstDescPtr->layout == RpptLayout::NHWC) {
        // PLN -> PKD: interleave
        Rpp32u wStride = dstDescPtr->strides.wStride;
        if (channels == RGB_CHANNELS) {
            Rpp32f* srcR = srcRows;
            Rpp32f* srcG = srcR + roiWidth;
            Rpp32f* srcB = srcG + roiWidth;
            int x = 0;
#if __AVX2__
            if constexpr (std::is_same<T, Rpp16f>::value) {
                // Writes exactly 24 halves, so it never touches another thread's row
                if (wStride == RGB_CHANNELS) {
                    for (; x + AVX2_PIXELS_PER_PASS <= roiWidth; x += AVX2_PIXELS_PER_PASS) {
                        __m256 p[RGB_CHANNELS] = {_mm256_loadu_ps(srcR + x),
                                                  _mm256_loadu_ps(srcG + x),
                                                  _mm256_loadu_ps(srcB + x)};
                        rpp_store24_f32pln3_to_f16pkd3_avx(dstRow + RGB_CHANNELS * x, p);
                    }
                }
            }
#endif
            for (; x < roiWidth; x++) {
                T* px = dstRow + x * wStride;
                px[0] = (T)srcR[x];
                px[1] = (T)srcG[x];
                px[2] = (T)srcB[x];
            }
        } else {
            for (int c = 0; c < channels; c++) {
                Rpp32f* src = srcRows + c * roiWidth;
                for (int x = 0; x < roiWidth; x++) dstRow[x * wStride + c] = (T)src[x];
            }
        }
    } else {
        // PLN -> PLN: contiguous per-channel copy
        for (int c = 0; c < channels; c++) {
            Rpp32f* src = srcRows + c * roiWidth;
            T* dst = dstRow + c * dstDescPtr->strides.cStride;
            int x = 0;
#if __AVX2__
            if constexpr (std::is_same<T, Rpp16f>::value) {
                // F16C, writes exactly 8 halves
                for (; x + AVX2_PIXELS_PER_PASS <= roiWidth; x += AVX2_PIXELS_PER_PASS) {
                    __m256 p = _mm256_loadu_ps(src + x);
                    rpp_store8_f32_to_f16_avx(dst + x, &p);
                }
            }
#endif
            for (; x < roiWidth; x++) dst[x] = (T)src[x];
        }
    }
}

}  // namespace rpp_bilateral_filter

using namespace rpp_bilateral_filter;

// -------------------- Per-image implementation --------------------

// One row band per thread. A ring of kernelSize planar rows slides down the band: slot u % K
// holds source row clamp(u, 0, roiHeight - 1).
template <int kernelSize, typename T>
static RppStatus bilateral_filter_host_impl(T* srcPtrImage, RpptDescPtr srcDescPtr, T* dstPtrImage,
                                            RpptDescPtr dstDescPtr, const Rpp32f* spatialKernel,
                                            const Rpp32f* log2SpatialKernel, Rpp32f rangeMulFactor,
                                            Rpp32f negRangeExp2Factor, const Rpp32f* rangeLut,
                                            RpptROI roi, Rpp32u intraThreads) {
    constexpr int padLength = kernelSize / 2;
    Rpp32s roiWidth = roi.xywhROI.roiWidth;
    Rpp32s roiHeight = roi.xywhROI.roiHeight;
    if (roiWidth <= 0 || roiHeight <= 0) return RPP_SUCCESS;

    Rpp32s channels = srcDescPtr->c;
    Rpp32s paddedWidth = roiWidth + 2 * padLength;
    Rpp32u srcHStride = srcDescPtr->strides.hStride;
    T* srcPtrRoi = srcPtrImage + (roi.xywhROI.xy.y * srcHStride) +
                   (roi.xywhROI.xy.x * srcDescPtr->strides.wStride);

#pragma omp parallel if (intraThreads > 1) num_threads(intraThreads)
    {
        Rpp32s numThreads = omp_get_num_threads();
        Rpp32s rowsPerThread = (roiHeight + numThreads - 1) / numThreads;
        Rpp32s rowBegin = omp_get_thread_num() * rowsPerThread;
        Rpp32s rowEnd = std::min(rowBegin + rowsPerThread, roiHeight);

        if (rowBegin < rowEnd) {
            // ring[kernelSize][channels][paddedWidth] followed by out[channels][roiWidth]
            std::vector<Rpp32f> buffer((size_t)channels * (kernelSize * paddedWidth + roiWidth));
            Rpp32f* ring = buffer.data();
            Rpp32f* outRows = ring + (size_t)kernelSize * channels * paddedWidth;
            auto ringSlot = [&](Rpp32s u) {
                Rpp32s slot = u % kernelSize;
                return ring +
                       (size_t)(slot < 0 ? slot + kernelSize : slot) * channels * paddedWidth;
            };
            auto loadRow = [&](Rpp32s u) {
                Rpp32s row = std::min(std::max(u, 0), roiHeight - 1);
                load_row_to_f32pln(srcPtrRoi + row * srcHStride, srcDescPtr, roiWidth, padLength,
                                   channels, paddedWidth, ringSlot(u));
            };

            // Prime the first window
            for (int u = rowBegin - padLength; u < rowBegin + padLength; u++) loadRow(u);

            for (int i = rowBegin; i < rowEnd; i++) {
                loadRow(i + padLength);  // one new row per output row

                for (int c = 0; c < channels; c++) {
                    Rpp32f* srcRows[kernelSize];
                    for (int k = 0; k < kernelSize; k++)
                        srcRows[k] = ringSlot(i - padLength + k) + c * paddedWidth;
                    bilateral_filter_row_f32pln<kernelSize, T>(
                        srcRows, outRows + c * roiWidth, roiWidth, spatialKernel, log2SpatialKernel,
                        rangeMulFactor, negRangeExp2Factor, rangeLut);
                }
                store_row_from_f32pln(outRows, dstPtrImage + i * dstDescPtr->strides.hStride,
                                      dstDescPtr, roiWidth, channels);
            }
        }
    }
    return RPP_SUCCESS;
}

template <typename T>
RppStatus bilateral_filter_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                       RpptDescPtr dstDescPtr, Rpp32f* stdDevSpaceTensor,
                                       Rpp32f* stdDevRangeTensor, Rpp32u kernelSize,
                                       RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                       RppLayoutParams layoutParams, rpp::Handle& handle) {
    if ((kernelSize != 3) && (kernelSize != 5) && (kernelSize != 7) && (kernelSize != 9))
        return RPP_ERROR_INVALID_ARGUMENTS;

    RpptROI roiDefault = rpp_make_roi_xywh_full((Rpp32s)srcDescPtr->w, (Rpp32s)srcDescPtr->h);
    // n == 1 skips this team so the intra-image region isn't nested. At most n threads: extra
    // ones would only spin.
    omp_set_dynamic(0);
#pragma omp parallel for if (dstDescPtr->n > 1) \
    num_threads(std::min(handle.GetNumThreads(), dstDescPtr->n))
    for (int batchCount = 0; batchCount < dstDescPtr->n; batchCount++) {
        RpptROI roi;
        RpptROIPtr roiPtrInput = &roiTensorPtrSrc[batchCount];
        compute_roi_validation_host(roiPtrInput, &roi, &roiDefault, roiType);

        T* srcPtrImage = srcPtr + batchCount * srcDescPtr->strides.nStride;
        T* dstPtrImage = dstPtr + batchCount * dstDescPtr->strides.nStride;

        // 1 for a batch, row bands for a tall single image
        Rpp32u intraThreads = get_intra_image_threads(handle, dstDescPtr->n, roi.xywhROI.roiHeight);

        Rpp32f spatialKernel[MAX_KERNEL_SIZE * MAX_KERNEL_SIZE];
        create_bilateral_spatial_kernel_host(spatialKernel, stdDevSpaceTensor[batchCount],
                                             kernelSize);

        // Saturated to FLT_MAX: at diff == 0, 0 * FLT_MAX = 0, while 0 * inf would be NaN
        Rpp64f rangeStdDev = stdDevRangeTensor[batchCount];
        Rpp64f rangeMulFactor64 = 1.0 / (2.0 * rangeStdDev * rangeStdDev);
        Rpp32f rangeMulFactor =
            std::min(rangeMulFactor64, (Rpp64f)std::numeric_limits<Rpp32f>::max());

        Rpp32f rangeLut[RANGE_LUT_SIZE];
        if constexpr (is_8bit<T>()) create_bilateral_range_lut_host(rangeLut, rangeMulFactor64);

        // Base-2 factors for the AVX2 path, saturated the same way
        Rpp32f log2SpatialKernel[MAX_KERNEL_SIZE * MAX_KERNEL_SIZE];
        create_bilateral_spatial_log2_kernel_host(log2SpatialKernel, stdDevSpaceTensor[batchCount],
                                                  kernelSize);
        Rpp32f negRangeExp2Factor =
            -std::min(rangeMulFactor64 * LOG2E, (Rpp64f)std::numeric_limits<Rpp32f>::max());

        switch (kernelSize) {
            case 3:
                bilateral_filter_host_impl<3>(srcPtrImage, srcDescPtr, dstPtrImage, dstDescPtr,
                                              spatialKernel, log2SpatialKernel, rangeMulFactor,
                                              negRangeExp2Factor, rangeLut, roi, intraThreads);
                break;
            case 5:
                bilateral_filter_host_impl<5>(srcPtrImage, srcDescPtr, dstPtrImage, dstDescPtr,
                                              spatialKernel, log2SpatialKernel, rangeMulFactor,
                                              negRangeExp2Factor, rangeLut, roi, intraThreads);
                break;
            case 7:
                bilateral_filter_host_impl<7>(srcPtrImage, srcDescPtr, dstPtrImage, dstDescPtr,
                                              spatialKernel, log2SpatialKernel, rangeMulFactor,
                                              negRangeExp2Factor, rangeLut, roi, intraThreads);
                break;
            case 9:
                bilateral_filter_host_impl<9>(srcPtrImage, srcDescPtr, dstPtrImage, dstDescPtr,
                                              spatialKernel, log2SpatialKernel, rangeMulFactor,
                                              negRangeExp2Factor, rangeLut, roi, intraThreads);
                break;
            default:
                break;  // unreachable: kernelSize is checked before the loop
        }
    }
    return RPP_SUCCESS;
}

template RppStatus bilateral_filter_host_tensor<Rpp8u>(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr,
                                                       Rpp32f*, Rpp32f*, Rpp32u, RpptROIPtr,
                                                       RpptRoiType, RppLayoutParams, rpp::Handle&);
template RppStatus bilateral_filter_host_tensor<Rpp32f>(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                        Rpp32f*, Rpp32f*, Rpp32u, RpptROIPtr,
                                                        RpptRoiType, RppLayoutParams, rpp::Handle&);
template RppStatus bilateral_filter_host_tensor<Rpp16f>(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr,
                                                        Rpp32f*, Rpp32f*, Rpp32u, RpptROIPtr,
                                                        RpptRoiType, RppLayoutParams, rpp::Handle&);
template RppStatus bilateral_filter_host_tensor<Rpp8s>(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr,
                                                       Rpp32f*, Rpp32f*, Rpp32u, RpptROIPtr,
                                                       RpptRoiType, RppLayoutParams, rpp::Handle&);
