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

#ifndef RPP_CPU_POINTWISE_HPP
#define RPP_CPU_POINTWISE_HPP

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

#include "rpp_cpu_common.hpp"
#include "rpp_pixel_traits.hpp"

#if !__AVX2__
#error "rpp_cpu_pointwise.hpp needs AVX2 (native, or emulated through SIMDE)"
#endif

namespace rpp {

// Eight float lanes, so op functors can be written once as scalar-looking code.
struct vfloat8 {
    __m256 v;
};
inline vfloat8 operator+(vfloat8 a, vfloat8 b) {
    return {_mm256_add_ps(a.v, b.v)};
}
inline vfloat8 operator-(vfloat8 a, vfloat8 b) {
    return {_mm256_sub_ps(a.v, b.v)};
}
inline vfloat8 operator*(vfloat8 a, vfloat8 b) {
    return {_mm256_mul_ps(a.v, b.v)};
}
inline vfloat8 operator+(vfloat8 a, float b) {
    return a + vfloat8{_mm256_set1_ps(b)};
}
inline vfloat8 operator-(vfloat8 a, float b) {
    return a - vfloat8{_mm256_set1_ps(b)};
}
inline vfloat8 operator*(vfloat8 a, float b) {
    return a * vfloat8{_mm256_set1_ps(b)};
}
inline vfloat8 vfloor(vfloat8 a) {
    return {_mm256_floor_ps(a.v)};
}
inline vfloat8 vmin(vfloat8 a, float hi) {
    return {_mm256_min_ps(a.v, _mm256_set1_ps(hi))};
}
inline vfloat8 vmax(vfloat8 a, float lo) {
    return {_mm256_max_ps(a.v, _mm256_set1_ps(lo))};
}
// x^g for x >= 0 as exp2(g * log2(x)): log2 is a degree-7 fit on [sqrt(1/2), sqrt(2)), exp2 a
// degree-5 fit on [0, 1); max error ~1e-6 for g <= 5. 0^g is 0 for g > 0 and 1 for g = 0.
inline vfloat8 vpow(vfloat8 a, float g) {
    __m256 x = a.v;
    x = _mm256_max_ps(x, _mm256_set1_ps(FLT_MIN));
    const __m256i bits = _mm256_castps_si256(x);
    __m256i e = _mm256_sub_epi32(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(127));
    __m256 m = _mm256_castsi256_ps(_mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffff)), _mm256_set1_epi32(0x3f800000)));
    const __m256 big = _mm256_cmp_ps(m, _mm256_set1_ps(1.41421356f), _CMP_GT_OQ);
    m = _mm256_blendv_ps(m, _mm256_mul_ps(m, _mm256_set1_ps(0.5f)), big);
    e = _mm256_sub_epi32(e, _mm256_castps_si256(big));  // big lanes are -1: e += 1
    const __m256 t = _mm256_sub_ps(m, _mm256_set1_ps(1.0f));
    __m256 p = _mm256_set1_ps(0.167204097f);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.2719863f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.297994098f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.359034221f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.480411578f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.721376282f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.44270094f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(9.28311436e-08f));
    __m256 y = _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(e), p), _mm256_set1_ps(g));
    y = _mm256_min_ps(_mm256_max_ps(y, _mm256_set1_ps(-126.0f)), _mm256_set1_ps(127.0f));
    const __m256 i = _mm256_floor_ps(y);
    const __m256 f = _mm256_sub_ps(y, i);
    __m256 q = _mm256_set1_ps(0.0018951079684618411f);
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(0.008946219806581583f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(0.05586327051574239f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(0.24014077846855472f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(0.6931546179603254f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(0.9999998958927303f));
    const __m256i scale =
        _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(i), _mm256_set1_epi32(127)), 23);
    return {_mm256_mul_ps(q, _mm256_castsi256_ps(scale))};
}

// Per-dtype HOST loads and stores. Vector loads widen to f32 in the working range (I8 shifted
// into the U8 range); vector stores narrow back with rounding and saturation.
//   kStep3 : elements per PKD3 <-> PLN3 step (3 channels), kStep : elements per same-layout step
template <typename T>
struct HostPixelIO;

template <>
struct HostPixelIO<Rpp8u> {
    static constexpr int kStep3 = 48, kStep = 16;
    static void load_pkd3(Rpp8u* s, __m256* p) {
        rpp_load48_u8pkd3_to_f32pln3_avx(s, p);
    }
    static void load_pln3(Rpp8u* r, Rpp8u* g, Rpp8u* b, __m256* p) {
        rpp_load48_u8pln3_to_f32pln3_avx(r, g, b, p);
    }
    static void store_pkd3(Rpp8u* d, __m256* p) {
        rpp_store48_f32pln3_to_u8pkd3_avx(d, p);
    }
    static void store_pln3(Rpp8u* r, Rpp8u* g, Rpp8u* b, __m256* p) {
        rpp_store48_f32pln3_to_u8pln3_avx(r, g, b, p);
    }
    static void load(Rpp8u* s, __m256* p) {
        rpp_load16_u8_to_f32_avx(s, p);
    }
    static void store(Rpp8u* d, __m256* p) {
        rpp_store16_f32_to_u8_avx(d, p);
    }
    static float to_float(Rpp8u v) {
        return v;
    }
    static Rpp8u from_float(float v) {
        return static_cast<Rpp8u>(std::clamp(std::nearbyintf(v), 0.0f, 255.0f));
    }
};

template <>
struct HostPixelIO<Rpp8s> {
    static constexpr int kStep3 = 48, kStep = 16;
    static void load_pkd3(Rpp8s* s, __m256* p) {
        rpp_load48_i8pkd3_to_f32pln3_avx(s, p);
    }
    static void load_pln3(Rpp8s* r, Rpp8s* g, Rpp8s* b, __m256* p) {
        rpp_load48_i8pln3_to_f32pln3_avx(r, g, b, p);
    }
    static void store_pkd3(Rpp8s* d, __m256* p) {
        rpp_store48_f32pln3_to_i8pkd3_avx(d, p);
    }
    static void store_pln3(Rpp8s* r, Rpp8s* g, Rpp8s* b, __m256* p) {
        rpp_store48_f32pln3_to_i8pln3_avx(r, g, b, p);
    }
    static void load(Rpp8s* s, __m256* p) {
        rpp_load16_i8_to_f32_avx(s, p);
    }
    static void store(Rpp8s* d, __m256* p) {
        rpp_store16_f32_to_i8_avx(d, p);
    }
    static float to_float(Rpp8s v) {
        return v + PixelTraits<Rpp8s>::kOffset;
    }
    static Rpp8s from_float(float v) {
        return static_cast<Rpp8s>(std::clamp(std::nearbyintf(v), 0.0f, 255.0f) -
                                  PixelTraits<Rpp8s>::kOffset);
    }
};

template <>
struct HostPixelIO<Rpp32f> {
    static constexpr int kStep3 = 24, kStep = 8;
    static void load_pkd3(Rpp32f* s, __m256* p) {
        rpp_load24_f32pkd3_to_f32pln3_avx(s, p);
    }
    static void load_pln3(Rpp32f* r, Rpp32f* g, Rpp32f* b, __m256* p) {
        rpp_load24_f32pln3_to_f32pln3_avx(r, g, b, p);
    }
    static void store_pkd3(Rpp32f* d, __m256* p) {
        rpp_pixel_check_0to1(p, 3);
        rpp_store24_f32pln3_to_f32pkd3_avx(d, p);
    }
    static void store_pln3(Rpp32f* r, Rpp32f* g, Rpp32f* b, __m256* p) {
        rpp_pixel_check_0to1(p, 3);
        rpp_store24_f32pln3_to_f32pln3_avx(r, g, b, p);
    }
    static void load(Rpp32f* s, __m256* p) {
        rpp_load8_f32_to_f32_avx(s, p);
    }
    static void store(Rpp32f* d, __m256* p) {
        rpp_pixel_check_0to1(p, 1);
        rpp_store8_f32_to_f32_avx(d, p);
    }
    static float to_float(Rpp32f v) {
        return v;
    }
    static Rpp32f from_float(float v) {
        return std::clamp(v, 0.0f, 1.0f);
    }
};

template <>
struct HostPixelIO<Rpp16f> {
    static constexpr int kStep3 = 24, kStep = 8;
    static void load_pkd3(Rpp16f* s, __m256* p) {
        rpp_load24_f16pkd3_to_f32pln3_avx(s, p);
    }
    static void load_pln3(Rpp16f* r, Rpp16f* g, Rpp16f* b, __m256* p) {
        rpp_load24_f16pln3_to_f32pln3_avx(r, g, b, p);
    }
    static void store_pkd3(Rpp16f* d, __m256* p) {
        rpp_pixel_check_0to1(p, 3);
        rpp_store24_f32pln3_to_f16pkd3_avx(d, p);
    }
    static void store_pln3(Rpp16f* r, Rpp16f* g, Rpp16f* b, __m256* p) {
        rpp_pixel_check_0to1(p, 3);
        rpp_store24_f32pln3_to_f16pln3_avx(r, g, b, p);
    }
    static void load(Rpp16f* s, __m256* p) {
        rpp_load8_f16_to_f32_avx(s, p);
    }
    static void store(Rpp16f* d, __m256* p) {
        rpp_pixel_check_0to1(p, 1);
        rpp_store8_f32_to_f16_avx(d, p);
    }
    static float to_float(Rpp16f v) {
        return static_cast<float>(v);
    }
    static Rpp16f from_float(float v) {
        return static_cast<Rpp16f>(std::clamp(v, 0.0f, 1.0f));
    }
};

template <typename Op>
inline void apply_op(const Op& op, __m256* p, int count) {
    for (int k = 0; k < count; k++) p[k] = op(vfloat8{p[k]}).v;
}

// Optional native 8-bit path. An op whose 8-bit result depends only on each input byte can
// specialize this with enabled = true and a static __m256i apply(const Op&, __m256i) over 32 raw
// bytes; U8/I8 then skip the f32 widening. Scalar tails still use the float op, so both must agree.
template <typename Op, typename T>
struct HostByteOp {
    static constexpr bool enabled = false;
};

// Ops with costly per-pixel math can set this to run U8/I8 through a 256-entry table built once
// per image from the op itself.
template <typename Op>
struct HostByteLut : std::false_type {};

template <typename Op, typename T>
struct LutOp {
    Op op;
    alignas(32) Rpp8u table[256];
    template <typename V>
    V operator()(V x) const {
        return op(x);
    }
};

template <typename Op, typename T>
struct HostByteOp<LutOp<Op, T>, T> {
    static constexpr bool enabled = true;
    static __m256i apply(const LutOp<Op, T>& op, __m256i x) {
        alignas(32) Rpp8u b[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(b), x);
        for (int k = 0; k < 32; k++) b[k] = op.table[b[k]];
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(b));
    }
};

// The op the HOST driver runs for T: op itself, or op with its byte table.
template <typename T, typename Op>
auto host_op(const Op& op) {
    if constexpr (sizeof(T) == 1 && HostByteLut<Op>::value) {
        using IO = HostPixelIO<T>;
        LutOp<Op, T> lut{op, {}};
        for (int i = 0; i < 256; i++) {
            T v, r;
            const Rpp8u byte = static_cast<Rpp8u>(i);
            std::memcpy(&v, &byte, 1);
            r = IO::from_float(op(IO::to_float(v)));
            std::memcpy(&lut.table[i], &r, 1);
        }
        return lut;
    } else {
        return op;
    }
}

// The vector part of a HOST pointwise row loop. kStep3 is elements per PKD3 <-> PLN3 step, kStep
// per same-layout step, kSpill how far a PKD3 step reads or writes past its nominal width.
template <typename T, typename Op, bool Bytes = HostByteOp<Op, T>::enabled>
struct HostVecPath {
    using IO = HostPixelIO<T>;
    static constexpr int kStep3 = IO::kStep3, kStep = IO::kStep, kSpill = 0;
    static void pkd3_to_pln3(const Op& op, T* s, T* d0, T* d1, T* d2) {
        __m256 p[kStep3 / 8];
        IO::load_pkd3(s, p);
        apply_op(op, p, kStep3 / 8);
        IO::store_pln3(d0, d1, d2, p);
    }
    static void pln3_to_pkd3(const Op& op, T* s0, T* s1, T* s2, T* d) {
        __m256 p[kStep3 / 8];
        IO::load_pln3(s0, s1, s2, p);
        apply_op(op, p, kStep3 / 8);
        IO::store_pkd3(d, p);
    }
    static void same(const Op& op, T* s, T* d) {
        __m256 p[kStep / 8];
        IO::load(s, p);
        apply_op(op, p, kStep / 8);
        IO::store(d, p);
    }
};

template <typename T, typename Op>
struct HostVecPath<T, Op, true> {
    static_assert(sizeof(T) == 1, "the byte path is for U8/I8 only");
    using B = HostByteOp<Op, T>;
    static constexpr int kStep3 = 96, kStep = 32;
    static constexpr int kSpill = 4;  // the 96-byte PKD3 load/store helpers touch bytes 96-99
    static Rpp8u* u8(T* p) {
        return reinterpret_cast<Rpp8u*>(p);
    }
    static void apply3(const Op& op, __m256i* p) {
        for (int k = 0; k < 3; k++) p[k] = B::apply(op, p[k]);
    }
    static void pkd3_to_pln3(const Op& op, T* s, T* d0, T* d1, T* d2) {
        __m256i p[3];
        rpp_load96_u8pkd3_to_u8pln3(u8(s), p);
        apply3(op, p);
        rpp_store96_u8pln3_to_u8pln3(u8(d0), u8(d1), u8(d2), p);
    }
    static void pln3_to_pkd3(const Op& op, T* s0, T* s1, T* s2, T* d) {
        __m256i p[3];
        rpp_load96_u8_avx(u8(s0), u8(s1), u8(s2), p);
        apply3(op, p);
        rpp_store96_u8pln3_to_u8pkd3(u8(d), p);
    }
    static void same(const Op& op, T* s, T* d) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), B::apply(op, v));
    }
};

// Applies op to one image's ROI; the result is written at the dst origin. One-channel images
// take the planar path whatever their layout, since NCHW and NHWC are the same bytes.
template <typename T, typename Op>
void pointwise_host_image(T* srcImage, RpptDescPtr srcDesc, T* dstImage, RpptDescPtr dstDesc,
                          const RpptROI& roi, const Op& op, Rpp32u intraThreads) {
    using IO = HostPixelIO<T>;
    using Vec = HostVecPath<T, Op>;
    const bool srcPkd3 = srcDesc->c == 3 && srcDesc->layout == RpptLayout::NHWC;
    const bool dstPkd3 = dstDesc->c == 3 && dstDesc->layout == RpptLayout::NHWC;
    const int width = roi.xywhROI.roiWidth, height = roi.xywhROI.roiHeight;
    const Rpp32u srcH = srcDesc->strides.hStride, dstH = dstDesc->strides.hStride;
    const Rpp32u srcC = srcDesc->strides.cStride, dstC = dstDesc->strides.cStride;
    T* srcRoi = srcImage + roi.xywhROI.xy.y * srcH + roi.xywhROI.xy.x * (srcPkd3 ? 3 : 1);
    auto scalar = [&op](T v) { return IO::from_float(op(IO::to_float(v))); };
    // A PKD3 step that spills stops early enough that the spill lands on pixels this row writes
    // later, never on the next row (another thread's under intra-image threading).
    constexpr int kPixels = Vec::kStep3 / 3;
    auto fits = [width](int x) { return 3 * (x + kPixels) + Vec::kSpill <= 3 * width; };

    if (srcPkd3 && !dstPkd3) {
#pragma omp parallel for if (intraThreads > 1) num_threads(intraThreads)
        for (int i = 0; i < height; i++) {
            T* s = srcRoi + i * srcH;
            T* d0 = dstImage + i * dstH;
            T *d1 = d0 + dstC, *d2 = d1 + dstC;
            int x = 0;
            for (; fits(x); x += kPixels) Vec::pkd3_to_pln3(op, s + 3 * x, d0 + x, d1 + x, d2 + x);
            for (; x < width; x++) {
                d0[x] = scalar(s[3 * x]);
                d1[x] = scalar(s[3 * x + 1]);
                d2[x] = scalar(s[3 * x + 2]);
            }
        }
    } else if (!srcPkd3 && dstPkd3) {
#pragma omp parallel for if (intraThreads > 1) num_threads(intraThreads)
        for (int i = 0; i < height; i++) {
            T* s0 = srcRoi + i * srcH;
            T *s1 = s0 + srcC, *s2 = s1 + srcC;
            T* d = dstImage + i * dstH;
            int x = 0;
            for (; fits(x); x += kPixels) Vec::pln3_to_pkd3(op, s0 + x, s1 + x, s2 + x, d + 3 * x);
            for (; x < width; x++) {
                d[3 * x] = scalar(s0[x]);
                d[3 * x + 1] = scalar(s1[x]);
                d[3 * x + 2] = scalar(s2[x]);
            }
        }
    } else {
        const Rpp32u planes = srcPkd3 ? 1 : srcDesc->c;
        const int rowLength = width * (srcPkd3 ? 3 : 1);
        for (Rpp32u plane = 0; plane < planes; plane++) {
            T* srcPlane = srcRoi + plane * srcC;
            T* dstPlane = dstImage + plane * dstC;
#pragma omp parallel for if (intraThreads > 1) num_threads(intraThreads)
            for (int i = 0; i < height; i++) {
                T* s = srcPlane + i * srcH;
                T* d = dstPlane + i * dstH;
                int j = 0;
                for (; j + Vec::kStep <= rowLength; j += Vec::kStep) Vec::same(op, s + j, d + j);
                for (; j < rowLength; j++) d[j] = scalar(s[j]);
            }
        }
    }
}

// Applies makeOp(i) to every image i of the batch, over that image's ROI.
template <typename T, typename MakeOp>
RppStatus pointwise_host(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                         RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                         const MakeOp& makeOp) {
    RpptROI roiDefault =
        rpp_make_roi_xywh_full(static_cast<Rpp32s>(srcDesc->w), static_cast<Rpp32s>(srcDesc->h));
    const int n = static_cast<int>(dstDesc->n);

    omp_set_dynamic(0);
#pragma omp parallel for if (n > 1) num_threads(handle.GetNumThreads())
    for (int b = 0; b < n; b++) {
        RpptROI roi;
        compute_roi_validation_host(&roiTensor[b], &roi, &roiDefault, roiType);
        const Rpp32u intraThreads = get_intra_image_threads(handle, n, roi.xywhROI.roiHeight);
        pointwise_host_image(src + b * srcDesc->strides.nStride, srcDesc,
                             dst + b * dstDesc->strides.nStride, dstDesc, roi,
                             host_op<T>(makeOp(b)), intraThreads);
    }
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_CPU_POINTWISE_HPP
