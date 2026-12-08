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
#include <cmath>
#include <type_traits>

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
inline vfloat8 operator-(float a, vfloat8 b) {
    return vfloat8{_mm256_set1_ps(a)} - b;
}

// Math beyond + - * for op functors, overloaded for float (scalar tails) and vfloat8.
inline float vfloor(float x) {
    return std::floor(x);
}
inline vfloat8 vfloor(vfloat8 x) {
    return {_mm256_floor_ps(x.v)};
}
inline float vmin(float x, float hi) {
    return std::fmin(x, hi);
}
inline vfloat8 vmin(vfloat8 x, float hi) {
    return {_mm256_min_ps(x.v, _mm256_set1_ps(hi))};
}
inline float vmax(float x, float lo) {
    return std::fmax(x, lo);
}
inline vfloat8 vmax(vfloat8 x, float lo) {
    return {_mm256_max_ps(x.v, _mm256_set1_ps(lo))};
}
// x^g for x >= 0, lane by lane through std::pow.
inline float vpow(float x, float g) {
    return std::pow(x, g);
}
inline vfloat8 vpow(vfloat8 x, float g) {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, x.v);
    for (float& l : lanes) l = std::pow(l, g);
    return {_mm256_load_ps(lanes)};
}
// a where x >= t, else b.
inline float vselect_ge(float x, float t, float a, float b) {
    return x >= t ? a : b;
}
inline vfloat8 vselect_ge(vfloat8 x, float t, vfloat8 a, vfloat8 b) {
    return {_mm256_blendv_ps(b.v, a.v, _mm256_cmp_ps(x.v, _mm256_set1_ps(t), _CMP_GE_OQ))};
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

// Optional native 8-bit path. An op whose U8/I8 result depends only on its input bytes can
// specialize this with enabled = true and a static __m256i apply(const Op&, __m256i...) over 32 raw
// bytes of each source; U8/I8 then skip the f32 widening. Scalar tails still use the float op, so
// both must agree.
template <typename Op>
struct HostByteOp {
    static constexpr bool enabled = false;
};

// Ops with costly per-pixel math can set this to run U8/I8 through a 256-entry table built once
// per image from the op itself.
template <typename Op>
struct HostByteLut : std::false_type {};

template <typename Op>
struct LutOp {
    Op op;
    alignas(32) Rpp8u table[256];
    float operator()(float x) const {
        return op(x);
    }
};

template <typename Op>
struct HostByteOp<LutOp<Op>> {
    static constexpr bool enabled = true;
    static __m256i apply(const LutOp<Op>& op, __m256i x) {
        alignas(32) Rpp8u b[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(b), x);
        for (Rpp8u& v : b) v = op.table[v];
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(b));
    }
};

// The op the HOST driver runs for T: op itself, or op with its byte table.
template <typename T, typename Op>
auto host_op(const Op& op) {
    if constexpr (sizeof(T) == 1 && HostByteLut<Op>::value) {
        using IO = HostPixelIO<T>;
        LutOp<Op> lut{op, {}};
        // Indexed by the raw byte, so I8 entries 128-255 are the negative values.
        for (int i = 0; i < 256; i++)
            lut.table[i] = static_cast<Rpp8u>(IO::from_float(op(IO::to_float(static_cast<T>(i)))));
        return lut;
    } else {
        return op;
    }
}

// One vector step of a HOST pointwise row over N sources: kStep3 elements for PKD3 <-> PLN3, kStep
// otherwise. kSpill is how far a PKD3 step reads or writes past its nominal width.
template <typename T, typename Op, int N, bool Bytes = HostByteOp<Op>::enabled>
struct HostVec {
    using IO = HostPixelIO<T>;
    using S = Srcs<T, N>;
    static constexpr int kStep3 = IO::kStep3, kStep = IO::kStep, kSpill = 0;
    // Leaves op's result in p[0].
    template <int R>
    static void apply(const Op& op, __m256 (&p)[N][R]) {
        for (int k = 0; k < R; k++) {
            if constexpr (N == 1)
                p[0][k] = op(vfloat8{p[0][k]}).v;
            else
                p[0][k] = op(vfloat8{p[0][k]}, vfloat8{p[1][k]}).v;
        }
    }
    static void pkd3_to_pln3(const Op& op, S s, T* d0, T* d1, T* d2) {
        __m256 p[N][kStep3 / 8];
        for (int i = 0; i < N; i++) IO::load_pkd3(s.p[i], p[i]);
        apply(op, p);
        IO::store_pln3(d0, d1, d2, p[0]);
    }
    static void pln3_to_pkd3(const Op& op, S s, Rpp32u sC, T* d) {
        __m256 p[N][kStep3 / 8];
        for (int i = 0; i < N; i++) IO::load_pln3(s.p[i], s.p[i] + sC, s.p[i] + 2 * sC, p[i]);
        apply(op, p);
        IO::store_pkd3(d, p[0]);
    }
    static void same(const Op& op, S s, T* d) {
        __m256 p[N][kStep / 8];
        for (int i = 0; i < N; i++) IO::load(s.p[i], p[i]);
        apply(op, p);
        IO::store(d, p[0]);
    }
};

template <typename T, typename Op, int N>
struct HostVec<T, Op, N, true> {
    static_assert(sizeof(T) == 1, "the byte path is for U8/I8 only");
    using B = HostByteOp<Op>;
    using S = Srcs<T, N>;
    static constexpr int kStep3 = 96, kStep = 32;
    static constexpr int kSpill = 4;  // the 96-byte PKD3 load/store helpers touch bytes 96-99
    static Rpp8u* u8(T* p) {
        return reinterpret_cast<Rpp8u*>(p);
    }
    template <int R>
    static void apply(const Op& op, __m256i (&p)[N][R]) {
        for (int k = 0; k < R; k++) {
            if constexpr (N == 1)
                p[0][k] = B::apply(op, p[0][k]);
            else
                p[0][k] = B::apply(op, p[0][k], p[1][k]);
        }
    }
    static void pkd3_to_pln3(const Op& op, S s, T* d0, T* d1, T* d2) {
        __m256i p[N][3];
        for (int i = 0; i < N; i++) rpp_load96_u8pkd3_to_u8pln3(u8(s.p[i]), p[i]);
        apply(op, p);
        rpp_store96_u8pln3_to_u8pln3(u8(d0), u8(d1), u8(d2), p[0]);
    }
    static void pln3_to_pkd3(const Op& op, S s, Rpp32u sC, T* d) {
        __m256i p[N][3];
        for (int i = 0; i < N; i++)
            rpp_load96_u8_avx(u8(s.p[i]), u8(s.p[i] + sC), u8(s.p[i] + 2 * sC), p[i]);
        apply(op, p);
        rpp_store96_u8pln3_to_u8pkd3(u8(d), p[0]);
    }
    static void same(const Op& op, S s, T* d) {
        __m256i p[N][1];
        for (int i = 0; i < N; i++)
            p[i][0] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s.p[i]));
        apply(op, p);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), p[0][0]);
    }
};

// One row of a HOST pointwise image: vector steps, then a scalar tail. A PKD3 step that spills
// stops early enough that the spill lands on pixels this row writes later, never on the next row.
// The op, sources and lengths are taken by value so the hot loop keeps them in registers; byte
// stores may alias anything the OpenMP region reaches through a pointer.
template <typename T, typename Op, int N>
struct HostRow {
    using IO = HostPixelIO<T>;
    using Vec = HostVec<T, Op, N>;
    using S = Srcs<T, N>;
    static constexpr int kPixels = Vec::kStep3 / 3;
    // op on element j of every source.
    static T scalar(const Op& op, const S& s, std::ptrdiff_t j) {
        if constexpr (N == 1)
            return IO::from_float(op(IO::to_float(s.p[0][j])));
        else
            return IO::from_float(op(IO::to_float(s.p[0][j]), IO::to_float(s.p[1][j])));
    }
    static void pkd3_to_pln3(Op op, S s, T* d0, T* d1, T* d2, int width) {
        int x = 0;
        for (; 3 * (x + kPixels) + Vec::kSpill <= 3 * width; x += kPixels)
            Vec::pkd3_to_pln3(op, s + 3 * x, d0 + x, d1 + x, d2 + x);
        for (; x < width; x++) {
            d0[x] = scalar(op, s, 3 * x);
            d1[x] = scalar(op, s, 3 * x + 1);
            d2[x] = scalar(op, s, 3 * x + 2);
        }
    }
    static void pln3_to_pkd3(Op op, S s, Rpp32u sC, T* d, int width) {
        int x = 0;
        for (; 3 * (x + kPixels) + Vec::kSpill <= 3 * width; x += kPixels)
            Vec::pln3_to_pkd3(op, s + x, sC, d + 3 * x);
        for (; x < width; x++) {
            d[3 * x] = scalar(op, s, x);
            d[3 * x + 1] = scalar(op, s, x + sC);
            d[3 * x + 2] = scalar(op, s, x + 2 * std::ptrdiff_t{sC});
        }
    }
    static void same(Op op, S s, T* d, int length) {
        int j = 0;
        for (; j <= length - Vec::kStep; j += Vec::kStep) Vec::same(op, s + j, d + j);
        for (; j < length; j++) d[j] = scalar(op, s, j);
    }
};

// Calls fn(y) for every row y of an image, across intraThreads threads when that is above 1.
// Rows must be independent: per-row state comes from y, never from the previous row.
template <typename Fn>
void for_each_row(int height, Rpp32u intraThreads, const Fn& fn) {
#pragma omp parallel for if (intraThreads > 1) num_threads(intraThreads)
    for (int y = 0; y < height; y++) fn(y);
}

// Calls fn(b, roi, intraThreads) for every image b of the batch, in parallel across images. roi is
// image b's ROI in XYWH (the full src image when roiTensor is null), resolved without touching the
// caller's buffer; intraThreads is what
// for_each_row should use for it.
template <typename Fn>
RppStatus for_each_image(Handle& handle, RpptDescPtr srcDesc, RpptDescPtr dstDesc,
                         RpptROIPtr roiTensor, RpptRoiType roiType, const Fn& fn) {
    RpptROI roiDefault =
        rpp_make_roi_xywh_full(static_cast<Rpp32s>(srcDesc->w), static_cast<Rpp32s>(srcDesc->h));
    const int n = static_cast<int>(dstDesc->n);

    omp_set_dynamic(0);
#pragma omp parallel for if (n > 1) num_threads(handle.GetNumThreads())
    for (int b = 0; b < n; b++) {
        RpptROI roi = roiDefault;
        if (roiTensor) compute_roi_validation_host(&roiTensor[b], &roi, &roiDefault, roiType);
        fn(b, roi, get_intra_image_threads(handle, n, roi.xywhROI.roiHeight));
    }
    return RPP_SUCCESS;
}

// Applies op to one image's ROI; the result is written at the dst origin. One-channel images
// take the planar path whatever their layout, since NCHW and NHWC are the same bytes.
template <typename T, int N, typename Op>
void pointwise_host_image(Srcs<T, N> srcImage, RpptDescPtr srcDesc, T* dstImage,
                          RpptDescPtr dstDesc, const RpptROI& roi, const Op& op,
                          Rpp32u intraThreads) {
    using Row = HostRow<T, Op, N>;
    const bool srcPkd3 = srcDesc->c == 3 && srcDesc->layout == RpptLayout::NHWC;
    const bool dstPkd3 = dstDesc->c == 3 && dstDesc->layout == RpptLayout::NHWC;
    const int width = roi.xywhROI.roiWidth, height = roi.xywhROI.roiHeight;
    const Rpp32u srcH = srcDesc->strides.hStride, dstH = dstDesc->strides.hStride;
    const Rpp32u srcC = srcDesc->strides.cStride, dstC = dstDesc->strides.cStride;
    const Srcs<T, N> srcRoi =
        srcImage + (roi.xywhROI.xy.y * srcH + roi.xywhROI.xy.x * (srcPkd3 ? 3 : 1));

    if (srcPkd3 && !dstPkd3) {
        for_each_row(height, intraThreads, [&](int i) {
            T* d0 = dstImage + i * dstH;
            Row::pkd3_to_pln3(op, srcRoi + i * srcH, d0, d0 + dstC, d0 + 2 * dstC, width);
        });
    } else if (!srcPkd3 && dstPkd3) {
        for_each_row(height, intraThreads, [&](int i) {
            Row::pln3_to_pkd3(op, srcRoi + i * srcH, srcC, dstImage + i * dstH, width);
        });
    } else {
        const Rpp32u planes = srcPkd3 ? 1 : srcDesc->c;
        const int rowLength = width * (srcPkd3 ? 3 : 1);
        for (Rpp32u plane = 0; plane < planes; plane++) {
            const Srcs<T, N> srcPlane = srcRoi + plane * srcC;
            T* dstPlane = dstImage + plane * dstC;
            for_each_row(height, intraThreads, [&](int i) {
                Row::same(op, srcPlane + i * srcH, dstPlane + i * dstH, rowLength);
            });
        }
    }
}

// Applies makeOp(i) to every image i of the batch, over that image's ROI. All sources share
// srcDesc.
template <typename T, int N, typename MakeOp>
RppStatus pointwise_host(Srcs<T, N> src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                         RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                         const MakeOp& makeOp) {
    return for_each_image(handle, srcDesc, dstDesc, roiTensor, roiType,
                          [&](int b, const RpptROI& roi, Rpp32u intraThreads) {
                              pointwise_host_image(src + b * srcDesc->strides.nStride, srcDesc,
                                                   dst + b * dstDesc->strides.nStride, dstDesc, roi,
                                                   host_op<T>(makeOp(b)), intraThreads);
                          });
}

// dst = makeOp(i)(src) for every image i.
template <typename T, typename MakeOp>
RppStatus pointwise_host(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                         RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                         const MakeOp& makeOp) {
    return pointwise_host(Srcs<T, 1>{{src}}, srcDesc, dst, dstDesc, roiTensor, roiType, handle,
                          makeOp);
}

// dst = makeOp(i)(src1, src2) for every image i; src1 and src2 share srcDesc.
template <typename T, typename MakeOp>
RppStatus pointwise_host(T* src1, T* src2, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                         RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                         const MakeOp& makeOp) {
    return pointwise_host(Srcs<T, 2>{{src1, src2}}, srcDesc, dst, dstDesc, roiTensor, roiType,
                          handle, makeOp);
}

}  // namespace rpp

#endif  // RPP_CPU_POINTWISE_HPP
