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
#include "rpp_kernel_math.hpp"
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

// Vector overloads of rpp_kernel_math.hpp.
inline vfloat8 operator+(float a, vfloat8 b) {
    return vfloat8{_mm256_set1_ps(a)} + b;
}
inline vfloat8 operator*(float a, vfloat8 b) {
    return vfloat8{_mm256_set1_ps(a)} * b;
}
inline vfloat8 operator/(vfloat8 a, vfloat8 b) {
    return {_mm256_div_ps(a.v, b.v)};
}
inline vfloat8 wmin(vfloat8 a, vfloat8 b) {
    return {_mm256_min_ps(a.v, b.v)};
}
inline vfloat8 wmax(vfloat8 a, vfloat8 b) {
    return {_mm256_max_ps(a.v, b.v)};
}
inline vfloat8 wmin(vfloat8 a, float b) {
    return {_mm256_min_ps(a.v, _mm256_set1_ps(b))};
}
inline vfloat8 wmax(vfloat8 a, float b) {
    return {_mm256_max_ps(a.v, _mm256_set1_ps(b))};
}
inline vfloat8 wfloor(vfloat8 x) {
    return {_mm256_floor_ps(x.v)};
}
inline vfloat8 wabs(vfloat8 x) {
    return {_mm256_andnot_ps(_mm256_set1_ps(-0.0f), x.v)};
}
inline vfloat8 wsqrt(vfloat8 x) {
    return {_mm256_sqrt_ps(x.v)};
}
inline vfloat8 wexp(vfloat8 x) {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, x.v);
    for (float& l : lanes) l = std::exp(l);
    return {_mm256_load_ps(lanes)};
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
inline vfloat8 vfma(vfloat8 x, float a, float b) {
    return {_mm256_fmadd_ps(x.v, _mm256_set1_ps(a), _mm256_set1_ps(b))};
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

// The op the HOST driver runs from S to D: op itself, or op with its byte table.
template <typename S, typename D, typename Op>
auto host_op(const Op& op) {
    using T = S;
    if constexpr (std::is_same_v<S, D> && sizeof(T) == 1 && HostByteLut<Op>::value) {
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

// One vector step of a HOST pointwise row over N sources of S, written as D: kStep3 elements for
// PKD3 <-> PLN3, kStep otherwise. A step spans the wider of S's and D's IO calls. kSpill is how far
// a PKD3 step reads or writes past its nominal width.
template <typename S, typename D, typename Op, int N,
          bool Bytes = std::is_same_v<S, D> && HostByteOp<Op>::enabled>
struct HostVec {
    using IS = HostPixelIO<S>;
    using ID = HostPixelIO<D>;
    using Ss = Srcs<S, N>;
    static constexpr bool kClamp = !NoClamp<Op>::value;
    static constexpr int kStep3 = std::max(IS::kStep3, ID::kStep3);
    static constexpr int kStep = std::max(IS::kStep, ID::kStep), kSpill = IS::kOverread3;
    // A 3-channel step is R, G and B planes of kPlaneRegs registers each.
    static constexpr int kPlaneRegs = kStep3 / 24;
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
    // Calls io(c, t) for each IO call c of a 3-channel step, where one call covers M registers per
    // plane, and moves the call's registers t between its plane order and the step's.
    template <int M, bool Load, typename Io>
    static void planes(__m256* p, const Io& io) {
        for (int c = 0; c < kPlaneRegs / M; c++) {
            __m256 t[3 * M];
            if constexpr (!Load)
                for (int q = 0; q < 3; q++)
                    for (int j = 0; j < M; j++) t[q * M + j] = p[q * kPlaneRegs + c * M + j];
            io(c, t);
            if constexpr (Load)
                for (int q = 0; q < 3; q++)
                    for (int j = 0; j < M; j++) p[q * kPlaneRegs + c * M + j] = t[q * M + j];
        }
    }
    static constexpr int kSM = IS::kStep3 / 24, kDM = ID::kStep3 / 24;
    static constexpr int kSPx = IS::kStep3 / 3, kDPx = ID::kStep3 / 3;
    static void pkd3_to_pln3(const Op& op, Ss s, D* d0, D* d1, D* d2) {
        __m256 p[N][kStep3 / 8];
        for (int i = 0; i < N; i++)
            planes<kSM, true>(p[i],
                              [&](int c, __m256* t) { IS::load_pkd3(s.p[i] + c * IS::kStep3, t); });
        apply(op, p);
        planes<kDM, false>(p[0], [&](int c, __m256* t) {
            ID::template store_pln3<kClamp>(d0 + c * kDPx, d1 + c * kDPx, d2 + c * kDPx, t);
        });
    }
    static void pln3_to_pkd3(const Op& op, Ss s, Rpp32u sC, D* d) {
        __m256 p[N][kStep3 / 8];
        for (int i = 0; i < N; i++)
            planes<kSM, true>(p[i], [&](int c, __m256* t) {
                S* r = s.p[i] + c * kSPx;
                IS::load_pln3(r, r + sC, r + 2 * sC, t);
            });
        apply(op, p);
        planes<kDM, false>(p[0], [&](int c, __m256* t) {
            ID::template store_pkd3<kClamp>(d + c * ID::kStep3, t);
        });
    }
    static void same(const Op& op, Ss s, D* d) {
        __m256 p[N][kStep / 8];
        for (int i = 0; i < N; i++)
            for (int c = 0; c < kStep / IS::kStep; c++)
                IS::load(s.p[i] + c * IS::kStep, p[i] + c * (IS::kStep / 8));
        apply(op, p);
        for (int c = 0; c < kStep / ID::kStep; c++)
            ID::template store<kClamp>(d + c * ID::kStep, p[0] + c * (ID::kStep / 8));
    }
};

template <typename T, typename Op, int N>
struct HostVec<T, T, Op, N, true> {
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
template <typename S, typename D, typename Op, int N>
struct HostRow {
    using IS = HostPixelIO<S>;
    using ID = HostPixelIO<D>;
    using Vec = HostVec<S, D, Op, N>;
    using Ss = Srcs<S, N>;
    static constexpr int kPixels = Vec::kStep3 / 3;
    // op on element j of every source.
    static D scalar(const Op& op, const Ss& s, std::ptrdiff_t j) {
        constexpr bool kClamp = !NoClamp<Op>::value;
        if constexpr (N == 1)
            return ID::template from_float<kClamp>(op(IS::to_float(s.p[0][j])));
        else
            return ID::template from_float<kClamp>(
                op(IS::to_float(s.p[0][j]), IS::to_float(s.p[1][j])));
    }
    static void pkd3_to_pln3(Op op, Ss s, D* d0, D* d1, D* d2, int width) {
        int x = 0;
        for (; 3 * (x + kPixels) + Vec::kSpill <= 3 * width; x += kPixels)
            Vec::pkd3_to_pln3(op, s + 3 * x, d0 + x, d1 + x, d2 + x);
        for (; x < width; x++) {
            d0[x] = scalar(op, s, 3 * x);
            d1[x] = scalar(op, s, 3 * x + 1);
            d2[x] = scalar(op, s, 3 * x + 2);
        }
    }
    static void pln3_to_pkd3(Op op, Ss s, Rpp32u sC, D* d, int width) {
        int x = 0;
        for (; 3 * (x + kPixels) + Vec::kSpill <= 3 * width; x += kPixels)
            Vec::pln3_to_pkd3(op, s + x, sC, d + 3 * x);
        for (; x < width; x++) {
            d[3 * x] = scalar(op, s, x);
            d[3 * x + 1] = scalar(op, s, x + sC);
            d[3 * x + 2] = scalar(op, s, x + 2 * std::ptrdiff_t{sC});
        }
    }
    static void same(Op op, Ss s, D* d, int length) {
        int j = 0;
        for (; j <= length - Vec::kStep; j += Vec::kStep) Vec::same(op, s + j, d + j);
        for (; j < length; j++) d[j] = scalar(op, s, j);
    }
};

// Element offsets of a step along y, x and channel for a descriptor's layout.
struct PlaneSteps {
    std::ptrdiff_t h, w, c;
};

inline PlaneSteps plane_steps(RpptDescPtr d) {
    const bool pkd = d->layout == RpptLayout::NHWC;
    return {d->strides.hStride, pkd ? d->c : 1, pkd ? 1 : d->strides.cStride};
}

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
template <typename S, typename D, int N, typename Op>
void pointwise_host_image(Srcs<S, N> srcImage, RpptDescPtr srcDesc, D* dstImage,
                          RpptDescPtr dstDesc, const RpptROI& roi, const Op& op,
                          Rpp32u intraThreads) {
    using Row = HostRow<S, D, Op, N>;
    const bool srcPkd3 = srcDesc->c == 3 && srcDesc->layout == RpptLayout::NHWC;
    const bool dstPkd3 = dstDesc->c == 3 && dstDesc->layout == RpptLayout::NHWC;
    const int width = roi.xywhROI.roiWidth, height = roi.xywhROI.roiHeight;
    const Rpp32u srcH = srcDesc->strides.hStride, dstH = dstDesc->strides.hStride;
    const Rpp32u srcC = srcDesc->strides.cStride, dstC = dstDesc->strides.cStride;
    const Srcs<S, N> srcRoi =
        srcImage + (roi.xywhROI.xy.y * srcH + roi.xywhROI.xy.x * (srcPkd3 ? 3 : 1));

    if (srcPkd3 && !dstPkd3) {
        for_each_row(height, intraThreads, [&](int i) {
            D* d0 = dstImage + i * dstH;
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
            const Srcs<S, N> srcPlane = srcRoi + plane * srcC;
            D* dstPlane = dstImage + plane * dstC;
            for_each_row(height, intraThreads, [&](int i) {
                Row::same(op, srcPlane + i * srcH, dstPlane + i * dstH, rowLength);
            });
        }
    }
}

// Applies makeOp(i) to every image i of the batch, over that image's ROI. All sources share
// srcDesc. Ops map S's working range to D's; S and D are the same type for most ops.
template <typename S, typename D, int N, typename MakeOp>
RppStatus pointwise_host(Srcs<S, N> src, RpptDescPtr srcDesc, D* dst, RpptDescPtr dstDesc,
                         RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                         const MakeOp& makeOp) {
    return for_each_image(handle, srcDesc, dstDesc, roiTensor, roiType,
                          [&](int b, const RpptROI& roi, Rpp32u intraThreads) {
                              pointwise_host_image(src + b * srcDesc->strides.nStride, srcDesc,
                                                   dst + b * dstDesc->strides.nStride, dstDesc, roi,
                                                   host_op<S, D>(makeOp(b)), intraThreads);
                          });
}

// dst = makeOp(i)(src) for every image i.
template <typename S, typename D, typename MakeOp>
RppStatus pointwise_host(S* src, RpptDescPtr srcDesc, D* dst, RpptDescPtr dstDesc,
                         RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                         const MakeOp& makeOp) {
    return pointwise_host(Srcs<S, 1>{{src}}, srcDesc, dst, dstDesc, roiTensor, roiType, handle,
                          makeOp);
}

// dst = makeOp(i)(src1, src2) for every image i; src1 and src2 share srcDesc.
template <typename S, typename D, typename MakeOp>
RppStatus pointwise_host(S* src1, S* src2, RpptDescPtr srcDesc, D* dst, RpptDescPtr dstDesc,
                         RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                         const MakeOp& makeOp) {
    return pointwise_host(Srcs<S, 2>{{src1, src2}}, srcDesc, dst, dstDesc, roiTensor, roiType,
                          handle, makeOp);
}

}  // namespace rpp

#endif  // RPP_CPU_POINTWISE_HPP
