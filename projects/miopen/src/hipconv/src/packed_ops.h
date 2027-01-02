#pragma once

#include "types.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <bit>
#include <cstdint>
#include <type_traits>
#include <utility>

// N-element register vector, the shape every packed op here works on.
template <typename T, int N>
using packed_vec_t = __attribute__((ext_vector_type(N))) T;

template <int N>
using bf16x = __attribute__((ext_vector_type(N))) __bf16;

// A tf32 value, carried as the (big, small) bf16 decomposition the MMAs consume.
struct bf16_pair
{
    __bf16 big;
    __bf16 small;

    __host__ __device__ bf16_pair() : big(0), small(0) {}
    __host__ __device__ bf16_pair(__bf16 big, __bf16 small) : big(big), small(small) {}

    __host__ __device__ bf16_pair& operator=(bf16_pair other)
    {
        big   = other.big;
        small = other.small;
        return *this;
    }
};

template <int N>
struct bf16_pair_x
{
    bf16x<N> big;
    bf16x<N> small;

    __host__ __device__ bf16_pair_x() : big(0), small(0) {}
    __host__ __device__ bf16_pair_x(bf16x<N> big, bf16x<N> small) : big(big), small(small) {}

    __host__ __device__ bf16_pair_x& operator=(bf16_pair_x other)
    {
        big   = other.big;
        small = other.small;
        return *this;
    }
};

using bf16_pair_x2  = bf16_pair_x<2>;
using bf16_pair_x4  = bf16_pair_x<4>;
using bf16_pair_x8  = bf16_pair_x<8>;
using bf16_pair_x16 = bf16_pair_x<16>;

// Packed vector conversion, N in {2, 4, 8}.
//
// Only the 2-element case is real work: it maps to a single packed HIP
// intrinsic (__float22bfloat162_rn etc), and every (Dst, Src) combination that
// has such an intrinsic gets a specialization below. Wider widths go through
// the primary template, which is N/2 of those calls. A combination without a
// 2-element specialization is declared but never defined, so it fails to link
// instead of silently falling back to element-at-a-time conversion.
template <typename DstT, typename SrcT, int N>
__device__ __forceinline__ auto packed_convert(packed_vec_t<SrcT, N> a) -> packed_vec_t<DstT, N>
{
    return __builtin_convertvector(a, packed_vec_t<DstT, N>);
}


// a.x * b.x + a.y * b.y + c in fp32, one v_dot2c_f32_f16 or v_dot2c_f32_bf16.
//
// As with packed_convert, only fp16_t and bf16_t are defined; other types fail to link.
template <typename T>
__device__ float packed_dot2(packed_vec_t<T, 2> a, packed_vec_t<T, 2> b, float c);

template <>
__device__ __forceinline__ float
packed_dot2<fp16_t>(packed_vec_t<fp16_t, 2> a, packed_vec_t<fp16_t, 2> b, float c)
{
    return __builtin_amdgcn_fdot2(a, b, c, false);
}

template <>
__device__ __forceinline__ float
packed_dot2<bf16_t>(packed_vec_t<bf16_t, 2> a, packed_vec_t<bf16_t, 2> b, float c)
{
    // The builtin takes the bf16 pairs as short2.
    using pair_t = packed_vec_t<short, 2>;
    return __builtin_amdgcn_fdot2_f32_bf16(
        std::bit_cast<pair_t>(a), std::bit_cast<pair_t>(b), c, false);
}

// ---------------------------------------------------------------------------
// TF32 helper: split an fp32 vector into its (bf16-big, bf16-small) pair.
//
// Implements the canonical TF32-via-BF16 decomposition:
//   big   = round_to_bf16(a)
//   small = round_to_bf16(a - float(big))
// such that  a ≈ float(big) + float(small)  with small being the residual
// captured at bf16 precision.
// ---------------------------------------------------------------------------

// Exact bf16 -> fp32 by bits. bf16 is the high half of an fp32, so a shift (even elements) or a
// mask (odd elements) rebuilds it. Written as packed_convert<fp32_t>, LLVM rounds every element to
// bf16 a second time, which doubles the v_cvt_pk_bf16_f32 count. N must be even.
template <int N>
__device__ __forceinline__ auto bf16xN_readback(bf16x<N> b) -> packed_vec_t<fp32_t, N>
{
    static_assert(N % 2 == 0, "bf16 planes are read back two elements per 32-bit register");
    constexpr int H = N / 2;

    const auto bits = __builtin_bit_cast(packed_vec_t<uint32_t, H>, b);
    const auto even = __builtin_bit_cast(packed_vec_t<fp32_t, H>, bits << 16);
    const auto odd  = __builtin_bit_cast(packed_vec_t<fp32_t, H>, bits & 0xffff0000u);
    // Interleave back to element order: e0 o0 e1 o1 ...
    return [&]<int... I>(std::integer_sequence<int, I...>) {
        return __builtin_shufflevector(even, odd, ((I % 2) * H + I / 2)...);
    }(std::make_integer_sequence<int, N>{});
}

// How fp32xN_to_bf16_pair recovers f32(big) for the residual.
//
// readback: bf16xN_readback of the packed big plane.
// reconvert: plain a - f32(big). Use it when the planes feed the int16x4 operands of gfx950's _1k
//   bf16 MFMAs directly: the bit_cast there makes the backend convert element by element and reuse
//   those results, so the readback would add packed conversions instead of removing them.
enum class bf16_split_mode
{
    readback,
    reconvert,
};

// Passed as a trailing argument where a cast that may split tf32 takes the mode by deduction.
template <bf16_split_mode Mode>
using bf16_split_tag = std::integral_constant<bf16_split_mode, Mode>;

template <int N, bf16_split_mode Mode = bf16_split_mode::readback>
__device__ __forceinline__ auto fp32xN_to_bf16_pair(packed_vec_t<fp32_t, N> a) -> bf16_pair_x<N>
{
    bf16_pair_x<N> r;
    r.big = packed_convert<bf16_t>(a);
    if constexpr(Mode == bf16_split_mode::readback)
        r.small = packed_convert<bf16_t>(a - bf16xN_readback(r.big));
    else
        r.small = packed_convert<bf16_t>(a - packed_convert<fp32_t>(r.big));
    return r;
}

// fp32xN_to_bf16_pair with every value in the high half of its own dword over a zero low half:
// planes twice as wide, element 2i = 0 and 2i + 1 = the split of a[i]. That dword is exactly what
// bf16xN_readback yields, so the readback is the plane itself and, read as an fp32, also f32(big)
// for the residual.
template <int N>
__device__ __forceinline__ auto
fp32xN_to_bf16_pair_hi(packed_vec_t<fp32_t, N> a) -> bf16_pair_x<2 * N>
{
    const auto big_f32   = bf16xN_readback(packed_convert<bf16_t>(a));
    const auto small_f32 = bf16xN_readback(packed_convert<bf16_t>(a - big_f32));
    return {__builtin_bit_cast(bf16x<2 * N>, big_f32), __builtin_bit_cast(bf16x<2 * N>, small_f32)};
}

// Scalar form of fp32xN_to_bf16_pair.
__device__ __forceinline__ auto fp32_to_bf16_pair(fp32_t a) -> bf16_pair
{
    const bf16_t big = static_cast<bf16_t>(a);
    return {big, static_cast<bf16_t>(a - static_cast<fp32_t>(big))};
}
