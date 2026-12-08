// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {

// What turns the scores S = scale_s * Q K^T into the P of O = P V.
//
// SOFTMAX is attention as usual: P = softmax(S), row by row.
// The others are generalized dot-product attention (GDPA): P = act(S) elementwise, with no
// row max, no row sum and no normalization of O, so no LSE either. A masked or padded key
// contributes nothing (P = 0) whatever act(-inf) would be.
//   FAST_GELU: gelu with the tanh approximation, x * sigmoid(2 sqrt(2/pi) (x + 0.044715 x^3)),
//              which is 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) exactly
// A GDPA pipeline may take its activation at run time instead (kSelectableActivation): one of
// AttentionActivationId, a kernel argument, which may differ from head to head.
enum class BlockAttentionActivationEnum
{
    SOFTMAX   = 0,
    FAST_GELU = 1,
};

// The activations a pipeline takes at run time, x the scaled score:
//   RAW             x
//   GELU            0.5 x (1 + erf(x / sqrt(2)))
//   GELU_APPROX     0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
//   FAST_GELU       GELU_APPROX
//   LEAKY_RELU      x >= 0 ? x : 0.01 x
//   RELU            max(x, 0)
//   FAST_GELU_BF16  GELU_APPROX with sqrt(2/pi) rounded to bf16 (0.796875)
//   SILU            x sigmoid(x)
//   FAST_SILU       SILU
//   HARDSWISH       x clamp(x + 3, 0, 6) / 6
//   RELU_SQUARE     max(x, 0)^2
// Each is 0 at 0.
enum class AttentionActivationId : int32_t
{
    RAW            = 0,
    GELU           = 1,
    GELU_APPROX    = 2,
    FAST_GELU      = 3,
    LEAKY_RELU     = 4,
    RELU           = 5,
    FAST_GELU_BF16 = 6,
    SILU           = 7,
    FAST_SILU      = 8,
    HARDSWISH      = 9,
    RELU_SQUARE    = 10,
};
inline constexpr int32_t kAttentionActivationIds = 11;

namespace detail {
// T::Activation where T has one (TileFmhaTraits, BlockFmhaPipelineProblem), softmax otherwise
template <typename T, typename = void>
inline constexpr auto fmha_activation_v = BlockAttentionActivationEnum::SOFTMAX;
template <typename T>
inline constexpr auto fmha_activation_v<T, std::void_t<decltype(T::Activation)>> = T::Activation;
} // namespace detail

// The pipelines mask a key out of GDPA with a score of 0 instead of zeroing P, which needs
// act(0) = 0: an activation states it here.
template <BlockAttentionActivationEnum>
inline constexpr bool attention_activation_zero_at_zero_v = false;
template <>
inline constexpr bool attention_activation_zero_at_zero_v<BlockAttentionActivationEnum::FAST_GELU> =
    true;

// What a pipeline needs to know of its activation, in one place:
// - is_softmax: softmax, or GDPA (P = act(scale_s * S), no row max/sum, no normalization of O);
// - masked_score: the score a masked or padded key gets, -inf for softmax and, for GDPA, 0,
//   which the activation maps to 0 (act(0) = 0, checked here), so P needs no check for it.
// GDPA's scores take no exp2, so a GDPA pipeline also tells the kernel to pass scale_s as is
// (kIgnoreFastExp2 = !is_softmax).
template <BlockAttentionActivationEnum Activation>
struct BlockAttentionActivationTraits
{
    static constexpr bool is_softmax = Activation == BlockAttentionActivationEnum::SOFTMAX;
    static_assert(is_softmax || attention_activation_zero_at_zero_v<Activation>,
                  "GDPA masks keys with a score of 0, so act(0) must be 0");
    static constexpr float masked_score = is_softmax ? -numeric<float>::infinity() : 0.f;
};

// act(scale * x) of a GDPA activation, in fp32. scale is uniform: its products below are
// hoisted out of the caller's loops. FAST_GELU is ck_tile::element_wise::FastGelu's tanh GELU,
// written for this hot loop: scale folded into its constants and, on gfx125, the hardware tanh
// (one transcendental), where FastGelu takes an exp and a division.
template <BlockAttentionActivationEnum Activation>
CK_TILE_DEVICE float attention_activation(float x, float scale)
{
    static_assert(Activation != BlockAttentionActivationEnum::SOFTMAX,
                  "softmax is not elementwise");
    if constexpr(Activation == BlockAttentionActivationEnum::FAST_GELU)
    {
        // y = scale x; gelu_tanh(y) = h y (1 + tanh(u)), h = 1/2, u = sqrt(2/pi) (y + 0.044715 y^3)
        constexpr float c0 = 0.7978845608028654f;
        constexpr float c1 = c0 * 0.044715f;
        const float a0     = c0 * scale;                 // u = x (a0 + a1 x^2)
        const float a1     = c1 * scale * scale * scale; //
        const float hs     = 0.5f * scale;
        const float u      = x * __builtin_fmaf(a1, x * x, a0);
        const float hy     = hs * x;
#if defined(__gfx125__)
        // one transcendental: the hardware tanh
        return __builtin_fmaf(hy, __builtin_amdgcn_tanhf(u), hy);
#else
        // tanh(u) = 1 - 2 / (1 + e^(2u)), as 2 hy sigmoid(2u)
        return 2.f * hy * __builtin_amdgcn_rcpf(1.f + exp2(-2.f * 1.4426950408889634f * u));
#endif
    }
    else
    {
        static_assert(Activation == BlockAttentionActivationEnum::FAST_GELU,
                      "attention_activation: an activation without an implementation");
    }
}

// The constant factor attention_activation_x2 can leave to the caller: act(scale x) =
// attention_activation_out_factor(scale) * act'(x).
template <BlockAttentionActivationEnum Activation>
CK_TILE_DEVICE constexpr float attention_activation_out_factor(float scale)
{
    static_assert(Activation == BlockAttentionActivationEnum::FAST_GELU,
                  "attention_activation_out_factor: an activation without an implementation");
    return 0.5f * scale;
}

// p[i] = attention_activation(s[i], scale) over two equally long thread buffers of fp32, two
// scores at a time on packed fp32 and in three passes (on gfx125: no hardware tanh waits on its
// own input or feeds the next instruction). kOutFactor leaves out
// attention_activation_out_factor(scale) for the caller to take once on the gemm's output: p is
// then 2 / scale times larger, so a 16-bit P needs the range of bf16 for it.
template <BlockAttentionActivationEnum Activation, bool kOutFactor, typename SBuf, typename PBuf>
CK_TILE_DEVICE void attention_activation_x2(const SBuf& s, PBuf& p, float scale)
{
    static_assert(Activation == BlockAttentionActivationEnum::FAST_GELU,
                  "attention_activation_x2: an activation without an implementation");
    constexpr index_t kN = SBuf::size();
    static_assert(kN % 2 == 0 && PBuf::size() == kN);
#if defined(__gfx125__)
    // y = (h x) (1 + tanh(u)), u = x (a0 + a1 x^2) as in attention_activation; h = 1 with
    // kOutFactor, else its 0.5 scale
    constexpr float c0 = 0.7978845608028654f;
    constexpr float c1 = c0 * 0.044715f;
    const float a1s    = c1 * scale * scale * scale;
    const fp32x2_t a0  = {c0 * scale, c0 * scale};
    const fp32x2_t a1  = {a1s, a1s};
    const float hs     = attention_activation_out_factor<Activation>(scale);
    const fp32x2_t h   = {hs, hs};
    static_for<0, kN / 2, 1>{}([&](auto i) {
        const fp32x2_t x       = {s[number<2 * i>{}], s[number<2 * i + 1>{}]};
        const fp32x2_t u       = x * (a1 * (x * x) + a0);
        p(number<2 * i>{})     = u[0];
        p(number<2 * i + 1>{}) = u[1];
    });
    static_for<0, kN, 1>{}([&](auto i) { p(i) = __builtin_amdgcn_tanhf(p[i]); });
    static_for<0, kN / 2, 1>{}([&](auto i) {
        fp32x2_t x = {s[number<2 * i>{}], s[number<2 * i + 1>{}]};
        if constexpr(!kOutFactor)
            x = x * h;
        const fp32x2_t t       = {p[number<2 * i>{}], p[number<2 * i + 1>{}]};
        const fp32x2_t y       = x * t + x;
        p(number<2 * i>{})     = y[0];
        p(number<2 * i + 1>{}) = y[1];
    });
#else
    const float r = kOutFactor ? 1.f / attention_activation_out_factor<Activation>(scale) : 1.f;
    static_for<0, kN, 1>{}(
        [&](auto i) { p(i) = attention_activation<Activation>(s[i], scale) * r; });
#endif
}

// attention_activation_x2 on prescaled scores, one packed operation less per pair. With
// w = attention_activation_prescale(scale) * x (the caller scales one gemm operand by it, once),
// FAST_GELU's u = sqrt(2/pi) (y + 0.044715 y^3), y = scale x, is w (kM + w^2), and
// act(scale x) = attention_activation_prescaled_out_factor() * w (1 + tanh(u)): this computes
// p = w (1 + tanh(u)), the caller takes the factor (on the other operand, or on the gemm's
// output). The operand's scaling rounds it once more.
template <BlockAttentionActivationEnum Activation>
CK_TILE_DEVICE float attention_activation_prescale(float scale)
{
    static_assert(Activation == BlockAttentionActivationEnum::FAST_GELU,
                  "attention_activation_prescale: an activation without an implementation");
    // cbrt(sqrt(2/pi) * 0.044715)
    return 0.32920349f * scale;
}
template <BlockAttentionActivationEnum Activation>
CK_TILE_DEVICE constexpr float attention_activation_prescaled_out_factor()
{
    static_assert(Activation == BlockAttentionActivationEnum::FAST_GELU,
                  "attention_activation_prescaled_out_factor: an activation without an "
                  "implementation");
    // 0.5 / cbrt(sqrt(2/pi) * 0.044715)
    return 1.51881743f;
}
template <BlockAttentionActivationEnum Activation, typename SBuf, typename PBuf>
CK_TILE_DEVICE void attention_activation_prescaled_x2(const SBuf& s, PBuf& p)
{
    static_assert(Activation == BlockAttentionActivationEnum::FAST_GELU,
                  "attention_activation_prescaled_x2: an activation without an implementation");
    constexpr index_t kN = SBuf::size();
    static_assert(kN % 2 == 0 && PBuf::size() == kN);
    // sqrt(2/pi) / cbrt(sqrt(2/pi) * 0.044715)
    constexpr float kM = 2.42368195f;
#if defined(__gfx125__)
    const fp32x2_t m = {kM, kM};
    static_for<0, kN / 2, 1>{}([&](auto i) {
        const fp32x2_t w       = {s[number<2 * i>{}], s[number<2 * i + 1>{}]};
        const fp32x2_t u       = w * (w * w + m);
        p(number<2 * i>{})     = u[0];
        p(number<2 * i + 1>{}) = u[1];
    });
    static_for<0, kN, 1>{}([&](auto i) { p(i) = __builtin_amdgcn_tanhf(p[i]); });
    static_for<0, kN / 2, 1>{}([&](auto i) {
        const fp32x2_t w       = {s[number<2 * i>{}], s[number<2 * i + 1>{}]};
        const fp32x2_t t       = {p[number<2 * i>{}], p[number<2 * i + 1>{}]};
        const fp32x2_t y       = w * t + w;
        p(number<2 * i>{})     = y[0];
        p(number<2 * i + 1>{}) = y[1];
    });
#else
    static_for<0, kN, 1>{}([&](auto i) {
        const float w = s[i];
        p(i)          = w * (1.f + tanhf(w * (w * w + kM)));
    });
#endif
}

// The activation picked at run time, `id` (an AttentionActivationId; the wave's one value),
// over two equally long thread buffers of fp32. An id that is none of them is RAW.
namespace detail {
// erf to 1.5e-7 (Abramowitz and Stegun 7.1.26)
CK_TILE_DEVICE float attention_activation_erf(float x)
{
    const float a = x < 0.f ? -x : x;
    const float t = 1.f / (1.f + 0.3275911f * a);
    const float poly =
        t * (0.254829592f +
             t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    const float y = 1.f - poly * exp2(-1.4426950408889634f * a * a);
    return x < 0.f ? -y : y;
}
} // namespace detail
// Every activation has the one form
//   act(y) = out * g(w),  w = in * y,
// with constants `in` and `out` and a core g that has no constant factor left in it:
//   the tanh GELUs   in = cbrt(c0 0.044715)   g = w (1 + tanh(w (w^2 + c0 / in)))   out = 0.5 / in
//                    (c0: sqrt(2/pi), or 0.796875 for FAST_GELU_BF16)
//   GELU             in = 1 / sqrt(2)         g = w (1 + erf(w))                    out = sqrt(2) /
//   2 SILU, FAST_SILU  in = log2(e)             g = w / (1 + 2^-w)                    out = ln(2)
//   HARDSWISH        in = 1                   g = w min(max(w + 3, 0), 6)           out = 1 / 6
//   RELU, LEAKY_RELU, RELU_SQUARE, RAW        in = 1, g the activation, out = 1
// So a caller computes g alone on every score and takes the two constants where they are
// cheapest: `in` (times its scale of the scores) on a gemm operand once, or on the score; `out`
// (times any scale past the activation) on the other operand, on the gemm's output, or on g.
CK_TILE_DEVICE float attention_activation_selected_in(int32_t id)
{
    switch(static_cast<AttentionActivationId>(id))
    {
    case AttentionActivationId::GELU: return 0.70710678118654752f;
    case AttentionActivationId::GELU_APPROX:
    case AttentionActivationId::FAST_GELU: return 0.329203491f;
    case AttentionActivationId::FAST_GELU_BF16: return 0.329064586f;
    case AttentionActivationId::SILU:
    case AttentionActivationId::FAST_SILU: return 1.4426950408889634f;
    case AttentionActivationId::HARDSWISH:
    case AttentionActivationId::RELU_SQUARE:
    case AttentionActivationId::LEAKY_RELU:
    case AttentionActivationId::RELU:
    case AttentionActivationId::RAW:
    default: return 1.f;
    }
}
CK_TILE_DEVICE float attention_activation_selected_out(int32_t id)
{
    switch(static_cast<AttentionActivationId>(id))
    {
    case AttentionActivationId::GELU: return 0.70710678118654752f;
    case AttentionActivationId::GELU_APPROX:
    case AttentionActivationId::FAST_GELU: return 1.51881743f;
    case AttentionActivationId::FAST_GELU_BF16: return 1.51945855f;
    case AttentionActivationId::SILU:
    case AttentionActivationId::FAST_SILU: return 0.69314718055994529f;
    case AttentionActivationId::HARDSWISH: return 1.f / 6;
    case AttentionActivationId::RELU_SQUARE:
    case AttentionActivationId::LEAKY_RELU:
    case AttentionActivationId::RELU:
    case AttentionActivationId::RAW:
    default: return 1.f;
    }
}
// p[i] = g(w), w = s[i] * in_scale, or s[i] itself with `scaled` (the scores came out of a gemm
// whose operand took in_scale)
template <typename SBuf, typename PBuf>
CK_TILE_DEVICE void attention_activation_selected_core(
    const SBuf& s, PBuf& p, int32_t id, float in_scale, bool scaled = false)
{
    constexpr index_t kN = SBuf::size();
    static_assert(PBuf::size() == kN && kN % 2 == 0);
    // An element at a time, each settled before the next is begun: the buffers are a wave's
    // whole tile, and the elements' intermediate values all at once would not fit in the
    // registers beside it.
    const auto settled = [](float x) {
#if defined(__gfx125__)
        __asm__ volatile("" : "+v"(x));
#endif
        return x;
    };
    const auto each = [&](const auto& g) {
        if(scaled)
            static_for<0, kN, 1>{}([&](auto i) { p(i) = settled(g(s[i])); });
        else
            static_for<0, kN, 1>{}([&](auto i) { p(i) = settled(g(s[i] * in_scale)); });
    };
    // the tanh GELUs, m = c0 / in: two scores a packed operation, as
    // attention_activation_prescaled_x2
    const auto tanh_gelu = [&](float m_) {
#if defined(__gfx125__)
        const fp32x2_t m  = {m_, m_};
        const fp32x2_t in = {in_scale, in_scale};
        static_for<0, kN / 2, 1>{}([&](auto i) {
            fp32x2_t w = {s[number<2 * i>{}], s[number<2 * i + 1>{}]};
            if(!scaled)
                w = w * in;
            const fp32x2_t u       = w * (w * w + m);
            p(number<2 * i>{})     = u[0];
            p(number<2 * i + 1>{}) = u[1];
        });
        static_for<0, kN, 1>{}([&](auto i) { p(i) = __builtin_amdgcn_tanhf(p[i]); });
        static_for<0, kN / 2, 1>{}([&](auto i) {
            fp32x2_t w = {s[number<2 * i>{}], s[number<2 * i + 1>{}]};
            if(!scaled)
                w = w * in;
            const fp32x2_t t       = {p[number<2 * i>{}], p[number<2 * i + 1>{}]};
            const fp32x2_t y       = w * t + w;
            p(number<2 * i>{})     = y[0];
            p(number<2 * i + 1>{}) = y[1];
        });
#else
        each([&](float w) { return w * (1.f + tanhf(w * (w * w + m_))); });
#endif
    };
    switch(static_cast<AttentionActivationId>(id))
    {
    case AttentionActivationId::GELU:
        each([](float w) { return w * (1.f + detail::attention_activation_erf(w)); });
        break;
    case AttentionActivationId::GELU_APPROX:
    case AttentionActivationId::FAST_GELU: tanh_gelu(2.42368195f); break;
    case AttentionActivationId::FAST_GELU_BF16: tanh_gelu(2.42163707f); break;
    case AttentionActivationId::LEAKY_RELU:
        each([](float w) { return w >= 0.f ? w : 0.01f * w; });
        break;
    case AttentionActivationId::RELU: each([](float w) { return w >= 0.f ? w : 0.f; }); break;
    case AttentionActivationId::SILU:
    case AttentionActivationId::FAST_SILU:
        each([](float w) { return w / (1.f + exp2(-w)); });
        break;
    case AttentionActivationId::HARDSWISH:
        each([](float w) {
            const float t = w + 3.f;
            return w * (t < 0.f ? 0.f : (t > 6.f ? 6.f : t));
        });
        break;
    case AttentionActivationId::RELU_SQUARE:
        each([](float w) {
            const float r = w >= 0.f ? w : 0.f;
            return r * r;
        });
        break;
    case AttentionActivationId::RAW:
    default: each([](float w) { return w; }); break;
    }
}

} // namespace ck_tile
