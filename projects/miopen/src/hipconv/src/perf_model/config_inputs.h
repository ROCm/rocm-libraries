#pragma once

// The performance model's inputs that depend on a config alone, computed at compile time.
//
// They are the config's family and its descriptor fields as uint8 inputs of the network's first
// layer. The
// fields come from the family's visit_config_fields (config_fields.h), transformed as
// tools/perf_model/data.py transforms the fields of a descriptor: true and false as 1 and 0, a
// number above 1 as log2(v + 1). A field of the family that the config lacks takes the value 0.
//
// Each architecture's model has its own weights, so its own inputs, computed at compile time in
// perf_model/<arch>_inputs.h (model_inputs.inc). A kernel table holds the inputs of its
// architecture's model.

#include <algorithm>
#include <array>
#include <cstdint>
#include <numbers>
#include <string_view>
#include <type_traits>

namespace hipconv::perf_model
{

// The most groups of 4 descriptor fields of a family in any model; model_inputs.inc checks each.
inline constexpr int MAX_FIELD_GROUPS = 8;

// Negative family codes, which each model's resolve_inputs maps to its own family index.
//
// The explicit-GEMM families have no descriptor fields, and every architecture's registry offers
// the same kernel of each.
inline constexpr int POINTWISE_FAMILY        = -1;
inline constexpr int PATCH_EMBED_GEMM_FAMILY = -2;
// Each code's family name, at index -1 - code.
inline constexpr std::string_view FIELDLESS_FAMILIES[] = {"pointwise", "patch_embed_gemm"};

// A family code larger than any model's NUM_FAMILIES.
inline constexpr int UNTRAINED_FAMILY_CODE = 1 << 30;

struct ConfigInputs
{
    // The family's fields, zero-padded to whole groups of 4.
    std::array<std::uint8_t, MAX_FIELD_GROUPS * 4> fields{};
    // An index into the model's FAMILIES; the model's NUM_FAMILIES or more for a family the model
    // was not trained on; or a code below zero.
    int family = UNTRAINED_FAMILY_CODE;
};

namespace detail
{
// x rounded to an integer, half to even, as __builtin_roundevenf rounds, which clang cannot
// constant-evaluate.
constexpr float round_half_even_constexpr(float x)
{
    // Every float of magnitude 2^23 or more is an integer.
    if(!(x > -8388608.0f && x < 8388608.0f))
        return x;
    const std::int32_t i = static_cast<std::int32_t>(x);
    const float t        = static_cast<float>(i);
    const float d        = x - t;
    if(d > 0.5f || (d == 0.5f && i % 2 != 0))
        return t + 1.0f;
    if(d < -0.5f || (d == -0.5f && i % 2 != 0))
        return t - 1.0f;
    // A negative x that rounds to zero gives -0, as the builtin does.
    return i == 0 && x < 0.0f ? -0.0f : t;
}

// x rounded to an integer, half to even, as torch.round rounds.
constexpr float round_half_even(float x)
{
    return std::is_constant_evaluated() ? round_half_even_constexpr(x) : __builtin_roundevenf(x);
}

// clamp(round(v / s) + z, 0, 255), rounding half to even.
constexpr std::uint8_t quantize(float v, float s, float z)
{
    const float q = round_half_even(v / s) + z;
    return static_cast<std::uint8_t>(std::min(std::max(q, 0.0f), 255.0f));
}

// log2(x) for x >= 1, as 2 atanh(s) / ln 2 with s = (m - 1) / (m + 1) <= 1/3 on the mantissa m.
//
// std::log2 is not constexpr. Rounded to float, the result equals std::log2's for every integer
// to 2^20 (perf_model_test).
constexpr double log2_at_least_1(double x)
{
    int e = 0;
    while(x >= 2.0)
    {
        x /= 2.0;
        ++e;
    }
    const double s  = (x - 1.0) / (x + 1.0);
    const double s2 = s * s;
    double term = s, sum = 0.0;
    for(int k = 1; k < 64; k += 2)
    {
        sum += term / k;
        term *= s2;
    }
    return e + 2.0 * sum / std::numbers::ln2;
}
} // namespace detail

} // namespace hipconv::perf_model
