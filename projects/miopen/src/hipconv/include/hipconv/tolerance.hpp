#pragma once

#include "conv_params.hpp"
#include <hipconv/export.hpp>

namespace hipconv
{

// The rtol reported when no error model applies to a layer.
//
// The bound rests on gamma(n, u) = nu/(1 - nu), which holds only under nu < 1; past that none is
// available from it. A bound that is available can still be too loose to check against, which the
// caller judges; see docs/tolerance.md.
inline constexpr float TOLERANCE_UNAVAILABLE = -1.0f;

// Whether a reported rtol is a bound.
inline constexpr bool has_tolerance(float rtol)
{
    return rtol >= 0.0f;
}

// The error bound a kernel admits on each element of its result, derived in docs/tolerance.md:
//
//   |kernel - exact| <= atol + rtol * conv(|A|,|B|) + rtol_result * |exact|
//
// rtol bounds the fp32 accumulation and rtol_result the rounding of that sum to a narrower
// storage type. atol covers what neither relative term can, an fp16 result's subnormals.
struct Tolerance
{
    float atol        = 0.0f;
    float rtol        = TOLERANCE_UNAVAILABLE;
    float rtol_result = 0.0f;
};

// The tolerance for a kernel that accumulates by recursive summation over the whole contraction.
//
// Also the error a float CPU reference admits, since recursive summation is what one does. A
// kernel reporting a tolerance below this has a blocked accumulation that such a reference is too
// coarse to check, so the caller owes it a more accurate one; see
// docs/tolerance.md.
//
// rtol is TOLERANCE_UNAVAILABLE past the depth where the model applies. Throws
// std::invalid_argument for a `par` that get_valid_configs rejects as invalid.
HIPCONV_API void get_recursive_summation_tolerance(const ConvParams& par, Tolerance& tol);

// The same bound with rtol_result folded into rtol.
HIPCONV_API void get_recursive_summation_tolerance(const ConvParams& par, float& atol, float& rtol);

} // namespace hipconv
