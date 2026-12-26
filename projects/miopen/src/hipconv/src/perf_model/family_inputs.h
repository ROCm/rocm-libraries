#pragma once

// The performance model's inputs of the explicit-GEMM kernels, which have no descriptor fields.
//
// Every architecture's registry offers the same pointwise and patch_embed_gemm kernels, so their
// inputs hold a family code that resolve_inputs (model_inputs.inc) maps to each model's own family.

#include "perf_model/config_inputs.h"

namespace hipconv::perf_model
{

inline constexpr ConfigInputs POINTWISE_INPUTS{{}, POINTWISE_FAMILY};
inline constexpr ConfigInputs PATCH_EMBED_GEMM_INPUTS{{}, PATCH_EMBED_GEMM_FAMILY};

} // namespace hipconv::perf_model
