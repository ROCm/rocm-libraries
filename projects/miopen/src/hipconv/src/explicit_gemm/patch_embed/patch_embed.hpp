#pragma once

#include "conv_kernel.h"
#include "hipconv/conv_params.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

typedef struct ihipStream_t* hipStream_t;

namespace hipconv::explicit_gemm
{

class GemmPlan;

// Whether `par` is a non-overlapping patch convolution this path can serve.
//
// Checked by the kernel family's is_applicable; exposed here so the workspace
// query and the launch agree on one definition.
// Defined inline so that CDNA 5 direct_wgrad, which leaves these layers to patch_embed, can call it
// in builds without HIPCONV_ENABLE_EXPLICIT_GEMM.
inline bool is_patch_embedding(const ConvParams& par)
{
    if(par.kh == 1 && par.kw == 1)
        return false; // the 1x1 family already runs these
    if(par.kh != par.stride_h || par.kw != par.stride_w)
        return false;
    if(par.dilation_h != 1 || par.dilation_w != 1)
        return false;
    if(par.groups != 1)
        return false;
    // PatchMap counts A's rows and the elements of a padded X row in 32 bits, and the GEMM takes
    // kh*kw*c as an int channel count.
    int64_t rows = 0;
    return !__builtin_mul_overflow(int64_t{par.n}, int64_t{par.p}, &rows) &&
           !__builtin_mul_overflow(rows, int64_t{par.q}, &rows) &&
           static_cast<uint64_t>(rows) <= UINT32_MAX &&
           (int64_t{par.w} + 2 * int64_t{par.pad_w}) * par.c <= UINT32_MAX &&
           static_cast<int64_t>(par.kh) * par.kw * par.c <= INT32_MAX;
}

// The plan for the GEMM the layer reduces to; see make_gemm_plan.
std::shared_ptr<GemmPlan> make_patch_embed_gemm_plan(const ConvParams& par);

// Bytes of scratch the layer needs: the permuted A matrix, n*p*q rows of kh*kw*c, followed by
// the GEMM's hipBLASLt workspace.
std::size_t patch_embed_workspace_bytes(const ConvParams& par);

// The passes of launch_patch_embed on `par`.
HIPCONV_INTERNAL_API LaunchCost patch_embed_launch_cost(const Device& dev, const ConvParams& par);

// Run the layer as a permute plus `plan`'s GEMM.
void launch_patch_embed(const ConvParams& par,
                        GemmPlan& plan,
                        const void* in,
                        const void* wei,
                        void* out,
                        void* workspace,
                        hipStream_t stream);

} // namespace hipconv::explicit_gemm
