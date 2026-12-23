#pragma once

#include "hipconv/conv_params.hpp"
#include "hipconv/tolerance.hpp"
#include "internal_api.h"

#include <cstddef>

namespace hipconv
{

float get_unit_roundoff(DataType dtype);

size_t get_accumulation_depth(const ConvParams& par);

// The longest path from a product to one result element, in the kernel's own terms: matrix
// instructions chained into one accumulator, then further fp32 additions.
//
// It names no rounding inside an instruction; the test harness supplies that.
struct ReductionShape
{
    // Products one instruction contributes to each accumulator element; 1 is a scalar FMA.
    int instruction_k = 1;
    // Instructions accumulated in sequence into one accumulator.
    size_t chain = 0;
    // fp32 additions after the chain: LDS staging, atomics and reduction passes.
    size_t partials = 0;
};

// Recursive summation over the whole contraction; its bound holds in any summation order.
HIPCONV_INTERNAL_API ReductionShape get_default_reduction_shape(const ConvParams& par);

// Compute tolerance for convolution kernels that use mixed-precision
// matrix multiply (low-precision inputs, fp32 accumulation), at the recursive depth of the whole
// contraction.
//
// rtol is TOLERANCE_UNAVAILABLE at a depth past gamma's hypothesis, where no bound exists.
HIPCONV_INTERNAL_API Tolerance get_mixed_precision_tolerance(const ConvParams& par);

// The same, for a kernel whose accumulation is blocked.
//
// `chain_depth` counts the fp32 roundings along the accumulator's chain of matrix instructions,
// which tf32 runs three times over, and `partials` those after the chain; see docs/tolerance.md.
HIPCONV_INTERNAL_API Tolerance get_mixed_precision_tolerance(const ConvParams& par,
                                                             size_t chain_depth,
                                                             size_t partials = 0);

// The bound at `shape` when an instruction adds its products to the accumulator one at a time,
// which bounds any order inside the instruction.
HIPCONV_INTERNAL_API Tolerance get_worst_case_tolerance(const ConvParams& par,
                                                        const ReductionShape& shape);

// The two-coefficient rtol: rtol + rtol_result, since |exact| <= conv(|A|,|B|).
//
// rtol carries the factor 1 + u_low, so this is u_low + gamma * (1 + u_low), the bound the
// shared model gives when it scales the storage rounding by conv(|A|,|B|).
HIPCONV_INTERNAL_API float folded_rtol(const Tolerance& tol);

} // namespace hipconv
