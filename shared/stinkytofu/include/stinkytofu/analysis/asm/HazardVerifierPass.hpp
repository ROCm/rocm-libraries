// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

/// Function string metadata HazardVerifierPass sets to its report when it finds a violation;
/// absent when it finds none. The driver turns it into a failure: TensileLite's rocisa binding
/// raises a Python RuntimeError for that kernel, and stinkytofu-opt -O exits non-zero.
inline constexpr const char* kHazardVerifierReportKey = "HazardVerifierPass.report";

/// Creates a pass that checks the final instruction stream against the hardware hazard rules
/// the earlier passes must leave in place. It changes nothing: a violation means some pass broke
/// a rule, which is that pass's bug to fix. Each rule runs only on an arch that needs it:
///
/// - TensorOpVNop (AsmCapsConfig::requiresVNopAfterTensorOp): every `tensor_load_to_lds` and
///   `tensor_store_from_lds` is directly followed, in its block, by a 32-bit `v_nop`.
///
/// Unlike HazardGapAnalysisPass, an opt-in report of producer->consumer cycle gaps, this pass
/// runs in the pipeline, after every pass that inserts instructions, and fails the kernel.
/// Every violation is printed to stderr; the pass context is marked failed
/// (PassContext::setAnalysisFailed) and the report is stored under kHazardVerifierReportKey.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createHazardVerifierPass();

}  // namespace stinkytofu
