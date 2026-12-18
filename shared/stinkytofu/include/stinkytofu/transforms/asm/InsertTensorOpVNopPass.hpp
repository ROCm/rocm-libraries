// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;
class PassContext;
struct StinkyInstruction;

/// True when \p inst is a tensor op (`tensor_load_to_lds` / `tensor_store_from_lds`) whose
/// v_nop is not in the IR yet: the node right after it is not a v_nop.
STINKYTOFU_EXPORT bool tensorOpVNopPending(const StinkyInstruction& inst);

/// Number of 32-bit `v_nop`s still to be placed after \p inst: 1 for a tensor op whose v_nop is
/// pending (tensorOpVNopPending) on an arch with the `RequiresVNopAfterTensorOp` capability
/// (AsmCapsConfig::requiresVNopAfterTensorOp), else 0.
///
/// The DAG scheduler runs before InsertTensorOpVNopPass and costs the tensor op with that
/// v_nop: one VALU issue, one co-issue slot fill, and one VA_VDST event in its s_wait_alu
/// scoreboard. Once the pass has run, every tensor op is followed by its v_nop and this is 0,
/// so the later passes count the real instruction instead.
STINKYTOFU_EXPORT int trailingVNops(const StinkyInstruction& inst, const PassContext& passCtx);

/// Creates a pass that makes a 32-bit `v_nop` the next instruction after every tensor op
/// (`tensor_load_to_lds`, `tensor_store_from_lds`), on an arch with the
/// `RequiresVNopAfterTensorOp` capability (AsmCapsConfig::requiresVNopAfterTensorOp).
///
/// - The v_nop goes directly after the tensor op, in its block, so it also precedes a label,
///   a branch or s_endpgm, and sits between back-to-back tensor ops. A v_nop already there is
///   kept, so the pass is idempotent.
/// - It runs per function after scheduling and VGPR MSB placement and before InsertWaitAlu,
///   so the wait, hazard, delay and cycle passes see the v_nop as a real instruction.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createInsertTensorOpVNopPass();

}  // namespace stinkytofu
