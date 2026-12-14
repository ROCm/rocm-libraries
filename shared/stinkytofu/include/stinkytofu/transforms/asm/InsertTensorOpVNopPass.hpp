// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;
class PassContext;
struct StinkyInstruction;

/// Number of 32-bit `v_nop`s the passes cost as part of \p inst: 1 for a tensor op
/// (`tensor_load_to_lds` / `tensor_store_from_lds`) on an arch with the
/// `RequiresVNopAfterTensorOp` capability (AsmCapsConfig::requiresVNopAfterTensorOp), else 0.
///
/// The tensor op and that v_nop are one bundle. Up to InsertTensorOpVNopPass the IR
/// holds only the tensor op, and the passes that model the instruction stream before
/// then cost the tensor op with it: the DAG scheduler and the cycle estimate (one VALU
/// issue) and InsertCoexecHazardPass (one co-issue slot filler). InsertWaitAluPass and
/// InsertDelayAluPass do not count it: an uncounted VALU never loosens an s_wait_alu
/// count, and no s_delay_alu is packed across a tensor op.
///
/// InsertTensorOpVNopPass emits this many right after the tensor op. The second v_nop
/// it adds in front of `s_wait_alu`, `s_delay_alu` or `s_set_vgpr_msb` is not part of
/// this count, so the earlier passes do not cost that one.
STINKYTOFU_EXPORT int trailingVNops(const StinkyInstruction& inst, const PassContext& passCtx);

/// Creates a pass that makes a 32-bit `v_nop` the next instruction after every tensor op
/// (`tensor_load_to_lds`, `tensor_store_from_lds`), on an arch with the
/// `RequiresVNopAfterTensorOp` capability (AsmCapsConfig::requiresVNopAfterTensorOp).
///
/// - The v_nop goes directly after the tensor op, in its block, so it also precedes a label,
///   a branch or s_endpgm, and sits between back-to-back tensor ops.
/// - When the next instruction to issue after that v_nop is `s_wait_alu`, `s_delay_alu` or
///   `s_set_vgpr_msb`, a second v_nop goes in front of it. Labels and directives emit nothing
///   and are looked through, into the next block as well.
/// - The earlier passes already counted the first v_nop as part of the tensor op, so a v_nop
///   that already follows a tensor op (a co-issue hazard filler, say) is not that one: the
///   pass always inserts its own.
///
/// Not idempotent: run it once. Runs on the final instruction stream, ahead of the byte-layout
/// passes.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createInsertTensorOpVNopPass();

}  // namespace stinkytofu
