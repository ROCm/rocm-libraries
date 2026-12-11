// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;
class PassContext;
struct StinkyInstruction;
struct AsmCapsConfig;
struct HWModel;

/// Number of 32-bit `v_nop`s that are the next instructions issued after \p inst:
/// HWModel::Tensor::trailingVNops for a tensor op (`tensor_load_to_lds` /
/// `tensor_store_from_lds`) when AsmCapsConfig::requiresVNopAfterTensorOp is set
/// (module option `RequiresVNopAfterTensorOp`), else 0.
///
/// The tensor op and its v_nops are one bundle. Up to InsertTensorOpVNopPass the
/// IR holds only the tensor op, and the passes that model the instruction stream
/// before then cost the tensor op with this many v_nops: the DAG scheduler and
/// the cycle estimate (one VALU issue each), InsertCoexecHazardPass (one co-issue
/// slot filler each) and InsertDelayAluPass (one instruction and one VALU each).
/// InsertWaitAluPass leaves them uncounted, so no s_wait_alu count is loosened by
/// them. InsertTensorOpVNopPass emits exactly this many, right after the tensor
/// op, so the model and the emitted stream cannot diverge.
STINKYTOFU_EXPORT int trailingVNops(const StinkyInstruction& inst, const HWModel& hw,
                                    const AsmCapsConfig& caps);
/// Same, with the hardware model and caps of \p passCtx.
STINKYTOFU_EXPORT int trailingVNops(const StinkyInstruction& inst, const PassContext& passCtx);

/// Creates a pass that places the trailing 32-bit `v_nop`s (trailingVNops())
/// directly after every tensor op (`tensor_load_to_lds` / `tensor_store_from_lds`).
///
/// On gfx1250 a 32-bit v_nop must be the next instruction after every tensor op.
/// "Next" means the next issued instruction: no wait, delay, prefetch, `s_nop`
/// or alignment padding may sit between the two (labels may, they emit no
/// code). This holds for back-to-back tensor ops too, and before a branch or
/// `s_endpgm`.
///
/// The v_nop goes into the same basic block, as the node right after the tensor
/// op and so ahead of any label that follows it. The pass runs late, after
/// scheduling and every hazard / wait pass, and before the byte-layout passes;
/// the PC-relative SW instruction prefetch keeps the tensor op and its v_nop
/// together (see SwPrefetchRelCommon).
///
/// The earlier passes already counted these v_nops as part of the tensor op, so
/// a v_nop that already follows a tensor op (a co-issue hazard filler, say) is
/// not one of them: the pass always inserts its own. Run it once.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createInsertTensorOpVNopPass();

}  // namespace stinkytofu
