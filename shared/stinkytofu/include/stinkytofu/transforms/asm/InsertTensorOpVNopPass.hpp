// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

/// Creates a pass that places a 32-bit `v_nop` directly after every tensor op
/// (`tensor_load_to_lds` / `tensor_store_from_lds`).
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
/// Idempotent: a tensor op whose next node is already a v_nop gets no second
/// one. Runs only on gfx1250 and only when
/// AsmCapsConfig::requiresVNopAfterTensorOp is set (module option
/// `RequiresVNopAfterTensorOp`, on by default).
STINKYTOFU_EXPORT std::unique_ptr<Pass> createInsertTensorOpVNopPass();

}  // namespace stinkytofu
