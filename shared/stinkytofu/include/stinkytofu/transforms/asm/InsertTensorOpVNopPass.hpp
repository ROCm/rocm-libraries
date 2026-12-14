// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

/// Creates a pass that makes a 32-bit `v_nop` the next instruction after every tensor op
/// (`tensor_load_to_lds`, `tensor_store_from_lds`), on an arch with the
/// `RequiresVNopAfterTensorOp` capability (AsmCapsConfig::requiresVNopAfterTensorOp).
///
/// - The v_nop goes directly after the tensor op, in its block, so it also precedes a label,
///   a branch or s_endpgm, and sits between back-to-back tensor ops. A v_nop already there is
///   kept.
/// - When the next instruction to issue after that v_nop is `s_wait_alu`, `s_delay_alu` or
///   `s_set_vgpr_msb`, a second v_nop goes in front of it. Labels and directives emit nothing
///   and are looked through, into the next block as well.
///
/// Idempotent. Runs on the final instruction stream, ahead of the byte-layout passes.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createInsertTensorOpVNopPass();

}  // namespace stinkytofu
