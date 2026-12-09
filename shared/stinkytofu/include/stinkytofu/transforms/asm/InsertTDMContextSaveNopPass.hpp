// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

/// Puts a v_nop directly after every tensor_load_to_lds and tensor_store_from_lds on the gfx12.5
/// family, so a context save that lands right after a tensor instruction can be handled by the
/// trap handler.
///
/// The v_nop has to be the next instruction that issues, so it also goes before another tensor
/// instruction or an s_wait_tensorcnt, before a branch or s_endpgm, and at the end of a block that
/// falls through. This is the rule of the LLVM AMDGPU backend's tdm-context-save-hazard feature
/// (llvm-project #246001), which covers compiler-generated code; TensileLite's kernels do not go
/// through that backend.
///
/// Unlike LLVM, which looks past meta instructions, a v_nop is reused only when it is the very
/// next node, so a pseudo instruction between the two gets a second v_nop. That is harmless.
/// The pass is idempotent and a no-op outside gfx12.5. Today only the gfx1250 pipeline (gfx1250
/// and gfx1250-strict) runs it.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createInsertTDMContextSaveNopPass();

}  // namespace stinkytofu
