/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */
#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;
class StinkyAsmModule;

/// Refuses a kernel with a physical anchor-to-anchor transition that the contract's `edge` records
/// do not name: a scaffold branch GIR has no edge for would otherwise leave that path's frame
/// unchanged, and every slot on it wrong. A contract without `edge` records is not checked.
/// Changes no IR.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createGirFrameEdgeCheckPass();

/// The same check under the module's GirFrameMode. Under Observe an undeclared transition is a
/// warning instead: the contract is dropped right after, so no code can depend on it.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createGirFrameEdgeCheckPass(const StinkyAsmModule& module);

}  // namespace stinkytofu
