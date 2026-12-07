/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */
#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

/// Makes a physical anchor-to-anchor transition that the contract's `edge` records do not name a
/// fatal error: a scaffold branch GIR has no edge for would otherwise leave that path's frame
/// unchanged, and every slot on it wrong. A contract without `edge` records is not checked.
/// Changes no IR.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createGirFrameEdgeCheckPass();

}  // namespace stinkytofu
