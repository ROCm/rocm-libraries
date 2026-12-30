/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */
#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

/// Turns the GIR frame contract into memory tokens, for GirFrameMode Lower.
///
/// A token names one LDS buffer along the text path of the code, so an access that rotates gets
///
///     token = (text phase of its generation at its anchor + gdelta) mod ring
///
/// and one that does not rotate its absolute slot. A `Fence` gets the tokens of the buffers it
/// guards the same way. The pass then removes the contract: the tokens are all the passes after
/// it read, as they do for a kernel that never had a contract.
///
/// An instruction that still carries its producer's token must carry the one derived here. A
/// mismatch is fatal, as are a token nothing in the contract explains, a workgroup barrier that is
/// not a `Fence`, a buffer that lacks a text phase, and a ring of three or more buffers, which a
/// token cannot name on every path.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createGirLowerToMemTokenPass();
}  // namespace stinkytofu
