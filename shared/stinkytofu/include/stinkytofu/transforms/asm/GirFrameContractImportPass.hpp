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

/// Copies the module's versioned GIR frame contract onto a scoped temporary Function.
///
/// Under GirFrameMode Own a module without a contract, or without any GIR action tag, is a
/// fatal error. Under Observe it is a warning: with no contract nothing is installed, and a
/// contract without tags is installed all the same.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createGirFrameContractImportPass(
    const StinkyAsmModule& module);

/// Removes the contract the import pass installed, so the passes after it see a Function without
/// one. GirFrameMode Observe runs it after the dump and the edge check: every pass that reads a
/// contract would otherwise change the code.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createGirFrameContractDropPass();

}  // namespace stinkytofu
