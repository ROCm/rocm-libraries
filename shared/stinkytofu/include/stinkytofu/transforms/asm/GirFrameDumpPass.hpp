/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;
class StinkyAsmModule;

/// Appends what StinkyTofu derived from the GIR frame contract to \p path, the backend half of the
/// GIR frame differential: the anchor of every block, the anchor-to-anchor transitions, the frames,
/// the hazards and the contract as imported, as `gir-frame-dump` line records. `-` writes to
/// stdout. Changes no IR. \p actionTagCount is the converter's `gir.action_tag_count`, or -1 when
/// no converter ran.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createGirFrameDumpPass(std::string path,
                                                               int64_t actionTagCount = -1);

/// The module's `GirFrameDumpPath` and action tag count.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createGirFrameDumpPass(const StinkyAsmModule& module);

}  // namespace stinkytofu
