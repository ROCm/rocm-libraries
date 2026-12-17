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

/// Appends to \p path what the GIR frame passes would synchronize next to what the kernel already
/// does, for GIR frame mode Observe: for every cross-agent hazard a `coverage` record naming the
/// barriers that cover it on its paths and whether a path reaches the consumer with none, and for
/// every RAW publication point fence placement would wait at a `raw-fence` record. The records
/// follow the function's `gir-frame-dump` section. Reads the frame analysis only: it changes no IR
/// and records no `GirFenceCoverage`, so the code emitted is the token path's. `-` writes to
/// stdout.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createGirFrameCoverageDumpPass(std::string path);

/// The module's `GirFrameDumpPath`.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createGirFrameCoverageDumpPass(
    const StinkyAsmModule& module);

}  // namespace stinkytofu
