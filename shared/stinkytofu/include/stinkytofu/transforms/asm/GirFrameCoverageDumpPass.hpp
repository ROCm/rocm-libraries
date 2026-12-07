/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */
#pragma once

#include <memory>
#include <string>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;
class StinkyAsmModule;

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
