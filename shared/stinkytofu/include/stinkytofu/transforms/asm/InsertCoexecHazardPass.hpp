/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */
#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

/// Insert V_NOPs for gfx1250 co-execution data hazards HW cannot detect: forward-walk
/// each consumer, scan back for an overlapping XDL/TRANS producer, and space them by
/// VALU-pipe co-execution slots.
///
/// The optional gfx12.5 in-place WMMA accumulation check is disabled by default
/// and intended for direct pass debugging. In the backend pipeline, prefer
/// createWmmaInPlaceAccumulationCheckPass() after scheduling so diagnostics see
/// the final WMMA order.
///
/// Per-function pass; run over all functions via createFunctionToModuleAdaptor.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createInsertCoexecHazardPass(
    bool checkInPlaceAccumulation = false);

/// Diagnostic-only pass: report gfx12.5 in-place WMMA accumulation violations
/// without inserting coexec hazard NOPs. Run after scheduling when checking
/// generated kernels.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createWmmaInPlaceAccumulationCheckPass();

}  // namespace stinkytofu
