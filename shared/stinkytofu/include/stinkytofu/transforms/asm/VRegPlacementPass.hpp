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

/// Replaces the virtual register operands of a function that carries a VRegTable (VRegTable.hpp)
/// by physical registers. A function without the table is left unchanged.
///
/// Every entry must have a fixed start: this pass places nothing yet, and reads none of the
/// table's requirements, in-flight spans or effects. An entry without a fixed start or with one
/// outside the table's budget, a virtual operand outside every entry, points that do not
/// cover the function's instructions, or (when the table lists blocks) a branch that disagrees
/// with them (firstVRegControlFlowMismatch) are fatal errors. After the pass no operand of the
/// function is virtual.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createVRegPlacementPass();

}  // namespace stinkytofu
