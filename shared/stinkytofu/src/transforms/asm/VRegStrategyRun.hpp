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

#include <optional>

#include "stinkytofu/ir/asm/VRegTable.hpp"
#include "stinkytofu/transforms/asm/VRegPlacement.hpp"

namespace stinkytofu {

// The step of placeVRegs (VRegPlacement.hpp) after planVRegPlacement, outside the public headers
// so that the unit tests can hand it a strategy that breaks the contract; a built-in strategy
// cannot be made to.

/// A placement strategy, such as placeFmhaAutomaticCandidate: sets `out.starts` or `out.failure`,
/// and `out.order`, for `problem`, planVRegPlacement's for `table`.
using VRegStrategy = void (*)(const VRegTable& table, const VRegPlacementProblem& problem,
                              VRegPlacement& out);

/// Runs `strategy` on an empty `out` and checks its result as placeVRegs documents
/// (verifyVRegStrategyResult, which also sets `out.result`). Returns placeVRegs' internal error
/// instead, and leaves `out` empty, when the check rejects the result.
std::optional<VRegPlacementError> runVRegStrategy(const VRegTable& table,
                                                  const VRegPlacementProblem& problem,
                                                  VRegStrategy strategy, VRegPlacement& out);

}  // namespace stinkytofu
