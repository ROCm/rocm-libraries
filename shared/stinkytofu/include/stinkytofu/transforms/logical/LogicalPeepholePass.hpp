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
#include <string>
#include <vector>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

/// High-level IR peephole optimization pass
///
/// Applies architecture-independent optimizations on high-level IR
/// before lowering to assembly IR. Includes:
///   - Constant folding (e.g., mul(mul(x, c1), c2) -> mul(x, c1*c2))
///   - Algebraic simplifications (e.g., mul(x, 1) -> mov(x))
///   - Instruction fusion (e.g., add+mul -> fma)
///   - Dead move elimination
///
/// This pass operates on LogicalInstruction objects in IRList before they
/// are lowered to StinkyInstruction (assembly IR).
///
/// Now uses the unified Pass infrastructure:
///   - Operates on Function -> BasicBlock -> IRList
///   - Works with raw LogicalInstruction* pointers
///   - Integrates with PassManager
///
/// Usage:
/// ```cpp
/// PassManager pm;
/// pm.addPass(createLogicalPeepholePass());
/// pm.run();
/// ```
///
/// *enabledPatterns* optionally restricts the pass to a subset of patterns by
/// name (PatternMatcher::getName()). An empty list (the default) runs every
/// pattern from createAllPatterns() -- preserving the behaviour the unit tests
/// and intrinsic-compiler rely on. The gfx1250 logical-IR migration wires the
/// pass into the production lowering pipeline with only the faithful activation
/// fusion families enabled, so the remaining (more aggressive) patterns stay
/// dormant until the migration is complete.
///
/// *convertExpCoeffToHex* (gfx1250 logical-IR migration, stage-2) ports the
/// Python Activation.ConvertCoeffToHex side of the activation lowering: after the
/// fusion patterns have run, the coefficient of the v_mul feeding each v_exp is
/// rewritten to its f32 bit-pattern hex literal (matching Python's getMagic). The
/// trial path skips ConvertCoeffToHex in Python for composite activations so the
/// fusion folds the original double coefficients here, then this re-applies the
/// hex form -- byte-identical to Python fuse-then-hex. Off by default so unit
/// tests and other callers are unaffected; only the production pipeline sets it.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createLogicalPeepholePass(
    std::vector<std::string> enabledPatterns = {}, bool convertExpCoeffToHex = false);

}  // namespace stinkytofu
