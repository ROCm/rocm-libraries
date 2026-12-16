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

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/ir/asm/VRegTable.hpp"

namespace stinkytofu {
class Function;

// What a register allocator derives from a VRegTable (VRegTable.hpp) before it places anything.
// Everything here is computed from the table alone; the function is only read to check that
// the table still describes it.

/// One analyzed instruction of the table.
struct VRegInstruction {
    /// Index of the producer's block and the position among that block's analyzed instructions.
    uint32_t block = 0;
    uint32_t index = 0;
    /// Index into VRegTable::points.
    uint32_t point = 0;
};

struct VRegBlockFlow {
    /// The blocks control may enter next, as the producer listed them.
    std::vector<uint32_t> successors;
    /// Control can reach the block from block 0.
    bool reachable = false;
    /// The block's analyzed instructions are instructions [first, first + count) of
    /// VRegControlFlow::instructions.
    uint32_t first = 0;
    uint32_t count = 0;
};

/// The producer's blocks with their analyzed instructions. An instruction's ordinal, by which
/// VRegInFlight::ranges name it, is its index in `instructions`; unreachable blocks are counted.
struct VRegControlFlow {
    std::vector<VRegBlockFlow> blocks;
    std::vector<VRegInstruction> instructions;
};

/// Builds the control flow of `table`. Returns what is wrong with the table instead when it
/// lists no blocks, a point or a successor names a block that does not exist, or the points are
/// not in block order.
STINKYTOFU_EXPORT std::optional<std::string> buildVRegControlFlow(const VRegTable& table,
                                                                  VRegControlFlow& out);

/// Checks the table's blocks against the instructions of `function`, which must still be the
/// ones the producer built, in its order: the points cover them, and every branch goes to the
/// label of a block that the table lists as a successor of the branch's block. Returns the
/// first disagreement, or nullopt. Fall-through successors and blocks that end the program are
/// not checked.
STINKYTOFU_EXPORT std::optional<std::string> firstVRegControlFlowMismatch(
    const Function& function, const VRegTable& table);

}  // namespace stinkytofu
