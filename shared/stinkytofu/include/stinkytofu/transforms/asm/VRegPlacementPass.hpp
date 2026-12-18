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
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/ir/asm/VRegTable.hpp"
#include "stinkytofu/transforms/asm/VRegPlacement.hpp"

namespace stinkytofu {
class Function;
class ModulePass;
class Pass;
class StinkyAsmModule;

/// The placement VRegPlacementPass gave the entries of a function's VRegTable. The pass records it
/// as the function's structured metadata kVRegPlacementKey, for the caller of the pipeline.
struct VRegPlacementRecord {
    /// The start of every entry, in entry order.
    std::vector<uint32_t> starts;
    VRegPlacementResult result;
};

inline constexpr const char* kVRegPlacementKey = "VRegPlacement";

/// Why the virtual operands of a function get no physical registers. Exactly one of the two is
/// set.
struct VRegPlacementRefusal {
    /// No placement exists, or the strategy found none: placeVRegs' VRegPlacement::failure.
    std::optional<VRegAllocationFailure> failure;
    /// The table or its settings are wrong, the function does not agree with the table, or
    /// (VRegPlacementError::internal) the strategy broke its contract.
    std::optional<VRegPlacementError> error;
};

/// "VRegPlacementPass: " followed by describeVRegAllocationFailure's text or the error's.
STINKYTOFU_EXPORT std::string describeVRegPlacementRefusal(const VRegPlacementRefusal& refusal);

/// The VRegTable (kVRegTableKey) of `function` when VRegPlacementPass still has to place it;
/// nullptr for a function without one or with a VRegPlacementRecord (kVRegPlacementKey).
STINKYTOFU_EXPORT const VRegTable* unplacedVRegTable(const Function& function);

/// For a function that unplacedVRegTable gives no table: the refusal (an error that is not
/// internal) when an operand of the function is virtual all the same, as no pass gives it a
/// register; nullopt otherwise, and for a function whose table is still to be placed.
STINKYTOFU_EXPORT std::optional<VRegPlacementRefusal> unplacedVirtualOperand(
    const Function& function);

/// For a module whose entry function has a table that unplacedVRegTable gives: the refusal (an
/// error that is not internal) when an operand of another function of the module (a callable
/// function) is virtual, as a VRegTable describes the entry function only and no pass gives that
/// operand a register; nullopt otherwise, and for a module whose entry function has no such table.
STINKYTOFU_EXPORT std::optional<VRegPlacementRefusal> virtualOperandOutsideEntry(
    const StinkyAsmModule& module);

/// Places the entries of `table`, the VRegTable of `function`, as VRegPlacementPass does before it
/// changes anything; the function is not changed. For a caller that wants a refusal before the
/// pipeline runs: the pass can only stop the process. In this order, the first step that fails
/// decides:
///  1. when the table lists blocks, the function's instructions and labels agree with them
///     (firstVRegControlFlowMismatch): the points cover the instructions, each block starts at
///     its label, and each branch goes to a listed successor; they agree only while the function
///     is as the producer built it;
///  2. when the table lists blocks, the function's virtual registers agree with the table's
///     points (firstVRegOperandMismatch): each is a range of one entry, and each virtual operand
///     starts in an operand span of its instruction's point;
///  3. placeVRegs, which refuses a table without blocks;
///  4. no physical V or S operand of the function overlaps the registers step 3 gives an entry
///     without a fixed start (one in `out.order`), unless the operand lies wholly in the
///     registers of one entry of its type with a fixed start: the producer declared that register
///     and has to name the entry in the points of the instructions that use it (not checked). A
///     physical register the function names where an entry could be placed on it has to be
///     declared as an entry with a fixed start; one in no entry's registers is accepted.
/// Returns the refusal, steps 1, 2 and 4 as errors that are not internal, and leaves `out` empty.
/// Otherwise sets `out` as placeVRegs does: `out.starts`, `out.result` and `out.order`.
STINKYTOFU_EXPORT std::optional<VRegPlacementRefusal> placeFunctionVRegs(const Function& function,
                                                                         const VRegTable& table,
                                                                         VRegPlacement& out);

/// The register allocation of a producer that leaves register placement to StinkyTofu: replaces
/// the virtual register operands of a function that carries a VRegTable (VRegTable.hpp) by the
/// physical registers placeFunctionVRegs places its entries at, and records that placement as a
/// VRegPlacementRecord. A function without the table is left unchanged, even when an operand is
/// virtual: the full gfx1250 pipeline runs the pass for every producer, so a forgotten table is
/// reported only by a caller that checks for it (unplacedVirtualOperand). A function that carries
/// a record already is left unchanged too; it is refused when an operand is virtual all the same
/// (unplacedVirtualOperand). A refusal stops the process (report_fatal_error, with
/// describeVRegPlacementRefusal's text) and leaves the function unchanged; a caller that has to
/// continue calls unplacedVirtualOperand or placeFunctionVRegs first. After the pass no operand
/// of a function with a table is virtual. The pass sees one function: a virtual operand in a
/// callable function of the module is refused by createVRegOutsideEntryCheck.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createVRegPlacementPass();

/// Runs `placement`, the module pass that runs VRegPlacementPass on the entry function, under its
/// name, after refusing a module for which virtualOperandOutsideEntry gives a refusal. A refusal
/// stops the process (report_fatal_error, with describeVRegPlacementRefusal's text) before
/// anything changes.
std::unique_ptr<ModulePass> createVRegOutsideEntryCheck(std::unique_ptr<ModulePass> placement);

}  // namespace stinkytofu
