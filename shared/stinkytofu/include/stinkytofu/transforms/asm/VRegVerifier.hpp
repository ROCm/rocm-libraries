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
#include "stinkytofu/transforms/asm/VRegAnalysis.hpp"
#include "stinkytofu/transforms/asm/VRegPlacement.hpp"

namespace stinkytofu {

// The check of a placement strategy's result (VRegPlacement.hpp) before anything is placed by it:
// daedalus' verify_placement_proposal and verify_strategy_failure
// (allocation/strategy_contract.py). It is kept apart from the strategies, in a file of its own, so
// that a fault in a strategy's own legality checks cannot hide here: it shares with them only the
// problem (planVRegPlacement's) and the gfx1250 limits of VRegBudget. daedalus' verifier shares
// more with its FMHA strategy: both call AllocationConstraint.validate_assignment.

/// A rule of the contract for a strategy's result, in the order of the checks: first those of
/// verifyVRegPlacement, then the one of verifyVRegStrategyResult for a failure, then those of
/// verifyVRegStrategyFailure.
enum class VRegContractRule : uint8_t {
    /// A start is given for an index beyond the last entry.
    UnknownVReg,
    /// A start differs from the entry's fixed start.
    FixedStart,
    /// A start does not satisfy the entry's congruence.
    Congruence,
    /// The entry's registers reach beyond its endExclusive.
    EndExclusive,
    /// The entry's registers reach beyond the gfx1250 register file: 1024 VGPRs, 106 SGPRs.
    ArchitectureLimit,
    /// The entry's registers reach beyond the budget.
    Budget,
    /// The registers of a VGPR entry with singleSegment cross a 256-register segment boundary.
    Segment,
    /// No start is given for some entries.
    MissingVReg,
    /// The two parts of a conflict edge share a register.
    Conflict,
    /// A pressure peak of the problem is above the high water of its type.
    PressureAboveHighWater,
    /// A strategy reports a failure and also starts or a result. Not a rule of daedalus, whose
    /// strategy returns either a PlacementProposal or a StrategyFailure and has anything else
    /// rejected as neither.
    FailureWithPlacement,
    /// A failure has a category a strategy may not report: only AllocatorStrategyFailed and
    /// AlignmentOrFrameFragmentation.
    FailureCategory,
    /// A failure has no text.
    FailureText,
    /// A failure has no register type, or one other than V and S.
    FailureKind,
    /// A failure names no entry.
    FailureVReg,
    /// A failure names an index beyond the last entry.
    FailureUnknownVReg,
    /// A failure's register type is not its entry's.
    FailureIdentity,
    /// A failure names an entry with a fixed start.
    FailureFixedVReg,
    /// A failure names a blocker or a location. Not a rule of daedalus: its StrategyFailure has no
    /// location, and names a blocker by an assignment, which VRegAllocationFailure cannot carry.
    FailureFields,
    /// An AlignmentOrFrameFragmentation failure names no blocker with a fixed start; as a failure
    /// names no blocker (FailureFields), this rejects every such failure.
    FailureFragmentation,
};

/// The rule's name, such as "fixed_start" or "failure_category".
STINKYTOFU_EXPORT const char* vregContractRuleName(VRegContractRule rule);

/// The first rule of the contract that a strategy's result breaks.
struct VRegContractViolation {
    VRegContractRule rule = VRegContractRule::UnknownVReg;
    /// The entries daedalus' message names, as indices into VRegTable::entries: the one whose start
    /// breaks the rule (also an index beyond the last entry), every entry without a start, the
    /// entries of the conflict edge (left first), or the entry of a failure where its message names
    /// one (FailureUnknownVReg, FailureIdentity). Empty for the other rules.
    std::vector<uint32_t> vregs;
    /// daedalus' message, without the "invalid result from STRATEGY: " that it starts with.
    std::string text;

    bool operator==(const VRegContractViolation&) const = default;
};

/// "RULE (vregs=A,B): TEXT", with "-" for no entries.
STINKYTOFU_EXPORT std::string describeVRegContractViolation(const VRegContractViolation& violation);

/// Checks a placement of the entries of `table`, entry v at `starts[v]`, as daedalus'
/// verify_placement_proposal checks a proposal whose assignments are in entry order. `problem` is
/// planVRegPlacement's for `table`. In this order, the first rule broken decides:
///  1. each start, in index order: an entry exists for its index (UnknownVReg); then for that entry
///     as daedalus' AllocationConstraint.validate_assignment checks a start: it equals the fixed
///     start if the entry has one (FixedStart), satisfies the congruence (Congruence) and leaves
///     start + size <= endExclusive (EndExclusive); then start + size <= 1024 for a VGPR entry, 106
///     for an SGPR entry (ArchitectureLimit), and <= the budget (Budget); then a VGPR entry with
///     singleSegment stays in one 256-register segment (Segment);
///  2. every entry has a start (MissingVReg, naming every entry without one);
///  3. each conflict edge, in the problem's order: its two parts, each at its entry's start plus
///     its offset, share no register (Conflict);
///  4. the problem's VGPR pressure peak is not above the VGPR high water, then the same for SGPRs
///     (PressureAboveHighWater), as daedalus' AllocationResult requires. For planVRegPlacement's
///     problem this cannot fail once step 3 passed: each group that gives a peak gives an edge
///     between every two of its parts of different entries.
/// Returns the violation, and leaves `out` empty. Otherwise sets `out`: the budget and the
/// pressure peaks of the problem, and the high water derived from the starts.
STINKYTOFU_EXPORT std::optional<VRegContractViolation> verifyVRegPlacement(
    const VRegTable& table, const VRegPlacementProblem& problem,
    const std::vector<uint32_t>& starts, VRegPlacementResult& out);

/// Checks a failure that a strategy reports for `table`, as daedalus' verify_strategy_failure
/// checks a StrategyFailure; `problem` is planVRegPlacement's for `table`. In this order, the first
/// rule broken decides: the category (FailureCategory), the text (FailureText), the register type
/// (FailureKind), the entry is named (FailureVReg) and exists (FailureUnknownVReg), its type is the
/// failure's (FailureIdentity), it has no fixed start (FailureFixedVReg), no blocker or location
/// is named (FailureFields), and the category is not AlignmentOrFrameFragmentation
/// (FailureFragmentation). daedalus' other checks are of fields VRegAllocationFailure does not
/// have (the strategy's name, the entry's name, physical holes, constraint reasons). Returns the
/// violation, or nullopt for a failure daedalus would accept.
STINKYTOFU_EXPORT std::optional<VRegContractViolation> verifyVRegStrategyFailure(
    const VRegTable& table, const VRegPlacementProblem& problem,
    const VRegAllocationFailure& failure);

/// Checks what a strategy returns for `table` (VRegPlacement.hpp), as daedalus' plan_allocation
/// checks a strategy's result; `problem` is planVRegPlacement's for `table`. Without
/// `placement.failure`, as verifyVRegPlacement checks `placement.starts`, which sets
/// `placement.result`. With it, first that `placement.starts` is empty and `placement.result`
/// is as a strategy leaves it (FailureWithPlacement), so that no starts that were not checked
/// come back next to a failure; then as verifyVRegStrategyFailure checks the failure. Returns
/// the violation, or nullopt for a result daedalus would accept.
STINKYTOFU_EXPORT std::optional<VRegContractViolation> verifyVRegStrategyResult(
    const VRegTable& table, const VRegPlacementProblem& problem, VRegPlacement& placement);

}  // namespace stinkytofu
