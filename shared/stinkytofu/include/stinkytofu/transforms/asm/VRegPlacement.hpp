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

namespace stinkytofu {

// Placement of the entries of a VRegTable (VRegTable.hpp). The analyses of VRegAnalysis.hpp say
// what holds for any placement; here an entry gets a start. planVRegPlacement does what daedalus'
// plan_allocation does before it hands the problem to a placement strategy, in the same order, so
// that the same check fails first. A strategy then chooses the starts; placeVRegs runs both.

/// The place of an entry: registers [start, start + size) of its type.
struct VRegAssignment {
    /// Index into VRegTable::entries.
    uint32_t vreg = 0;
    uint32_t start = 0;

    bool operator==(const VRegAssignment&) const = default;
};

/// Where a failure was found: an analyzed instruction, or a block boundary.
struct VRegFailureLocation {
    /// As VRegGroup::position: the instruction's ordinal, or the boundary's position.
    uint32_t position = 0;
    uint32_t block = 0;
    /// The instruction's index among its block's analyzed instructions; nullopt for a boundary.
    std::optional<uint32_t> index;

    bool operator==(const VRegFailureLocation&) const = default;
};

/// Why no placement exists, as planVRegPlacement finds it before trying one, or why a strategy
/// found none. A field is set where daedalus' AllocationFailure sets its counterpart.
struct VRegAllocationFailure {
    VRegAllocationFailureCategory category = VRegAllocationFailureCategory::UnsupportedDefUse;
    /// The type of the failing entry or of the pressure peak.
    std::optional<RegType> type;
    /// The failing entry, an index into VRegTable::entries. Not set for a failure of the liveness,
    /// of combining constraints or of the pressure.
    std::optional<uint32_t> vreg;
    /// PinnedConflict only: of the entries with a fixed start placed before `vreg` that it overlaps
    /// where an edge forbids it, the one with the lowest index.
    std::optional<uint32_t> blocker;
    /// For a read of a register that is not definitely defined, the instruction; for the pressure,
    /// the first group that reaches the peak.
    std::optional<VRegFailureLocation> location;
    /// The check that fails, with the values involved.
    std::string text;
};

/// "allocation failure CATEGORY (kind=K, vreg=ID, blocker=ID, location=POSITION/BLOCK/INDEX):
/// TEXT", with daedalus' name of the category, 'v' or 's' for the type, and "-" for a field that
/// is not set (also for the INDEX of a block boundary).
STINKYTOFU_EXPORT std::string describeVRegAllocationFailure(const VRegAllocationFailure& failure);

/// What a placement strategy places. The entries are the table's.
struct VRegPlacementProblem {
    VRegBudget budget;
    /// VRegTable::strategy: the strategy the table names, empty for the default.
    std::string strategy;
    /// VRegConstraints::merged: the constraint on the start of each entry.
    std::vector<VRegConstraint> constraints;
    /// VRegConflicts::edges: the parts of entries that may not share a register.
    std::vector<VRegConflictEdge> conflicts;
    /// The pressure peaks (VRegPressurePeak::width) of V and of S registers.
    uint64_t vgprPressure = 0;
    uint64_t sgprPressure = 0;
    /// Every entry with a fixed start (in VRegConstraints::merged), at that start, in entry order.
    std::vector<VRegAssignment> fixed;
};

/// What planVRegPlacement derives from a table: the problem, or why no placement exists.
struct VRegPlacementPlan {
    std::optional<VRegAllocationFailure> failure;
    /// Empty when `failure` is set.
    VRegPlacementProblem problem;
};

/// Plans the placement of the entries of `table` up to the point where a strategy has to choose
/// starts. In this order, the first step that fails decides:
///  1. the settings: VRegTable::mode is "auto" or "manual", the budget resolves
///     (resolveVRegBudget), and VRegTable::strategy is empty (daedalus' default), one of daedalus'
///     two strategy names, or "fmha-automatic-candidate" (which daedalus takes only as an object);
///  2. in "manual" mode, every entry has a fixed start of its own (VRegEntry::constraint);
///  3. the analyses: some operand span of an analyzed point (of any block) names each entry, then
///     buildVRegControlFlow, analyzeVRegLiveness, analyzeVRegConstraints and analyzeVRegConflicts;
///  4. each entry with a fixed start, in entry order: its registers end within the budget, a VGPR
///     entry with singleSegment stays in one 256-register segment, and no conflict edge has a part
///     of it overlap a part of an entry placed before it in this step;
///  5. each other entry, the widest first and entries of one size in entry order: some start
///     in [0, end - size], where end is the budget or endExclusive when that is smaller, satisfies
///     its congruence and, for a VGPR entry with singleSegment, stays in one segment;
///  6. the pressure (checkVRegPressure).
/// Returns what is wrong instead, and leaves `out` empty, in steps 1 and 2 (where daedalus raises
/// an exception) and for a table that the control flow or the conflicts cannot be built from (one
/// daedalus cannot express). Otherwise sets `out.failure` at the first failing check, or
/// `out.problem`. An entry that no operand names, a span outside its entry, a malformed constraint
/// and a read of a register that is not definitely defined fail as UnsupportedDefUse; constraints
/// that cannot be combined fail as EndExclusiveUnsatisfied when an end is not met (or the entry's
/// name contains "end_exclusive", as daedalus decides by its message), else as
/// AlignmentOrFrameFragmentation.
STINKYTOFU_EXPORT std::optional<std::string> planVRegPlacement(const VRegTable& table,
                                                               VRegPlacementPlan& out);

/// An entry a strategy places itself, and the starts it tries for it: [domainStart, domainEnd -
/// size], none when domainStart + size > domainEnd.
struct VRegCandidateDomain {
    /// Index into VRegTable::entries.
    uint32_t vreg = 0;
    uint32_t domainStart = 0;
    /// The smallest of the budget's bound and endExclusive.
    uint32_t domainEnd = 0;

    bool operator==(const VRegCandidateDomain&) const = default;
};

/// What a placement gives besides its starts once verifyVRegPlacement (VRegVerifier.hpp) accepted
/// it: the fields of daedalus' AllocationResult other than the assignments, the architecture
/// (always gfx1250 here), and the requirements and KernelIR that plan_allocation attaches.
struct VRegPlacementResult {
    VRegBudget budget;
    /// One past the highest register of each type that an entry occupies; 0 for a type without
    /// entries.
    uint32_t vgprHighWater = 0;
    uint32_t sgprHighWater = 0;
    /// vgprHighWater rounded up to a multiple of 16, gfx1250's VGPR allocation granule.
    uint32_t vgprResourceCount = 0;
    /// The pressure peaks of the problem (VRegPlacementProblem::vgprPressure and sgprPressure).
    uint64_t vgprPressure = 0;
    uint64_t sgprPressure = 0;

    bool operator==(const VRegPlacementResult&) const = default;
};

/// What a placement strategy returns: the start of every entry, or why it found none.
struct VRegPlacement {
    std::optional<VRegAllocationFailure> failure;
    /// The start of every entry, in entry order; empty when `failure` is set (a strategy that
    /// leaves an entry without a start leaves it empty too).
    std::vector<uint32_t> starts;
    /// The entries without a fixed start, in the order the strategy places them, with the starts
    /// it tries; complete also when the strategy fails, empty when it did not run.
    std::vector<VRegCandidateDomain> order;
    /// Set by placeVRegs together with `starts`; a strategy leaves it empty.
    VRegPlacementResult result;
};

/// daedalus' FMHA strategy "fmha-automatic-candidate" (FmhaAutomaticCandidateStrategy of the FMHA
/// generator, generators/attn/fmha_placement.py). `problem` must be planVRegPlacement's for
/// `table`. The entries with a fixed start keep it (VRegPlacementProblem::fixed) and are placed
/// first. The others are placed one by one in this order: SGPR entries before VGPR entries, then
/// the constrained ones (alignment above 1, or an endExclusive) first, then the most conflict
/// edges first (an edge counts once for each of its two entries, so two entries that share
/// several edges count each of them), then the widest first, then by index. Each takes the lowest
/// start from domainStart to domainEnd - size that satisfies its congruence, for a VGPR entry with
/// singleSegment stays in one 256-register segment, and has no conflict edge with a part of it
/// overlap the part of an entry already placed. domainEnd is the smallest of the budget's bound
/// and endExclusive; domainStart is endExclusive - 256 when endExclusive is a positive multiple of
/// 256 (for SGPR entries too, as daedalus has it), so that the entry stays in the 256 registers
/// below that end, and 0 otherwise. The first entry without such a start fails as
/// AllocatorStrategyFailed; the entries after it are not tried. `out.starts` is set only when every
/// entry has a start, so that the check reports an entry the order missed (MissingVReg) instead of
/// taking a start for it.
STINKYTOFU_EXPORT void placeFmhaAutomaticCandidate(const VRegTable& table,
                                                   const VRegPlacementProblem& problem,
                                                   VRegPlacement& out);

/// What placeVRegs returns instead of a placement or a failure to place.
struct VRegPlacementError {
    /// False when the table or its settings are wrong. True when the check rejected the
    /// strategy's result: a bug in the strategy, which is StinkyTofu's and not the table's, as
    /// daedalus raises InvalidStrategyResult for it and not AllocationError.
    bool internal = false;
    std::string text;

    bool operator==(const VRegPlacementError&) const = default;
};

/// Places the entries of `table`: planVRegPlacement, then the strategy VRegTable::strategy names,
/// then the check of the strategy's result that daedalus' plan_allocation makes
/// (verifyVRegStrategyResult, VRegVerifier.hpp). Only "fmha-automatic-candidate"
/// (placeFmhaAutomaticCandidate) is built in. daedalus' own two strategies,
/// "widest-first-first-fit" (which an empty name selects, as daedalus' default) and
/// "constraint-degree-first-first-fit", place only the entries without a fixed start (in
/// VRegConstraints::merged) and keep the fixed starts; so when every entry has a fixed start, as in
/// "manual" mode, either name, and an empty one, gives the fixed starts
/// (VRegPlacementProblem::fixed), checked like a strategy's result, and an empty `out.order`.
/// Returns what is wrong instead, not internal, and leaves `out` empty, where planVRegPlacement
/// does, and when the table names one of daedalus' two strategies, or none, and some entry has no
/// fixed start: that strategy is not built in. That error comes only after planVRegPlacement found
/// no failure, as daedalus would run such a strategy only then. Returns an internal error, and
/// leaves `out` empty, when the check rejects the strategy's result: "internal error: placement
/// strategy 'NAME' returned an invalid result: " followed by describeVRegContractViolation's text.
/// Otherwise sets `out.failure` to planVRegPlacement's failure or the strategy's, or sets
/// `out.starts` and `out.result`.
STINKYTOFU_EXPORT std::optional<VRegPlacementError> placeVRegs(const VRegTable& table,
                                                               VRegPlacement& out);

}  // namespace stinkytofu
