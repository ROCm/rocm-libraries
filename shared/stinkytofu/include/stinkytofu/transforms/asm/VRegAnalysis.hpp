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

#include <cstddef>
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
/// lists no blocks, a point or a successor names a block that does not exist, the points are not
/// in block order, or an analyzed point covers no instruction.
STINKYTOFU_EXPORT std::optional<std::string> buildVRegControlFlow(const VRegTable& table,
                                                                  VRegControlFlow& out);

/// Checks the table's blocks against the instructions of `function`, which must still be the
/// ones the producer built, in its order: the points cover them; the label of a block stands
/// between the block's first instruction and the instruction before it, and nowhere else, so the
/// block of the instructions changes only where such a label stands (block 0 may start without
/// its label; the label of a block whose points cover no instruction may be missing, or stands
/// between the instructions of the blocks before and after it); and every branch goes to the
/// label of a block that the table lists as a successor of the branch's block. Labels that are
/// not the label of a block are not checked. Returns the first disagreement, or nullopt.
/// Fall-through successors and blocks that end the program are not checked.
STINKYTOFU_EXPORT std::optional<std::string> firstVRegControlFlowMismatch(const Function& function,
                                                                          const VRegTable& table);

/// Checks the virtual registers of `function`, whose instructions must still be the ones the
/// producer built, in its order, against the table's points. The points cover the instructions;
/// every virtual register is a range of one entry (VRegTable::find); and the operands of an
/// instruction (its destinations and its sources) are not virtual when its point is not
/// analyzed, and otherwise each virtual one starts in one of the point's operand spans. Returns
/// the first disagreement, or nullopt. Not checked against the points: the registers of an
/// operand after its first, which may reach past that span within the entry (the form a producer
/// prints can name more registers than the instruction accesses, as a packed raw-word form that
/// reads one SGPR printed with the pair that starts there).
STINKYTOFU_EXPORT std::optional<std::string> firstVRegOperandMismatch(const Function& function,
                                                                      const VRegTable& table);

/// Registers [lo, hi) of the entry with index `vreg` of VRegTable::entries.
struct VRegInterval {
    uint32_t vreg = 0;
    uint32_t lo = 0;
    uint32_t hi = 0;

    bool operator==(const VRegInterval&) const = default;
};

/// A set of registers of a table's entries, held in one canonical form: the intervals are not
/// empty, they are ordered by entry and then by `lo`, and two intervals of one entry neither
/// overlap nor touch. Each interval is therefore a maximal run of registers of the set, and two
/// sets are equal exactly when their intervals are. unite, intersect and subtract return a new
/// set and take time linear in the number of intervals of the two sets.
class STINKYTOFU_EXPORT VRegRangeSet {
   public:
    VRegRangeSet() = default;
    /// The registers the spans name; the spans may come in any order and may overlap.
    explicit VRegRangeSet(const std::vector<VRegSpan>& spans);

    /// The registers in this set or in `other`.
    VRegRangeSet unite(const VRegRangeSet& other) const;
    /// The registers in both this set and `other`.
    VRegRangeSet intersect(const VRegRangeSet& other) const;
    /// The registers in this set that are not in `other`.
    VRegRangeSet subtract(const VRegRangeSet& other) const;

    bool empty() const {
        return intervals_.empty();
    }
    /// The number of registers in the set.
    uint64_t width() const;
    const std::vector<VRegInterval>& intervals() const {
        return intervals_;
    }
    std::vector<VRegInterval>::const_iterator begin() const {
        return intervals_.begin();
    }
    std::vector<VRegInterval>::const_iterator end() const {
        return intervals_.end();
    }

    bool operator==(const VRegRangeSet&) const = default;

   private:
    std::vector<VRegInterval> intervals_;
};

// Liveness. A register is live at a point of the function when some path from that point reads
// it before writing it, and definitely defined there when every path from the entry (block 0)
// to the point writes it or it is preloaded (VRegConstraint::preloaded). An instruction reads
// the spans of its point's uses that read and writes those that write; its reads happen before
// its writes. Only blocks control can reach from block 0 are analyzed.

/// The registers live and definitely defined where one block starts and ends. All four sets are
/// empty for a block that control cannot reach.
struct VRegBlockLiveness {
    VRegRangeSet liveIn;
    VRegRangeSet liveOut;
    VRegRangeSet definedIn;
    VRegRangeSet definedOut;
};

/// The registers live and definitely defined just before and just after one analyzed instruction
/// of a reachable block, and the registers it occupies while it executes.
struct VRegInstructionLiveness {
    /// Index into VRegControlFlow::instructions.
    uint32_t ordinal = 0;
    VRegRangeSet liveBefore;
    VRegRangeSet liveAfter;
    VRegRangeSet definedBefore;
    VRegRangeSet definedAfter;
    /// The spans of the VRegInFlight entries with a range that contains the ordinal. They are
    /// part of liveDuring only.
    VRegRangeSet inFlight;
    /// liveBefore, liveAfter, the operand spans of the point and inFlight: the registers that
    /// must keep their own places while the instruction executes.
    VRegRangeSet liveDuring;
};

/// Two operand spans of one analyzed instruction that belong to different entries and so may
/// not share registers. `left` orders before `right` by (vreg, offset, count).
struct VRegCoexistence {
    /// As in VRegInstruction, and the instruction's ordinal.
    uint32_t block = 0;
    uint32_t index = 0;
    uint32_t ordinal = 0;
    VRegSpan left;
    VRegSpan right;

    bool operator==(const VRegCoexistence&) const = default;
};

/// What analyzeVRegLiveness derives from a table.
struct VRegLiveness {
    /// One per block of the table.
    std::vector<VRegBlockLiveness> blocks;
    /// The analyzed instructions of reachable blocks, in ordinal order.
    std::vector<VRegInstructionLiveness> instructions;
    /// For each analyzed instruction of a reachable block, every pair of distinct operand spans
    /// (as written; equal spans count once) of different entries; ordered by block, index,
    /// ordinal, left and then right, each span compared by (vreg, offset, count).
    std::vector<VRegCoexistence> coexistence;
};

/// Why analyzeVRegLiveness found no liveness.
struct VRegLivenessError {
    std::string text;
    /// The ordinal of the instruction that reads registers not definitely defined before it;
    /// nullopt when a span is not inside its entry.
    std::optional<uint32_t> ordinal;
};

/// Analyzes the liveness of the registers of `table`; `flow` must be buildVRegControlFlow's
/// result for it. Returns what is wrong instead, and leaves `out` empty, when a span of a point
/// (a use or an operand span) or of an in-flight entry is not inside its entry, or when an
/// analyzed instruction of a reachable block reads a register that is not definitely defined
/// before it (the first such instruction in ordinal order is reported, with the registers it
/// misses). Ordinals of an in-flight range beyond the last instruction name no instruction.
STINKYTOFU_EXPORT std::optional<VRegLivenessError> analyzeVRegLiveness(const VRegTable& table,
                                                                       const VRegControlFlow& flow,
                                                                       VRegLiveness& out);

// Placement constraints. A VRegConstraint is a condition on the start of a whole entry; its
// congruence is start % alignment == residue.

/// Why placement constraints cannot be combined or do not fit their entry.
enum class VRegConstraintErrorKind : uint8_t {
    /// A constraint has alignment 0 or a residue not below its alignment, an entry has no
    /// registers, or a span is not inside its entry.
    Malformed,
    /// Two different fixed starts.
    ConflictingFixedStarts,
    /// No start satisfies both congruences.
    IncompatibleCongruences,
    /// The alignment of the combined congruence, the least common multiple of the two, does not
    /// fit in 32 bits.
    AlignmentOverflow,
    /// The fixed start does not satisfy the congruence.
    FixedStartOffCongruence,
    /// The fixed start is not below endExclusive.
    FixedStartNotBelowEnd,
    /// The entry's registers from its fixed start reach beyond endExclusive.
    FixedRangeExceedsEnd,
};

/// Why two constraints cannot be combined.
struct VRegConstraintError {
    VRegConstraintErrorKind kind = VRegConstraintErrorKind::Malformed;
    /// The check that fails, with the values involved.
    std::string text;
};

/// Combines `left` and `right`, two constraints on one start, into `out`: the fixed start of
/// either, the congruence that holds exactly when both congruences hold, the smaller
/// endExclusive (the one present when only one is), and preloaded, singleSegment and
/// nonspillable when either has them. Returns why not instead, and leaves `out` unchanged, at the
/// first of these checks that fails: neither input is malformed, the fixed starts do not differ,
/// some start satisfies both congruences, the fixed start satisfies the combined congruence and
/// is below endExclusive (only its first register is checked), and the combined alignment fits
/// in 32 bits. `out` may be `left` or `right`.
STINKYTOFU_EXPORT std::optional<VRegConstraintError> mergeVRegConstraints(
    const VRegConstraint& left, const VRegConstraint& right, VRegConstraint& out);

/// The effective placement constraints of a table's entries, one per entry in entry order.
struct VRegConstraints {
    /// Each entry's own constraint combined with the alignments the widths of its operands
    /// require (see analyzeVRegConstraints).
    std::vector<VRegConstraint> authoredAndWidth;
    /// authoredAndWidth combined with VRegTable::requirements: what a placement must satisfy.
    std::vector<VRegConstraint> merged;
};

/// The entry whose constraint analyzeVRegConstraints found to fail first, and why.
struct VRegConstraintFailure {
    /// Index into VRegTable::entries; for a span that names no entry, the span's `vreg`.
    uint32_t vreg = 0;
    VRegConstraintErrorKind kind = VRegConstraintErrorKind::Malformed;
    /// Names the entry, and the operand or requirement whose constraint could not be combined
    /// with the entry's.
    std::string text;
};

/// Computes the effective constraint of every entry of `table`. Each entry starts from its
/// VRegEntry::constraint; mergeVRegConstraints then combines into the constraint of the entry a
/// span names, in this order:
///  1. for every operand span of every analyzed point, in point and operand order (points of
///     blocks control cannot reach and repeated spans included): a span of 2 or more registers at
///     offset k requires (start + k) % 2 == 0, and a span of 3 or more registers of an entry of
///     type S requires (start + k) % 4 == 0 instead. authoredAndWidth is the result of this step.
///  2. the constraint of every VRegTable::requirements entry, in order, unchanged whatever the
///     offset and count of its span.
/// Finally, each entry with a fixed start f must satisfy its merged congruence with f and have
/// f + size <= endExclusive. The control flow is not used. Returns the first failure instead,
/// and leaves `out` empty: a malformed entry (in entry order) or operand span (in point order),
/// else the first operand or requirement in the order above whose constraint cannot be combined
/// (or whose span is not inside its entry), else the first entry in entry order that fails the
/// final check.
STINKYTOFU_EXPORT std::optional<VRegConstraintFailure> analyzeVRegConstraints(
    const VRegTable& table, VRegConstraints& out);

// Conflicts. A group is a set of registers that hold values at one time, so that no two of its
// parts of different entries may share a physical register. The groups are the liveDuring set
// of every analyzed instruction of a reachable block and the liveIn and liveOut sets of every
// block. A set's intervals are its parts, so the registers of two operands that touch, such as
// [0, 1) and [1, 2) of one entry, are one part [0, 2).

/// Which set of the liveness a group is.
enum class VRegGroupSource : uint8_t {
    /// VRegInstructionLiveness::liveDuring of an instruction.
    LiveDuring,
    /// VRegBlockLiveness::liveIn of a block.
    LiveIn,
    /// VRegBlockLiveness::liveOut of a block.
    LiveOut,
};

/// "instruction live_during", "block live_in" or "block live_out".
STINKYTOFU_EXPORT const char* vregGroupSourceName(VRegGroupSource source);

/// One group, and where it is.
struct VRegGroup {
    VRegGroupSource source = VRegGroupSource::LiveDuring;
    /// The instruction's ordinal; for a block boundary, the number of analyzed instructions
    /// (unreachable blocks included) plus 2 * block, plus 1 for liveOut. No two groups share one.
    uint32_t position = 0;
    uint32_t block = 0;
    /// The instruction's index among its block's analyzed instructions; nullopt for a boundary.
    std::optional<uint32_t> index;
    /// For a liveDuring group, the instruction's row in VRegLiveness::instructions.
    uint32_t row = 0;
};

/// The set `group` is in `liveness`, the VRegLiveness the groups were built from.
STINKYTOFU_EXPORT const VRegRangeSet& vregGroupRegisters(const VRegLiveness& liveness,
                                                         const VRegGroup& group);

/// The most registers of one type that a group holds.
struct VRegPressurePeak {
    uint64_t width = 0;
    /// Index into VRegConflicts::groups of the first group that holds `width` registers of the
    /// type; nullopt when no group holds any.
    std::optional<uint32_t> group;
    /// That group's parts of entries of the type, in the group's order.
    std::vector<VRegSpan> activeSpans;
};

/// Two parts of different entries of one type that may not share a register. `left` orders
/// before `right` by (vreg, offset, count).
struct VRegConflictEdge {
    VRegSpan left;
    VRegSpan right;

    bool operator==(const VRegConflictEdge&) const = default;
};

/// What analyzeVRegConflicts derives from the liveness.
struct VRegConflicts {
    /// The liveDuring groups in ordinal order, then the liveIn and liveOut groups of each block
    /// in block order (those of blocks control cannot reach are empty).
    std::vector<VRegGroup> groups;
    VRegPressurePeak vgprPressure;
    VRegPressurePeak sgprPressure;
    /// Every pair of parts of different entries of one type that are in one group, and every
    /// VRegLiveness::coexistence pair of spans (as written) of one type; no pair twice, ordered by
    /// left and then right.
    std::vector<VRegConflictEdge> edges;
    /// The number of edges the groups give without the coexistence pairs.
    size_t edgesFromGroups = 0;
    /// Per entry: the number of edges it is part of, and the number of other entries it shares
    /// an edge with.
    std::vector<uint32_t> edgeDegree;
    std::vector<uint32_t> neighbourCount;
};

/// Builds the groups of `liveness`, the pressure peak of each register type with the first group
/// that reaches it, and the conflict edges with the degree of each entry; `flow` and `liveness`
/// must be buildVRegControlFlow's and analyzeVRegLiveness' results for `table`. Returns what is
/// wrong instead, and leaves `out` empty, when an entry is neither a V nor an S register.
STINKYTOFU_EXPORT std::optional<std::string> analyzeVRegConflicts(const VRegTable& table,
                                                                  const VRegControlFlow& flow,
                                                                  const VRegLiveness& liveness,
                                                                  VRegConflicts& out);

/// Exclusive bounds on the registers of each type a placement may use. The defaults are the
/// limits of gfx1250: v0-v1023 and s0-s105 (VCC is s106-s107).
struct VRegBudget {
    uint32_t vgpr = 1024;
    uint32_t sgpr = 106;

    bool operator==(const VRegBudget&) const = default;
};

/// The budget `table` configures (VRegTable::vgprBudget and sgprBudget), resolved as daedalus
/// resolves its compilation budget: a table in "manual" mode that sets neither bound has the
/// gfx1250 limits. Returns what is wrong instead when a table in "auto" mode sets neither, a
/// table sets only one, or a bound is above the gfx1250 limit.
STINKYTOFU_EXPORT std::optional<std::string> resolveVRegBudget(const VRegTable& table,
                                                               VRegBudget& out);

/// Why no placement exists, as found before trying one, or why a placement strategy found none;
/// daedalus' AllocationFailureCategory.
enum class VRegAllocationFailureCategory : uint8_t {
    /// A group holds more registers of one type than the budget allows.
    PressureLowerBoundExceedsBudget,
    /// Two entries with fixed starts share a register where they may not.
    PinnedConflict,
    /// No start satisfies an entry's congruence and, for VGPRs, its segment rule; or the
    /// constraints on a start cannot be combined.
    AlignmentOrFrameFragmentation,
    /// An entry does not fit below its end: endExclusive, the budget or the register file.
    EndExclusiveUnsatisfied,
    /// A placement strategy found no start for an entry among those it tries. This is not a
    /// proof that no placement exists.
    AllocatorStrategyFailed,
    /// The table's register effects are not usable: an entry no operand names, a span outside its
    /// entry, or a read of a register that is not definitely defined.
    UnsupportedDefUse,
};

/// daedalus' name of `category`, such as "pinned_conflict".
STINKYTOFU_EXPORT const char* vregAllocationFailureCategoryName(
    VRegAllocationFailureCategory category);

/// A register type whose pressure peak exceeds the budget.
struct VRegPressureFailure {
    VRegAllocationFailureCategory category =
        VRegAllocationFailureCategory::PressureLowerBoundExceedsBudget;
    RegType type = RegType::V;
    /// The peak and the budget's bound.
    uint64_t width = 0;
    uint32_t limit = 0;
    /// Index into VRegConflicts::groups of the first group that holds `width` registers.
    uint32_t group = 0;
    std::vector<VRegSpan> activeSpans;
    /// The bound, the group's place and source, and the parts it holds.
    std::string text;
};

/// Checks the pressure peaks of `conflicts`, analyzeVRegConflicts' result for `table`, against
/// `budget` (the compilation budget, such as resolveVRegBudget's): VGPRs first, then SGPRs.
/// Returns the first type whose peak is above its bound, with the first group that reaches the
/// peak, not the first group above the bound.
STINKYTOFU_EXPORT std::optional<VRegPressureFailure> checkVRegPressure(
    const VRegTable& table, const VRegConflicts& conflicts, const VRegBudget& budget);

}  // namespace stinkytofu
