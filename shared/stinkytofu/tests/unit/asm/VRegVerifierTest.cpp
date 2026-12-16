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
#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "stinkytofu/ir/asm/VRegTable.hpp"
#include "stinkytofu/transforms/asm/VRegAnalysis.hpp"
#include "stinkytofu/transforms/asm/VRegPlacement.hpp"
#include "stinkytofu/transforms/asm/VRegVerifier.hpp"
#include "transforms/asm/VRegStrategyRun.hpp"

using namespace stinkytofu;

namespace {

// Most tests hand the verifier a problem built here directly, so that each states exactly the
// constraints, conflict edges, budget and pressure it is about. Each wrong placement breaks only
// the rule under test, unless the test is about the order of two rules; then it breaks exactly
// those two, and the test pins which one is reported. A rule's boundary is tested from both sides.
// The tests through placeVRegs state every analyzed point's uses (normalized: one use per part)
// and its operand spans (as written) as different lists, so that a test fails if the two are mixed
// up.

using Category = VRegAllocationFailureCategory;
using Rule = VRegContractRule;

VRegConstraint fixedAt(uint32_t start) {
    VRegConstraint constraint;
    constraint.fixedStart = start;
    return constraint;
}

VRegConstraint endingAt(uint32_t endExclusive) {
    VRegConstraint constraint;
    constraint.endExclusive = endExclusive;
    return constraint;
}

VRegConstraint congruent(uint32_t alignment, uint32_t residue) {
    VRegConstraint constraint;
    constraint.alignment = alignment;
    constraint.residue = residue;
    return constraint;
}

VRegConstraint singleSegment() {
    VRegConstraint constraint;
    constraint.singleSegment = true;
    return constraint;
}

/// A table of entries and a problem for it, as planVRegPlacement would build one; a test may
/// change the problem's budget and pressure beyond what planVRegPlacement builds.
struct VerifierInput {
    VRegTable table;
    VRegPlacementProblem problem;

    explicit VerifierInput(uint32_t vgprBudget = 1024, uint32_t sgprBudget = 106) {
        problem.budget = VRegBudget{vgprBudget, sgprBudget};
        problem.strategy = "fmha-automatic-candidate";
    }

    /// Adds an entry with `constraint` as its merged constraint; returns its index.
    uint32_t add(RegType type, uint32_t size, const std::string& name,
                 VRegConstraint constraint = {}) {
        const auto vreg = static_cast<uint32_t>(table.entries.size());
        uint32_t base = 0;
        for (const VRegEntry& other : table.entries)
            if (other.type == type) base = other.base + other.size;
        table.entries.push_back(VRegEntry{type, base, size, name, constraint});
        problem.constraints.push_back(constraint);
        if (constraint.fixedStart)
            problem.fixed.push_back(VRegAssignment{vreg, *constraint.fixedStart});
        return vreg;
    }

    /// Adds the edge between two parts; `left` must order before `right`.
    void conflict(VRegSpan left, VRegSpan right) {
        problem.conflicts.push_back(VRegConflictEdge{left, right});
    }

    void conflictWhole(uint32_t a, uint32_t b) {
        conflict({a, 0, table.entries[a].size}, {b, 0, table.entries[b].size});
    }

    std::optional<VRegContractViolation> verify(const std::vector<uint32_t>& starts) const {
        VRegPlacementResult result;
        return verifyVRegPlacement(table, problem, starts, result);
    }

    /// The result for `starts`, which the verifier must accept.
    VRegPlacementResult accepted(const std::vector<uint32_t>& starts) const {
        VRegPlacementResult result;
        const auto violation = verifyVRegPlacement(table, problem, starts, result);
        EXPECT_FALSE(violation.has_value())
            << (violation ? describeVRegContractViolation(*violation) : "");
        return result;
    }

    std::optional<VRegContractViolation> verifyFailure(const VRegAllocationFailure& failure) const {
        return verifyVRegStrategyFailure(table, problem, failure);
    }
};

/// Expects `violation` to be of `rule`, to name `vregs` and to have `text`.
void expectViolation(const std::optional<VRegContractViolation>& violation, Rule rule,
                     const std::vector<uint32_t>& vregs, const std::string& text) {
    ASSERT_TRUE(violation.has_value()) << "accepted; expected " << vregContractRuleName(rule);
    EXPECT_EQ(violation->rule, rule) << describeVRegContractViolation(*violation);
    EXPECT_EQ(violation->vregs, vregs) << describeVRegContractViolation(*violation);
    EXPECT_EQ(violation->text, text);
}

/// Expects `violation` to be of `rule`, naming `vregs`; for the order tests, where the text of
/// the reported rule is tested elsewhere.
void expectRule(const std::optional<VRegContractViolation>& violation, Rule rule,
                const std::vector<uint32_t>& vregs) {
    ASSERT_TRUE(violation.has_value()) << "accepted; expected " << vregContractRuleName(rule);
    EXPECT_EQ(violation->rule, rule) << describeVRegContractViolation(*violation);
    EXPECT_EQ(violation->vregs, vregs) << describeVRegContractViolation(*violation);
}

// ---- each rule of a placement, broken alone -------------------------------------------------

TEST(VRegVerifierTest, AStartBeyondTheLastEntryIsUnknown) {
    VerifierInput input;
    input.add(RegType::V, 2, "A");
    input.add(RegType::V, 2, "B");
    input.conflictWhole(0, 1);
    input.accepted({0, 2});
    expectViolation(input.verify({0, 2, 7}), Rule::UnknownVReg, {2}, "unknown VReg ID 2");
    // The first index beyond the last entry is reported.
    expectViolation(input.verify({0, 2, 7, 9}), Rule::UnknownVReg, {2}, "unknown VReg ID 2");
}

TEST(VRegVerifierTest, AFixedEntryKeepsItsStart) {
    // 6 satisfies F's congruence too; only the fixed start rejects it.
    VerifierInput input;
    VRegConstraint constraint = fixedAt(4);
    constraint.alignment = 2;
    input.add(RegType::V, 2, "F", constraint);
    input.accepted({4});
    expectViolation(input.verify({6}), Rule::FixedStart, {0},
                    "VReg F: start 6 does not equal fixed_start 4");
    expectViolation(input.verify({2}), Rule::FixedStart, {0},
                    "VReg F: start 2 does not equal fixed_start 4");
}

TEST(VRegVerifierTest, AStartSatisfiesTheCongruence) {
    VerifierInput input;
    input.add(RegType::V, 2, "A", congruent(4, 1));
    input.accepted({5});
    expectViolation(input.verify({3}), Rule::Congruence, {0},
                    "VReg A: start 3 does not satisfy x == 1 (mod 4)");
    expectViolation(input.verify({4}), Rule::Congruence, {0},
                    "VReg A: start 4 does not satisfy x == 1 (mod 4)");
}

TEST(VRegVerifierTest, TheRegistersEndWithinEndExclusive) {
    VerifierInput input;
    input.add(RegType::V, 4, "A", endingAt(10));
    input.accepted({6});
    expectViolation(input.verify({7}), Rule::EndExclusive, {0},
                    "VReg A: [7, 11) exceeds end_exclusive 10");
}

TEST(VRegVerifierTest, TheRegistersEndWithinTheBudget) {
    VerifierInput input(100, 50);
    input.add(RegType::V, 4, "A");
    input.add(RegType::S, 2, "K");
    input.accepted({96, 48});
    expectViolation(input.verify({97, 48}), Rule::Budget, {0}, "VReg A exceeds compilation budget");
    expectViolation(input.verify({96, 49}), Rule::Budget, {1}, "VReg K exceeds compilation budget");
}

TEST(VRegVerifierTest, TheRegistersEndWithinTheRegisterFile) {
    // A budget above the gfx1250 limits, which planVRegPlacement never builds (and daedalus'
    // AllocationProblem refuses), so that only the limit of the register file is broken.
    VerifierInput input(2048, 200);
    input.add(RegType::V, 4, "A");
    input.add(RegType::S, 2, "K");
    input.accepted({1020, 104});
    expectViolation(input.verify({1021, 104}), Rule::ArchitectureLimit, {0},
                    "VReg A exceeds architecture register limit");
    expectViolation(input.verify({1020, 105}), Rule::ArchitectureLimit, {1},
                    "VReg K exceeds architecture register limit");
}

TEST(VRegVerifierTest, ASingleSegmentVgprEntryStaysInOneSegment) {
    // [252, 256) and [256, 260) stay in a segment, [253, 257) crosses into the next. [126, 130)
    // crosses 128, which a smaller segment would have as a boundary, and stays in [0, 256).
    VerifierInput input;
    input.add(RegType::V, 4, "A", singleSegment());
    input.accepted({252});
    input.accepted({256});
    input.accepted({126});
    expectViolation(input.verify({253}), Rule::Segment, {0},
                    "VReg A crosses a required single VGPR segment");
    expectViolation(input.verify({511}), Rule::Segment, {0},
                    "VReg A crosses a required single VGPR segment");
}

TEST(VRegVerifierTest, OnlySingleSegmentEntriesMustStayInOneSegment) {
    VerifierInput input;
    input.add(RegType::V, 4, "A");
    input.accepted({254});
}

TEST(VRegVerifierTest, TheSegmentRuleIsNotReachedForSgprEntries) {
    // The segment rule is for VGPR entries. On gfx1250 an SGPR entry cannot reach the first
    // segment boundary without breaking the register file's limit first, so the rule cannot be
    // seen on SGPR entries: here one across 256 is reported for that limit, with a budget that
    // allows it.
    VerifierInput input(1024, 300);
    input.add(RegType::S, 4, "K", singleSegment());
    input.accepted({100});
    expectRule(input.verify({254}), Rule::ArchitectureLimit, {0});
}

TEST(VRegVerifierTest, EveryEntryHasAStart) {
    VerifierInput input;
    input.add(RegType::V, 2, "A");
    input.add(RegType::V, 2, "B");
    input.add(RegType::S, 1, "K");
    input.accepted({0, 0, 0});
    expectViolation(input.verify({0}), Rule::MissingVReg, {1, 2},
                    "missing assignment for VReg ID(s) [1, 2]");
    expectViolation(input.verify({}), Rule::MissingVReg, {0, 1, 2},
                    "missing assignment for VReg ID(s) [0, 1, 2]");
}

TEST(VRegVerifierTest, TheEntriesOfAnEdgeDoNotOverlap) {
    // [0, 2) and [2, 4) touch, which is allowed.
    VerifierInput input;
    input.add(RegType::V, 2, "A");
    input.add(RegType::V, 2, "B");
    input.conflictWhole(0, 1);
    input.accepted({0, 2});
    input.accepted({2, 0});
    expectViolation(input.verify({0, 1}), Rule::Conflict, {0, 1},
                    "conflicting subranges overlap for VReg IDs 0 and 1");
    expectViolation(input.verify({1, 0}), Rule::Conflict, {0, 1},
                    "conflicting subranges overlap for VReg IDs 0 and 1");
}

TEST(VRegVerifierTest, AWholeRangeOverlapThatTheEdgesAllowIsLegal) {
    // Only A[0, 1) and B[2, 3) may not share a register. A at 0 and B at 2: A[0] is at v0 and B[2]
    // at v4, though the whole ranges [0, 4) and [2, 6) overlap. With the offsets exchanged both
    // parts would be at v2.
    VerifierInput input;
    input.add(RegType::V, 4, "A");
    input.add(RegType::V, 4, "B");
    input.conflict({0, 0, 1}, {1, 2, 1});
    input.accepted({0, 2});
    expectRule(input.verify({2, 0}), Rule::Conflict, {0, 1});
}

TEST(VRegVerifierTest, APartOverlapIsIllegal) {
    // A[3, 4) and B[1, 2): A at 0 and B at 2 put both at v3. With the offsets exchanged they would
    // be at v1 and v5.
    VerifierInput input;
    input.add(RegType::V, 4, "A");
    input.add(RegType::V, 4, "B");
    input.conflict({0, 3, 1}, {1, 1, 1});
    expectViolation(input.verify({0, 2}), Rule::Conflict, {0, 1},
                    "conflicting subranges overlap for VReg IDs 0 and 1");
    input.accepted({0, 3});
}

TEST(VRegVerifierTest, EachPartHasItsOwnCount) {
    // A[0, 3) and B[0, 1): A at 0 and B at 2 share v2. With the two counts exchanged A's part would
    // be v0 only and B's [2, 5) would not reach it.
    VerifierInput input;
    input.add(RegType::V, 4, "A");
    input.add(RegType::V, 4, "B");
    input.conflict({0, 0, 3}, {1, 0, 1});
    expectRule(input.verify({0, 2}), Rule::Conflict, {0, 1});
    input.accepted({0, 3});
}

TEST(VRegVerifierTest, EveryEdgeIsChecked) {
    // Only the last of three edges is broken.
    VerifierInput input;
    input.add(RegType::V, 1, "A");
    input.add(RegType::V, 1, "B");
    input.add(RegType::V, 1, "C");
    input.conflictWhole(0, 1);
    input.conflictWhole(0, 2);
    input.conflictWhole(1, 2);
    input.accepted({0, 1, 2});
    expectRule(input.verify({0, 1, 1}), Rule::Conflict, {1, 2});
}

TEST(VRegVerifierTest, EdgesOfDifferentTypesAreApart) {
    // A VGPR and an SGPR entry at the same start never share a register; no edge joins them.
    VerifierInput input;
    input.add(RegType::V, 2, "A");
    input.add(RegType::S, 2, "K");
    input.add(RegType::S, 2, "L");
    input.conflictWhole(1, 2);
    input.accepted({0, 0, 2});
    expectRule(input.verify({0, 0, 1}), Rule::Conflict, {1, 2});
}

TEST(VRegVerifierTest, APressurePeakAboveTheHighWaterIsRejected) {
    // A problem whose peaks planVRegPlacement could not give for these edges, so that only this
    // rule is broken. A and B end at 4 (VGPRs) and K at 2 (SGPRs).
    VerifierInput input;
    input.add(RegType::V, 2, "A");
    input.add(RegType::V, 2, "B");
    input.add(RegType::S, 2, "K");
    input.conflictWhole(0, 1);
    input.problem.vgprPressure = 4;
    input.problem.sgprPressure = 2;
    input.accepted({0, 2, 0});
    input.problem.vgprPressure = 5;
    expectViolation(input.verify({0, 2, 0}), Rule::PressureAboveHighWater, {},
                    "peak VGPR pressure cannot exceed a successful mapping high-water");
    input.problem.vgprPressure = 4;
    input.problem.sgprPressure = 3;
    expectViolation(input.verify({0, 2, 0}), Rule::PressureAboveHighWater, {},
                    "peak SGPR pressure cannot exceed a successful mapping high-water");
}

TEST(VRegVerifierTest, TheStartsMeetTheMergedConstraint) {
    // The problem's constraint of an entry (VRegConstraints::merged) adds to the entry's own what
    // the widths of its operands and the table's requirements require. Here only the problem has
    // a constraint: each wrong start satisfies the entry's own constraint and breaks one rule of
    // the merged one.
    VerifierInput input;
    input.add(RegType::V, 2, "A");
    input.add(RegType::V, 1, "F");
    input.add(RegType::V, 4, "E");
    input.add(RegType::V, 4, "G");
    input.problem.constraints[0] = congruent(2, 0);
    input.problem.constraints[1] = fixedAt(8);
    input.problem.fixed.push_back(VRegAssignment{1, 8});
    input.problem.constraints[2] = endingAt(300);
    input.problem.constraints[3] = singleSegment();
    input.accepted({0, 8, 0, 4});
    expectViolation(input.verify({1, 8, 0, 4}), Rule::Congruence, {0},
                    "VReg A: start 1 does not satisfy x == 0 (mod 2)");
    expectViolation(input.verify({0, 9, 0, 4}), Rule::FixedStart, {1},
                    "VReg F: start 9 does not equal fixed_start 8");
    expectViolation(input.verify({0, 8, 297, 4}), Rule::EndExclusive, {2},
                    "VReg E: [297, 301) exceeds end_exclusive 300");
    expectViolation(input.verify({0, 8, 0, 254}), Rule::Segment, {3},
                    "VReg G crosses a required single VGPR segment");
}

// ---- the order of the rules -----------------------------------------------------------------

TEST(VRegVerifierTest, TheFixedStartComesBeforeTheCongruence) {
    VerifierInput input;
    VRegConstraint constraint = fixedAt(4);
    constraint.alignment = 2;
    input.add(RegType::V, 2, "F", constraint);
    expectRule(input.verify({5}), Rule::FixedStart, {0});
}

TEST(VRegVerifierTest, TheCongruenceComesBeforeEndExclusive) {
    VerifierInput input;
    VRegConstraint constraint = congruent(4, 1);
    constraint.endExclusive = 10;
    input.add(RegType::V, 4, "A", constraint);
    input.accepted({5});
    expectRule(input.verify({8}), Rule::Congruence, {0});
}

TEST(VRegVerifierTest, EndExclusiveComesBeforeTheRegisterFile) {
    VerifierInput input;
    input.add(RegType::V, 4, "A", endingAt(1024));
    expectRule(input.verify({1022}), Rule::EndExclusive, {0});
}

TEST(VRegVerifierTest, TheRegisterFileComesBeforeTheBudget) {
    // Beyond the register file is beyond the budget too: the register file is reported.
    VerifierInput input(1024, 100);
    input.add(RegType::V, 4, "A");
    input.add(RegType::S, 2, "K");
    expectRule(input.verify({1021, 0}), Rule::ArchitectureLimit, {0});
    expectRule(input.verify({0, 105}), Rule::ArchitectureLimit, {1});
    expectRule(input.verify({0, 99}), Rule::Budget, {1});
}

TEST(VRegVerifierTest, TheBudgetComesBeforeTheSegment) {
    // [255, 259) crosses 256 and ends beyond the budget 258.
    VerifierInput input(258, 106);
    input.add(RegType::V, 4, "A", singleSegment());
    expectRule(input.verify({255}), Rule::Budget, {0});
}

TEST(VRegVerifierTest, StartsAreCheckedInIndexOrder) {
    // A (index 0) breaks the segment rule, F (index 1) its fixed start: A is reported, though the
    // fixed start is the earlier rule.
    VerifierInput input;
    input.add(RegType::V, 4, "A", singleSegment());
    input.add(RegType::V, 1, "F", fixedAt(0));
    expectRule(input.verify({254, 1}), Rule::Segment, {0});
    expectRule(input.verify({0, 1}), Rule::FixedStart, {1});
}

TEST(VRegVerifierTest, AnUnknownIndexComesAfterTheEntriesBeforeIt) {
    VerifierInput input;
    input.add(RegType::V, 2, "A", congruent(2, 0));
    expectRule(input.verify({1, 0}), Rule::Congruence, {0});
}

TEST(VRegVerifierTest, TheStartsComeBeforeTheMissingEntries) {
    VerifierInput input;
    input.add(RegType::V, 4, "A", singleSegment());
    input.add(RegType::V, 1, "B");
    expectRule(input.verify({254}), Rule::Segment, {0});
}

TEST(VRegVerifierTest, MissingEntriesComeBeforeTheConflicts) {
    // A and B overlap where an edge forbids it, C has no start.
    VerifierInput input;
    input.add(RegType::V, 2, "A");
    input.add(RegType::V, 2, "B");
    input.add(RegType::V, 2, "C");
    input.conflictWhole(0, 1);
    expectRule(input.verify({0, 0}), Rule::MissingVReg, {2});
}

TEST(VRegVerifierTest, TheFirstBrokenEdgeIsReported) {
    VerifierInput input;
    input.add(RegType::V, 1, "A");
    input.add(RegType::V, 1, "B");
    input.add(RegType::V, 1, "C");
    input.conflictWhole(0, 2);
    input.conflictWhole(1, 2);
    expectRule(input.verify({0, 0, 0}), Rule::Conflict, {0, 2});
}

TEST(VRegVerifierTest, TheConflictsComeBeforeThePressure) {
    VerifierInput input;
    input.add(RegType::V, 2, "A");
    input.add(RegType::V, 2, "B");
    input.conflictWhole(0, 1);
    input.problem.vgprPressure = 4;
    expectRule(input.verify({0, 1}), Rule::Conflict, {0, 1});
}

TEST(VRegVerifierTest, TheVgprPressureComesBeforeTheSgprPressure) {
    VerifierInput input;
    input.add(RegType::V, 2, "A");
    input.add(RegType::S, 2, "K");
    input.problem.vgprPressure = 3;
    input.problem.sgprPressure = 3;
    expectViolation(input.verify({0, 0}), Rule::PressureAboveHighWater, {},
                    "peak VGPR pressure cannot exceed a successful mapping high-water");
}

// ---- the result -----------------------------------------------------------------------------

TEST(VRegVerifierTest, TheResultHasTheHighWaterOfEachType) {
    // The highest end is A's, not that of the last VGPR entry B; K and L are the SGPR entries.
    VerifierInput input(1000, 90);
    input.add(RegType::V, 4, "A");
    input.add(RegType::S, 2, "K");
    input.add(RegType::V, 2, "B");
    input.add(RegType::S, 1, "L");
    input.problem.vgprPressure = 6;
    input.problem.sgprPressure = 3;
    const VRegPlacementResult result = input.accepted({13, 4, 0, 1});
    EXPECT_EQ(result.vgprHighWater, 17u);
    EXPECT_EQ(result.sgprHighWater, 6u);
    EXPECT_EQ(result.vgprResourceCount, 32u);
    EXPECT_EQ(result.vgprPressure, 6u);
    EXPECT_EQ(result.sgprPressure, 3u);
    EXPECT_EQ(result.budget.vgpr, 1000u);
    EXPECT_EQ(result.budget.sgpr, 90u);
}

TEST(VRegVerifierTest, TheResourceCountRoundsUpToSixteen) {
    VerifierInput input;
    input.add(RegType::V, 4, "A");
    EXPECT_EQ(input.accepted({12}).vgprResourceCount, 16u);
    EXPECT_EQ(input.accepted({13}).vgprResourceCount, 32u);
    EXPECT_EQ(input.accepted({1020}).vgprResourceCount, 1024u);
}

TEST(VRegVerifierTest, ATypeWithoutEntriesHasNoHighWater) {
    VerifierInput vgprsOnly;
    vgprsOnly.add(RegType::V, 3, "A");
    const VRegPlacementResult vgprs = vgprsOnly.accepted({5});
    EXPECT_EQ(vgprs.vgprHighWater, 8u);
    EXPECT_EQ(vgprs.sgprHighWater, 0u);

    VerifierInput sgprsOnly;
    sgprsOnly.add(RegType::S, 3, "K");
    const VRegPlacementResult sgprs = sgprsOnly.accepted({5});
    EXPECT_EQ(sgprs.vgprHighWater, 0u);
    EXPECT_EQ(sgprs.vgprResourceCount, 0u);
    EXPECT_EQ(sgprs.sgprHighWater, 8u);
}

TEST(VRegVerifierTest, ARejectionLeavesTheResultEmpty) {
    VerifierInput input;
    input.add(RegType::V, 2, "A", congruent(2, 0));
    VRegPlacementResult result;
    result.vgprHighWater = 7;
    ASSERT_TRUE(verifyVRegPlacement(input.table, input.problem, {1}, result).has_value());
    EXPECT_EQ(result, VRegPlacementResult{});
}

TEST(VRegVerifierTest, TheDescriptionNamesTheRuleAndTheEntries) {
    EXPECT_EQ(describeVRegContractViolation({Rule::Conflict, {3, 7}, "text"}),
              "conflict (vregs=3,7): text");
    EXPECT_EQ(describeVRegContractViolation({Rule::PressureAboveHighWater, {}, "text"}),
              "pressure_above_high_water (vregs=-): text");
}

// ---- a strategy's failure -------------------------------------------------------------------

/// A, an SGPR entry K and F with a fixed start; a failure for A that daedalus accepts.
struct FailureInput : VerifierInput {
    FailureInput() {
        add(RegType::V, 2, "A");
        add(RegType::S, 1, "K");
        add(RegType::V, 1, "F", fixedAt(0));
    }

    static VRegAllocationFailure valid() {
        VRegAllocationFailure failure;
        failure.category = Category::AllocatorStrategyFailed;
        failure.type = RegType::V;
        failure.vreg = 0;
        failure.text = "VReg A: no start";
        return failure;
    }
};

TEST(VRegVerifierTest, AStrategyFailureDaedalusAcceptsPasses) {
    const FailureInput input;
    EXPECT_FALSE(input.verifyFailure(FailureInput::valid()).has_value());
    VRegAllocationFailure sgpr = FailureInput::valid();
    sgpr.type = RegType::S;
    sgpr.vreg = 1;
    EXPECT_FALSE(input.verifyFailure(sgpr).has_value());
}

TEST(VRegVerifierTest, AStrategyReportsOnlyItsOwnCategories) {
    const FailureInput input;
    for (const Category category :
         {Category::PressureLowerBoundExceedsBudget, Category::PinnedConflict,
          Category::EndExclusiveUnsatisfied, Category::UnsupportedDefUse}) {
        VRegAllocationFailure failure = FailureInput::valid();
        failure.category = category;
        expectViolation(input.verifyFailure(failure), Rule::FailureCategory, {},
                        std::string("strategy cannot report category ") +
                            vregAllocationFailureCategoryName(category));
    }
}

TEST(VRegVerifierTest, AStrategyFailureHasAText) {
    const FailureInput input;
    VRegAllocationFailure failure = FailureInput::valid();
    failure.text.clear();
    expectViolation(input.verifyFailure(failure), Rule::FailureText, {},
                    "failure message must be a non-empty string");
}

TEST(VRegVerifierTest, AStrategyFailureHasARegisterType) {
    const FailureInput input;
    VRegAllocationFailure failure = FailureInput::valid();
    failure.type.reset();
    expectViolation(input.verifyFailure(failure), Rule::FailureKind, {},
                    "unknown failure register kind None");
    failure.type = RegType::UNKNOWN;
    expectRule(input.verifyFailure(failure), Rule::FailureKind, {});
}

TEST(VRegVerifierTest, AStrategyFailureNamesAnEntry) {
    const FailureInput input;
    VRegAllocationFailure failure = FailureInput::valid();
    failure.vreg.reset();
    expectViolation(input.verifyFailure(failure), Rule::FailureVReg, {},
                    "failure failed_vreg_id must be a non-negative int");
    failure.vreg = 3;
    expectViolation(input.verifyFailure(failure), Rule::FailureUnknownVReg, {3},
                    "failure references unknown VReg ID 3");
}

TEST(VRegVerifierTest, AStrategyFailureHasItsEntrysType) {
    const FailureInput input;
    VRegAllocationFailure failure = FailureInput::valid();
    failure.type = RegType::S;
    expectViolation(input.verifyFailure(failure), Rule::FailureIdentity, {0},
                    "failure identity mismatch for VReg ID 0");
}

TEST(VRegVerifierTest, AStrategyFailureNamesNoFixedEntry) {
    const FailureInput input;
    VRegAllocationFailure failure = FailureInput::valid();
    failure.vreg = 2;
    expectViolation(input.verifyFailure(failure), Rule::FailureFixedVReg, {},
                    "strategy failure cannot target a fixed VReg");
}

TEST(VRegVerifierTest, AStrategyFailureNamesNoBlockerOrLocation) {
    const FailureInput input;
    VRegAllocationFailure failure = FailureInput::valid();
    failure.blocker = 1;
    expectViolation(input.verifyFailure(failure), Rule::FailureFields, {},
                    "a strategy failure names no blocker and no location");
    failure = FailureInput::valid();
    failure.location = VRegFailureLocation{0, 0, 0};
    expectRule(input.verifyFailure(failure), Rule::FailureFields, {});
}

TEST(VRegVerifierTest, AFragmentationFailureNeedsAFixedBlocker) {
    const FailureInput input;
    VRegAllocationFailure failure = FailureInput::valid();
    failure.category = Category::AlignmentOrFrameFragmentation;
    expectViolation(input.verifyFailure(failure), Rule::FailureFragmentation, {},
                    "fragmentation failure requires a fixed blocking assignment");
}

TEST(VRegVerifierTest, AStrategyFailureNamesNoEntryFixedByTheMergedConstraint) {
    // G has a fixed start only in the problem's constraint, as a requirement gives one.
    FailureInput input;
    input.add(RegType::V, 1, "G");
    input.problem.constraints[3] = fixedAt(8);
    input.problem.fixed.push_back(VRegAssignment{3, 8});
    VRegAllocationFailure failure = FailureInput::valid();
    failure.vreg = 3;
    expectViolation(input.verifyFailure(failure), Rule::FailureFixedVReg, {},
                    "strategy failure cannot target a fixed VReg");
}

TEST(VRegVerifierTest, TheRulesOfAFailureAreCheckedInOrder) {
    // Each failure breaks two neighbouring rules; the earlier one is reported.
    const FailureInput input;
    VRegAllocationFailure failure = FailureInput::valid();
    failure.category = Category::PinnedConflict;
    failure.text.clear();
    expectRule(input.verifyFailure(failure), Rule::FailureCategory, {});

    failure = FailureInput::valid();
    failure.text.clear();
    failure.type.reset();
    expectRule(input.verifyFailure(failure), Rule::FailureText, {});

    failure = FailureInput::valid();
    failure.type.reset();
    failure.vreg.reset();
    expectRule(input.verifyFailure(failure), Rule::FailureKind, {});

    failure = FailureInput::valid();
    failure.vreg = 2;
    failure.type = RegType::S;
    expectRule(input.verifyFailure(failure), Rule::FailureIdentity, {2});

    failure = FailureInput::valid();
    failure.vreg = 2;
    failure.blocker = 1;
    expectRule(input.verifyFailure(failure), Rule::FailureFixedVReg, {});

    failure = FailureInput::valid();
    failure.category = Category::AlignmentOrFrameFragmentation;
    failure.blocker = 2;
    expectRule(input.verifyFailure(failure), Rule::FailureFields, {});
}

// ---- placeVRegs returns only verified results -----------------------------------------------

/// A and B (2 VGPRs each) share an edge; K is an SGPR entry.
VerifierInput twoEdgedEntries() {
    VerifierInput input;
    input.add(RegType::V, 2, "A");
    input.add(RegType::V, 2, "B");
    input.add(RegType::S, 1, "K");
    input.conflictWhole(0, 1);
    return input;
}

/// The result of runVRegStrategy for `strategy` on twoEdgedEntries(): its error, which has to be
/// internal, or "".
std::string runStrategy(VRegStrategy strategy, VRegPlacement& out) {
    const VerifierInput input = twoEdgedEntries();
    const std::optional<VRegPlacementError> error =
        runVRegStrategy(input.table, input.problem, strategy, out);
    if (!error) return "";
    EXPECT_TRUE(error->internal) << error->text;
    return error->text;
}

/// A failure for B of twoEdgedEntries() in `category`.
VRegAllocationFailure failureOfB(Category category) {
    VRegAllocationFailure failure;
    failure.category = category;
    failure.type = RegType::V;
    failure.vreg = 1;
    failure.text = "VReg B: no start";
    return failure;
}

TEST(VRegVerifierTest, AnInvalidPlacementOfAStrategyIsAnInternalError) {
    VRegPlacement out;
    EXPECT_EQ(runStrategy(
                  [](const VRegTable&, const VRegPlacementProblem&, VRegPlacement& placement) {
                      placement.starts = {0, 1, 0};
                      placement.order = {{0, 0, 1024}, {1, 0, 1024}, {2, 0, 106}};
                  },
                  out),
              "internal error: placement strategy 'fmha-automatic-candidate' returned an invalid "
              "result: conflict (vregs=0,1): conflicting subranges overlap for VReg IDs 0 and 1");
    EXPECT_FALSE(out.failure.has_value());
    EXPECT_TRUE(out.starts.empty());
    EXPECT_TRUE(out.order.empty());
    EXPECT_EQ(out.result, VRegPlacementResult{});
}

TEST(VRegVerifierTest, AnInvalidFailureOfAStrategyIsAnInternalError) {
    VRegPlacement out;
    EXPECT_EQ(runStrategy(
                  [](const VRegTable&, const VRegPlacementProblem&, VRegPlacement& placement) {
                      VRegAllocationFailure failure;
                      failure.category = Category::PinnedConflict;
                      failure.type = RegType::V;
                      failure.vreg = 1;
                      failure.text = "VReg B: no start";
                      placement.failure = failure;
                      placement.order = {{0, 0, 1024}, {1, 0, 1024}};
                  },
                  out),
              "internal error: placement strategy 'fmha-automatic-candidate' returned an invalid "
              "result: failure_category (vregs=-): strategy cannot report category "
              "pinned_conflict");
    EXPECT_FALSE(out.failure.has_value());
    EXPECT_TRUE(out.order.empty());
}

TEST(VRegVerifierTest, AStrategyThatLeavesAnEntryWithoutAStartMakesAnInternalError) {
    VRegPlacement out;
    EXPECT_EQ(runStrategy([](const VRegTable&, const VRegPlacementProblem&,
                             VRegPlacement& placement) { placement.starts = {0, 2}; },
                          out),
              "internal error: placement strategy 'fmha-automatic-candidate' returned an invalid "
              "result: missing_vreg (vregs=2): missing assignment for VReg ID(s) [2]");
    EXPECT_TRUE(out.starts.empty());
}

TEST(VRegVerifierTest, AFailureWithStartsOfAStrategyIsAnInternalError) {
    // A failure daedalus would accept, next to starts that break the edge of A and B.
    VRegPlacement out;
    EXPECT_EQ(runStrategy(
                  [](const VRegTable&, const VRegPlacementProblem&, VRegPlacement& placement) {
                      placement.failure = failureOfB(Category::AllocatorStrategyFailed);
                      placement.starts = {0, 1, 0};
                  },
                  out),
              "internal error: placement strategy 'fmha-automatic-candidate' returned an invalid "
              "result: failure_with_placement (vregs=-): a strategy failure comes with no starts "
              "and no result");
    EXPECT_FALSE(out.failure.has_value());
    EXPECT_TRUE(out.starts.empty());

    // A result without starts is rejected as well.
    EXPECT_EQ(runStrategy(
                  [](const VRegTable&, const VRegPlacementProblem&, VRegPlacement& placement) {
                      placement.failure = failureOfB(Category::AllocatorStrategyFailed);
                      placement.result.vgprHighWater = 4;
                  },
                  out),
              "internal error: placement strategy 'fmha-automatic-candidate' returned an invalid "
              "result: failure_with_placement (vregs=-): a strategy failure comes with no starts "
              "and no result");
    EXPECT_EQ(out.result, VRegPlacementResult{});
}

TEST(VRegVerifierTest, AFailureWithStartsComesBeforeTheRulesOfAFailure) {
    // The failure's category is one a strategy may not report, too.
    VRegPlacement out;
    EXPECT_EQ(runStrategy(
                  [](const VRegTable&, const VRegPlacementProblem&, VRegPlacement& placement) {
                      placement.failure = failureOfB(Category::PinnedConflict);
                      placement.starts = {0, 2, 0};
                  },
                  out),
              "internal error: placement strategy 'fmha-automatic-candidate' returned an invalid "
              "result: failure_with_placement (vregs=-): a strategy failure comes with no starts "
              "and no result");
}

TEST(VRegVerifierTest, AValidResultOfAStrategyIsKept) {
    VRegPlacement out;
    EXPECT_EQ(runStrategy(
                  [](const VRegTable&, const VRegPlacementProblem&, VRegPlacement& placement) {
                      placement.starts = {0, 2, 5};
                      placement.order = {{0, 0, 1024}, {1, 0, 1024}, {2, 0, 106}};
                  },
                  out),
              "");
    EXPECT_EQ(out.starts, (std::vector<uint32_t>{0, 2, 5}));
    EXPECT_EQ(out.order.size(), 3u);
    EXPECT_EQ(out.result.vgprHighWater, 4u);
    EXPECT_EQ(out.result.sgprHighWater, 6u);
    EXPECT_EQ(out.result.vgprResourceCount, 16u);

    EXPECT_EQ(runStrategy(
                  [](const VRegTable&, const VRegPlacementProblem&, VRegPlacement& placement) {
                      VRegAllocationFailure failure;
                      failure.category = Category::AllocatorStrategyFailed;
                      failure.type = RegType::V;
                      failure.vreg = 1;
                      failure.text = "VReg B: no start";
                      placement.failure = failure;
                      placement.order = {{0, 0, 1024}, {1, 0, 1024}};
                  },
                  out),
              "");
    ASSERT_TRUE(out.failure.has_value());
    EXPECT_EQ(out.failure->vreg, 1u);
    EXPECT_TRUE(out.starts.empty());
    EXPECT_EQ(out.order.size(), 2u);
    EXPECT_EQ(out.result, VRegPlacementResult{});
}

VRegUse reads(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, true, false};
}

VRegUse writes(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, false, true};
}

TEST(VRegVerifierTest, PlaceVRegsReturnsTheVerifiedResult) {
    // A (fixed at 0, 4 VGPRs), B (3 VGPRs, start % 2 == 1) and the SGPR entry K are live together:
    // B takes 5, so the VGPR high water is 8; K, fixed at 2, ends at 4.
    VRegTable table;
    table.vgprBudget = 1000;
    table.sgprBudget = 100;
    table.strategy = "fmha-automatic-candidate";
    table.entries.push_back(VRegEntry{RegType::V, 0, 4, "A", fixedAt(0)});
    table.entries.push_back(VRegEntry{RegType::V, 4, 3, "B", congruent(2, 1)});
    table.entries.push_back(VRegEntry{RegType::S, 0, 2, "K", fixedAt(2)});
    table.blocks.push_back(VRegBlock{"label_b0", {}});
    VRegPoint write;
    write.analyzed = true;
    write.instructions = 1;
    write.uses = {writes(0, 0, 4), writes(1, 0, 3), writes(2, 0, 2)};
    write.operandSpans = {writes(2, 1, 1), writes(2, 0, 1), writes(1, 2, 1),
                          writes(1, 1, 1), writes(1, 0, 1), writes(0, 3, 1),
                          writes(0, 2, 1), writes(0, 1, 1), writes(0, 0, 1)};
    VRegPoint read = write;
    read.uses = {reads(0, 0, 4), reads(1, 0, 3), reads(2, 0, 2)};
    read.operandSpans = {reads(2, 1, 1), reads(2, 0, 1), reads(1, 2, 1),
                         reads(1, 1, 1), reads(1, 0, 1), reads(0, 3, 1),
                         reads(0, 2, 1), reads(0, 1, 1), reads(0, 0, 1)};
    table.points = {write, read};
    VRegPlacement placement;
    const std::optional<VRegPlacementError> error = placeVRegs(table, placement);
    EXPECT_FALSE(error.has_value()) << error->text;
    EXPECT_EQ(placement.starts, (std::vector<uint32_t>{0, 5, 2}));
    EXPECT_EQ(placement.result.vgprHighWater, 8u);
    EXPECT_EQ(placement.result.sgprHighWater, 4u);
    EXPECT_EQ(placement.result.vgprResourceCount, 16u);
    EXPECT_EQ(placement.result.vgprPressure, 7u);
    EXPECT_EQ(placement.result.sgprPressure, 2u);
    EXPECT_EQ(placement.result.budget.vgpr, 1000u);
    EXPECT_EQ(placement.result.budget.sgpr, 100u);
}

}  // namespace
