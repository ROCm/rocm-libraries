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

using namespace stinkytofu;

namespace {

// Most tests hand placeFmhaAutomaticCandidate a problem built here directly, so that each states
// exactly the constraints and conflict edges it is about. Each ordering test is built so that the
// key under test and the next weaker key give different orders, and each placement test so that
// the rule under test and its nearest wrong variant give different starts. The tests through
// placeVRegs state every analyzed point's uses (normalized: one use per part) and its operand
// spans (as written) as different lists, so that a test fails if the two are mixed up.

using Category = VRegAllocationFailureCategory;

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

/// A table of entries and the problem planVRegPlacement would hand the strategy for it.
struct StrategyInput {
    VRegTable table;
    VRegPlacementProblem problem;

    explicit StrategyInput(uint32_t vgprBudget = 1024, uint32_t sgprBudget = 106) {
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

    /// Adds an edge between the whole entries `a` < `b`.
    void conflictWhole(uint32_t a, uint32_t b) {
        conflict({a, 0, table.entries[a].size}, {b, 0, table.entries[b].size});
    }

    VRegPlacement place() const {
        VRegPlacement out;
        placeFmhaAutomaticCandidate(table, problem, out);
        return out;
    }

    /// The entries without a fixed start in the order the strategy places them.
    std::vector<uint32_t> order() const {
        std::vector<uint32_t> out;
        for (const VRegCandidateDomain& domain : place().order) out.push_back(domain.vreg);
        return out;
    }

    /// The starts of every entry, which the strategy must find.
    std::vector<uint32_t> starts() const {
        const VRegPlacement placement = place();
        EXPECT_FALSE(placement.failure.has_value())
            << (placement.failure ? placement.failure->text : "");
        return placement.starts;
    }

    /// The strategy's failure, which it must report.
    VRegAllocationFailure failure() const {
        const VRegPlacement placement = place();
        EXPECT_TRUE(placement.failure.has_value()) << "the strategy placed every entry";
        EXPECT_TRUE(placement.starts.empty());
        return placement.failure.value_or(VRegAllocationFailure{});
    }
};

void expectStrategyFailure(const VRegAllocationFailure& failure, uint32_t vreg, RegType type,
                           const std::string& name) {
    EXPECT_EQ(failure.category, Category::AllocatorStrategyFailed) << failure.text;
    EXPECT_EQ(failure.vreg, vreg) << failure.text;
    EXPECT_EQ(failure.type, type) << failure.text;
    EXPECT_FALSE(failure.blocker.has_value());
    EXPECT_FALSE(failure.location.has_value());
    EXPECT_EQ(failure.text,
              "VReg " + name + ": deterministic FMHA first-fit found no legal candidate");
}

// ---- the order ------------------------------------------------------------------------------

TEST(VRegStrategyTest, SgprEntriesComeBeforeConstrainedVgprEntries) {
    // The VGPR entry is constrained, the SGPR entry is not: by the constraint key alone the VGPR
    // entry would come first.
    StrategyInput input;
    input.add(RegType::V, 1, "V", congruent(2, 0));
    input.add(RegType::S, 1, "S");
    EXPECT_EQ(input.order(), (std::vector<uint32_t>{1, 0}));
}

TEST(VRegStrategyTest, ConstrainedEntriesComeBeforeOnesWithMoreEdges) {
    // A and B share an edge; C and D have none, but are constrained, by an alignment above 1 and
    // by an endExclusive. E has only singleSegment and F alignment 1 with residue 0, which do not
    // make an entry constrained: they come last, by id.
    StrategyInput input;
    input.add(RegType::V, 1, "A");
    input.add(RegType::V, 1, "B");
    input.add(RegType::V, 1, "C", congruent(2, 1));
    input.add(RegType::V, 1, "D", endingAt(1000));
    input.add(RegType::V, 1, "E", singleSegment());
    input.add(RegType::V, 1, "F", congruent(1, 0));
    input.conflictWhole(0, 1);
    EXPECT_EQ(input.order(), (std::vector<uint32_t>{2, 3, 0, 1, 4, 5}));
}

TEST(VRegStrategyTest, EntriesWithMoreEdgesComeBeforeWiderOnes) {
    // W is the widest but has no edge; N and M share one.
    StrategyInput input;
    input.add(RegType::V, 4, "W");
    input.add(RegType::V, 1, "N");
    input.add(RegType::V, 1, "M");
    input.conflictWhole(1, 2);
    EXPECT_EQ(input.order(), (std::vector<uint32_t>{1, 2, 0}));
}

TEST(VRegStrategyTest, TheDegreeCountsEdgesNotNeighbours) {
    // A and C share three edges (parts of them), B has one edge to D and one to E. By edges A and
    // C (3) come before B (2); by neighbours B (2) would come first, then the others widest first.
    StrategyInput input;
    input.add(RegType::V, 4, "A");
    input.add(RegType::V, 4, "C");
    input.add(RegType::V, 1, "B");
    input.add(RegType::V, 1, "D");
    input.add(RegType::V, 1, "E");
    for (uint32_t r = 0; r < 3; ++r) input.conflict({0, r, 1}, {1, r, 1});
    input.conflictWhole(2, 3);
    input.conflictWhole(2, 4);
    EXPECT_EQ(input.order(), (std::vector<uint32_t>{0, 1, 2, 3, 4}));
}

TEST(VRegStrategyTest, TheDegreeCountsEdgesToFixedEntries) {
    // A and B share an edge; B has a second one, to the fixed F. B (2 edges) is placed first and
    // takes 1, beside F; A then avoids B and takes 3. Counting only the edges between entries
    // without a fixed start, A and B would tie at 1 and go by id: A at 0, B at 2.
    StrategyInput input;
    input.add(RegType::V, 1, "F", fixedAt(0));
    input.add(RegType::V, 2, "A");
    input.add(RegType::V, 2, "B");
    input.conflictWhole(0, 2);
    input.conflictWhole(1, 2);
    EXPECT_EQ(input.order(), (std::vector<uint32_t>{2, 1}));
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{0, 3, 1}));
}

TEST(VRegStrategyTest, WiderEntriesComeBeforeLowerIds) {
    StrategyInput input;
    input.add(RegType::V, 1, "narrow");
    input.add(RegType::V, 2, "wide");
    input.add(RegType::S, 1, "s narrow");
    input.add(RegType::S, 3, "s wide");
    EXPECT_EQ(input.order(), (std::vector<uint32_t>{3, 2, 1, 0}));
}

TEST(VRegStrategyTest, EqualKeysAreOrderedByAscendingId) {
    StrategyInput input;
    input.add(RegType::V, 2, "first");
    input.add(RegType::V, 2, "second");
    input.add(RegType::V, 2, "third");
    EXPECT_EQ(input.order(), (std::vector<uint32_t>{0, 1, 2}));
}

TEST(VRegStrategyTest, EntriesWithAFixedStartAreNotInTheOrder) {
    StrategyInput input;
    input.add(RegType::V, 1, "A");
    input.add(RegType::V, 8, "fixed", fixedAt(0));
    input.add(RegType::S, 1, "S");
    EXPECT_EQ(input.order(), (std::vector<uint32_t>{2, 0}));
}

// ---- the domain -----------------------------------------------------------------------------

TEST(VRegStrategyTest, TheDomainEndsAtTheBudgetOrEndExclusive) {
    StrategyInput input(600, 50);
    input.add(RegType::V, 4, "budget");
    input.add(RegType::V, 4, "end", endingAt(500));
    input.add(RegType::V, 4, "end above budget", endingAt(700));
    input.add(RegType::S, 2, "s", endingAt(40));
    const VRegPlacement placement = input.place();
    EXPECT_EQ(placement.order, (std::vector<VRegCandidateDomain>{
                                   {3, 0, 40}, {1, 0, 500}, {2, 0, 600}, {0, 0, 600}}));
}

TEST(VRegStrategyTest, AnEndExclusiveMultipleOf256StartsTheDomain256Below) {
    // From 0, every entry would start at 0, which its constraint allows.
    StrategyInput input;
    input.add(RegType::V, 4, "A", endingAt(512));
    input.add(RegType::V, 4, "B", endingAt(256));
    input.add(RegType::V, 4, "C", endingAt(1024));
    input.add(RegType::V, 4, "D", endingAt(500));
    const VRegPlacement placement = input.place();
    EXPECT_EQ(placement.order, (std::vector<VRegCandidateDomain>{
                                   {0, 256, 512}, {1, 0, 256}, {2, 768, 1024}, {3, 0, 500}}));
    EXPECT_EQ(placement.starts, (std::vector<uint32_t>{256, 0, 768, 0}));
}

TEST(VRegStrategyTest, AnEndExclusiveMultipleOf256AboveTheBudget) {
    // The domain starts at 256 but ends at the budget: from 0, start 0 would be legal.
    StrategyInput input(262);
    input.add(RegType::V, 4, "A", endingAt(512));
    EXPECT_EQ(input.place().order, (std::vector<VRegCandidateDomain>{{0, 256, 262}}));
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{256}));

    input.problem.budget.vgpr = 259;
    expectStrategyFailure(input.failure(), 0, RegType::V, "A");
    input.problem.budget.vgpr = 260;
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{256}));
}

TEST(VRegStrategyTest, AnSgprEndExclusiveMultipleOf256LeavesNoStart) {
    // As daedalus has it, the rule holds for SGPR entries too: 512 starts the domain at 256,
    // above the SGPR budget, though start 0 would be legal. 256 starts it at 0.
    StrategyInput input;
    input.add(RegType::S, 2, "K", endingAt(512));
    EXPECT_EQ(input.place().order, (std::vector<VRegCandidateDomain>{{0, 256, 106}}));
    expectStrategyFailure(input.failure(), 0, RegType::S, "K");

    input.problem.constraints[0] = endingAt(256);
    EXPECT_EQ(input.place().order, (std::vector<VRegCandidateDomain>{{0, 0, 106}}));
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{0}));
}

TEST(VRegStrategyTest, AWindowedDomainAvoidsEntriesPlacedAcrossItsStart) {
    // F is fixed at [250, 260), across the start of A's and B's domain [256, 512). A shares an
    // edge with F and takes 260; B shares edges with F and with the placed A, [260, 264), and takes
    // 264. From 0 they would take 0 and 4; with F's and A's forbidden starts counted from 0
    // instead of from the domain's start, both would take 256.
    StrategyInput input;
    input.add(RegType::V, 10, "F", fixedAt(250));
    input.add(RegType::V, 4, "A", endingAt(512));
    input.add(RegType::V, 4, "B", endingAt(512));
    input.conflictWhole(0, 1);
    input.conflictWhole(0, 2);
    input.conflictWhole(1, 2);
    EXPECT_EQ(input.place().order,
              (std::vector<VRegCandidateDomain>{{1, 256, 512}, {2, 256, 512}}));
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{250, 260, 264}));

    // Parts: only A's register 3 and F's registers [6, 10), at v256-v259, may not share. They
    // forbid A the starts 253 to 256, of which the domain keeps 256: A takes 257 (whole ranges:
    // 260; the offsets exchanged forbid 247 to 250 and A would take 256). F's registers [0, 4)
    // against A's [0, 2) forbid only starts below the domain, 249 to 253.
    StrategyInput parts;
    parts.add(RegType::V, 10, "F", fixedAt(250));
    parts.add(RegType::V, 4, "A", endingAt(512));
    parts.conflict({0, 6, 4}, {1, 3, 1});
    parts.conflict({0, 0, 4}, {1, 0, 2});
    EXPECT_EQ(parts.starts(), (std::vector<uint32_t>{250, 257}));
}

// ---- first fit ------------------------------------------------------------------------------

TEST(VRegStrategyTest, EachEntryTakesTheLowestFreeStart) {
    // F is fixed at [0, 3) and B at [5, 7); A (4 registers) shares an edge with both: it does not
    // fit at 3 (it would reach 5) and takes 7. C shares no edge and takes 0.
    StrategyInput input;
    input.add(RegType::V, 3, "F", fixedAt(0));
    input.add(RegType::V, 2, "B", fixedAt(5));
    input.add(RegType::V, 4, "A");
    input.add(RegType::V, 1, "C");
    input.conflictWhole(0, 2);
    input.conflictWhole(1, 2);
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{0, 5, 7, 0}));

    // Without the edge to B, A fits at 3.
    input.problem.conflicts.pop_back();
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{0, 5, 3, 0}));
}

TEST(VRegStrategyTest, ACongruenceSkipsStarts) {
    // F occupies [0, 3). A (start % 4 == 2) cannot take 2 (it overlaps F) nor 3 (off its
    // congruence), and takes 6.
    StrategyInput input;
    input.add(RegType::V, 3, "F", fixedAt(0));
    input.add(RegType::V, 1, "A", congruent(4, 2));
    input.conflictWhole(0, 1);
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{0, 6}));
}

TEST(VRegStrategyTest, TheSegmentRuleSkipsStartsThatCross) {
    // F occupies [0, 254). From 254 and 255, A's 4 registers would cross the boundary at 256.
    StrategyInput input;
    input.add(RegType::V, 254, "F", fixedAt(0));
    input.add(RegType::V, 4, "A", singleSegment());
    input.conflictWhole(0, 1);
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{0, 256}));

    input.problem.constraints[1] = VRegConstraint{};
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{0, 254}));
}

TEST(VRegStrategyTest, ConflictsAreJudgedOnTheParts) {
    // A is fixed at [2, 6); only A's register 2 (at v4) and B's register 0 may not share. B takes
    // 0, overlapping A as a whole (B's whole range would have to start at 6). With the two parts
    // exchanged, B's part would be at offset 2 and A's at offset 0, both at v2 for B at 0, and B
    // would take 1.
    StrategyInput input;
    input.add(RegType::V, 4, "A", fixedAt(2));
    input.add(RegType::V, 4, "B");
    input.conflict({0, 2, 1}, {1, 0, 1});
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{2, 0}));

    // A second edge between the two, B's registers [0, 2) against A's register 2, forbids B at 3
    // and 4 too; B still takes 0.
    input.conflict({0, 2, 1}, {1, 0, 2});
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{2, 0}));
}

TEST(VRegStrategyTest, EntriesWithoutAnEdgeMayShareRegisters) {
    StrategyInput input;
    input.add(RegType::V, 4, "F", fixedAt(0));
    input.add(RegType::V, 2, "A");
    input.add(RegType::V, 2, "B");
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{0, 0, 0}));
}

TEST(VRegStrategyTest, PlacedEntriesBlockLaterOnes) {
    // A (three edges) is placed first, at 0; B shares edges with A and takes 2. C shares an edge
    // with A only and takes 2 too.
    StrategyInput input;
    input.add(RegType::V, 2, "B");
    input.add(RegType::V, 2, "A");
    input.add(RegType::V, 2, "C");
    input.conflictWhole(0, 1);
    input.conflictWhole(1, 2);
    input.conflict({0, 1, 1}, {1, 0, 1});
    EXPECT_EQ(input.order(), (std::vector<uint32_t>{1, 0, 2}));
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{2, 0, 2}));
}

TEST(VRegStrategyTest, FixedEntriesArePlacedBeforeEveryOther) {
    // The fixed entry F has the highest id; A shares an edge with it and must avoid it although A
    // is placed first among the others.
    StrategyInput input;
    input.add(RegType::V, 2, "A");
    input.add(RegType::V, 2, "F", fixedAt(0));
    input.conflictWhole(0, 1);
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{2, 0}));
}

// ---- failure --------------------------------------------------------------------------------

TEST(VRegStrategyTest, TheFirstEntryWithoutAStartFails) {
    // F, X and Y share edges in a budget of 4: F is fixed at [0, 2), X (placed first, lower id)
    // takes 2, and Y finds nothing. Z, after Y, would not fit either and is not reported.
    StrategyInput input(4);
    input.add(RegType::V, 2, "F", fixedAt(0));
    input.add(RegType::V, 2, "X");
    input.add(RegType::V, 2, "Y");
    input.add(RegType::V, 1, "Z");
    input.conflictWhole(0, 1);
    input.conflictWhole(0, 2);
    input.conflictWhole(1, 2);
    input.conflictWhole(0, 3);
    input.conflictWhole(1, 3);
    const VRegPlacement placement = input.place();
    EXPECT_EQ(placement.order.size(), 3U) << "the order is complete on a failure";
    expectStrategyFailure(input.failure(), 2, RegType::V, "Y");

    // In a budget of 6, Y takes 4 and Z fits at 4 too, sharing no edge with Y.
    input.problem.budget.vgpr = 6;
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{0, 2, 4, 4}));
}

TEST(VRegStrategyTest, TheBudgetBoundsTheStarts) {
    // A budget below the gfx1250 limit: B fits exactly below it, C does not.
    StrategyInput input(10, 3);
    input.add(RegType::V, 6, "A", fixedAt(0));
    input.add(RegType::V, 4, "B");
    input.add(RegType::S, 2, "K", fixedAt(0));
    input.add(RegType::S, 2, "C");
    input.conflictWhole(0, 1);
    input.conflictWhole(2, 3);
    expectStrategyFailure(input.failure(), 3, RegType::S, "C");
    input.problem.budget.sgpr = 4;
    EXPECT_EQ(input.starts(), (std::vector<uint32_t>{0, 6, 0, 2}));
}

// ---- placeVRegs -----------------------------------------------------------------------------

VRegUse reads(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, true, false};
}

VRegUse writes(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, false, true};
}

void addEntry(VRegTable& table, RegType type, uint32_t size, const std::string& name,
              VRegConstraint constraint = {}) {
    uint32_t base = 0;
    for (const VRegEntry& other : table.entries)
        if (other.type == type) base = other.base + other.size;
    table.entries.push_back(VRegEntry{type, base, size, name, constraint});
}

void addPoint(VRegTable& table, std::vector<VRegUse> uses, std::vector<VRegUse> operandSpans) {
    EXPECT_NE(uses, operandSpans) << "a point needs operand spans that differ from its uses";
    VRegPoint point;
    point.analyzed = true;
    point.uses = std::move(uses);
    point.operandSpans = std::move(operandSpans);
    point.instructions = 1;
    table.points.push_back(std::move(point));
}

/// One block: instruction 0 writes every entry and instruction 1 reads every entry, so that all
/// registers hold values together. The operands name single registers, the last entry first (so
/// they add no alignment); the uses name whole entries.
void addAllLive(VRegTable& table) {
    table.blocks.push_back(VRegBlock{"label_b0", {}});
    std::vector<VRegUse> writeUses;
    std::vector<VRegUse> readUses;
    std::vector<VRegUse> writeOperands;
    std::vector<VRegUse> readOperands;
    const auto count = static_cast<uint32_t>(table.entries.size());
    for (uint32_t v = 0; v < count; ++v) {
        writeUses.push_back(writes(v, 0, table.entries[v].size));
        readUses.push_back(reads(v, 0, table.entries[v].size));
    }
    for (uint32_t v = count; v-- > 0;)
        for (uint32_t r = 0; r < table.entries[v].size; ++r) {
            writeOperands.push_back(writes(v, r, 1));
            readOperands.push_back(reads(v, r, 1));
        }
    addPoint(table, writeUses, writeOperands);
    addPoint(table, readUses, readOperands);
}

/// placeVRegs' error for `table`, or "" when it has none. Each error here is about the table, so
/// none is internal.
std::string placeError(const VRegTable& table, VRegPlacement& out) {
    const std::optional<VRegPlacementError> error = placeVRegs(table, out);
    if (!error) return "";
    EXPECT_FALSE(error->internal) << error->text;
    return error->text;
}

TEST(VRegStrategyTest, PlaceVRegsPlansAndThenRunsTheStrategy) {
    // Everything is live together. B (start % 2 == 1) avoids A at [0, 4) and takes 5; the SGPR
    // entries are fixed.
    VRegTable table;
    table.vgprBudget = 1000;
    table.sgprBudget = 100;
    table.strategy = "fmha-automatic-candidate";
    addEntry(table, RegType::S, 2, "K", fixedAt(0));
    addEntry(table, RegType::V, 4, "A", fixedAt(0));
    addEntry(table, RegType::V, 3, "B", congruent(2, 1));
    addEntry(table, RegType::S, 1, "C", fixedAt(5));
    table.entries[0].constraint.preloaded = true;
    addAllLive(table);
    VRegPlacement placement;
    EXPECT_EQ(placeError(table, placement), "");
    EXPECT_FALSE(placement.failure.has_value());
    EXPECT_EQ(placement.starts, (std::vector<uint32_t>{0, 0, 5, 5}));
    EXPECT_EQ(placement.order, (std::vector<VRegCandidateDomain>{{2, 0, 1000}}));

    // The plan's failure comes first, here the pressure (4 + 3 VGPRs above 6).
    table.vgprBudget = 6;
    EXPECT_EQ(placeError(table, placement), "");
    ASSERT_TRUE(placement.failure.has_value());
    EXPECT_EQ(placement.failure->category, Category::PressureLowerBoundExceedsBudget);
    EXPECT_TRUE(placement.order.empty());
    // In a budget of 7, B fits nowhere: [4, 7) would start off its congruence.
    table.vgprBudget = 7;
    EXPECT_EQ(placeError(table, placement), "");
    ASSERT_TRUE(placement.failure.has_value());
    expectStrategyFailure(*placement.failure, 2, RegType::V, "B");
}

TEST(VRegStrategyTest, PlaceVRegsUsesTheConflictsOfParts) {
    // A (fixed at 0) and B are 4 registers each; only A[0, 2) and B[2, 4) hold values together.
    // B at 0 puts B[2, 4) at v2-v3, beside A[0, 2) at v0-v1.
    VRegTable table;
    table.vgprBudget = 1024;
    table.sgprBudget = 106;
    table.strategy = "fmha-automatic-candidate";
    addEntry(table, RegType::V, 4, "A", fixedAt(0));
    addEntry(table, RegType::V, 4, "B");
    table.blocks.push_back(VRegBlock{"label_b0", {}});
    addPoint(table, {writes(0, 0, 2)}, {writes(0, 1, 1), writes(0, 0, 1)});
    addPoint(table, {writes(1, 2, 2)}, {writes(1, 3, 1), writes(1, 2, 1)});
    addPoint(table, {reads(0, 0, 2), reads(1, 2, 2)},
             {reads(1, 2, 1), reads(0, 0, 1), reads(0, 1, 1), reads(1, 3, 1)});
    VRegPlacement placement;
    EXPECT_EQ(placeError(table, placement), "");
    EXPECT_EQ(placement.starts, (std::vector<uint32_t>{0, 0}));
}

TEST(VRegStrategyTest, OnlyTheFmhaStrategyIsBuiltIn) {
    VRegTable table;
    table.vgprBudget = 1024;
    table.sgprBudget = 106;
    addEntry(table, RegType::V, 2, "A");
    addAllLive(table);
    VRegPlacement placement;
    EXPECT_EQ(placeError(table, placement),
              "placement strategy 'widest-first-first-fit' (the default) is not built in");
    table.strategy = "widest-first-first-fit";
    EXPECT_EQ(placeError(table, placement),
              "placement strategy 'widest-first-first-fit' is not built in");
    table.strategy = "constraint-degree-first-first-fit";
    EXPECT_EQ(placeError(table, placement),
              "placement strategy 'constraint-degree-first-first-fit' is not built in");
    EXPECT_FALSE(placement.failure.has_value());
    EXPECT_TRUE(placement.starts.empty());
    table.strategy = "best";
    EXPECT_EQ(placeError(table, placement), "unknown placement strategy 'best'");

    // A failure of the plan comes before a strategy that is not built in.
    table.strategy = "constraint-degree-first-first-fit";
    table.vgprBudget = 1;
    EXPECT_EQ(placeError(table, placement), "");
    ASSERT_TRUE(placement.failure.has_value());
    EXPECT_EQ(placement.failure->category, Category::EndExclusiveUnsatisfied);

    table.vgprBudget = 1024;
    table.strategy = "fmha-automatic-candidate";
    EXPECT_EQ(placeError(table, placement), "");
    EXPECT_EQ(placement.starts, (std::vector<uint32_t>{0}));
}

// daedalus' strategies place only the entries without a fixed start (in the merged constraints);
// with none left, each of them, the default included, returns the fixed starts, which its
// verifier then checks.
const std::vector<std::string> kEveryStrategy{
    "", "widest-first-first-fit", "constraint-degree-first-first-fit", "fmha-automatic-candidate"};

TEST(VRegStrategyTest, EveryStrategyKeepsTheStartsWhenEveryEntryIsFixed) {
    // A manual table, as daedalus' manual-mode kernels have: no budget (the gfx1250 limits).
    VRegTable table;
    table.mode = "manual";
    addEntry(table, RegType::S, 2, "K", fixedAt(0));
    addEntry(table, RegType::V, 4, "A", fixedAt(8));
    addEntry(table, RegType::V, 2, "B", fixedAt(2));
    table.entries[0].constraint.preloaded = true;
    addAllLive(table);
    for (const std::string& strategy : kEveryStrategy) {
        SCOPED_TRACE("strategy '" + strategy + "'");
        table.strategy = strategy;
        VRegPlacement placement;
        EXPECT_EQ(placeError(table, placement), "");
        EXPECT_FALSE(placement.failure.has_value());
        EXPECT_EQ(placement.starts, (std::vector<uint32_t>{0, 8, 2}));
        EXPECT_TRUE(placement.order.empty());
        // The result comes from the check of the starts (verifyVRegPlacement).
        EXPECT_EQ(placement.result.vgprHighWater, 12U);
        EXPECT_EQ(placement.result.sgprHighWater, 2U);
        EXPECT_EQ(placement.result.vgprResourceCount, 16U);
        EXPECT_EQ(placement.result.vgprPressure, 6U);
        EXPECT_EQ(placement.result.sgprPressure, 2U);
        EXPECT_EQ(placement.result.budget, (VRegBudget{1024, 106}));
    }
}

TEST(VRegStrategyTest, AStartFixedByARequirementCountsAsFixed) {
    // A has no fixed start of its own; a requirement on its part [1, 2) fixes its start at 4.
    VRegTable table;
    table.vgprBudget = 1024;
    table.sgprBudget = 106;
    addEntry(table, RegType::V, 1, "P", fixedAt(0));
    addEntry(table, RegType::V, 2, "A");
    addAllLive(table);
    VRegRequirement requirement;
    requirement.span = VRegSpan{1, 1, 1};
    requirement.constraint = fixedAt(4);
    table.requirements.push_back(requirement);
    VRegPlacement placement;
    EXPECT_EQ(placeError(table, placement), "");
    EXPECT_EQ(placement.starts, (std::vector<uint32_t>{0, 4}));

    // Without the requirement A has to be placed, and the default strategy is not built in.
    table.requirements.clear();
    EXPECT_EQ(placeError(table, placement),
              "placement strategy 'widest-first-first-fit' (the default) is not built in");
}

TEST(VRegStrategyTest, OneEntryWithoutAFixedStartNeedsABuiltInStrategy) {
    VRegTable table;
    table.vgprBudget = 1024;
    table.sgprBudget = 106;
    addEntry(table, RegType::V, 2, "F", fixedAt(0));
    addEntry(table, RegType::S, 1, "G", fixedAt(3));
    addEntry(table, RegType::V, 1, "A");
    addAllLive(table);
    VRegPlacement placement;
    EXPECT_EQ(placeError(table, placement),
              "placement strategy 'widest-first-first-fit' (the default) is not built in");
    for (const std::string strategy :
         {"widest-first-first-fit", "constraint-degree-first-first-fit"}) {
        table.strategy = strategy;
        EXPECT_EQ(placeError(table, placement),
                  "placement strategy '" + strategy + "' is not built in");
        EXPECT_FALSE(placement.failure.has_value());
        EXPECT_TRUE(placement.starts.empty());
    }
    table.strategy = "fmha-automatic-candidate";
    EXPECT_EQ(placeError(table, placement), "");
    EXPECT_EQ(placement.starts, (std::vector<uint32_t>{0, 3, 2}));
}

TEST(VRegStrategyTest, FixedStartsThatBreakARuleFailWithoutAStrategy) {
    // A at [0, 2) and B at [1, 3) hold values together.
    VRegTable table;
    table.mode = "manual";
    addEntry(table, RegType::V, 2, "A", fixedAt(0));
    addEntry(table, RegType::V, 2, "B", fixedAt(1));
    addAllLive(table);
    for (const std::string& strategy : kEveryStrategy) {
        SCOPED_TRACE("strategy '" + strategy + "'");
        table.strategy = strategy;
        VRegPlacement placement;
        EXPECT_EQ(placeError(table, placement), "");
        ASSERT_TRUE(placement.failure.has_value());
        EXPECT_EQ(placement.failure->category, Category::PinnedConflict);
        EXPECT_EQ(placement.failure->vreg, 1U);
        EXPECT_EQ(placement.failure->blocker, 0U);
        EXPECT_TRUE(placement.starts.empty());
    }
    // In a VGPR budget of 2, B's [1, 3) ends beyond the bound; that is checked before the
    // conflict.
    table.mode = "auto";
    table.strategy = "";
    table.vgprBudget = 2;
    table.sgprBudget = 106;
    VRegPlacement placement;
    EXPECT_EQ(placeError(table, placement), "");
    ASSERT_TRUE(placement.failure.has_value());
    EXPECT_EQ(placement.failure->category, Category::EndExclusiveUnsatisfied);
    EXPECT_EQ(placement.failure->vreg, 1U);
}

}  // namespace
