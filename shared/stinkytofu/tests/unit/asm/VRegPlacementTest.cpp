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

// Every analyzed point below states its uses (normalized: one use per part) and its operand
// spans (as written) as different lists, so that a test fails if the two are mixed up.

using Category = VRegAllocationFailureCategory;

VRegUse reads(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, true, false};
}

VRegUse writes(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, false, true};
}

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

VRegConstraint congruent(uint32_t alignment, uint32_t residue, bool singleSegment = false) {
    VRegConstraint constraint;
    constraint.alignment = alignment;
    constraint.residue = residue;
    constraint.singleSegment = singleSegment;
    return constraint;
}

/// A table in "auto" mode with the gfx1250 limits as its budget, and no entries yet.
VRegTable emptyTable(uint32_t vgprBudget = 1024, uint32_t sgprBudget = 106) {
    VRegTable table;
    table.vgprBudget = vgprBudget;
    table.sgprBudget = sgprBudget;
    return table;
}

void addEntry(VRegTable& table, RegType type, uint32_t size, const std::string& name,
              VRegConstraint constraint = {}) {
    uint32_t base = 0;
    for (const VRegEntry& other : table.entries)
        if (other.type == type) base = other.base + other.size;
    table.entries.push_back(VRegEntry{type, base, size, name, constraint});
}

void addBlock(VRegTable& table, const std::string& label, std::vector<uint32_t> successors) {
    table.blocks.push_back(VRegBlock{label, std::move(successors)});
}

void addPoint(VRegTable& table, uint32_t block, std::vector<VRegUse> uses,
              std::vector<VRegUse> operandSpans) {
    EXPECT_NE(uses, operandSpans) << "a point needs operand spans that differ from its uses";
    VRegPoint point;
    point.analyzed = true;
    point.block = block;
    point.instructions = 1;
    point.uses = std::move(uses);
    point.operandSpans = std::move(operandSpans);
    table.points.push_back(std::move(point));
}

/// One block: instruction 0 writes every entry and instruction 1 reads every entry, so that all
/// registers hold values together. The operands name single registers, the last entry first (so
/// they add no alignment); the uses name whole entries.
void addAllLive(VRegTable& table) {
    addBlock(table, "label_b0", {});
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
    addPoint(table, 0, writeUses, writeOperands);
    addPoint(table, 0, readUses, readOperands);
}

/// planVRegPlacement's failure for `table`, which it must not reject outright.
VRegAllocationFailure failureOf(const VRegTable& table) {
    VRegPlacementPlan plan;
    const std::optional<std::string> error = planVRegPlacement(table, plan);
    EXPECT_FALSE(error.has_value()) << (error ? error->c_str() : "");
    EXPECT_TRUE(plan.failure.has_value()) << "planVRegPlacement found no failure";
    return plan.failure.value_or(VRegAllocationFailure{});
}

/// The problem planVRegPlacement derives from `table`, which it must accept.
VRegPlacementProblem problemOf(const VRegTable& table) {
    VRegPlacementPlan plan;
    const std::optional<std::string> error = planVRegPlacement(table, plan);
    EXPECT_FALSE(error.has_value()) << (error ? error->c_str() : "");
    EXPECT_FALSE(plan.failure.has_value()) << (plan.failure ? plan.failure->text : "");
    return plan.problem;
}

/// planVRegPlacement's error for `table`, which it must reject outright.
std::string errorOf(const VRegTable& table) {
    VRegPlacementPlan plan;
    const std::optional<std::string> error = planVRegPlacement(table, plan);
    EXPECT_TRUE(error.has_value()) << "planVRegPlacement accepted the table";
    EXPECT_FALSE(plan.failure.has_value());
    return error.value_or("");
}

/// A failure of entry `vreg` (and type), or of none when `vreg` is nullopt.
void expectFailure(const VRegAllocationFailure& failure, Category category,
                   std::optional<uint32_t> vreg, std::optional<RegType> type,
                   std::optional<uint32_t> blocker = std::nullopt) {
    EXPECT_EQ(failure.category, category) << failure.text;
    EXPECT_EQ(failure.vreg, vreg) << failure.text;
    EXPECT_EQ(failure.type, type) << failure.text;
    EXPECT_EQ(failure.blocker, blocker) << failure.text;
}

TEST(VRegPlacementTest, ProblemHoldsTheFixedAssignmentsAndTheAnalyses) {
    // K (SGPRs) and A (VGPRs) are both fixed at 0: registers of different types never conflict.
    VRegTable table = emptyTable(1000, 100);
    table.strategy = "fmha-automatic-candidate";
    VRegConstraint kernarg = fixedAt(0);
    kernarg.preloaded = true;
    addEntry(table, RegType::S, 2, "K", kernarg);
    addEntry(table, RegType::V, 4, "A", fixedAt(0));
    addEntry(table, RegType::V, 3, "B", congruent(2, 1));
    addEntry(table, RegType::S, 1, "C", fixedAt(5));
    addAllLive(table);
    const VRegPlacementProblem problem = problemOf(table);

    EXPECT_EQ(problem.fixed, (std::vector<VRegAssignment>{{0, 0}, {1, 0}, {3, 5}}));
    EXPECT_EQ(problem.budget.vgpr, 1000U);
    EXPECT_EQ(problem.budget.sgpr, 100U);
    EXPECT_EQ(problem.strategy, "fmha-automatic-candidate");
    EXPECT_EQ(problem.vgprPressure, 7U);
    EXPECT_EQ(problem.sgprPressure, 3U);
    VRegConstraints constraints;
    ASSERT_FALSE(analyzeVRegConstraints(table, constraints).has_value());
    EXPECT_EQ(problem.constraints, constraints.merged);
    VRegControlFlow flow;
    ASSERT_FALSE(buildVRegControlFlow(table, flow).has_value());
    VRegLiveness liveness;
    ASSERT_FALSE(analyzeVRegLiveness(table, flow, liveness).has_value());
    VRegConflicts conflicts;
    ASSERT_FALSE(analyzeVRegConflicts(table, flow, liveness, conflicts).has_value());
    EXPECT_EQ(problem.conflicts, conflicts.edges);
    EXPECT_FALSE(problem.conflicts.empty());
}

TEST(VRegPlacementTest, SettingsAreCheckedBeforeTheTable) {
    // B has no fixed start, and C is named by no operand: in 'manual' mode the missing fixed
    // start is reported, not the failure of the analyses.
    VRegTable table = emptyTable(0, 0);
    addEntry(table, RegType::V, 2, "A", fixedAt(0));
    addEntry(table, RegType::V, 1, "B");
    addEntry(table, RegType::V, 1, "C");
    addEntry(table, RegType::S, 1, "D");
    addBlock(table, "label_b0", {});
    addPoint(table, 0, {writes(0, 0, 2), writes(1, 0, 1), writes(3, 0, 1)},
             {writes(3, 0, 1), writes(0, 1, 1), writes(1, 0, 1), writes(0, 0, 1)});

    table.mode = "fixed";
    table.strategy = "best";
    EXPECT_EQ(errorOf(table), "bad mode 'fixed'; expected 'auto' or 'manual'");
    table.mode = "auto";
    EXPECT_EQ(errorOf(table), "auto placement requires a budget");
    table.vgprBudget = 1025;
    table.sgprBudget = 106;
    EXPECT_EQ(errorOf(table), "VGPR budget 1025 exceeds the gfx1250 limit 1024");
    table.vgprBudget = 1024;
    EXPECT_EQ(errorOf(table), "unknown placement strategy 'best'");
    table.mode = "manual";
    EXPECT_EQ(errorOf(table), "unknown placement strategy 'best'");
    table.strategy = "";
    EXPECT_EQ(errorOf(table), "manual mode requires fixed_start for VReg(s): B, C, D");
    // A fixed start from a requirement is not the entry's own.
    table.entries[1].constraint = fixedAt(4);
    table.entries[3].constraint = fixedAt(0);
    table.requirements.push_back(VRegRequirement{{2, 0, 1}, fixedAt(5)});
    EXPECT_EQ(errorOf(table), "manual mode requires fixed_start for VReg(s): C");
    table.entries[2].constraint = fixedAt(5);
    expectFailure(failureOf(table), Category::UnsupportedDefUse, std::nullopt, std::nullopt);
    EXPECT_EQ(failureOf(table).text, "declared VReg(s) never referenced: C");
    table.mode = "auto";
    table.strategy = "constraint-degree-first-first-fit";
    EXPECT_EQ(failureOf(table).text, "declared VReg(s) never referenced: C");
}

TEST(VRegPlacementTest, ManualModeChecksTheFixedEntriesAgainstTheGfx1250Limits) {
    // Every entry has a fixed start of its own and the table sets no budget: the gfx1250 limits
    // bound the entries, which are checked as in 'auto' mode.
    VRegTable table = emptyTable(0, 0);
    table.mode = "manual";
    addEntry(table, RegType::V, 4, "A", fixedAt(1020));
    addEntry(table, RegType::S, 2, "K", fixedAt(104));
    addEntry(table, RegType::V, 2, "B", fixedAt(1018));
    addAllLive(table);
    const VRegPlacementProblem problem = problemOf(table);
    EXPECT_EQ(problem.fixed, (std::vector<VRegAssignment>{{0, 1020}, {1, 104}, {2, 1018}}));
    EXPECT_EQ(problem.budget.vgpr, 1024U);
    EXPECT_EQ(problem.budget.sgpr, 106U);

    table.entries[1].constraint = fixedAt(105);
    VRegAllocationFailure failure = failureOf(table);
    expectFailure(failure, Category::EndExclusiveUnsatisfied, 1, RegType::S);
    EXPECT_EQ(failure.text, "VReg K: [105, 107) exceeds SGPR effective end_exclusive 106");
    table.entries[1].constraint = fixedAt(104);
    table.entries[2].constraint = fixedAt(1019);
    expectFailure(failureOf(table), Category::PinnedConflict, 2, RegType::V, 0);
}

TEST(VRegPlacementTest, AnEntryOnlyAUseNamesFailsBeforeAReadOfAnUndefinedRegister) {
    // B is in the uses of instruction 0 but in no operand span; instruction 1 reads A, which is
    // never written.
    VRegTable table = emptyTable();
    addEntry(table, RegType::V, 2, "A");
    addEntry(table, RegType::V, 1, "B");
    addBlock(table, "label_b0", {});
    addPoint(table, 0, {writes(1, 0, 1)}, {});
    addPoint(table, 0, {reads(0, 0, 2)}, {reads(0, 1, 1), reads(0, 0, 1)});
    VRegAllocationFailure failure = failureOf(table);
    expectFailure(failure, Category::UnsupportedDefUse, std::nullopt, std::nullopt);
    EXPECT_EQ(failure.text, "declared VReg(s) never referenced: B");
    EXPECT_FALSE(failure.location.has_value());

    table.points[0].operandSpans = {writes(1, 0, 1), writes(1, 0, 1)};
    failure = failureOf(table);
    expectFailure(failure, Category::UnsupportedDefUse, std::nullopt, std::nullopt);
    EXPECT_EQ(failure.location, (VRegFailureLocation{1, 0, 1}));
}

TEST(VRegPlacementTest, AReadOfAnUndefinedRegisterFailsBeforeConstraints) {
    // Block 1 (ordinal 1 and 2) reads B, which no path from block 0 writes; a requirement on A
    // contradicts A's congruence too.
    VRegTable table = emptyTable();
    addEntry(table, RegType::V, 2, "A", congruent(2, 0));
    addEntry(table, RegType::V, 1, "B");
    addBlock(table, "label_b0", {1});
    addBlock(table, "label_b1", {});
    addPoint(table, 0, {writes(0, 0, 2)}, {writes(0, 1, 1), writes(0, 0, 1)});
    addPoint(table, 1, {writes(0, 0, 2)}, {writes(0, 0, 1), writes(0, 1, 1)});
    addPoint(table, 1, {reads(0, 0, 2), reads(1, 0, 1)},
             {reads(1, 0, 1), reads(0, 0, 1), reads(0, 1, 1)});
    table.requirements.push_back(VRegRequirement{{0, 0, 1}, congruent(2, 1)});
    VRegAllocationFailure failure = failureOf(table);
    expectFailure(failure, Category::UnsupportedDefUse, std::nullopt, std::nullopt);
    EXPECT_EQ(failure.location, (VRegFailureLocation{2, 1, 1}));
    EXPECT_NE(failure.text.find("ordinal 2"), std::string::npos) << failure.text;

    table.points[0].uses.push_back(writes(1, 0, 1));
    table.points[0].operandSpans.push_back(writes(1, 0, 1));
    failure = failureOf(table);
    expectFailure(failure, Category::AlignmentOrFrameFragmentation, std::nullopt, std::nullopt);
    EXPECT_FALSE(failure.location.has_value());
}

TEST(VRegPlacementTest, ConstraintFailuresNameNoEntry) {
    // Each fails in analyzeVRegConstraints; the category depends on whether an end is not met.
    const auto planned = [](VRegConstraint constraint, std::optional<VRegRequirement> requirement,
                            const std::string& name = "A") {
        VRegTable table = emptyTable();
        addEntry(table, RegType::V, 4, name, constraint);
        addEntry(table, RegType::V, 1, "B");
        addAllLive(table);
        if (requirement) table.requirements.push_back(*requirement);
        return failureOf(table);
    };
    expectFailure(planned(congruent(2, 0), VRegRequirement{{0, 1, 1}, congruent(4, 1)}),
                  Category::AlignmentOrFrameFragmentation, std::nullopt, std::nullopt);
    expectFailure(planned(fixedAt(3), VRegRequirement{{0, 0, 2}, congruent(2, 0)}),
                  Category::AlignmentOrFrameFragmentation, std::nullopt, std::nullopt);
    expectFailure(planned(fixedAt(3), VRegRequirement{{0, 0, 2}, endingAt(3)}),
                  Category::EndExclusiveUnsatisfied, std::nullopt, std::nullopt);
    VRegConstraint fixedNearEnd = fixedAt(3);
    fixedNearEnd.endExclusive = 6;
    expectFailure(planned(fixedNearEnd, std::nullopt), Category::EndExclusiveUnsatisfied,
                  std::nullopt, std::nullopt);
    // daedalus looks for "end_exclusive" in its message, which names the entry.
    expectFailure(
        planned(congruent(2, 0), VRegRequirement{{0, 1, 1}, congruent(4, 1)}, "A_end_exclusive"),
        Category::EndExclusiveUnsatisfied, std::nullopt, std::nullopt);
    // A requirement on registers outside its entry: daedalus' InvalidRegSpan.
    expectFailure(planned(VRegConstraint{}, VRegRequirement{{0, 3, 2}, congruent(2, 0)}),
                  Category::UnsupportedDefUse, std::nullopt, std::nullopt);
}

TEST(VRegPlacementTest, AFixedEntryFailsItsChecksInDaedalusOrder) {
    // B (8 VGPRs at 254, singleSegment, endExclusive 260) fails every check: its range ends
    // beyond endExclusive (combining constraints), and beyond the budget of 260; it crosses the
    // segment boundary at 256; and it overlaps A at 254. Each step removes the reason that won.
    VRegTable table = emptyTable(260, 106);
    addEntry(table, RegType::V, 4, "A", fixedAt(254));
    VRegConstraint b = fixedAt(254);
    b.singleSegment = true;
    b.endExclusive = 260;
    addEntry(table, RegType::V, 8, "B", b);
    addAllLive(table);
    expectFailure(failureOf(table), Category::EndExclusiveUnsatisfied, std::nullopt, std::nullopt);

    // A fixed start off its congruence fails as the constraints, before the budget.
    table.entries[1].constraint.endExclusive.reset();
    table.entries[1].constraint.alignment = 4;
    expectFailure(failureOf(table), Category::AlignmentOrFrameFragmentation, std::nullopt,
                  std::nullopt);
    table.entries[1].constraint.alignment = 1;
    VRegAllocationFailure failure = failureOf(table);
    expectFailure(failure, Category::EndExclusiveUnsatisfied, 1, RegType::V);
    EXPECT_EQ(failure.text, "VReg B: [254, 262) exceeds VGPR effective end_exclusive 260");
    table.vgprBudget = 300;
    failure = failureOf(table);
    expectFailure(failure, Category::AlignmentOrFrameFragmentation, 1, RegType::V);
    EXPECT_EQ(failure.text, "VReg B: fixed range crosses a required single VGPR segment");
    table.entries[1].constraint.singleSegment = false;
    failure = failureOf(table);
    expectFailure(failure, Category::PinnedConflict, 1, RegType::V, 0);
    EXPECT_EQ(failure.text, "fixed VRegs B and A overlap in a required coexistence range");
    table.entries[1].constraint.fixedStart = 258;
    EXPECT_EQ(problemOf(table).fixed, (std::vector<VRegAssignment>{{0, 254}, {1, 258}}));
}

TEST(VRegPlacementTest, FixedEntriesAreCheckedInEntryOrder) {
    // Within a budget of 1000: "seg" crosses the segment boundary at 256, "far" ends beyond the
    // budget, "low" and "over" overlap.
    VRegConstraint seg = fixedAt(254);
    seg.singleSegment = true;
    const auto planned = [](const std::vector<std::pair<std::string, VRegConstraint>>& entries) {
        VRegTable table = emptyTable(1000, 106);
        for (const auto& [name, constraint] : entries)
            addEntry(table, RegType::V, 4, name, constraint);
        addAllLive(table);
        return failureOf(table);
    };
    // The segment check of entry 0 comes after the bound check, but entry 0 comes first.
    expectFailure(planned({{"seg", seg}, {"far", fixedAt(998)}}),
                  Category::AlignmentOrFrameFragmentation, 0, RegType::V);
    expectFailure(planned({{"far", fixedAt(998)}, {"seg", seg}}), Category::EndExclusiveUnsatisfied,
                  0, RegType::V);
    expectFailure(planned({{"far", fixedAt(998)}, {"low", fixedAt(8)}, {"over", fixedAt(10)}}),
                  Category::EndExclusiveUnsatisfied, 0, RegType::V);
    // A conflict is reported for the later of the two entries, with the earlier as blocker.
    expectFailure(planned({{"low", fixedAt(8)}, {"over", fixedAt(10)}, {"far", fixedAt(998)}}),
                  Category::PinnedConflict, 1, RegType::V, 0);
}

TEST(VRegPlacementTest, AFixedEntryFailsBeforeAnEntryWithoutFixedStart) {
    // Entry 0 has no fixed start, is the widest and comes first, and has no start: its
    // endExclusive is below its size (or its congruence leaves only starts that cross a segment).
    VRegTable table = emptyTable(1000, 106);
    addEntry(table, RegType::V, 8, "auto", endingAt(4));
    addEntry(table, RegType::V, 4, "far", fixedAt(998));
    addAllLive(table);
    expectFailure(failureOf(table), Category::EndExclusiveUnsatisfied, 1, RegType::V);
    table.entries[0].constraint = congruent(256, 253, true);
    VRegConstraint seg = fixedAt(254);
    seg.singleSegment = true;
    table.entries[1].constraint = seg;
    expectFailure(failureOf(table), Category::AlignmentOrFrameFragmentation, 1, RegType::V);
    table.entries[1].constraint = fixedAt(0);
    expectFailure(failureOf(table), Category::AlignmentOrFrameFragmentation, 0, RegType::V);
}

TEST(VRegPlacementTest, EntriesWithoutFixedStartAreCheckedWidestFirstThenInEntryOrder) {
    // Each of the three has no start: entry 0 (2 registers) and entry 2 (4) end beyond
    // endExclusive, entry 1 (4) has only starts that cross a segment.
    VRegTable table = emptyTable();
    addEntry(table, RegType::V, 2, "narrow", endingAt(1));
    addEntry(table, RegType::V, 4, "crossing", congruent(256, 253, true));
    addEntry(table, RegType::V, 4, "short", endingAt(3));
    addAllLive(table);
    VRegAllocationFailure failure = failureOf(table);
    expectFailure(failure, Category::AlignmentOrFrameFragmentation, 1, RegType::V);
    EXPECT_EQ(failure.text,
              "VReg crossing: no start satisfies alignment/residue and frame constraints");
    table.entries[1].constraint = VRegConstraint{};
    failure = failureOf(table);
    expectFailure(failure, Category::EndExclusiveUnsatisfied, 2, RegType::V);
    EXPECT_EQ(failure.text, "VReg short: [0, 4) exceeds VGPR effective end_exclusive 3");
    table.entries[2].constraint = VRegConstraint{};
    expectFailure(failureOf(table), Category::EndExclusiveUnsatisfied, 0, RegType::V);
}

TEST(VRegPlacementTest, AStartWithoutFixedStartMayEndExactlyAtTheEnd) {
    // 4 registers, start % 5 == 4: start 4 is the only candidate below 8.
    VRegTable table = emptyTable(1000, 106);
    addEntry(table, RegType::V, 4, "A", congruent(5, 4));
    addEntry(table, RegType::S, 2, "S", endingAt(2));
    addAllLive(table);
    table.entries[0].constraint.endExclusive = 8;
    EXPECT_TRUE(problemOf(table).fixed.empty());
    table.entries[0].constraint.endExclusive = 7;
    expectFailure(failureOf(table), Category::AlignmentOrFrameFragmentation, 0, RegType::V);
    // The budget bounds the end as endExclusive does: start 999 is above 1000 - 4.
    table.entries[0].constraint = congruent(1000, 999);
    expectFailure(failureOf(table), Category::AlignmentOrFrameFragmentation, 0, RegType::V);
    table.vgprBudget = 1003;
    EXPECT_TRUE(problemOf(table).fixed.empty());
    // A segment-bound VGPR entry: start 252 + 256k ends at a boundary; 253 + 256k crosses one.
    table.entries[0].constraint = congruent(256, 252, true);
    EXPECT_TRUE(problemOf(table).fixed.empty());
    table.entries[1].constraint.endExclusive = 1;
    VRegAllocationFailure failure = failureOf(table);
    expectFailure(failure, Category::EndExclusiveUnsatisfied, 1, RegType::S);
    EXPECT_EQ(failure.text, "VReg S: [0, 2) exceeds SGPR effective end_exclusive 1");
}

TEST(VRegPlacementTest, AFixedEntryMayEndExactlyAtTheBudget) {
    // A (4 VGPRs at 6) and S (2 SGPRs at 4) end exactly at their budgets, 10 and 6.
    VRegTable table = emptyTable(10, 6);
    addEntry(table, RegType::V, 4, "A", fixedAt(6));
    addEntry(table, RegType::S, 2, "S", fixedAt(4));
    addAllLive(table);
    EXPECT_EQ(problemOf(table).fixed, (std::vector<VRegAssignment>{{0, 6}, {1, 4}}));
    table.sgprBudget = 5;
    VRegAllocationFailure failure = failureOf(table);
    expectFailure(failure, Category::EndExclusiveUnsatisfied, 1, RegType::S);
    EXPECT_EQ(failure.text, "VReg S: [4, 6) exceeds SGPR effective end_exclusive 5");
    table.sgprBudget = 6;
    table.vgprBudget = 9;
    expectFailure(failureOf(table), Category::EndExclusiveUnsatisfied, 0, RegType::V);
}

TEST(VRegPlacementTest, ThePinnedConflictBlockerIsTheLowestEntry) {
    // "last" overlaps "one" and "two"; "zero" overlaps nothing.
    VRegTable table = emptyTable();
    addEntry(table, RegType::V, 2, "zero", fixedAt(0));
    addEntry(table, RegType::V, 2, "one", fixedAt(4));
    addEntry(table, RegType::V, 2, "two", fixedAt(6));
    addEntry(table, RegType::V, 4, "last", fixedAt(5));
    addAllLive(table);
    VRegAllocationFailure failure = failureOf(table);
    expectFailure(failure, Category::PinnedConflict, 3, RegType::V, 1);
    EXPECT_EQ(failure.text, "fixed VRegs last and one overlap in a required coexistence range");
    table.entries[3].constraint = fixedAt(7);
    expectFailure(failureOf(table), Category::PinnedConflict, 3, RegType::V, 2);
}

TEST(VRegPlacementTest, FixedSgprEntriesConflictWithEachOther) {
    // "a" (s2-s3) and "b" (s3-s4) overlap. "v" (v3-v4) starts where "b" does and has the lowest
    // id, but its registers are VGPRs: it is no blocker.
    VRegTable table = emptyTable();
    addEntry(table, RegType::V, 2, "v", fixedAt(3));
    addEntry(table, RegType::S, 2, "a", fixedAt(2));
    addEntry(table, RegType::S, 2, "b", fixedAt(3));
    addAllLive(table);
    VRegAllocationFailure failure = failureOf(table);
    expectFailure(failure, Category::PinnedConflict, 2, RegType::S, 1);
    EXPECT_EQ(failure.text, "fixed VRegs b and a overlap in a required coexistence range");
    table.entries[2].constraint = fixedAt(4);
    EXPECT_EQ(problemOf(table).fixed, (std::vector<VRegAssignment>{{0, 3}, {1, 2}, {2, 4}}));
}

TEST(VRegPlacementTest, PinnedConflictsAreJudgedOnTheConflictingParts) {
    // A (v0-v3) and B (v2-v5) overlap as wholes. Only one part of each holds a value while the
    // other's does: A[aOffset, +2) and B[bOffset, +2).
    const auto planned = [](uint32_t aOffset, uint32_t bOffset) {
        VRegTable table = emptyTable();
        addEntry(table, RegType::V, 4, "A", fixedAt(0));
        addEntry(table, RegType::V, 4, "B", fixedAt(2));
        addBlock(table, "label_b0", {});
        addPoint(table, 0, {writes(0, aOffset, 2)},
                 {writes(0, aOffset + 1, 1), writes(0, aOffset, 1)});
        addPoint(table, 0, {writes(1, bOffset, 2)},
                 {writes(1, bOffset + 1, 1), writes(1, bOffset, 1)});
        addPoint(table, 0, {reads(0, aOffset, 2), reads(1, bOffset, 2)},
                 {reads(1, bOffset, 1), reads(0, aOffset, 1), reads(0, aOffset + 1, 1),
                  reads(1, bOffset + 1, 1)});
        return table;
    };
    // v0-v1 and v4-v5. With the offsets of the two parts exchanged, both would be at v2-v3.
    EXPECT_EQ(problemOf(planned(0, 2)).fixed, (std::vector<VRegAssignment>{{0, 0}, {1, 2}}));
    // v2-v3 and v2-v3.
    expectFailure(failureOf(planned(2, 0)), Category::PinnedConflict, 1, RegType::V, 0);
    // v0-v1 and v2-v3: they touch.
    EXPECT_FALSE(problemOf(planned(0, 0)).conflicts.empty());
}

TEST(VRegPlacementTest, PressureIsCheckedLast) {
    // Instruction 0 writes A and B, instruction 1 reads them and writes S and T, instruction 2
    // reads S and T: 6 VGPRs first hold values at instruction 0, 3 SGPRs at instruction 1, above a
    // budget of 4 and 2. B, of the same size as S, is checked first among the entries without
    // fixed start.
    VRegTable table = emptyTable(4, 2);
    addEntry(table, RegType::V, 4, "A");
    addEntry(table, RegType::V, 2, "B", endingAt(1));
    addEntry(table, RegType::S, 2, "S");
    addEntry(table, RegType::S, 1, "T");
    addBlock(table, "label_b0", {});
    addPoint(table, 0, {writes(0, 0, 4), writes(1, 0, 2)},
             {writes(1, 1, 1), writes(1, 0, 1), writes(0, 0, 4)});
    addPoint(table, 0, {reads(0, 0, 4), reads(1, 0, 2), writes(2, 0, 2), writes(3, 0, 1)},
             {writes(3, 0, 1), writes(2, 1, 1), writes(2, 0, 1), reads(1, 0, 1), reads(1, 1, 1),
              reads(0, 0, 4)});
    addPoint(table, 0, {reads(2, 0, 2), reads(3, 0, 1)},
             {reads(3, 0, 1), reads(2, 1, 1), reads(2, 0, 1)});
    expectFailure(failureOf(table), Category::EndExclusiveUnsatisfied, 1, RegType::V);
    table.entries[1].constraint = fixedAt(3);
    expectFailure(failureOf(table), Category::EndExclusiveUnsatisfied, 1, RegType::V);
    table.entries[1].constraint = VRegConstraint{};
    VRegAllocationFailure failure = failureOf(table);
    expectFailure(failure, Category::PressureLowerBoundExceedsBudget, std::nullopt, RegType::V);
    EXPECT_EQ(failure.location, (VRegFailureLocation{0, 0, 0}));
    table.vgprBudget = 6;
    failure = failureOf(table);
    expectFailure(failure, Category::PressureLowerBoundExceedsBudget, std::nullopt, RegType::S);
    EXPECT_EQ(failure.location, (VRegFailureLocation{1, 0, 1}));
    table.sgprBudget = 3;
    const VRegPlacementProblem problem = problemOf(table);
    EXPECT_EQ(problem.vgprPressure, 6U);
    EXPECT_EQ(problem.sgprPressure, 3U);
}

}  // namespace
