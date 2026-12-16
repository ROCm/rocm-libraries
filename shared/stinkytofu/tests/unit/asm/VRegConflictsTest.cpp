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
#include <vector>

#include "stinkytofu/ir/asm/VRegTable.hpp"
#include "stinkytofu/transforms/asm/VRegAnalysis.hpp"

using namespace stinkytofu;

namespace {

// The tables below state every analyzed point's uses (normalized: one use per part) and its
// operand spans (as written) as different lists, so that a test fails if the two are mixed up.
// The uses are what the operand spans normalize to, as a producer derives them.

VRegUse reads(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, true, false};
}

VRegUse writes(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, false, true};
}

void addEntry(VRegTable& table, RegType type, uint32_t size, const std::string& name,
              bool preloaded = false) {
    uint32_t base = 0;
    for (const VRegEntry& other : table.entries)
        if (other.type == type) base = other.base + other.size;
    VRegEntry entry{type, base, size, name, {}};
    entry.constraint.preloaded = preloaded;
    table.entries.push_back(entry);
}

void addBlock(VRegTable& table, const std::string& label, std::vector<uint32_t> successors) {
    table.blocks.push_back(VRegBlock{label, std::move(successors)});
}

void addPoint(VRegTable& table, uint32_t block, std::vector<VRegUse> uses,
              std::vector<VRegUse> operandSpans) {
    VRegPoint point;
    point.analyzed = true;
    point.block = block;
    point.instructions = 1;
    point.uses = std::move(uses);
    point.operandSpans = std::move(operandSpans);
    table.points.push_back(std::move(point));
}

/// The analyses up to analyzeVRegConflicts.
struct Analysis {
    VRegControlFlow flow;
    VRegLiveness liveness;
    VRegConflicts conflicts;
};

/// Runs the analyses on `table` into `out` and returns whether all succeeded.
bool analyze(const VRegTable& table, Analysis& out) {
    if (const auto error = buildVRegControlFlow(table, out.flow)) {
        ADD_FAILURE() << *error;
        return false;
    }
    if (const auto error = analyzeVRegLiveness(table, out.flow, out.liveness)) {
        ADD_FAILURE() << error->text;
        return false;
    }
    if (const auto error = analyzeVRegConflicts(table, out.flow, out.liveness, out.conflicts)) {
        ADD_FAILURE() << *error;
        return false;
    }
    return true;
}

VRegConflictEdge edge(VRegSpan left, VRegSpan right) {
    return VRegConflictEdge{left, right};
}

std::vector<VRegSpan> spans(std::vector<VRegSpan> list) {
    return list;
}

/// Block 0 writes A (2 VGPRs) and B (1 VGPR) at instruction 0; block 1 reads both and writes S (1
/// SGPR) at instruction 1. The VGPR peak, 3, is reached by four groups: instruction 0, then
/// instruction 1, the live_out of block 0 and the live_in of block 1.
VRegTable equalWidths() {
    VRegTable table;
    addEntry(table, RegType::V, 2, "A");
    addEntry(table, RegType::V, 1, "B");
    addEntry(table, RegType::S, 1, "S");
    addBlock(table, "label_b0", {1});
    addBlock(table, "label_b1", {});
    addPoint(table, 0, {writes(0, 0, 2), writes(1, 0, 1)},
             {writes(1, 0, 1), writes(0, 0, 1), writes(0, 1, 1)});
    addPoint(table, 1, {reads(0, 0, 2), reads(1, 0, 1), writes(2, 0, 1)},
             {reads(0, 1, 1), reads(0, 0, 1), reads(1, 0, 1), writes(2, 0, 1)});
    return table;
}

TEST(VRegConflictsTest, GroupsAreInstructionsThenBlockBoundaries) {
    // Block 1 cannot be reached: its instruction (ordinal 1) has no group, but it is counted in
    // the boundary positions, which start at 3.
    VRegTable table;
    addEntry(table, RegType::V, 2, "A");
    addEntry(table, RegType::S, 1, "S");
    addBlock(table, "label_b0", {2});
    addBlock(table, "label_b1", {2});
    addBlock(table, "label_b2", {});
    addPoint(table, 0, {writes(0, 0, 2)}, {writes(0, 0, 1), writes(0, 1, 1)});
    table.points.push_back(VRegPoint{false, 0, 1, {}, {}});  // the branch
    addPoint(table, 1, {writes(1, 0, 1)}, {writes(1, 0, 1), writes(1, 0, 1)});
    addPoint(table, 2, {reads(0, 0, 2), writes(1, 0, 1)},
             {writes(1, 0, 1), reads(0, 1, 1), reads(0, 0, 1)});
    Analysis analysis;
    ASSERT_TRUE(analyze(table, analysis));
    // A copy: the groups name their sets, they do not point into the liveness.
    const std::vector<VRegGroup> groups = analysis.conflicts.groups;
    analysis.conflicts = VRegConflicts{};
    ASSERT_EQ(groups.size(), 8u);
    struct Expected {
        VRegGroupSource source;
        uint32_t position;
        uint32_t block;
        std::optional<uint32_t> index;
        const VRegRangeSet* registers;
    };
    const VRegLiveness& live = analysis.liveness;
    const std::vector<Expected> expected{
        {VRegGroupSource::LiveDuring, 0, 0, 0, &live.instructions[0].liveDuring},
        {VRegGroupSource::LiveDuring, 2, 2, 0, &live.instructions[1].liveDuring},
        {VRegGroupSource::LiveIn, 3, 0, std::nullopt, &live.blocks[0].liveIn},
        {VRegGroupSource::LiveOut, 4, 0, std::nullopt, &live.blocks[0].liveOut},
        {VRegGroupSource::LiveIn, 5, 1, std::nullopt, &live.blocks[1].liveIn},
        {VRegGroupSource::LiveOut, 6, 1, std::nullopt, &live.blocks[1].liveOut},
        {VRegGroupSource::LiveIn, 7, 2, std::nullopt, &live.blocks[2].liveIn},
        {VRegGroupSource::LiveOut, 8, 2, std::nullopt, &live.blocks[2].liveOut},
    };
    for (size_t g = 0; g < groups.size(); ++g) {
        EXPECT_EQ(groups[g].source, expected[g].source) << "group " << g;
        EXPECT_EQ(groups[g].position, expected[g].position) << "group " << g;
        EXPECT_EQ(groups[g].block, expected[g].block) << "group " << g;
        EXPECT_EQ(groups[g].index, expected[g].index) << "group " << g;
        EXPECT_EQ(&vregGroupRegisters(live, groups[g]), expected[g].registers) << "group " << g;
    }
    EXPECT_EQ(groups[1].row, 1u);
    // The sets themselves: A is written at ordinal 0 and read at ordinal 2.
    EXPECT_EQ(vregGroupRegisters(live, groups[3]).intervals(),
              (std::vector<VRegInterval>{{0, 0, 2}}));
    EXPECT_EQ(vregGroupRegisters(live, groups[1]).intervals(),
              (std::vector<VRegInterval>{{0, 0, 2}, {1, 0, 1}}));
    EXPECT_STREQ(vregGroupSourceName(groups[0].source), "instruction live_during");
    EXPECT_STREQ(vregGroupSourceName(groups[2].source), "block live_in");
    EXPECT_STREQ(vregGroupSourceName(groups[3].source), "block live_out");
}

TEST(VRegConflictsTest, PeakIsTheFirstGroupThatReachesIt) {
    const VRegTable table = equalWidths();
    Analysis analysis;
    ASSERT_TRUE(analyze(table, analysis));
    const VRegConflicts& conflicts = analysis.conflicts;
    ASSERT_EQ(conflicts.groups.size(), 6u);
    EXPECT_EQ(conflicts.vgprPressure.width, 3u);
    EXPECT_EQ(conflicts.vgprPressure.group, std::optional<uint32_t>(0));
    // The canonical parts: the two operands A[0,1) and A[1,2) are one part.
    EXPECT_EQ(conflicts.vgprPressure.activeSpans, spans({{0, 0, 2}, {1, 0, 1}}));
    EXPECT_EQ(conflicts.sgprPressure.width, 1u);
    EXPECT_EQ(conflicts.sgprPressure.group, std::optional<uint32_t>(1));
    EXPECT_EQ(conflicts.sgprPressure.activeSpans, spans({{2, 0, 1}}));
}

TEST(VRegConflictsTest, NoGroupHoldsRegistersOfAType) {
    VRegTable table;
    addEntry(table, RegType::V, 1, "A");
    addBlock(table, "label_b0", {});
    addPoint(table, 0, {writes(0, 0, 1)}, {writes(0, 0, 1), writes(0, 0, 1)});
    Analysis analysis;
    ASSERT_TRUE(analyze(table, analysis));
    EXPECT_EQ(analysis.conflicts.vgprPressure.width, 1u);
    EXPECT_EQ(analysis.conflicts.sgprPressure.width, 0u);
    EXPECT_FALSE(analysis.conflicts.sgprPressure.group.has_value());
    EXPECT_TRUE(analysis.conflicts.sgprPressure.activeSpans.empty());
    EXPECT_FALSE(checkVRegPressure(table, analysis.conflicts, VRegBudget{1, 0}).has_value());
}

TEST(VRegConflictsTest, PressureFailureChecksVgprsBeforeSgprs) {
    const VRegTable table = equalWidths();
    Analysis analysis;
    ASSERT_TRUE(analyze(table, analysis));
    const VRegConflicts& conflicts = analysis.conflicts;
    // A peak equal to its bound fits.
    EXPECT_FALSE(checkVRegPressure(table, conflicts, VRegBudget{3, 1}).has_value());
    EXPECT_FALSE(checkVRegPressure(table, conflicts, VRegBudget{}).has_value());
    const std::string vgprText =
        "VGPR pressure lower bound 3 exceeds compilation budget 2 at position 0 (block 0 "
        "'label_b0', instruction 0): instruction live_during subrange union exceeds budget: "
        "A[0,2), B[0,1)";
    for (const VRegBudget budget : {VRegBudget{2, 1}, VRegBudget{2, 0}}) {
        const auto failure = checkVRegPressure(table, conflicts, budget);
        ASSERT_TRUE(failure.has_value());
        EXPECT_EQ(failure->category,
                  VRegAllocationFailureCategory::PressureLowerBoundExceedsBudget);
        EXPECT_EQ(failure->type, RegType::V);
        EXPECT_EQ(failure->width, 3u);
        EXPECT_EQ(failure->limit, 2u);
        EXPECT_EQ(failure->group, 0u);
        EXPECT_EQ(failure->activeSpans, spans({{0, 0, 2}, {1, 0, 1}}));
        EXPECT_EQ(failure->text, vgprText);
    }
    const auto failure = checkVRegPressure(table, conflicts, VRegBudget{3, 0});
    ASSERT_TRUE(failure.has_value());
    EXPECT_EQ(failure->type, RegType::S);
    EXPECT_EQ(failure->width, 1u);
    EXPECT_EQ(failure->limit, 0u);
    EXPECT_EQ(failure->group, 1u);
    EXPECT_EQ(failure->activeSpans, spans({{2, 0, 1}}));
    EXPECT_EQ(failure->text,
              "SGPR pressure lower bound 1 exceeds compilation budget 0 at position 1 (block 1 "
              "'label_b1', instruction 0): instruction live_during subrange union exceeds budget: "
              "S[0,1)");
}

TEST(VRegConflictsTest, BlockBoundaryCanHoldThePeakAndGiveTheOnlyEdge) {
    // Block 0 has no analyzed instruction and branches to blocks 1 and 2, which read one of the
    // preloaded A and B each: only the live_in and live_out of block 0 hold both.
    VRegTable table;
    addEntry(table, RegType::V, 1, "A", true);
    addEntry(table, RegType::V, 1, "B", true);
    addBlock(table, "label_b0", {1, 2});
    addBlock(table, "label_b1", {});
    addBlock(table, "label_b2", {});
    table.points.push_back(VRegPoint{false, 0, 1, {}, {}});  // the branch
    addPoint(table, 1, {reads(0, 0, 1)}, {reads(0, 0, 1), reads(0, 0, 1)});
    addPoint(table, 2, {reads(1, 0, 1)}, {reads(1, 0, 1), reads(1, 0, 1)});
    Analysis analysis;
    ASSERT_TRUE(analyze(table, analysis));
    const VRegConflicts& conflicts = analysis.conflicts;
    EXPECT_EQ(conflicts.vgprPressure.width, 2u);
    EXPECT_EQ(conflicts.vgprPressure.group, std::optional<uint32_t>(2));
    EXPECT_EQ(conflicts.edges, std::vector<VRegConflictEdge>{edge({0, 0, 1}, {1, 0, 1})});
    EXPECT_EQ(conflicts.edgesFromGroups, 1u);
    const auto failure = checkVRegPressure(table, conflicts, VRegBudget{1, 106});
    ASSERT_TRUE(failure.has_value());
    EXPECT_EQ(failure->group, 2u);
    EXPECT_EQ(failure->text,
              "VGPR pressure lower bound 2 exceeds compilation budget 1 at position 2 (block 0 "
              "'label_b0'): block live_in subrange union exceeds budget: A[0,1), B[0,1)");
}

TEST(VRegConflictsTest, PartsOfOneEntryAndOfDifferentTypesGiveNoEdge) {
    // A[0,1), A[2,3) and S[0,2) are live together, and the reading instruction names all three.
    VRegTable table;
    addEntry(table, RegType::V, 4, "A");
    addEntry(table, RegType::S, 2, "S");
    addBlock(table, "label_b0", {});
    addPoint(table, 0, {writes(0, 0, 1), writes(0, 2, 1)},
             {writes(0, 2, 1), writes(0, 0, 1), writes(0, 2, 1)});
    addPoint(table, 0, {writes(1, 0, 2)}, {writes(1, 0, 1), writes(1, 1, 1)});
    addPoint(table, 0, {reads(0, 0, 1), reads(0, 2, 1), reads(1, 0, 2)},
             {reads(1, 0, 2), reads(0, 2, 1), reads(0, 0, 1)});
    Analysis analysis;
    ASSERT_TRUE(analyze(table, analysis));
    EXPECT_FALSE(analysis.liveness.coexistence.empty());  // the cross-type pairs
    EXPECT_TRUE(analysis.conflicts.edges.empty());
    EXPECT_EQ(analysis.conflicts.edgesFromGroups, 0u);
    EXPECT_EQ(analysis.conflicts.edgeDegree, (std::vector<uint32_t>{0, 0}));
    EXPECT_EQ(analysis.conflicts.neighbourCount, (std::vector<uint32_t>{0, 0}));
    EXPECT_EQ(analysis.conflicts.vgprPressure.width, 2u);
    EXPECT_EQ(analysis.conflicts.sgprPressure.width, 2u);
}

TEST(VRegConflictsTest, CoexistenceKeepsOperandsAsWrittenAndEdgesAreCountedOnce) {
    // While A[0,2) and B are live (instructions 1 to 3, one part each), instruction 1 names A[0,1)
    // and instruction 2 names A[0,1) and A[1,2): those pairs are edges besides (A[0,2), B). The
    // groups of instructions 1 to 3 and the coexistence pair of instruction 3 all give
    // (A[0,2), B), and instructions 1 and 2 both give (A[0,1), B); each is one edge.
    VRegTable table;
    addEntry(table, RegType::V, 2, "A");
    addEntry(table, RegType::V, 1, "B");
    addBlock(table, "label_b0", {});
    addPoint(table, 0, {writes(0, 0, 2)}, {writes(0, 0, 1), writes(0, 1, 1)});
    addPoint(table, 0, {reads(0, 0, 1), writes(1, 0, 1)}, {writes(1, 0, 1), reads(0, 0, 1)});
    addPoint(table, 0, {reads(0, 0, 2), reads(1, 0, 1)},
             {reads(0, 0, 1), reads(0, 1, 1), reads(1, 0, 1)});
    addPoint(table, 0, {reads(0, 0, 2), reads(1, 0, 1)}, {reads(1, 0, 1), reads(0, 0, 2)});
    Analysis analysis;
    ASSERT_TRUE(analyze(table, analysis));
    const VRegConflicts& conflicts = analysis.conflicts;
    EXPECT_EQ(conflicts.edges,
              (std::vector<VRegConflictEdge>{edge({0, 0, 1}, {1, 0, 1}), edge({0, 0, 2}, {1, 0, 1}),
                                             edge({0, 1, 1}, {1, 0, 1})}));
    EXPECT_EQ(conflicts.edgesFromGroups, 1u);
    EXPECT_EQ(conflicts.edgeDegree, (std::vector<uint32_t>{3, 3}));
    EXPECT_EQ(conflicts.neighbourCount, (std::vector<uint32_t>{1, 1}));
}

TEST(VRegConflictsTest, BlockBoundariesGiveEdgesNoInstructionGives) {
    // Block 0: instruction 0 writes A[0,4); instruction 1 reads A[2,4) and writes B. Block 1:
    // instruction 2 reads B and writes A[2,4); instruction 3 reads A[0,4). The groups of
    // instructions 1 and 2 hold A[0,4) and B; only the boundary between the blocks holds A[0,2)
    // and B, with A[2,4) dead there.
    VRegTable table;
    addEntry(table, RegType::V, 4, "A");
    addEntry(table, RegType::V, 1, "B");
    addBlock(table, "label_b0", {1});
    addBlock(table, "label_b1", {});
    addPoint(table, 0, {writes(0, 0, 4)}, {writes(0, 0, 2), writes(0, 2, 2)});
    addPoint(table, 0, {reads(0, 2, 2), writes(1, 0, 1)},
             {reads(0, 2, 1), reads(0, 3, 1), writes(1, 0, 1)});
    addPoint(table, 1, {reads(1, 0, 1), writes(0, 2, 2)}, {writes(0, 2, 2), reads(1, 0, 1)});
    addPoint(table, 1, {reads(0, 0, 4)}, {reads(0, 0, 2), reads(0, 2, 2)});
    Analysis analysis;
    ASSERT_TRUE(analyze(table, analysis));
    const VRegConflicts& conflicts = analysis.conflicts;
    for (const VRegInstructionLiveness& row : analysis.liveness.instructions)
        for (const VRegInterval& interval : row.liveDuring)
            EXPECT_FALSE(interval.vreg == 0 && interval.lo == 0 && interval.hi == 2);
    EXPECT_EQ(analysis.liveness.blocks[0].liveOut.intervals(),
              (std::vector<VRegInterval>{{0, 0, 2}, {1, 0, 1}}));
    EXPECT_EQ(conflicts.edges,
              (std::vector<VRegConflictEdge>{edge({0, 0, 2}, {1, 0, 1}), edge({0, 0, 4}, {1, 0, 1}),
                                             edge({0, 2, 1}, {1, 0, 1}), edge({0, 2, 2}, {1, 0, 1}),
                                             edge({0, 3, 1}, {1, 0, 1})}));
    EXPECT_EQ(conflicts.edgesFromGroups, 2u);
    EXPECT_EQ(conflicts.edgeDegree, (std::vector<uint32_t>{5, 5}));
    EXPECT_EQ(conflicts.neighbourCount, (std::vector<uint32_t>{1, 1}));
}

TEST(VRegConflictsTest, DegreesCountEdgesAndNeighbours) {
    // A (2), B, C: VGPRs; S, T: SGPRs. A, B and C are live together at instruction 2, which names
    // A[0,1) and A[1,2) as two operands; S and T from instruction 1 to 3.
    VRegTable table;
    addEntry(table, RegType::V, 2, "A");
    addEntry(table, RegType::V, 1, "B");
    addEntry(table, RegType::V, 1, "C");
    addEntry(table, RegType::S, 1, "S");
    addEntry(table, RegType::S, 1, "T");
    addBlock(table, "label_b0", {});
    addPoint(table, 0, {writes(0, 0, 2), writes(3, 0, 1)},
             {writes(0, 0, 1), writes(0, 1, 1), writes(3, 0, 1)});
    addPoint(table, 0, {writes(1, 0, 1), writes(4, 0, 1)}, {writes(4, 0, 1), writes(1, 0, 1)});
    addPoint(table, 0, {reads(0, 0, 2), reads(1, 0, 1), writes(2, 0, 1)},
             {reads(0, 0, 1), reads(0, 1, 1), reads(1, 0, 1), writes(2, 0, 1)});
    addPoint(table, 0, {reads(2, 0, 1), reads(3, 0, 1), reads(4, 0, 1)},
             {reads(4, 0, 1), reads(3, 0, 1), reads(2, 0, 1), reads(3, 0, 1)});
    Analysis analysis;
    ASSERT_TRUE(analyze(table, analysis));
    const VRegConflicts& conflicts = analysis.conflicts;
    EXPECT_EQ(conflicts.edges, (std::vector<VRegConflictEdge>{
                                   edge({0, 0, 1}, {1, 0, 1}), edge({0, 0, 1}, {2, 0, 1}),
                                   edge({0, 0, 2}, {1, 0, 1}), edge({0, 0, 2}, {2, 0, 1}),
                                   edge({0, 1, 1}, {1, 0, 1}), edge({0, 1, 1}, {2, 0, 1}),
                                   edge({1, 0, 1}, {2, 0, 1}), edge({3, 0, 1}, {4, 0, 1})}));
    EXPECT_EQ(conflicts.edgesFromGroups, 4u);
    EXPECT_EQ(conflicts.edgeDegree, (std::vector<uint32_t>{6, 4, 4, 1, 1}));
    EXPECT_EQ(conflicts.neighbourCount, (std::vector<uint32_t>{2, 2, 2, 1, 1}));
    EXPECT_EQ(conflicts.vgprPressure.width, 4u);
    EXPECT_EQ(conflicts.vgprPressure.group, std::optional<uint32_t>(2));
    EXPECT_EQ(conflicts.sgprPressure.width, 2u);
    EXPECT_EQ(conflicts.sgprPressure.group, std::optional<uint32_t>(1));
}

TEST(VRegConflictsTest, PressureFailureNamesThePeakNotTheFirstGroupAboveTheBound) {
    // VGPR widths 2, 3, 4, 1 and SGPR widths 1, 2, 2, 2 at instructions 0 to 3. With bounds 2
    // and 0, instruction 1 and instruction 0 are the first groups above them; the failure names
    // the groups of the peaks, instruction 2 and instruction 1.
    VRegTable table;
    addEntry(table, RegType::V, 2, "A");
    addEntry(table, RegType::V, 1, "B");
    addEntry(table, RegType::V, 1, "C");
    addEntry(table, RegType::S, 1, "S");
    addEntry(table, RegType::S, 1, "T");
    addBlock(table, "label_b0", {});
    addPoint(table, 0, {writes(0, 0, 2), writes(3, 0, 1)},
             {writes(0, 0, 1), writes(0, 1, 1), writes(3, 0, 1)});
    addPoint(table, 0, {writes(1, 0, 1), writes(4, 0, 1)}, {writes(4, 0, 1), writes(1, 0, 1)});
    addPoint(table, 0, {reads(0, 0, 2), reads(1, 0, 1), writes(2, 0, 1)},
             {reads(0, 0, 1), reads(0, 1, 1), reads(1, 0, 1), writes(2, 0, 1)});
    addPoint(table, 0, {reads(2, 0, 1), reads(3, 0, 1), reads(4, 0, 1)},
             {reads(4, 0, 1), reads(3, 0, 1), reads(2, 0, 1), reads(3, 0, 1)});
    Analysis analysis;
    ASSERT_TRUE(analyze(table, analysis));
    const VRegConflicts& conflicts = analysis.conflicts;
    const auto vgpr = checkVRegPressure(table, conflicts, VRegBudget{2, 1});
    ASSERT_TRUE(vgpr.has_value());
    EXPECT_EQ(vgpr->type, RegType::V);
    EXPECT_EQ(vgpr->width, 4u);
    EXPECT_EQ(vgpr->group, 2u);
    EXPECT_EQ(vgpr->text,
              "VGPR pressure lower bound 4 exceeds compilation budget 2 at position 2 (block 0 "
              "'label_b0', instruction 2): instruction live_during subrange union exceeds budget: "
              "A[0,2), B[0,1), C[0,1)");
    const auto sgpr = checkVRegPressure(table, conflicts, VRegBudget{4, 0});
    ASSERT_TRUE(sgpr.has_value());
    EXPECT_EQ(sgpr->type, RegType::S);
    EXPECT_EQ(sgpr->width, 2u);
    EXPECT_EQ(sgpr->group, 1u);
    EXPECT_EQ(sgpr->text,
              "SGPR pressure lower bound 2 exceeds compilation budget 0 at position 1 (block 0 "
              "'label_b0', instruction 1): instruction live_during subrange union exceeds budget: "
              "S[0,1), T[0,1)");
}

TEST(VRegConflictsTest, BudgetIsTheTablesOrTheLimitsInManualMode) {
    VRegTable table;
    VRegBudget budget{7, 7};
    EXPECT_EQ(resolveVRegBudget(table, budget), "auto placement requires a budget");
    table.mode = "manual";
    ASSERT_FALSE(resolveVRegBudget(table, budget).has_value());
    EXPECT_EQ(budget.vgpr, 1024u);
    EXPECT_EQ(budget.sgpr, 106u);
    for (const std::string mode : {"auto", "manual"}) {
        table.mode = mode;
        table.vgprBudget = 1024;
        table.sgprBudget = 104;
        ASSERT_FALSE(resolveVRegBudget(table, budget).has_value()) << mode;
        EXPECT_EQ(budget.vgpr, 1024u) << mode;
        EXPECT_EQ(budget.sgpr, 104u) << mode;
        table.sgprBudget = 0;
        EXPECT_EQ(resolveVRegBudget(table, budget),
                  "the budget sets the VGPR bound but not the SGPR bound")
            << mode;
        table.vgprBudget = 0;
        table.sgprBudget = 1;
        EXPECT_EQ(resolveVRegBudget(table, budget),
                  "the budget sets the SGPR bound but not the VGPR bound")
            << mode;
        table.vgprBudget = 1025;
        table.sgprBudget = 107;
        EXPECT_EQ(resolveVRegBudget(table, budget),
                  "VGPR budget 1025 exceeds the gfx1250 limit 1024")
            << mode;
        table.vgprBudget = 1;
        EXPECT_EQ(resolveVRegBudget(table, budget), "SGPR budget 107 exceeds the gfx1250 limit 106")
            << mode;
    }
}

TEST(VRegConflictsTest, EntryOfAnotherTypeIsReported) {
    VRegTable table = equalWidths();
    table.entries[1].type = RegType::UNKNOWN;
    VRegControlFlow flow;
    VRegLiveness liveness;
    ASSERT_FALSE(buildVRegControlFlow(table, flow).has_value());
    ASSERT_FALSE(analyzeVRegLiveness(table, flow, liveness).has_value());
    VRegConflicts out;
    out.edgesFromGroups = 7;
    const auto error = analyzeVRegConflicts(table, flow, liveness, out);
    ASSERT_TRUE(error.has_value());
    EXPECT_EQ(*error, "VReg B is neither a V nor an S register");
    EXPECT_TRUE(out.groups.empty());
    EXPECT_EQ(out.edgesFromGroups, 0u);
}

}  // namespace
