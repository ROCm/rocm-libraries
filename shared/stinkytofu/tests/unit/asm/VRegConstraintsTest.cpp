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

using namespace stinkytofu;

namespace {

// The tables below state every analyzed point's uses (normalized) and its operand spans (as
// written) as different lists wherever the two differ, so that a test fails if
// analyzeVRegConstraints, which reads only the operand spans, read the uses instead. The uses are
// those daedalus derives from a reg_uses annotation whose operands have no operand role: a part
// several operands name appears once, and parts with the same access that touch are one use. (A
// GFX instruction gives each operand its own role, so its operands that touch stay two uses.)

VRegUse reads(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, true, false};
}

VRegUse writes(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, false, true};
}

VRegConstraint congruence(uint32_t alignment, uint32_t residue) {
    VRegConstraint constraint;
    constraint.alignment = alignment;
    constraint.residue = residue;
    return constraint;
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

/// Appends an analyzed point with `uses` and, as written, `operandSpans`.
void addPoint(VRegTable& table, std::vector<VRegUse> uses, std::vector<VRegUse> operandSpans) {
    VRegPoint point;
    point.analyzed = true;
    point.instructions = 1;
    point.uses = std::move(uses);
    point.operandSpans = std::move(operandSpans);
    table.points.push_back(std::move(point));
}

/// A table of two V entries of 4 registers, "A" and "B", with one analyzed point that writes
/// A[0,2) through two 1-register operands and a register of B, so that a test can break entry 1
/// and check that the failure names it. As written, the point requires no alignment; the use
/// A[0,2) the two operands normalize to (see above) would require an even start of A.
VRegTable twoEntries() {
    VRegTable table;
    table.entries.push_back(VRegEntry{RegType::V, 0, 4, "A", {}});
    table.entries.push_back(VRegEntry{RegType::V, 4, 4, "B", {}});
    addPoint(table, {writes(0, 0, 2), writes(1, 0, 1)},
             {writes(0, 0, 1), writes(0, 1, 1), writes(1, 0, 1)});
    return table;
}

void addRequirement(VRegTable& table, VRegSpan span, VRegConstraint constraint) {
    table.requirements.push_back(VRegRequirement{span, constraint});
}

/// Runs analyzeVRegConstraints on `table`, expects it to fail for entry `vreg` with `kind` and to
/// leave its result empty, and returns the failure's text.
std::string expectFailure(const VRegTable& table, uint32_t vreg, VRegConstraintErrorKind kind) {
    VRegConstraints out;
    out.merged.push_back(VRegConstraint{});
    const std::optional<VRegConstraintFailure> failure = analyzeVRegConstraints(table, out);
    EXPECT_TRUE(failure.has_value());
    if (!failure) return "";
    EXPECT_EQ(failure->vreg, vreg) << failure->text;
    EXPECT_EQ(failure->kind, kind) << failure->text;
    EXPECT_TRUE(out.authoredAndWidth.empty());
    EXPECT_TRUE(out.merged.empty());
    return failure->text;
}

TEST(VRegConstraintsTest, MergeCombinesEveryField) {
    VRegConstraint left = congruence(4, 1);
    left.endExclusive = 100;
    left.preloaded = true;
    left.nonspillable = false;
    VRegConstraint right = congruence(6, 3);
    right.endExclusive = 64;
    right.singleSegment = true;
    right.nonspillable = false;
    VRegConstraint out;
    ASSERT_FALSE(mergeVRegConstraints(left, right, out).has_value());
    EXPECT_EQ(out.alignment, 12u);
    EXPECT_EQ(out.residue, 9u);
    EXPECT_EQ(out.endExclusive, std::optional<uint32_t>(64));
    EXPECT_TRUE(out.preloaded);
    EXPECT_TRUE(out.singleSegment);
    EXPECT_FALSE(out.nonspillable);
    EXPECT_FALSE(out.fixedStart.has_value());
}

TEST(VRegConstraintsTest, MergeAlignmentOfExactlyThirtyTwoBits) {
    VRegConstraint out;
    ASSERT_FALSE(mergeVRegConstraints(congruence(65537, 0), congruence(65535, 1), out).has_value());
    EXPECT_EQ(out.alignment, UINT32_MAX);
    EXPECT_EQ(out.residue, 2147516416u);
}

TEST(VRegConstraintsTest, MergeFailureKindsLeaveOutUnchanged) {
    struct Case {
        VRegConstraint left;
        VRegConstraint right;
        VRegConstraintErrorKind kind;
    };
    VRegConstraint fixedFiveOn20Bits = congruence(1u << 20u, 5);
    fixedFiveOn20Bits.fixedStart = 5;
    VRegConstraint fixedFiveEndFive = fixedFiveOn20Bits;
    fixedFiveEndFive.endExclusive = 5;
    const std::vector<Case> cases = {
        {congruence(0, 0), VRegConstraint{}, VRegConstraintErrorKind::Malformed},
        {VRegConstraint{}, congruence(2, 2), VRegConstraintErrorKind::Malformed},
        {fixedAt(4), fixedAt(8), VRegConstraintErrorKind::ConflictingFixedStarts},
        {congruence(4, 0), congruence(2, 1), VRegConstraintErrorKind::IncompatibleCongruences},
        {fixedAt(3), congruence(2, 0), VRegConstraintErrorKind::FixedStartOffCongruence},
        {fixedAt(10), endingAt(10), VRegConstraintErrorKind::FixedStartNotBelowEnd},
        {fixedAt(0), endingAt(0), VRegConstraintErrorKind::FixedStartNotBelowEnd},
        {congruence(1u << 20u, 0), congruence((1u << 20u) - 1, 0),
         VRegConstraintErrorKind::AlignmentOverflow},
        {congruence(65537, 0), congruence(65536, 1), VRegConstraintErrorKind::AlignmentOverflow},
        // A fixed start is checked against the combined congruence before its alignment's width.
        {fixedFiveOn20Bits, congruence((1u << 20u) - 1, 0),
         VRegConstraintErrorKind::FixedStartOffCongruence},
        {fixedFiveEndFive, congruence((1u << 20u) - 1, 5),
         VRegConstraintErrorKind::FixedStartNotBelowEnd},
        {fixedFiveOn20Bits, congruence((1u << 20u) - 1, 5),
         VRegConstraintErrorKind::AlignmentOverflow},
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        VRegConstraint out = congruence(7, 3);
        const std::optional<VRegConstraintError> error =
            mergeVRegConstraints(cases[i].left, cases[i].right, out);
        ASSERT_TRUE(error.has_value()) << "case " << i;
        EXPECT_EQ(error->kind, cases[i].kind) << "case " << i << ": " << error->text;
        EXPECT_EQ(out, congruence(7, 3)) << "case " << i;
    }
}

TEST(VRegConstraintsTest, AnalysisCombinesWidthsThenRequirements) {
    VRegTable table = twoEntries();
    table.entries[1].type = RegType::S;
    addPoint(table, {reads(0, 1, 2), reads(1, 1, 3)}, {reads(0, 1, 2), reads(1, 1, 3)});
    addRequirement(table, {0, 0, 1}, endingAt(64));
    VRegConstraints out;
    ASSERT_FALSE(analyzeVRegConstraints(table, out).has_value());
    ASSERT_EQ(out.authoredAndWidth.size(), 2u);
    ASSERT_EQ(out.merged.size(), 2u);
    EXPECT_EQ(out.authoredAndWidth[0], congruence(2, 1));
    EXPECT_EQ(out.authoredAndWidth[1], congruence(4, 3));
    VRegConstraint bounded = congruence(2, 1);
    bounded.endExclusive = 64;
    EXPECT_EQ(out.merged[0], bounded);
    EXPECT_EQ(out.merged[1], congruence(4, 3));
}

TEST(VRegConstraintsTest, AnalysisReadsTheOperandsAsWrittenNotTheUses) {
    // Normalized as above, the operands A[0,1) and A[1,2) are the use A[0,2), and S[0,2) and
    // S[2,4) the use S[0,4). Only the operands as written give the alignments: none for A (its use
    // would require 2) and 2 for S (its use would require 4).
    VRegTable table;
    table.entries.push_back(VRegEntry{RegType::V, 0, 4, "A", {}});
    table.entries.push_back(VRegEntry{RegType::S, 0, 4, "S", {}});
    addPoint(table, {reads(0, 0, 2), writes(1, 0, 4)},
             {writes(1, 0, 2), writes(1, 2, 2), reads(0, 0, 1), reads(0, 1, 1)});
    VRegConstraints out;
    ASSERT_FALSE(analyzeVRegConstraints(table, out).has_value());
    ASSERT_EQ(out.authoredAndWidth.size(), 2u);
    ASSERT_EQ(out.merged.size(), 2u);
    EXPECT_EQ(out.authoredAndWidth[0], VRegConstraint{});
    EXPECT_EQ(out.authoredAndWidth[1], congruence(2, 0));
    EXPECT_EQ(out.merged[0], VRegConstraint{});
    EXPECT_EQ(out.merged[1], congruence(2, 0));
}

TEST(VRegConstraintsTest, AnalysisAlignsTuplesOfThreeAndFourVRegistersLikePairs) {
    // As in daedalus, an operand of 2 or more V registers starts at an even register (gfx1250
    // refuses ds_load_b128 v[1:4]); one of 3 or more S registers at a multiple of 4. Each operand
    // starts at register 1 of its entry.
    VRegTable table;
    for (const char* name : {"One", "Pair", "Three", "Four"})
        table.entries.push_back(VRegEntry{RegType::V, 0, 5, name, {}});
    table.entries.push_back(VRegEntry{RegType::S, 0, 4, "S", {}});
    const std::vector<VRegUse> operands = {reads(0, 1, 1), reads(1, 1, 2), reads(2, 1, 3),
                                           writes(3, 1, 4), reads(4, 1, 3)};
    addPoint(table, operands, operands);
    VRegConstraints out;
    ASSERT_FALSE(analyzeVRegConstraints(table, out).has_value());
    EXPECT_EQ(out.authoredAndWidth,
              (std::vector<VRegConstraint>{VRegConstraint{}, congruence(2, 1), congruence(2, 1),
                                           congruence(2, 1), congruence(4, 3)}));
}

TEST(VRegConstraintsTest, AnalysisReportsMalformedInput) {
    VRegTable table = twoEntries();
    table.entries[1].constraint.alignment = 0;
    expectFailure(table, 1, VRegConstraintErrorKind::Malformed);

    table = twoEntries();
    table.entries[1].constraint = congruence(2, 2);
    expectFailure(table, 1, VRegConstraintErrorKind::Malformed);

    table = twoEntries();
    table.entries[1].size = 0;
    table.points.clear();
    expectFailure(table, 1, VRegConstraintErrorKind::Malformed);

    table = twoEntries();
    addPoint(table, {reads(1, 3, 2)}, {reads(1, 3, 2)});
    expectFailure(table, 1, VRegConstraintErrorKind::Malformed);

    table = twoEntries();
    addRequirement(table, {1, 0, 5}, VRegConstraint{});
    expectFailure(table, 1, VRegConstraintErrorKind::Malformed);
}

TEST(VRegConstraintsTest, AnalysisReportsTheFailingEntryAndRule) {
    VRegTable table = twoEntries();
    table.entries[1].constraint = fixedAt(4);
    addRequirement(table, {1, 0, 1}, fixedAt(8));
    expectFailure(table, 1, VRegConstraintErrorKind::ConflictingFixedStarts);

    table = twoEntries();
    // Normalized as above, the operands B[0,2) and B[1,3) are the use B[0,3), which would require
    // an even start only.
    addPoint(table, {reads(1, 0, 3)}, {reads(1, 0, 2), reads(1, 1, 2)});
    const std::string text =
        expectFailure(table, 1, VRegConstraintErrorKind::IncompatibleCongruences);
    EXPECT_NE(text.find("operand (1, 1, 2)"), std::string::npos) << text;

    table = twoEntries();
    addRequirement(table, {1, 0, 1}, congruence(65537, 0));
    addRequirement(table, {1, 0, 1}, congruence(65536, 1));
    expectFailure(table, 1, VRegConstraintErrorKind::AlignmentOverflow);

    table = twoEntries();
    table.entries[1].constraint = fixedAt(3);
    addPoint(table, {reads(1, 0, 2)}, {reads(1, 0, 2)});
    expectFailure(table, 1, VRegConstraintErrorKind::FixedStartOffCongruence);

    table = twoEntries();
    table.entries[1].constraint = fixedAt(0);
    addRequirement(table, {1, 0, 1}, endingAt(0));
    expectFailure(table, 1, VRegConstraintErrorKind::FixedStartNotBelowEnd);

    // An entry's own constraint that nothing combines with fails the final check.
    table = twoEntries();
    table.entries[1].constraint = congruence(2, 0);
    table.entries[1].constraint.fixedStart = 3;
    expectFailure(table, 1, VRegConstraintErrorKind::FixedStartOffCongruence);

    table = twoEntries();
    table.entries[1].constraint = fixedAt(8);
    addRequirement(table, {1, 0, 1}, endingAt(10));
    expectFailure(table, 1, VRegConstraintErrorKind::FixedRangeExceedsEnd);
}

}  // namespace
