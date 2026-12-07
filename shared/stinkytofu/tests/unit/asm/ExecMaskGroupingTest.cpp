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

#include <unordered_set>

#include "TestHelpers.hpp"
#include "transforms/asm/dag/RegionDAG.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/transforms/asm/ExecMaskGrouping.hpp"

using namespace stinkytofu;
using namespace stinkytofu::test;

namespace {

int countStinkyInstructions(const BasicBlock& bb) {
    int count = 0;
    for (const IRBase& ir : bb)
        if (ir.getType() == IRBase::IRType::StinkyTofu) count++;
    return count;
}

std::vector<StinkyInstruction*> collectInstructions(BasicBlock& bb) {
    std::vector<StinkyInstruction*> insts;
    for (IRBase& ir : bb)
        if (ir.getType() == IRBase::IRType::StinkyTofu)
            insts.push_back(cast<StinkyInstruction>(&ir));
    return insts;
}

/// True if instruction \p a must precede \p b in any valid schedule according to
/// the register-dependency DAG \p d.  Instructions inside an EXEC_GROUP map to
/// their containing group's node, so the check is also valid for children.
static bool mustPrecede(dag::RegionDAG& d, StinkyInstruction* a, StinkyInstruction* b) {
    return dag::hasPath(d.graph, d.instToId.at(a), d.instToId.at(b));
}

}  // namespace

class ExecMaskGroupingTest : public ::testing::Test {
   protected:
    GfxArchID arch = GfxArchID::Gfx1250;
    std::unique_ptr<Function> func;
    BasicBlock* bb = nullptr;

    void SetUp() override {
        func = std::make_unique<Function>("exec_mask_grouping_test");
        setFunctionArch(*func, arch);
        bb = func->createBasicBlock("entry");
    }

    StinkyInstruction* createExecNarrow(int srcSgpr) {
        AsmIRBuilder builder(*bb, arch);
        StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_mov_b32, arch));
        inst->addDestReg(StinkyRegister::getEXECRegister(32));
        inst->addSrcReg(StinkyRegister("s", srcSgpr, 1));
        return inst;
    }

    StinkyInstruction* createExecReset() {
        AsmIRBuilder builder(*bb, arch);
        StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_mov_b32, arch));
        inst->addDestReg(StinkyRegister::getEXECRegister(32));
        inst->addSrcReg(StinkyRegister(-1));
        return inst;
    }
};

TEST_F(ExecMaskGroupingTest, CollapseAndExpand_RoundTripsSpanExactly) {
    StinkyInstruction* before = createVAddInBlock(bb, arch, 40, 41, 42);
    StinkyInstruction* narrow = createExecNarrow(10);
    StinkyInstruction* g1 = createVAddInBlock(bb, arch, 0, 1, 2);
    StinkyInstruction* g2 = createVAddInBlock(bb, arch, 3, 4, 5);
    StinkyInstruction* g3 = createVAddInBlock(bb, arch, 6, 7, 8);
    StinkyInstruction* reset = createExecReset();
    StinkyInstruction* after = createVAddInBlock(bb, arch, 50, 51, 52);

    const std::vector<StinkyInstruction*> original = {before, narrow, g1, g2, g3, reset, after};
    const int totalIssue = narrow->issueCycles + g1->issueCycles + g2->issueCycles +
                           g3->issueCycles + reset->issueCycles;
    const int totalLatency = narrow->latencyCycles + g1->latencyCycles + g2->latencyCycles +
                             g3->latencyCycles + reset->latencyCycles;

    AsmIRBuilder builder(*bb, arch);
    collapseExecMaskedRegions(*bb, builder, /*wavefrontSize=*/32);

    ASSERT_EQ(countStinkyInstructions(*bb), 3);
    std::vector<StinkyInstruction*> collapsed = collectInstructions(*bb);
    EXPECT_EQ(collapsed[0], before);
    EXPECT_EQ(collapsed[2], after);

    StinkyInstruction* group = collapsed[1];
    EXPECT_EQ(group->getUnifiedOpcode(), GFX::EXEC_GROUP);
    EXPECT_TRUE(isExecMaskGroup(*group));
    EXPECT_EQ(group->issueCycles, totalIssue);
    EXPECT_EQ(group->latencyCycles, totalLatency);

    auto hasDest = [&](RegType type, uint32_t idx) {
        for (const StinkyRegister& d : group->getDestRegs())
            if (d.isRegister() && d.reg.type == type && d.reg.idx == idx) return true;
        return false;
    };
    EXPECT_TRUE(hasDest(RegType::EXEC_LO, 0));
    EXPECT_TRUE(hasDest(RegType::V, 0));
    EXPECT_TRUE(hasDest(RegType::V, 3));
    EXPECT_TRUE(hasDest(RegType::V, 6));

    auto* groupData = group->getModifier<ExecGroupData>();
    ASSERT_NE(groupData, nullptr);
    const std::vector<StinkyInstruction*> expectedChildren = {narrow, g1, g2, g3, reset};
    EXPECT_EQ(groupData->children, expectedChildren);

    expandExecMaskedGroups(*bb);

    EXPECT_EQ(collectInstructions(*bb), original);
    for (StinkyInstruction* inst : collectInstructions(*bb))
        EXPECT_NE(inst->getUnifiedOpcode(), GFX::EXEC_GROUP);
}

TEST_F(ExecMaskGroupingTest, CollapseExecMaskedRegions_ChildSccWriteIsAnImplicitDest) {
    createExecNarrow(10);
    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* add = builder.create(getMCIDByUOp(GFX::s_add_u32, arch));
    add->addDestReg(StinkyRegister("s", 0, 1));
    add->addDestReg(StinkyRegister::getSCCRegister());
    add->addSrcReg(StinkyRegister("s", 1, 1));
    add->addSrcReg(StinkyRegister("s", 2, 1));
    createExecReset();

    collapseExecMaskedRegions(*bb, builder, /*wavefrontSize=*/32);

    ASSERT_EQ(countStinkyInstructions(*bb), 1);
    StinkyInstruction* group = collectInstructions(*bb)[0];
    ASSERT_TRUE(isExecMaskGroup(*group));
    bool sawScc = false;
    for (const StinkyRegister& d : group->getDestRegs()) {
        if (!d.isRegister() || d.reg.type != RegType::SCC) continue;
        sawScc = true;
        EXPECT_TRUE(isImplicitDest(d, *group));
    }
    EXPECT_TRUE(sawScc);

    expandExecMaskedGroups(*bb);
}

TEST_F(ExecMaskGroupingTest, CollapseExecMaskedRegions_HandlesNesting) {
    // Two consecutive narrow writes are treated as sequential spans: outerNarrow's
    // span ends when innerNarrow directly replaces the mask (no exec=-1 between them).
    // outerNarrow forms its own single-instruction group; innerNarrow + guarded +
    // innerReset form a second group; guarded2 and outerReset are left ungrouped.
    StinkyInstruction* outerNarrow = createExecNarrow(10);
    StinkyInstruction* innerNarrow = createExecNarrow(11);
    StinkyInstruction* guarded = createVAddInBlock(bb, arch, 0, 1, 2);
    StinkyInstruction* innerReset = createExecReset();
    StinkyInstruction* guarded2 = createVAddInBlock(bb, arch, 3, 4, 5);
    StinkyInstruction* outerReset = createExecReset();

    const std::vector<StinkyInstruction*> original = {outerNarrow, innerNarrow, guarded,
                                                      innerReset, guarded2, outerReset};

    AsmIRBuilder builder(*bb, arch);
    collapseExecMaskedRegions(*bb, builder, 32);

    // 4 nodes: group1 (outerNarrow), group2 (innerNarrow+guarded+innerReset), guarded2, outerReset.
    ASSERT_EQ(countStinkyInstructions(*bb), 4);
    std::vector<StinkyInstruction*> collapsed = collectInstructions(*bb);

    StinkyInstruction* group1 = collapsed[0];
    StinkyInstruction* group2 = collapsed[1];
    EXPECT_EQ(group1->getUnifiedOpcode(), GFX::EXEC_GROUP);
    EXPECT_EQ(group2->getUnifiedOpcode(), GFX::EXEC_GROUP);
    EXPECT_EQ(collapsed[2], guarded2);
    EXPECT_EQ(collapsed[3], outerReset);

    auto* gd1 = group1->getModifier<ExecGroupData>();
    ASSERT_NE(gd1, nullptr);
    EXPECT_EQ(gd1->children, (std::vector<StinkyInstruction*>{outerNarrow}));

    auto* gd2 = group2->getModifier<ExecGroupData>();
    ASSERT_NE(gd2, nullptr);
    EXPECT_EQ(gd2->children, (std::vector<StinkyInstruction*>{innerNarrow, guarded, innerReset}));

    expandExecMaskedGroups(*bb);
    EXPECT_EQ(collectInstructions(*bb), original);
}

// A direct exec-mask replacement (narrow → narrow without an intervening exec=-1)
// must group BOTH spans: the first (narrow1+valu1) ends when narrow2 replaces the
// mask; the second (narrow2+valu2) is then grouped as a trailing continuation span
// because the outer loop knows it immediately follows a replacement.
// This is the scenario from issue #17255.
TEST_F(ExecMaskGroupingTest, CollapseExecMaskedRegions_DirectMaskReplacementGroupsFirstSpan) {
    StinkyInstruction* narrow1 = createExecNarrow(10);
    StinkyInstruction* valu1 = createVAddInBlock(bb, arch, 0, 1, 2);
    StinkyInstruction* narrow2 = createExecNarrow(11);  // replaces narrow1 directly
    StinkyInstruction* valu2 = createVAddInBlock(bb, arch, 3, 4, 5);
    // No exec=-1 in the block; narrow2's span has no reset but must still be grouped
    // because it is the continuation of a replacement sequence.

    AsmIRBuilder builder(*bb, arch);
    collapseExecMaskedRegions(*bb, builder, /*wavefrontSize=*/32);

    // Both spans are now groups: group1={narrow1,valu1}, group2={narrow2,valu2}.
    ASSERT_EQ(countStinkyInstructions(*bb), 2);
    std::vector<StinkyInstruction*> insts = collectInstructions(*bb);

    StinkyInstruction* group1 = insts[0];
    StinkyInstruction* group2 = insts[1];
    EXPECT_EQ(group1->getUnifiedOpcode(), GFX::EXEC_GROUP);
    EXPECT_EQ(group2->getUnifiedOpcode(), GFX::EXEC_GROUP);

    auto* gd1 = group1->getModifier<ExecGroupData>();
    ASSERT_NE(gd1, nullptr);
    EXPECT_EQ(gd1->children, (std::vector<StinkyInstruction*>{narrow1, valu1}));

    auto* gd2 = group2->getModifier<ExecGroupData>();
    ASSERT_NE(gd2, nullptr);
    EXPECT_EQ(gd2->children, (std::vector<StinkyInstruction*>{narrow2, valu2}));

    expandExecMaskedGroups(*bb);
    std::vector<StinkyInstruction*> expanded = collectInstructions(*bb);
    ASSERT_EQ(expanded.size(), 4u);
    EXPECT_EQ(expanded[0], narrow1);
    EXPECT_EQ(expanded[1], valu1);
    EXPECT_EQ(expanded[2], narrow2);
    EXPECT_EQ(expanded[3], valu2);
}

// An independent VALU that precedes the opening narrow write of a replacement span
// must not be reordered past the group boundary: the group ends with exec still set
// to the first narrow mask, so the VALU would run under the wrong mask.
// collapseExecMaskedRegions adds the preceding instructions' dest-regs to the
// group's srcRegs, which makes buildRegisterDependencyDAG emit the ordering edges.
TEST_F(ExecMaskGroupingTest, UnrelatedValuCannotSinkIntoNarrowGap) {
    StinkyInstruction* x = createVAddInBlock(bb, arch, 40, 41, 42);  // independent
    createExecNarrow(10);
    createVAddInBlock(bb, arch, 0, 1, 2);
    createExecNarrow(11);
    createVAddInBlock(bb, arch, 3, 4, 5);
    StinkyInstruction* reset = createExecReset();

    AsmIRBuilder builder(*bb, arch);
    collapseExecMaskedRegions(*bb, builder, 32);
    std::vector<StinkyInstruction*> insts = collectInstructions(*bb);
    auto d = dag::buildRegisterDependencyDAG(insts);
    // Every group that ends on a narrow write (not a full-mask reset) must be
    // preceded by x in the DAG.
    for (StinkyInstruction* g : insts) {
        if (g == x || g->getUnifiedOpcode() != GFX::EXEC_GROUP) continue;
        if (g->getModifier<ExecGroupData>()->children.back() == reset) continue;
        EXPECT_TRUE(mustPrecede(d, x, g));
    }
}

// A trailing span (narrow write followed by VALUs with no exec=-1 in the block)
// that is the second half of a replacement sequence must be grouped so that its
// guarded VALU cannot be hoisted above the opening narrow write.
TEST_F(ExecMaskGroupingTest, TrailingSpanValuStaysBelowItsMask) {
    createExecNarrow(10);
    createVAddInBlock(bb, arch, 0, 1, 2);
    StinkyInstruction* narrow2 = createExecNarrow(11);
    StinkyInstruction* valu2   = createVAddInBlock(bb, arch, 3, 4, 5);

    AsmIRBuilder builder(*bb, arch);
    collapseExecMaskedRegions(*bb, builder, 32);
    auto d = dag::buildRegisterDependencyDAG(collectInstructions(*bb));
    // narrow2 and valu2 are inside the same group; instToId maps both to their
    // parent group's node, so hasPath returns true (self-path).
    EXPECT_TRUE(mustPrecede(d, narrow2, valu2));
}

TEST_F(ExecMaskGroupingTest, CollapseExecMaskedRegions_LeavesUnmatchedNarrowUngrouped) {
    createExecNarrow(10);
    createVAddInBlock(bb, arch, 0, 1, 2);

    const int n = countStinkyInstructions(*bb);
    AsmIRBuilder builder(*bb, arch);
    collapseExecMaskedRegions(*bb, builder, 32);

    EXPECT_EQ(countStinkyInstructions(*bb), n);
    for (StinkyInstruction* inst : collectInstructions(*bb))
        EXPECT_NE(inst->getUnifiedOpcode(), GFX::EXEC_GROUP);
}

TEST_F(ExecMaskGroupingTest, CollapseExecMaskedRegions_MultipleSiblingSpans) {
    createExecNarrow(10);
    createVAddInBlock(bb, arch, 0, 1, 2);
    createExecReset();

    createVAddInBlock(bb, arch, 20, 21, 22);

    createExecNarrow(12);
    createVAddInBlock(bb, arch, 3, 4, 5);
    createExecReset();

    AsmIRBuilder builder(*bb, arch);
    collapseExecMaskedRegions(*bb, builder, 32);

    ASSERT_EQ(countStinkyInstructions(*bb), 3);
    std::vector<StinkyInstruction*> insts = collectInstructions(*bb);
    EXPECT_EQ(insts[0]->getUnifiedOpcode(), GFX::EXEC_GROUP);
    EXPECT_EQ(insts[1]->getUnifiedOpcode(), GFX::v_add_f32);
    EXPECT_EQ(insts[2]->getUnifiedOpcode(), GFX::EXEC_GROUP);
    EXPECT_NE(insts[0], insts[2]);

    expandExecMaskedGroups(*bb);
}

// s_mov_b64 exec, -1 must be recognized as a full-mask reset even in wave32.
TEST_F(ExecMaskGroupingTest, CollapseExecMaskedRegions_B64ResetClosesWave32Span) {
    StinkyInstruction* narrow = createExecNarrow(10);
    StinkyInstruction* guarded = createVAddInBlock(bb, arch, 0, 1, 2);

    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* b64reset = builder.create(getMCIDByUOp(GFX::s_mov_b64, arch));
    b64reset->addDestReg(StinkyRegister(RegType::EXEC, 0, 2));
    b64reset->addSrcReg(StinkyRegister(-1));

    collapseExecMaskedRegions(*bb, builder, /*wavefrontSize=*/32);

    ASSERT_EQ(countStinkyInstructions(*bb), 1);
    StinkyInstruction* group = collectInstructions(*bb)[0];
    EXPECT_EQ(group->getUnifiedOpcode(), GFX::EXEC_GROUP);
    auto* groupData = group->getModifier<ExecGroupData>();
    ASSERT_NE(groupData, nullptr);
    EXPECT_EQ(groupData->children, (std::vector<StinkyInstruction*>{narrow, guarded, b64reset}));

    expandExecMaskedGroups(*bb);
}

// Any exec write that isn't a literal-(-1) reset opens a span, including non-mov
// instructions like s_or_b32.
TEST_F(ExecMaskGroupingTest, CollapseExecMaskedRegions_NonMovExecWriteOpensSpan) {
    AsmIRBuilder builder(*bb, arch);

    StinkyInstruction* orNarrow = builder.create(getMCIDByUOp(GFX::s_or_b32, arch));
    orNarrow->addDestReg(StinkyRegister::getEXECRegister(32));
    orNarrow->addSrcReg(StinkyRegister::getEXECRegister(32));
    orNarrow->addSrcReg(StinkyRegister("s", 5, 1));

    StinkyInstruction* guarded = createVAddInBlock(bb, arch, 0, 1, 2);
    StinkyInstruction* reset = createExecReset();

    collapseExecMaskedRegions(*bb, builder, /*wavefrontSize=*/32);

    ASSERT_EQ(countStinkyInstructions(*bb), 1);
    StinkyInstruction* group = collectInstructions(*bb)[0];
    EXPECT_EQ(group->getUnifiedOpcode(), GFX::EXEC_GROUP);
    auto* groupData = group->getModifier<ExecGroupData>();
    ASSERT_NE(groupData, nullptr);
    EXPECT_EQ(groupData->children, (std::vector<StinkyInstruction*>{orNarrow, guarded, reset}));

    expandExecMaskedGroups(*bb);
}

// ---------------------------------------------------------------------------
// execMaskedInstructions
// ---------------------------------------------------------------------------

TEST_F(ExecMaskGroupingTest, MaskedSetHoldsTheGuardedInstructionsOnly) {
    // The two exec writes bounding a span are not themselves covered: what they
    // write is EXEC, which no lane mask applies to.
    StinkyInstruction* before = createVAddInBlock(bb, arch, 40, 41, 42);
    createExecNarrow(10);
    StinkyInstruction* guarded = createVAddInBlock(bb, arch, 0, 1, 2);
    createExecReset();
    StinkyInstruction* after = createVAddInBlock(bb, arch, 50, 51, 52);

    bool unmatched = true;
    const std::unordered_set<const StinkyInstruction*> masked =
        execMaskedInstructions(*bb, /*wavefrontSize=*/32, &unmatched);

    EXPECT_FALSE(unmatched);
    EXPECT_EQ(masked.size(), 1u);
    EXPECT_EQ(masked.count(guarded), 1u);
    EXPECT_EQ(masked.count(before), 0u);
    EXPECT_EQ(masked.count(after), 0u);
}

TEST_F(ExecMaskGroupingTest, MaskedSetTracksNesting) {
    // The inner reset closes only the inner span, so the instruction after it is
    // still covered by the outer one.
    createExecNarrow(10);
    StinkyInstruction* outer = createVAddInBlock(bb, arch, 0, 1, 2);
    createExecNarrow(11);
    StinkyInstruction* inner = createVAddInBlock(bb, arch, 3, 4, 5);
    createExecReset();
    StinkyInstruction* backOutside = createVAddInBlock(bb, arch, 6, 7, 8);
    createExecReset();
    StinkyInstruction* clear = createVAddInBlock(bb, arch, 9, 10, 11);

    const std::unordered_set<const StinkyInstruction*> masked =
        execMaskedInstructions(*bb, /*wavefrontSize=*/32);

    EXPECT_EQ(masked.count(outer), 1u);
    EXPECT_EQ(masked.count(inner), 1u);
    EXPECT_EQ(masked.count(backOutside), 1u);
    EXPECT_EQ(masked.count(clear), 0u);
}

TEST_F(ExecMaskGroupingTest, AnUnmatchedSpanIsReportedAndCoversTheRestOfTheBlock) {
    // The mask is still narrow on the way out, and this walk cannot say which
    // successors it reaches. Covering the rest of the block is exact; the flag
    // is how a caller learns to say something about the successors.
    createExecNarrow(10);
    StinkyInstruction* guarded = createVAddInBlock(bb, arch, 0, 1, 2);

    bool unmatched = false;
    const std::unordered_set<const StinkyInstruction*> masked =
        execMaskedInstructions(*bb, /*wavefrontSize=*/32, &unmatched);

    EXPECT_TRUE(unmatched);
    EXPECT_EQ(masked.count(guarded), 1u);
}

TEST_F(ExecMaskGroupingTest, NoExecWriteMeansNothingIsMasked) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    createVAddInBlock(bb, arch, 3, 4, 5);

    bool unmatched = true;
    EXPECT_TRUE(execMaskedInstructions(*bb, /*wavefrontSize=*/32, &unmatched).empty());
    EXPECT_FALSE(unmatched);
}
