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
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "TestHelpers.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/VRegTable.hpp"
#include "stinkytofu/transforms/asm/VRegAnalysis.hpp"
#include "stinkytofu/transforms/asm/VRegPlacement.hpp"
#include "stinkytofu/transforms/asm/VRegPlacementPass.hpp"

using namespace stinkytofu;
using namespace stinkytofu::test;

namespace {

// A function built with virtual operands and the VRegTable its producer would attach. Each
// analyzed point states its uses (normalized) and its operand spans (as written) as different
// lists, so that a test fails if the two are mixed up.

using Category = VRegAllocationFailureCategory;

VRegUse reads(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, true, false};
}

VRegUse writes(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, false, true};
}

VRegUse readsAndWrites(uint32_t vreg, uint32_t offset, uint32_t count) {
    return VRegUse{{vreg, offset, count}, true, true};
}

VRegConstraint fixedAt(uint32_t start, bool preloaded = false) {
    VRegConstraint constraint;
    constraint.fixedStart = start;
    constraint.preloaded = preloaded;
    return constraint;
}

class VRegPlacementPassTest : public ::testing::Test {
   protected:
    GfxArchID arch{};
    std::unique_ptr<Function> func;
    BasicBlock* bb{};
    AnalysisManager am;
    PassContext passCtx;
    VRegTable table;

    void SetUp() override {
        arch = getGfxArchID(12, 5, 0);
        func = std::make_unique<Function>("vreg_placement_test");
        setFunctionArch(*func, arch);
        bb = func->createBasicBlock("entry");
        table.vgprBudget = 1024;
        table.sgprBudget = 106;
        table.strategy = "fmha-automatic-candidate";
    }

    StinkyInstruction* emit(const char* mnemonic, const std::vector<StinkyRegister>& destRegs,
                            const std::vector<StinkyRegister>& srcRegs) {
        const uint16_t isaOp = getMnemonicToIsaOpcode(mnemonic, arch);
        EXPECT_NE(isaOp, GFX::INVALID) << mnemonic;
        const HwInstDesc* desc = getMCIDByIsaOp(isaOp, arch);
        EXPECT_NE(desc, nullptr) << mnemonic;
        AsmIRBuilder builder(*bb, arch);
        StinkyInstruction* inst = builder.create(desc);
        for (const StinkyRegister& reg : destRegs) inst->addDestReg(reg);
        for (const StinkyRegister& reg : srcRegs) inst->addSrcReg(reg);
        return inst;
    }

    void label(const std::string& name) {
        AsmIRBuilder(*bb, arch).createLabel(name);
    }

    /// Declares an entry, its units after those of the entries of its type; returns its index.
    uint32_t declare(RegType type, uint32_t size, const std::string& name,
                     VRegConstraint constraint = {}) {
        uint32_t base = 0;
        for (const VRegEntry& other : table.entries)
            if (other.type == type) base = other.base + other.size;
        table.entries.push_back(VRegEntry{type, base, size, name, constraint});
        return static_cast<uint32_t>(table.entries.size() - 1);
    }

    /// The virtual operand for registers [offset, offset + count) of entry `vreg`.
    StinkyRegister reg(uint32_t vreg, uint32_t offset, uint16_t count) const {
        const VRegEntry& entry = table.entries[vreg];
        return StinkyRegister::VirtualReg(entry.type, entry.base + offset, count);
    }

    void point(uint32_t block, std::vector<VRegUse> uses, std::vector<VRegUse> operandSpans) {
        EXPECT_NE(uses, operandSpans) << "a point needs operand spans that differ from its uses";
        VRegPoint point;
        point.analyzed = true;
        point.block = block;
        point.uses = std::move(uses);
        point.operandSpans = std::move(operandSpans);
        point.instructions = 1;
        table.points.push_back(std::move(point));
    }

    void unanalyzed(uint32_t block) {
        VRegPoint point;
        point.block = block;
        point.instructions = 1;
        table.points.push_back(std::move(point));
    }

    void attach() {
        func->setStructMetaData<VRegTable>(kVRegTableKey, std::make_shared<const VRegTable>(table));
    }

    void runPass() {
        auto pass = createVRegPlacementPass();
        pass->run(*func, passCtx, am);
    }

    /// placeFunctionVRegs' refusal for the attached table.
    std::optional<VRegPlacementRefusal> refusal() const {
        VRegPlacement placement;
        const std::optional<VRegPlacementRefusal> out = placeFunctionVRegs(
            *func, *func->getStructMetaData<VRegTable>(kVRegTableKey), placement);
        if (out) {
            EXPECT_TRUE(placement.starts.empty()) << "a refusal comes without starts";
        }
        return out;
    }

    /// The register operands of every instruction, as (type, index, count, virtual).
    std::vector<std::vector<std::tuple<RegType, uint32_t, uint16_t, bool>>> operands() const {
        std::vector<std::vector<std::tuple<RegType, uint32_t, uint16_t, bool>>> out;
        for (const BasicBlock& block : *func)
            for (const IRBase& node : block) {
                const auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (inst == nullptr) continue;
                out.emplace_back();
                for (const std::vector<StinkyRegister>* regs :
                     {&inst->getDestRegs(), &inst->getSrcRegs()})
                    for (const StinkyRegister& r : *regs)
                        if (r.isRegister())
                            out.back().emplace_back(r.reg.type,
                                                    r.reg.idx & ~StinkyRegister::kVirtualBit,
                                                    r.reg.num, r.isVirtualReg());
            }
        return out;
    }

    const VRegPlacementRecord* record() const {
        return func->getStructMetaData<VRegPlacementRecord>(kVRegPlacementKey);
    }

    /// Addr (v0, preloaded) is read by a load into A, part A[1, 3) is read into B, and A[3] is
    /// written from B[1] and A[0]. A[1, 3) as one operand makes A start at an odd register, B[0, 2)
    /// B at an even one; A[0, 3) holds values together with B, Addr together with all of A.
    /// Returns the entries Addr, A and B.
    std::tuple<uint32_t, uint32_t, uint32_t> buildLoadAndUse() {
        const uint32_t addr = declare(RegType::V, 1, "Addr", fixedAt(0, true));
        const uint32_t a = declare(RegType::V, 4, "A");
        const uint32_t b = declare(RegType::V, 2, "B");
        table.blocks.push_back(VRegBlock{"label_entry", {}});
        emit("ds_load_b128", {reg(a, 0, 4)}, {reg(addr, 0, 1)});
        point(0, {reads(addr, 0, 1), writes(a, 0, 4)}, {writes(a, 0, 4), reads(addr, 0, 1)});
        emit("v_pk_mul_f32", {reg(b, 0, 2)}, {reg(a, 1, 2), reg(a, 1, 2)});
        point(0, {reads(a, 1, 2), writes(b, 0, 2)},
              {writes(b, 0, 2), reads(a, 1, 2), reads(a, 1, 2)});
        emit("v_add_f32", {reg(a, 3, 1)}, {reg(b, 1, 1), reg(a, 0, 1)});
        point(0, {reads(a, 0, 1), reads(b, 1, 1), writes(a, 3, 1)},
              {writes(a, 3, 1), reads(b, 1, 1), reads(a, 0, 1)});
        emit("s_endpgm", {}, {});
        unanalyzed(0);
        return {addr, a, b};
    }
};

using Operand = std::tuple<RegType, uint32_t, uint16_t, bool>;

Operand physical(RegType type, uint32_t idx, uint16_t num) {
    return {type, idx, num, false};
}

// ---- placing and rewriting ------------------------------------------------------------------

TEST_F(VRegPlacementPassTest, OperandsBecomeTheirRegistersAtThePlacedStarts) {
    buildLoadAndUse();
    attach();
    runPass();
    // The strategy places A first (it has more conflict edges): the lowest odd start whose
    // registers miss v0 is 1. B then takes the lowest even start whose [0, 2) misses A[0, 3) at
    // v1-v3: 4. A[3] (v4) may share a register with B[0], which is dead by then.
    const auto V = RegType::V;
    EXPECT_EQ(operands(), (std::vector<std::vector<Operand>>{
                              {physical(V, 1, 4), physical(V, 0, 1)},
                              {physical(V, 4, 2), physical(V, 2, 2), physical(V, 2, 2)},
                              {physical(V, 4, 1), physical(V, 5, 1), physical(V, 1, 1)},
                              {}}));
    const VRegPlacementRecord* placed = record();
    ASSERT_NE(placed, nullptr);
    EXPECT_EQ(placed->starts, (std::vector<uint32_t>{0, 1, 4}));
    EXPECT_EQ(placed->result.vgprHighWater, 6U);
    EXPECT_EQ(placed->result.sgprHighWater, 0U);
    EXPECT_EQ(placed->result.vgprResourceCount, 16U);
    EXPECT_EQ(placed->result.vgprPressure, 5U);
    EXPECT_EQ(placed->result.budget, (VRegBudget{1024, 106}));
}

TEST_F(VRegPlacementPassTest, AManualTableWithEveryStartFixedNeedsNoStrategy) {
    // An empty strategy name is daedalus' default, which is not built in; with every start fixed
    // it has nothing to place.
    table.mode = "manual";
    table.strategy = "";
    table.vgprBudget = 0;
    table.sgprBudget = 0;
    const uint32_t addr = declare(RegType::V, 1, "Addr", fixedAt(0, true));
    const uint32_t a = declare(RegType::V, 2, "A", fixedAt(6));
    const uint32_t k = declare(RegType::S, 2, "K", fixedAt(4, true));
    table.blocks.push_back(VRegBlock{"label_entry", {}});
    emit("v_mov_b32", {reg(a, 1, 1)}, {reg(addr, 0, 1)});
    point(0, {reads(addr, 0, 1), writes(a, 1, 1)}, {writes(a, 1, 1), reads(addr, 0, 1)});
    emit("v_mov_b32", {reg(a, 0, 1)}, {reg(k, 1, 1)});
    point(0, {reads(k, 1, 1), writes(a, 0, 1)}, {writes(a, 0, 1), reads(k, 1, 1)});
    emit("global_store_b64", {}, {reg(addr, 0, 1), reg(a, 0, 2), reg(k, 0, 2)});
    point(0, {reads(addr, 0, 1), reads(a, 0, 2), reads(k, 0, 2)},
          {reads(addr, 0, 1), reads(a, 0, 2), reads(k, 0, 2), reads(k, 0, 2)});
    attach();
    runPass();
    const auto V = RegType::V;
    const auto S = RegType::S;
    EXPECT_EQ(operands(), (std::vector<std::vector<Operand>>{
                              {physical(V, 7, 1), physical(V, 0, 1)},
                              {physical(V, 6, 1), physical(S, 5, 1)},
                              {physical(V, 0, 1), physical(V, 6, 2), physical(S, 4, 2)}}));
    const VRegPlacementRecord* placed = record();
    ASSERT_NE(placed, nullptr);
    EXPECT_EQ(placed->starts, (std::vector<uint32_t>{0, 6, 4}));
    EXPECT_EQ(placed->result.vgprHighWater, 8U);
    EXPECT_EQ(placed->result.sgprHighWater, 6U);
    EXPECT_EQ(placed->result.budget, (VRegBudget{1024, 106}));
}

TEST_F(VRegPlacementPassTest, AFunctionWithoutATableOrVirtualOperandsIsLeftAlone) {
    emit("v_mov_b32", {vgpr(1)}, {vgpr(0)});
    emit("s_endpgm", {}, {});
    const auto before = operands();
    EXPECT_EQ(unplacedVRegTable(*func), nullptr);
    EXPECT_FALSE(unplacedVirtualOperand(*func).has_value());
    runPass();
    EXPECT_EQ(operands(), before);
    EXPECT_EQ(record(), nullptr);
}

TEST_F(VRegPlacementPassTest, AFunctionPlacedOnceIsLeftAlone) {
    buildLoadAndUse();
    attach();
    EXPECT_NE(unplacedVRegTable(*func), nullptr);
    runPass();
    // Asserted, as the second run would stop the process if the pass looked at the function again.
    ASSERT_EQ(unplacedVRegTable(*func), nullptr);
    // An instruction added after the pass would make the table disagree with the function; the
    // pass does not look at the function again.
    emit("v_mov_b32", {vgpr(9)}, {vgpr(8)});
    const auto before = operands();
    runPass();
    EXPECT_EQ(operands(), before);
}

// ---- refusals -------------------------------------------------------------------------------

TEST_F(VRegPlacementPassTest, AVirtualOperandWithoutATableIsATableError) {
    // The producer did not attach its table: no pass would give A, Addr and B registers.
    buildLoadAndUse();
    const auto before = operands();
    ASSERT_TRUE(std::get<3>(before[0][0]));
    const std::optional<VRegPlacementRefusal> refused = unplacedVirtualOperand(*func);
    ASSERT_TRUE(refused.has_value());
    ASSERT_TRUE(refused->error.has_value());
    EXPECT_FALSE(refused->failure.has_value());
    EXPECT_FALSE(refused->error->internal);
    EXPECT_EQ(refused->error->text,
              "virtual operand 1 (4 registers) in a function without a VRegTable");
    EXPECT_EQ(operands(), before);
    EXPECT_DEATH(runPass(),
                 "FATAL ERROR: VRegPlacementPass: virtual operand 1 \\(4 registers\\) in a "
                 "function without a VRegTable");

    // With the table attached the same function is placed, and unplacedVirtualOperand leaves it
    // to placeFunctionVRegs.
    attach();
    EXPECT_FALSE(unplacedVirtualOperand(*func).has_value());
    EXPECT_FALSE(refusal().has_value());
}

TEST_F(VRegPlacementPassTest, AVirtualOperandAddedAfterThePlacementIsATableError) {
    const uint32_t a = std::get<1>(buildLoadAndUse());
    attach();
    runPass();
    ASSERT_NE(record(), nullptr);
    EXPECT_FALSE(unplacedVirtualOperand(*func).has_value());
    emit("v_mov_b32", {vgpr(9)}, {reg(a, 2, 1)});
    const std::optional<VRegPlacementRefusal> refused = unplacedVirtualOperand(*func);
    ASSERT_TRUE(refused.has_value() && refused->error.has_value());
    EXPECT_EQ(refused->error->text,
              "virtual operand 3 (1 registers) in a function whose VRegTable is placed");
    EXPECT_DEATH(runPass(),
                 "FATAL ERROR: VRegPlacementPass: virtual operand 3 \\(1 registers\\) "
                 "in a function whose VRegTable is placed");
}

TEST_F(VRegPlacementPassTest, AnOperandOfAnEntryItsPointDoesNotNameIsATableError) {
    // The table says that v_add_f32 reads Addr where the function reads B[1]: placed from the
    // table, B could share its registers with a value live there.
    const auto entries = buildLoadAndUse();
    const uint32_t addr = std::get<0>(entries);
    const uint32_t a = std::get<1>(entries);
    table.points[2].operandSpans = {writes(a, 3, 1), reads(addr, 0, 1), reads(a, 0, 1)};
    attach();
    const auto before = operands();
    const std::optional<VRegPlacementRefusal> refused = refusal();
    ASSERT_TRUE(refused.has_value());
    ASSERT_TRUE(refused->error.has_value());
    EXPECT_FALSE(refused->failure.has_value());
    EXPECT_FALSE(refused->error->internal);
    EXPECT_EQ(refused->error->text,
              "virtual operand 6 (1 registers) of instruction 2 starts at register 1 of 'B', "
              "which no operand span of point 2 contains");
    EXPECT_EQ(operands(), before);
    EXPECT_DEATH(runPass(),
                 "FATAL ERROR: VRegPlacementPass: virtual operand 6 \\(1 registers\\) "
                 "of instruction 2 starts at register 1 of 'B'");
}

TEST_F(VRegPlacementPassTest, AnOperandStartsInAnOperandSpanOfItsPoint) {
    // v_pk_mul_f32 reads A[1, 3); its point names A[2, 4) instead: the entry is right, the first
    // register is not.
    const auto entries = buildLoadAndUse();
    const uint32_t a = std::get<1>(entries);
    const uint32_t b = std::get<2>(entries);
    table.points[1].operandSpans = {writes(b, 0, 2), reads(a, 2, 2), reads(a, 2, 2)};
    EXPECT_EQ(firstVRegOperandMismatch(*func, table),
              "virtual operand 2 (2 registers) of instruction 1 starts at register 1 of 'A', "
              "which no operand span of point 1 contains");
    // Its point names A[1] only: the operand starts there and reaches past it within A, as a
    // printed form that names more registers than the instruction accesses does.
    table.points[1].operandSpans = {writes(b, 0, 2), reads(a, 1, 1), reads(a, 1, 1)};
    EXPECT_EQ(firstVRegOperandMismatch(*func, table), std::nullopt);
    // The operand spans decide, not the uses: with the uses naming A[1, 3) and the operand spans
    // A[0] only, the operand is refused.
    ASSERT_EQ(table.points[1].uses, (std::vector<VRegUse>{reads(a, 1, 2), writes(b, 0, 2)}));
    table.points[1].operandSpans = {writes(b, 0, 2), reads(a, 0, 1), reads(a, 0, 1)};
    EXPECT_NE(firstVRegOperandMismatch(*func, table), std::nullopt);
}

TEST_F(VRegPlacementPassTest, AVirtualOperandInAPointThatIsNotAnalyzedIsATableError) {
    const uint32_t a = std::get<1>(buildLoadAndUse());
    emit("v_mov_b32", {reg(a, 3, 1)}, {vgpr(0)});
    unanalyzed(0);
    attach();
    const std::optional<VRegPlacementRefusal> refused = refusal();
    ASSERT_TRUE(refused.has_value() && refused->error.has_value());
    EXPECT_EQ(refused->error->text,
              "virtual operand 4 (1 registers) of instruction 4 is in point 4, which is not "
              "analyzed");
}

TEST_F(VRegPlacementPassTest, SourcesAppendedForDependencyTrackingAreNotCheckedAgainstThePoint) {
    // The sources after ExplicitSrcCountData's count are not operands (AsmBuilder's implicit_src,
    // for example the loads a wait waits for): the point need not name them, but each has to be
    // a range of one entry.
    const uint32_t x = declare(RegType::V, 1, "X", fixedAt(0, true));
    const uint32_t y = declare(RegType::V, 1, "Y", fixedAt(1, true));
    table.blocks.push_back(VRegBlock{"label_entry", {}});
    StinkyInstruction* first = emit("v_mov_b32", {vgpr(8)}, {reg(x, 0, 1), reg(y, 0, 1)});
    first->addModifier(ExplicitSrcCountData(1));
    point(0, {reads(x, 0, 1)}, {readsAndWrites(x, 0, 1)});
    EXPECT_EQ(firstVRegOperandMismatch(*func, table), std::nullopt);
    first->setSrcRegs({reg(x, 0, 1), StinkyRegister::VirtualReg(RegType::V, 9, 1)});
    EXPECT_EQ(firstVRegOperandMismatch(*func, table),
              "virtual operand 9 (1 registers) of instruction 0 is not a range of one declared "
              "virtual register");
    first->setSrcRegs({reg(x, 0, 1), reg(y, 0, 1)});
    // Counted as an operand, Y is checked.
    StinkyInstruction* second = emit("v_mov_b32", {vgpr(9)}, {reg(x, 0, 1), reg(y, 0, 1)});
    second->addModifier(ExplicitSrcCountData(2));
    point(0, {reads(x, 0, 1)}, {readsAndWrites(x, 0, 1)});
    EXPECT_EQ(firstVRegOperandMismatch(*func, table),
              "virtual operand 1 (1 registers) of instruction 1 starts at register 0 of 'Y', "
              "which no operand span of point 1 contains");
}

TEST_F(VRegPlacementPassTest, EachInstructionOfAPointIsCheckedAgainstThatPoint) {
    // Point 0 covers two instructions, which read X and Y; point 1 covers one, which reads Z.
    const uint32_t x = declare(RegType::V, 1, "X", fixedAt(0, true));
    const uint32_t y = declare(RegType::V, 1, "Y", fixedAt(1, true));
    const uint32_t z = declare(RegType::V, 1, "Z", fixedAt(2, true));
    table.blocks.push_back(VRegBlock{"label_entry", {}});
    label("label_entry");
    emit("v_mov_b32", {vgpr(8)}, {reg(x, 0, 1)});
    emit("v_mov_b32", {vgpr(9)}, {reg(y, 0, 1)});
    point(0, {reads(x, 0, 1), reads(y, 0, 1)}, {reads(y, 0, 1), reads(x, 0, 1)});
    table.points.back().instructions = 2;
    emit("v_mov_b32", {vgpr(10)}, {reg(z, 0, 1)});
    point(0, {reads(z, 0, 1)}, {readsAndWrites(z, 0, 1)});
    emit("s_endpgm", {}, {});
    unanalyzed(0);
    EXPECT_EQ(firstVRegOperandMismatch(*func, table), std::nullopt);
    // With point 0 covering one instruction and point 1 two, the second instruction, which reads
    // Y, belongs to point 1, which does not name Y; point 0 now names every entry.
    table.points[0].operandSpans = {reads(x, 0, 1), reads(y, 0, 1), reads(z, 0, 1)};
    table.points[0].instructions = 1;
    table.points[1].instructions = 2;
    EXPECT_EQ(firstVRegOperandMismatch(*func, table),
              "virtual operand 1 (1 registers) of instruction 1 starts at register 0 of 'Y', "
              "which no operand span of point 1 contains");
}

TEST_F(VRegPlacementPassTest, AnAllocationFailureLeavesTheFunctionUnchanged) {
    // In a budget of 5 VGPRs, A takes [1, 5) as before, and B finds no even start in [0, 3] that
    // misses v1-v3.
    buildLoadAndUse();
    table.vgprBudget = 5;
    attach();
    const auto before = operands();
    const std::optional<VRegPlacementRefusal> refused = refusal();
    ASSERT_TRUE(refused.has_value());
    ASSERT_TRUE(refused->failure.has_value());
    EXPECT_FALSE(refused->error.has_value());
    EXPECT_EQ(refused->failure->category, Category::AllocatorStrategyFailed);
    EXPECT_EQ(refused->failure->type, RegType::V);
    EXPECT_EQ(refused->failure->vreg, 2U);
    EXPECT_EQ(describeVRegPlacementRefusal(*refused),
              "VRegPlacementPass: " + describeVRegAllocationFailure(*refused->failure));
    EXPECT_EQ(operands(), before);
    EXPECT_EQ(record(), nullptr);
    EXPECT_DEATH(runPass(),
                 "FATAL ERROR: VRegPlacementPass: allocation failure allocator_strategy_failed "
                 "\\(kind=v, vreg=2, blocker=-, location=-\\): VReg B:");

    // In a budget of 4, the plan fails before the strategy runs: A finds no odd start in [0, 0].
    table.vgprBudget = 4;
    attach();
    const std::optional<VRegPlacementRefusal> planned = refusal();
    ASSERT_TRUE(planned.has_value() && planned->failure.has_value());
    EXPECT_EQ(planned->failure->category, Category::AlignmentOrFrameFragmentation);
    EXPECT_EQ(planned->failure->vreg, 1U);
    EXPECT_EQ(operands(), before);
}

TEST_F(VRegPlacementPassTest, AStrategyThatIsNotBuiltInIsATableError) {
    buildLoadAndUse();
    table.strategy = "widest-first-first-fit";
    attach();
    const auto before = operands();
    const std::optional<VRegPlacementRefusal> refused = refusal();
    ASSERT_TRUE(refused.has_value());
    ASSERT_TRUE(refused->error.has_value());
    EXPECT_FALSE(refused->failure.has_value());
    EXPECT_FALSE(refused->error->internal);
    EXPECT_EQ(refused->error->text, "placement strategy 'widest-first-first-fit' is not built in");
    EXPECT_EQ(operands(), before);
    EXPECT_DEATH(runPass(),
                 "FATAL ERROR: VRegPlacementPass: placement strategy "
                 "'widest-first-first-fit' is not built in");
}

TEST_F(VRegPlacementPassTest, ABranchTheTableDoesNotListIsReported) {
    // Block 0 branches to label_exit, but the table lists no successor of block 0.
    const uint32_t k = declare(RegType::S, 2, "K", fixedAt(0, true));
    table.blocks.push_back(VRegBlock{"label_entry", {}});
    table.blocks.push_back(VRegBlock{"label_exit", {}});
    label("label_entry");
    emit("s_mov_b64", {reg(k, 0, 2)}, {reg(k, 0, 2)});
    point(0, {readsAndWrites(k, 0, 2)}, {writes(k, 0, 2), reads(k, 0, 2)});
    emit("s_branch", {}, {StinkyRegister(std::string("label_exit"))});
    unanalyzed(0);
    label("label_exit");
    emit("s_endpgm", {}, {});
    unanalyzed(1);
    attach();
    const auto before = operands();
    const std::optional<VRegPlacementRefusal> refused = refusal();
    ASSERT_TRUE(refused.has_value());
    ASSERT_TRUE(refused->error.has_value());
    EXPECT_FALSE(refused->error->internal);
    const std::string text =
        "a branch of block 0 goes to 'label_exit' (block 1), which the "
        "VRegTable does not list as a successor";
    EXPECT_EQ(refused->error->text, text);
    EXPECT_EQ(operands(), before);
    EXPECT_DEATH(runPass(), "FATAL ERROR: VRegPlacementPass: a branch of block 0");

    // Listed, the branch is accepted and K keeps its fixed start.
    table.blocks[0].successors = {1};
    attach();
    EXPECT_FALSE(refusal().has_value());
}

TEST_F(VRegPlacementPassTest, AVirtualOperandOutsideEveryEntryIsATableError) {
    // A[3, 5) reaches past A's 4 registers (units 1-4) into the units of B (5-6).
    const uint32_t a = std::get<1>(buildLoadAndUse());
    emit("v_mov_b64", {reg(a, 3, 2)}, {vgpr(0, 2)});
    unanalyzed(0);
    attach();
    const auto before = operands();
    const std::optional<VRegPlacementRefusal> refused = refusal();
    ASSERT_TRUE(refused.has_value());
    ASSERT_TRUE(refused->error.has_value());
    EXPECT_FALSE(refused->error->internal);
    EXPECT_EQ(refused->error->text,
              "virtual operand 4 (2 registers) of instruction 4 is not a range of one declared "
              "virtual register");
    EXPECT_EQ(operands(), before);
    EXPECT_DEATH(runPass(), "FATAL ERROR: VRegPlacementPass: virtual operand 4 \\(2 registers\\)");
}

}  // namespace
