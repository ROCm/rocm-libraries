/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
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
// The one shipped rule table. Unlike AllocationRulesTest, which builds throwaway
// tables to exercise the framework, this asserts what gfx1250 actually declares.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "AllocationTestUtils.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/ssa/StinkySSAValue.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationRules.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationRulesRegistry.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationVerifier.hpp"
#include "stinkytofu/transforms/asm/ra/LegacyColoring.hpp"
#include "transforms/asm/ra/allocators/GreedyAllocator.hpp"

using namespace stinkytofu;
using namespace stinkytofu::test;

namespace {

bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

constexpr const char* kSmemRule = "SmemSelfOverlapUnderXnackReplay";
constexpr const char* kAlignRule = "ScalarTupleAlignment";
constexpr const char* kVectorAlignRule = "VectorTupleAlignment";
constexpr const char* kOverlapRule = "MatrixDestinationOverlap";
constexpr const char* kWmmaRule = "WmmaAccumulatorReuse";
constexpr const char* kPinRule = "ProducerPinMatrix";
constexpr const char* kShapeRule = "ProducerShapeMatrix";
constexpr const char* kPinAccumulatorRule = "ProducerPinAccumulator";

/// Looked up by name rather than by index, so adding a rule does not renumber
/// every other test.
const AllocationRule* findRule(const AllocationRules& rules, std::string_view name) {
    for (const AllocationRule& rule : rules.all()) {
        if (rule.name == name) return &rule;
    }
    return nullptr;
}

AsmCapsConfig xnackReplay(bool on) {
    AsmCapsConfig caps;
    caps.enableXnackReplay = on;
    return caps;
}

AllocationRules gfx1250Rules(bool xnack) {
    AllocationRulesRegistry::registerAll();
    return AllocationRulesRegistry::forArch(raTestTriple(), xnackReplay(xnack));
}

/// s[dst:dst+1] = s_load_b64(s[addr:addr+1]) -- a two-DWORD scalar load, which
/// is the family the rule is about.
StinkyInstruction* createSLoadB64(BasicBlock* bb, int dstReg, int addrReg) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* load = builder.create(getMCIDByUOp(GFX::s_load_b64, kRaTestArch));
    load->addDestReg(StinkyRegister("s", dstReg, 2));
    load->addSrcReg(StinkyRegister("s", addrReg, 2));
    return load;
}

/// s[dst] = s_load_b32(s[addr:addr+1]) -- one DWORD, so it returns all or
/// nothing and can always replay.
StinkyInstruction* createSLoadB32(BasicBlock* bb, int dstReg, int addrReg) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* load = builder.create(getMCIDByUOp(GFX::s_load_b32, kRaTestArch));
    load->addDestReg(StinkyRegister("s", dstReg, 1));
    load->addSrcReg(StinkyRegister("s", addrReg, 2));
    return load;
}

/// s[dst:dst+3] = s_load_b128(s[addr:addr+1]) -- a four-DWORD destination, which
/// the assembler requires to be 4-aligned.
StinkyInstruction* createSLoadB128(BasicBlock* bb, int dstReg, int addrReg) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* load = builder.create(getMCIDByUOp(GFX::s_load_b128, kRaTestArch));
    load->addDestReg(StinkyRegister("s", dstReg, 4));
    load->addSrcReg(StinkyRegister("s", addrReg, 2));
    return load;
}

class Gfx1250AllocationRulesTest : public ::testing::Test {
   protected:
    void SetUp() override {
        func = std::make_unique<Function>("kernel");
        setFunctionArch(*func, kRaTestArch);
    }

    BasicBlock* block(const std::string& label) {
        return func->createBasicBlock(label);
    }

    std::unique_ptr<Function> func;
};

}  // namespace

TEST_F(Gfx1250AllocationRulesTest, DeclaresEveryRuleWithTheRightKind) {
    const AllocationRules rules = gfx1250Rules(/*xnack=*/true);
    EXPECT_TRUE(rules.problems().empty()) << rules.toString();

    const AllocationRule* smem = findRule(rules, kSmemRule);
    ASSERT_NE(smem, nullptr) << rules.toString();
    EXPECT_FALSE(smem->description.empty());
    // Interference, not placement: the hardware constraint is about when the
    // access reads versus writes.
    EXPECT_EQ(smem->kind(), RuleKind::Interference);

    // Both alignment rows are about which index a tuple may start on, full stop.
    for (const char* name : {kAlignRule, kVectorAlignRule}) {
        const AllocationRule* align = findRule(rules, name);
        ASSERT_NE(align, nullptr) << name << " missing from " << rules.toString();
        EXPECT_FALSE(align->description.empty()) << name;
        EXPECT_EQ(align->kind(), RuleKind::Placement) << name;
    }

    // Overlap, not interference: an early clobber of every source would keep
    // the accumulator off the destination too.
    const AllocationRule* overlap = findRule(rules, kOverlapRule);
    ASSERT_NE(overlap, nullptr) << rules.toString();
    EXPECT_FALSE(overlap->description.empty());
    EXPECT_EQ(overlap->kind(), RuleKind::Overlap);

    const AllocationRule* wmma = findRule(rules, kWmmaRule);
    ASSERT_NE(wmma, nullptr) << rules.toString();
    EXPECT_FALSE(wmma->description.empty());
    EXPECT_EQ(wmma->kind(), RuleKind::Pairing);

    const AllocationRule* pin = findRule(rules, kPinRule);
    ASSERT_NE(pin, nullptr) << rules.toString();
    EXPECT_FALSE(pin->description.empty());
    EXPECT_EQ(pin->kind(), RuleKind::Pin);

    // An equality between values, which is what an offset relation is.
    const AllocationRule* shape = findRule(rules, kShapeRule);
    ASSERT_NE(shape, nullptr) << rules.toString();
    EXPECT_FALSE(shape->description.empty());
    EXPECT_EQ(shape->kind(), RuleKind::Offset);

    const AllocationRule* pinAccumulator = findRule(rules, kPinAccumulatorRule);
    ASSERT_NE(pinAccumulator, nullptr) << rules.toString();
    EXPECT_FALSE(pinAccumulator->description.empty());
    EXPECT_EQ(pinAccumulator->kind(), RuleKind::Pin);
}

TEST_F(Gfx1250AllocationRulesTest, TheShapeAndAccumulatorPinRulesShipOff) {
    // Both are alternatives to ProducerPinMatrix, chosen per kernel with
    // matrix=. Shipping either Active would change every kernel's colouring.
    const AllocationRules rules = gfx1250Rules(/*xnack=*/true);
    for (const char* name : {kShapeRule, kPinAccumulatorRule}) {
        ASSERT_NE(findRule(rules, name), nullptr) << name;
        EXPECT_EQ(findRule(rules, name)->status, RuleStatus::Off) << name;
    }
}

TEST_F(Gfx1250AllocationRulesTest, TheThreeMatrixRulesCarryTheRolesMatrixChoosesBy) {
    // matrix= chooses by role, so a rule without its role would be out of reach
    // of every placement, and a role on another rule would hand that rule over.
    const AllocationRules rules = gfx1250Rules(/*xnack=*/true);
    ASSERT_NE(findRule(rules, kPinRule), nullptr);
    ASSERT_NE(findRule(rules, kShapeRule), nullptr);
    ASSERT_NE(findRule(rules, kPinAccumulatorRule), nullptr);
    EXPECT_EQ(findRule(rules, kPinRule)->role, MatrixRole::Pin);
    EXPECT_EQ(findRule(rules, kShapeRule)->role, MatrixRole::Shape);
    EXPECT_EQ(findRule(rules, kPinAccumulatorRule)->role, MatrixRole::PinAccumulator);
    for (const char* name : {kSmemRule, kAlignRule, kVectorAlignRule, kOverlapRule, kWmmaRule}) {
        ASSERT_NE(findRule(rules, name), nullptr) << name;
        EXPECT_EQ(findRule(rules, name)->role, MatrixRole::None) << name;
    }
    EXPECT_EQ(AllocationRulesRegistry::matrixRuleNames(),
              (std::vector<std::string>{kPinAccumulatorRule, kPinRule, kShapeRule}));
}

TEST_F(Gfx1250AllocationRulesTest, EveryRuleIsActive) {
    // The SMEM one was promoted after its audit came back silent; both alignment
    // rows are encoding requirements that were never optional, and so is the
    // matrix overlap row. Demoting any of them should have to change this line
    // and say why.
    const AllocationRules rules = gfx1250Rules(/*xnack=*/true);
    for (const char* name : {kSmemRule, kAlignRule, kVectorAlignRule, kOverlapRule, kPinRule}) {
        ASSERT_NE(findRule(rules, name), nullptr) << name;
        EXPECT_EQ(findRule(rules, name)->status, RuleStatus::Active) << name;
    }
}

TEST_F(Gfx1250AllocationRulesTest, WithoutXnackReplayOnlyTheGatedRuleGoesInert) {
    // The gate is per rule, not per table. "Rule present, capability unset" and
    // "no rule" colour identically and want different fixes, so the gated one
    // must stay visible at Off.
    const AllocationRules rules = gfx1250Rules(/*xnack=*/false);
    ASSERT_NE(findRule(rules, kSmemRule), nullptr) << rules.toString();
    EXPECT_EQ(findRule(rules, kSmemRule)->status, RuleStatus::Off);

    // Both alignment rows are encoding requirements of every gfx1250 module, so
    // no capability can switch either off. The overlap and pin rows are
    // ungated the same way.
    for (const char* name : {kAlignRule, kVectorAlignRule, kOverlapRule, kPinRule}) {
        ASSERT_NE(findRule(rules, name), nullptr) << name;
        EXPECT_EQ(findRule(rules, name)->status, RuleStatus::Active) << name;
    }
}

TEST_F(Gfx1250AllocationRulesTest, WithoutTheCapabilityNoRangeIsWidened) {
    // The gate is the whole reason status is resolved at construction: a module
    // built without XNACK replay keeps the ranges it always had.
    BasicBlock* entry = block("entry");
    createSLoadB64(entry, 4, 0);
    ASSERT_TRUE(liftForAllocation(*func));

    const SSALiveIntervals base = computeSSALiveIntervals(*func);
    AllocationSetup setup(*func, RegClassSet::only(RegType::S), {}, gfx1250Rules(/*xnack=*/false));
    EXPECT_EQ(setup.context().intervals.toString(), base.toString());
}

TEST_F(Gfx1250AllocationRulesTest, ForcedActiveItSeparatesTheDestinationFromTheAddress) {
    // What promoting the rule would buy, exercised through the override hatch so
    // the assertion does not depend on the declared status.
    BasicBlock* entry = block("entry");
    StinkyInstruction* load = createSLoadB64(entry, 4, 0);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* address = ssaSourceValue(*load, 0);
    const StinkySSAValue* result = ssaDefinedValue(*load, 0);
    ASSERT_NE(address, nullptr);
    ASSERT_NE(result, nullptr);

    AllocationRules rules = gfx1250Rules(/*xnack=*/true);
    RuleOverrides force;
    force.activate.emplace_back(kSmemRule);
    ASSERT_TRUE(rules.unknownNames(force).empty());
    rules.force(force);

    const SSALiveIntervals base = computeSSALiveIntervals(*func);
    // The address dies at the load, so without the rule it and the result may
    // share a register. With it they may not.
    EXPECT_FALSE(base.overlap(address->valueId(), result->valueId()));
    AllocationSetup setup(*func, RegClassSet::only(RegType::S), {}, std::move(rules));
    EXPECT_TRUE(setup.context().intervals.overlap(address->valueId(), result->valueId()));
}

TEST_F(Gfx1250AllocationRulesTest, ForcedActiveTheColouringKeepsThemApart) {
    BasicBlock* entry = block("entry");
    StinkyInstruction* load = createSLoadB64(entry, 4, 0);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* address = ssaSourceValue(*load, 0);
    const StinkySSAValue* result = ssaDefinedValue(*load, 0);
    ASSERT_NE(address, nullptr);
    ASSERT_NE(result, nullptr);

    AllocationRules rules = gfx1250Rules(/*xnack=*/true);
    RuleOverrides force;
    force.activateAll = true;
    rules.force(force);

    AllocationSetup setup(*func, RegClassSet::only(RegType::S), {}, std::move(rules));
    GreedyAllocator allocator;
    Expected<AllocationResult> result_ = allocator.allocate(setup.context());
    ASSERT_TRUE(result_.hasValue()) << result_.getError();
    EXPECT_TRUE(verifyAllocation(*func, *result_, setup.context()).ok());
    EXPECT_NE(result_->assignmentOf(address->valueId()), result_->assignmentOf(result->valueId()));
}

TEST_F(Gfx1250AllocationRulesTest, WithoutTheRuleCompactionIntroducesTheOverlap) {
    // Why the rule exists, stated as a test. The address is a live-in dying at
    // the load and the destination is defined there, so half-open ranges let
    // them share -- and compaction takes the offer, producing exactly the
    // unrepairable case Gfx1250XnackHazardPass asserts on.
    //
    // This is the *current* behaviour, not the desired one. Promoting the rule
    // to Active is what makes it go away; this test then becomes the record of
    // what promotion bought.
    BasicBlock* entry = block("entry");
    StinkyInstruction* load = createSLoadB64(entry, 4, 0);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* address = ssaSourceValue(*load, 0);
    const StinkySSAValue* result = ssaDefinedValue(*load, 0);
    ASSERT_NE(address, nullptr);
    ASSERT_NE(result, nullptr);

    AllocationSetup setup(*func, RegClassSet::only(RegType::S));
    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> coloured = allocator.allocate(setup.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_EQ(coloured->assignmentOf(address->valueId()), coloured->assignmentOf(result->valueId()))
        << "if this stops overlapping, the rule may have become redundant";
}

TEST_F(Gfx1250AllocationRulesTest, ASingleDwordLoadIsNotInTheFamily) {
    // One DWORD returns all or nothing, so it can always replay and the rule
    // must not constrain it. Asserted through the rule rather than against the
    // predicate, which is private to the arch's TU.
    BasicBlock* entry = block("entry");
    StinkyInstruction* narrow = createSLoadB32(entry, 4, 0);
    StinkyInstruction* wide = createSLoadB64(entry, 6, 0);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationRules rules = gfx1250Rules(/*xnack=*/true);
    RuleOverrides force;
    force.activateAll = true;
    rules.force(force);

    EXPECT_EQ(rules.clobbersEarly(*narrow), nullptr);
    EXPECT_NE(rules.clobbersEarly(*wide), nullptr);
}

// ---------------------------------------------------------------------------
// ScalarTupleAlignment
// ---------------------------------------------------------------------------

TEST_F(Gfx1250AllocationRulesTest, AlignmentForbidsExactlyTheBasesTheAssemblerRejects) {
    const AllocationRules rules = gfx1250Rules(/*xnack=*/true);

    // A single SGPR sits anywhere.
    EXPECT_EQ(rules.forbidsBase(RegType::S, 1, 1), nullptr);
    EXPECT_EQ(rules.forbidsBase(RegType::S, 7, 1), nullptr);

    // A pair must be even.
    EXPECT_EQ(rules.forbidsBase(RegType::S, 2, 2), nullptr);
    ASSERT_NE(rules.forbidsBase(RegType::S, 1, 2), nullptr);
    EXPECT_EQ(rules.forbidsBase(RegType::S, 1, 2)->name, kAlignRule);

    // Quads and wider must be 4-aligned.
    EXPECT_EQ(rules.forbidsBase(RegType::S, 4, 4), nullptr);
    EXPECT_NE(rules.forbidsBase(RegType::S, 2, 4), nullptr);
    EXPECT_EQ(rules.forbidsBase(RegType::S, 8, 8), nullptr);
    EXPECT_NE(rules.forbidsBase(RegType::S, 6, 8), nullptr);
    EXPECT_EQ(rules.forbidsBase(RegType::S, 16, 16), nullptr);
    EXPECT_NE(rules.forbidsBase(RegType::S, 2, 16), nullptr);
}

// ---------------------------------------------------------------------------
// VectorTupleAlignment
// ---------------------------------------------------------------------------

TEST_F(Gfx1250AllocationRulesTest, VectorAlignmentForbidsExactlyTheBasesTheAssemblerRejects) {
    const AllocationRules rules = gfx1250Rules(/*xnack=*/true);

    // A single VGPR sits anywhere.
    EXPECT_EQ(rules.forbidsBase(RegType::V, 1, 1), nullptr);

    // Every width above one needs an even base and nothing more. Probed against
    // the assembler: v[2:9] and ds_load_b96 v[2:4] assemble, v[3:10] and v[3:5]
    // are rejected with "vgpr tuples must be 64 bit aligned". The odd bases are
    // the two the bf16 kernel emitted -- v[3:10] for a WMMA destination, v[9:12]
    // for a buffer_load_b128.
    for (uint32_t width : {2u, 3u, 4u, 8u, 16u}) {
        EXPECT_EQ(rules.forbidsBase(RegType::V, 2, width), nullptr) << "even, width " << width;
        for (uint32_t base : {3u, 9u}) {
            ASSERT_NE(rules.forbidsBase(RegType::V, base, width), nullptr)
                << "odd base " << base << ", width " << width;
            EXPECT_EQ(rules.forbidsBase(RegType::V, base, width)->name, kVectorAlignRule);
        }
    }

    // Flat where the scalar rule is width-based: the 4-DWORD tuple at base 2
    // accepted above is illegal for scalars, so neither rule's answer can stand
    // in for the other's. That is why these are two rows and not one predicate.
    EXPECT_NE(rules.forbidsBase(RegType::S, 2, 4), nullptr);
}

TEST_F(Gfx1250AllocationRulesTest, TheVectorRangeMovesOffAnOddBase) {
    // The reported failure, reduced. Lifting VGPRs put multi-DWORD vector ranges
    // in front of an allocator with no vector placement rule, and a 4-DWORD load
    // landed on v[9:12], which the assembler rejects. v0 is a live-in, so it is
    // pinned and leaves v1 as the lowest free index for compaction to reach for.
    BasicBlock* entry = block("entry");
    StinkyInstruction* load = createDsReadB128InBlock(entry, kRaTestArch, /*destReg=*/40,
                                                      /*addrReg=*/24);
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* use = builder.create(getMCIDByUOp(GFX::v_add_f32, kRaTestArch));
    use->addDestReg(StinkyRegister("v", 5, 1));
    use->addSrcReg(StinkyRegister("v", 40, 1));
    use->addSrcReg(StinkyRegister("v", 0, 1));  // live-in, pinned, live across the load
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* first = ssaDefinedValue(*load, 0);
    ASSERT_NE(first, nullptr);

    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {}, gfx1250Rules(/*xnack=*/true));
    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> coloured = allocator.allocate(setup.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, setup.context()).ok());

    const RegKey base = coloured->assignmentOf(first->valueId());
    EXPECT_EQ(base.idx % 2, 0u) << "the range landed on odd " << regKeyToString(base);
}

TEST_F(Gfx1250AllocationRulesTest, TheVerifierRejectsAMisalignedVectorRange) {
    // The enforcement point. Before this rule existed the verifier read the same
    // empty specification as the allocator and reported nothing, so a misaligned
    // range reached the assembler instead of being refused here.
    BasicBlock* entry = block("entry");
    StinkyInstruction* load = createDsReadB128InBlock(entry, kRaTestArch, /*destReg=*/40,
                                                      /*addrReg=*/24);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationResult misaligned = createLegacyColoring(*func);
    for (unsigned unit = 0; unit < 4; ++unit) {
        const StinkySSAValue* value = ssaDefinedValue(*load, unit);
        ASSERT_NE(value, nullptr) << "unit " << unit;
        misaligned.assign(value->valueId(), RegKey{RegType::V, 9 + unit, RegHalf::NONE});
    }

    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {}, gfx1250Rules(/*xnack=*/true));
    const AllocationVerificationResult checked =
        verifyAllocation(*func, misaligned, setup.context());
    EXPECT_FALSE(checked.ok());
    EXPECT_TRUE(contains(checked.toString(), kVectorAlignRule)) << checked.toString();
}

TEST_F(Gfx1250AllocationRulesTest, AlignmentSurvivesWithoutAnyCapability) {
    // It is an encoding requirement, so no module configuration turns it off.
    const AllocationRules rules = gfx1250Rules(/*xnack=*/false);
    EXPECT_NE(rules.forbidsBase(RegType::S, 1, 2), nullptr);
}

TEST_F(Gfx1250AllocationRulesTest, ThePairMovesOffAnOddBase) {
    // The reported failure: compaction packs a scalar pair against a pinned
    // live-in and lands on an odd index, which the assembler rejects with
    // "invalid register alignment".
    BasicBlock* entry = block("entry");
    StinkyInstruction* load = createSLoadB64(entry, 40, 24);
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* use = builder.create(getMCIDByUOp(GFX::s_add_u32, kRaTestArch));
    use->addDestReg(StinkyRegister("s", 5, 1));
    use->addSrcReg(StinkyRegister("s", 40, 1));
    use->addSrcReg(StinkyRegister("s", 0, 1));  // s0 is a live-in, pinned, live across the load
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* first = ssaDefinedValue(*load, 0);
    ASSERT_NE(first, nullptr);

    AllocationSetup setup(*func, RegClassSet::only(RegType::S), {}, gfx1250Rules(/*xnack=*/true));
    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> coloured = allocator.allocate(setup.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, setup.context()).ok());

    const RegKey base = coloured->assignmentOf(first->valueId());
    EXPECT_EQ(base.idx % 2, 0u) << "the pair landed on odd " << regKeyToString(base);
}

TEST_F(Gfx1250AllocationRulesTest, TheVerifierRejectsAMisalignedPair) {
    // The enforcement point: a policy that ignored alignment produces a refused
    // colouring rather than assembly the assembler will not accept.
    BasicBlock* entry = block("entry");
    StinkyInstruction* load = createSLoadB64(entry, 40, 24);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* first = ssaDefinedValue(*load, 0);
    const StinkySSAValue* second = ssaDefinedValue(*load, 1);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);

    AllocationResult misaligned = createLegacyColoring(*func);
    misaligned.assign(first->valueId(), RegKey{RegType::S, 1, RegHalf::NONE});
    misaligned.assign(second->valueId(), RegKey{RegType::S, 2, RegHalf::NONE});

    AllocationSetup setup(*func, RegClassSet::only(RegType::S), {}, gfx1250Rules(/*xnack=*/true));
    const AllocationVerificationResult checked =
        verifyAllocation(*func, misaligned, setup.context());
    EXPECT_FALSE(checked.ok());
    EXPECT_TRUE(contains(checked.toString(), kAlignRule)) << checked.toString();
}

TEST_F(Gfx1250AllocationRulesTest, TheAuditIsSilentOnAnAlignedProducerColouring) {
    // The producer's own registers assemble today, so activating alignment
    // refuses nothing that used to work.
    BasicBlock* entry = block("entry");
    createSLoadB64(entry, 40, 24);
    createSLoadB128(entry, 44, 26);
    ASSERT_TRUE(liftForAllocation(*func));

    EXPECT_TRUE(
        auditRules(*func, createLegacyColoring(*func), gfx1250Rules(/*xnack=*/true)).empty());
}

// ---------------------------------------------------------------------------
// Audit
// ---------------------------------------------------------------------------

TEST_F(Gfx1250AllocationRulesTest, TheAuditReportsAProducerColouringThatAlreadyOverlaps) {
    // s[0:1] = s_load_b64(s[0:1]) -- the producer writes the register it reads,
    // which is exactly what the rule exists to prevent. Audit is how you find
    // out whether a corpus does this before switching the rule on.
    BasicBlock* entry = block("entry");
    createSLoadB64(entry, 0, 0);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::vector<std::string> findings =
        auditRules(*func, createLegacyColoring(*func), gfx1250Rules(/*xnack=*/true));
    ASSERT_FALSE(findings.empty()) << "the self-overlap should have been reported";
    EXPECT_TRUE(findings.front().find(kSmemRule) != std::string::npos) << findings.front();
}

TEST_F(Gfx1250AllocationRulesTest, TheAuditIsSilentOnADisjointProducerColouring) {
    // What TensileLite already emits when EnableXnackReplay is set: the address
    // and the destination are deliberately kept apart.
    BasicBlock* entry = block("entry");
    createSLoadB64(entry, 4, 0);
    ASSERT_TRUE(liftForAllocation(*func));

    EXPECT_TRUE(
        auditRules(*func, createLegacyColoring(*func), gfx1250Rules(/*xnack=*/true)).empty());
}

// ---------------------------------------------------------------------------
// WmmaAccumulatorReuse
// ---------------------------------------------------------------------------

namespace {

/// `v_wmma_f32_16x16x32_bf16 dst, a, b, c` -- c is the src2 accumulator.
StinkyInstruction* createWmmaBf16(BasicBlock* bb, int dst, int a, int b, int c) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* wmma =
        builder.create(getMCIDByUOp(GFX::v_wmma_f32_16x16x32_bf16, kRaTestArch));
    wmma->addDestReg(StinkyRegister("v", dst, 8));
    wmma->addSrcReg(StinkyRegister("v", a, 8));
    wmma->addSrcReg(StinkyRegister("v", b, 8));
    wmma->addSrcReg(StinkyRegister("v", c, 8));
    return wmma;
}

/// Eight `v<base+i> = v_mov_b32 0`, so a tuple is function-defined and free to
/// move rather than a pinned live-in.
void defineTuple(BasicBlock* bb, int base) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    for (int unit = 0; unit < 8; ++unit) {
        StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
        mov->addDestReg(StinkyRegister("v", base + unit, 1));
        mov->addSrcReg(StinkyRegister(0));
    }
}

/// One read per DWORD of `v[base:base+count-1]`, so every member of a tuple has
/// a use and the block carries weight.
void useTuple(BasicBlock* bb, int base, int sink, int count = 8) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    for (int unit = 0; unit < count; ++unit) {
        StinkyInstruction* add = builder.create(getMCIDByUOp(GFX::v_add_f32, kRaTestArch));
        add->addDestReg(StinkyRegister("v", sink + unit, 1));
        add->addSrcReg(StinkyRegister("v", base + unit, 1));
        add->addSrcReg(StinkyRegister("v", base + unit, 1));
    }
}

/// `v[base:base+3] = ds_load_b128 v<addr>` -- a four-wide vector tuple that
/// competes for registers without asking for any pairing of its own.
void loadQuad(BasicBlock* bb, int base, int addr) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* load = builder.create(getMCIDByUOp(GFX::ds_load_b128, kRaTestArch));
    load->addDestReg(StinkyRegister("v", base, 4));
    load->addSrcReg(StinkyRegister("v", addr, 1));
}

/// The shipped table with the accumulator rule forced to a known status, so
/// these tests keep measuring the rule rather than whatever it ships as.
AllocationRules gfx1250RulesWithAccumulatorReuse(bool on = true) {
    AllocationRules rules = gfx1250Rules(/*xnack=*/true);
    RuleOverrides forced;
    if (on)
        forced.activate = {kWmmaRule};
    else
        forced.disable = {kWmmaRule};
    // ProducerPinMatrix would freeze dest at its producer index and so hide the
    // reuse the rest of this block is about. MatrixDestinationOverlap would
    // too: these chains do not accumulate in place, so it keeps each C off
    // its D.
    forced.disable.push_back(kPinRule);
    forced.disable.push_back(kOverlapRule);
    rules.force(forced);
    return rules;
}

}  // namespace

TEST_F(Gfx1250AllocationRulesTest, TheAccumulatorPairingNamesEveryDwordOfTheTuple) {
    // One preference per DWORD, destination unit i against accumulator unit i.
    // Pairing only the bases would leave the other seven registers free to
    // drift, and the rule would report itself satisfied having achieved little.
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/340);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {},
                          gfx1250RulesWithAccumulatorReuse());
    const std::span<const Preference> prefs = setup.constraints().preferences();
    ASSERT_EQ(prefs.size(), 8u) << "expected one pairing per DWORD of the tuple";

    const std::vector<StinkySSAValue*> accumulator = ssaSourceUnits(*wmma, 2);
    ASSERT_EQ(accumulator.size(), 8u);
    for (unsigned unit = 0; unit < 8; ++unit) {
        const StinkySSAValue* dest = ssaDefinedValue(*wmma, unit);
        ASSERT_NE(dest, nullptr) << "unit " << unit;
        ASSERT_NE(accumulator[unit], nullptr) << "unit " << unit;
        EXPECT_EQ(prefs[unit].a, dest->valueId()) << "unit " << unit;
        EXPECT_EQ(prefs[unit].b, accumulator[unit]->valueId()) << "unit " << unit;
    }
}

TEST_F(Gfx1250AllocationRulesTest, TheDestinationReusesTheAccumulatorOnlyWithTheRuleOn) {
    // The accumulator is a live-in that stays at v340 and dies at the WMMA, so
    // its registers are free for the destination afterwards. The destination
    // has no reason to take them: with v[100:107] withheld, first-fit gives it
    // v0. The pairing is what sends it to v340 instead.
    //
    // Withholding its own registers is what leaves anything to observe. A block
    // sits on its hint when the registers are free and no preference outranks
    // that, so a destination still able to reach v[100:107] would never move.
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/340);
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* use = builder.create(getMCIDByUOp(GFX::v_add_f32, kRaTestArch));
    use->addDestReg(StinkyRegister("v", 40, 1));
    use->addSrcReg(StinkyRegister("v", 100, 1));
    use->addSrcReg(StinkyRegister("v", 101, 1));
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* dest = ssaDefinedValue(*wmma, 0);
    ASSERT_NE(dest, nullptr);
    GreedyAllocator allocator;

    AllocationSetup off(*func, RegClassSet::only(RegType::V), {},
                        gfx1250RulesWithAccumulatorReuse(/*on=*/false));
    off.target().reserve(RegType::V, 100, 8);
    Expected<AllocationResult> without = allocator.allocate(off.context());
    ASSERT_TRUE(without.hasValue()) << without.getError();
    EXPECT_EQ(without->assignmentOf(dest->valueId()).idx, 0u);

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {},
                       gfx1250RulesWithAccumulatorReuse());
    on.target().reserve(RegType::V, 100, 8);
    Expected<AllocationResult> with = allocator.allocate(on.context());
    ASSERT_TRUE(with.hasValue()) << with.getError();
    EXPECT_TRUE(verifyAllocation(*func, *with, on.context()).ok());
    EXPECT_EQ(with->assignmentOf(dest->valueId()).idx, 340u) << with->toString();
}

TEST_F(Gfx1250AllocationRulesTest, FoldingPairsAnAccumulatorScoringWouldHaveLost) {
    // The shape the rule loses to when it only scores. The accumulator is
    // placed first and packs low; a later tuple takes those registers once it
    // dies and outlives the destination; so by the time the destination is
    // placed, the register its preference names is no longer free for its
    // range and the pair comes apart.
    //
    // Folding the two before anything is placed removes the window: one block
    // covers both lives, so the later tuple never gets the chance.
    BasicBlock* entry = block("entry");
    defineTuple(entry, /*base=*/340);
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/340);
    // Two loads, born where the accumulator dies and gone before the
    // destination is. Short and much used, so they are placed first.
    loadQuad(entry, /*base=*/200, /*addr=*/400);
    loadQuad(entry, /*base=*/204, /*addr=*/400);
    useTuple(entry, /*base=*/200, /*sink=*/700, /*count=*/4);
    useTuple(entry, /*base=*/204, /*sink=*/704, /*count=*/4);
    useTuple(entry, /*base=*/320, /*sink=*/740);  // filler, to lengthen the destination
    useTuple(entry, /*base=*/100, /*sink=*/720);  // the destination dies last
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* dest = ssaDefinedValue(*wmma, 0);
    const std::vector<StinkySSAValue*> accumulator = ssaSourceUnits(*wmma, 2);
    ASSERT_NE(dest, nullptr);
    ASSERT_EQ(accumulator.size(), 8u);
    ASSERT_NE(accumulator[0], nullptr);
    CompactingGreedyAllocator allocator;

    AllocationSetup off(*func, RegClassSet::only(RegType::V), {},
                        gfx1250RulesWithAccumulatorReuse(/*on=*/false));
    Expected<AllocationResult> without = allocator.allocate(off.context());
    ASSERT_TRUE(without.hasValue()) << without.getError();
    // If this ever ties on its own the test has stopped measuring anything.
    ASSERT_NE(without->assignmentOf(dest->valueId()).idx,
              without->assignmentOf(accumulator[0]->valueId()).idx)
        << without->toString();

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {},
                       gfx1250RulesWithAccumulatorReuse());
    Expected<AllocationResult> with = allocator.allocate(on.context());
    ASSERT_TRUE(with.hasValue()) << with.getError();
    EXPECT_TRUE(verifyAllocation(*func, *with, on.context()).ok());
    EXPECT_EQ(with->assignmentOf(dest->valueId()).idx,
              with->assignmentOf(accumulator[0]->valueId()).idx)
        << with->toString();
}

namespace {

/// Three WMMAs accumulating in turn, with loads competing for the low
/// registers in between.
///
/// The competitors matter. Without them each accumulator dies exactly where
/// the next one is born, so first-fit hands base 0 down the whole chain and a
/// test would pass with the rule switched off. The loads take those registers
/// first, so a scattered chain is what happens unless the rule prevents it.
void buildCompetedChain(BasicBlock* entry, std::vector<StinkyInstruction*>& chain) {
    defineTuple(entry, /*base=*/340);
    defineTuple(entry, /*base=*/360);
    chain.push_back(createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/340));
    // A second, unrelated accumulator. It is eight wide, so both placement
    // policies weigh it against the chain rather than leaving it until last,
    // and it lives and dies inside the first link alone. That sends the first
    // link high while the two after it stay low.
    createWmmaBf16(entry, /*dst=*/200, /*a=*/300, /*b=*/320, /*c=*/360);
    useTuple(entry, /*base=*/200, /*sink=*/700);
    useTuple(entry, /*base=*/320, /*sink=*/740);  // filler, to lengthen the link
    chain.push_back(createWmmaBf16(entry, /*dst=*/108, /*a=*/300, /*b=*/320, /*c=*/100));
    chain.push_back(createWmmaBf16(entry, /*dst=*/116, /*a=*/300, /*b=*/320, /*c=*/108));
    useTuple(entry, /*base=*/116, /*sink=*/720);
}

/// How many distinct registers the chain head and every destination land on.
/// One when the whole chain folded, more when it came apart.
size_t basesUsedBy(const AllocationResult& coloured, StinkySSAValue* head,
                   const std::vector<StinkyInstruction*>& chain) {
    std::set<uint32_t> bases{coloured.assignmentOf(head->valueId()).idx};
    for (const StinkyInstruction* wmma : chain) {
        const StinkySSAValue* dest = ssaDefinedValue(*wmma, 0);
        if (dest != nullptr) bases.insert(coloured.assignmentOf(dest->valueId()).idx);
    }
    return bases.size();
}

}  // namespace

TEST_F(Gfx1250AllocationRulesTest, AnAccumulatorChainFoldsIntoOneBlock) {
    // Each pairing is checked against the block as it stands, so the second
    // link joins the block the first one built. That is what turns a run of
    // separate tuples back into the one register range the producer uses, and
    // pairing only the first link would not.
    BasicBlock* entry = block("entry");
    std::vector<StinkyInstruction*> chain;
    buildCompetedChain(entry, chain);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::vector<StinkySSAValue*> head = ssaSourceUnits(*chain.front(), 2);
    ASSERT_EQ(head.size(), 8u);
    ASSERT_NE(head[0], nullptr);
    CompactingGreedyAllocator allocator;

    AllocationSetup off(*func, RegClassSet::only(RegType::V), {},
                        gfx1250RulesWithAccumulatorReuse(/*on=*/false));
    Expected<AllocationResult> without = allocator.allocate(off.context());
    ASSERT_TRUE(without.hasValue()) << without.getError();
    // If the chain ever lands on one register by itself, this test has stopped
    // measuring the rule.
    ASSERT_GT(basesUsedBy(*without, head[0], chain), 1u) << without->toString();

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {},
                       gfx1250RulesWithAccumulatorReuse());
    Expected<AllocationResult> coloured = allocator.allocate(on.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, on.context()).ok());
    EXPECT_EQ(basesUsedBy(*coloured, head[0], chain), 1u) << coloured->toString();
}

TEST_F(Gfx1250AllocationRulesTest, TheChainFoldsUnderTheShippingAllocatorToo) {
    // greedy-compact-freedom is what the pipeline runs, and folding rewrites
    // placementFreedom, which is the number that policy orders on. Without this
    // the allocator that ships is covered by nothing.
    BasicBlock* entry = block("entry");
    std::vector<StinkyInstruction*> chain;
    buildCompetedChain(entry, chain);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::vector<StinkySSAValue*> head = ssaSourceUnits(*chain.front(), 2);
    ASSERT_EQ(head.size(), 8u);
    ASSERT_NE(head[0], nullptr);
    FreedomOrderedGreedyAllocator allocator;

    AllocationSetup off(*func, RegClassSet::only(RegType::V), {},
                        gfx1250RulesWithAccumulatorReuse(/*on=*/false));
    Expected<AllocationResult> without = allocator.allocate(off.context());
    ASSERT_TRUE(without.hasValue()) << without.getError();
    ASSERT_GT(basesUsedBy(*without, head[0], chain), 1u) << without->toString();

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {},
                       gfx1250RulesWithAccumulatorReuse());
    Expected<AllocationResult> coloured = allocator.allocate(on.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, on.context()).ok());
    EXPECT_EQ(basesUsedBy(*coloured, head[0], chain), 1u) << coloured->toString();
}

TEST_F(Gfx1250AllocationRulesTest, AnAccumulatorUnderACeilingIsNotFolded) {
    // The accumulator doubles as a scale operand, whose field selects no
    // s_set_vgpr_msb slot and so reaches the first bank only. That ceiling
    // belongs to those two registers. Folding would hand it to the
    // destination as well, and in a real kernel to a whole accumulator chain,
    // confining all of it to v0-v255 to buy one pairing. Decline instead and
    // let scoring try.
    BasicBlock* entry = block("entry");
    defineTuple(entry, /*base=*/340);
    // Before the WMMA, not after, so the accumulator still dies at the WMMA.
    // Read afterwards it would simply be live, and interference rather than
    // the ceiling would be what declined the fold.
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* scaled =
        builder.create(getMCIDByUOp(GFX::v_wmma_scale16_f32_16x16x128_f8f6f4, kRaTestArch));
    scaled->addDestReg(StinkyRegister("v", 500, 8));
    scaled->addSrcReg(StinkyRegister("v", 510, 8));
    scaled->addSrcReg(StinkyRegister("v", 520, 8));
    scaled->addSrcReg(StinkyRegister(0));
    scaled->addSrcReg(StinkyRegister("v", 340, 2));  // the accumulator, as a scale
    // Low, because a live-in scale operand has to start somewhere its own
    // field can reach or the colouring refuses before folding is even asked.
    scaled->addSrcReg(StinkyRegister("v", 10, 2));
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/340);
    // The same competitors as the test above. Without them the destination
    // reuses the accumulator's registers by ordinary first-fit, and the two
    // colourings look alike whether folding happened or not.
    loadQuad(entry, /*base=*/200, /*addr=*/400);
    loadQuad(entry, /*base=*/204, /*addr=*/400);
    useTuple(entry, /*base=*/200, /*sink=*/700, /*count=*/4);
    useTuple(entry, /*base=*/204, /*sink=*/704, /*count=*/4);
    useTuple(entry, /*base=*/320, /*sink=*/740);
    useTuple(entry, /*base=*/100, /*sink=*/720);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* dest = ssaDefinedValue(*wmma, 0);
    const std::vector<StinkySSAValue*> accumulator = ssaSourceUnits(*wmma, 2);
    ASSERT_NE(dest, nullptr);
    ASSERT_EQ(accumulator.size(), 8u);
    ASSERT_NE(accumulator[0], nullptr);

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {},
                       gfx1250RulesWithAccumulatorReuse());
    // The fixture is only worth anything while the ceiling is really there.
    ASSERT_LT(on.constraints().maxIndexFor(accumulator[0]->valueId()), 1024u);
    ASSERT_EQ(on.constraints().maxIndexFor(dest->valueId()), std::numeric_limits<uint32_t>::max());

    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> coloured = allocator.allocate(on.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, on.context()).ok());
    EXPECT_NE(coloured->assignmentOf(dest->valueId()).idx,
              coloured->assignmentOf(accumulator[0]->valueId()).idx)
        << coloured->toString();
}

TEST_F(Gfx1250AllocationRulesTest, AnAccumulatorReadAgainLaterIsNotFolded) {
    // The accumulator is read after the WMMA, so the two are live together and
    // one register cannot hold both. Folding has to decline this: the rule is a
    // preference, and a preference that overrode liveness would miscompile.
    BasicBlock* entry = block("entry");
    defineTuple(entry, /*base=*/340);
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/340);
    useTuple(entry, /*base=*/340, /*sink=*/700);  // the accumulator, read again
    useTuple(entry, /*base=*/100, /*sink=*/720);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* dest = ssaDefinedValue(*wmma, 0);
    const std::vector<StinkySSAValue*> accumulator = ssaSourceUnits(*wmma, 2);
    ASSERT_NE(dest, nullptr);
    ASSERT_EQ(accumulator.size(), 8u);
    ASSERT_NE(accumulator[0], nullptr);

    CompactingGreedyAllocator allocator;
    AllocationSetup on(*func, RegClassSet::only(RegType::V), {},
                       gfx1250RulesWithAccumulatorReuse());
    Expected<AllocationResult> coloured = allocator.allocate(on.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, on.context()).ok());
    EXPECT_NE(coloured->assignmentOf(dest->valueId()).idx,
              coloured->assignmentOf(accumulator[0]->valueId()).idx)
        << coloured->toString();
}

TEST_F(Gfx1250AllocationRulesTest, FollowingHintsStillReproducesTheProducer) {
    // Folding is off wherever hints are on. The producer's numbering is what
    // that mode exists to reproduce, and a folded pair the producer kept apart
    // has no agreed hint left to follow.
    BasicBlock* entry = block("entry");
    defineTuple(entry, /*base=*/340);
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/340);
    useTuple(entry, /*base=*/100, /*sink=*/700);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* dest = ssaDefinedValue(*wmma, 0);
    ASSERT_NE(dest, nullptr);

    GreedyAllocator allocator;
    AllocationSetup on(*func, RegClassSet::only(RegType::V), {},
                       gfx1250RulesWithAccumulatorReuse());
    Expected<AllocationResult> coloured = allocator.allocate(on.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_EQ(coloured->assignmentOf(dest->valueId()).idx, 100u) << coloured->toString();
}

// ---------------------------------------------------------------------------
// ProducerPinMatrix
// ---------------------------------------------------------------------------

namespace {

AllocationRules gfx1250RulesWithProducerPin(bool on = true) {
    AllocationRules rules = gfx1250Rules(/*xnack=*/true);
    RuleOverrides forced;
    if (on)
        forced.activate = {kPinRule};
    else
        forced.disable = {kPinRule};
    // Reuse would send dest onto C, which is not what this block is measuring.
    forced.disable.push_back(kWmmaRule);
    rules.force(forced);
    return rules;
}

}  // namespace

TEST_F(Gfx1250AllocationRulesTest, CompactionKeepsAPinnedMatrixDestinationAtTheProducerRegister) {
    // Dest is defined by the WMMA, so it is free to move. Compaction without the
    // pin packs A, B and C into v[0:23] and takes v24, the first base clear of
    // all three, which the WMMA reads late. The pin is what keeps v[100:107].
    // The add is not a matrix instruction, so it stays free to pack.
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/340);
    StinkyInstruction* add =
        createVAddInBlock(entry, kRaTestArch, /*dest=*/40, /*src0=*/100, /*src1=*/101);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* dest = ssaDefinedValue(*wmma, 0);
    const StinkySSAValue* addDest = ssaDefinedValue(*add, 0);
    ASSERT_NE(dest, nullptr);
    ASSERT_NE(addDest, nullptr);
    CompactingGreedyAllocator allocator;

    AllocationSetup off(*func, RegClassSet::only(RegType::V), {},
                        gfx1250RulesWithProducerPin(/*on=*/false));
    Expected<AllocationResult> without = allocator.allocate(off.context());
    ASSERT_TRUE(without.hasValue()) << without.getError();
    EXPECT_EQ(without->assignmentOf(dest->valueId()).idx, 24u) << without->toString();

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {}, gfx1250RulesWithProducerPin());
    EXPECT_TRUE(on.constraints().isPinned(dest->valueId())) << on.constraints().toString();
    EXPECT_FALSE(on.constraints().isPinned(addDest->valueId())) << on.constraints().toString();
    Expected<AllocationResult> with = allocator.allocate(on.context());
    ASSERT_TRUE(with.hasValue()) << with.getError();
    EXPECT_TRUE(verifyAllocation(*func, *with, on.context()).ok());
    EXPECT_EQ(with->assignmentOf(dest->valueId()).idx, 100u) << with->toString();
}

// ---------------------------------------------------------------------------
// ProducerShapeMatrix and ProducerPinAccumulator
// ---------------------------------------------------------------------------

namespace {

/// The shipped table with \p activate on and ProducerPinMatrix, the
/// accumulator pairing and MatrixDestinationOverlap off, so nothing but the
/// rules named holds a matrix operand in place. The last ties an in-place
/// accumulator to its destination.
AllocationRules gfx1250RulesWith(std::vector<std::string> activate) {
    AllocationRules rules = gfx1250Rules(/*xnack=*/true);
    RuleOverrides forced;
    forced.activate = std::move(activate);
    forced.disable = {kPinRule, kWmmaRule, kOverlapRule};
    rules.force(forced);
    return rules;
}

/// Does any affinity set name both \p a and \p b?
bool tiedTogether(const AllocationConstraints& constraints, SSAValueID a, SSAValueID b) {
    for (const AffinitySet& set : constraints.affinitySets()) {
        const auto has = [&](SSAValueID id) {
            return std::find(set.members.begin(), set.members.end(), id) != set.members.end();
        };
        if (has(a) && has(b)) return true;
    }
    return false;
}

/// buildCompetedChain's shape, written the way TensileLite writes it: every
/// link accumulates in place on v[100:107]. The competitors are the same, so
/// without a rule holding it the chain still comes apart.
void buildCompetedInPlaceChain(BasicBlock* entry, std::vector<StinkyInstruction*>& chain) {
    defineTuple(entry, /*base=*/100);
    defineTuple(entry, /*base=*/360);
    chain.push_back(createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/100));
    createWmmaBf16(entry, /*dst=*/200, /*a=*/300, /*b=*/320, /*c=*/360);
    useTuple(entry, /*base=*/200, /*sink=*/700);
    useTuple(entry, /*base=*/320, /*sink=*/740);
    chain.push_back(createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/100));
    chain.push_back(createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/100));
    useTuple(entry, /*base=*/100, /*sink=*/720);
}

}  // namespace

TEST_F(Gfx1250AllocationRulesTest, TheShapeRuleKeepsAnInPlaceChainTogetherAnywhere) {
    // The producer keeps the chain on v[100:107]. The shape rule keeps it on one
    // range too, but compaction is free to choose which, so it lands below.
    BasicBlock* entry = block("entry");
    std::vector<StinkyInstruction*> chain;
    buildCompetedInPlaceChain(entry, chain);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::vector<StinkySSAValue*> head = ssaSourceUnits(*chain.front(), 2);
    ASSERT_EQ(head.size(), 8u);
    ASSERT_NE(head[0], nullptr);
    CompactingGreedyAllocator allocator;

    AllocationSetup off(*func, RegClassSet::only(RegType::V), {}, gfx1250RulesWith({}));
    Expected<AllocationResult> without = allocator.allocate(off.context());
    ASSERT_TRUE(without.hasValue()) << without.getError();
    // If the chain ever lands on one register by itself, this test has stopped
    // measuring the rule.
    ASSERT_GT(basesUsedBy(*without, head[0], chain), 1u) << without->toString();

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {}, gfx1250RulesWith({kShapeRule}));
    Expected<AllocationResult> coloured = allocator.allocate(on.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, on.context()).ok());
    EXPECT_EQ(basesUsedBy(*coloured, head[0], chain), 1u) << coloured->toString();
    EXPECT_NE(coloured->assignmentOf(head[0]->valueId()).idx, 100u) << coloured->toString();
}

TEST_F(Gfx1250AllocationRulesTest, TheShapeRuleTiesEachRoundOfARotatingTile) {
    // A is loaded into v[300:307] twice, once per round. The two loads define
    // different values; the producer kept them on one tuple, and so does the rule.
    BasicBlock* entry = block("entry");
    defineTuple(entry, /*base=*/100);
    defineTuple(entry, /*base=*/320);
    loadQuad(entry, /*base=*/300, /*addr=*/50);
    loadQuad(entry, /*base=*/304, /*addr=*/50);
    StinkyInstruction* first = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/100);
    loadQuad(entry, /*base=*/300, /*addr=*/51);
    loadQuad(entry, /*base=*/304, /*addr=*/51);
    StinkyInstruction* second = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/100);
    useTuple(entry, /*base=*/100, /*sink=*/720);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::vector<StinkySSAValue*> roundOne = ssaSourceUnits(*first, 0);
    const std::vector<StinkySSAValue*> roundTwo = ssaSourceUnits(*second, 0);
    ASSERT_EQ(roundOne.size(), 8u);
    ASSERT_EQ(roundTwo.size(), 8u);
    ASSERT_NE(roundOne[0]->valueId(), roundTwo[0]->valueId());

    AllocationSetup off(*func, RegClassSet::only(RegType::V), {}, gfx1250RulesWith({}));
    EXPECT_FALSE(tiedTogether(off.constraints(), roundOne[0]->valueId(), roundTwo[0]->valueId()));

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {}, gfx1250RulesWith({kShapeRule}));
    for (size_t unit = 0; unit < 8; ++unit) {
        EXPECT_TRUE(
            tiedTogether(on.constraints(), roundOne[unit]->valueId(), roundTwo[unit]->valueId()))
            << "unit " << unit;
    }
    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> coloured = allocator.allocate(on.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, on.context()).ok());
    EXPECT_EQ(coloured->assignmentOf(roundOne[0]->valueId()),
              coloured->assignmentOf(roundTwo[0]->valueId()))
        << coloured->toString();
}

TEST_F(Gfx1250AllocationRulesTest, TupleShapesThatOverlapInTheProducerStayApart) {
    // The tail-loop case: one WMMA reads B at v[858:865], a later one at
    // v[860:867]. The value on v860 is unit 2 of the first tuple and unit 0 of
    // the second. Tying by register would join them and so chain both tuples
    // into one ten-wide block; tying by tuple keeps each tile its own.
    BasicBlock* entry = block("entry");
    defineTuple(entry, /*base=*/100);
    defineTuple(entry, /*base=*/858);
    StinkyInstruction* first = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/858, /*c=*/100);
    defineTuple(entry, /*base=*/860);
    StinkyInstruction* second = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/860, /*c=*/100);
    useTuple(entry, /*base=*/100, /*sink=*/720);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::vector<StinkySSAValue*> lower = ssaSourceUnits(*first, 1);
    const std::vector<StinkySSAValue*> upper = ssaSourceUnits(*second, 1);
    ASSERT_EQ(lower.size(), 8u);
    ASSERT_EQ(upper.size(), 8u);

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {}, gfx1250RulesWith({kShapeRule}));
    for (size_t unit = 0; unit < 8; ++unit) {
        for (size_t other = 0; other < 8; ++other) {
            EXPECT_FALSE(
                tiedTogether(on.constraints(), lower[unit]->valueId(), upper[other]->valueId()))
                << "unit " << unit << " of v[858:865] and unit " << other << " of v[860:867]";
        }
    }
    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> coloured = allocator.allocate(on.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, on.context()).ok());
}

TEST_F(Gfx1250AllocationRulesTest, TheAccumulatorPinHoldsDAndCButNotAOrB) {
    // ProducerPinMatrix pins every slotted operand. The accumulator pin pins the
    // dst and src2 fields only, so A and B are left for the shape rule to move.
    BasicBlock* entry = block("entry");
    defineTuple(entry, /*base=*/100);
    defineTuple(entry, /*base=*/300);
    defineTuple(entry, /*base=*/320);
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/100);
    useTuple(entry, /*base=*/100, /*sink=*/720);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* dest = ssaDefinedValue(*wmma, 0);
    const std::vector<StinkySSAValue*> a = ssaSourceUnits(*wmma, 0);
    const std::vector<StinkySSAValue*> b = ssaSourceUnits(*wmma, 1);
    const std::vector<StinkySSAValue*> c = ssaSourceUnits(*wmma, 2);
    ASSERT_NE(dest, nullptr);
    ASSERT_EQ(a.size(), 8u);
    ASSERT_EQ(b.size(), 8u);
    ASSERT_EQ(c.size(), 8u);

    AllocationSetup accumulators(*func, RegClassSet::only(RegType::V), {},
                                 gfx1250RulesWith({kPinAccumulatorRule, kShapeRule}));
    const AllocationConstraints& pinned = accumulators.constraints();
    EXPECT_TRUE(pinned.isPinned(dest->valueId())) << pinned.toString();
    EXPECT_TRUE(pinned.isPinned(c[0]->valueId())) << pinned.toString();
    EXPECT_FALSE(pinned.isPinned(a[0]->valueId())) << pinned.toString();
    EXPECT_FALSE(pinned.isPinned(b[0]->valueId())) << pinned.toString();

    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> coloured = allocator.allocate(accumulators.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, accumulators.context()).ok());
    EXPECT_EQ(coloured->assignmentOf(dest->valueId()).idx, 100u) << coloured->toString();
    EXPECT_NE(coloured->assignmentOf(a[0]->valueId()).idx, 300u) << coloured->toString();
}

TEST_F(Gfx1250AllocationRulesTest, TheAuditIsSilentOnTheProducerShape) {
    // Both rules only ask for what the producer already did, so its own
    // colouring satisfies them by construction.
    BasicBlock* entry = block("entry");
    std::vector<StinkyInstruction*> chain;
    buildCompetedInPlaceChain(entry, chain);
    ASSERT_TRUE(liftForAllocation(*func));

    const AllocationRules rules = gfx1250RulesWith({kShapeRule, kPinAccumulatorRule});
    const std::vector<std::string> findings = auditRules(*func, createLegacyColoring(*func), rules);
    EXPECT_TRUE(findings.empty()) << findings.front();
}

// ---------------------------------------------------------------------------
// MatrixDestinationOverlap
// ---------------------------------------------------------------------------

namespace {

/// `v_wmma_scale16_f32_16x16x128_f8f6f4 dst, a, b, 0, scaleA, scaleB`, whose
/// scales are 64-bit VGPR operands with no MSB slot.
StinkyInstruction* createWmmaScale16(BasicBlock* bb, int dst, int a, int b, int scaleA,
                                     int scaleB) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* wmma =
        builder.create(getMCIDByUOp(GFX::v_wmma_scale16_f32_16x16x128_f8f6f4, kRaTestArch));
    wmma->addDestReg(StinkyRegister("v", dst, 8));
    wmma->addSrcReg(StinkyRegister("v", a, 8));
    wmma->addSrcReg(StinkyRegister("v", b, 8));
    wmma->addSrcReg(StinkyRegister(0));
    wmma->addSrcReg(StinkyRegister("v", scaleA, 2));
    wmma->addSrcReg(StinkyRegister("v", scaleB, 2));
    return wmma;
}

/// `v_swmmac_f32_16x16x64_f16 dst, a, b, index`. The destination is
/// read-write, so it is also the accumulator, and src2 is the sparse index.
StinkyInstruction* createSwmmacF16(BasicBlock* bb, int dst, int a, int b, int index) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* swmmac =
        builder.create(getMCIDByUOp(GFX::v_swmmac_f32_16x16x64_f16, kRaTestArch));
    swmmac->addDestReg(StinkyRegister("v", dst, 8));
    swmmac->addSrcReg(StinkyRegister("v", a, 8));
    swmmac->addSrcReg(StinkyRegister("v", b, 16));
    swmmac->addSrcReg(StinkyRegister("v", index, 1));
    return swmmac;
}

/// What the shipped table's overlap rule says of \p inst.
OperandOverlap overlapOf(const Function& function, const StinkyInstruction& inst) {
    const OperandGroups groups = operandGroupsOf(inst, function.ssaArena().liftedClasses());
    const OperandValues values = operandValuesOf(groups);
    const AllocationRules rules = gfx1250Rules(/*xnack=*/true);
    OperandOverlap overlap;
    for (const AllocationRule& rule : rules.all()) {
        if (rule.status == RuleStatus::Active && rule.limitsOverlap)
            rule.limitsOverlap(inst, values, overlap);
    }
    return overlap;
}

/// The value IDs of each listed source operand of \p inst, in operand order.
std::vector<SSAValueID> sourceIds(const StinkyInstruction& inst, std::vector<size_t> operands) {
    std::vector<SSAValueID> ids;
    for (const size_t operand : operands) {
        for (const StinkySSAValue* value : ssaSourceUnits(inst, operand)) {
            if (value != nullptr) ids.push_back(value->valueId());
        }
    }
    return ids;
}

/// The shipped table with ProducerPinMatrix and the accumulator pairing off,
/// so the overlap rule is the only one holding a matrix operand.
AllocationRules gfx1250RulesWithOnlyTheOverlapRule(bool on = true) {
    AllocationRules rules = gfx1250Rules(/*xnack=*/true);
    RuleOverrides forced;
    forced.disable = {kPinRule, kWmmaRule};
    if (!on) forced.disable.push_back(kOverlapRule);
    rules.force(forced);
    return rules;
}

}  // namespace

TEST_F(Gfx1250AllocationRulesTest, AnInPlaceAccumulatorIsTiedAndAAndBAreReadLate) {
    // The producer writes D over C, as TensileLite does along every chain, so
    // each unit of D is tied to the unit of C under it. A and B must stay off D.
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/100);
    ASSERT_TRUE(liftForAllocation(*func));

    const OperandOverlap overlap = overlapOf(*func, *wmma);
    EXPECT_EQ(overlap.readLate, sourceIds(*wmma, {0, 1}));
    const std::vector<SSAValueID> c = sourceIds(*wmma, {2});
    ASSERT_EQ(c.size(), 8u);
    ASSERT_EQ(overlap.inPlace.size(), 8u);
    for (size_t unit = 0; unit < 8; ++unit) {
        const StinkySSAValue* dest = ssaDefinedValue(*wmma, unit);
        ASSERT_NE(dest, nullptr) << "unit " << unit;
        EXPECT_EQ(overlap.inPlace[unit], std::make_pair(dest->valueId(), c[unit]))
            << "unit " << unit;
    }
}

TEST_F(Gfx1250AllocationRulesTest, AnAccumulatorTheProducerKeptApartIsReadLateLikeAAndB) {
    // C may be all of D or none of it, never part. The producer chose none, so
    // the allocator is held to that rather than left free to choose part.
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/340);
    ASSERT_TRUE(liftForAllocation(*func));

    const OperandOverlap overlap = overlapOf(*func, *wmma);
    EXPECT_EQ(overlap.readLate, sourceIds(*wmma, {0, 1, 2}));
    EXPECT_TRUE(overlap.inPlace.empty());
}

TEST_F(Gfx1250AllocationRulesTest, AWmmaScaleReadsItsScalesLate) {
    // The scales have no MSB slot, but they are sources like any other, and the
    // destination may not take them either.
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = createWmmaScale16(entry, /*dst=*/100, /*a=*/300, /*b=*/320,
                                                /*scaleA=*/10, /*scaleB=*/12);
    ASSERT_TRUE(liftForAllocation(*func));

    const OperandOverlap overlap = overlapOf(*func, *wmma);
    EXPECT_EQ(overlap.readLate, sourceIds(*wmma, {0, 1, 3, 4}));
    EXPECT_EQ(sourceIds(*wmma, {3, 4}).size(), 4u);
    EXPECT_TRUE(overlap.inPlace.empty());
}

TEST_F(Gfx1250AllocationRulesTest, ASwmmacReadsItsIndexLateAndTiesNothing) {
    // src2 of a v_swmmac is the sparse index, not an accumulator: the
    // accumulator is the read-write destination, which the lift ties itself.
    BasicBlock* entry = block("entry");
    StinkyInstruction* swmmac = createSwmmacF16(entry, /*dst=*/100, /*a=*/300, /*b=*/320,
                                                /*index=*/400);
    ASSERT_TRUE(liftForAllocation(*func));

    const OperandOverlap overlap = overlapOf(*func, *swmmac);
    EXPECT_EQ(overlap.readLate, sourceIds(*swmmac, {0, 1, 2}));
    EXPECT_EQ(sourceIds(*swmmac, {2}).size(), 1u);
    EXPECT_TRUE(overlap.inPlace.empty());
}

TEST_F(Gfx1250AllocationRulesTest, ASwmmacIndexIsNoAccumulatorToPair) {
    // The pairing rule finds its accumulator the same way, so it no longer
    // asks a v_swmmac destination to share the index register.
    BasicBlock* entry = block("entry");
    createSwmmacF16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*index=*/400);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {},
                          gfx1250RulesWithAccumulatorReuse());
    EXPECT_TRUE(setup.constraints().preferences().empty()) << setup.constraints().toString();
}

TEST_F(Gfx1250AllocationRulesTest, ProducerPinAccumulatorLeavesASwmmacIndexFree) {
    // The pin finds the accumulator as the pairing does: a v_swmmac's is its
    // read-write destination, and its src2 is the index, free like A and B.
    BasicBlock* entry = block("entry");
    defineTuple(entry, /*base=*/100);
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* index = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
    index->addDestReg(StinkyRegister("v", 400, 1));
    index->addSrcReg(StinkyRegister(0));
    StinkyInstruction* swmmac = createSwmmacF16(entry, /*dst=*/100, /*a=*/300, /*b=*/320,
                                                /*index=*/400);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {},
                          gfx1250RulesWith({kPinAccumulatorRule}));
    const StinkySSAValue* d = ssaDefinedValue(*swmmac, 0);
    ASSERT_NE(d, nullptr);
    EXPECT_TRUE(setup.constraints().isPinned(d->valueId()));
    const StinkySSAValue* read = ssaDefinedValue(*index, 0);
    ASSERT_NE(read, nullptr);
    EXPECT_FALSE(setup.constraints().isPinned(read->valueId()));
}

TEST_F(Gfx1250AllocationRulesTest, AMatrixInstructionMissingAnOperandIsLeftAlone) {
    // Fewer operands than fields leaves no way to be sure which is C, so the
    // overlap rule says nothing of it rather than guess.
    BasicBlock* entry = block("entry");
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* wmma =
        builder.create(getMCIDByUOp(GFX::v_wmma_f32_16x16x32_bf16, kRaTestArch));
    wmma->addDestReg(StinkyRegister("v", 100, 8));
    wmma->addSrcReg(StinkyRegister("v", 300, 8));
    wmma->addSrcReg(StinkyRegister("v", 320, 8));
    ASSERT_TRUE(liftForAllocation(*func));

    const OperandOverlap overlap = overlapOf(*func, *wmma);
    EXPECT_TRUE(overlap.readLate.empty());
    EXPECT_TRUE(overlap.inPlace.empty());
}

TEST_F(Gfx1250AllocationRulesTest, WithoutTheRuleCompactionWritesTheDestinationOverA) {
    // Why the rule exists, stated as a test. A, B and C are packed into
    // v[0:23] and all die at the WMMA, so half-open ranges let the destination
    // start on v0, over A, which the WMMA may still be reading.
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/340);
    createVAddInBlock(entry, kRaTestArch, /*dest=*/40, /*src0=*/100, /*src1=*/101);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* dest = ssaDefinedValue(*wmma, 0);
    const std::vector<StinkySSAValue*> a = ssaSourceUnits(*wmma, 0);
    ASSERT_NE(dest, nullptr);
    ASSERT_EQ(a.size(), 8u);
    CompactingGreedyAllocator allocator;

    AllocationSetup off(*func, RegClassSet::only(RegType::V), {},
                        gfx1250RulesWithOnlyTheOverlapRule(/*on=*/false));
    Expected<AllocationResult> without = allocator.allocate(off.context());
    ASSERT_TRUE(without.hasValue()) << without.getError();
    EXPECT_EQ(without->assignmentOf(dest->valueId()), without->assignmentOf(a[0]->valueId()))
        << "if this stops overlapping, the rule may have become redundant";

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {},
                       gfx1250RulesWithOnlyTheOverlapRule());
    Expected<AllocationResult> with = allocator.allocate(on.context());
    ASSERT_TRUE(with.hasValue()) << with.getError();
    EXPECT_TRUE(verifyAllocation(*func, *with, on.context()).ok());
    EXPECT_EQ(with->assignmentOf(dest->valueId()).idx, 24u) << with->toString();
}

TEST_F(Gfx1250AllocationRulesTest, TheOverlapRuleKeepsAnInPlaceChainOnOneTuple) {
    // The ties are what keep D from landing part way over C. Along a chain they
    // hold it on one tuple, as ProducerShapeMatrix does, while compaction still
    // chooses which.
    BasicBlock* entry = block("entry");
    std::vector<StinkyInstruction*> chain;
    buildCompetedInPlaceChain(entry, chain);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::vector<StinkySSAValue*> head = ssaSourceUnits(*chain.front(), 2);
    ASSERT_EQ(head.size(), 8u);
    ASSERT_NE(head[0], nullptr);
    CompactingGreedyAllocator allocator;

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {},
                       gfx1250RulesWithOnlyTheOverlapRule());
    Expected<AllocationResult> coloured = allocator.allocate(on.context());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, on.context()).ok());
    EXPECT_EQ(basesUsedBy(*coloured, head[0], chain), 1u) << coloured->toString();
    EXPECT_NE(coloured->assignmentOf(head[0]->valueId()).idx, 100u) << coloured->toString();
}

TEST_F(Gfx1250AllocationRulesTest, TheVerifierRefusesADestinationOnASourceItReadsLate) {
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/100);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::vector<StinkySSAValue*> a = ssaSourceUnits(*wmma, 0);
    ASSERT_EQ(a.size(), 8u);
    AllocationResult onA = createLegacyColoring(*func);
    for (size_t unit = 0; unit < 8; ++unit) {
        const StinkySSAValue* dest = ssaDefinedValue(*wmma, unit);
        ASSERT_NE(dest, nullptr);
        onA.assign(dest->valueId(), onA.assignmentOf(a[unit]->valueId()));
    }

    AllocationSetup off(*func, RegClassSet::only(RegType::V), {},
                        gfx1250RulesWithOnlyTheOverlapRule(/*on=*/false));
    EXPECT_TRUE(verifyAllocation(*func, onA, off.context()).ok());

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {},
                       gfx1250RulesWithOnlyTheOverlapRule());
    const AllocationVerificationResult checked = verifyAllocation(*func, onA, on.context());
    EXPECT_FALSE(checked.ok());
    EXPECT_TRUE(contains(checked.toString(), "overlaps")) << checked.toString();
}

TEST_F(Gfx1250AllocationRulesTest, TheVerifierRefusesADestinationPartWayOverItsAccumulator) {
    // Two units up: D's first six units sit on C's last six. Legal registers,
    // no range overlap, and still what the hardware forbids.
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/100);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationResult shifted = createLegacyColoring(*func);
    for (size_t unit = 0; unit < 8; ++unit) {
        const StinkySSAValue* dest = ssaDefinedValue(*wmma, unit);
        ASSERT_NE(dest, nullptr);
        shifted.assign(dest->valueId(),
                       RegKey{RegType::V, 102 + static_cast<uint32_t>(unit), RegHalf::NONE});
    }

    AllocationSetup off(*func, RegClassSet::only(RegType::V), {},
                        gfx1250RulesWithOnlyTheOverlapRule(/*on=*/false));
    EXPECT_TRUE(verifyAllocation(*func, shifted, off.context()).ok());

    AllocationSetup on(*func, RegClassSet::only(RegType::V), {},
                       gfx1250RulesWithOnlyTheOverlapRule());
    const AllocationVerificationResult checked = verifyAllocation(*func, shifted, on.context());
    EXPECT_FALSE(checked.ok());
    // The refusal names the rule that tied them, not a merge.
    EXPECT_TRUE(contains(checked.toString(),
                         "; a source MatrixDestinationOverlap has written over in place and its "
                         "destination must share one colour"))
        << checked.toString();
}

TEST_F(Gfx1250AllocationRulesTest, TheAuditFindsAProducerThatWritesDOverA) {
    BasicBlock* entry = block("entry");
    createWmmaBf16(entry, /*dst=*/300, /*a=*/300, /*b=*/320, /*c=*/340);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::vector<std::string> findings =
        auditRules(*func, createLegacyColoring(*func), gfx1250RulesWithOnlyTheOverlapRule());
    ASSERT_FALSE(findings.empty());
    EXPECT_TRUE(contains(findings.front(), kOverlapRule)) << findings.front();
    EXPECT_TRUE(contains(findings.front(), "after it starts writing")) << findings.front();
}

TEST_F(Gfx1250AllocationRulesTest, TheAuditIsSilentOnAnInPlaceChain) {
    // What lets the rule ship Active: the producer's own colouring keeps it.
    BasicBlock* entry = block("entry");
    std::vector<StinkyInstruction*> chain;
    buildCompetedInPlaceChain(entry, chain);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::vector<std::string> findings =
        auditRules(*func, createLegacyColoring(*func), gfx1250RulesWithOnlyTheOverlapRule());
    EXPECT_TRUE(findings.empty()) << findings.front();
}
