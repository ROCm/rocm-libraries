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
#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <memory>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "AllocationTestUtils.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/ir/asm/VgprMsbEncoding.hpp"
#include "stinkytofu/ir/asm/ssa/AllocationResult.hpp"
#include "stinkytofu/ir/asm/ssa/StinkySSAValue.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationVerifier.hpp"
#include "stinkytofu/transforms/asm/ra/LegacyColoring.hpp"
#include "stinkytofu/transforms/asm/ra/VgprMsbStreamModel.hpp"
#include "stinkytofu/transforms/asm/ssa/SSADestruction.hpp"
#include "transforms/asm/ra/allocators/GreedyAllocator.hpp"
#include "transforms/asm/ra/allocators/GreedyPlacement.hpp"

using namespace stinkytofu;
using namespace stinkytofu::test;

namespace {

bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

std::string blockSection(const std::string& ir, const std::string& label) {
    const std::string marker = "^" + label + ":";
    const size_t start = ir.find(marker);
    if (start == std::string::npos) return {};
    const size_t next = ir.find("\n^", start + marker.size());
    if (next == std::string::npos) return ir.substr(start);
    return ir.substr(start, next - start);
}

class GreedyAllocatorTest : public ::testing::Test {
   protected:
    void SetUp() override {
        func = std::make_unique<Function>("kernel");
        setFunctionArch(*func, kRaTestArch);
    }

    BasicBlock* block(const std::string& label) {
        return func->createBasicBlock(label);
    }

    /// Colours \p setup with \p allocator and requires a legal result.
    AllocationResult colourWith(RegisterAllocator& allocator, AllocationSetup& setup) {
        Expected<AllocationResult> result = allocator.allocate(setup.context());
        EXPECT_TRUE(result.hasValue()) << (result.hasValue() ? "" : result.getError());
        if (!result.hasValue()) return AllocationResult{};

        const AllocationVerificationResult checked =
            verifyAllocation(*func, *result, setup.context());
        EXPECT_TRUE(checked.ok()) << checked.toString() << "\n" << result->toString();
        return std::move(*result);
    }

    /// Colours \p setup with greedy and requires a legal result.
    AllocationResult colour(AllocationSetup& setup) {
        GreedyAllocator allocator;
        Expected<AllocationResult> result = allocator.allocate(setup.context());
        EXPECT_TRUE(result.hasValue()) << (result.hasValue() ? "" : result.getError());
        if (!result.hasValue()) return AllocationResult{};

        const AllocationVerificationResult checked =
            verifyAllocation(*func, *result, setup.context());
        EXPECT_TRUE(checked.ok()) << checked.toString() << "\n" << result->toString();
        return std::move(*result);
    }

    std::string colourError(AllocationSetup& setup) {
        GreedyAllocator allocator;
        Expected<AllocationResult> result = allocator.allocate(setup.context());
        EXPECT_TRUE(result.hasError());
        return result.hasError() ? result.getError() : std::string{};
    }

    SSAValueID idOf(const StinkySSAValue* value) const {
        return value == nullptr ? kInvalidSSAValueID : value->valueId();
    }

    std::unique_ptr<Function> func;
};

/// mem[v<addr>] = v[<data>:<data>+3], so a 4-DWORD range is read as one operand.
StinkyInstruction* createDsStoreB128(BasicBlock* bb, int addrReg, int dataReg) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* store = builder.create(getMCIDByUOp(GFX::ds_store_b128, kRaTestArch));
    store->addSrcReg(StinkyRegister("v", addrReg, 1));
    store->addSrcReg(StinkyRegister("v", dataReg, 4));
    return store;
}

/// v[<dst>:<dst>+1] = ds_load_b64(v<addr>), a two-DWORD range to compete with.
StinkyInstruction* createDsLoadB64(BasicBlock* bb, int dstReg, int addrReg) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* load = builder.create(getMCIDByUOp(GFX::ds_load_b64, kRaTestArch));
    load->addDestReg(StinkyRegister("v", dstReg, 2));
    load->addSrcReg(StinkyRegister("v", addrReg, 1));
    return load;
}

/// mem[v<addr>] = v[<data>:<data>+1], reading the range a load above defined.
void createDsStoreB64(BasicBlock* bb, int addrReg, int dataReg) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* store = builder.create(getMCIDByUOp(GFX::ds_store_b64, kRaTestArch));
    store->addSrcReg(StinkyRegister("v", addrReg, 1));
    store->addSrcReg(StinkyRegister("v", dataReg, 2));
}

/// `v_wmma_scale16 dst, a, b, 0, scaleA, scaleB`: six register fields against
/// the four slots s_set_vgpr_msb carries, so the two scale fields select none
/// and reach the first bank only. The one shipped format with that shape.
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

/// `v_wmma_f32_16x16x32_bf16 dst, a, b, c` -- three 8-wide sources and an 8-wide
/// destination, and no field short of an MSB slot, so it is a wide block with no
/// capped sibling to compete with.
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

/// Defines \p count consecutive VGPRs from \p base, so operands reading them
/// are values the function defines rather than live-ins nothing may move.
void defineVgprs(BasicBlock* bb, int base, int count) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    for (int i = 0; i < count; ++i) {
        StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
        mov->addDestReg(StinkyRegister("v", base + i, 1));
        mov->addSrcReg(StinkyRegister(0));
    }
}

/// Withhold every VGPR except [0, keep), to put the colourer under real pressure.
void keepOnlyFirstVgprs(AllocationSetup& setup, uint32_t keep) {
    const uint32_t count = setup.target().indexCount(RegType::V);
    ASSERT_GT(count, keep);
    setup.target().reserve(RegType::V, keep, count - keep);
}

}  // namespace

TEST_F(GreedyAllocatorTest, HintIsHonouredSoASimpleFunctionMatchesLegacy) {
    // With room to spare every block lands on the register the producer chose, so
    // greedy reproduces the legacy assignment exactly. That is what makes a
    // shadow comparison meaningful: a difference means pressure, not churn.
    BasicBlock* entry = block("entry");
    createDsReadB128InBlock(entry, kRaTestArch, 4, 0);
    createVAddInBlock(entry, kRaTestArch, 8, 4, 5);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func);
    EXPECT_EQ(colour(setup).toString(), createLegacyColoring(*func).toString());
}

TEST_F(GreedyAllocatorTest, TupleRunStaysConsecutive) {
    BasicBlock* entry = block("entry");
    StinkyInstruction* load = createDsReadB128InBlock(entry, kRaTestArch, 10, 4);
    createVAddInBlock(entry, kRaTestArch, 20, 10, 13);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func);
    const AllocationResult result = colour(setup);

    const std::vector<StinkySSAValue*> units = ssaDestUnits(*load, 0);
    ASSERT_EQ(units.size(), 4u);
    const RegKey first = result.assignmentOf(idOf(units.front()));
    for (size_t unit = 0; unit < units.size(); ++unit) {
        const RegKey physical = result.assignmentOf(idOf(units[unit]));
        EXPECT_EQ(physical.type, first.type);
        EXPECT_EQ(physical.idx, first.idx + unit) << result.toString();
    }
}

TEST_F(GreedyAllocatorTest, OverlappingTupleRunsShareOneRegister) {
    // The case that forces tuple runs to be solved together rather than one at a
    // time: the 4-DWORD load, the 2-DWORD read of its first half, and the later
    // 4-DWORD read all constrain the same values. The narrow write to v4 must
    // therefore land on whatever register the original v4 got.
    BasicBlock* entry = block("entry");
    StinkyInstruction* load = createDsReadB128InBlock(entry, kRaTestArch, 4, 0);
    createDSWriteInBlock(entry, kRaTestArch, /*addrReg=*/0, /*dataReg=*/4);
    StinkyInstruction* redefine = createVAddInBlock(entry, kRaTestArch, 4, 0, 0);
    createDsStoreB128(entry, /*addrReg=*/0, /*dataReg=*/4);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func);
    const AllocationResult result = colour(setup);

    const std::vector<StinkySSAValue*> loaded = ssaDestUnits(*load, 0);
    ASSERT_EQ(loaded.size(), 4u);
    const SSAValueID oldV4 = idOf(loaded.front());
    const SSAValueID newV4 = idOf(ssaDefinedValue(*redefine));
    ASSERT_NE(oldV4, newV4);

    EXPECT_EQ(result.assignmentOf(oldV4), result.assignmentOf(newV4)) << result.toString();
    // And the wide range is still one consecutive run around it.
    for (size_t unit = 1; unit < loaded.size(); ++unit) {
        EXPECT_EQ(result.assignmentOf(idOf(loaded[unit])).idx,
                  result.assignmentOf(oldV4).idx + unit)
            << result.toString();
    }
}

TEST_F(GreedyAllocatorTest, MergeAndItsIncomingValuesShareOneRegister) {
    BasicBlock* entry = block("entry");
    BasicBlock* left = block("left");
    BasicBlock* right = block("right");
    BasicBlock* join = block("join");
    func->addEdge(entry, left);
    func->addEdge(entry, right);
    func->addEdge(left, join);
    func->addEdge(right, join);
    StinkyInstruction* fromLeft = createVAddInBlock(left, kRaTestArch, 5, 20, 21);
    StinkyInstruction* fromRight = createVAddInBlock(right, kRaTestArch, 5, 22, 23);
    createVAddInBlock(join, kRaTestArch, 6, 5, 5);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func);
    const AllocationResult result = colour(setup);

    const SSABlockArgument* arg = vgprArgumentFor(*join, 5);
    ASSERT_NE(arg, nullptr);
    const RegKey merged = result.assignmentOf(idOf(arg->value));

    // One colour for the merge and both inputs, so destruction never needs a copy
    // on either edge. This is why capabilities().mayRecolourMerges stays false.
    EXPECT_EQ(result.assignmentOf(idOf(ssaDefinedValue(*fromLeft))), merged) << result.toString();
    EXPECT_EQ(result.assignmentOf(idOf(ssaDefinedValue(*fromRight))), merged) << result.toString();
}

TEST_F(GreedyAllocatorTest, AnAffinitySetRelocatesAsAUnit) {
    // Withholding just the register the producer used for the merge forces the
    // argument and both inputs somewhere else. They have to move together or
    // destruction would reject the result.
    //
    // Only v5 is withheld, not a whole range: the live-ins v20 through v23 are
    // pinned to their own registers and reserving those would refuse the function
    // before any of this is exercised.
    BasicBlock* entry = block("entry");
    BasicBlock* left = block("left");
    BasicBlock* right = block("right");
    BasicBlock* join = block("join");
    func->addEdge(entry, left);
    func->addEdge(entry, right);
    func->addEdge(left, join);
    func->addEdge(right, join);
    StinkyInstruction* fromLeft = createVAddInBlock(left, kRaTestArch, 5, 20, 21);
    StinkyInstruction* fromRight = createVAddInBlock(right, kRaTestArch, 5, 22, 23);
    createVAddInBlock(join, kRaTestArch, 6, 5, 5);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func);
    setup.target().reserve(RegType::V, 5, 1);
    const AllocationResult result = colour(setup);

    const SSABlockArgument* arg = vgprArgumentFor(*join, 5);
    ASSERT_NE(arg, nullptr);
    const RegKey merged = result.assignmentOf(idOf(arg->value));

    EXPECT_NE(merged.idx, 5u) << result.toString();
    EXPECT_EQ(result.assignmentOf(idOf(ssaDefinedValue(*fromLeft))), merged) << result.toString();
    EXPECT_EQ(result.assignmentOf(idOf(ssaDefinedValue(*fromRight))), merged) << result.toString();
}

TEST_F(GreedyAllocatorTest, FunctionLiveInsKeepTheirRegisters) {
    // A live-in in a register the dispatch filled arrives holding something,
    // and moving it changes what the kernel reads. It is pinned regardless of
    // policy, which is why greedy-compact cannot trade it away for a lower
    // high-water mark.
    //
    // v0 is that register and the only one: this target packs the workitem id
    // dimensions into it. v20 is a live-in as well, but above the line nothing
    // wrote it, so there are no contents to preserve and compacting may move
    // it like anything else.
    BasicBlock* entry = block("entry");
    StinkyInstruction* add = createVAddInBlock(entry, kRaTestArch, /*dest=*/40, 0, 20);
    ASSERT_TRUE(liftForAllocation(*func));

    const SSAValueID filled = idOf(ssaSourceValue(*add, 0));
    const SSAValueID undefined = idOf(ssaSourceValue(*add, 1));
    const SSAValueID defined = idOf(ssaDefinedValue(*add));
    ASSERT_TRUE(AllocationSetup(*func).constraints().isPinned(filled));
    ASSERT_FALSE(AllocationSetup(*func).constraints().isPinned(undefined));
    ASSERT_FALSE(AllocationSetup(*func).constraints().isPinned(defined));

    // Compacting would pack everything from v0 up if it could.
    AllocationSetup setup(*func);
    CompactingGreedyAllocator compact;
    Expected<AllocationResult> result = compact.allocate(setup.context());
    ASSERT_TRUE(result.hasValue()) << (result.hasValue() ? "" : result.getError());

    EXPECT_EQ(result->assignmentOf(filled), (RegKey{RegType::V, 0, RegHalf::NONE}))
        << result->toString();
    // The undefined live-in and the value the function defines both move down.
    EXPECT_LT(result->assignmentOf(undefined).idx, 20u) << result->toString();
    EXPECT_LT(result->assignmentOf(defined).idx, 40u) << result->toString();
}

TEST_F(GreedyAllocatorTest, RefusesWhenAPinnedLiveInCannotKeepItsRegister) {
    BasicBlock* entry = block("entry");
    createVAddInBlock(entry, kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func);
    setup.target().reserve(RegType::V, 0, 1);  // v0 arrives as a live-in

    const std::string error = colourError(setup);
    EXPECT_TRUE(contains(error, "is a function live-in")) << error;
    EXPECT_TRUE(contains(error, "v0 is not allocatable")) << error;
}

TEST_F(GreedyAllocatorTest, ScalarsKeepTheirRegistersUnlessAsked) {
    BasicBlock* entry = block("entry");
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
    mov->addDestReg(StinkyRegister("v", 0, 1));
    mov->addSrcReg(StinkyRegister("s", 4, 1));
    ASSERT_TRUE(liftForAllocation(*func));

    const SSAValueID scalar = idOf(ssaSourceValue(*mov, 0));

    // Default is VGPRs alone, so a scalar keeps the register it arrived in.
    AllocationSetup vgprOnly(*func);
    EXPECT_EQ(colour(vgprOnly).assignmentOf(scalar), (RegKey{RegType::S, 4, RegHalf::NONE}));

    // Asked for scalars too, it is free to place them - here the hint still fits.
    AllocationSetup withSgpr(*func, RegClassSet::all());
    EXPECT_EQ(colour(withSgpr).assignmentOf(scalar).type, RegType::S);
}

TEST_F(GreedyAllocatorTest, ScalarsAreRelocatableOnceAsked) {
    // The scalar that moves has to be one the function defines: a scalar it only
    // reads is a live-in, and those are pinned whatever the scope says.
    BasicBlock* entry = block("entry");
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* add = builder.create(getMCIDByUOp(GFX::s_add_u32, kRaTestArch));
    add->addDestReg(StinkyRegister("s", 20, 1));
    add->addSrcReg(StinkyRegister("s", 8, 1));
    add->addSrcReg(StinkyRegister("s", 9, 1));
    StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
    mov->addDestReg(StinkyRegister("v", 0, 1));
    mov->addSrcReg(StinkyRegister("s", 20, 1));
    ASSERT_TRUE(liftForAllocation(*func));

    const SSAValueID scalar = idOf(ssaDefinedValue(*add));
    ASSERT_NE(scalar, kInvalidSSAValueID);

    AllocationSetup setup(*func, RegClassSet::only(RegType::S));
    setup.target().reserve(RegType::S, 20, 1);  // s20 is now off limits
    EXPECT_NE(colour(setup).assignmentOf(scalar).idx, 20u);

    // Left out of the set the same reservation is unsatisfiable, because the value
    // may not move off s20 and may not stay there either. The refusal has to name
    // which of the two reasons applies.
    AllocationSetup pinned(*func);
    pinned.target().reserve(RegType::S, 20, 1);
    const std::string error = colourError(pinned);
    EXPECT_TRUE(contains(error, "in a class this run is not colouring")) << error;
    EXPECT_TRUE(contains(error, "s20 is not allocatable")) << error;
}

TEST_F(GreedyAllocatorTest, FailsWhenNoRegisterIsLeft) {
    // Two values the function defines are live across each other, so they need two
    // registers. The live-ins keep v0 and v1, and nothing else is allocatable.
    BasicBlock* entry = block("entry");
    StinkyInstruction* first = createVAddInBlock(entry, kRaTestArch, 2, 0, 1);
    StinkyInstruction* second = createVAddInBlock(entry, kRaTestArch, 3, 0, 1);
    createVAddInBlock(entry, kRaTestArch, 4, 2, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    ASSERT_TRUE(func->hasAttachedSSA());
    ASSERT_NE(idOf(ssaDefinedValue(*first)), idOf(ssaDefinedValue(*second)));

    AllocationSetup setup(*func);
    ASSERT_NO_FATAL_FAILURE(keepOnlyFirstVgprs(setup, 2));

    const std::string error = colourError(setup);
    EXPECT_TRUE(contains(error, "no v register is free")) << error;
    EXPECT_TRUE(contains(error,
                         "legal base(s) before occupancy); splitting is up to split=, "
                         "and spilling is not implemented"))
        << error;
    // Failing is not mutating: the function still carries the SSA it was lifted
    // with, and no operand was touched.
    EXPECT_TRUE(func->hasAttachedSSA());
}

TEST_F(GreedyAllocatorTest, ARefusalAdvisesWhoHoldsEachRegisterItNeeded) {
    // The refusal above, read as a split planner reads it. The value defined
    // first needs v0 or v1 while the live-ins still hold both, so each of its
    // two bases is blocked, and the advice says by whom and whether it can move.
    BasicBlock* entry = block("entry");
    createVAddInBlock(entry, kRaTestArch, 2, 0, 1);
    createVAddInBlock(entry, kRaTestArch, 3, 0, 1);
    createVAddInBlock(entry, kRaTestArch, 4, 2, 3);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func);
    ASSERT_NO_FATAL_FAILURE(keepOnlyFirstVgprs(setup, 2));
    AllocationContext advising = setup.context();
    SplitAdvice advice;
    advising.splitAdvice = &advice;

    GreedyAllocator allocator;
    ASSERT_TRUE(allocator.allocate(advising).hasError());
    ASSERT_FALSE(advice.empty());
    EXPECT_EQ(advice.regClass, RegType::V);
    EXPECT_EQ(advice.width, 1u);
    EXPECT_FALSE(advice.ceiling.has_value());
    ASSERT_EQ(advice.members.size(), 1u);
    // The dispatch wrote v0, so the live-in there cannot move, while nothing
    // wrote v1: the base only movable values hold comes first.
    ASSERT_EQ(advice.bases.size(), 2u);
    EXPECT_EQ(advice.bases[0].base, 1u);
    EXPECT_EQ(advice.bases[1].base, 0u);
    const auto pinned = [](const SplitAdvice::Blocker& blocker) { return blocker.pinned; };
    EXPECT_TRUE(
        std::none_of(advice.bases[0].blockers.begin(), advice.bases[0].blockers.end(), pinned));
    EXPECT_TRUE(
        std::any_of(advice.bases[1].blockers.begin(), advice.bases[1].blockers.end(), pinned));
    for (const SplitAdvice::Base& base : advice.bases) {
        ASSERT_FALSE(base.blockers.empty()) << "base " << base.base;
        for (const SplitAdvice::Blocker& blocker : base.blockers) {
            EXPECT_EQ(blocker.member, advice.members.front().first);
            EXPECT_EQ(blocker.index, base.base);
            EXPECT_TRUE(setup.intervals().overlap(blocker.member, blocker.value));
            // Every block here is one value, so its pin is that value's.
            EXPECT_EQ(blocker.pinned, setup.constraints().isPinned(blocker.value))
                << "%" << blocker.value << " at base " << base.base;
        }
    }
}

TEST_F(GreedyAllocatorTest, AColouringLeavesNoAdvice) {
    // Advice describes the refusal that is returned. A run that colours
    // returns none, so whatever the caller left in the slot is cleared.
    BasicBlock* entry = block("entry");
    createVAddInBlock(entry, kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func);
    AllocationContext advising = setup.context();
    SplitAdvice advice;
    advice.members.emplace_back(1, 0);
    advice.width = 1;
    advising.splitAdvice = &advice;

    GreedyAllocator allocator;
    ASSERT_TRUE(allocator.allocate(advising).hasValue());
    EXPECT_TRUE(advice.empty());
    EXPECT_TRUE(advice.bases.empty());
}

TEST_F(GreedyAllocatorTest, ColouringIsDeterministic) {
    BasicBlock* entry = block("entry");
    BasicBlock* header = block("header");
    BasicBlock* body = block("body");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, header);
    func->addEdge(header, body);
    func->addEdge(body, header);
    func->addEdge(header, exit);
    createDsReadB128InBlock(entry, kRaTestArch, 4, 0);
    createVAddInBlock(entry, kRaTestArch, 9, 20, 21);
    createVAddInBlock(body, kRaTestArch, 9, 9, 22);
    createVAddInBlock(exit, kRaTestArch, 10, 9, 4);
    ASSERT_TRUE(liftForAllocation(*func));

    // Reserved above every live-in, so pressure bites without stranding a pinned
    // value that has nowhere else to go.
    AllocationSetup first(*func);
    AllocationSetup second(*func);
    first.target().reserve(RegType::V, 32, 64);
    second.target().reserve(RegType::V, 32, 64);

    // Weights tie constantly on small functions, so the value-ID tie break is
    // what keeps two runs from disagreeing.
    EXPECT_EQ(colour(first).toString(), colour(second).toString());
}

TEST_F(GreedyAllocatorTest, RegionScopeKeepsTailBlocksByteIdentical) {
    BasicBlock* entry = block("entry");
    BasicBlock* a = block("A");
    BasicBlock* b = block("B");
    BasicBlock* c = block("C");
    BasicBlock* d = block("D");
    BasicBlock* e = block("E");
    func->addEdge(entry, a);
    func->addEdge(a, b);
    func->addEdge(b, c);
    func->addEdge(c, d);
    func->addEdge(d, e);

    StinkyInstruction* first = createVAddInBlock(entry, kRaTestArch, 50, 0, 1);
    createVAddInBlock(a, kRaTestArch, 51, 50, 2);
    createVAddInBlock(b, kRaTestArch, 52, 51, 3);
    StinkyInstruction* cutDef = createVAddInBlock(c, kRaTestArch, 53, 52, 4);
    createVAddInBlock(d, kRaTestArch, 60, 53, 5);
    createVAddInBlock(e, kRaTestArch, 61, 60, 6);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::string before = physicalIR(*func);
    const std::string dBefore = blockSection(before, "D");
    const std::string eBefore = blockSection(before, "E");
    ASSERT_FALSE(dBefore.empty());
    ASSERT_FALSE(eBefore.empty());

    AllocationSetup base(*func);
    AllocationSetup::RegionOptions region{
        .cut = base.intervals().slots().blockEnd(c),
    };
    AllocationSetup setup(*func, RegClassSet::only(RegType::V), region);
    CompactingGreedyAllocator compact;
    Expected<AllocationResult> coloured = compact.allocate(setup.context());
    ASSERT_TRUE(coloured.hasValue()) << (coloured.hasValue() ? "" : coloured.getError());
    const AllocationVerificationResult checked =
        verifyAllocation(*func, *coloured, setup.context());
    ASSERT_TRUE(checked.ok()) << checked.toString();

    // Destruction clears attached SSA, so the IDs have to be read while it is
    // still there.
    const SSAValueID regionOnly = idOf(ssaDefinedValue(*first));
    const SSAValueID crossing = idOf(ssaDefinedValue(*cutDef));

    const SSADestructionResult destroyed = destroyAttachedSSA(*func, *coloured);
    ASSERT_TRUE(destroyed.ok()) << destroyed.toString();

    const std::string after = physicalIR(*func);
    EXPECT_EQ(blockSection(after, "D"), dBefore);
    EXPECT_EQ(blockSection(after, "E"), eBefore);

    EXPECT_LT(coloured->assignmentOf(regionOnly).idx, 50u) << coloured->toString();
    EXPECT_EQ(coloured->assignmentOf(crossing).idx, 53u) << coloured->toString();
}

TEST_F(GreedyAllocatorTest, ACappedBlockTakesItsBankBeforeOthersCanFillIt) {
    // The scale operands of v_wmma_scale16 reach the first bank only, because
    // their encoding fields select no s_set_vgpr_msb slot. Every block prefers a
    // low base, since pickBase scans upward and takes the first that fits, so a
    // capped block left in the weight-ordered queue competes for its one bank
    // against blocks that could have gone anywhere -- and arrives to find it
    // full. Placing capped blocks in a phase of their own is the whole fix.
    //
    // Bank 0 is cut down to v251-v255 here, which holds the two scale pairs and
    // nothing else. The loads are defined next to their uses and so outweigh the
    // scale operands, which are defined first and read last; in one queue they
    // would take v251-v254 and leave the scale operands nowhere to go.
    BasicBlock* entry = block("entry");
    defineVgprs(entry, /*base=*/130, /*count=*/2);
    defineVgprs(entry, /*base=*/140, /*count=*/2);
    StinkyInstruction* firstLoad = createDsLoadB64(entry, /*dstReg=*/200, /*addrReg=*/400);
    StinkyInstruction* secondLoad = createDsLoadB64(entry, /*dstReg=*/202, /*addrReg=*/400);
    createVAddInBlock(entry, kRaTestArch, /*dest=*/210, /*src0=*/200, /*src1=*/202);
    // The matrix operands and the address are live-ins, so they are pinned where
    // they arrive and have to sit outside the range reserved below.
    StinkyInstruction* wmma = createWmmaScale16(entry, /*dst=*/100, /*a=*/300, /*b=*/320,
                                                /*scaleA=*/130, /*scaleB=*/140);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func, RegClassSet::only(RegType::V));
    // v251-v254 is all that is left of the reachable bank, which the two scale
    // pairs fill exactly. v255 goes too, or a load takes it and runs into the
    // next bank, which is a separate problem and not the one under test.
    setup.target().reserve(RegType::V, /*first=*/0, /*count=*/251);
    setup.target().reserve(RegType::V, /*first=*/255, /*count=*/1);

    // Both policies, because this is the evidence that folding the capped phase
    // into the freedom order preserved what the phase was there to protect.
    GreedyAllocator byWeight;
    FreedomOrderedGreedyAllocator byFreedom;
    for (RegisterAllocator* allocator : {static_cast<RegisterAllocator*>(&byWeight),
                                         static_cast<RegisterAllocator*>(&byFreedom)}) {
        const AllocationResult coloured = colourWith(*allocator, setup);

        for (size_t operand = 3; operand <= 4; ++operand) {
            for (const StinkySSAValue* unit : ssaSourceUnits(*wmma, operand)) {
                ASSERT_NE(unit, nullptr);
                EXPECT_LT(coloured.assignmentOf(unit->valueId()).idx, kVgprBankSize)
                    << allocator->name() << ", operand " << operand << '\n'
                    << coloured.toString();
            }
        }

        // And the loads, which outweigh them, were pushed past the bank. Without
        // this the test would pass on a colouring that simply had room for both.
        for (const StinkyInstruction* load : {firstLoad, secondLoad}) {
            const StinkySSAValue* first = ssaDefinedValue(*load, 0);
            ASSERT_NE(first, nullptr);
            EXPECT_GE(coloured.assignmentOf(first->valueId()).idx, kVgprBankSize)
                << allocator->name() << '\n'
                << coloured.toString();
        }
    }
}

TEST_F(GreedyAllocatorTest, ACappedRefusalIsAdvisedUnderItsCeiling) {
    // Two scale pairs need four registers of the first bank and two are left,
    // v251 and v252, so the pair placed second is refused in the capped phase.
    // The advice gives its ceiling, and names the first pair as what holds
    // the one base the second could take.
    BasicBlock* entry = block("entry");
    defineVgprs(entry, /*base=*/130, /*count=*/2);
    defineVgprs(entry, /*base=*/140, /*count=*/2);
    createWmmaScale16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*scaleA=*/130, /*scaleB=*/140);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func, RegClassSet::only(RegType::V));
    setup.target().reserve(RegType::V, /*first=*/0, /*count=*/251);
    setup.target().reserve(RegType::V, /*first=*/253, /*count=*/3);
    AllocationContext advising = setup.context();
    SplitAdvice advice;
    advising.splitAdvice = &advice;

    // The freedom order has no capped phase and refuses the pair in its queue,
    // but its advice gives the same ceiling.
    FreedomOrderedGreedyAllocator freedom;
    const Expected<AllocationResult> queued = freedom.allocate(advising);
    ASSERT_TRUE(queued.hasError());
    EXPECT_FALSE(contains(queued.getError(), "at or below index 255")) << queued.getError();
    EXPECT_EQ(advice.ceiling, std::optional<uint32_t>(kVgprBankSize - 1));

    GreedyAllocator allocator;
    const Expected<AllocationResult> result = allocator.allocate(advising);
    ASSERT_TRUE(result.hasError());
    EXPECT_TRUE(contains(result.getError(), "at or below index 255")) << result.getError();
    ASSERT_FALSE(advice.empty());
    EXPECT_EQ(advice.ceiling, std::optional<uint32_t>(kVgprBankSize - 1));
    EXPECT_EQ(advice.width, 2u);
    ASSERT_EQ(advice.bases.size(), 1u);
    EXPECT_EQ(advice.bases.front().base, 251u);
    EXPECT_EQ(advice.bases.front().blockers.size(), 2u);
    for (const SplitAdvice::Blocker& blocker : advice.bases.front().blockers)
        EXPECT_FALSE(blocker.pinned);
}

// ---------------------------------------------------------------------------
// placementFreedom: how many bases a block could legally take
// ---------------------------------------------------------------------------

TEST_F(GreedyAllocatorTest, FreedomIsTheWholeFileForAnUnconstrainedRegister) {
    // Nothing narrows a single register with no rules in force, so every index
    // is a candidate. Read back through the refusal, which is where the count
    // is reported; withholding the file is just a way to provoke one.
    BasicBlock* entry = block("entry");
    defineVgprs(entry, /*base=*/40, /*count=*/1);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func, RegClassSet::only(RegType::V));
    setup.target().reserve(RegType::V, /*first=*/0, /*count=*/1024);

    EXPECT_TRUE(contains(colourError(setup), "1024 legal base(s)")) << colourError(setup);
}

TEST_F(GreedyAllocatorTest, AnEvenBaseRuleHalvesTheFreedomOfAWideRange) {
    // VectorTupleAlignment removes every odd base, and a 4-wide range cannot
    // start past v1020, which leaves 511 of the 1021 bases it would otherwise
    // have. The address register is a live-in, so its register is left out of
    // the reservation or it would fail first with a pin message instead.
    BasicBlock* entry = block("entry");
    StinkyInstruction* load = createDsReadB128InBlock(entry, kRaTestArch, /*destReg=*/100,
                                                      /*addrReg=*/500);
    ASSERT_TRUE(liftForAllocation(*func));
    ASSERT_NE(ssaDefinedValue(*load, 0), nullptr);

    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {}, evenVBasesOnly());
    setup.target().reserve(RegType::V, /*first=*/0, /*count=*/500);
    setup.target().reserve(RegType::V, /*first=*/501, /*count=*/523);

    EXPECT_TRUE(contains(colourError(setup), "511 legal base(s)")) << colourError(setup);
}

TEST_F(GreedyAllocatorTest, AnIndexCeilingCutsFreedomToTheBankItCanReach) {
    // A scale operand reaches v0-v255 only, and on even bases that is 128 of the
    // 1022 a free 2-wide range would have. Its own phase reports the count too,
    // because that is the refusal a capped block reaches.
    BasicBlock* entry = block("entry");
    // Both scale operands are defined here, so neither arrives as a live-in
    // pinned inside the bank the reservation withholds. Only the matrix
    // operands are live-ins, and they sit above it.
    defineVgprs(entry, /*base=*/130, /*count=*/2);
    defineVgprs(entry, /*base=*/140, /*count=*/2);
    createWmmaScale16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*scaleA=*/130, /*scaleB=*/140);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {}, evenVBasesOnly());
    setup.target().reserve(RegType::V, /*first=*/0, /*count=*/kVgprBankSize);

    EXPECT_TRUE(contains(colourError(setup), "128 legal base(s)")) << colourError(setup);
}

TEST_F(GreedyAllocatorTest, FreedomOrderGivesAWideRangeTheLowBasesFirst) {
    // What ordering by constrainedness buys. The wide block has one use per
    // member over a long range, so it is the lightest thing here and weight
    // order reaches it last, by which point the singles have taken the bottom
    // of the file and it has to start above them. Freedom order sees that it
    // has the fewest places to go and takes it first.
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/320, /*c=*/340);
    // Short ranges and a use each, so these outweigh the wide block.
    for (int i = 0; i < 8; ++i) {
        defineVgprs(entry, /*base=*/200 + i, /*count=*/1);
        createVAddInBlock(entry, kRaTestArch, /*dest=*/400 + i, /*src0=*/200 + i, /*src1=*/200 + i);
    }
    createVAddInBlock(entry, kRaTestArch, /*dest=*/40, /*src0=*/100, /*src1=*/101);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* tile = ssaDefinedValue(*wmma, 0);
    ASSERT_NE(tile, nullptr);
    const SSAValueID tileBase = tile->valueId();

    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {}, evenVBasesOnly());

    CompactingGreedyAllocator byWeight;
    const uint32_t weightBase = colourWith(byWeight, setup).assignmentOf(tileBase).idx;

    FreedomOrderedGreedyAllocator byFreedom;
    const uint32_t freedomBase = colourWith(byFreedom, setup).assignmentOf(tileBase).idx;

    EXPECT_EQ(freedomBase, 0u) << "the least free block should get the lowest legal base";
    EXPECT_GT(weightBase, freedomBase) << "weight order should have placed it after the singles";
}

TEST_F(GreedyAllocatorTest, FreedomOrderKeepsACappedBlockAheadOfEveryWiderOne) {
    // The property that lets the capped phase be folded away rather than kept
    // beside the new order, asserted on the comparator because the colouring
    // cannot show it: a scale operand dies at the instruction that defines the
    // tile, so the tile reuses its registers and the two indices say nothing
    // about which was placed first.
    //
    // A ceiling of 255 holds a 2-wide block to 128 even bases. The widest
    // uncapped block on this target still has over 500, so no width can push a
    // capped block behind an uncapped one.
    Block capped;
    capped.width = 2;
    capped.maxIndex = kVgprBankSize - 1;
    capped.placementFreedom = 128;
    capped.weight = 0.0;  // and it still wins, because freedom outranks weight
    capped.leader = 100;

    Block tile;
    tile.width = 8;
    tile.placementFreedom = 509;
    tile.weight = 1000.0;
    tile.leader = 1;

    const PlacementPolicy& policy = freedomPolicy();
    EXPECT_TRUE(policy.placesBefore(capped, tile));
    EXPECT_FALSE(policy.placesBefore(tile, capped));

    // And neither needs a phase ahead of the queue, which is what the capped
    // blocks used to get.
    EXPECT_FALSE(policy.placesEarly(capped));
    EXPECT_FALSE(policy.placesEarly(tile));

    // Weight still separates blocks the count cannot tell apart.
    Block hotSingle;
    hotSingle.placementFreedom = 1024;
    hotSingle.weight = 5.0;
    hotSingle.leader = 2;
    Block coldSingle;
    coldSingle.placementFreedom = 1024;
    coldSingle.weight = 1.0;
    coldSingle.leader = 3;
    EXPECT_TRUE(policy.placesBefore(hotSingle, coldSingle));
    EXPECT_FALSE(policy.placesBefore(coldSingle, hotSingle));
}

TEST_F(GreedyAllocatorTest, FreedomEvictionDisplacesAHotterBlockThatHasSomewhereElseToGo) {
    // The recovery rule agreeing with the ordering rule. A hot single sitting
    // inside an otherwise-free run is what keeps a wide range out of it, and
    // weight says the single stays because it is worth more. Freedom asks the
    // question the situation poses instead: which of the two has anywhere else
    // to be.
    Block tile;
    tile.width = 8;
    tile.placementFreedom = 509;
    tile.weight = 0.1;
    tile.leader = 1;

    Block hotSingle;
    hotSingle.placementFreedom = 1024;
    hotSingle.weight = 100.0;
    hotSingle.leader = 2;

    EXPECT_TRUE(freedomPolicy().mayEvict(tile, hotSingle));
    EXPECT_FALSE(weightPolicy().mayEvict(tile, hotSingle));

    // Not a licence to shuffle: the freer block still cannot displace the one
    // with fewer places to go, which is what keeps eviction chains finite.
    EXPECT_FALSE(freedomPolicy().mayEvict(hotSingle, tile));

    // Among equally free blocks it is the weight rule, unchanged.
    Block otherSingle;
    otherSingle.placementFreedom = 1024;
    otherSingle.weight = 1.0;
    otherSingle.leader = 3;
    EXPECT_TRUE(freedomPolicy().mayEvict(hotSingle, otherSingle));
    EXPECT_FALSE(freedomPolicy().mayEvict(otherSingle, hotSingle));

    // And the weight policy keeps its own protection for capped blocks, which
    // it still needs while it still has a phase for them.
    Block capped;
    capped.width = 2;
    capped.maxIndex = kVgprBankSize - 1;
    capped.placementFreedom = 128;
    capped.weight = 0.1;
    capped.leader = 4;
    EXPECT_FALSE(weightPolicy().mayEvict(hotSingle, capped));
}

TEST_F(GreedyAllocatorTest, ARefusalSaysWhetherTheBlockersCouldHaveMoved) {
    // The question recoloring turns on, answered in the refusal itself. A wide
    // block that cannot be placed is worth reshuffling for only if the blocks in
    // its way have somewhere else to go, so the refusal reports how many of them
    // are freer than it and how many are pinned where they are.
    //
    // Two free regions remain: v240-v247, which is the only run the tile could
    // use, and v300-v307, which holds a live-in kept alive to the end so the
    // tile cannot reuse it. The singles are placed first under weight order,
    // take v240, and leave the tile nowhere.
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = createWmmaBf16(entry, /*dst=*/100, /*a=*/300, /*b=*/300, /*c=*/300);
    for (int i = 0; i < 4; ++i) {
        defineVgprs(entry, /*base=*/200 + i, /*count=*/1);
        createVAddInBlock(entry, kRaTestArch, /*dest=*/500 + i, /*src0=*/200 + i, /*src1=*/200 + i);
    }
    createVAddInBlock(entry, kRaTestArch, /*dest=*/40, /*src0=*/100, /*src1=*/101);
    // Keeps the live-in occupying v300-v307 past the tile's definition, so the
    // tile cannot take the registers it vacates.
    createVAddInBlock(entry, kRaTestArch, /*dest=*/41, /*src0=*/300, /*src1=*/301);
    ASSERT_TRUE(liftForAllocation(*func));
    ASSERT_NE(ssaDefinedValue(*wmma, 0), nullptr);

    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {}, evenVBasesOnly());
    setup.target().reserve(RegType::V, /*first=*/0, /*count=*/240);
    setup.target().reserve(RegType::V, /*first=*/248, /*count=*/52);
    setup.target().reserve(RegType::V, /*first=*/308, /*count=*/716);

    const std::string error = colourError(setup);
    EXPECT_TRUE(contains(error, "freer than this one")) << error;
    EXPECT_TRUE(contains(error, "occupied by")) << error;
    // And the shape histogram comes with it, so a reader can see how coarse the
    // ordering had to be.
    EXPECT_TRUE(contains(error, "v blocks by width")) << error;
    EXPECT_TRUE(contains(error, "by freedom")) << error;
}

// ---------------------------------------------------------------------------
// Soft pairings
// ---------------------------------------------------------------------------

namespace {

/// A one-row table wanting every destination on its first source's register.
/// Stands in for a real pairing rule without depending on a shipped one.
AllocationRules destPrefersFirstSource() {
    AllocationRule rule;
    rule.name = "DestPrefersFirstSource";
    rule.description = "a destination would rather reuse its first source's register";
    rule.status = RuleStatus::Active;
    rule.satisfiedBy = [](RegKey a, RegKey b) { return a == b; };
    rule.addPreferences = [](const StinkyInstruction&, const OperandValues& values,
                             std::vector<Preference>& out) {
        const std::span<const SSAValueID> dest = values(0, /*isDest=*/true);
        const std::span<const SSAValueID> src = values(0, /*isDest=*/false);
        if (dest.empty() || src.empty()) return;
        out.push_back({dest[0], src[0], 0, 1.0});
    };
    return AllocationRules({rule});
}

/// `v[dest:dest+width-1] = ds_load_bN v<addr>` -- a vector tuple of a chosen
/// width, so a pairing can relate members sitting at different offsets.
StinkyInstruction* dsLoad(BasicBlock* bb, int dest, uint16_t width, int addr) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* load = builder.create(
        getMCIDByUOp(width == 2 ? GFX::ds_load_b64 : GFX::ds_load_b128, kRaTestArch));
    load->addDestReg(StinkyRegister("v", dest, width));
    load->addSrcReg(StinkyRegister("v", addr, 1));
    return load;
}

/// Wants a destination on its address register.
///
/// Contrived on purpose. What it buys over destPrefersFirstSource is a pairing
/// between members at *different* offsets of their tuples, which is the only
/// shape where folding produces a block wider than either end -- and so the
/// only shape where folding can ask placement for something neither end did.
AllocationRules destPrefersItsAddress() {
    AllocationRule rule;
    rule.name = "DestPrefersItsAddress";
    rule.description = "a load destination would rather reuse its address register";
    rule.status = RuleStatus::Active;
    rule.satisfiedBy = [](RegKey a, RegKey b) { return a == b; };
    rule.addPreferences = [](const StinkyInstruction&, const OperandValues& values,
                             std::vector<Preference>& out) {
        const std::span<const SSAValueID> dest = values(0, /*isDest=*/true);
        const std::span<const SSAValueID> addr = values(0, /*isDest=*/false);
        if (dest.empty() || addr.empty()) return;
        out.push_back({dest[0], addr[0], 0, 1.0});
    };
    return AllocationRules({rule});
}

/// destPrefersItsAddress, plus a placement rule only a folded block can break.
///
/// Five registers wide is what the fold below produces and neither end is, so
/// confining that width to one base leaves the fold legal to make and
/// impossible to place -- which is the case the retry exists for.
AllocationRules addressPairingWithOneWideBase() {
    AllocationRule narrow;
    narrow.name = "WideVBlocksStartAtZero";
    narrow.description = "a V block five registers or wider must start at index 0";
    narrow.status = RuleStatus::Active;
    narrow.forbidsBase = [](RegType regClass, uint32_t base, uint32_t width) {
        return regClass == RegType::V && width >= 5 && base != 0;
    };
    return AllocationRules({narrow, destPrefersItsAddress().all().front()});
}

}  // namespace

TEST_F(GreedyAllocatorTest, FoldingProducesABlockWiderThanEitherEndOfThePair) {
    // The address is DWORD 1 of a two-wide tuple and the destination is DWORD 0
    // of a four-wide one, so putting them on one register leaves the tuple
    // below the destination and the rest of the destination above it: five
    // registers where neither end needed more than four.
    BasicBlock* entry = block("entry");
    StinkyInstruction* narrow = dsLoad(entry, /*dest=*/10, /*width=*/2, /*addr=*/50);
    StinkyInstruction* wide = dsLoad(entry, /*dest=*/12, /*width=*/4, /*addr=*/11);
    createVAddInBlock(entry, kRaTestArch, /*dest=*/61, /*src0=*/12, /*src1=*/13);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* dest = ssaDefinedValue(*wide, 0);
    const std::vector<StinkySSAValue*> address = ssaSourceUnits(*wide, 0);
    ASSERT_NE(dest, nullptr);
    ASSERT_EQ(address.size(), 1u);
    ASSERT_NE(address[0], nullptr);

    AllocationSetup paired(*func, RegClassSet::only(RegType::V), {}, destPrefersItsAddress());
    CompactingGreedyAllocator allocator;
    const AllocationResult coloured = colourWith(allocator, paired);

    EXPECT_EQ(coloured.assignmentOf(dest->valueId()).idx,
              coloured.assignmentOf(address[0]->valueId()).idx)
        << coloured.toString();

    // The width is the point, so count it rather than infer it. Six values,
    // two of them sharing one register, leaves five in a row -- which is what
    // the test below then finds nowhere to put.
    std::set<uint32_t> occupied;
    for (unsigned unit = 0; unit < 4; ++unit) {
        const StinkySSAValue* value = ssaDefinedValue(*wide, unit);
        ASSERT_NE(value, nullptr) << "wide unit " << unit;
        occupied.insert(coloured.assignmentOf(value->valueId()).idx);
    }
    for (unsigned unit = 0; unit < 2; ++unit) {
        const StinkySSAValue* value = ssaDefinedValue(*narrow, unit);
        ASSERT_NE(value, nullptr) << "narrow unit " << unit;
        occupied.insert(coloured.assignmentOf(value->valueId()).idx);
    }
    ASSERT_EQ(occupied.size(), 5u) << coloured.toString();
    EXPECT_EQ(*occupied.rbegin() - *occupied.begin(), 4u) << "expected one run of five";
}

TEST_F(GreedyAllocatorTest, AFoldThatCannotBePlacedGivesWayRatherThanRefusing) {
    // The same pair, with the one base its folded width may start at already
    // held by a live-in. Folding is legal to make and impossible to place.
    //
    // This is the invariant the whole framework rests on: a soft rule may not
    // decide whether a kernel colours. Placement refuses, the run is retried
    // with folding off, and the two ends go back to separate registers -- four
    // wide and two wide, which the rule above does not constrain.
    BasicBlock* entry = block("entry");
    createVAddInBlock(entry, kRaTestArch, /*dest=*/60, /*src0=*/0, /*src1=*/0);
    dsLoad(entry, /*dest=*/10, /*width=*/2, /*addr=*/50);
    StinkyInstruction* wide = dsLoad(entry, /*dest=*/12, /*width=*/4, /*addr=*/11);
    createVAddInBlock(entry, kRaTestArch, /*dest=*/61, /*src0=*/12, /*src1=*/13);
    // Read again, so v0 is live across everything. It is the register the
    // dispatch filled, hence pinned, so base 0 stays unusable for any block at
    // all -- and base 0 is the only base the folded width may start at.
    createVAddInBlock(entry, kRaTestArch, /*dest=*/62, /*src0=*/0, /*src1=*/0);
    ASSERT_TRUE(liftForAllocation(*func));

    const StinkySSAValue* dest = ssaDefinedValue(*wide, 0);
    const std::vector<StinkySSAValue*> address = ssaSourceUnits(*wide, 0);
    ASSERT_NE(dest, nullptr);
    ASSERT_EQ(address.size(), 1u);
    ASSERT_NE(address[0], nullptr);

    AllocationSetup paired(*func, RegClassSet::only(RegType::V), {},
                           addressPairingWithOneWideBase());
    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> coloured = allocator.allocate(paired.context());

    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, paired.context()).ok());
    EXPECT_NE(coloured->assignmentOf(dest->valueId()).idx,
              coloured->assignmentOf(address[0]->valueId()).idx)
        << coloured->toString();
}

TEST_F(GreedyAllocatorTest, ARetryThatAlsoRefusesStillSaysWhereTheFoldStopped) {
    // The same function with only v0..v3 left. The folded block still has base
    // 0 alone, which v0 holds, and once folding gives way the four-wide
    // destination has no base either. The retry's refusal is the one the caller
    // reads, so it has to carry the folded attempt's too, or a fold that ran and
    // failed looks exactly like no fold at all.
    BasicBlock* entry = block("entry");
    createVAddInBlock(entry, kRaTestArch, /*dest=*/60, /*src0=*/0, /*src1=*/0);
    dsLoad(entry, /*dest=*/10, /*width=*/2, /*addr=*/50);
    dsLoad(entry, /*dest=*/12, /*width=*/4, /*addr=*/11);
    createVAddInBlock(entry, kRaTestArch, /*dest=*/61, /*src0=*/12, /*src1=*/13);
    createVAddInBlock(entry, kRaTestArch, /*dest=*/62, /*src0=*/0, /*src1=*/0);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup paired(*func, RegClassSet::only(RegType::V), {},
                           addressPairingWithOneWideBase());
    keepOnlyFirstVgprs(paired, 4);
    AllocationContext advising = paired.context();
    SplitAdvice advice;
    advising.splitAdvice = &advice;
    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> coloured = allocator.allocate(advising);

    ASSERT_TRUE(coloured.hasError());
    const std::string& error = coloured.getError();
    EXPECT_TRUE(error.starts_with("@kernel: ")) << error;
    EXPECT_TRUE(contains(error, "\n    with folding: no v register is free")) << error;
    EXPECT_FALSE(contains(error, "with folding: @")) << error;
    // The advice is the retry's too, as its refusal comes first: what stopped
    // the four-wide destination, not the folded block of five.
    EXPECT_EQ(advice.width, 4u);
}

TEST_F(GreedyAllocatorTest, APairingPullsABlockOffTheRegisterFirstFitWouldTake) {
    // v300 is a live-in that stays at its register and dies at the add, so that
    // register is free for the destination afterwards. The destination has no
    // reason to go there: v40 is withheld, so first-fit gives it v0. The
    // pairing is what changes that, and the contrast against the same function
    // with no rule is what makes this a test of the pairing rather than of the
    // function being small.
    //
    // Withholding v40 is what leaves anything to observe. A block sits on its
    // own hint when the register is free, and no preference outranks that, so a
    // destination still able to reach v40 would never move for a pairing.
    BasicBlock* entry = block("entry");
    StinkyInstruction* add = createVAddInBlock(entry, kRaTestArch, /*dest=*/40, /*src0=*/300,
                                               /*src1=*/300);
    ASSERT_TRUE(liftForAllocation(*func));
    const StinkySSAValue* dest = ssaDefinedValue(*add);
    ASSERT_NE(dest, nullptr);

    GreedyAllocator allocator;

    AllocationSetup unpaired(*func, RegClassSet::only(RegType::V));
    unpaired.target().reserve(RegType::V, 40, 1);
    EXPECT_EQ(colourWith(allocator, unpaired).assignmentOf(dest->valueId()).idx, 0u);

    AllocationSetup paired(*func, RegClassSet::only(RegType::V), {}, destPrefersFirstSource());
    paired.target().reserve(RegType::V, 40, 1);
    EXPECT_EQ(colourWith(allocator, paired).assignmentOf(dest->valueId()).idx, 300u);
}

TEST_F(GreedyAllocatorTest, AnUnsatisfiablePairingIsSkippedRatherThanRefused) {
    // The safety property. Here v300 is read again after the add, so it is
    // still live where the destination would have to sit and the two cannot
    // share. The preference simply goes unmet: scoring only ever reorders
    // bases that placement had already accepted, so there is nothing it can
    // refuse.
    BasicBlock* entry = block("entry");
    StinkyInstruction* add = createVAddInBlock(entry, kRaTestArch, /*dest=*/40, /*src0=*/300,
                                               /*src1=*/300);
    createVAddInBlock(entry, kRaTestArch, /*dest=*/41, /*src0=*/300, /*src1=*/40);
    ASSERT_TRUE(liftForAllocation(*func));
    const StinkySSAValue* dest = ssaDefinedValue(*add);
    ASSERT_NE(dest, nullptr);

    AllocationSetup paired(*func, RegClassSet::only(RegType::V), {}, destPrefersFirstSource());
    CompactingGreedyAllocator allocator;
    const AllocationResult coloured = colourWith(allocator, paired);

    EXPECT_NE(coloured.assignmentOf(dest->valueId()).idx, 300u) << coloured.toString();
}

namespace {

/// `v<dest> = v_mov_b32 0`, a value the function defines and so may move.
StinkyInstruction* vMovZero(BasicBlock* bb, int dest) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
    mov->addDestReg(StinkyRegister("v", dest, 1));
    mov->addSrcReg(StinkyRegister(0));
    return mov;
}

/// mem[v<addr>] = v<data>: reads two values and defines none.
void dsStoreB32(BasicBlock* bb, int addr, int data) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* store = builder.create(getMCIDByUOp(GFX::ds_store_b32, kRaTestArch));
    store->addSrcReg(StinkyRegister("v", addr, 1));
    store->addSrcReg(StinkyRegister("v", data, 1));
}

/// Four ranges in a path, A-B-C-D, each overlapping only its neighbours, so
/// two registers hold them all when they are placed in the order they start.
///
/// Weights are uses over length, which puts D first, then A, B and C. D and A
/// do not overlap, so both take v0; B takes v1; and C, which overlaps B and D,
/// is the lightest of the four and may evict neither.
std::vector<StinkyInstruction*> overlappingPath(BasicBlock* entry) {
    std::vector<StinkyInstruction*> defs;
    defs.push_back(vMovZero(entry, 0));  // A
    defs.push_back(vMovZero(entry, 1));  // B
    dsStoreB32(entry, 0, 0);
    dsStoreB32(entry, 0, 0);             // A ends, after four uses
    defs.push_back(vMovZero(entry, 2));  // C
    dsStoreB32(entry, 1, 1);             // B ends, after two
    defs.push_back(vMovZero(entry, 3));  // D
    dsStoreB32(entry, 2, 3);             // C ends, after one
    dsStoreB32(entry, 3, 3);             // D ends, after three
    return defs;
}

}  // namespace

TEST_F(GreedyAllocatorTest, ProgramOrderColoursAPathThatWeightOrderCannot) {
    const std::vector<StinkyInstruction*> defs = overlappingPath(block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    ASSERT_NO_FATAL_FAILURE(keepOnlyFirstVgprs(setup, 2));

    CompactingGreedyAllocator byWeight;
    EXPECT_TRUE(byWeight.allocate(setup.context()).hasError());

    ProgramOrderedGreedyAllocator byProgram;
    const AllocationResult coloured = colourWith(byProgram, setup);
    // A and C share one register, B and D the other.
    const auto regOf = [&](size_t i) {
        return coloured.assignmentOf(idOf(ssaDefinedValue(*defs[i]))).idx;
    };
    EXPECT_EQ(regOf(0), 0u);
    EXPECT_EQ(regOf(1), 1u);
    EXPECT_EQ(regOf(2), 0u);
    EXPECT_EQ(regOf(3), 1u);
}

TEST_F(GreedyAllocatorTest, LargestFirstPlacesTheLongestRangeFirst) {
    const std::vector<StinkyInstruction*> defs = overlappingPath(block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    ASSERT_NO_FATAL_FAILURE(keepOnlyFirstVgprs(setup, 2));

    LargestFirstGreedyAllocator bySize;
    const AllocationResult coloured = colourWith(bySize, setup);
    // B lives longest, so it is placed first and takes the lowest register.
    EXPECT_EQ(coloured.assignmentOf(idOf(ssaDefinedValue(*defs[1]))).idx, 0u)
        << coloured.toString();
}

TEST_F(GreedyAllocatorTest, PreferringTheProducerQuadrantKeepsABlockInItsBank) {
    BasicBlock* entry = block("entry");
    const StinkyInstruction* def = vMovZero(entry, 300);
    dsStoreB32(entry, 300, 300);
    ASSERT_TRUE(liftForAllocation(*func));
    const SSAValueID value = idOf(ssaDefinedValue(*def));

    AllocationSetup setup(*func);
    CompactingGreedyAllocator allocator;
    EXPECT_EQ(colourWith(allocator, setup).assignmentOf(value).idx, 0u) << "packs to the bottom";

    AllocationContext preferring = setup.context();
    preferring.preferProducerQuadrant = true;
    Expected<AllocationResult> kept = allocator.allocate(preferring);
    ASSERT_TRUE(kept.hasValue()) << kept.getError();
    EXPECT_EQ(kept->assignmentOf(value).idx, kVgprBankSize) << "the lowest base in bank 1";
}

TEST_F(GreedyAllocatorTest, PreferringTheProducerQuadrantFallsBackWhenTheBankIsFull) {
    BasicBlock* entry = block("entry");
    const StinkyInstruction* def = vMovZero(entry, 300);
    dsStoreB32(entry, 300, 300);
    ASSERT_TRUE(liftForAllocation(*func));
    const SSAValueID value = idOf(ssaDefinedValue(*def));

    AllocationSetup setup(*func);
    setup.target().reserve(RegType::V, /*first=*/kVgprBankSize, /*count=*/kVgprBankSize);
    AllocationContext preferring = setup.context();
    preferring.preferProducerQuadrant = true;
    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> coloured = allocator.allocate(preferring);

    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_EQ(coloured->assignmentOf(value).idx, 0u);
}

TEST_F(GreedyAllocatorTest, ThePlacementTableHasARowPerBlockAndMarksTheRefusal) {
    overlappingPath(block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    ASSERT_NO_FATAL_FAILURE(keepOnlyFirstVgprs(setup, 2));

    const std::string path = ::testing::TempDir() + "greedy_blocks.tsv";
    AllocationContext dumping = setup.context();
    dumping.blockDumpPath = path;
    CompactingGreedyAllocator byWeight;
    ASSERT_TRUE(byWeight.allocate(dumping).hasError());

    std::ifstream in(path);
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) lines.push_back(line);
    ASSERT_EQ(lines.size(), 5u) << "a header and the four blocks";
    EXPECT_TRUE(lines[0].starts_with("class\tleader\twidth")) << lines[0];
    size_t refused = 0;
    for (size_t i = 1; i < lines.size(); ++i) {
        if (lines[i].ends_with("\t1")) ++refused;
    }
    EXPECT_EQ(refused, 1u);
}

TEST_F(GreedyAllocatorTest, ThePlacementTableShowsThePlannedBank) {
    // Under quadrant=prefer the planned bank is the hint's, and v300 is in bank 1.
    BasicBlock* entry = block("entry");
    vMovZero(entry, 300);
    dsStoreB32(entry, 300, 300);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);

    const std::string path = ::testing::TempDir() + "greedy_planned_bank.tsv";
    AllocationContext preferring = setup.context();
    preferring.preferProducerQuadrant = true;
    preferring.blockDumpPath = path;
    CompactingGreedyAllocator allocator;
    ASSERT_TRUE(allocator.allocate(preferring).hasValue());

    std::ifstream in(path);
    std::vector<std::vector<std::string>> rows;
    for (std::string line; std::getline(in, line);) {
        std::vector<std::string>& row = rows.emplace_back();
        std::istringstream fields(line);
        for (std::string field; std::getline(fields, field, '\t');) row.push_back(field);
    }
    ASSERT_EQ(rows.size(), 2u) << "a header and the one block";
    const auto column = std::find(rows[0].begin(), rows[0].end(), "plannedBank");
    ASSERT_NE(column, rows[0].end());
    EXPECT_EQ(rows[1][static_cast<size_t>(column - rows[0].begin())], "1");
}

namespace {

/// Each value's bank under \p coloured, for pricing a colouring.
std::vector<uint8_t> banksOf(const Function& function, const AllocationResult& coloured) {
    std::vector<uint8_t> banks(function.ssaArena().valueCount() + 1, kUnknownBank);
    for (const StinkySSAValue* value : function.ssaArena().values()) {
        if (value == nullptr || !coloured.isAssigned(value->valueId())) continue;
        const RegKey reg = coloured.assignmentOf(value->valueId());
        if (reg.type == RegType::V) banks[value->valueId()] = reg.idx / kVgprBankSize;
    }
    return banks;
}

/// Prices one value: nothing in bank 1, ten anywhere else.
class WantsBankOne final : public BankCostModel {
   public:
    explicit WantsBankOne(SSAValueID value) : value_(value) {}

    std::span<const SSAValueID> bankSensitiveValues() const override {
        return {&value_, 1};
    }

    double useWeight(SSAValueID value) const override {
        return value == value_ ? 10.0 : 0.0;
    }

    double cost(std::span<const uint8_t> banks) const override {
        return costIn(value_ < banks.size() ? banks[value_] : kUnknownBank);
    }

    double delta(std::span<const uint8_t> banks, std::span<const SSAValueID> moved,
                 uint8_t bank) const override {
        if (!std::binary_search(moved.begin(), moved.end(), value_)) return 0.0;
        return costIn(bank) - cost(banks);
    }

   private:
    static double costIn(uint8_t bank) {
        return bank == 1 ? 0.0 : 10.0;
    }

    SSAValueID value_;
};

}  // namespace

TEST_F(GreedyAllocatorTest, ThePlanGivesALoopsStoresOneBankWord) {
    // A loop stores one value and then another through one address. Only v0, v1
    // and v256 are free. Packing from the bottom keeps the address in bank 0
    // with one of the data values, so the stores need different words. The plan
    // puts the address alone in bank 1 and both data values in bank 0, where
    // the two stores share one.
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* exitBlock = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(loop, loop);
    func->addEdge(loop, exitBlock);
    const StinkyInstruction* address = vMovZero(entry, 0);
    const StinkyInstruction* first = vMovZero(entry, 1);
    const StinkyInstruction* second = vMovZero(entry, 256);
    dsStoreB32(loop, 0, 1);
    dsStoreB32(loop, 0, 256);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func);
    const uint32_t indexes = setup.target().indexCount(RegType::V);
    setup.target().reserve(RegType::V, /*first=*/2, /*count=*/kVgprBankSize - 2);
    setup.target().reserve(RegType::V, /*first=*/kVgprBankSize + 1,
                           /*count=*/indexes - kVgprBankSize - 1);
    CompactingGreedyAllocator allocator;
    const AllocationResult packed = colourWith(allocator, setup);

    const VgprMsbStreamModel model(*func, setup.context().loops);
    AllocationContext planning = setup.context();
    PlanOutcome outcome;
    planning.bankCost = &model;
    planning.planOutcome = &outcome;
    Expected<AllocationResult> planned = allocator.allocate(planning);
    ASSERT_TRUE(planned.hasValue()) << planned.getError();
    EXPECT_TRUE(verifyAllocation(*func, *planned, planning).ok());

    const auto bankOf = [&](const StinkyInstruction* def) {
        return planned->assignmentOf(idOf(ssaDefinedValue(*def))).idx / kVgprBankSize;
    };
    EXPECT_EQ(bankOf(address), 1u) << planned->toString();
    EXPECT_EQ(bankOf(first), 0u) << planned->toString();
    EXPECT_EQ(bankOf(second), 0u) << planned->toString();
    EXPECT_LT(model.cost(banksOf(*func, *planned)), model.cost(banksOf(*func, packed)));
    EXPECT_EQ(outcome.planned, 3u);
    EXPECT_EQ(outcome.honoured, 3u);
    EXPECT_TRUE(outcome.dropped.empty());
}

TEST_F(GreedyAllocatorTest, APlanThatPlacementRefusesGivesWay) {
    // Free: v1 and v3 in bank 0, v256 and v257 in bank 1. The pair needs two
    // adjacent registers, which only bank 1 has. The plan puts the single value
    // there first, and the pair is lighter, so it may not evict it: placing by
    // the plan is refused. The colouring made without the plan packs the single
    // value into bank 0 and leaves bank 1 to the pair.
    BasicBlock* entry = block("entry");
    const StinkyInstruction* single = vMovZero(entry, 300);
    vMovZero(entry, 301);
    createDsLoadB64(entry, 400, 300);
    dsStoreB32(entry, 300, 301);
    dsStoreB32(entry, 300, 300);
    createDsStoreB64(entry, 300, 400);
    dsStoreB32(entry, 301, 301);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func);
    const uint32_t indexes = setup.target().indexCount(RegType::V);
    setup.target().reserve(RegType::V, /*first=*/0, /*count=*/1);
    setup.target().reserve(RegType::V, /*first=*/2, /*count=*/1);
    setup.target().reserve(RegType::V, /*first=*/4, /*count=*/kVgprBankSize - 4);
    setup.target().reserve(RegType::V, /*first=*/kVgprBankSize + 2,
                           /*count=*/indexes - kVgprBankSize - 2);

    const SSAValueID singleId = idOf(ssaDefinedValue(*single));
    const WantsBankOne model(singleId);
    AllocationContext planning = setup.context();
    PlanOutcome outcome;
    planning.bankCost = &model;
    planning.planOutcome = &outcome;
    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> coloured = allocator.allocate(planning);
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_TRUE(verifyAllocation(*func, *coloured, planning).ok());
    EXPECT_EQ(outcome.planned, 1u);
    EXPECT_FALSE(outcome.dropped.empty());
    EXPECT_EQ(coloured->assignmentOf(singleId).idx / kVgprBankSize, 0u) << coloured->toString();

    // Under planOnly, as quadrant=auto asks once it has coloured without a
    // plan, the plan's refusal is the answer, and the advice is that colouring's.
    PlanOutcome only;
    SplitAdvice advice;
    planning.planOnly = true;
    planning.planOutcome = &only;
    planning.splitAdvice = &advice;
    const Expected<AllocationResult> refused = allocator.allocate(planning);
    ASSERT_TRUE(refused.hasError());
    EXPECT_FALSE(contains(refused.getError(), "with the bank plan")) << refused.getError();
    EXPECT_EQ(only.planned, 1u);
    EXPECT_TRUE(only.dropped.empty());
    EXPECT_TRUE(advice.empty());
}

TEST_F(GreedyAllocatorTest, UnderPlanOnlyAPlanThatGivesNoBlockABankRefusesBeforePlacing) {
    // Without planOnly such a run places as it would with no plan. Under it,
    // that colouring was made already, so the run stops before placing.
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func);
    const WantsBankOne model(/*value=*/1000);
    AllocationContext planning = setup.context();
    planning.bankCost = &model;
    CompactingGreedyAllocator allocator;
    ASSERT_TRUE(allocator.allocate(planning).hasValue());

    planning.planOnly = true;
    const Expected<AllocationResult> refused = allocator.allocate(planning);
    ASSERT_TRUE(refused.hasError());
    EXPECT_TRUE(contains(refused.getError(), "the bank plan gives no block a bank"))
        << refused.getError();
}

TEST_F(GreedyAllocatorTest, UnderAPlanEveryOrderPlacesCappedBlocksBeforePlannedOnes) {
    // The plan counts a capped block in the bank its ceiling allows before it
    // gives the other blocks theirs, so no planned block may reach that bank
    // first. The weight, program and largest-first orders have a phase for
    // capped blocks. The freedom order folds it into its comparator, which the
    // planned blocks skip by going ahead of the queue. Read off the placement
    // table's rank column, since a scale operand and the planned value never
    // compete for a register here: the colouring cannot show the order.
    BasicBlock* entry = block("entry");
    defineVgprs(entry, /*base=*/130, /*count=*/2);
    defineVgprs(entry, /*base=*/140, /*count=*/2);
    const StinkyInstruction* single = vMovZero(entry, 300);
    dsStoreB32(entry, 300, 300);
    createWmmaScale16(entry, /*dst=*/100, /*a=*/400, /*b=*/420, /*scaleA=*/130, /*scaleB=*/140);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const WantsBankOne model(idOf(ssaDefinedValue(*single)));

    CompactingGreedyAllocator byWeight;
    FreedomOrderedGreedyAllocator byFreedom;
    ProgramOrderedGreedyAllocator byProgram;
    LargestFirstGreedyAllocator byLargest;
    for (RegisterAllocator* allocator :
         {static_cast<RegisterAllocator*>(&byWeight), static_cast<RegisterAllocator*>(&byFreedom),
          static_cast<RegisterAllocator*>(&byProgram),
          static_cast<RegisterAllocator*>(&byLargest)}) {
        SCOPED_TRACE(allocator->name());
        const std::string path = ::testing::TempDir() + "greedy_capped_before_planned.tsv";
        AllocationContext planning = setup.context();
        PlanOutcome outcome;
        planning.bankCost = &model;
        planning.planOutcome = &outcome;
        planning.blockDumpPath = path;
        ASSERT_TRUE(allocator->allocate(planning).hasValue());
        ASSERT_EQ(outcome.planned, 1u);
        ASSERT_TRUE(outcome.dropped.empty()) << outcome.dropped;

        std::ifstream in(path);
        std::vector<std::vector<std::string>> rows;
        for (std::string line; std::getline(in, line);) {
            std::vector<std::string>& row = rows.emplace_back();
            std::istringstream fields(line);
            for (std::string field; std::getline(fields, field, '\t');) row.push_back(field);
        }
        ASSERT_FALSE(rows.empty());
        const auto columnOf = [&](const std::string& name) {
            return static_cast<size_t>(std::find(rows[0].begin(), rows[0].end(), name) -
                                       rows[0].begin());
        };
        const size_t cappedColumn = columnOf("capped");
        const size_t plannedColumn = columnOf("plannedBank");
        const size_t rankColumn = columnOf("rank");
        ASSERT_LT(rankColumn, rows[0].size());

        std::vector<int> cappedRanks;
        std::vector<int> plannedRanks;
        for (size_t row = 1; row < rows.size(); ++row) {
            const int rank = std::stoi(rows[row][rankColumn]);
            if (rows[row][cappedColumn] == "1") cappedRanks.push_back(rank);
            if (rows[row][plannedColumn] != "-1") plannedRanks.push_back(rank);
        }
        ASSERT_EQ(cappedRanks.size(), 2u) << "the two scale pairs";
        ASSERT_EQ(plannedRanks.size(), 1u);
        EXPECT_LT(*std::max_element(cappedRanks.begin(), cappedRanks.end()), plannedRanks[0]);
    }
}
