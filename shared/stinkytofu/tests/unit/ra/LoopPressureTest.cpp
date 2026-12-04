// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// What fills the VGPRs where a loop peaks, and the occupancy step it is
// measured against.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "AllocationTestUtils.hpp"
#include "stinkytofu/analysis/asm/ssa/SSALiveIntervals.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/ssa/StinkySSAValue.hpp"
#include "stinkytofu/support/LoopDetection.hpp"
#include "stinkytofu/transforms/asm/ra/LoopPressure.hpp"

using namespace stinkytofu;
using namespace stinkytofu::test;

namespace {

/// v[dst:dst+7] = v_wmma_f32_16x16x32_bf16(v[a:a+7], v[b:b+7], v[c:c+7]).
void wmma(BasicBlock* bb, int dst, int a, int b, int c) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* inst =
        builder.create(getMCIDByUOp(GFX::v_wmma_f32_16x16x32_bf16, kRaTestArch));
    inst->addDestReg(StinkyRegister("v", dst, 8));
    inst->addSrcReg(StinkyRegister("v", a, 8));
    inst->addSrcReg(StinkyRegister("v", b, 8));
    inst->addSrcReg(StinkyRegister("v", c, 8));
}

/// `v_wmma_scale16 dst, a, b, 0, scaleA, scaleB`, whose two scale fields
/// select no bank slot.
void wmmaScale16(BasicBlock* bb, int dst, int a, int b, int scaleA, int scaleB) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* inst =
        builder.create(getMCIDByUOp(GFX::v_wmma_scale16_f32_16x16x128_f8f6f4, kRaTestArch));
    inst->addDestReg(StinkyRegister("v", dst, 8));
    inst->addSrcReg(StinkyRegister("v", a, 8));
    inst->addSrcReg(StinkyRegister("v", b, 8));
    inst->addSrcReg(StinkyRegister(0));
    inst->addSrcReg(StinkyRegister("v", scaleA, 2));
    inst->addSrcReg(StinkyRegister("v", scaleB, 2));
}

/// `v<dest> = v_mov_b32 0`.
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

void sMov(BasicBlock* bb) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_mov_b32, kRaTestArch));
    inst->addDestReg(StinkyRegister("s", 0, 1));
    inst->addSrcReg(StinkyRegister("s", 1, 1));
}

uint32_t count(const LoopPressure& pressure, PressureKind kind) {
    return pressure.byKind[static_cast<size_t>(kind)];
}

class LoopPressureTest : public ::testing::Test {
   protected:
    void SetUp() override {
        func = std::make_unique<Function>("kernel");
        setFunctionArch(*func, kRaTestArch);
    }

    BasicBlock* block(const std::string& label) {
        return func->createBasicBlock(label);
    }

    /// entry -> loop -> exit, the loop branching back to itself.
    void singleLoop() {
        entry = block("entry");
        loop = block("loop");
        exitBlock = block("exit");
        func->addEdge(entry, loop);
        func->addEdge(loop, loop);
        func->addEdge(loop, exitBlock);
    }

    /// Lifts, then measures every loop the function has.
    std::vector<LoopPressure> measure() {
        if (!liftForAllocation(*func)) return {};
        intervals = computeSSALiveIntervals(*func);
        loops = detectLoops(*func);
        return measureLoopPressure(*func, intervals, loops);
    }

    std::unique_ptr<Function> func;
    BasicBlock* entry = nullptr;
    BasicBlock* loop = nullptr;
    BasicBlock* exitBlock = nullptr;
    SSALiveIntervals intervals;
    std::vector<Loop> loops;
};

}  // namespace

TEST_F(LoopPressureTest, CountsEachValueLiveAtThePeakAsWhatItIsToTheLoop) {
    // The WMMA's A and B are 16 units read every trip, its accumulator 8 more.
    // v300 rides through to the exit, v301 is read in the loop, and v302 is
    // made and consumed there; the peak is where all of them are live.
    singleLoop();
    StinkyInstruction* rider = vMovZero(entry, 300);
    vMovZero(entry, 301);
    wmma(loop, /*dst=*/0, /*a=*/256, /*b=*/512, /*c=*/0);
    createVAddInBlock(loop, kRaTestArch, 302, 301, 301);
    dsStoreB32(loop, 301, 302);
    dsStoreB32(exitBlock, 300, 300);

    const std::vector<LoopPressure> measured = measure();
    ASSERT_EQ(measured.size(), 1u);
    const LoopPressure& pressure = measured.front();
    EXPECT_EQ(pressure.loop, &loops.front());
    EXPECT_EQ(pressure.peak, 27u);
    EXPECT_EQ(count(pressure, PressureKind::Accumulator), 8u);
    EXPECT_EQ(count(pressure, PressureKind::Fragment), 16u);
    EXPECT_EQ(count(pressure, PressureKind::Scale), 0u);
    EXPECT_EQ(count(pressure, PressureKind::Passenger), 1u);
    EXPECT_EQ(count(pressure, PressureKind::Invariant), 1u);
    EXPECT_EQ(count(pressure, PressureKind::Local), 1u);
    EXPECT_EQ(pressure.passengers, std::vector<SSAValueID>{rider->getSSAResult(0)->valueId()});
}

TEST_F(LoopPressureTest, AFieldWithNoBankSlotCountsAsAScale) {
    // Two 2-unit scales beside A and B, and a destination that nothing reads,
    // live only where it is written: that point is the peak.
    singleLoop();
    wmmaScale16(loop, /*dst=*/0, /*a=*/256, /*b=*/512, /*scaleA=*/10, /*scaleB=*/12);

    const std::vector<LoopPressure> measured = measure();
    ASSERT_EQ(measured.size(), 1u);
    EXPECT_EQ(measured.front().peak, 28u);
    EXPECT_EQ(count(measured.front(), PressureKind::Accumulator), 8u);
    EXPECT_EQ(count(measured.front(), PressureKind::Fragment), 16u);
    EXPECT_EQ(count(measured.front(), PressureKind::Scale), 4u);
}

TEST_F(LoopPressureTest, ASwmmacIndexIsAFragment) {
    // A v_swmmac's accumulator is its read-write destination; its src2 is the
    // sparse index, read as A and B are. The destination is carried round, so
    // where the swmmac reads, A's 8, B's 16, the index and D's 8 are live.
    singleLoop();
    AsmIRBuilder builder(*loop, kRaTestArch);
    StinkyInstruction* swmmac =
        builder.create(getMCIDByUOp(GFX::v_swmmac_f32_16x16x64_f16, kRaTestArch));
    swmmac->addDestReg(StinkyRegister("v", 0, 8));
    swmmac->addSrcReg(StinkyRegister("v", 256, 8));
    swmmac->addSrcReg(StinkyRegister("v", 512, 16));
    swmmac->addSrcReg(StinkyRegister("v", 600, 1));

    const std::vector<LoopPressure> measured = measure();
    ASSERT_EQ(measured.size(), 1u);
    EXPECT_EQ(count(measured.front(), PressureKind::Accumulator), 8u);
    EXPECT_EQ(count(measured.front(), PressureKind::Fragment), 25u);
}

TEST_F(LoopPressureTest, AFragmentWrittenForTheNextTripIsAFragment) {
    // The WMMA reads A through the header's merge, and the loop then writes the
    // next trip's A. Those writes are named by no WMMA, but they flow into the
    // merge it reads, so they are fragments; the peak is where the last is made.
    singleLoop();
    wmma(loop, /*dst=*/0, /*a=*/256, /*b=*/512, /*c=*/0);
    for (int unit = 0; unit < 8; ++unit) vMovZero(loop, 256 + unit);

    const std::vector<LoopPressure> measured = measure();
    ASSERT_EQ(measured.size(), 1u);
    EXPECT_EQ(measured.front().peak, 24u);
    EXPECT_EQ(count(measured.front(), PressureKind::Accumulator), 8u);
    EXPECT_EQ(count(measured.front(), PressureKind::Fragment), 16u);
    EXPECT_EQ(count(measured.front(), PressureKind::Local), 0u);
}

TEST_F(LoopPressureTest, AValueDefinedInTheLoopIsNeverAPassenger) {
    // v300 is written in the loop and only read after it. It is live from the
    // write to the exit, but the loop makes it, so it is the loop's own.
    singleLoop();
    vMovZero(loop, 300);
    dsStoreB32(exitBlock, 300, 300);

    const std::vector<LoopPressure> measured = measure();
    ASSERT_EQ(measured.size(), 1u);
    EXPECT_TRUE(measured.front().passengers.empty());
    EXPECT_EQ(count(measured.front(), PressureKind::Local), 1u);
    EXPECT_EQ(count(measured.front(), PressureKind::Passenger), 0u);
}

TEST_F(LoopPressureTest, ALoopWithNoVgprLiveHasNoPeak) {
    singleLoop();
    sMov(loop);
    vMovZero(exitBlock, 0);

    const std::vector<LoopPressure> measured = measure();
    ASSERT_EQ(measured.size(), 1u);
    EXPECT_EQ(measured.front().peak, 0u);
    EXPECT_EQ(measured.front().peakSlot, SSASlotIndexes::kInvalidSlot);
    for (const uint32_t units : measured.front().byKind) EXPECT_EQ(units, 0u);
}

TEST_F(LoopPressureTest, ALoopOfTwoBlocksPeaksPastItsHeader) {
    // top -> bottom -> top. v300 rides through both blocks to the exit; v301 is
    // made in top and read in bottom, and v302 is made and consumed in bottom.
    // The WMMA in bottom is where all of them are live, so the peak is in the
    // latch rather than the header, and the rider is a passenger of both.
    entry = block("entry");
    BasicBlock* top = block("top");
    BasicBlock* bottom = block("bottom");
    exitBlock = block("exit");
    func->addEdge(entry, top);
    func->addEdge(top, bottom);
    func->addEdge(bottom, top);
    func->addEdge(bottom, exitBlock);
    StinkyInstruction* rider = vMovZero(entry, 300);
    vMovZero(top, 301);
    createVAddInBlock(bottom, kRaTestArch, 302, 301, 301);
    wmma(bottom, /*dst=*/0, /*a=*/256, /*b=*/512, /*c=*/0);
    dsStoreB32(bottom, 301, 302);
    dsStoreB32(exitBlock, 300, 300);

    const std::vector<LoopPressure> measured = measure();
    ASSERT_EQ(measured.size(), 1u);
    const LoopPressure& pressure = measured.front();
    ASSERT_EQ(pressure.loop->headerBB, top);
    EXPECT_GE(pressure.peakSlot, intervals.slots().blockStart(bottom));
    EXPECT_LT(pressure.peakSlot, intervals.slots().blockEnd(bottom));
    EXPECT_EQ(pressure.peak, 27u);
    EXPECT_EQ(count(pressure, PressureKind::Accumulator), 8u);
    EXPECT_EQ(count(pressure, PressureKind::Fragment), 16u);
    EXPECT_EQ(count(pressure, PressureKind::Passenger), 1u);
    EXPECT_EQ(count(pressure, PressureKind::Local), 2u);
    EXPECT_EQ(pressure.passengers, std::vector<SSAValueID>{rider->getSSAResult(0)->valueId()});
}

TEST_F(LoopPressureTest, ALoopEnteredTwiceIsMeasuredOnTheBlocksATripRuns) {
    // entry -> top -> mid -> top, and entry -> clone -> mid, as an InitC clone
    // jumps into a main loop mid-body. The loop's body reaches back from mid
    // past clone to entry, but no trip runs those two, so the twelve values
    // clone holds at once are not the loop's peak, and v300, defined in entry
    // and read after the loop, is a passenger rather than the loop's own.
    entry = block("entry");
    BasicBlock* top = block("top");
    BasicBlock* clone = block("clone");
    BasicBlock* mid = block("mid");
    exitBlock = block("exit");
    func->addEdge(entry, top);
    func->addEdge(entry, clone);
    func->addEdge(top, mid);
    func->addEdge(clone, mid);
    func->addEdge(mid, top);
    func->addEdge(mid, exitBlock);
    StinkyInstruction* rider = vMovZero(entry, 300);
    for (int unit = 0; unit < 12; ++unit) vMovZero(clone, 310 + unit);
    for (int unit = 0; unit < 12; ++unit) dsStoreB32(clone, 310 + unit, 310 + unit);
    vMovZero(top, 301);
    dsStoreB32(mid, 301, 301);
    dsStoreB32(exitBlock, 300, 300);

    const std::vector<LoopPressure> measured = measure();
    ASSERT_EQ(measured.size(), 1u);
    const LoopPressure& pressure = measured.front();
    ASSERT_EQ(pressure.loop->headerBB, top);
    EXPECT_EQ(pressure.peak, 2u);
    EXPECT_EQ(count(pressure, PressureKind::Passenger), 1u);
    EXPECT_EQ(count(pressure, PressureKind::Local), 1u);
    EXPECT_EQ(pressure.passengers, std::vector<SSAValueID>{rider->getSSAResult(0)->valueId()});
}

TEST_F(LoopPressureTest, MeasuresEachLoopOnItsOwnBlocks) {
    // v300 rides through the first loop and is read in the second, so it is
    // a passenger of one and loop-invariant to the other.
    BasicBlock* head = block("head");
    BasicBlock* first = block("first");
    BasicBlock* second = block("second");
    BasicBlock* last = block("last");
    func->addEdge(head, first);
    func->addEdge(first, first);
    func->addEdge(first, second);
    func->addEdge(second, second);
    func->addEdge(second, last);
    StinkyInstruction* rider = vMovZero(head, 300);
    dsStoreB32(first, 301, 301);
    dsStoreB32(second, 300, 300);

    const std::vector<LoopPressure> measured = measure();
    ASSERT_EQ(measured.size(), 2u);
    const bool firstIsFirst = measured[0].loop->headerBB == first;
    const LoopPressure& inFirst = measured[firstIsFirst ? 0 : 1];
    const LoopPressure& inSecond = measured[firstIsFirst ? 1 : 0];
    ASSERT_EQ(inFirst.loop->headerBB, first);
    ASSERT_EQ(inSecond.loop->headerBB, second);
    EXPECT_EQ(inFirst.passengers, std::vector<SSAValueID>{rider->getSSAResult(0)->valueId()});
    EXPECT_EQ(count(inFirst, PressureKind::Invariant), 1u);
    EXPECT_TRUE(inSecond.passengers.empty());
    EXPECT_EQ(count(inSecond, PressureKind::Invariant), 1u);
}

TEST(MaxVgprsForWavesTest, IsTheLastGranuleStepThatStillRunsThatManyWaves) {
    constexpr std::array<int, 10> kSteps = {1024, 512, 336, 256, 192, 160, 144, 128, 112, 96};
    for (int waves = 1; waves <= 10; ++waves) {
        const std::optional<int> vgprs = getMaxVgprsForWaves(kRaTestArch, waves);
        ASSERT_TRUE(vgprs.has_value()) << waves;
        EXPECT_EQ(*vgprs, kSteps[waves - 1]) << waves;
        EXPECT_GE(getWavesPerSimd(kRaTestArch, *vgprs), waves);
        if (*vgprs < 1024) EXPECT_LT(getWavesPerSimd(kRaTestArch, *vgprs + 1), waves);
    }
}

TEST(MaxVgprsForWavesTest, IsNothingPastTheWaveLimit) {
    EXPECT_FALSE(getMaxVgprsForWaves(kRaTestArch, 11).has_value());
    EXPECT_FALSE(getMaxVgprsForWaves(kRaTestArch, 0).has_value());
}
