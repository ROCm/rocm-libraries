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

#include <limits>

#include "TestHelpers.hpp"
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/logical/LogicalInstructions.hpp"
#include "stinkytofu/transforms/logical/LogicalPeepholePass.hpp"

using namespace stinkytofu;
using namespace stinkytofu::test;

class LogicalPeepholePassTest : public ::testing::Test {
   protected:
    void SetUp() override {
        passCtx = std::make_unique<PassContext>();
        arch = GfxArchID::Gfx1250;

        bb = func.createBasicBlock("entry");
    }

    void TearDown() override {
        passCtx.reset();
    }

    void runPass() {
        auto pass = createLogicalPeepholePass();
        pass->run(func, *passCtx, am);
    }

    Function func{"kernel"};
    std::unique_ptr<PassContext> passCtx;
    BasicBlock* bb;
    GfxArchID arch;
    AnalysisManager am;
};

// Test: Pass can be instantiated and run
TEST_F(LogicalPeepholePassTest, PassInstantiation) {
    auto pass = createLogicalPeepholePass();

    EXPECT_STREQ(pass->getName(), "LogicalPeepholePass");
}

// Test: Pass runs successfully on empty module
TEST_F(LogicalPeepholePassTest, EmptyModule) {
    // Run pass on empty function - should not crash
    runPass();

    // Verify the function is still valid and empty
    EXPECT_TRUE(bb->empty());
}

// Test: Pass runs successfully on module with simple instructions
TEST_F(LogicalPeepholePassTest, SimpleInstructions) {
    // Create instructions using factory functions (returns raw pointers)
    StinkyRegister v0 = vgpr(0);
    StinkyRegister v1 = vgpr(1);
    StinkyRegister v2 = vgpr(2);

    // v1 = v_add_f32(v0, v0) - use factory function
    bb->appendIR(static_cast<IRBase*>(VAddF32(v1, v0, v0, std::nullopt, std::nullopt, "")));

    // v2 = v_mul_f32(v1, 2.0)
    bb->appendIR(static_cast<IRBase*>(VMulF32(v2, v1, vgpr(2), std::nullopt, std::nullopt, "")));

    // Run pass - should not crash
    runPass();

    // Verify instructions are still there (no optimizations expected for this pattern)
    EXPECT_FALSE(bb->empty());

    // Count instructions
    size_t count = 0;
    for (auto& ir : *bb) {
        (void)ir;
        count++;
    }
    EXPECT_EQ(count, 2);
}

// Test: Pass can be run multiple times
TEST_F(LogicalPeepholePassTest, MultipleRuns) {
    StinkyRegister v0 = vgpr(0);
    StinkyRegister v1 = vgpr(1);

    bb->appendIR(static_cast<IRBase*>(VAddF32(v1, v0, v0, std::nullopt, std::nullopt, "")));

    // Run pass multiple times - should not crash and produce same results
    runPass();

    // Count instructions after first run
    size_t count1 = 0;
    for (auto& ir : *bb) {
        (void)ir;
        count1++;
    }

    runPass();

    // Count instructions after second run - should be the same
    size_t count2 = 0;
    for (auto& ir : *bb) {
        (void)ir;
        count2++;
    }

    EXPECT_EQ(count1, count2) << "Multiple runs should produce consistent results";
}

// Test: Mul-Mul fusion pattern (when implemented)
TEST_F(LogicalPeepholePassTest, MulMulFusion) {
    // Create a pattern that could be optimized: mul(mul(x, c1), c2) -> mul(x, c1*c2)
    StinkyRegister v0 = vgpr(0);
    StinkyRegister v1 = vgpr(1);
    StinkyRegister v2 = vgpr(2);

    // v1 = v_mul_f32(v0, 2.0)
    bb->appendIR(static_cast<IRBase*>(VMulF32(v1, v0, vgpr(10), std::nullopt, std::nullopt, "")));

    // v2 = v_mul_f32(v1, 3.0)
    bb->appendIR(static_cast<IRBase*>(VMulF32(v2, v1, vgpr(11), std::nullopt, std::nullopt, "")));

    // Verify we start with 2 instructions
    size_t countBefore = 0;
    for (auto& ir : *bb) {
        (void)ir;
        countBefore++;
    }
    EXPECT_EQ(countBefore, 2);

    // Run pass
    runPass();

    // Verify instructions after pass
    size_t countAfter = 0;
    for (auto& ir : *bb) {
        (void)ir;
        countAfter++;
    }

    // TODO: When pattern matching is implemented, verify optimization:
    // - v1 definition should be removed
    // - v2 should be v_mul_f32(v0, 6.0)
    // For now, just verify no crashes and IR is still valid
    EXPECT_GT(countAfter, 0) << "IR should not be empty after pass";
}

// Test: Add+Mul -> FMA fusion pattern (when implemented)
TEST_F(LogicalPeepholePassTest, AddFMAFusion) {
    // Create a pattern that could be optimized: add(mul(a, b), c) -> fma(a, b, c)
    StinkyRegister v0 = vgpr(0);
    StinkyRegister v1 = vgpr(1);
    StinkyRegister v2 = vgpr(2);
    StinkyRegister v3 = vgpr(3);

    // v2 = v_mul_f32(v0, v1)
    bb->appendIR(static_cast<IRBase*>(VMulF32(v2, v0, v1, std::nullopt, std::nullopt, "")));

    // v3 = v_add_f32(v2, v0)
    bb->appendIR(static_cast<IRBase*>(VAddF32(v3, v2, v0, std::nullopt, std::nullopt, "")));

    // Verify we start with 2 instructions
    size_t countBefore = 0;
    for (auto& ir : *bb) {
        (void)ir;
        countBefore++;
    }
    EXPECT_EQ(countBefore, 2);

    // Run pass
    runPass();

    // Verify instructions after pass
    size_t countAfter = 0;
    for (auto& ir : *bb) {
        (void)ir;
        countAfter++;
    }

    // TODO: When pattern matching is implemented, verify optimization:
    // - v2 definition should be removed
    // - v3 should be v_fma_f32(v0, v1, v0)
    // For now, just verify no crashes and IR is still valid
    EXPECT_GT(countAfter, 0) << "IR should not be empty after pass";
}

// The default pass enables generic MovPropagation. GEMM enables only the faithful
// activation patterns, which update the producer and remove the consumer.
TEST_F(LogicalPeepholePassTest, MovPropagationKeepsProducerWhenResultReadLater) {
    StinkyRegister v3 = vgpr(3);
    StinkyRegister v5 = vgpr(5);
    StinkyRegister v7 = vgpr(7);
    StinkyRegister v8 = vgpr(8);
    StinkyRegister v9 = vgpr(9);
    StinkyRegister v12 = vgpr(12);

    // producer:  v5 = v_mov_b32 v3
    bb->appendIR(static_cast<IRBase*>(VMovB32(v5, v3)));
    // consumer:  v9 = v_add_f32 v7, v5   (MovPropagation_F32_Add candidate; v5 is src1)
    auto* consumer = VAddF32(v9, v7, v5);
    bb->appendIR(consumer);
    bb->appendIR(VAddF32(v12, v5, v8));

    runPass();

    EXPECT_EQ(bb->size(), 3u);
    EXPECT_EQ(consumer->srcs[1], v5);
}

// With no later use, MovPropagation is free to fire: it folds the mov source into the
// consumer and removes the producer. Positive control: the downstream guard above does
// not over-block the legitimate, safe case.
TEST_F(LogicalPeepholePassTest, MovPropagationRemovesProducerWhenResultDeadAfter) {
    StinkyRegister v3 = vgpr(3);
    StinkyRegister v5 = vgpr(5);
    StinkyRegister v7 = vgpr(7);
    StinkyRegister v9 = vgpr(9);

    // producer:  v5 = v_mov_b32 v3
    bb->appendIR(static_cast<IRBase*>(VMovB32(v5, v3)));
    // consumer:  v9 = v_add_f32 v7, v5   (no later use of v5)
    auto* consumer = VAddF32(v9, v7, v5);
    bb->appendIR(consumer);

    runPass();

    ASSERT_EQ(bb->size(), 1u);
    EXPECT_EQ(&*bb->begin(), consumer);
    EXPECT_EQ(consumer->srcs[1], v3);
}

TEST_F(LogicalPeepholePassTest, MovPropagationKeepsProducerUsedTwiceByConsumer) {
    auto v5 = vgpr(5);
    bb->appendIR(VMovB32(v5, vgpr(3)));
    // Even an in-place consumer cannot discard the producer when it replaces only one read.
    auto* consumer = VAddF32(v5, v5, v5);
    bb->appendIR(consumer);

    runPass();

    EXPECT_EQ(bb->size(), 2u);
    EXPECT_EQ(consumer->srcs, (std::vector{v5, v5}));
}

TEST_F(LogicalPeepholePassTest, MovPropagationKeepsProducerWhenSourceChanges) {
    auto v3 = vgpr(3);
    auto v5 = vgpr(5);
    bb->appendIR(VMovB32(v5, v3));
    bb->appendIR(VMovB32(v3, vgpr(4)));
    auto* consumer = VAddF32(vgpr(9), vgpr(7), v5);
    bb->appendIR(consumer);

    runPass();

    EXPECT_EQ(bb->size(), 3u);
    EXPECT_EQ(consumer->srcs[1], v5);
}

TEST_F(LogicalPeepholePassTest, MovPropagationKeepsProducerAcrossBlockExit) {
    for (bool withEdge : {false, true}) {
        SCOPED_TRACE(withEdge);
        Function kernel{"two_blocks"};
        auto* entry = kernel.createBasicBlock("entry");
        auto* next = kernel.createBasicBlock("next");
        if (withEdge) kernel.addEdge(entry, next);
        auto v5 = vgpr(5);
        entry->appendIR(VMovB32(v5, vgpr(3)));
        auto* consumer = VAddF32(vgpr(9), vgpr(7), v5);
        entry->appendIR(consumer);
        next->appendIR(VMovB32(vgpr(12), v5));

        createLogicalPeepholePass()->run(kernel, *passCtx, am);

        EXPECT_EQ(entry->size(), 2u);
        EXPECT_EQ(consumer->srcs[1], v5);
    }
}

TEST_F(LogicalPeepholePassTest, MovPropagationCanRemoveProducerKilledBeforeBlockExit) {
    auto v3 = vgpr(3);
    auto v5 = vgpr(5);
    bb->appendIR(VMovB32(v5, v3));
    auto* consumer = VAddF32(vgpr(9), vgpr(7), v5);
    bb->appendIR(consumer);
    bb->appendIR(VMovB32(v5, vgpr(11)));
    auto* next = func.createBasicBlock("next");
    next->appendIR(VMovB32(vgpr(12), v5));
    func.addEdge(bb, next);

    runPass();

    ASSERT_EQ(bb->size(), 2u);
    EXPECT_EQ(&*bb->begin(), consumer);
    EXPECT_EQ(consumer->srcs[1], v3);
}

TEST_F(LogicalPeepholePassTest, MovPropagationKeepsProducerAcrossLogicalBranch) {
    auto v5 = vgpr(5);
    bb->appendIR(VMovB32(v5, vgpr(3)));
    auto* consumer = VAddF32(vgpr(9), vgpr(7), v5);
    bb->appendIR(consumer);
    bb->appendIR(SBranch(StinkyRegister("use")));
    bb->appendIR(VMovB32(v5, vgpr(11)));  // Skipped by the branch.
    bb->appendIR(Label("use"));
    bb->appendIR(VMovB32(vgpr(12), v5));

    runPass();

    EXPECT_EQ(bb->size(), 6u);
    EXPECT_EQ(consumer->srcs[1], v5);
}

TEST_F(LogicalPeepholePassTest, MovPropagationKeepsProducerReadByNativeInstruction) {
    auto v5 = vgpr(5);
    bb->appendIR(VMovB32(v5, vgpr(3)));
    auto* consumer = VAddF32(vgpr(9), vgpr(7), v5);
    bb->appendIR(consumer);
    createVAddInBlock(bb, arch, 12, 8, 5);

    runPass();

    EXPECT_EQ(bb->size(), 3u);
    EXPECT_EQ(consumer->srcs[1], v5);
}

TEST_F(LogicalPeepholePassTest, MovPropagationKeepsProducerWithUnresolvedUse) {
    auto v5 = vgpr(5);
    bb->appendIR(VMovB32(v5, vgpr(3)));
    auto* consumer = VAddF32(vgpr(9), vgpr(7), v5);
    bb->appendIR(consumer);
    auto unresolved = vgpr(0);
    unresolved.setSymbolicName("possibly_v5");
    bb->appendIR(VMovB32(vgpr(12), unresolved));

    runPass();

    EXPECT_EQ(bb->size(), 3u);
    EXPECT_EQ(consumer->srcs[1], v5);
}

TEST_F(LogicalPeepholePassTest, MovPropagationDoesNotTreatHalfWriteAsFullKill) {
    auto v5 = vgpr(5);
    bb->appendIR(VMovB32(v5, vgpr(3)));
    auto* consumer = VAddF16(v5, vgpr(7), v5);
    bb->appendIR(consumer);
    bb->appendIR(VMovB32(vgpr(12), v5));

    runPass();

    EXPECT_EQ(bb->size(), 3u);
    EXPECT_EQ(consumer->srcs[1], v5);
}

TEST_F(LogicalPeepholePassTest, GenericFusionKeepsConsumerWhenHoistClobbersLiveValue) {
    auto v5 = vgpr(5);
    auto v9 = vgpr(9);
    auto* producer = VMulF32(v5, StinkyRegister(2), vgpr(3));
    bb->appendIR(producer);
    bb->appendIR(VMovB32(vgpr(12), v9));
    bb->appendIR(VMulF32(v9, StinkyRegister(3), v5));

    runPass();

    ASSERT_EQ(bb->size(), 3u);
    EXPECT_EQ(producer->dests[0], v5);
}

TEST_F(LogicalPeepholePassTest, SwappedMovPropagationRetargetsGroupAndDetachesExternalLeaf) {
    StinkyAsmModule module{"kernel", {12, 5, 0}, {}};
    auto& function = module.getFunction();
    auto* block = function.getEntryBlock();
    auto v3 = vgpr(3);
    auto v5 = vgpr(5);
    auto v7 = vgpr(7);
    auto mov = makeLogicalInstructionShared(VMovB32(v5, v3));
    auto* consumer = VAddF32(vgpr(9), v5, v7);  // Match requires swapping the inputs.
    block->appendIR(mov.get());
    block->appendIR(consumer);
    module.addGroup("group");
    module.setGroupRange("group", block->begin(), IRList::iterator(consumer));

    createLogicalPeepholePass()->run(function, *passCtx, am);

    ASSERT_EQ(block->size(), 1u);
    EXPECT_EQ(mov->getParent(), nullptr);
    EXPECT_EQ(mov->getOpcode(), logical::VMovB32);
    EXPECT_EQ(consumer->srcs, (std::vector{v7, v3}));
    auto range = module.findGroupRange("group");
    ASSERT_TRUE(range.has_value());
    EXPECT_EQ(range->first.getNodePtr(), consumer);
    EXPECT_EQ(range->second, block->end());
}

TEST_F(LogicalPeepholePassTest, FaithfulFusionKeepsUpdatedValueUsedLater) {
    auto v5 = vgpr(5);
    auto* producer = VMulF32(v5, StinkyRegister(2), vgpr(3));
    bb->appendIR(producer);
    // Matching the swapped operands deletes this block-owned consumer.
    bb->appendIR(VMulF32(v5, v5, StinkyRegister(3)));
    auto* later = VMovB32(vgpr(12), v5);
    bb->appendIR(later);

    createLogicalPeepholePass({"ActivationFaithfulMulMul_F32"})->run(func, *passCtx, am);

    ASSERT_EQ(bb->size(), 2u);
    EXPECT_EQ(&*bb->begin(), producer);
    EXPECT_EQ(producer->dests[0], v5);
    EXPECT_EQ(producer->srcs[0], StinkyRegister(6.0));
    EXPECT_EQ(later->srcs[0], v5);
}

TEST_F(LogicalPeepholePassTest, FaithfulAddFmaFusesNearestProducerAfterOperandSwap) {
    auto v5 = vgpr(5);
    auto one = StinkyRegister(1.0);
    auto* earlier = VFmaF32(v5, vgpr(1), vgpr(2), one);
    auto* nearest = VFmaF32(v5, vgpr(3), vgpr(4), one);
    bb->appendIR(earlier);
    bb->appendIR(nearest);
    bb->appendIR(VAddF32(v5, v5, one));

    createLogicalPeepholePass({"ActivationFaithfulAddFMA_F32"})->run(func, *passCtx, am);

    ASSERT_EQ(bb->size(), 2u);
    auto it = bb->begin();
    ASSERT_EQ(&*it, earlier);
    ASSERT_EQ(&*++it, nearest);
    EXPECT_EQ(earlier->srcs, (std::vector{vgpr(1), vgpr(2), one}));
    EXPECT_EQ(nearest->srcs, (std::vector{vgpr(3), vgpr(4), StinkyRegister(2.0)}));
}

TEST_F(LogicalPeepholePassTest, FaithfulAddFmaRejectsIneligiblePairs) {
    auto v5 = vgpr(5);
    auto one = StinkyRegister(1.0);
    auto two = StinkyRegister(2.0);
    const struct {
        const char* name;
        StinkyRegister dest;
        StinkyRegister addend;
        StinkyRegister fmaAddend;
        bool readBetween = false;
    } cases[] = {{"different destination", vgpr(6), one, one},
                 {"register addend", v5, vgpr(6), one},
                 {"non-unit addend", v5, two, one},
                 {"non-unit producer addend", v5, one, two},
                 {"intervening read", v5, one, one, true}};

    auto pass = createLogicalPeepholePass({"ActivationFaithfulAddFMA_F32"});
    for (const auto& tc : cases) {
        SCOPED_TRACE(tc.name);
        Function kernel{"activation"};
        auto* block = kernel.createBasicBlock("entry");
        auto* fma = VFmaF32(v5, vgpr(1), vgpr(2), tc.fmaAddend);
        block->appendIR(fma);
        if (tc.readBetween) block->appendIR(VMovB32(vgpr(12), v5));
        auto* add = VAddF32(tc.dest, tc.addend, v5);
        block->appendIR(add);

        pass->run(kernel, *passCtx, am);

        ASSERT_EQ(block->size(), tc.readBetween ? 3u : 2u);
        EXPECT_EQ(fma->srcs[2], tc.fmaAddend);
        EXPECT_EQ(add->srcs, (std::vector{tc.addend, v5}));
    }
}

// gfx1250 logical-IR (stage-2): rewriteExpCoeffToHex. Activation.getExpModule emits
// the exp log2e coefficient in two shapes; the pass (convertExpCoeffToHex=true) must
// rewrite each flagged v_exp's coefficient to the type-correct getMagic() hex. These
// cover the half shapes (the previous gap) plus an f32 regression. math.log(math.e, 2)
// = 1.4426950408889634; struct.pack('<e') -> 0x3dc5, struct.pack('<f') -> 0x3fb8aa3b.
namespace {
constexpr double kLog2e = 1.4426950408889634;

// Run ONLY the exp-coeff-to-hex step: a non-existent allowlist entry disables every
// fusion pattern, isolating rewriteExpCoeffToHex (whose chain is fusion-immune anyway:
// the f16 coefficient lives in an s_mov_b32-loaded sgpr, which no pattern touches).
std::unique_ptr<Pass> makeExpHexOnlyPass() {
    return createLogicalPeepholePass({"__disable_all_patterns__"}, /*convertExpCoeffToHex=*/true);
}
}  // namespace

// f16 packed shape: s_mov_b32 sM, log2e ; v_mul_pk_f16 vR, sM, vIn ; v_exp_f16 vR, vR
// -> the s_mov_b32 coefficient becomes the packed f16 hex (0x3dc5 in both lanes).
TEST_F(LogicalPeepholePassTest, HalfExpCoeffPackedToHex) {
    StinkyRegister sMagic = sgpr(0);
    StinkyRegister vIn = vgpr(10);
    StinkyRegister vOut = vgpr(11);

    LogicalInstruction* smov = SMovB32(sMagic, StinkyRegister(kLog2e));
    bb->appendIR(static_cast<IRBase*>(smov));
    bb->appendIR(static_cast<IRBase*>(VMulPKF16(vOut, sMagic, vIn)));
    LogicalInstruction* exp = VExpF16(vOut, vOut);
    exp->hexExpCoeff = true;
    bb->appendIR(static_cast<IRBase*>(exp));

    auto pass = makeExpHexOnlyPass();
    pass->run(func, *passCtx, am);

    ASSERT_FALSE(smov->srcs.empty());
    EXPECT_EQ(smov->srcs[0].dataType, StinkyRegister::Type::LiteralString);
    EXPECT_EQ(smov->srcs[0].getLiteralString(), "0x3dc53dc5")
        << "packed f16 log2e: (0x3dc5 << 16) | 0x3dc5";
}

// f16 scalar shape: s_mov_b32 sM, log2e ; v_mul_f16 vR, sM, vIn ; v_exp_f16 vR, vR
// -> the s_mov_b32 coefficient becomes the scalar f16 hex (0x3dc5).
TEST_F(LogicalPeepholePassTest, HalfExpCoeffScalarToHex) {
    StinkyRegister sMagic = sgpr(0);
    StinkyRegister vIn = vgpr(10);
    StinkyRegister vOut = vgpr(11);

    LogicalInstruction* smov = SMovB32(sMagic, StinkyRegister(kLog2e));
    bb->appendIR(static_cast<IRBase*>(smov));
    bb->appendIR(static_cast<IRBase*>(VMulF16(vOut, sMagic, vIn)));
    LogicalInstruction* exp = VExpF16(vOut, vOut);
    exp->hexExpCoeff = true;
    bb->appendIR(static_cast<IRBase*>(exp));

    auto pass = makeExpHexOnlyPass();
    pass->run(func, *passCtx, am);

    ASSERT_FALSE(smov->srcs.empty());
    EXPECT_EQ(smov->srcs[0].dataType, StinkyRegister::Type::LiteralString);
    EXPECT_EQ(smov->srcs[0].getLiteralString(), "0x3dc5") << "scalar f16 log2e";
}

TEST_F(LogicalPeepholePassTest, HalfExpCoeffMatchesPythonRounding) {
    constexpr struct {
        double value;
        const char* hex;
    } cases[] = {
        // Just above a half-precision midpoint. FP32 rounds onto the tie first,
        // so getMagic() returns 0x3c00, not the direct double-to-half 0x3c01.
        {1.0 + 0x1p-11 + 0x1p-30, "0x3c00"},
        {1.0 + 0x1.8p-10, "0x3c02"},  // exact tie rounds up to the even significand
        {1.0 - 0x1p-12, "0x3c00"},    // carry into the next exponent
        {0x1p-25, "0x0"},             // tie between zero and the smallest subnormal
        {0x1.000002p-25, "0x1"},
        {0x1.ffcp-15, "0x400"},  // midpoint rounds up to the smallest normal
        {-0x1p-26, "0x8000"},    // preserve the sign on underflow
        {65519.0, "0x7bff"},
        {-std::numeric_limits<double>::infinity(), "0xfc00"},
        {std::numeric_limits<double>::quiet_NaN(), "0x7e00"},
    };

    for (const auto& [value, hex] : cases) {
        SCOPED_TRACE(hex);
        Function kernel{"half_exp"};
        auto* block = kernel.createBasicBlock("entry");
        StinkyRegister sMagic = sgpr(0);
        StinkyRegister vIn = vgpr(10);
        StinkyRegister vOut = vgpr(11);
        auto* mov = SMovB32(sMagic, StinkyRegister(value));
        block->appendIR(mov);
        block->appendIR(VMulF16(vOut, sMagic, vIn));
        auto* exp = VExpF16(vOut, vOut);
        exp->hexExpCoeff = true;
        block->appendIR(exp);

        makeExpHexOnlyPass()->run(kernel, *passCtx, am);

        ASSERT_EQ(mov->srcs[0].dataType, StinkyRegister::Type::LiteralString);
        EXPECT_EQ(mov->srcs[0].getLiteralString(), hex);
    }
}

// f32 regression: v_mul_f32 vR, log2e, vIn ; v_exp_f32 vR, vR -> the inline literal
// coefficient becomes the f32 hex (0x3fb8aa3b). Guards the original single-hop path.
TEST_F(LogicalPeepholePassTest, SingleExpCoeffToHex) {
    StinkyRegister vIn = vgpr(10);
    StinkyRegister vOut = vgpr(11);

    LogicalInstruction* mul = VMulF32(vOut, StinkyRegister(kLog2e), vIn);
    bb->appendIR(static_cast<IRBase*>(mul));
    LogicalInstruction* exp = VExpF32(vOut, vOut);
    exp->hexExpCoeff = true;
    bb->appendIR(static_cast<IRBase*>(exp));

    auto pass = makeExpHexOnlyPass();
    pass->run(func, *passCtx, am);

    ASSERT_FALSE(mul->srcs.empty());
    EXPECT_EQ(mul->srcs[0].dataType, StinkyRegister::Type::LiteralString);
    EXPECT_EQ(mul->srcs[0].getLiteralString(), "0x3fb8aa3b") << "f32 log2e bit pattern";
}

// An unflagged v_exp must be left untouched (byte-identical to the lazy route, where
// Python's ConvertCoeffToHex already ran): the coefficient stays a numeric literal.
TEST_F(LogicalPeepholePassTest, UnflaggedExpCoeffUnchanged) {
    StinkyRegister sMagic = sgpr(0);
    StinkyRegister vIn = vgpr(10);
    StinkyRegister vOut = vgpr(11);

    LogicalInstruction* smov = SMovB32(sMagic, StinkyRegister(kLog2e));
    bb->appendIR(static_cast<IRBase*>(smov));
    bb->appendIR(static_cast<IRBase*>(VMulPKF16(vOut, sMagic, vIn)));
    LogicalInstruction* exp = VExpF16(vOut, vOut);
    // hexExpCoeff deliberately left false.
    bb->appendIR(static_cast<IRBase*>(exp));

    auto pass = makeExpHexOnlyPass();
    pass->run(func, *passCtx, am);

    ASSERT_FALSE(smov->srcs.empty());
    EXPECT_EQ(smov->srcs[0].dataType, StinkyRegister::Type::LiteralDouble);
    EXPECT_DOUBLE_EQ(smov->srcs[0].getLiteralDouble(), kLog2e);
}
