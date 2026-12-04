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

#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "AllocationTestUtils.hpp"
#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/VgprMsbEncoding.hpp"
#include "stinkytofu/transforms/asm/ra/AllocatorRegistry.hpp"
#include "stinkytofu/transforms/asm/ra/LegacyColoring.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterAllocationPass.hpp"
#include "stinkytofu/transforms/asm/ssa/LiftAsmRegistersToSSAPass.hpp"
#include "transforms/asm/ra/allocators/GreedyAllocator.hpp"
#include "transforms/asm/ra/allocators/LegacyIdentityAllocator.hpp"

using namespace stinkytofu;
using namespace stinkytofu::test;

namespace {

bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

class RegisterAllocationPassTest : public ::testing::Test {
   protected:
    void SetUp() override {
        func = std::make_unique<Function>("kernel");
        setFunctionArch(*func, kRaTestArch);
    }

    BasicBlock* block(const std::string& label) {
        return func->createBasicBlock(label);
    }

    RegisterAllocationOptions legacyApply() {
        RegisterAllocationOptions options;
        options.allocator = "legacy";
        options.applyToOperands = true;
        options.verify = true;
        return options;
    }

    std::unique_ptr<Function> func;
};

/// Every instruction writes early, so any producer self-overwrite is a finding.
AllocationRules selfOverwriteTable(RuleStatus status) {
    AllocationRule rule;
    rule.name = "SelfOverwrite";
    rule.description = "this instruction must not write a register it reads";
    rule.status = status;
    rule.clobbersEarly = [](const StinkyInstruction&) { return true; };
    return AllocationRules({rule});
}

/// `v<dest> = v_mov_b32 v<src>` -- one source, so it asks for no pairing and
/// can scaffold a fixture without adding to the count under test.
StinkyInstruction* vMov(BasicBlock* bb, int dest, int src) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
    mov->addDestReg(StinkyRegister("v", dest, 1));
    mov->addSrcReg(StinkyRegister("v", src, 1));
    return mov;
}

/// Pairs a destination with its second source, wherever there is one.
///
/// A stand-in for the shipped WMMA rule. What the report has to explain is why
/// a pairing went unmet, and that reasoning does not depend on which rule asked
/// or on an instruction only one chip has.
AllocationRules destReusesSrc1() {
    AllocationRule rule;
    rule.name = "DestReusesSrc1";
    rule.description = "a destination should reuse its second source's register";
    rule.status = RuleStatus::Active;
    rule.satisfiedBy = [](RegKey dest, RegKey source) { return dest == source; };
    rule.addPreferences = [](const StinkyInstruction&, const OperandValues& values,
                             std::vector<Preference>& preferences) {
        const std::span<const SSAValueID> dest = values(0, true);
        const std::span<const SSAValueID> source = values(1, false);
        if (dest.empty() || source.empty()) return;
        preferences.push_back({dest[0], source[0], 0, 1.0});
    };
    return AllocationRules({rule});
}

class RecolouringAllocator : public RegisterAllocator {
   public:
    const char* name() const override {
        return "recolour-merges";
    }
    AllocatorCapabilities capabilities() const override {
        AllocatorCapabilities caps;
        caps.mayRecolourMerges = true;
        return caps;
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        allocated = true;
        return createLegacyColoring(context.function);
    }
    bool allocated = false;
};

class SpillingAllocator : public RegisterAllocator {
   public:
    const char* name() const override {
        return "spill";
    }
    AllocatorCapabilities capabilities() const override {
        AllocatorCapabilities caps;
        caps.maySpill = true;
        return caps;
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        allocated = true;
        return createLegacyColoring(context.function);
    }
    bool allocated = false;
};

}  // namespace

TEST_F(RegisterAllocationPassTest, ApplyWithLegacyLeavesThePhysicalProgramUnchanged) {
    BasicBlock* entry = block("entry");
    createDsReadB128InBlock(entry, kRaTestArch, 4, 0);
    createVAddInBlock(entry, kRaTestArch, 8, 4, 5);
    const std::string before = physicalIR(*func);

    ASSERT_TRUE(liftForAllocation(*func));
    LegacyIdentityAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, legacyApply());

    ASSERT_TRUE(result.hasValue()) << (result.hasValue() ? "" : result.getError());
    EXPECT_EQ(physicalIR(*func), before);
    EXPECT_FALSE(func->hasAttachedSSA());
}

TEST_F(RegisterAllocationPassTest, PassApplyIsAnIdentityTransformThroughThePassManager) {
    BasicBlock* entry = block("entry");
    createDsReadB128InBlock(entry, kRaTestArch, 4, 0);
    createVAddInBlock(entry, kRaTestArch, 8, 4, 5);
    const std::string before = physicalIR(*func);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(func->getGemmTileConfig());
    pm.addPass(createLiftAsmRegistersToSSAPass());
    pm.addPass(createRegisterAllocationPass(legacyApply()));
    pm.run(*func);

    EXPECT_EQ(physicalIR(*func), before);
    EXPECT_FALSE(func->hasAttachedSSA());
}

TEST_F(RegisterAllocationPassTest, ShadowLeavesAttachedSSAAndOperands) {
    BasicBlock* entry = block("entry");
    createVAddInBlock(entry, kRaTestArch, 2, 0, 1);
    const std::string before = physicalIR(*func);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.allocator = "legacy";
    options.applyToOperands = false;
    LegacyIdentityAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(result.hasValue()) << (result.hasValue() ? "" : result.getError());
    EXPECT_TRUE(func->hasAttachedSSA());
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(RegisterAllocationPassTest, RefusesAnAllocatorThatMayRecolourMerges) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    const std::string before = physicalIR(*func);
    ASSERT_TRUE(liftForAllocation(*func));

    RecolouringAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, legacyApply());

    EXPECT_TRUE(result.hasError());
    EXPECT_TRUE(contains(result.getError(), "copy insertion")) << result.getError();
    EXPECT_FALSE(allocator.allocated);
    EXPECT_TRUE(func->hasAttachedSSA());
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(RegisterAllocationPassTest, RefusesAnAllocatorThatMaySpill) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    SpillingAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, legacyApply());

    EXPECT_TRUE(result.hasError());
    EXPECT_TRUE(contains(result.getError(), "spilling")) << result.getError();
    EXPECT_FALSE(allocator.allocated);
}

TEST_F(RegisterAllocationPassTest, RefusesToAllocateAClassTheLiftLeftPhysical) {
    // Colouring a class with no SSA values would assign registers nothing can
    // rewrite, so the mismatch is reported instead of quietly doing nothing.
    BasicBlock* entry = block("entry");
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
    mov->addDestReg(StinkyRegister("v", 0, 1));
    mov->addSrcReg(StinkyRegister("s", 4, 1));

    LiftAsmRegistersToSSAOptions scalarOnly;
    scalarOnly.classes = RegClassSet::only(RegType::S);
    ASSERT_TRUE(liftAsmRegistersToAttachedSSA(*func, scalarOnly).hasValue());

    RegisterAllocationOptions options;  // defaults to VGPRs, which were not lifted
    options.allocator = "greedy";
    GreedyAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(result.hasError());
    EXPECT_TRUE(
        contains(result.getError(), "asked to allocate v but this function was lifted for s"))
        << result.getError();
}

TEST_F(RegisterAllocationPassTest, AllocatesTheClassTheLiftCovered) {
    BasicBlock* entry = block("entry");
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
    mov->addDestReg(StinkyRegister("v", 0, 1));
    mov->addSrcReg(StinkyRegister("s", 4, 1));

    LiftAsmRegistersToSSAOptions scalarOnly;
    scalarOnly.classes = RegClassSet::only(RegType::S);
    ASSERT_TRUE(liftAsmRegistersToAttachedSSA(*func, scalarOnly).hasValue());

    RegisterAllocationOptions options;
    options.allocator = "greedy";
    options.allocate = RegClassSet::only(RegType::S);
    options.applyToOperands = true;
    GreedyAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(result.hasValue()) << (result.hasValue() ? "" : result.getError());
    // The scalar was colourable and the vector operand was never in SSA, so it
    // comes out exactly as written.
    EXPECT_TRUE(contains(physicalIR(*func), "v0 = \"st.v_mov_b32\"(s4)")) << physicalIR(*func);
}

TEST_F(RegisterAllocationPassTest, PassReportsAMissingGraph) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    const std::string before = physicalIR(*func);

    PassContext passCtx;
    passCtx.setRemarksEnabled(true);
    AnalysisManager am;
    registerAllAnalyses(am);

    std::ostringstream captured;
    std::streambuf* previous = std::cerr.rdbuf(captured.rdbuf());
    createRegisterAllocationPass(legacyApply())->run(*func, passCtx, am);
    std::cerr.rdbuf(previous);

    const std::string text = captured.str();
    EXPECT_TRUE(contains(text, "missed: RegisterAllocation")) << text;
    EXPECT_TRUE(contains(text, "no attached SSA")) << text;
    // Reporting is all it does: a function with nothing to colour comes out
    // exactly as it went in.
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(RegisterAllocationPassTest, TheNotRunPassReportsAsTheAllocationPassWould) {
    // For a pipeline that decides while being built not to allocate: the same
    // NotAllocated remark, and nothing else.
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    const std::string before = physicalIR(*func);

    PassContext passCtx;
    passCtx.setRemarksEnabled(true);
    AnalysisManager am;
    registerAllAnalyses(am);

    std::ostringstream captured;
    std::streambuf* previous = std::cerr.rdbuf(captured.rdbuf());
    createRegisterAllocationNotRunPass("register allocation config 'x' does not parse")
        ->run(*func, passCtx, am);
    std::cerr.rdbuf(previous);

    const std::string text = captured.str();
    EXPECT_TRUE(contains(text,
                         "missed: RegisterAllocation: @kernel: register allocation config "
                         "'x' does not parse"))
        << text;
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(RegisterAllocationPassTest, AuditRemarksOnAProducerViolationAndStillColours) {
    // Audit is the pre-flight check that keeps a new rule from silently
    // uncolouring kernels: it reports against the producer's own registers and
    // changes nothing. Here v2 = v_add(v2, v1) already writes what it reads.
    const ScopedArchRules rules(selfOverwriteTable(RuleStatus::Audit));
    createVAddInBlock(block("entry"), kRaTestArch, 2, 2, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    PassContext passCtx;
    passCtx.setRemarksEnabled(true);
    AnalysisManager am;
    registerAllAnalyses(am);

    std::ostringstream captured;
    std::streambuf* previous = std::cerr.rdbuf(captured.rdbuf());
    createRegisterAllocationPass(legacyApply())->run(*func, passCtx, am);
    std::cerr.rdbuf(previous);

    const std::string text = captured.str();
    EXPECT_TRUE(contains(text, "RuleAudit") || contains(text, "SelfOverwrite")) << text;
    EXPECT_TRUE(contains(text, "producer colouring already violates")) << text;
    // Reported, not enforced: the colouring still applied.
    EXPECT_TRUE(contains(text, "AllocatedRegisters") || contains(text, "coloured")) << text;
}

TEST_F(RegisterAllocationPassTest, AuditIsSilentWhenRemarksAreOff) {
    const ScopedArchRules rules(selfOverwriteTable(RuleStatus::Audit));
    createVAddInBlock(block("entry"), kRaTestArch, 2, 2, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    PassContext passCtx;  // remarks disabled
    AnalysisManager am;
    registerAllAnalyses(am);

    std::ostringstream captured;
    std::streambuf* previous = std::cerr.rdbuf(captured.rdbuf());
    createRegisterAllocationPass(legacyApply())->run(*func, passCtx, am);
    std::cerr.rdbuf(previous);

    EXPECT_TRUE(captured.str().empty()) << captured.str();
}

TEST_F(RegisterAllocationPassTest, AnUnknownForcedRuleNameIsAnError) {
    // A misspelling must fail. A test that enables nothing still passes, which
    // is the worst way to discover the name was wrong.
    const ScopedArchRules rules(selfOverwriteTable(RuleStatus::Off));
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.rules.activate.push_back("SelfOverwrit");

    LegacyIdentityAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);
    ASSERT_TRUE(result.hasError());
    EXPECT_TRUE(contains(result.getError(), "no such allocation rule")) << result.getError();
    EXPECT_TRUE(contains(result.getError(), "SelfOverwrit")) << result.getError();
}

TEST_F(RegisterAllocationPassTest, ForcingARuleBothOnAndOffIsAnError) {
    const ScopedArchRules rules(selfOverwriteTable(RuleStatus::Off));
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.rules.activate.push_back("SelfOverwrite");
    options.rules.disable.push_back("SelfOverwrite");

    LegacyIdentityAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);
    ASSERT_TRUE(result.hasError());
    EXPECT_TRUE(contains(result.getError(), "activate and to disable")) << result.getError();
    EXPECT_TRUE(contains(result.getError(), "SelfOverwrite")) << result.getError();
}

TEST_F(RegisterAllocationPassTest, ForcingARuleActiveIgnoresTheArchGate) {
    // The testing hatch: a standalone run has no rocisa capabilities, so a
    // filecheck test has to be able to switch a rule on by name.
    const ScopedArchRules rules(selfOverwriteTable(RuleStatus::Off));
    createVAddInBlock(block("entry"), kRaTestArch, 2, 2, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.rules.activate.push_back("SelfOverwrite");

    // The producer overwrites what it reads, and legacy cannot move anything, so
    // an Active rule has to refuse the colouring.
    LegacyIdentityAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);
    EXPECT_TRUE(result.hasError()) << "an Active rule the input violates must refuse";
}

TEST_F(RegisterAllocationPassTest, NoRulesRestoresThePreFrameworkBehaviour) {
    const ScopedArchRules rules(selfOverwriteTable(RuleStatus::Active));
    createVAddInBlock(block("entry"), kRaTestArch, 2, 2, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.rules.disableAll = true;

    LegacyIdentityAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);
    EXPECT_TRUE(result.hasValue()) << result.getError();
}

// ---------------------------------------------------------------------------
// Why a pairing went unmet
// ---------------------------------------------------------------------------
//
// The legacy allocator hands back the registers as written, so these fixtures
// set the colouring the report has to read rather than hoping an allocator
// produces one. Both shapes leave the pairing unmet; they differ only in
// whether the shared register was there to be had.

TEST_F(RegisterAllocationPassTest, AnUnmetPairingWithRoomReportsAsMissed) {
    // v1 dies at the add and nothing else ever names it, so the destination
    // could have been put there. Nothing was in the way, so the colouring is
    // the only thing left to blame.
    const ScopedArchRules rules(destReusesSrc1());
    BasicBlock* entry = block("entry");
    createVAddInBlock(entry, kRaTestArch, /*dest=*/2, /*src0=*/0, /*src1=*/1);
    vMov(entry, /*dest=*/3, /*src=*/2);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.report = true;
    std::string report;
    LegacyIdentityAllocator allocator;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options, &report).hasValue());

    EXPECT_TRUE(contains(report, "pref[DestReusesSrc1=active 0/1 unmet 0 blocked 1 missed]"))
        << report;
}

TEST_F(RegisterAllocationPassTest, AnUnmetPairingWithNoRoomEitherWayReportsAsBlocked) {
    // Both ends walled in. A live-in on v2 reaches past the point where v1 is
    // born, so v1 cannot move up; and a fresh value takes v1 while the add's v2
    // is still live, so v2 cannot move down.
    const ScopedArchRules rules(destReusesSrc1());
    BasicBlock* entry = block("entry");
    vMov(entry, /*dest=*/4, /*src=*/2);
    createVAddInBlock(entry, kRaTestArch, /*dest=*/2, /*src0=*/0, /*src1=*/1);
    vMov(entry, /*dest=*/1, /*src=*/0);
    vMov(entry, /*dest=*/5, /*src=*/2);
    vMov(entry, /*dest=*/6, /*src=*/1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.report = true;
    std::string report;
    LegacyIdentityAllocator allocator;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options, &report).hasValue());

    EXPECT_TRUE(contains(report, "pref[DestReusesSrc1=active 0/1 unmet 1 blocked 0 missed]"))
        << report;
}

TEST_F(RegisterAllocationPassTest, ASatisfiedPairingAddsNoUnmetBreakdown) {
    // The breakdown explains a loss, so with nothing lost it must stay out of
    // the line. Otherwise every clean report carries two zeroes.
    const ScopedArchRules rules(destReusesSrc1());
    BasicBlock* entry = block("entry");
    createVAddInBlock(entry, kRaTestArch, /*dest=*/1, /*src0=*/0, /*src1=*/1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.report = true;
    std::string report;
    LegacyIdentityAllocator allocator;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options, &report).hasValue());

    EXPECT_TRUE(contains(report, "pref[DestReusesSrc1=active 1/1]")) << report;
}

TEST_F(RegisterAllocationPassTest, PassReportsAnUnknownAllocator) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.allocator = "does-not-exist";
    options.applyToOperands = true;

    PassContext passCtx;
    passCtx.setRemarksEnabled(true);
    AnalysisManager am;
    registerAllAnalyses(am);

    std::ostringstream captured;
    std::streambuf* previous = std::cerr.rdbuf(captured.rdbuf());
    createRegisterAllocationPass(options)->run(*func, passCtx, am);
    std::cerr.rdbuf(previous);

    const std::string text = captured.str();
    EXPECT_TRUE(contains(text, "is not registered")) << text;
    EXPECT_TRUE(func->hasAttachedSSA());
}

TEST_F(RegisterAllocationPassTest, InjectedAllocatorIsUsedInsteadOfTheRegistry) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    const std::string before = physicalIR(*func);

    // The named allocator does not exist, so the run can only succeed by using
    // the injected one. Naming a registered allocator here would leave the test
    // passing even if injection were ignored.
    RegisterAllocationOptions options = legacyApply();
    options.allocator = "does-not-exist";

    PassContext passCtx;
    AnalysisManager am;
    registerAllAnalyses(am);
    createRegisterAllocationPass(options, std::make_unique<LegacyIdentityAllocator>())
        ->run(*func, passCtx, am);

    EXPECT_EQ(physicalIR(*func), before);
    EXPECT_FALSE(func->hasAttachedSSA());
}

TEST_F(RegisterAllocationPassTest, RefusesAnUnknownRegionEndBlock) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.regionEnd = "missing";
    GreedyAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(result.hasError());
    EXPECT_TRUE(contains(result.getError(), "region end block 'missing' was not found"))
        << result.getError();
}

namespace {

RegisterAllocationOptions compactApply() {
    RegisterAllocationOptions options;
    options.allocator = "greedy-compact";
    options.applyToOperands = true;
    return options;
}

}  // namespace

TEST_F(RegisterAllocationPassTest, HoldsARangeWithoutEvictingWhatIsInIt) {
    BasicBlock* entry = block("entry");
    AsmIRBuilder builder(*entry, kRaTestArch);
    // s0 arrives as a live-in, which is what reserve() would reject.
    StinkyInstruction* def = builder.create(getMCIDByUOp(GFX::s_mov_b32, kRaTestArch));
    def->addDestReg(StinkyRegister("s", 40, 1));
    def->addSrcReg(StinkyRegister("s", 0, 1));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = compactApply();
    options.allocate = RegClassSet::only(RegType::S);
    options.pinRegisters = {{RegType::S, 0, 3}};

    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(result.hasValue()) << (result.hasValue() ? "" : result.getError());
    const std::string ir = physicalIR(*func);
    // Neither can pass vacuously: unheld, compaction puts the definition in s0.
    EXPECT_TRUE(contains(ir, "s4 = \"st.s_mov_b32\"")) << ir;
    EXPECT_TRUE(contains(ir, "(s0)")) << ir;
}

TEST_F(RegisterAllocationPassTest, RefusesABackwardsHeldRange) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.pinRegisters = {{RegType::V, 20, 19}};
    GreedyAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(result.hasError());
    EXPECT_TRUE(contains(result.getError(), "asked to hold v20 through v19")) << result.getError();
}

TEST_F(RegisterAllocationPassTest, ShadowReportIncludesRegionPeak) {
    BasicBlock* entry = block("entry");
    BasicBlock* tail = block("tail");
    func->addEdge(entry, tail);
    createVAddInBlock(entry, kRaTestArch, 50, 0, 1);
    createVAddInBlock(tail, kRaTestArch, 60, 50, 2);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.allocator = "greedy-compact";
    options.regionEnd = "entry";
    options.report = true;

    CompactingGreedyAllocator allocator;
    std::string report;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options, &report);

    ASSERT_TRUE(result.hasValue()) << (result.hasValue() ? "" : result.getError());
    EXPECT_TRUE(contains(report, "regionPeak=")) << report;
}

namespace {

/// `v_wmma_scale16 dst, a, b, 0, scaleA, scaleB`. Its two scale fields select
/// no s_set_vgpr_msb slot, so they reach the first bank only.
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

/// A scale operand the producer left at v300, which no bank selector can name,
/// defined in the function so that a policy is free to move it.
StinkyInstruction* outOfReachScaleOperand(Function& func, BasicBlock* entry) {
    AsmIRBuilder builder(*entry, kRaTestArch);
    for (int i = 0; i < 2; ++i) {
        StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
        mov->addDestReg(StinkyRegister("v", 300 + i, 1));
        mov->addSrcReg(StinkyRegister(0));
    }
    return createWmmaScale16(entry, /*dst=*/100, /*a=*/110, /*b=*/120, /*scaleA=*/300,
                             /*scaleB=*/130);
}

}  // namespace

TEST_F(RegisterAllocationPassTest, OnlyAllocateBringsAnOutOfReachScaleOperandBackIntoTheBank) {
    // The case a hold cannot fix, and the reason the Allocate policy exists.
    //
    // Hold keeps whatever register the producer chose, which is only right while
    // the producer chooses reachable ones. Asked to freeze v300, a register no
    // selector can name, it now refuses instead: the ceiling is collected under
    // either policy, so the contradiction is caught rather than emitted. That is
    // as far as holding can get, since it has no other register to offer.
    //
    // Allocate owes the producer nothing. It places the value under the ceiling
    // like any other constrained block, which brings it back into the bank.
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = outOfReachScaleOperand(*func, entry);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::vector<StinkySSAValue*> scale = ssaSourceUnits(*wmma, 3);
    ASSERT_EQ(scale.size(), 2u);
    ASSERT_NE(scale[0], nullptr);
    const SSAValueID outOfReach = scale[0]->valueId();

    RegisterAllocationOptions options;
    options.allocator = "greedy-compact";
    options.allocate = RegClassSet::only(RegType::V);

    GreedyAllocator allocator;
    options.unbankableOperands = RegisterAllocationOptions::UnbankableOperands::Hold;
    Expected<AllocationResult> held = allocateRegisters(*func, allocator, options);
    ASSERT_TRUE(held.hasError()) << "holding an unreachable register cannot be honoured";
    EXPECT_TRUE(contains(held.getError(), "v300")) << held.getError();

    options.unbankableOperands = RegisterAllocationOptions::UnbankableOperands::Allocate;
    Expected<AllocationResult> allocated = allocateRegisters(*func, allocator, options);
    ASSERT_TRUE(allocated.hasValue()) << allocated.getError();
    EXPECT_LT(allocated->assignmentOf(outOfReach).idx, kVgprBankSize) << allocated->toString();
}

TEST_F(RegisterAllocationPassTest, AutoAllocatesAnOutOfReachScaleOperandWhenHoldingItIsRefused) {
    // Hold refuses this kernel, so Auto reaches the colouring through its
    // second attempt, and the report says why it needed one.
    BasicBlock* entry = block("entry");
    StinkyInstruction* wmma = outOfReachScaleOperand(*func, entry);
    ASSERT_TRUE(liftForAllocation(*func));
    const SSAValueID outOfReach = ssaSourceUnits(*wmma, 3)[0]->valueId();

    RegisterAllocationOptions options;
    options.allocate = RegClassSet::only(RegType::V);
    options.report = true;
    ASSERT_EQ(options.unbankableOperands, RegisterAllocationOptions::UnbankableOperands::Auto);
    CompactingGreedyAllocator allocator;
    std::string report;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options, &report);

    ASSERT_TRUE(result.hasValue()) << result.getError();
    EXPECT_LT(result->assignmentOf(outOfReach).idx, kVgprBankSize) << result->toString();
    EXPECT_TRUE(contains(report, "unbankable[auto allocated")) << report;
    EXPECT_TRUE(contains(report, "allocated them because the hold attempt was refused: "))
        << report;
    EXPECT_TRUE(contains(report, "v300")) << report;
}

namespace {

/// A scale operand at v140, which its field can reach, defined in the function
/// so a policy is free to move it. The other scale field reads v130.
void inReachScaleOperand(Function& func, BasicBlock* entry) {
    AsmIRBuilder builder(*entry, kRaTestArch);
    for (int i = 0; i < 2; ++i) {
        StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
        mov->addDestReg(StinkyRegister("v", 140 + i, 1));
        mov->addSrcReg(StinkyRegister(0));
    }
    createWmmaScale16(entry, /*dst=*/100, /*a=*/110, /*b=*/120, /*scaleA=*/140, /*scaleB=*/130);
}

/// Colours only while \p heldRegister is held, as the unbankable operands are
/// under Hold, and refuses otherwise. The shape of the bank-0 conflict: the
/// matrix pins leave Allocate no room under the ceiling, while the producer's
/// own registers for the scale operands still fit.
class ColoursOnlyWhenHeld : public RegisterAllocator {
   public:
    explicit ColoursOnlyWhenHeld(uint32_t heldRegister) : heldRegister_(heldRegister) {}
    const char* name() const override {
        return "colours-only-when-held";
    }
    AllocatorCapabilities capabilities() const override {
        return {};
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        ++attempts;
        if (!context.scope.isPinnedRegister(RegType::V, heldRegister_)) {
            return Expected<AllocationResult>::Error("@" + context.function.getName() +
                                                     ": no room under the ceiling");
        }
        return createLegacyColoring(context.function);
    }
    int attempts = 0;

   private:
    uint32_t heldRegister_;
};

class AlwaysRefuses : public RegisterAllocator {
   public:
    const char* name() const override {
        return "always-refuses";
    }
    AllocatorCapabilities capabilities() const override {
        return {};
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        ++attempts;
        dumpPaths.push_back(context.blockDumpPath);
        return Expected<AllocationResult>::Error("@" + context.function.getName() + ": refused");
    }
    int attempts = 0;
    std::vector<std::string> dumpPaths;
};

std::string runPassCapturingRemarks(Function& func, RegisterAllocationOptions options) {
    PassContext passCtx;
    passCtx.setRemarksEnabled(true);
    AnalysisManager am;
    registerAllAnalyses(am);
    std::ostringstream captured;
    std::streambuf* previous = std::cerr.rdbuf(captured.rdbuf());
    createRegisterAllocationPass(std::move(options))->run(func, passCtx, am);
    std::cerr.rdbuf(previous);
    return captured.str();
}

}  // namespace

TEST_F(RegisterAllocationPassTest, AutoHoldsTheScaleOperandsFirst) {
    // The shape of the bank-0 conflict, which Allocate refuses: Auto holds
    // first, so it colours on its first attempt and says nothing was refused.
    BasicBlock* entry = block("entry");
    inReachScaleOperand(*func, entry);
    const std::string before = physicalIR(*func);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.allocate = RegClassSet::only(RegType::V);
    options.applyToOperands = true;
    options.report = true;
    ColoursOnlyWhenHeld allocator(/*heldRegister=*/140);
    std::string report;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options, &report);

    ASSERT_TRUE(result.hasValue()) << result.getError();
    EXPECT_EQ(allocator.attempts, 1);
    EXPECT_TRUE(contains(report, "unbankable[auto held v130:131 v140:141]")) << report;
    EXPECT_FALSE(contains(report, "was refused")) << report;
    // The identity colouring that won was applied once.
    EXPECT_FALSE(func->hasAttachedSSA());
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(RegisterAllocationPassTest, AnExplicitPolicyIsTheOnlyAttempt) {
    inReachScaleOperand(*func, block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.allocate = RegClassSet::only(RegType::V);
    options.unbankableOperands = RegisterAllocationOptions::UnbankableOperands::Allocate;
    ColoursOnlyWhenHeld allocator(/*heldRegister=*/140);
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(result.hasError());
    EXPECT_EQ(result.getError(), "@kernel: no room under the ceiling");
    EXPECT_EQ(allocator.attempts, 1);
}

TEST_F(RegisterAllocationPassTest, AutoNamesBothRefusalsWhenNeitherColours) {
    inReachScaleOperand(*func, block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.allocate = RegClassSet::only(RegType::V);
    AlwaysRefuses allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(result.hasError());
    EXPECT_EQ(allocator.attempts, 2);
    EXPECT_EQ(result.getError(),
              "@kernel: refused whether the operands that cannot name a bank are held or "
              "allocated\n  hold: refused\n  allocate: refused");
}

TEST_F(RegisterAllocationPassTest, ARefusalInsideAnotherIsIndentedUnderIt) {
    // Each allocator of the chain refuses under both treatments of the
    // unbankable operand, so its refusal has lines of its own, which sit one
    // step under its name.
    AllocatorRegistry::registerAllocator("test-always-refuses",
                                         [] { return std::make_unique<AlwaysRefuses>(); });
    inReachScaleOperand(*func, block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.allocate = RegClassSet::only(RegType::V);
    options.allocator = "test-always-refuses+test-always-refuses";
    const std::string text = runPassCapturingRemarks(*func, options);
    EXPECT_TRUE(contains(text,
                         "every allocator in test-always-refuses+test-always-refuses refused\n"
                         "  always-refuses: refused whether the operands that cannot name a bank "
                         "are held or allocated\n"
                         "    hold: refused\n"
                         "    allocate: refused\n"
                         "  always-refuses: "))
        << text;
}

TEST_F(RegisterAllocationPassTest, EachAttemptWritesItsOwnPlacementTable) {
    inReachScaleOperand(*func, block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.allocate = RegClassSet::only(RegType::V);
    options.blockDumpPrefix = "dump/blocks.";
    AlwaysRefuses allocator;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options).hasError());

    EXPECT_EQ(allocator.dumpPaths,
              (std::vector<std::string>{"dump/blocks.always-refuses.hold.tsv",
                                        "dump/blocks.always-refuses.allocate.tsv"}));
}

TEST_F(RegisterAllocationPassTest, AutoIsOneAttemptWhenNoOperandIsUnbankable) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    AlwaysRefuses allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(result.hasError());
    EXPECT_EQ(allocator.attempts, 1) << "holding nothing is the same attempt again";
    EXPECT_EQ(result.getError(), "@kernel: refused");
}

TEST_F(RegisterAllocationPassTest, AColouringOfTheScalarsAloneIsOneAttempt) {
    // The matrix placements and the unbankable treatments differ only in where
    // VGPRs go, so a run that colours none tries one of each.
    inReachScaleOperand(*func, block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.allocate = RegClassSet::only(RegType::S);
    options.matrix = RegisterAllocationOptions::Matrix::Auto;
    ASSERT_EQ(options.unbankableOperands, RegisterAllocationOptions::UnbankableOperands::Auto);
    AlwaysRefuses allocator;
    const Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(result.hasError());
    EXPECT_EQ(allocator.attempts, 1);
    EXPECT_EQ(result.getError(), "@kernel: refused");
}

TEST_F(RegisterAllocationPassTest, AChainAppliesTheFirstAllocatorThatColours) {
    // Registered for the rest of the run. The conformance suite took its list
    // of allocators before any test ran, so it never sees this one.
    AllocatorRegistry::registerAllocator("test-always-refuses",
                                         [] { return std::make_unique<AlwaysRefuses>(); });
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    const std::string before = physicalIR(*func);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.allocator = "test-always-refuses+legacy";
    const std::string text = runPassCapturingRemarks(*func, options);

    EXPECT_TRUE(contains(text, "with legacy after always-refuses refused")) << text;
    EXPECT_FALSE(contains(text, "NotAllocated")) << text;
    EXPECT_FALSE(func->hasAttachedSSA());
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(RegisterAllocationPassTest, AChainThatEveryAllocatorRefusesNamesEachRefusal) {
    AllocatorRegistry::registerAllocator("test-always-refuses",
                                         [] { return std::make_unique<AlwaysRefuses>(); });
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.allocator = "test-always-refuses+test-always-refuses";
    const std::string text = runPassCapturingRemarks(*func, options);

    EXPECT_TRUE(contains(text,
                         "every allocator in test-always-refuses+test-always-refuses "
                         "refused\n  always-refuses: refused\n  always-refuses: refused"))
        << text;
    EXPECT_TRUE(func->hasAttachedSSA()) << "nothing was applied";
}

namespace {

/// Refuses, and when asked says the first value stopped it, as a greedy run
/// would. Counts the attempts that were asked.
class AdvisesAndRefuses : public RegisterAllocator {
   public:
    const char* name() const override {
        return "advises-and-refuses";
    }
    AllocatorCapabilities capabilities() const override {
        return {};
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        if (context.splitAdvice != nullptr) {
            ++asked;
            context.splitAdvice->regClass = RegType::V;
            context.splitAdvice->width = 1;
            context.splitAdvice->members.emplace_back(1, 0);
        }
        return Expected<AllocationResult>::Error("@" + context.function.getName() + ": refused");
    }
    int asked = 0;
};

/// Runs the pass with \p allocator and the toolchain \p caps, returning what it
/// wrote to stderr.
std::string runCapturingRemarks(Function& func, RegisterAllocationOptions options,
                                std::unique_ptr<RegisterAllocator> allocator,
                                const AsmCapsConfig& caps = {}) {
    PassContext passCtx;
    passCtx.setRemarksEnabled(true);
    passCtx.setAsmCapsConfig(caps);
    AnalysisManager am;
    registerAllAnalyses(am);
    std::ostringstream captured;
    std::streambuf* previous = std::cerr.rdbuf(captured.rdbuf());
    createRegisterAllocationPass(std::move(options), std::move(allocator))->run(func, passCtx, am);
    std::cerr.rdbuf(previous);
    return captured.str();
}

}  // namespace

TEST_F(RegisterAllocationPassTest, SplitReportAdvisesARefusalAndEditsNothing) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    const std::string before = physicalIR(*func);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.split = RegisterAllocationOptions::Split::Report;
    const std::string text =
        runCapturingRemarks(*func, options, std::make_unique<AdvisesAndRefuses>());

    EXPECT_TRUE(contains(text, "missed: RegisterAllocation: @kernel: refused\n")) << text;
    // The advice names no base, so no kind of split can be planned for it.
    EXPECT_TRUE(contains(text, "@kernel: split advice for %1 (1 unit): no split, because")) << text;
    EXPECT_TRUE(contains(text,
                         "@kernel: split advice: merge 0 (0 ready), region 0, local 0 (0 ready), "
                         "use 0, none 1"))
        << text;
    EXPECT_TRUE(func->hasAttachedSSA()) << "nothing was applied";
    func->clearAttachedSSA();
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(RegisterAllocationPassTest, WithoutSplittingNoAllocatorIsAskedWhatStoppedIt) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    auto allocator = std::make_unique<AdvisesAndRefuses>();
    AdvisesAndRefuses* refusing = allocator.get();
    PassContext passCtx;
    passCtx.setRemarksEnabled(true);
    AnalysisManager am;
    registerAllAnalyses(am);
    std::ostringstream captured;
    std::streambuf* previous = std::cerr.rdbuf(captured.rdbuf());
    std::unique_ptr<Pass> pass = createRegisterAllocationPass(legacyApply(), std::move(allocator));
    pass->run(*func, passCtx, am);
    std::cerr.rdbuf(previous);

    EXPECT_EQ(refusing->asked, 0);
    EXPECT_FALSE(contains(captured.str(), "split advice")) << captured.str();
}

TEST_F(RegisterAllocationPassTest, SplitMergesSaysWhyItSplitNothing) {
    // The advice names no base, so no split is ready. Nothing is inserted, the
    // refusal says splitting found nothing to make, and a SplitNotKept remark
    // says why for the one plan.
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    const std::string before = physicalIR(*func);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.split = RegisterAllocationOptions::Split::Merges;
    const std::string text =
        runCapturingRemarks(*func, options, std::make_unique<AdvisesAndRefuses>());

    EXPECT_TRUE(contains(text,
                         "@kernel: refused\n  split: no split the refusals name is built "
                         "and allowed\n"))
        << text;
    EXPECT_TRUE(contains(text,
                         "missed: RegisterAllocation: @kernel: did not split %1 (1 unit): "
                         "no split, because"))
        << text;
    EXPECT_FALSE(contains(text, "split advice")) << text;
    ASSERT_TRUE(func->hasAttachedSSA());
    func->clearAttachedSSA();
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(RegisterAllocationPassTest, SplitMergesInAShadowRunOnlyAdvises) {
    // A shadow run must leave the program alone, so it says what it would
    // split as split=report does.
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.applyToOperands = false;
    options.split = RegisterAllocationOptions::Split::Merges;
    const std::string text =
        runCapturingRemarks(*func, options, std::make_unique<AdvisesAndRefuses>());

    EXPECT_TRUE(contains(text, "@kernel: split advice for %1 (1 unit): no split, because")) << text;
    EXPECT_FALSE(contains(text, "split:")) << text;
    EXPECT_FALSE(contains(text, "did not split")) << text;
}

TEST_F(RegisterAllocationPassTest, AChainThatColoursGivesNoSplitAdvice) {
    AllocatorRegistry::registerAllocator("test-advises-and-refuses",
                                         [] { return std::make_unique<AdvisesAndRefuses>(); });
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.allocator = "test-advises-and-refuses+legacy";
    options.split = RegisterAllocationOptions::Split::Report;
    const std::string text = runPassCapturingRemarks(*func, options);

    EXPECT_TRUE(contains(text, "with legacy after advises-and-refuses refused")) << text;
    EXPECT_FALSE(contains(text, "split advice")) << text;
}

namespace {

/// Refuses whenever VGPRs are in scope, as a crowded vector file would, and
/// says so when asked; colours what is left with the compacting greedy.
class RefusesVectors : public RegisterAllocator {
   public:
    const char* name() const override {
        return "refuses-vectors";
    }
    AllocatorCapabilities capabilities() const override {
        return compacting_.capabilities();
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        if (!context.scope.classes().contains(RegType::V)) return compacting_.allocate(context);
        if (context.splitAdvice != nullptr) {
            context.splitAdvice->regClass = RegType::V;
            context.splitAdvice->width = 1;
            context.splitAdvice->members.emplace_back(1, 0);
        }
        return Expected<AllocationResult>::Error("@" + context.function.getName() +
                                                 ": no v register is free");
    }

   private:
    CompactingGreedyAllocator compacting_;
};

/// v4, v5 and v6, each read into a scalar made high in the file.
void buildVectorsReadIntoHighScalars(BasicBlock* entry) {
    AsmIRBuilder builder(*entry, kRaTestArch);
    for (const int vgpr : {4, 5, 6}) {
        StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
        mov->addDestReg(StinkyRegister("v", vgpr, 1));
        mov->addSrcReg(StinkyRegister(0));
    }
    for (const int vgpr : {4, 5, 6}) {
        StinkyInstruction* read =
            builder.create(getMCIDByUOp(GFX::v_readfirstlane_b32, kRaTestArch));
        read->addDestReg(StinkyRegister("s", 36 + vgpr, 1));
        read->addSrcReg(StinkyRegister("v", vgpr, 1));
    }
}

RegisterAllocationOptions bothClassesApplied() {
    RegisterAllocationOptions options;
    options.allocate = RegClassSet::all();
    options.applyToOperands = true;
    return options;
}

}  // namespace

TEST_F(RegisterAllocationPassTest, ClassesAutoColoursTheScalarsAloneWhenBothClassesAreRefused) {
    // Colouring both classes is refused. classes=auto still colours the
    // scalars, which compaction moves down, and leaves every vector where the
    // producer put it.
    buildVectorsReadIntoHighScalars(block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = bothClassesApplied();
    options.scalarsAlone = true;
    const std::string text =
        runCapturingRemarks(*func, options, std::make_unique<RefusesVectors>());

    EXPECT_TRUE(contains(text, "missed: RegisterAllocation: @kernel: no v register is free\n"))
        << text;
    EXPECT_TRUE(contains(text,
                         "with refuses-vectors, SGPRs alone, since colouring both classes was "
                         "refused"))
        << text;
    EXPECT_FALSE(func->hasAttachedSSA()) << "the scalar colouring was applied";
    const std::string ir = physicalIR(*func);
    for (const int vgpr : {4, 5, 6}) {
        const std::string kept = "v" + std::to_string(vgpr) + " = \"st.v_mov_b32\"(0)";
        EXPECT_TRUE(contains(ir, kept)) << kept << "\n" << ir;
        EXPECT_TRUE(contains(ir, "\"st.v_readfirstlane_b32\"(v" + std::to_string(vgpr) + ")"))
            << ir;
    }
    EXPECT_FALSE(contains(ir, "s40")) << ir;
}

TEST_F(RegisterAllocationPassTest, AShadowColouringOfTheScalarsAloneGivesBackTheLiftItWasHanded) {
    // The shadow run lifts the SGPRs alone to colour them, applies nothing, and
    // lifts the function again as it came: both classes, unverified here.
    buildVectorsReadIntoHighScalars(block("entry"));
    LiftAsmRegistersToSSAOptions unverified;
    unverified.verify = false;
    ASSERT_TRUE(liftAsmRegistersToAttachedSSA(*func, unverified).hasValue());

    RegisterAllocationOptions options = bothClassesApplied();
    options.applyToOperands = false;
    options.scalarsAlone = true;
    RefusesVectors allocator;
    const Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);
    ASSERT_TRUE(result.hasValue()) << result.getError();
    ASSERT_TRUE(func->hasAttachedSSA());
    EXPECT_TRUE(func->ssaArena().liftedClasses().contains(RegType::V));
    EXPECT_TRUE(func->ssaArena().liftedClasses().contains(RegType::S));
    EXPECT_FALSE(func->ssaArena().liftSettings().verify);
}

TEST_F(RegisterAllocationPassTest, ScalarsRefusedAloneTooGiveBackTheLiftItWasHanded) {
    // Both colourings are refused, so both refusals are named, and the
    // function is lifted again as it came, both classes and unverified, rather
    // than left with the SGPR-only lift the fallback made.
    buildVectorsReadIntoHighScalars(block("entry"));
    LiftAsmRegistersToSSAOptions unverified;
    unverified.verify = false;
    ASSERT_TRUE(liftAsmRegistersToAttachedSSA(*func, unverified).hasValue());

    RegisterAllocationOptions options = bothClassesApplied();
    options.scalarsAlone = true;
    AlwaysRefuses allocator;
    const Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);
    ASSERT_TRUE(result.hasError());
    EXPECT_EQ(result.getError(), "@kernel: refused\n  SGPRs alone: refused");
    EXPECT_EQ(allocator.attempts, 2);
    ASSERT_TRUE(func->hasAttachedSSA());
    EXPECT_TRUE(func->ssaArena().liftedClasses().contains(RegType::V));
    EXPECT_TRUE(func->ssaArena().liftedClasses().contains(RegType::S));
    EXPECT_FALSE(func->ssaArena().liftSettings().verify);
}

TEST_F(RegisterAllocationPassTest, ARequestRefusedBeforeAnyColouringGivesNoSplitAdvice) {
    // An unknown region end is refused before any allocator runs, so no
    // refusal planned a split and the pass says nothing about splitting.
    buildVectorsReadIntoHighScalars(block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = bothClassesApplied();
    options.split = RegisterAllocationOptions::Split::All;
    options.regionEnd = "nowhere";
    const std::string text =
        runCapturingRemarks(*func, options, std::make_unique<CompactingGreedyAllocator>());
    EXPECT_TRUE(contains(text, "region end block 'nowhere' was not found")) << text;
    EXPECT_FALSE(contains(text, "split advice")) << text;
}

TEST_F(RegisterAllocationPassTest, WithoutClassesAutoAVectorRefusalLeavesTheScalarsAsWritten) {
    buildVectorsReadIntoHighScalars(block("entry"));
    const std::string before = physicalIR(*func);
    ASSERT_TRUE(liftForAllocation(*func));

    const std::string text =
        runCapturingRemarks(*func, bothClassesApplied(), std::make_unique<RefusesVectors>());

    EXPECT_TRUE(contains(text, "missed: RegisterAllocation: @kernel: no v register is free\n"))
        << text;
    EXPECT_FALSE(contains(text, "SGPRs alone")) << text;
    ASSERT_TRUE(func->hasAttachedSSA()) << "nothing was applied";
    func->clearAttachedSSA();
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(RegisterAllocationPassTest, ClassesAutoSaysWhatSplittingMadeOfTheRefusalFirst) {
    // Under split=merges the refusal of both classes is planned for first. No
    // split reaches it, so the scalars are coloured alone, and the remarks say
    // what was not split, as a refusal's would.
    buildVectorsReadIntoHighScalars(block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = bothClassesApplied();
    options.scalarsAlone = true;
    options.split = RegisterAllocationOptions::Split::Merges;
    const std::string text =
        runCapturingRemarks(*func, options, std::make_unique<RefusesVectors>());

    EXPECT_TRUE(contains(text, "\n  split: no split the refusals name is built and allowed"))
        << text;
    EXPECT_TRUE(contains(text, "missed: RegisterAllocation: @kernel: did not split")) << text;
    EXPECT_TRUE(contains(text, ", SGPRs alone, since colouring both classes was refused")) << text;
    EXPECT_FALSE(contains(text, "round(s) of splitting")) << text;
    EXPECT_FALSE(func->hasAttachedSSA());
}

TEST_F(RegisterAllocationPassTest, ClassesAutoColoursTheScalarsAlonePastAVectorOutOfReach) {
    // For the fallback the scalars are lifted alone, as classes=s lifts them,
    // so a vector the producer put out of reach cannot refuse their colouring.
    BasicBlock* entry = block("entry");
    outOfReachScaleOperand(*func, entry);
    buildVectorsReadIntoHighScalars(entry);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = bothClassesApplied();
    options.scalarsAlone = true;
    const std::string text =
        runCapturingRemarks(*func, options, std::make_unique<RefusesVectors>());

    EXPECT_TRUE(contains(text, "SGPRs alone, since colouring both classes was refused")) << text;
    EXPECT_FALSE(func->hasAttachedSSA()) << "the scalar colouring was applied";
    const std::string ir = physicalIR(*func);
    EXPECT_TRUE(contains(ir, "v300")) << ir;
    EXPECT_FALSE(contains(ir, "s40")) << ir;
}

TEST_F(RegisterAllocationPassTest, ARequestNoAllocatorCanColourIsRefusedBeforeAnySplitOrFallback) {
    // Nothing was lifted, so no allocator can colour the function. No split
    // round lifts it to try, and classes=auto does not colour its SGPRs.
    buildVectorsReadIntoHighScalars(block("entry"));
    RegisterAllocationOptions options = bothClassesApplied();
    options.scalarsAlone = true;
    options.split = RegisterAllocationOptions::Split::Merges;
    RefusesVectors allocator;
    const Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(result.hasError());
    EXPECT_EQ(result.getError(), "@kernel: no attached SSA; nothing to colour");
    EXPECT_FALSE(func->hasAttachedSSA());
}

TEST_F(RegisterAllocationPassTest, TheReportPredictsVgprMsbSwitchesOnlyWhereBanksAreSelected) {
    // In a loop, src1 in bank 2 and then in bank 3: the first instruction sets
    // the word and the second changes it. The legacy colouring is the
    // producer's, so both sides read 2. A target without a VGPR MSB mode has
    // nothing to count, and its report stays as it was.
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(loop, loop);
    func->addEdge(loop, exit);
    createWmmaScale16(loop, /*dst=*/0, /*a=*/256, /*b=*/512, /*scaleA=*/10, /*scaleB=*/12);
    createWmmaScale16(loop, /*dst=*/16, /*a=*/264, /*b=*/768, /*scaleA=*/10, /*scaleB=*/12);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.applyToOperands = false;
    options.report = true;
    LegacyIdentityAllocator allocator;

    std::string withoutMode;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options, &withoutMode).hasValue());
    EXPECT_FALSE(contains(withoutMode, "msb[")) << withoutMode;

    options.caps.vgprMsbMode = VgprMsbMode::Msb16;
    std::string withMode;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options, &withMode).hasValue());
    EXPECT_TRUE(contains(withMode, " msb[loop=2->2]")) << withMode;
}

TEST_F(RegisterAllocationPassTest, TheReportBreaksEachLoopsPeakDownByKind) {
    // A and B take 16 units, the scales 4, and the accumulator 8 where it is
    // written. The producer's colouring reaches v519, which runs one wave; the
    // peak fits the next step, so what stands between the kernel and a second
    // wave is the colouring, and compaction takes it to the wave limit.
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(loop, loop);
    func->addEdge(loop, exit);
    createWmmaScale16(loop, /*dst=*/0, /*a=*/256, /*b=*/512, /*scaleA=*/10, /*scaleB=*/12);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.applyToOperands = false;
    options.report = true;
    LegacyIdentityAllocator legacy;
    std::string asWritten;
    ASSERT_TRUE(allocateRegisters(*func, legacy, options, &asWritten).hasValue());
    EXPECT_TRUE(contains(asWritten,
                         "\n  pressure[loop]: peak 28 (acc 8, frag 16, scale 4, passengers 0, "
                         "invariant 0, local 0), 1 wave, 2 waves at 512 VGPRs: fits"))
        << asWritten;

    // Without gfx1250's table, whose matrix pins would keep the producer's v519.
    ScopedArchRules noRules{AllocationRules{}};
    options.allocator = "greedy-compact";
    CompactingGreedyAllocator compact;
    std::string compacted;
    ASSERT_TRUE(allocateRegisters(*func, compact, options, &compacted).hasValue());
    EXPECT_TRUE(contains(compacted, "\n  pressure[loop]: peak 28 (") &&
                contains(compacted, "), 10 waves, at the wave limit"))
        << compacted;
}

TEST_F(RegisterAllocationPassTest, TheReportSaysHowFarALoopsPeakIsFromTheNextWave) {
    // The loop reads 520 values defined before it, so no colouring runs two
    // waves: they would need the peak at 512 or less.
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(loop, loop);
    func->addEdge(loop, exit);
    for (int i = 0; i < 520; ++i) vMov(loop, /*dest=*/520, /*src=*/i);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.applyToOperands = false;
    options.report = true;
    LegacyIdentityAllocator allocator;
    std::string report;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options, &report).hasValue());
    EXPECT_TRUE(contains(report,
                         "\n  pressure[loop]: peak 521 (acc 0, frag 0, scale 0, passengers 0, "
                         "invariant 520, local 1), 1 wave, 2 waves at 512 VGPRs: 9 over"))
        << report;
}

TEST_F(RegisterAllocationPassTest, TheReportSaysWhenAPeakOutsideTheLoopBlocksTheNextWave) {
    // The loop needs little, but after it 520 values are live at once, so the
    // second wave is out of reach although the loop alone would allow it.
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(loop, loop);
    func->addEdge(loop, exit);
    vMov(loop, /*dest=*/600, /*src=*/601);
    for (int i = 0; i < 520; ++i) vMov(exit, /*dest=*/i, /*src=*/700);
    for (int i = 0; i < 520; ++i) vMov(exit, /*dest=*/800, /*src=*/i);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.applyToOperands = false;
    options.report = true;
    LegacyIdentityAllocator allocator;
    std::string report;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options, &report).hasValue());
    EXPECT_TRUE(contains(report, "\n  pressure[loop]: peak 3 (") &&
                contains(report,
                         "), 1 wave, 2 waves at 512 VGPRs: fits here, but the kernel "
                         "peaks at 520 elsewhere"))
        << report;
}

TEST_F(RegisterAllocationPassTest, AHeaderWithTwoLatchesHasOneLineInTheReport) {
    // detectLoops finds a loop per back edge, so ^loop heads two. The report
    // names loops by header: one pressure line, over both bodies, and one msb
    // entry.
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* left = block("left");
    BasicBlock* right = block("right");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(loop, left);
    func->addEdge(loop, right);
    func->addEdge(left, loop);
    func->addEdge(right, loop);
    func->addEdge(loop, exit);
    createWmmaScale16(left, /*dst=*/0, /*a=*/256, /*b=*/512, /*scaleA=*/10, /*scaleB=*/12);
    createWmmaScale16(right, /*dst=*/16, /*a=*/264, /*b=*/768, /*scaleA=*/10, /*scaleB=*/12);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.applyToOperands = false;
    options.report = true;
    options.caps.vgprMsbMode = VgprMsbMode::Msb16;
    LegacyIdentityAllocator allocator;
    std::string report;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options, &report).hasValue());
    size_t lines = 0;
    for (size_t at = report.find("pressure[loop]"); at != std::string::npos;
         at = report.find("pressure[loop]", at + 1))
        ++lines;
    EXPECT_EQ(lines, 1u) << report;
    const size_t msb = report.find(" msb[");
    ASSERT_NE(msb, std::string::npos) << report;
    const std::string entries = report.substr(msb, report.find(']', msb) - msb);
    EXPECT_EQ(entries, " msb[loop=2->2") << report;
}

TEST_F(RegisterAllocationPassTest, TheReportHasNoPressureLineWithoutALoop) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.applyToOperands = false;
    options.report = true;
    LegacyIdentityAllocator allocator;
    std::string report;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options, &report).hasValue());
    EXPECT_FALSE(contains(report, "pressure[")) << report;
}

// ---------------------------------------------------------------------------
// Placing matrix operands: matrix=
// ---------------------------------------------------------------------------

namespace {

using Matrix = RegisterAllocationOptions::Matrix;

/// One rule per matrix role, each doing nothing, so a test sees which rules a
/// placement chose without their effects in the way. Shipped as gfx1250 ships
/// its own: the pin Active, the other two Off.
AllocationRules matrixRoleTable() {
    AllocationRule pin;
    pin.name = "TestPin";
    pin.description = "matrix operands keep the producer's registers";
    pin.status = RuleStatus::Active;
    pin.role = MatrixRole::Pin;
    pin.pinToProducer = [](const StinkyInstruction&, const OperandValues&,
                           std::vector<SSAValueID>&) {};
    AllocationRule shape;
    shape.name = "TestShape";
    shape.description = "matrix operands keep the producer's grouping";
    shape.role = MatrixRole::Shape;
    shape.addRelations = [](const Function&, std::vector<TupleRun>&, std::vector<AffinitySet>&) {};
    AllocationRule pinAccumulator;
    pinAccumulator.name = "TestPinAccumulator";
    pinAccumulator.description = "accumulators keep the producer's registers";
    pinAccumulator.role = MatrixRole::PinAccumulator;
    pinAccumulator.pinToProducer = [](const StinkyInstruction&, const OperandValues&,
                                      std::vector<SSAValueID>&) {};
    return AllocationRules({pin, shape, pinAccumulator});
}

/// Refuses whenever a Shape-role rule is Active and colours as the producer did
/// otherwise: a kernel the pin colours and shape mode does not.
class RefusesShapePlacement : public RegisterAllocator {
   public:
    const char* name() const override {
        return "refuses-shape";
    }
    AllocatorCapabilities capabilities() const override {
        return {};
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        ++attempts;
        for (const AllocationRule& rule : context.rules.all()) {
            if (rule.role == MatrixRole::Shape && rule.status == RuleStatus::Active) {
                return Expected<AllocationResult>::Error("@" + context.function.getName() +
                                                         ": no room for the tiles");
            }
        }
        return createLegacyColoring(context.function);
    }
    int attempts = 0;
};

}  // namespace

TEST_F(RegisterAllocationPassTest, AutoPinsTheMatrixOperandsWhenPlacingThemByShapeIsRefused) {
    const ScopedArchRules rules(matrixRoleTable());
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    const std::string before = physicalIR(*func);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.report = true;
    options.matrix = Matrix::Auto;
    RefusesShapePlacement allocator;
    std::string report;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options, &report);

    ASSERT_TRUE(result.hasValue()) << result.getError();
    EXPECT_EQ(allocator.attempts, 2);
    EXPECT_TRUE(contains(report, " matrix[auto pin]")) << report;
    EXPECT_TRUE(
        contains(report, "rule[TestPin=active] rule[TestShape=off] rule[TestPinAccumulator=off]"))
        << report;
    EXPECT_TRUE(contains(report,
                         "\n  pinned the matrix operands because placing them by shape was "
                         "refused: no room for the tiles"))
        << report;
    // The refused attempt changed nothing; the pin's colouring was applied once.
    EXPECT_FALSE(func->hasAttachedSSA());
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(RegisterAllocationPassTest, AutoKeepsTheShapeColouringWhenItColours) {
    const ScopedArchRules rules(matrixRoleTable());
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.report = true;
    options.matrix = Matrix::Auto;
    LegacyIdentityAllocator allocator;
    std::string report;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options, &report).hasValue());

    EXPECT_TRUE(contains(report, " matrix[auto shape]")) << report;
    EXPECT_TRUE(
        contains(report, "rule[TestPin=off] rule[TestShape=active] rule[TestPinAccumulator=off]"))
        << report;
    EXPECT_FALSE(contains(report, "because placing them by shape was refused")) << report;
}

TEST_F(RegisterAllocationPassTest, EachMatrixPlacementSetsTheRulesItChoosesByRole) {
    const ScopedArchRules rules(matrixRoleTable());
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    const struct {
        Matrix placement;
        const char* field;
        const char* statuses;
    } cases[] = {
        {Matrix::Pin, "", "rule[TestPin=active] rule[TestShape=off] rule[TestPinAccumulator=off]"},
        {Matrix::Shape, " matrix[shape]",
         "rule[TestPin=off] rule[TestShape=active] rule[TestPinAccumulator=off]"},
        {Matrix::Accumulators, " matrix[accumulators]",
         "rule[TestPin=off] rule[TestShape=active] rule[TestPinAccumulator=active]"},
    };
    for (const auto& c : cases) {
        RegisterAllocationOptions options = legacyApply();
        options.applyToOperands = false;
        options.report = true;
        options.matrix = c.placement;
        LegacyIdentityAllocator allocator;
        std::string report;
        ASSERT_TRUE(allocateRegisters(*func, allocator, options, &report).hasValue());
        EXPECT_TRUE(contains(report, c.statuses)) << report;
        if (c.placement == Matrix::Pin)
            EXPECT_FALSE(contains(report, "matrix[")) << "the default stays silent: " << report;
        else
            EXPECT_TRUE(contains(report, c.field)) << report;
    }
}

TEST_F(RegisterAllocationPassTest, AutoNamesBothRefusalsWhenNoPlacementColours) {
    const ScopedArchRules rules(matrixRoleTable());
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.matrix = Matrix::Auto;
    AlwaysRefuses allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(result.hasError());
    EXPECT_EQ(allocator.attempts, 2);
    EXPECT_EQ(result.getError(),
              "@kernel: refused whether the matrix operands are placed by shape or pinned\n"
              "  shape: refused\n  pin: refused");
}

TEST_F(RegisterAllocationPassTest, AMatrixPlacementCannotAlsoNameAMatrixRule) {
    // Whichever won, one of the two requests would go silently undone.
    const ScopedArchRules rules(matrixRoleTable());
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.matrix = Matrix::Shape;
    options.rules.activate.push_back("TestShape");
    LegacyIdentityAllocator allocator;
    Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);
    ASSERT_TRUE(result.hasError());
    EXPECT_EQ(result.getError(),
              "@kernel: matrix=shape sets the matrix rules itself, so rules= and noRule= cannot "
              "name TestShape");

    // Naming them with the pin is the spelling from before matrix=, and stands.
    options.matrix = Matrix::Pin;
    options.rules.disable.push_back("TestPin");
    EXPECT_TRUE(allocateRegisters(*func, allocator, options).hasValue());
}

TEST_F(RegisterAllocationPassTest, ColouringTheSgprsAloneReportsNoMatrixPlacement) {
    // Only VGPRs are matrix operands, so under matrix=auto a run that colours
    // the SGPRs alone places none and says nothing of a placement.
    const ScopedArchRules rules(matrixRoleTable());
    AsmIRBuilder builder(*block("entry"), kRaTestArch);
    StinkyInstruction* def = builder.create(getMCIDByUOp(GFX::s_mov_b32, kRaTestArch));
    def->addDestReg(StinkyRegister("s", 40, 1));
    def->addSrcReg(StinkyRegister(0));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = compactApply();
    options.allocate = RegClassSet::only(RegType::S);
    options.matrix = Matrix::Auto;
    options.report = true;
    CompactingGreedyAllocator allocator;
    std::string report;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options, &report).hasValue());
    EXPECT_TRUE(contains(report, " s[")) << report;
    EXPECT_FALSE(contains(report, "matrix[")) << report;
}

TEST_F(RegisterAllocationPassTest, WithoutAShapeRuleShapeIsRefusedAndAutoIsThePin) {
    const ScopedArchRules rules(selfOverwriteTable(RuleStatus::Off));
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    LegacyIdentityAllocator allocator;
    for (const Matrix placement : {Matrix::Shape, Matrix::Accumulators}) {
        options.matrix = placement;
        Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);
        ASSERT_TRUE(result.hasError());
        EXPECT_TRUE(contains(result.getError(), "needs a rule that keeps the producer's grouping"))
            << result.getError();
        EXPECT_TRUE(contains(result.getError(), "this architecture has none")) << result.getError();
    }

    options.matrix = Matrix::Auto;
    AlwaysRefuses refuses;
    Expected<AllocationResult> refused = allocateRegisters(*func, refuses, options);
    ASSERT_TRUE(refused.hasError());
    EXPECT_EQ(refuses.attempts, 1) << "nothing to place by shape, so the pin is the one attempt";
    EXPECT_EQ(refused.getError(), "@kernel: refused");

    options.applyToOperands = false;
    options.report = true;
    std::string report;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options, &report).hasValue());
    EXPECT_TRUE(contains(report, " matrix[auto pin]")) << report;
    EXPECT_FALSE(contains(report, "was refused")) << report;
}

TEST_F(RegisterAllocationPassTest, AShapePlacementUnderNoRulesBlamesNoRules) {
    // This table has a shape rule, so a refusal blaming the architecture would
    // send the reader looking for a rule that is there.
    const ScopedArchRules rules(matrixRoleTable());
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = legacyApply();
    options.rules.disableAll = true;
    LegacyIdentityAllocator allocator;
    const struct {
        Matrix placement;
        const char* spelling;
    } cases[] = {{Matrix::Shape, "shape"}, {Matrix::Accumulators, "accumulators"}};
    for (const auto& c : cases) {
        options.matrix = c.placement;
        Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);
        ASSERT_TRUE(result.hasError());
        EXPECT_EQ(result.getError(),
                  std::string("@kernel: matrix=") + c.spelling +
                      " needs a rule that keeps the producer's grouping of matrix operands, and "
                      "noRules removes every rule");
    }
}

TEST_F(RegisterAllocationPassTest, MatrixShapeColoursAsNamingTheGfx1250RulesDoes) {
    // On gfx1250, matrix=shape is a spelling of
    // noRule=ProducerPinMatrix,rules=ProducerShapeMatrix, not a new colouring.
    AllocationRulesRegistry::registerAll();
    ASSERT_TRUE(AllocationRulesRegistry::forArch(raTestTriple(), AsmCapsConfig{})
                    .hasRole(MatrixRole::Shape));
    inReachScaleOperand(*func, block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.allocate = RegClassSet::only(RegType::V);
    CompactingGreedyAllocator allocator;
    Expected<AllocationResult> pinned = allocateRegisters(*func, allocator, options);
    options.matrix = Matrix::Shape;
    Expected<AllocationResult> byShape = allocateRegisters(*func, allocator, options);
    options.matrix = Matrix::Pin;
    options.rules.activate = {"ProducerShapeMatrix"};
    options.rules.disable = {"ProducerPinMatrix"};
    Expected<AllocationResult> byName = allocateRegisters(*func, allocator, options);

    ASSERT_TRUE(pinned.hasValue()) << pinned.getError();
    ASSERT_TRUE(byShape.hasValue()) << byShape.getError();
    ASSERT_TRUE(byName.hasValue()) << byName.getError();
    EXPECT_EQ(byShape->toString(), byName->toString());
    // If the pin ever colours this the same way, the test has stopped telling
    // the placements apart.
    EXPECT_NE(byShape->toString(), pinned->toString());
}

namespace {

using Quadrant = RegisterAllocationOptions::Quadrant;

/// Colours as the producer did under one bank choice only, read from the
/// context as the greedy reads it, and records the choice of every attempt.
/// It plans banks unless told it does not.
class ColoursUnderOneBank : public RegisterAllocator {
   public:
    explicit ColoursUnderOneBank(std::optional<Quadrant> colours, bool plans = true)
        : colours_(colours), plans_(plans) {}
    const char* name() const override {
        return "colours-under-one-bank";
    }
    AllocatorCapabilities capabilities() const override {
        return {.plansBanks = plans_};
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        const Quadrant bank = context.bankCost != nullptr      ? Quadrant::Plan
                              : context.preferProducerQuadrant ? Quadrant::Prefer
                                                               : Quadrant::Any;
        tried.push_back(bank);
        if (colours_ != bank) {
            return Expected<AllocationResult>::Error("@" + context.function.getName() +
                                                     ": no room in the banks");
        }
        return createLegacyColoring(context.function);
    }
    std::vector<Quadrant> tried;

   private:
    std::optional<Quadrant> colours_;
    bool plans_ = true;
};

AsmCapsConfig withVgprBanks() {
    AsmCapsConfig caps;
    caps.vgprMsbMode = VgprMsbMode::Msb16;
    return caps;
}

}  // namespace

TEST_F(RegisterAllocationPassTest, QuadrantAutoTriesPreferAndThenPlanOnlyAfterAnyIsRefused) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.quadrant = Quadrant::Auto;
    options.caps = withVgprBanks();

    ColoursUnderOneBank planned(Quadrant::Plan);
    ASSERT_TRUE(allocateRegisters(*func, planned, options).hasValue());
    EXPECT_EQ(planned.tried,
              (std::vector<Quadrant>{Quadrant::Any, Quadrant::Prefer, Quadrant::Plan}));
}

TEST_F(RegisterAllocationPassTest, QuadrantAutoTriesNoPlanWithoutAnAllocatorThatPlans) {
    // Given a plan, an allocator that plans no bank would colour as it did
    // under quadrant=any, so the plan is not tried.
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.quadrant = Quadrant::Auto;
    options.caps = withVgprBanks();

    ColoursUnderOneBank unplanned(std::nullopt, /*plans=*/false);
    Expected<AllocationResult> result = allocateRegisters(*func, unplanned, options);
    ASSERT_TRUE(result.hasError());
    EXPECT_EQ(unplanned.tried, (std::vector<Quadrant>{Quadrant::Any, Quadrant::Prefer}));
    EXPECT_EQ(result.getError(),
              "@kernel: refused under every bank choice quadrant=auto tries\n"
              "  quadrant=any: no room in the banks\n"
              "  quadrant=prefer: no room in the banks");
}

TEST_F(RegisterAllocationPassTest, QuadrantAutoIsAnyWhenAnyColours) {
    // What colours today is coloured the same way.
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.quadrant = Quadrant::Auto;
    options.caps = withVgprBanks();

    ColoursUnderOneBank lowest(Quadrant::Any);
    ASSERT_TRUE(allocateRegisters(*func, lowest, options).hasValue());
    EXPECT_EQ(lowest.tried, (std::vector<Quadrant>{Quadrant::Any}));
}

TEST_F(RegisterAllocationPassTest, QuadrantAutoIsAnyAloneWhereNoBankIsSelected) {
    // Without s_set_vgpr_msb the other choices colour as Any does, so they are
    // not tried, and the refusal is Any's as it is.
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.quadrant = Quadrant::Auto;

    ColoursUnderOneBank preferred(Quadrant::Prefer);
    Expected<AllocationResult> result = allocateRegisters(*func, preferred, options);
    ASSERT_TRUE(result.hasError());
    EXPECT_EQ(result.getError(), "@kernel: no room in the banks");
    EXPECT_EQ(preferred.tried, (std::vector<Quadrant>{Quadrant::Any}));
}

TEST_F(RegisterAllocationPassTest, QuadrantAutoNamesTheRefusalOfEachBankChoice) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.quadrant = Quadrant::Auto;
    options.caps = withVgprBanks();

    ColoursUnderOneBank never(std::nullopt);
    Expected<AllocationResult> result = allocateRegisters(*func, never, options);
    ASSERT_TRUE(result.hasError());
    EXPECT_EQ(result.getError(),
              "@kernel: refused under every bank choice quadrant=auto tries\n"
              "  quadrant=any: no room in the banks\n"
              "  quadrant=prefer: no room in the banks\n"
              "  quadrant=plan: no room in the banks");
}

TEST_F(RegisterAllocationPassTest, EachBankChoiceWritesItsOwnPlacementTables) {
    // Under quadrant=auto each bank choice colours anew, so each names its
    // tables, rather than writing over the one before.
    inReachScaleOperand(*func, block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.allocate = RegClassSet::only(RegType::V);
    options.blockDumpPrefix = "dump/blocks.";
    options.quadrant = Quadrant::Auto;
    options.caps = withVgprBanks();
    AlwaysRefuses allocator;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options).hasError());

    EXPECT_EQ(allocator.dumpPaths, (std::vector<std::string>{
                                       "dump/blocks.always-refuses.any.hold.tsv",
                                       "dump/blocks.always-refuses.any.allocate.tsv",
                                       "dump/blocks.always-refuses.prefer.hold.tsv",
                                       "dump/blocks.always-refuses.prefer.allocate.tsv",
                                   }));
}

TEST_F(RegisterAllocationPassTest, QuadrantAutoTriesEveryMatrixPlacementUnderEachBankChoice) {
    // The bank choice is the outermost attempt: under each, both placements
    // matrix=auto tries, and under each placement both unbankable treatments.
    // The refusal nests the same way.
    const ScopedArchRules rules(matrixRoleTable());
    inReachScaleOperand(*func, block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options;
    options.allocate = RegClassSet::only(RegType::V);
    options.blockDumpPrefix = "dump/blocks.";
    options.quadrant = Quadrant::Auto;
    options.matrix = Matrix::Auto;
    options.caps = withVgprBanks();
    AlwaysRefuses allocator;
    const Expected<AllocationResult> result = allocateRegisters(*func, allocator, options);
    ASSERT_TRUE(result.hasError());

    EXPECT_EQ(allocator.dumpPaths, (std::vector<std::string>{
                                       "dump/blocks.always-refuses.any.shape.hold.tsv",
                                       "dump/blocks.always-refuses.any.shape.allocate.tsv",
                                       "dump/blocks.always-refuses.any.pin.hold.tsv",
                                       "dump/blocks.always-refuses.any.pin.allocate.tsv",
                                       "dump/blocks.always-refuses.prefer.shape.hold.tsv",
                                       "dump/blocks.always-refuses.prefer.shape.allocate.tsv",
                                       "dump/blocks.always-refuses.prefer.pin.hold.tsv",
                                       "dump/blocks.always-refuses.prefer.pin.allocate.tsv",
                                   }));
    const std::string treatments =
        "refused whether the operands that cannot name a bank are held or allocated\n"
        "      hold: refused\n"
        "      allocate: refused\n";
    const std::string placements =
        "refused whether the matrix operands are placed by shape or pinned\n"
        "    shape: " +
        treatments + "    pin: " + treatments;
    EXPECT_EQ(result.getError() + "\n",
              "@kernel: refused under every bank choice quadrant=auto tries\n"
              "  quadrant=any: " +
                  placements + "  quadrant=prefer: " + placements);
}

namespace {

/// Refuses under every bank choice but \p colours, and says a different value
/// stopped it under each: %1 under any, %2 under prefer and %3 under plan.
class AdvisesByBankChoice : public RegisterAllocator {
   public:
    explicit AdvisesByBankChoice(std::optional<Quadrant> colours = std::nullopt)
        : colours_(colours) {}
    const char* name() const override {
        return "advises-by-bank-choice";
    }
    AllocatorCapabilities capabilities() const override {
        return {.plansBanks = true};
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        const Quadrant bank = context.bankCost != nullptr      ? Quadrant::Plan
                              : context.preferProducerQuadrant ? Quadrant::Prefer
                                                               : Quadrant::Any;
        if (bank == colours_) return createLegacyColoring(context.function);
        if (context.splitAdvice != nullptr) {
            context.splitAdvice->regClass = RegType::V;
            context.splitAdvice->width = 1;
            context.splitAdvice->members.emplace_back(static_cast<SSAValueID>(bank) + 1, 0);
        }
        return Expected<AllocationResult>::Error("@" + context.function.getName() +
                                                 ": no room in the banks");
    }

   private:
    std::optional<Quadrant> colours_;
};

}  // namespace

TEST_F(RegisterAllocationPassTest, TheAdviceOfEachRefusedBankChoiceIsPlannedInTheOrderTried) {
    // Each bank choice is a colouring of its own, so what stopped each is
    // planned, in the order they were tried. Once a later choice colours, the
    // refusals before it plan nothing.
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.quadrant = Quadrant::Auto;
    options.caps = withVgprBanks();
    options.split = RegisterAllocationOptions::Split::Report;

    const std::string text = runCapturingRemarks(
        *func, options, std::make_unique<AdvisesByBankChoice>(), withVgprBanks());
    const size_t any = text.find("split advice for %1 (1 unit)");
    const size_t prefer = text.find("split advice for %2 (1 unit)");
    const size_t plan = text.find("split advice for %3 (1 unit)");
    ASSERT_NE(any, std::string::npos) << text;
    ASSERT_NE(prefer, std::string::npos) << text;
    ASSERT_NE(plan, std::string::npos) << text;
    EXPECT_LT(any, prefer) << text;
    EXPECT_LT(prefer, plan) << text;
    EXPECT_TRUE(contains(text, "none 3")) << text;

    func->clearAttachedSSA();
    ASSERT_TRUE(liftForAllocation(*func));
    const std::string coloured = runCapturingRemarks(
        *func, options, std::make_unique<AdvisesByBankChoice>(Quadrant::Plan), withVgprBanks());
    EXPECT_FALSE(contains(coloured, "split advice")) << coloured;
}

TEST_F(RegisterAllocationPassTest, TheScalarsColouredAloneWriteTablesOfTheirOwn) {
    // Under classes=auto the SGPRs coloured alone are another attempt of the
    // same allocator, so their tables are named apart.
    buildVectorsReadIntoHighScalars(block("entry"));
    ASSERT_TRUE(liftForAllocation(*func));
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "stinkytofu_sgprs_alone_tables";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    RegisterAllocationOptions options = bothClassesApplied();
    options.scalarsAlone = true;
    options.blockDumpPrefix = (dir / "blocks.").string();
    RefusesVectors allocator;
    ASSERT_TRUE(allocateRegisters(*func, allocator, options).hasValue());
    EXPECT_TRUE(std::filesystem::exists(dir / "blocks.sgprs.refuses-vectors.allocate.tsv"));
    std::filesystem::remove_all(dir);
}

namespace {

/// Colours as the producer did, except that the first value an instruction
/// defines in a VGPR goes to v700, which leaves room for one wave.
class ColoursHigh : public RegisterAllocator {
   public:
    const char* name() const override {
        return "colours-high";
    }
    AllocatorCapabilities capabilities() const override {
        return {};
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        AllocationResult coloured = createLegacyColoring(context.function);
        const SSAArena& arena = context.function.ssaArena();
        for (SSAValueID id = 1; id <= coloured.valueCount(); ++id) {
            const StinkySSAValue* value = arena.get(id);
            if (value == nullptr || value->defOp() == nullptr || !coloured.isAssigned(id) ||
                coloured.assignmentOf(id).type != RegType::V)
                continue;
            coloured.assign(id, RegKey{RegType::V, 700, RegHalf::NONE});
            break;
        }
        return coloured;
    }
};

}  // namespace

TEST_F(RegisterAllocationPassTest, OccupancyBestKeepsTheColouringThatRunsMoreWaves) {
    AllocatorRegistry::registerAllocator("test-colours-high",
                                         [] { return std::make_unique<ColoursHigh>(); });
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.allocator = "test-colours-high+legacy";
    options.occupancy = RegisterAllocationOptions::Occupancy::Best;

    const std::string text = runPassCapturingRemarks(*func, options);
    EXPECT_TRUE(contains(text, "with legacy, for ")) << text;
    EXPECT_TRUE(contains(text, " waves, since colours-high ran 1\n")) << text;
    EXPECT_FALSE(func->hasAttachedSSA());
    EXPECT_FALSE(contains(physicalIR(*func), "v700")) << physicalIR(*func);
}

namespace {

/// Colours as the producer did, except that the first value an instruction
/// defines in a VGPR goes to the low half of its register, which no full-DWORD
/// operand can be written back to: unverified it colours, and applying it fails.
class ColoursAHalf : public RegisterAllocator {
   public:
    const char* name() const override {
        return "colours-a-half";
    }
    AllocatorCapabilities capabilities() const override {
        return {};
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        AllocationResult coloured = createLegacyColoring(context.function);
        const SSAArena& arena = context.function.ssaArena();
        for (SSAValueID id = 1; id <= coloured.valueCount(); ++id) {
            const StinkySSAValue* value = arena.get(id);
            if (value == nullptr || value->defOp() == nullptr || !coloured.isAssigned(id) ||
                coloured.assignmentOf(id).type != RegType::V)
                continue;
            const RegKey at = coloured.assignmentOf(id);
            coloured.assign(id, RegKey{RegType::V, at.idx, RegHalf::LOW});
            break;
        }
        return coloured;
    }
};

}  // namespace

TEST_F(RegisterAllocationPassTest,
       OccupancyBestTriesTheNextAllocatorWhenAColouringCannotBeApplied) {
    // As under occupancy=first, a colouring that cannot be applied is its
    // allocator's refusal, so the rest of the chain is tried.
    AllocatorRegistry::registerAllocator("test-colours-a-half",
                                         [] { return std::make_unique<ColoursAHalf>(); });
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    const std::string before = physicalIR(*func);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.allocator = "test-colours-a-half+legacy";
    options.occupancy = RegisterAllocationOptions::Occupancy::Best;
    options.verify = false;

    const std::string text = runPassCapturingRemarks(*func, options);
    EXPECT_TRUE(contains(text, "with legacy")) << text;
    EXPECT_TRUE(contains(text, "colours-a-half")) << text;
    EXPECT_FALSE(func->hasAttachedSSA());
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(RegisterAllocationPassTest, OccupancyBestSaysWhyItKeptTheFirstColouring) {
    // The second allocator runs more waves, but its colouring cannot be applied,
    // so the first is kept, and the summary says what it gave up.
    AllocatorRegistry::registerAllocator("test-colours-high",
                                         [] { return std::make_unique<ColoursHigh>(); });
    AllocatorRegistry::registerAllocator("test-colours-a-half",
                                         [] { return std::make_unique<ColoursAHalf>(); });
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.allocator = "test-colours-high+test-colours-a-half";
    options.occupancy = RegisterAllocationOptions::Occupancy::Best;
    options.verify = false;

    const std::string text = runPassCapturingRemarks(*func, options);
    EXPECT_TRUE(contains(text, "with colours-high, not the colouring for ")) << text;
    EXPECT_TRUE(contains(text, " waves colours-a-half made, since applying it was refused: "))
        << text;
    EXPECT_TRUE(contains(physicalIR(*func), "v700")) << physicalIR(*func);
}

TEST_F(RegisterAllocationPassTest, OccupancyBestKeepsTheAdviceOfARefusalBeforeAColouringItDrops) {
    // The second allocator colours as a trial and then cannot apply it, so the
    // kernel is refused, and the first's refusal still says what to split.
    AllocatorRegistry::registerAllocator("test-refuses-vectors",
                                         [] { return std::make_unique<RefusesVectors>(); });
    AllocatorRegistry::registerAllocator("test-colours-a-half",
                                         [] { return std::make_unique<ColoursAHalf>(); });
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.allocator = "test-refuses-vectors+test-colours-a-half";
    options.occupancy = RegisterAllocationOptions::Occupancy::Best;
    options.split = RegisterAllocationOptions::Split::Report;
    options.verify = false;

    const std::string text = runPassCapturingRemarks(*func, options);
    EXPECT_TRUE(contains(text,
                         "every allocator in test-refuses-vectors+test-colours-a-half "
                         "refused"))
        << text;
    EXPECT_TRUE(contains(text, "split advice for ")) << text;
    EXPECT_FALSE(contains(text, "no refusal named a block")) << text;
}

TEST_F(RegisterAllocationPassTest, OccupancyFirstKeepsTheFirstColouring) {
    AllocatorRegistry::registerAllocator("test-colours-high",
                                         [] { return std::make_unique<ColoursHigh>(); });
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.allocator = "test-colours-high+legacy";

    const std::string text = runPassCapturingRemarks(*func, options);
    EXPECT_TRUE(contains(text, "with colours-high\n")) << text;
    EXPECT_TRUE(contains(physicalIR(*func), "v700")) << physicalIR(*func);
}

TEST_F(RegisterAllocationPassTest, OccupancyBestLooksNoFurtherWhenThePeakIsReached) {
    // The first colouring runs every wave the peak allows, so nothing else is
    // tried, and the summary is the one occupancy=first gives.
    AllocatorRegistry::registerAllocator("test-colours-high",
                                         [] { return std::make_unique<ColoursHigh>(); });
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.allocator = "legacy+test-colours-high";
    options.occupancy = RegisterAllocationOptions::Occupancy::Best;

    const std::string text = runPassCapturingRemarks(*func, options);
    EXPECT_TRUE(contains(text, "with legacy\n")) << text;
    EXPECT_FALSE(contains(text, " waves, since ")) << text;
}

TEST_F(RegisterAllocationPassTest, QuadrantAutoSaysWhichBankChoiceColoured) {
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.quadrant = Quadrant::Auto;

    const std::string text = runCapturingRemarks(
        *func, options, std::make_unique<ColoursUnderOneBank>(Quadrant::Prefer), withVgprBanks());
    EXPECT_TRUE(contains(text,
                         "with colours-under-one-bank, with quadrant=prefer, since "
                         "quadrant=any refused"))
        << text;
}

namespace {

/// Colours as ColoursHigh does, under quadrant=prefer only.
class ColoursHighUnderPrefer : public RegisterAllocator {
   public:
    const char* name() const override {
        return "colours-high-under-prefer";
    }
    AllocatorCapabilities capabilities() const override {
        return {};
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        if (!context.preferProducerQuadrant || context.bankCost != nullptr) {
            return Expected<AllocationResult>::Error("@" + context.function.getName() +
                                                     ": no room in the banks");
        }
        return high_.allocate(context);
    }

   private:
    ColoursHigh high_;
};

/// Colours as ColoursHigh does, except under quadrant=prefer, where it colours
/// as the producer did.
class ColoursLowUnderPrefer : public RegisterAllocator {
   public:
    const char* name() const override {
        return "colours-low-under-prefer";
    }
    AllocatorCapabilities capabilities() const override {
        return {};
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        if (context.preferProducerQuadrant && context.bankCost == nullptr)
            return createLegacyColoring(context.function);
        return high_.allocate(context);
    }

   private:
    ColoursHigh high_;
};

}  // namespace

TEST_F(RegisterAllocationPassTest, OccupancyBestNamesNoRefusalOfAnotherBankChoice) {
    // Under any, the first allocator refuses and the second colours high.
    // Under prefer, the first colours high too, and the second runs more
    // waves, so the second is kept under prefer, where the first did not
    // refuse: the summary does not say it did.
    AllocatorRegistry::registerAllocator("test-colours-high-under-prefer",
                                         [] { return std::make_unique<ColoursHighUnderPrefer>(); });
    AllocatorRegistry::registerAllocator("test-colours-low-under-prefer",
                                         [] { return std::make_unique<ColoursLowUnderPrefer>(); });
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.allocator = "test-colours-high-under-prefer+test-colours-low-under-prefer";
    options.quadrant = Quadrant::Auto;
    options.occupancy = RegisterAllocationOptions::Occupancy::Best;

    const std::string text = runCapturingRemarks(*func, options, nullptr, withVgprBanks());
    EXPECT_TRUE(contains(text, "value(s) with colours-low-under-prefer, for ")) << text;
    EXPECT_TRUE(contains(text,
                         " waves under quadrant=prefer, since colours-low-under-prefer under "
                         "quadrant=any ran 1\n"))
        << text;
    EXPECT_FALSE(contains(text, "refused")) << text;
}

TEST_F(RegisterAllocationPassTest, OccupancyBestStillSaysWhichBankChoiceColoured) {
    // Both allocators refuse under any. Under prefer the first colours high and
    // the second runs more waves, so the summary says how prefer was reached
    // as well as why the second was kept.
    AllocatorRegistry::registerAllocator("test-colours-high-under-prefer",
                                         [] { return std::make_unique<ColoursHighUnderPrefer>(); });
    AllocatorRegistry::registerAllocator("test-colours-under-prefer", [] {
        return std::make_unique<ColoursUnderOneBank>(Quadrant::Prefer);
    });
    createVAddInBlock(block("entry"), kRaTestArch, 2, 0, 1);
    ASSERT_TRUE(liftForAllocation(*func));
    RegisterAllocationOptions options = legacyApply();
    options.allocator = "test-colours-high-under-prefer+test-colours-under-prefer";
    options.quadrant = Quadrant::Auto;
    options.occupancy = RegisterAllocationOptions::Occupancy::Best;

    const std::string text = runCapturingRemarks(*func, options, nullptr, withVgprBanks());
    EXPECT_TRUE(contains(text,
                         "with colours-under-one-bank, with quadrant=prefer, since quadrant=any "
                         "refused, for "))
        << text;
    EXPECT_TRUE(contains(text, " waves, since colours-high-under-prefer ran 1\n")) << text;
}
