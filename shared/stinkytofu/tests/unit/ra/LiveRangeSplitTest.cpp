// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "AllocationTestUtils.hpp"
#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/analysis/controlflow/Dominance.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmDirectives.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/ir/asm/StinkyRegister.hpp"
#include "stinkytofu/ir/asm/VgprMsbEncoding.hpp"
#include "stinkytofu/transforms/asm/ra/AllocatorRegistry.hpp"
#include "stinkytofu/transforms/asm/ra/LegacyColoring.hpp"
#include "stinkytofu/transforms/asm/ra/LiveRangeSplit.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterAllocationPass.hpp"
#include "stinkytofu/transforms/asm/ssa/SSADestruction.hpp"
#include "transforms/asm/ra/allocators/GreedyAllocator.hpp"

using namespace stinkytofu;
using namespace stinkytofu::test;

namespace {

bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

/// Keeps every value the producer wrote below v<count> where it is, so a test
/// has values that cannot move without depending on a shipped pin.
AllocationRule pinBelow(uint32_t count) {
    AllocationRule rule;
    rule.name = count == 2 ? "PinBelowV2" : count == 4 ? "PinBelowV4" : "PinBelowV10";
    rule.description = "a value the producer wrote low keeps its register";
    rule.status = RuleStatus::Active;
    rule.pinToProducer = [count](const StinkyInstruction& inst, const OperandValues& values,
                                 std::vector<SSAValueID>& pinned) {
        const std::vector<StinkyRegister>& dests = inst.getDestRegs();
        for (size_t operand = 0; operand < dests.size(); ++operand) {
            const StinkyRegister& dest = dests[operand];
            if (!dest.isRegister() || dest.reg.type != RegType::V || dest.reg.idx >= count)
                continue;
            for (const SSAValueID id : values(operand, /*isDest=*/true)) pinned.push_back(id);
        }
    };
    return rule;
}

AllocationRule evenPairs() {
    AllocationRule rule;
    rule.name = "EvenVPairs";
    rule.description = "a V tuple must start even";
    rule.status = RuleStatus::Active;
    rule.forbidsBase = [](RegType regClass, uint32_t base, uint32_t width) {
        return regClass == RegType::V && width > 1 && base % 2 != 0;
    };
    return rule;
}

/// The table the round tests run under: the producer's values below v<count>
/// pinned, nothing placed at or above it, and pairs on even bases. It stands
/// in for withholding the file, which the driver gives no way to do.
AllocationRules fileOf(uint32_t count) {
    AllocationRule small;
    small.name = "SmallFile";
    small.description = "nothing is placed at or above the end of a small file";
    small.status = RuleStatus::Active;
    small.forbidsBase = [count](RegType regClass, uint32_t base, uint32_t width) {
        return regClass == RegType::V && base + width > count;
    };
    return AllocationRules({pinBelow(count), small, evenPairs()});
}

RegisterAllocationOptions splitting(
    RegisterAllocationOptions::Split split = RegisterAllocationOptions::Split::Merges) {
    RegisterAllocationOptions options;
    options.allocate = RegClassSet::only(RegType::V);
    options.applyToOperands = true;
    options.split = split;
    return options;
}

/// Ties every value the producer wrote into v2 to one another, as a rule's tie
/// would, so the merge's input stays tied to its merge whatever is copied.
AllocationRule tieWritesOfV2() {
    AllocationRule rule;
    rule.name = "TieWritesOfV2";
    rule.description = "every value written into v2 shares a register";
    rule.status = RuleStatus::Active;
    rule.addRelations = [](const Function& function, std::vector<TupleRun>&,
                           std::vector<AffinitySet>& sets) {
        AffinitySet set;
        for (const BasicBlock& block : function) {
            for (const IRBase& ir : block) {
                const auto* inst = dyn_cast<StinkyInstruction>(&ir);
                if (inst == nullptr || !inst->hasAttachedSSA() || inst->getDestRegs().empty())
                    continue;
                const StinkyRegister& dest = inst->getDestRegs().front();
                if (dest.isRegister() && dest.reg.type == RegType::V && dest.reg.idx == 2)
                    set.members.push_back(ssaDefinedValue(*inst)->valueId());
            }
        }
        std::sort(set.members.begin(), set.members.end());
        sets.push_back(std::move(set));
    };
    return rule;
}

/// v_add_f32 reads its first source after it starts writing, as a matrix
/// instruction reads A, so that source stays live through the write.
AllocationRule addReadsLate() {
    AllocationRule rule;
    rule.name = "AddReadsLate";
    rule.description = "v_add_f32 reads its first source after it writes";
    rule.status = RuleStatus::Active;
    rule.limitsOverlap = [](const StinkyInstruction& inst, const OperandValues& values,
                            OperandOverlap& overlap) {
        if (inst.getUnifiedOpcode() != GFX::v_add_f32) return;
        for (const SSAValueID id : values(0, /*isDest=*/false)) overlap.readLate.push_back(id);
    };
    return rule;
}

StinkyInstruction* vMov(BasicBlock* bb, int dest) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
    mov->addDestReg(StinkyRegister("v", dest, 1));
    mov->addSrcReg(StinkyRegister(0));
    return mov;
}

/// The moves of one register into another. vMov moves a literal, so in these
/// kernels they are the split copies a colouring kept.
size_t registerMoves(const Function& function) {
    size_t moves = 0;
    for (const BasicBlock& block : function) {
        for (const IRBase& ir : block) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr || inst->getUnifiedOpcode() != GFX::v_mov_b32) continue;
            const StinkyRegister& src = inst->getSrcRegs().front();
            if (src.isRegister() && !(src == inst->getDestRegs().front())) ++moves;
        }
    }
    return moves;
}

/// s<sgpr> = v_readfirstlane_b32 v<vgpr>: a read whose result needs no VGPR.
void readLane(BasicBlock* bb, int sgpr, int vgpr) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* read = builder.create(getMCIDByUOp(GFX::v_readfirstlane_b32, kRaTestArch));
    read->addDestReg(StinkyRegister("s", sgpr, 1));
    read->addSrcReg(StinkyRegister("v", vgpr, 1));
}

void dsLoad(BasicBlock* bb, int dest, int addr) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* load = builder.create(getMCIDByUOp(GFX::ds_load_b32, kRaTestArch));
    load->addDestReg(StinkyRegister("v", dest, 1));
    load->addSrcReg(StinkyRegister("v", addr, 1));
}

SSAValueID idOf(const StinkyInstruction* inst) {
    return ssaDefinedValue(*inst)->valueId();
}

/// Advice that \p member, one unit, found each of \p bases held by the values
/// listed with it, none of them pinned, as a refusing greedy run would write it.
SplitAdvice adviceFor(SSAValueID member,
                      const std::vector<std::pair<uint32_t, std::vector<SSAValueID>>>& bases) {
    SplitAdvice advice;
    advice.regClass = RegType::V;
    advice.width = 1;
    advice.members.emplace_back(member, 0);
    for (const auto& [base, holders] : bases) {
        SplitAdvice::Base entry{base, {}};
        for (const SSAValueID holder : holders)
            entry.blockers.push_back({member, holder, base, /*pinned=*/false});
        advice.bases.push_back(std::move(entry));
    }
    return advice;
}

/// `s_mov_b32 exec_lo, s9`: narrows EXEC, with nothing after it to restore it.
void narrowExec(BasicBlock* bb) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::s_mov_b32, kRaTestArch));
    mov->addDestReg(StinkyRegister::getEXECRegister(32));
    mov->addSrcReg(StinkyRegister("s", 9, 1));
}

void restoreExec(BasicBlock* bb) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* mov = builder.create(getMCIDByUOp(GFX::s_mov_b32, kRaTestArch));
    mov->addDestReg(StinkyRegister::getEXECRegister(32));
    mov->addSrcReg(StinkyRegister(-1));
}

/// `s_getpc_b64 s[16:17]`, the start of a long branch.
void getPc(BasicBlock* bb) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* getpc = builder.create(getMCIDByUOp(GFX::s_getpc_b64, kRaTestArch));
    getpc->addDestReg(StinkyRegister("s", 16, 2));
}

/// `s_clause <count>`: the next count + 1 instructions issue as one clause.
void clause(BasicBlock* bb, int count) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_clause, kRaTestArch));
    inst->addSrcReg(StinkyRegister(count));
}

/// `s_branch <label>`.
const StinkyInstruction* branchTo(BasicBlock* bb, const std::string& label) {
    AsmIRBuilder builder(*bb, kRaTestArch);
    StinkyInstruction* branch = builder.create(getMCIDByUOp(GFX::s_branch, kRaTestArch));
    branch->addSrcReg(StinkyRegister(label));
    return branch;
}

/// The compacting greedy the first time it is asked, so its refusal plans a
/// split and a round goes in; after that, a refusal that names no block.
class RefusesTheRoundUnplanned : public RegisterAllocator {
   public:
    const char* name() const override {
        return "refuses-the-round-unplanned";
    }
    AllocatorCapabilities capabilities() const override {
        return greedy_.capabilities();
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        if (calls_++ == 0) return greedy_.allocate(context);
        return Expected<AllocationResult>::Error("@" + context.function.getName() +
                                                 ": refused without naming a block");
    }

   private:
    CompactingGreedyAllocator greedy_;
    int calls_ = 0;
};

/// The compacting greedy, whose advice says the block it refused is capped
/// at v255: a block of its own to onePlanPerBlock, with the greedy's split.
class GreedyCappedInItsAdvice : public RegisterAllocator {
   public:
    const char* name() const override {
        return "greedy-capped-in-its-advice";
    }
    AllocatorCapabilities capabilities() const override {
        return greedy_.capabilities();
    }
    Expected<AllocationResult> allocate(const AllocationContext& context) override {
        Expected<AllocationResult> result = greedy_.allocate(context);
        if (context.splitAdvice != nullptr && !context.splitAdvice->empty())
            context.splitAdvice->ceiling = 255;
        return result;
    }

   private:
    CompactingGreedyAllocator greedy_;
};

class LiveRangeSplitTest : public ::testing::Test {
   protected:
    void SetUp() override {
        func = std::make_unique<Function>("kernel");
        setFunctionArch(*func, kRaTestArch);
    }

    BasicBlock* block(const std::string& label) {
        return func->createBasicBlock(label);
    }

    /// The design's smallest merge split, in two registers. The input x is
    /// made in v2 at the top of \p before, a value fixed in v1 is live after it
    /// there, and the merge x becomes is live through \p loop, where a value
    /// fixed in v0 is live. v2 is not allocatable, so the web needs one of v0
    /// and v1 for x and the merge together, and each is taken on one side of
    /// the edge. \p load makes x a load from the live-in v0, and \p readFirst
    /// reads it before the end of \p before.
    void buildTieAcrossTheEdge(BasicBlock* before, BasicBlock* loop, bool load = false,
                               bool readFirst = false) {
        if (load)
            dsLoad(before, /*dest=*/2, /*addr=*/0);
        else
            vMov(before, 2);
        if (readFirst) readLane(before, 7, 2);
        vMov(before, 1);
        readLane(before, 4, 1);
        vMov(loop, 0);
        readLane(loop, 5, 0);
        createVAddInBlock(loop, kRaTestArch, 2, 2, 2);
    }

    /// A loop after an entry block, the tie across the edge between them.
    /// Returns the block after the loop.
    BasicBlock* buildLoopAfterEntry(bool load = false, bool readFirst = false) {
        BasicBlock* entry = block("entry");
        BasicBlock* loop = block("loop");
        BasicBlock* exit = block("exit");
        func->addEdge(entry, loop);
        func->addEdge(loop, loop);
        func->addEdge(loop, exit);
        buildTieAcrossTheEdge(entry, loop, load, readFirst);
        readLane(exit, 6, 2);
        return exit;
    }

    /// The tie of buildLoopAfterEntry twice, one loop after the other. A
    /// refusal names the one block it stopped at, so a round splits one tie
    /// and its colouring stops at the other.
    void buildTwoTies() {
        BasicBlock* entry = block("entry");
        BasicBlock* first = block("first");
        BasicBlock* middle = block("middle");
        BasicBlock* second = block("second");
        BasicBlock* exit = block("exit");
        func->addEdge(entry, first);
        func->addEdge(first, first);
        func->addEdge(first, middle);
        func->addEdge(middle, second);
        func->addEdge(second, second);
        func->addEdge(second, exit);
        buildTieAcrossTheEdge(entry, first);
        readLane(middle, 6, 2);
        buildTieAcrossTheEdge(middle, second);
        readLane(exit, 6, 2);
    }

    /// Runs the pass with \p allocator, or with the chain options.allocator
    /// names when it is null, returning what the pass wrote to stderr.
    std::string runPassCapturingRemarks(const RegisterAllocationOptions& options,
                                        std::unique_ptr<RegisterAllocator> allocator =
                                            std::make_unique<CompactingGreedyAllocator>()) {
        PassContext passCtx;
        passCtx.setRemarksEnabled(true);
        AnalysisManager am;
        registerAllAnalyses(am);
        std::ostringstream captured;
        std::streambuf* previous = std::cerr.rdbuf(captured.rdbuf());
        createRegisterAllocationPass(options, std::move(allocator))->run(*func, passCtx, am);
        std::cerr.rdbuf(previous);
        return captured.str();
    }

    /// buildLoopAfterEntry, with the read after the loop naming its v2 as
    /// vgprStale, which a .set says is v7: the symbol sync warns about it
    /// whatever the report asks for.
    void buildLoopWithAStaleName() {
        BasicBlock* entry = block("entry");
        BasicBlock* loop = block("loop");
        BasicBlock* exit = block("exit");
        func->addEdge(entry, loop);
        func->addEdge(loop, loop);
        func->addEdge(loop, exit);
        auto* set = IRBase::createIR<AsmDirective>();
        set->kind = AsmDirectiveKind::SET;
        set->name = ".set";
        set->symbol = "vgprStale";
        set->value = "7";
        entry->appendIR(set);
        buildTieAcrossTheEdge(entry, loop);
        AsmIRBuilder atExit(*exit, kRaTestArch);
        StinkyInstruction* read =
            atExit.create(getMCIDByUOp(GFX::v_readfirstlane_b32, kRaTestArch));
        read->addDestReg(StinkyRegister("s", 6, 1));
        StinkyRegister stale("v", 2, 1);
        stale.setSymbolicName("vgprStale");
        read->addSrcReg(stale);
    }

    /// The same tie for a pair, in four registers with pairs on even bases. The
    /// pair x is made in v[4:5] in the entry, where v2 and v3 are fixed for a
    /// while, and its merge is live through the loop, where v0 and v1 are.
    void buildPairTieAcrossTheEdge() {
        BasicBlock* entry = block("entry");
        BasicBlock* loop = block("loop");
        BasicBlock* exit = block("exit");
        func->addEdge(entry, loop);
        func->addEdge(loop, loop);
        func->addEdge(loop, exit);
        AsmIRBuilder atEntry(*entry, kRaTestArch);
        StinkyInstruction* pair = atEntry.create(getMCIDByUOp(GFX::v_mov_b64, kRaTestArch));
        pair->addDestReg(StinkyRegister("v", 4, 2));
        pair->addSrcReg(StinkyRegister(0));
        vMov(entry, 2);
        vMov(entry, 3);
        readLane(entry, 4, 2);
        readLane(entry, 5, 3);
        vMov(loop, 0);
        vMov(loop, 1);
        readLane(loop, 6, 0);
        readLane(loop, 7, 1);
        AsmIRBuilder inLoop(*loop, kRaTestArch);
        StinkyInstruction* again = inLoop.create(getMCIDByUOp(GFX::v_mov_b64, kRaTestArch));
        again->addDestReg(StinkyRegister("v", 4, 2));
        again->addSrcReg(StinkyRegister("v", 4, 2));
        AsmIRBuilder atExit(*exit, kRaTestArch);
        StinkyInstruction* read = atExit.create(getMCIDByUOp(GFX::v_cmp_eq_u64, kRaTestArch));
        read->addDestReg(StinkyRegister("s", 8, 1));
        read->addSrcReg(StinkyRegister("v", 4, 2));
        read->addSrcReg(StinkyRegister("v", 4, 2));
    }

    /// Colour with the greedy, which has to refuse, and plan what its advice
    /// asks for, \p splitAll as under split=all. Only v0 and v1 are
    /// allocatable.
    SplitPlan plan(const AllocationRules& rules, bool splitAll = false) {
        EXPECT_TRUE(liftForAllocation(*func));
        AllocationSetup setup(*func, RegClassSet::only(RegType::V), {}, rules);
        const uint32_t count = setup.target().indexCount(RegType::V);
        setup.target().reserve(RegType::V, 2, count - 2);
        return planWith(setup, adviceAfterRefusal(setup), splitAll);
    }

    /// Colour with the greedy, which has to refuse, and return its advice.
    SplitAdvice adviceAfterRefusal(AllocationSetup& setup) {
        AllocationContext advising = setup.context();
        SplitAdvice advice;
        advising.splitAdvice = &advice;
        GreedyAllocator allocator;
        const Expected<AllocationResult> refused = allocator.allocate(advising);
        EXPECT_TRUE(refused.hasError());
        EXPECT_FALSE(advice.empty()) << (refused.hasError() ? refused.getError() : "coloured");
        return advice;
    }

    SplitPlan planAfterRefusal(AllocationSetup& setup) {
        return planWith(setup, adviceAfterRefusal(setup));
    }

    /// Plan \p advice against the function \p setup was made for; \p splitAll
    /// as under split=all.
    SplitPlan planWith(const AllocationSetup& setup, const SplitAdvice& advice,
                       bool splitAll = false) {
        const DominanceInfo dominance = computeDominanceInfo(*func);
        return planSplit(SplitFacts{*func, setup.context().intervals, setup.context().loops,
                                    setup.constraints(), dominance, splitAll},
                         advice);
    }

    /// The instructions of \p bb, pseudo instructions aside, in order.
    std::vector<const StinkyInstruction*> instructionsOf(const BasicBlock* bb) {
        std::vector<const StinkyInstruction*> out;
        for (const IRBase& ir : *bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst != nullptr && !isPseudoInst(inst)) out.push_back(inst);
        }
        return out;
    }

    std::unique_ptr<Function> func;
};

}  // namespace

TEST_F(LiveRangeSplitTest, AMergeSplitFreesTheRegisterATieTakesAway) {
    // Two registers are enough at every point, and the tie asks for one register
    // for x and the merge together. A copy at the end of the entry, after the
    // value in v1 has died, lets x stay where it can and the merge take v1.
    buildLoopAfterEntry();
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}));

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Merge);
    EXPECT_TRUE(split.ready()) << describeSplitPlan(split);
    EXPECT_EQ(split.regClass, RegType::V);
    EXPECT_EQ(split.indexes, std::vector<uint32_t>({2}));
    ASSERT_EQ(split.points.size(), 1u);
    EXPECT_EQ(split.points.front().block->getLabel(), "entry");
    // The entry falls through to the loop, so the copy goes last.
    EXPECT_EQ(split.points.front().before, nullptr);
    EXPECT_EQ(split.copies, 1u);
    EXPECT_DOUBLE_EQ(split.cost, 1.0);
    const std::string described = describeSplitPlan(split);
    EXPECT_TRUE(contains(described, "merge split of v2 at the end of ^entry, 1 copy, cost 1"))
        << described;
}

TEST_F(LiveRangeSplitTest, PlanningTheSameRefusalTwiceGivesTheSameSplit) {
    buildLoopAfterEntry();
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {}, AllocationRules({pinBelow(2)}));
    setup.target().reserve(RegType::V, 2, setup.target().indexCount(RegType::V) - 2);
    const std::string first = describeSplitPlan(planAfterRefusal(setup));
    EXPECT_EQ(describeSplitPlan(planAfterRefusal(setup)), first);
}

TEST_F(LiveRangeSplitTest, AnInputStillArrivingFromMemoryIsNotCopied) {
    // Waits were placed before allocation, for the program's own reads. The
    // loop reads x after its wait, but a copy at the end of the entry would read
    // it before any wait, and copy whatever the register held.
    buildLoopAfterEntry(/*load=*/true);
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}));

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Merge);
    EXPECT_FALSE(split.ready());
    EXPECT_TRUE(contains(split.refusal, "may still be arriving from memory (ds_load_b32)"))
        << split.refusal;
}

TEST_F(LiveRangeSplitTest, AReadBeforeTheCopyMeansTheLoadHasArrived) {
    // The read waited for the load, so by the end of the entry x is there.
    buildLoopAfterEntry(/*load=*/true, /*readFirst=*/true);
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}));

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Merge);
    EXPECT_TRUE(split.ready()) << describeSplitPlan(split);
}

TEST_F(LiveRangeSplitTest, AReadInABlockEveryPathPassesThroughMeansTheLoadHasArrived) {
    // x is loaded in the entry and copied at the end of the block before the
    // loop, past a diamond. A read in the entry waited on every path there; a
    // read on one arm waited only on that path, so the copy may still read
    // the register before the load is back.
    for (const bool dominating : {true, false}) {
        func = std::make_unique<Function>("kernel");
        setFunctionArch(*func, kRaTestArch);
        BasicBlock* entry = block("entry");
        BasicBlock* left = block("left");
        BasicBlock* right = block("right");
        BasicBlock* before = block("before");
        BasicBlock* loop = block("loop");
        BasicBlock* exit = block("exit");
        func->addEdge(entry, left);
        func->addEdge(entry, right);
        func->addEdge(left, before);
        func->addEdge(right, before);
        func->addEdge(before, loop);
        func->addEdge(loop, loop);
        func->addEdge(loop, exit);
        dsLoad(entry, /*dest=*/2, /*addr=*/0);
        readLane(dominating ? entry : left, 7, 2);
        vMov(before, 1);
        readLane(before, 4, 1);
        vMov(loop, 0);
        readLane(loop, 5, 0);
        createVAddInBlock(loop, kRaTestArch, 2, 2, 2);
        readLane(exit, 6, 2);
        const SplitPlan split = plan(AllocationRules({pinBelow(2)}));

        ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
        EXPECT_EQ(*split.kind, SplitKind::Merge);
        EXPECT_EQ(split.ready(), dominating) << describeSplitPlan(split);
        if (!dominating) {
            EXPECT_TRUE(contains(split.refusal,
                                 "may still be arriving from memory (ds_load_b32) at the end "
                                 "of ^before"))
                << split.refusal;
        }
    }
}

TEST_F(LiveRangeSplitTest, AMergeSplitInsideALoopIsRefused) {
    // The same tie, one loop further in. The copies would go at the end of the
    // outer loop's header and run on every outer trip.
    BasicBlock* entry = block("entry");
    BasicBlock* outer = block("outer");
    BasicBlock* inner = block("inner");
    BasicBlock* latch = block("latch");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, outer);
    func->addEdge(outer, inner);
    func->addEdge(inner, inner);
    func->addEdge(inner, latch);
    func->addEdge(latch, outer);
    func->addEdge(latch, exit);
    buildTieAcrossTheEdge(outer, inner);
    readLane(latch, 6, 2);
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}));

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_FALSE(split.ready());
    EXPECT_TRUE(split.mergeRefused);
    EXPECT_TRUE(contains(
        split.refusal, "a merge split of v2 at the end of ^outer is refused: ^outer is in a loop"))
        << split.refusal;
}

TEST_F(LiveRangeSplitTest, AMergeSplitWhoseInputIsLiveIntoAnotherSuccessorIsRefused) {
    // The tie across the edge, with the entry also branching to a block that
    // reads x. Lifted again, the copy would take x's place on that edge too,
    // and meet there what x meets, still tied to the loop's merge.
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* side = block("side");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(entry, side);
    func->addEdge(loop, loop);
    func->addEdge(loop, exit);
    buildTieAcrossTheEdge(entry, loop);
    readLane(side, 7, 2);
    readLane(exit, 6, 2);
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}));

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_FALSE(split.ready()) << describeSplitPlan(split);
    EXPECT_TRUE(contains(split.refusal,
                         "is live into ^side too, where its copy would still be "
                         "tied to the merge"))
        << split.refusal;
}

TEST_F(LiveRangeSplitTest, SplitAllMakesAMergeSplitInsideALoop) {
    // The tie of the test above. Under split=all the copy at the end of the
    // outer loop's header may run on every outer trip, for a cost of 10, and
    // it is cheaper than the local split, whose copies would run in the inner
    // loop.
    BasicBlock* entry = block("entry");
    BasicBlock* outer = block("outer");
    BasicBlock* inner = block("inner");
    BasicBlock* latch = block("latch");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, outer);
    func->addEdge(outer, inner);
    func->addEdge(inner, inner);
    func->addEdge(inner, latch);
    func->addEdge(latch, outer);
    func->addEdge(latch, exit);
    buildTieAcrossTheEdge(outer, inner);
    readLane(latch, 6, 2);
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}), /*splitAll=*/true);

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Merge);
    EXPECT_TRUE(split.ready()) << describeSplitPlan(split);
    EXPECT_FALSE(split.mergeRefused);
    ASSERT_EQ(split.points.size(), 1u);
    EXPECT_EQ(split.points.front().block, outer);
    EXPECT_DOUBLE_EQ(split.cost, 10.0);
}

TEST_F(LiveRangeSplitTest, ARefusedMergeSplitStillNamesTheKindThatReachesTheRefusal) {
    // The tie above, with the values in its way free to move. The merge split
    // is still refused, since its copies would run on every outer trip, but a
    // local split of what is in the way would reach the refusal, so that is the
    // kind named, with the refused merge split after it.
    BasicBlock* entry = block("entry");
    BasicBlock* outer = block("outer");
    BasicBlock* inner = block("inner");
    BasicBlock* latch = block("latch");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, outer);
    func->addEdge(outer, inner);
    func->addEdge(inner, inner);
    func->addEdge(inner, latch);
    func->addEdge(latch, outer);
    func->addEdge(latch, exit);
    buildTieAcrossTheEdge(outer, inner);
    readLane(latch, 6, 2);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {}, AllocationRules({pinBelow(2)}));
    setup.target().reserve(RegType::V, 2, setup.target().indexCount(RegType::V) - 2);
    SplitAdvice advice = adviceAfterRefusal(setup);
    for (SplitAdvice::Base& base : advice.bases) {
        for (SplitAdvice::Blocker& blocker : base.blockers) blocker.pinned = false;
    }
    const SplitPlan split = planWith(setup, advice);

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Local);
    EXPECT_TRUE(split.mergeRefused);
    EXPECT_FALSE(split.ready());
    EXPECT_TRUE(contains(split.refusal,
                         "local splits are made under split=all; a merge split of v2 at the end "
                         "of ^outer is refused: ^outer is in a loop"))
        << split.refusal;
}

TEST_F(LiveRangeSplitTest, AnUnbuiltRegionSplitGivesWayToALocalSplit) {
    // x is made and read in the loop. What holds the register it needs is p,
    // made before the loop and read after it. A region split would move p
    // around the loop, but it is not built, so the plan is the local split
    // that moves p's piece around x, its copies on every trip.
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(loop, loop);
    func->addEdge(loop, exit);
    const StinkyInstruction* p = vMov(entry, 3);
    const StinkyInstruction* x = vMov(loop, 2);
    readLane(loop, 4, 2);
    readLane(exit, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {idOf(p)}}}));

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Local);
    EXPECT_EQ(split.where, loop);
    EXPECT_DOUBLE_EQ(split.cost, 20.0);
    EXPECT_FALSE(split.ready());
    const std::string described = describeSplitPlan(split);
    EXPECT_TRUE(contains(described,
                         "local split of v3 in ^loop, 2 copies, cost 20; local splits "
                         "are made under split=all"))
        << described;
}

TEST_F(LiveRangeSplitTest, ARegionSplitIsNamedAroundTheLoopItsBlockerLivesThrough) {
    // The same, with p loaded before the loop and read only after it. No copy
    // in the loop may read p before that read waits for it, so no local split
    // reaches x, and moving p around the loop is the region split named, with
    // its copies at the loop's borders.
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(loop, loop);
    func->addEdge(loop, exit);
    dsLoad(entry, /*dest=*/3, /*addr=*/0);
    const StinkyInstruction* p = instructionsOf(entry).back();
    const StinkyInstruction* x = vMov(loop, 2);
    readLane(loop, 4, 2);
    readLane(exit, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {idOf(p)}}}));

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Region);
    EXPECT_EQ(split.where, loop);
    EXPECT_EQ(split.copies, 2u);
    EXPECT_DOUBLE_EQ(split.cost, 2.0);
    EXPECT_FALSE(split.ready());
    EXPECT_FALSE(split.mergeRefused);
    const std::string described = describeSplitPlan(split);
    EXPECT_TRUE(contains(described,
                         "region split around ^loop, about 2 copies, cost 2; "
                         "region splits are not built yet"))
        << described;
}

TEST_F(LiveRangeSplitTest, ALocalSplitCopiesTheFailedValueAroundABlockerInsideItsLife) {
    // x and y are made and read in the loop, so they meet only there, and y
    // lives inside x's life. Copying y frees nothing, so x is copied: just
    // before y is made and just after y's last read, and the piece of x
    // between the copies takes the other base, which z holds only later. The
    // copies run on every trip, as the cost says.
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(loop, loop);
    func->addEdge(loop, exit);
    const StinkyInstruction* x = vMov(loop, 2);
    const StinkyInstruction* y = vMov(loop, 3);
    readLane(loop, 4, 3);
    const StinkyInstruction* z = vMov(loop, 6);
    readLane(loop, 7, 6);
    readLane(loop, 5, 2);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const std::vector<const StinkyInstruction*> body = instructionsOf(loop);
    const SplitAdvice advice = adviceFor(idOf(x), {{0, {idOf(y)}}, {1, {idOf(z)}}});
    const SplitPlan split = planWith(setup, advice);

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Local);
    EXPECT_EQ(split.where, loop);
    EXPECT_EQ(split.copies, 2u);
    EXPECT_DOUBLE_EQ(split.cost, 20.0);
    EXPECT_EQ(split.indexes, std::vector<uint32_t>({2}));
    ASSERT_EQ(split.points.size(), 2u);
    EXPECT_EQ(split.points[0].before, y);
    EXPECT_EQ(split.points[1].before, body[3]);
    for (const SplitPoint& point : split.points) {
        EXPECT_EQ(point.block, loop);
        EXPECT_EQ(point.indexes, std::vector<uint32_t>({2}));
    }
    // Planned in full, and made only under split=all.
    EXPECT_FALSE(split.ready());
    const std::string described = describeSplitPlan(split);
    EXPECT_TRUE(contains(described,
                         "local split of v2 in ^loop, 2 copies, cost 20; "
                         "local splits are made under split=all"))
        << described;
    const SplitPlan made = planWith(setup, advice, true);
    EXPECT_TRUE(made.ready()) << describeSplitPlan(made);
    EXPECT_EQ(describeSplitPlan(made), "%" + std::to_string(idOf(x)) +
                                           " (1 unit): local split of v2 in ^loop, 2 copies, "
                                           "cost 20");

    // With no other base free while y holds the one it meets, the piece of x
    // has nowhere to go.
    const SplitPlan stuck = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}}), true);
    EXPECT_FALSE(stuck.ready()) << describeSplitPlan(stuck);
    EXPECT_TRUE(contains(stuck.refusal, "every other base is held too")) << stuck.refusal;
}

TEST_F(LiveRangeSplitTest, ALocalSplitCopiesABlockerAroundTheFailedValue) {
    // y is made first and read last, and x lives inside it, so y's piece
    // through x is what moves: one copy just before x is made, one just after
    // x's last read.
    BasicBlock* entry = block("entry");
    const StinkyInstruction* y = vMov(entry, 3);
    const StinkyInstruction* x = vMov(entry, 2);
    readLane(entry, 4, 2);
    readLane(entry, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const std::vector<const StinkyInstruction*> body = instructionsOf(entry);
    const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}}), true);

    ASSERT_TRUE(split.ready()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Local);
    EXPECT_EQ(split.indexes, std::vector<uint32_t>({3}));
    ASSERT_EQ(split.points.size(), 2u);
    EXPECT_EQ(split.points[0].before, x);
    EXPECT_EQ(split.points[1].before, body[3]);
    EXPECT_DOUBLE_EQ(split.cost, 2.0);
}

TEST_F(LiveRangeSplitTest, ACopyAfterTheLastReadOfABlockGoesLastOrBeforeItsBranch) {
    // y is read only in the next block, so it outlives x's last read, which
    // nothing in the block comes after but a branch. The copy that ends the
    // meeting goes last in a block that falls through, and before the branch
    // of one that jumps.
    for (const bool jumps : {false, true}) {
        func = std::make_unique<Function>("kernel");
        setFunctionArch(*func, kRaTestArch);
        BasicBlock* entry = block("entry");
        BasicBlock* exit = block("exit");
        func->addEdge(entry, exit);
        const StinkyInstruction* y = vMov(entry, 3);
        const StinkyInstruction* x = vMov(entry, 2);
        readLane(entry, 4, 2);
        const StinkyInstruction* branch = jumps ? branchTo(entry, "exit") : nullptr;
        readLane(exit, 5, 3);
        ASSERT_TRUE(liftForAllocation(*func));
        AllocationSetup setup(*func);
        const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}}), true);

        ASSERT_TRUE(split.ready()) << describeSplitPlan(split);
        EXPECT_EQ(split.where, entry);
        ASSERT_EQ(split.points.size(), 2u) << describeSplitPlan(split);
        EXPECT_EQ(split.points[0].before, x);
        EXPECT_EQ(split.points[1].before, branch);
        EXPECT_EQ(split.points[1].block, entry);
    }
}

TEST_F(LiveRangeSplitTest, ALocalSplitMovesAWholeTuple) {
    // The blocker is one unit of a pair a later read takes whole. Copying that
    // unit alone would leave it held next to the other, so both go, at each
    // point, in register order.
    BasicBlock* entry = block("entry");
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* pair = builder.create(getMCIDByUOp(GFX::v_mov_b64, kRaTestArch));
    pair->addDestReg(StinkyRegister("v", 4, 2));
    pair->addSrcReg(StinkyRegister(0));
    const StinkyInstruction* x = vMov(entry, 2);
    readLane(entry, 6, 2);
    StinkyInstruction* read = builder.create(getMCIDByUOp(GFX::v_cmp_eq_u64, kRaTestArch));
    read->addDestReg(StinkyRegister("s", 8, 1));
    read->addSrcReg(StinkyRegister("v", 4, 2));
    read->addSrcReg(StinkyRegister("v", 4, 2));
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SSAValueID low = idOf(pair);
    const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {low}}}), true);

    ASSERT_TRUE(split.ready()) << describeSplitPlan(split);
    EXPECT_EQ(split.indexes, std::vector<uint32_t>({4, 5}));
    ASSERT_EQ(split.points.size(), 2u);
    for (const SplitPoint& point : split.points)
        EXPECT_EQ(point.indexes, std::vector<uint32_t>({4, 5}));
    EXPECT_EQ(split.copies, 4u);
}

TEST_F(LiveRangeSplitTest, ALocalSplitNeedsAPointInsideTheBlock) {
    // x is the merge at the join of a diamond, live from the top of the join,
    // and y, made in the entry, holds the register it needs there. y would have
    // to be copied before the merge, which no point in the join comes before.
    BasicBlock* entry = block("entry");
    BasicBlock* left = block("left");
    BasicBlock* right = block("right");
    BasicBlock* join = block("join");
    func->addEdge(entry, left);
    func->addEdge(entry, right);
    func->addEdge(left, join);
    func->addEdge(right, join);
    const StinkyInstruction* y = vMov(entry, 3);
    vMov(left, 2);
    vMov(right, 2);
    readLane(join, 4, 2);
    readLane(join, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    SSAValueID merge = kInvalidSSAValueID;
    for (const SSABlockArgument& argument : join->ssaArguments()) {
        if (argument.value != nullptr && argument.value->hasPhysicalBinding() &&
            argument.value->physical().idx == 2)
            merge = argument.value->valueId();
    }
    ASSERT_NE(merge, kInvalidSSAValueID);
    const SplitPlan split = planWith(setup, adviceFor(merge, {{0, {idOf(y)}}}), true);

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Local);
    EXPECT_FALSE(split.ready());
    EXPECT_TRUE(contains(split.refusal, "meet from the top of ^join, so no copy in it parts them"))
        << split.refusal;
}

TEST_F(LiveRangeSplitTest, ALocalCopyWaitsForTheLoadItCopies) {
    // y is loaded and only read after x's life, so a copy before x would read
    // the register before any wait for the load.
    BasicBlock* entry = block("entry");
    dsLoad(entry, /*dest=*/3, /*addr=*/0);
    const StinkyInstruction* y = instructionsOf(entry).back();
    const StinkyInstruction* x = vMov(entry, 2);
    readLane(entry, 4, 2);
    readLane(entry, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}}), true);

    EXPECT_FALSE(split.ready()) << describeSplitPlan(split);
    EXPECT_TRUE(contains(split.refusal,
                         "may still be arriving from memory (ds_load_b32) where a "
                         "copy in ^entry would read it"))
        << split.refusal;
}

TEST_F(LiveRangeSplitTest, ALocalCopyOfAMergeAsksWhatReachesIt) {
    // b is the loop's merge of v3, read only after x in the loop, so the copy
    // before x is its first read there. Every definition that reaches b is a
    // VALU's, so it is there, and the copy is made. With a load from LDS among
    // them, the copy could read the register before the load's wait.
    for (const bool load : {false, true}) {
        func = std::make_unique<Function>("kernel");
        setFunctionArch(*func, kRaTestArch);
        BasicBlock* entry = block("entry");
        BasicBlock* loop = block("loop");
        BasicBlock* exit = block("exit");
        func->addEdge(entry, loop);
        func->addEdge(loop, loop);
        func->addEdge(loop, exit);
        if (load)
            dsLoad(entry, /*dest=*/3, /*addr=*/0);
        else
            vMov(entry, 3);
        const StinkyInstruction* x = vMov(loop, 2);
        readLane(loop, 4, 2);
        createVAddInBlock(loop, kRaTestArch, 3, 3, 3);
        readLane(exit, 5, 3);
        ASSERT_TRUE(liftForAllocation(*func));
        AllocationSetup setup(*func);
        SSAValueID merge = kInvalidSSAValueID;
        for (const SSABlockArgument& argument : loop->ssaArguments()) {
            if (argument.value != nullptr && argument.value->hasPhysicalBinding() &&
                argument.value->physical().idx == 3)
                merge = argument.value->valueId();
        }
        ASSERT_NE(merge, kInvalidSSAValueID);
        const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {merge}}}), true);

        ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
        EXPECT_EQ(*split.kind, SplitKind::Local);
        EXPECT_EQ(split.ready(), !load) << describeSplitPlan(split);
        if (load) {
            EXPECT_TRUE(contains(split.refusal, "is a merge whose inputs may still be arriving"))
                << split.refusal;
        } else {
            EXPECT_EQ(split.indexes, std::vector<uint32_t>({3}));
        }
    }
}

TEST_F(LiveRangeSplitTest, ALocalCopyIsNotPlacedUnderANarrowedEXEC) {
    // The copy before x would move only the lanes EXEC enables.
    BasicBlock* entry = block("entry");
    const StinkyInstruction* y = vMov(entry, 3);
    narrowExec(entry);
    const StinkyInstruction* x = vMov(entry, 2);
    readLane(entry, 4, 2);
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* restore = builder.create(getMCIDByUOp(GFX::s_mov_b32, kRaTestArch));
    restore->addDestReg(StinkyRegister::getEXECRegister(32));
    restore->addSrcReg(StinkyRegister(-1));
    readLane(entry, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}}), true);

    EXPECT_FALSE(split.ready()) << describeSplitPlan(split);
    EXPECT_TRUE(contains(split.refusal, "would be under a narrowed EXEC")) << split.refusal;
}

TEST_F(LiveRangeSplitTest, ALocalCopyIsNotPlacedBeforeTheWriteThatRestoresEXEC) {
    // x is defined under the full mask and last read inside the span, so the
    // copy of y after the meeting goes before the write that restores EXEC,
    // where the mask is still narrow.
    BasicBlock* entry = block("entry");
    const StinkyInstruction* y = vMov(entry, 3);
    const StinkyInstruction* x = vMov(entry, 2);
    narrowExec(entry);
    readLane(entry, 4, 2);
    restoreExec(entry);
    readLane(entry, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}}), true);

    EXPECT_FALSE(split.ready()) << describeSplitPlan(split);
    EXPECT_TRUE(contains(split.refusal, "would be under a narrowed EXEC")) << split.refusal;
}

TEST_F(LiveRangeSplitTest, ALocalCopyIsNotPlacedBeforeAWriteThatNarrowsEXECFurther) {
    // The same, with the copy's place at a write that opens a span inside the
    // first one.
    BasicBlock* entry = block("entry");
    const StinkyInstruction* y = vMov(entry, 3);
    const StinkyInstruction* x = vMov(entry, 2);
    narrowExec(entry);
    readLane(entry, 4, 2);
    narrowExec(entry);
    restoreExec(entry);
    restoreExec(entry);
    readLane(entry, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}}), true);

    EXPECT_FALSE(split.ready()) << describeSplitPlan(split);
    EXPECT_TRUE(contains(split.refusal, "would be under a narrowed EXEC")) << split.refusal;
}

TEST_F(LiveRangeSplitTest, ALocalSplitAfterASpanClosesIsPlaced) {
    // A span earlier in the block leaves the mask full again by the meeting, so
    // both copies of y run under it.
    BasicBlock* entry = block("entry");
    const StinkyInstruction* y = vMov(entry, 3);
    narrowExec(entry);
    vMov(entry, 8);
    restoreExec(entry);
    const StinkyInstruction* x = vMov(entry, 2);
    readLane(entry, 4, 2);
    readLane(entry, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}}), true);

    EXPECT_TRUE(split.ready()) << describeSplitPlan(split);
    EXPECT_EQ(split.where, entry);
}

TEST_F(LiveRangeSplitTest, APointThatCopiesNothingDoesNotRefuseALocalSplit) {
    // The add reads x late, so x outlives y, which dies there, by the add's
    // write. The point after their meeting is the read after the add, under the
    // narrowed EXEC, but x is not live there: it copies nothing, so only the
    // copy of x before y is planned.
    BasicBlock* entry = block("entry");
    const StinkyInstruction* x = vMov(entry, 0);
    const StinkyInstruction* y = vMov(entry, 1);
    narrowExec(entry);
    createVAddInBlock(entry, kRaTestArch, 5, 0, 1);
    readLane(entry, 4, 5);
    restoreExec(entry);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {},
                          AllocationRules({addReadsLate()}));
    const SplitPlan split =
        planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}, {2, {}}}), /*splitAll=*/true);

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Local);
    EXPECT_TRUE(split.ready()) << describeSplitPlan(split);
    ASSERT_EQ(split.points.size(), 1u) << describeSplitPlan(split);
    EXPECT_EQ(split.points.front().before, y);
}

TEST_F(LiveRangeSplitTest, AnAdviceWithACeilingIsCappedWhicheverPhaseRefusedIt) {
    // greedy-compact-freedom refuses a capped block in its queue, as if by
    // pressure. The ceiling still says what confines it, so the plan names it
    // and, outside split=all, the use split that would lift the cap.
    BasicBlock* entry = block("entry");
    const StinkyInstruction* y = vMov(entry, 3);
    const StinkyInstruction* x = vMov(entry, 2);
    readLane(entry, 4, 2);
    readLane(entry, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    SplitAdvice advice = adviceFor(idOf(x), {{0, {idOf(y)}}});
    advice.ceiling = 255;
    const SplitPlan split = planWith(setup, advice);

    EXPECT_TRUE(contains(split.subject, "(1 unit, capped at v255)")) << split.subject;
    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Use) << describeSplitPlan(split);
}

TEST_F(LiveRangeSplitTest, ALocalCopyDoesNotSeparateAnSGetpcFromTheInstructionAfterIt) {
    // The copy of y before x would follow the s_getpc_b64 directly, where a
    // long branch's s_add_i32 takes the PC it returns as its own address.
    BasicBlock* entry = block("entry");
    const StinkyInstruction* y = vMov(entry, 3);
    getPc(entry);
    const StinkyInstruction* x = vMov(entry, 2);
    readLane(entry, 4, 2);
    readLane(entry, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}}), true);

    EXPECT_FALSE(split.ready()) << describeSplitPlan(split);
    EXPECT_TRUE(contains(split.refusal,
                         "a copy in ^entry would separate an s_getpc_b64 from the instruction "
                         "after it"))
        << split.refusal;
}

TEST_F(LiveRangeSplitTest, ALocalCopyAnInstructionAfterAnSGetpcIsPlaced) {
    // One instruction further on, the copy leaves the s_getpc_b64 and the
    // instruction after it together.
    BasicBlock* entry = block("entry");
    const StinkyInstruction* y = vMov(entry, 3);
    getPc(entry);
    vMov(entry, 8);
    const StinkyInstruction* x = vMov(entry, 2);
    readLane(entry, 4, 2);
    readLane(entry, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}}), true);

    EXPECT_TRUE(split.ready()) << describeSplitPlan(split);
    EXPECT_EQ(split.where, entry);
}

TEST_F(LiveRangeSplitTest, AMergeSplitDoesNotSeparateAnSGetpcFromTheInstructionAfterIt) {
    // The tie of AMergeSplitFreesTheRegisterATieTakesAway, with the entry
    // ending in an s_getpc_b64: the copy that goes last in it would come
    // between the s_getpc_b64 and the loop's first instruction.
    buildLoopAfterEntry();
    getPc(func->getEntryBlock());
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}));

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_FALSE(split.ready());
    EXPECT_TRUE(split.mergeRefused);
    EXPECT_TRUE(contains(split.refusal,
                         "a merge split of v2 at the end of ^entry is refused: a copy there would "
                         "separate an s_getpc_b64 from the instruction after it"))
        << split.refusal;
}

TEST_F(LiveRangeSplitTest, ALocalCopyIsNotPlacedInsideAnSClause) {
    // The copy of y goes just before x. An s_clause 1 covers the two
    // instructions after it, x among them, so the copy would break the clause;
    // an s_clause 0 covers only the one before x, and the copy follows it.
    for (const int count : {1, 0}) {
        func = std::make_unique<Function>("kernel");
        setFunctionArch(*func, kRaTestArch);
        BasicBlock* entry = block("entry");
        const StinkyInstruction* y = vMov(entry, 3);
        clause(entry, count);
        vMov(entry, 8);
        const StinkyInstruction* x = vMov(entry, 2);
        readLane(entry, 4, 2);
        readLane(entry, 5, 3);
        ASSERT_TRUE(liftForAllocation(*func));
        AllocationSetup setup(*func);
        const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}}), true);

        if (count == 1) {
            EXPECT_FALSE(split.ready()) << describeSplitPlan(split);
            EXPECT_TRUE(contains(split.refusal, "a copy in ^entry would be inside an s_clause"))
                << split.refusal;
        } else {
            ASSERT_TRUE(split.ready()) << describeSplitPlan(split);
            EXPECT_EQ(split.points.front().before, x);
        }
    }
}

TEST_F(LiveRangeSplitTest, AMergeSplitIsNotPlacedInsideAnSClause) {
    // The tie of AMergeSplitFreesTheRegisterATieTakesAway, with an s_clause
    // last in the entry. It covers the first instructions of the loop the
    // entry falls through to, so the copy that goes last in the entry would
    // be inside it.
    buildLoopAfterEntry();
    clause(func->getEntryBlock(), 1);
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}));

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_FALSE(split.ready());
    EXPECT_TRUE(split.mergeRefused);
    EXPECT_TRUE(contains(split.refusal,
                         "a merge split of v2 at the end of ^entry is refused: the end of ^entry "
                         "is inside an s_clause"))
        << split.refusal;
}

TEST_F(LiveRangeSplitTest, TheNextBaseDecidesWhenTheClosestNeedsTwoKinds) {
    // x lives from the entry into the next block. At the closest base it is
    // held by y in the entry and by z in the next block, so no one kind moves
    // both. At the next base only y holds it, and a local split in the entry
    // moves y.
    BasicBlock* entry = block("entry");
    BasicBlock* next = block("next");
    func->addEdge(entry, next);
    const StinkyInstruction* x = vMov(entry, 2);
    const StinkyInstruction* y = vMov(entry, 3);
    readLane(entry, 4, 3);
    const StinkyInstruction* z = vMov(next, 5);
    readLane(next, 6, 5);
    readLane(next, 7, 2);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SplitPlan split =
        planWith(setup, adviceFor(idOf(x), {{0, {idOf(y), idOf(z)}}, {1, {idOf(y)}}}));

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Local);
    EXPECT_EQ(split.where, entry);
    EXPECT_DOUBLE_EQ(split.cost, 2.0);

    const SplitPlan closestOnly = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y), idOf(z)}}}));
    EXPECT_FALSE(closestOnly.kind.has_value()) << describeSplitPlan(closestOnly);
    EXPECT_TRUE(contains(closestOnly.refusal, "no kind of split reaches it"))
        << closestOnly.refusal;
}

TEST_F(LiveRangeSplitTest, ABlockEndingWithEXECNarrowedRefusesTheSplit) {
    // A copy moves only the lanes EXEC enables. Past a block that leaves EXEC
    // narrowed nothing says which those are, so no copy is planned anywhere.
    narrowExec(buildLoopAfterEntry());
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}));

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_FALSE(split.ready());
    EXPECT_TRUE(contains(split.refusal, "^exit ends with EXEC narrowed")) << split.refusal;
}

TEST_F(LiveRangeSplitTest, AnInputTiedToItsMergeAnotherWayIsNotSplitByAMerge) {
    // A rule ties x to the loop's own value of v2. Copying x at the edge leaves
    // that tie, so the web keeps x and no merge split frees a base. A local
    // split of the web around a value fixed where it is still reaches it.
    buildLoopAfterEntry();
    const SplitPlan split = plan(AllocationRules({pinBelow(2), tieWritesOfV2()}));

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Local);
    EXPECT_FALSE(split.mergeRefused);
    EXPECT_EQ(split.indexes, std::vector<uint32_t>({2})) << describeSplitPlan(split);
}

TEST_F(LiveRangeSplitTest, OnlyPinnedBlockersLeaveNothingToSplit) {
    // No merge, and both registers x could take are held by values that cannot
    // move while x is live.
    BasicBlock* entry = block("entry");
    vMov(entry, 2);
    vMov(entry, 0);
    vMov(entry, 1);
    readLane(entry, 4, 0);
    readLane(entry, 5, 1);
    readLane(entry, 6, 2);
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}));

    EXPECT_FALSE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_TRUE(contains(split.refusal, "held by a value that cannot move")) << split.refusal;
    EXPECT_TRUE(contains(describeSplitPlan(split), ": no split, because ")) << split.refusal;
}

TEST_F(LiveRangeSplitTest, TheAdviceKeepsEveryBaseClosestFirst) {
    // Ten registers, each held while x is live: v0 to v8 by values fixed there
    // and read one after another from v8 down, and v9 by a value made in v19
    // that could move. x is the lightest, so it is the one refused. Every base
    // is advised: the one only a movable value holds first, then the others by
    // how long each holder meets x.
    BasicBlock* entry = block("entry");
    vMov(entry, 20);
    for (int vgpr = 0; vgpr < 9; ++vgpr) vMov(entry, vgpr);
    vMov(entry, 19);
    for (int vgpr = 8; vgpr >= 0; --vgpr) readLane(entry, 10 + vgpr, vgpr);
    readLane(entry, 9, 19);
    readLane(entry, 20, 20);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {},
                          AllocationRules({pinBelow(10)}));
    setup.target().reserve(RegType::V, 10, setup.target().indexCount(RegType::V) - 10);
    const SplitAdvice advice = adviceAfterRefusal(setup);

    ASSERT_EQ(advice.members.size(), 1u);
    std::vector<uint32_t> bases;
    for (const SplitAdvice::Base& base : advice.bases) bases.push_back(base.base);
    EXPECT_EQ(bases, std::vector<uint32_t>({9, 8, 7, 6, 5, 4, 3, 2, 1, 0}));
    for (const SplitAdvice::Base& base : advice.bases) {
        ASSERT_EQ(base.blockers.size(), 1u) << "base " << base.base;
        EXPECT_EQ(base.blockers.front().pinned, base.base != 9) << "base " << base.base;
    }
}

TEST_F(LiveRangeSplitTest, ABaseHeldByAValueThatCannotMoveIsFreedByNoSplit) {
    // Both registers x could take are held for a while by a value that cannot
    // move, and one of them later by a value that could. Moving that value
    // still leaves its register held, so no split reaches x.
    BasicBlock* entry = block("entry");
    vMov(entry, 2);
    vMov(entry, 0);
    vMov(entry, 1);
    readLane(entry, 4, 0);
    readLane(entry, 5, 1);
    vMov(entry, 3);
    readLane(entry, 6, 3);
    readLane(entry, 7, 2);
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}));

    EXPECT_FALSE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_TRUE(contains(split.refusal, "held by a value that cannot move")) << split.refusal;
}

TEST_F(LiveRangeSplitTest, AMergeSplitIsFoundAtWhicheverBaseItFrees) {
    // The tie across the edge in ten registers. In the loop, values fixed in v0
    // to v8 are each live for one instruction; in the entry, one fixed in v9 is
    // live for longer. So v9 comes last by every measure of closeness, and it
    // is the only base a copy at the end of the entry frees.
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(loop, loop);
    func->addEdge(loop, exit);
    vMov(entry, 20);
    vMov(entry, 9);
    for (int sgpr = 10; sgpr < 14; ++sgpr) readLane(entry, sgpr, 20);
    readLane(entry, 4, 9);
    for (int vgpr = 0; vgpr < 9; ++vgpr) {
        vMov(loop, vgpr);
        readLane(loop, 14 + vgpr, vgpr);
    }
    createVAddInBlock(loop, kRaTestArch, 20, 20, 20);
    readLane(exit, 6, 20);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {},
                          AllocationRules({pinBelow(10)}));
    setup.target().reserve(RegType::V, 10, setup.target().indexCount(RegType::V) - 10);
    const SplitPlan split = planAfterRefusal(setup);

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Merge);
    EXPECT_TRUE(split.ready()) << describeSplitPlan(split);
    EXPECT_EQ(split.indexes, std::vector<uint32_t>({20}));
    ASSERT_EQ(split.points.size(), 1u);
    EXPECT_EQ(split.points.front().block->getLabel(), "entry");
}

TEST_F(LiveRangeSplitTest, ACappedRefusalNamesAUseSplit) {
    // Two scale pairs need four registers of the first bank and two are left.
    // A use split would copy each capped piece down just before its read; it is
    // named, not built.
    BasicBlock* entry = block("entry");
    for (int base : {130, 131, 140, 141}) vMov(entry, base);
    AsmIRBuilder builder(*entry, kRaTestArch);
    StinkyInstruction* wmma =
        builder.create(getMCIDByUOp(GFX::v_wmma_scale16_f32_16x16x128_f8f6f4, kRaTestArch));
    wmma->addDestReg(StinkyRegister("v", 100, 8));
    wmma->addSrcReg(StinkyRegister("v", 300, 8));
    wmma->addSrcReg(StinkyRegister("v", 320, 8));
    wmma->addSrcReg(StinkyRegister(0));
    wmma->addSrcReg(StinkyRegister("v", 130, 2));
    wmma->addSrcReg(StinkyRegister("v", 140, 2));
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func, RegClassSet::only(RegType::V));
    setup.target().reserve(RegType::V, /*first=*/0, /*count=*/251);
    setup.target().reserve(RegType::V, /*first=*/253, /*count=*/3);
    const SplitPlan split = planAfterRefusal(setup);

    ASSERT_TRUE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_EQ(*split.kind, SplitKind::Use);
    EXPECT_EQ(split.refusal, "use splits are not built yet");
    EXPECT_TRUE(contains(split.subject, "capped at v" + std::to_string(kVgprBankSize - 1)))
        << split.subject;
}

TEST_F(LiveRangeSplitTest, AMergeSplitsCopyIsNotSplitAgain) {
    // The merge's input from the entry is a move of v2 to itself, made right
    // after x, so it is the value the web holds through the value in v1.
    // Copying it at the end of the entry would free v1, and the planner says
    // so, unless the move is a merge split's copy already: then the plan is of
    // another kind.
    const auto build = [this](bool tagged) {
        func = std::make_unique<Function>("kernel");
        setFunctionArch(*func, kRaTestArch);
        BasicBlock* entry = block("entry");
        BasicBlock* loop = block("loop");
        BasicBlock* exit = block("exit");
        func->addEdge(entry, loop);
        func->addEdge(loop, loop);
        func->addEdge(loop, exit);
        vMov(entry, 2);
        AsmIRBuilder builder(*entry, kRaTestArch);
        StinkyInstruction* copy = builder.create(getMCIDByUOp(GFX::v_mov_b32, kRaTestArch));
        copy->addDestReg(StinkyRegister("v", 2, 1));
        copy->addSrcReg(StinkyRegister("v", 2, 1));
        if (tagged) {
            copy->addModifier<SplitCopyData>(
                SplitCopyData{/*round=*/1, /*plan=*/0, static_cast<uint8_t>(SplitKind::Merge)});
        }
        vMov(entry, 1);
        readLane(entry, 4, 1);
        vMov(loop, 0);
        readLane(loop, 5, 0);
        createVAddInBlock(loop, kRaTestArch, 2, 2, 2);
        readLane(exit, 6, 2);
    };

    build(/*tagged=*/false);
    const SplitPlan plain = plan(AllocationRules({pinBelow(2)}));
    ASSERT_TRUE(plain.ready()) << describeSplitPlan(plain);

    build(/*tagged=*/true);
    const SplitPlan again = plan(AllocationRules({pinBelow(2)}));
    ASSERT_TRUE(again.kind.has_value()) << describeSplitPlan(again);
    EXPECT_NE(*again.kind, SplitKind::Merge) << describeSplitPlan(again);
}

TEST_F(LiveRangeSplitTest, InsertingAndErasingTheCopiesGivesTheProgramBack) {
    // A split copy is a move to itself in the producer's numbering, so the
    // program with it computes what it did without, and erasing it undoes it.
    buildLoopAfterEntry();
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}));
    ASSERT_TRUE(split.ready()) << describeSplitPlan(split);
    func->clearAttachedSSA();
    const std::string before = physicalIR(*func);

    EXPECT_EQ(insertSplitCopies(*func, {split}, /*round=*/1), 1u);
    EXPECT_TRUE(hasSplitCopies(*func));
    const std::string withCopy = physicalIR(*func);
    EXPECT_NE(withCopy, before);
    EXPECT_TRUE(contains(withCopy, "v2 = \"st.v_mov_b32\"(v2)")) << withCopy;
    const std::map<std::pair<uint32_t, uint32_t>, size_t> copies = splitCopiesByPlan(*func);
    ASSERT_EQ(copies.size(), 1u);
    EXPECT_EQ(copies.begin()->first, std::make_pair(1u, 0u));

    EXPECT_EQ(eraseSplitCopies(*func), 1u);
    EXPECT_FALSE(hasSplitCopies(*func));
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(LiveRangeSplitTest, APlanForTheCopiesAnEarlierRoundMadeIsTheSameSplit) {
    // The next round's plan may name the copy the first round put in front of
    // a place; passed over, the place is the first round's.
    BasicBlock* entry = block("entry");
    const StinkyInstruction* y = vMov(entry, 3);
    const StinkyInstruction* x = vMov(entry, 2);
    readLane(entry, 4, 2);
    readLane(entry, 5, 3);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SplitPlan first = planWith(setup, adviceFor(idOf(x), {{0, {idOf(y)}}}), true);
    ASSERT_TRUE(first.ready()) << describeSplitPlan(first);
    ASSERT_EQ(first.points.front().before, x);
    func->clearAttachedSSA();
    ASSERT_GT(insertSplitCopies(*func, {first}, /*round=*/1), 0u);

    // The copy now just before x, and the read just after it.
    const IRBase* copy = nullptr;
    const IRBase* afterX = nullptr;
    bool reachedX = false;
    for (const IRBase& ir : *entry) {
        if (reachedX) {
            afterX = &ir;
            break;
        }
        reachedX = &ir == x;
        if (!reachedX) copy = &ir;
    }
    const auto* copied = dyn_cast<StinkyInstruction>(copy);
    ASSERT_NE(copied, nullptr);
    ASSERT_NE(copied->getModifier<SplitCopyData>(), nullptr);
    ASSERT_NE(afterX, nullptr);

    SplitPlan again = first;
    again.points.front().before = copy;
    EXPECT_TRUE(sameSplit(first, again));

    SplitPlan otherRegister = first;
    otherRegister.points.front().indexes = {7};
    EXPECT_FALSE(sameSplit(first, otherRegister));
    SplitPlan otherPlace = first;
    otherPlace.points.front().before = afterX;
    EXPECT_FALSE(sameSplit(first, otherPlace));
}

TEST_F(LiveRangeSplitTest, ABaseNothingHoldsNamesNoSplit) {
    // The greedy writes no such base, but the advice is a plain struct: a base
    // without blockers frees nothing, so no kind of split reaches it.
    BasicBlock* entry = block("entry");
    const StinkyInstruction* x = vMov(entry, 2);
    readLane(entry, 4, 2);
    ASSERT_TRUE(liftForAllocation(*func));
    AllocationSetup setup(*func);
    const SplitPlan split = planWith(setup, adviceFor(idOf(x), {{1, {}}}), true);

    EXPECT_FALSE(split.kind.has_value()) << describeSplitPlan(split);
    EXPECT_FALSE(split.ready());
}

TEST_F(LiveRangeSplitTest, OnePlanPerBlockTakesALaterPlanOnlyWhenTheFirstCannotBeMade) {
    BasicBlock* entry = block("entry");
    const auto planFor = [entry](const std::string& subject, bool ready, uint32_t copies) {
        SplitPlan plan;
        plan.kind = SplitKind::Local;
        plan.subject = subject;
        plan.copies = copies;
        if (ready)
            plan.points.push_back({entry, nullptr, {copies}});
        else
            plan.refusal = "not built";
        return plan;
    };
    const std::vector<SplitPlan> kept =
        onePlanPerBlock({planFor("%1", false, 1), planFor("%2", true, 2), planFor("%1", true, 3),
                         planFor("%1", true, 4), planFor("%2", false, 5)});

    ASSERT_EQ(kept.size(), 2u);
    EXPECT_EQ(kept[0].subject, "%1");
    EXPECT_EQ(kept[0].copies, 3u);
    EXPECT_EQ(kept[1].subject, "%2");
    EXPECT_EQ(kept[1].copies, 2u);
}

TEST_F(LiveRangeSplitTest, AColouringThatKeepsTheRegisterLeavesNoCopy) {
    // Coloured as the producer had it, the copy reads and writes one register
    // and runs for nothing, so it is erased after destruction.
    buildLoopAfterEntry();
    const SplitPlan split = plan(AllocationRules({pinBelow(2)}));
    ASSERT_TRUE(split.ready()) << describeSplitPlan(split);
    func->clearAttachedSSA();
    const std::string before = physicalIR(*func);
    ASSERT_EQ(insertSplitCopies(*func, {split}, /*round=*/1), 1u);
    ASSERT_TRUE(liftForAllocation(*func));

    const SSADestructionResult destroyed = destroyAttachedSSA(*func, createLegacyColoring(*func));
    ASSERT_TRUE(destroyed.ok()) << destroyed.toString();
    EXPECT_EQ(eraseIdentitySplitCopies(*func), 1u);
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(LiveRangeSplitTest, ATuplesCopiesGoInTogetherInRegisterOrder) {
    // A pair, so its two units are one value to a later read. They leave the
    // web together, by two copies at one point, and stay a pair after them.
    buildPairTieAcrossTheEdge();
    ASSERT_TRUE(liftForAllocation(*func));

    AllocationSetup setup(*func, RegClassSet::only(RegType::V), {},
                          AllocationRules({pinBelow(4), evenPairs()}));
    setup.target().reserve(RegType::V, 4, setup.target().indexCount(RegType::V) - 4);
    const SplitPlan split = planAfterRefusal(setup);
    ASSERT_TRUE(split.ready()) << describeSplitPlan(split);
    EXPECT_EQ(split.indexes, std::vector<uint32_t>({4, 5}));
    EXPECT_EQ(split.copies, 2u);
    EXPECT_DOUBLE_EQ(split.cost, 2.0);

    func->clearAttachedSSA();
    ASSERT_EQ(insertSplitCopies(*func, {split}, /*round=*/1), 2u);
    const std::string copied = physicalIR(*func);
    const size_t first = copied.find("v4 = \"st.v_mov_b32\"(v4)");
    const size_t second = copied.find("v5 = \"st.v_mov_b32\"(v5)");
    ASSERT_NE(first, std::string::npos) << copied;
    ASSERT_NE(second, std::string::npos) << copied;
    EXPECT_LT(first, second);
    EXPECT_LT(second, copied.find("^loop:"));
}

// ---------------------------------------------------------------------------
// The rounds, through allocateRegisters, the driver the pass runs
// ---------------------------------------------------------------------------

TEST_F(LiveRangeSplitTest, WithoutSplittingTheTieIsRefused) {
    ScopedArchRules rules(fileOf(2));
    buildLoopAfterEntry();
    ASSERT_TRUE(liftForAllocation(*func));

    CompactingGreedyAllocator allocator;
    const Expected<AllocationResult> result =
        allocateRegisters(*func, allocator, splitting(RegisterAllocationOptions::Split::Off));
    ASSERT_TRUE(result.hasError());
    EXPECT_TRUE(contains(result.getError(), "no v register is free")) << result.getError();
    EXPECT_FALSE(contains(result.getError(), "split:")) << result.getError();
}

TEST_F(LiveRangeSplitTest, AMergeSplitColoursTheTie) {
    // One round: the copy goes in, the lift cuts x from the merge, and the
    // colouring that comes out is verified and applied. x stays in v0, where
    // it has room, and the copy moves it to v1 for the loop. As the pass does,
    // allocateRegisters leaves the copy it kept an ordinary move.
    ScopedArchRules rules(fileOf(2));
    buildLoopAfterEntry();
    ASSERT_TRUE(liftForAllocation(*func));

    CompactingGreedyAllocator allocator;
    const Expected<AllocationResult> result = allocateRegisters(*func, allocator, splitting());
    ASSERT_TRUE(result.hasValue()) << result.getError();
    EXPECT_FALSE(func->hasAttachedSSA());
    const std::string ir = physicalIR(*func);
    EXPECT_TRUE(contains(ir, "v1 = \"st.v_mov_b32\"(v0)")) << ir;
    EXPECT_EQ(registerMoves(*func), 1u) << ir;
    EXPECT_FALSE(hasSplitCopies(*func));
}

TEST_F(LiveRangeSplitTest, TwoTiesAreSplitOneRoundEach) {
    // The first round splits one tie, its colouring stops at the other, and
    // the second round splits that one and colours.
    ScopedArchRules rules(fileOf(2));
    buildTwoTies();
    ASSERT_TRUE(liftForAllocation(*func));

    CompactingGreedyAllocator allocator;
    RegisterAllocationOptions options = splitting();
    options.report = true;
    std::string report;
    const Expected<AllocationResult> result = allocateRegisters(*func, allocator, options, &report);
    ASSERT_TRUE(result.hasValue()) << result.getError();
    EXPECT_TRUE(contains(report, "\nsplit[rounds=2 copies=2 kept=2 merge=2]")) << report;
    EXPECT_TRUE(contains(report, "\n  round 1: ")) << report;
    EXPECT_TRUE(contains(report, "\n  round 2: ")) << report;
    EXPECT_TRUE(contains(report, "at the end of ^entry")) << report;
    EXPECT_TRUE(contains(report, "at the end of ^middle")) << report;
    EXPECT_EQ(registerMoves(*func), 2u) << physicalIR(*func);
    EXPECT_FALSE(hasSplitCopies(*func));
}

TEST_F(LiveRangeSplitTest, ASplitPastTheCopyBudgetStopsTheRounds) {
    // splitCopies=1: round 1 spends the one copy on the tie before ^second, so
    // the split of the other, which would take a second, is not made, and the
    // rounds stop there. The copy goes, and the first refusal stands.
    ScopedArchRules rules(fileOf(2));
    buildTwoTies();
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = splitting();
    options.splitCopies = 1;
    const std::string text = runPassCapturingRemarks(options);

    EXPECT_TRUE(contains(text,
                         "split: tried 1 round(s) and 1 copy, then the splits left would take "
                         "more than 1 copy; the copies are removed"))
        << text;
    EXPECT_TRUE(contains(text,
                         "split in round 1: %1 (1 unit): merge split of v2 at the end of "
                         "^middle, 1 copy, cost 1; undone"))
        << text;
    EXPECT_TRUE(contains(text,
                         "at the end of ^entry, 1 copy, cost 1; its copies would take the "
                         "total past 1 copy"))
        << text;
    EXPECT_TRUE(func->hasAttachedSSA()) << "nothing was applied";
    EXPECT_FALSE(hasSplitCopies(*func));
}

TEST_F(LiveRangeSplitTest, ASplitTheLastRoundPlansHasNoRoundLeft) {
    // splitRounds=1: round 1 splits the tie before ^second, and the refusal
    // that follows plans the other, which no round is left to make.
    ScopedArchRules rules(fileOf(2));
    buildTwoTies();
    ASSERT_TRUE(liftForAllocation(*func));

    RegisterAllocationOptions options = splitting();
    options.splitRounds = 1;
    const std::string text = runPassCapturingRemarks(options);

    EXPECT_TRUE(contains(text,
                         "split: tried 1 round(s) and 1 copy, then no round coloured it; the "
                         "copies are removed"))
        << text;
    EXPECT_TRUE(contains(text,
                         "split in round 1: %1 (1 unit): merge split of v2 at the end of "
                         "^middle, 1 copy, cost 1; undone"))
        << text;
    EXPECT_TRUE(contains(text, "at the end of ^entry, 1 copy, cost 1; no round is left to make it"))
        << text;
    EXPECT_TRUE(func->hasAttachedSSA()) << "nothing was applied";
    EXPECT_FALSE(hasSplitCopies(*func));
}

TEST_F(LiveRangeSplitTest, ASplitTwoPlansOfOneRoundMakeIsMadeOnce) {
    // Both allocators of the chain refuse the tie, and the second says its
    // block is capped, so the two refusals are two blocks to plan, with one
    // split between them. Round 1 makes it once and says the other plan would
    // have made it again; the colouring after it keeps the copy.
    ScopedArchRules rules(fileOf(2));
    buildLoopAfterEntry();
    ASSERT_TRUE(liftForAllocation(*func));
    AllocatorRegistry::registerAllAllocators();
    AllocatorRegistry::registerAllocator("test-greedy-capped-in-its-advice", [] {
        return std::make_unique<GreedyCappedInItsAdvice>();
    });

    RegisterAllocationOptions options = splitting();
    options.allocator = "greedy-compact+test-greedy-capped-in-its-advice";
    const std::string text = runPassCapturingRemarks(options, nullptr);

    EXPECT_TRUE(contains(text,
                         "(1 unit): merge split of v2 at the end of ^entry, 1 copy, cost 1; "
                         "kept 1"))
        << text;
    EXPECT_TRUE(contains(text,
                         "did not split %1 (1 unit, capped at v255): merge split of v2 at "
                         "the end of ^entry, 1 copy, cost 1; another plan of this round "
                         "makes the same split"))
        << text;
}

TEST_F(LiveRangeSplitTest, ARoundRefusedWithoutAPlanSaysWhatRefusedIt) {
    // Round 1 splits the tie, and its colouring is refused for a reason that
    // names no block, so nothing is planned and the rounds stop. That refusal
    // is the only account of why round 1 failed, so it follows the split line.
    ScopedArchRules rules(fileOf(2));
    buildLoopAfterEntry();
    ASSERT_TRUE(liftForAllocation(*func));

    RefusesTheRoundUnplanned allocator;
    const Expected<AllocationResult> result = allocateRegisters(*func, allocator, splitting());
    ASSERT_TRUE(result.hasError());
    EXPECT_TRUE(contains(result.getError(),
                         "\n  split: tried 1 round(s) and 1 copy, then no split the refusals name "
                         "is built and allowed; the copies are removed\n  round 1: refused "
                         "without naming a block"))
        << result.getError();
    EXPECT_FALSE(hasSplitCopies(*func));
}

TEST_F(LiveRangeSplitTest, TheSplitLinesAreOnlyInAReportThatWasAskedFor) {
    // The symbol sync warns whatever the options ask; the split lines are part
    // of the report, so without one they are not given.
    ScopedArchRules rules(fileOf(2));
    buildLoopWithAStaleName();
    ASSERT_TRUE(liftForAllocation(*func));

    CompactingGreedyAllocator allocator;
    std::string report;
    const Expected<AllocationResult> result =
        allocateRegisters(*func, allocator, splitting(), &report);
    ASSERT_TRUE(result.hasValue()) << result.getError();
    EXPECT_TRUE(contains(report, "symbol sync: 1 operand(s)")) << report;
    EXPECT_FALSE(contains(report, "split[")) << report;
}

TEST_F(LiveRangeSplitTest, TheSplitLinesComeBeforeTheSymbolSyncWarnings) {
    ScopedArchRules rules(fileOf(2));
    buildLoopWithAStaleName();
    ASSERT_TRUE(liftForAllocation(*func));

    CompactingGreedyAllocator allocator;
    RegisterAllocationOptions options = splitting();
    options.report = true;
    std::string report;
    const Expected<AllocationResult> result = allocateRegisters(*func, allocator, options, &report);
    ASSERT_TRUE(result.hasValue()) << result.getError();
    const size_t split = report.find("\nsplit[rounds=1 copies=1 kept=1 merge=1]");
    const size_t sync = report.find("\nsymbol sync: 1 operand(s)");
    ASSERT_NE(split, std::string::npos) << report;
    ASSERT_NE(sync, std::string::npos) << report;
    EXPECT_LT(split, sync) << report;
}

TEST_F(LiveRangeSplitTest, NoRoundUnderSplitRoundsZeroSaysSo) {
    // Only the API can ask for no round, and the refusal says that is why
    // nothing was split.
    ScopedArchRules rules(fileOf(2));
    buildLoopAfterEntry();
    ASSERT_TRUE(liftForAllocation(*func));

    CompactingGreedyAllocator allocator;
    const Expected<AllocationResult> plain =
        allocateRegisters(*func, allocator, splitting(RegisterAllocationOptions::Split::Off));
    ASSERT_TRUE(plain.hasError());
    RegisterAllocationOptions none = splitting();
    none.splitRounds = 0;
    const Expected<AllocationResult> refused = allocateRegisters(*func, allocator, none);
    ASSERT_TRUE(refused.hasError());
    EXPECT_EQ(refused.getError(), plain.getError() + "\n  split: splitRounds=0 allows no round");
    EXPECT_TRUE(func->hasAttachedSSA());
}

TEST_F(LiveRangeSplitTest, TheCopiesThePassKeepsAreOrdinaryMoves) {
    // Once the pass is done, nothing marks the copy it kept as a split, so no
    // later pass, another allocation included, takes it for one to erase.
    ScopedArchRules rules(fileOf(2));
    buildLoopAfterEntry();
    ASSERT_TRUE(liftForAllocation(*func));

    PassContext passCtx;
    AnalysisManager am;
    registerAllAnalyses(am);
    createRegisterAllocationPass(splitting(), std::make_unique<CompactingGreedyAllocator>())
        ->run(*func, passCtx, am);

    EXPECT_FALSE(func->hasAttachedSSA());
    const std::string ir = physicalIR(*func);
    EXPECT_TRUE(contains(ir, "v1 = \"st.v_mov_b32\"(v0)")) << ir;
    EXPECT_FALSE(hasSplitCopies(*func));
}

TEST_F(LiveRangeSplitTest, GivingUpPutsTheProgramBackWithTheFirstRefusal) {
    // The split frees the merge's register, but x then has none of its own: a
    // value fixed in v0 is live in the entry as well. Nothing splits x again,
    // so the rounds stop, the copy goes, and the first refusal stands. The
    // function is lifted again as it was handed, unverified here.
    ScopedArchRules rules(fileOf(2));
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(loop, loop);
    func->addEdge(loop, exit);
    vMov(entry, 2);
    vMov(entry, 0);
    readLane(entry, 8, 0);
    vMov(entry, 1);
    readLane(entry, 4, 1);
    vMov(loop, 0);
    readLane(loop, 5, 0);
    createVAddInBlock(loop, kRaTestArch, 2, 2, 2);
    readLane(exit, 6, 2);
    const std::string before = physicalIR(*func);
    LiftAsmRegistersToSSAOptions unverified;
    unverified.verify = false;
    ASSERT_TRUE(liftAsmRegistersToAttachedSSA(*func, unverified).hasValue());

    CompactingGreedyAllocator allocator;
    const Expected<AllocationResult> plain =
        allocateRegisters(*func, allocator, splitting(RegisterAllocationOptions::Split::Off));
    ASSERT_TRUE(plain.hasError());
    const Expected<AllocationResult> split = allocateRegisters(*func, allocator, splitting());
    ASSERT_TRUE(split.hasError());
    EXPECT_EQ(split.getError(), plain.getError() +
                                    "\n  split: tried 1 round(s) and 1 copy, then no split the "
                                    "refusals name is built and allowed; the copies are removed");
    EXPECT_TRUE(func->hasAttachedSSA());
    EXPECT_FALSE(func->ssaArena().liftSettings().verify);
    EXPECT_FALSE(hasSplitCopies(*func));
    func->clearAttachedSSA();
    EXPECT_EQ(physicalIR(*func), before);
}

TEST_F(LiveRangeSplitTest, ALocalSplitColoursAValueAroundTheValuesFixedInItsWay) {
    // x lives through the whole entry, and values fixed in v0 and then in v1
    // hold each of the two registers for a while, so neither is free for all
    // of x. There is no merge to split. Under split=all a local split copies x
    // around the value in v0: x starts in v0, spends that value's life in v1,
    // and moves back into v0 once it has died.
    ScopedArchRules rules(fileOf(2));
    BasicBlock* entry = block("entry");
    vMov(entry, 2);
    vMov(entry, 0);
    readLane(entry, 8, 0);
    vMov(entry, 1);
    readLane(entry, 4, 1);
    readLane(entry, 6, 2);
    const std::string before = physicalIR(*func);
    ASSERT_TRUE(liftForAllocation(*func));

    CompactingGreedyAllocator allocator;
    const Expected<AllocationResult> merges = allocateRegisters(*func, allocator, splitting());
    ASSERT_TRUE(merges.hasError());
    EXPECT_TRUE(contains(merges.getError(), "no split the refusals name is built and allowed"))
        << merges.getError();
    EXPECT_FALSE(hasSplitCopies(*func));

    const Expected<AllocationResult> all =
        allocateRegisters(*func, allocator, splitting(RegisterAllocationOptions::Split::All));
    ASSERT_TRUE(all.hasValue()) << all.getError();
    const std::string ir = physicalIR(*func);
    const size_t in = ir.find("v1 = \"st.v_mov_b32\"(v0)");
    const size_t out = ir.find("v0 = \"st.v_mov_b32\"(v1)");
    ASSERT_NE(in, std::string::npos) << ir;
    ASSERT_NE(out, std::string::npos) << ir;
    EXPECT_LT(in, out) << ir;
    EXPECT_EQ(registerMoves(*func), 2u) << ir;
    EXPECT_NE(ir, before);
}

TEST_F(LiveRangeSplitTest, SplitLoopCopiesBoundsTheCopiesKeptInALoop) {
    // The local split of the test above, in a loop's body, where its two kept
    // copies run on every trip. A bound of one refuses that colouring, and the
    // rounds say why they stopped.
    ScopedArchRules rules(fileOf(2));
    BasicBlock* entry = block("entry");
    BasicBlock* loop = block("loop");
    BasicBlock* exit = block("exit");
    func->addEdge(entry, loop);
    func->addEdge(loop, loop);
    func->addEdge(loop, exit);
    vMov(loop, 2);
    vMov(loop, 0);
    readLane(loop, 8, 0);
    vMov(loop, 1);
    readLane(loop, 4, 1);
    readLane(loop, 6, 2);
    const std::string before = physicalIR(*func);
    ASSERT_TRUE(liftForAllocation(*func));

    CompactingGreedyAllocator allocator;
    RegisterAllocationOptions bounded = splitting(RegisterAllocationOptions::Split::All);
    bounded.splitLoopCopies = 1;
    const Expected<AllocationResult> refused = allocateRegisters(*func, allocator, bounded);
    ASSERT_TRUE(refused.hasError());
    EXPECT_TRUE(contains(refused.getError(),
                         "then the colouring would keep 2 split copies in loop bodies, more than "
                         "splitLoopCopies=1; the copies are removed"))
        << refused.getError();
    EXPECT_FALSE(hasSplitCopies(*func));

    // With a single round, running out of rounds is why they stop, and the
    // copies the colouring would keep why that round was refused.
    bounded.splitRounds = 1;
    const Expected<AllocationResult> once = allocateRegisters(*func, allocator, bounded);
    ASSERT_TRUE(once.hasError());
    EXPECT_TRUE(contains(once.getError(),
                         "then no round coloured it; in the last, the colouring would keep 2 "
                         "split copies in loop bodies, more than splitLoopCopies=1; the copies "
                         "are removed"))
        << once.getError();
    func->clearAttachedSSA();
    EXPECT_EQ(physicalIR(*func), before);
    ASSERT_TRUE(liftForAllocation(*func));

    const Expected<AllocationResult> coloured =
        allocateRegisters(*func, allocator, splitting(RegisterAllocationOptions::Split::All));
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    EXPECT_EQ(registerMoves(*func), 2u) << physicalIR(*func);
}

TEST_F(LiveRangeSplitTest, TheCopyBudgetBoundsWhatIsSplit) {
    // The pair needs two copies. A budget of one leaves the kernel as it was;
    // the default budget splits it, both units at the end of the entry.
    ScopedArchRules rules(fileOf(4));
    buildPairTieAcrossTheEdge();
    ASSERT_TRUE(liftForAllocation(*func));

    CompactingGreedyAllocator allocator;
    RegisterAllocationOptions tight = splitting();
    tight.splitCopies = 1;
    const Expected<AllocationResult> refused = allocateRegisters(*func, allocator, tight);
    ASSERT_TRUE(refused.hasError());
    EXPECT_TRUE(
        contains(refused.getError(), "\n  split: the splits left would take more than 1 copy"))
        << refused.getError();
    EXPECT_FALSE(hasSplitCopies(*func));

    const Expected<AllocationResult> coloured = allocateRegisters(*func, allocator, splitting());
    ASSERT_TRUE(coloured.hasValue()) << coloured.getError();
    const std::string ir = physicalIR(*func);
    EXPECT_TRUE(contains(ir, "v2 = \"st.v_mov_b32\"(v0)")) << ir;
    EXPECT_TRUE(contains(ir, "v3 = \"st.v_mov_b32\"(v1)")) << ir;
}

TEST_F(LiveRangeSplitTest, AShadowRunPlansButEditsNothing) {
    // A shadow run must leave the program alone, so it reports as split=report
    // does: the refusal stands as it was, and no copy goes in.
    ScopedArchRules rules(fileOf(2));
    buildLoopAfterEntry();
    const std::string before = physicalIR(*func);
    ASSERT_TRUE(liftForAllocation(*func));

    CompactingGreedyAllocator allocator;
    RegisterAllocationOptions shadow = splitting();
    shadow.applyToOperands = false;
    const Expected<AllocationResult> result = allocateRegisters(*func, allocator, shadow);
    ASSERT_TRUE(result.hasError());
    EXPECT_FALSE(contains(result.getError(), "split:")) << result.getError();
    EXPECT_FALSE(hasSplitCopies(*func));
    func->clearAttachedSSA();
    EXPECT_EQ(physicalIR(*func), before);
}
