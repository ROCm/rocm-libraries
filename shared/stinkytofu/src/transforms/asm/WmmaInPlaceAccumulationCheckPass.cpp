// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/WmmaInPlaceAccumulationCheckPass.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <map>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "stinkytofu/core/AnalysisManager.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/transforms/asm/waitcnt/WaitDataflow.hpp"

namespace {
using namespace stinkytofu;

//===----------------------------------------------------------------------===//
// In-place WMMA accumulation (gfx12.5). A WMMA that takes the D of the WMMA just
// ahead of it as C must write a different accumulator. Alternating between
// accumulators that do not overlap is fine, whether one result moves between two
// of them or each of several results is accumulated in place in turn. Only the
// 32x16x128 f4 WMMA, whose accumulator is already 32x16, may write it back in place.
//
// Back to back: no WMMA issues between the two, and the earlier one may still be in
// the matrix pipe when the later one issues. WMMAs run one at a time, so the earlier
// one drains within its own latency, a writeback cycle, and whatever is left of the
// up to queueDepth-1 WMMAs still queued ahead of it when it issues. Time between two
// WMMAs is a lower bound for a single wave, because it decides whether a diagnostic is
// shown: each instruction takes its issue cycles, and a counter wait cannot finish
// before the memops it drains that issued after the earlier WMMA have had their
// latency. A vector memop counts only where EXEC is known to be nonzero, since with
// EXEC = 0 it is skipped and drains at once.
//
// TODO: chains stop at a call; follow them into callees once a callee has WMMAs.
//===----------------------------------------------------------------------===//

constexpr int kWritebackCycles = 1;
// Instruction steps one walk may take before it gives up on waits.
constexpr int kWalkBudget = 1 << 16;

bool isAnyWmma(const StinkyInstruction& inst) {
    return isWMMA(inst) || isSWMMA(inst) || isMXWMMA(inst);
}

bool hasWideAccumulator(const StinkyInstruction& wmma) {
    return std::string_view(wmma.getHwInstDesc()->mnemonic).ends_with("_32x16x128_f4");
}

int latency(const StinkyInstruction& wmma) {
    return std::max(1, wmma.latencyCycles);
}

int queueDepth(const StinkyInstruction& wmma) {
    return std::max(1, static_cast<int>(wmma.getHwInstDesc()->wmmaQueueDepth));
}

// s_nop N idles N + 1 cycles. s_set_vgpr_msb co-issues with the instruction before it, and
// the s_delay_alu hint is not charged either.
int issueCycles(const StinkyInstruction& inst) {
    const auto op = inst.getUnifiedOpcode();
    if (op == GFX::s_set_vgpr_msb || op == GFX::s_delay_alu) return 0;
    if (op == GFX::s_nop && !inst.getSrcRegs().empty() &&
        inst.getSrcRegs()[0].dataType == StinkyRegister::Type::LiteralInt)
        return std::max(inst.issueCycles,
                        static_cast<int>(inst.getSrcRegs()[0].getLiteralInt()) + 1);
    return inst.issueCycles;
}

// The raw .s parser keeps an unindexed special register such as exec_lo as its name.
bool writesExec(const StinkyInstruction& inst) {
    if (inst.is(InstFlag::IF_ImplicitWriteEXEC)) return true;
    for (const StinkyRegister& d : inst.getDestRegs()) {
        if (d.dataType == StinkyRegister::Type::Register && isExecRegType(d.reg.type)) return true;
        if (d.dataType == StinkyRegister::Type::LiteralString &&
            isExecRegType(stringToRegType(d.literalValue)))
            return true;
    }
    return false;
}

// An EXEC write that leaves every lane on: s_mov_b32/b64 exec, -1.
bool setsAllLanes(const StinkyInstruction& inst) {
    const auto op = inst.getUnifiedOpcode();
    const auto& srcs = inst.getSrcRegs();
    return (op == GFX::s_mov_b32 || op == GFX::s_mov_b64) && !srcs.empty() &&
           srcs[0].dataType == StinkyRegister::Type::LiteralInt && srcs[0].getLiteralInt() == -1;
}

// Whether EXEC may be zero after `inst`.
bool execMayBeZeroAfter(const StinkyInstruction& inst, bool before) {
    return writesExec(inst) ? !setsAllLanes(inst) : before;
}

// Scalar memory ignores EXEC; the other tracked memops are skipped when EXEC is 0.
bool skippedWithoutLanes(waitcnt::CounterKind c) {
    return c != waitcnt::CK_KM;
}

const StinkyRegister* dest(const StinkyInstruction& wmma) {
    return wmma.getDestRegs().empty() ? nullptr : &wmma.getDestRegs()[0];
}

// The accumulator `wmma` reads: src2, or its own D for SWMMAC.
const StinkyRegister* accumulatorIn(const StinkyInstruction& wmma) {
    if (isSWMMA(wmma)) return dest(wmma);
    const auto& srcs = wmma.getSrcRegs();
    return srcs.size() > 2 ? &srcs[2] : nullptr;
}

enum class Forward {
    None,     // `cons` does not write `prod`'s forwarded D back
    InPlace,  // the same accumulator in and out
    Partial,  // D or C only partly covers the forwarded accumulator
};

Forward forwardKind(const StinkyInstruction& prod, const StinkyInstruction& cons) {
    const StinkyRegister* d = dest(prod);
    const StinkyRegister* consD = dest(cons);
    const StinkyRegister* consC = accumulatorIn(cons);
    if (!d || !consD || !consC || !d->isOverlap(*consC) || !d->isOverlap(*consD))
        return Forward::None;
    return *d == *consC && *d == *consD ? Forward::InPlace : Forward::Partial;
}

// Time since an earlier WMMA issued, along one path. `done[c]` holds when each memop on
// counter c issued since then completes, oldest first. A memop that may have been skipped
// is left out: it may not count toward the wait at all, and leaving it out never makes
// an older memop look drained.
struct PathClock {
    int now = 0;
    bool execMayBeZero = true;
    std::array<std::vector<int>, waitcnt::CK_Count> done;

    void step(const StinkyInstruction& inst) {
        int counts[waitcnt::CK_Count];
        if (waitcnt::observedWaitDrains(inst, counts)) {
            for (int c = 0; c < waitcnt::CK_Count; ++c) {
                if (counts[c] == waitcnt::WaitCountSpec::kUnused) continue;
                const std::vector<int>& ops = done[c];
                const int n = static_cast<int>(ops.size());
                for (int i = 0; i < n; ++i)
                    if (counts[c] <=
                        waitcnt::waitToDrain(static_cast<waitcnt::CounterKind>(c), n - i))
                        now = std::max(now, ops[i]);
            }
        }
        const waitcnt::CounterKind c = waitcnt::classifyMemOp(inst);
        if (c != waitcnt::CK_Count && !(skippedWithoutLanes(c) && execMayBeZero))
            done[c].push_back(now + std::max(0, inst.latencyCycles));
        execMayBeZero = execMayBeZeroAfter(inst, execMayBeZero);
        now += issueCycles(inst);
    }
};

// An earlier WMMA that may still be in the pipe when a later one issues, at least
// `cycles` before it.
struct Edge {
    const StinkyInstruction* wmma;
    int cycles;
};

struct Report {
    int violations = 0;
    int printed = 0;
};

class InPlaceChecker {
   public:
    explicit InPlaceChecker(Function& func) : func_(func) {
        int maxDepth = 1;
        int maxLatency = 1;
        std::vector<std::pair<BasicBlock*, const StinkyInstruction*>> wmmas;
        for (BasicBlock& bb : func)
            for (IRBase& node : bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (!inst || isPseudoInst(inst) || !isAnyWmma(*inst)) continue;
                wmmas.emplace_back(&bb, inst);
                maxLatency = std::max(maxLatency, latency(*inst));
                maxDepth = std::max(maxDepth, queueDepth(*inst));
            }
        window_ = maxDepth * maxLatency + kWritebackCycles;
        computeExecAtEntry();
        for (const auto& [bb, wmma] : wmmas)
            for (const auto& [next, cycles] : nextWmmas(*bb, *wmma))
                prevEdges_[next].push_back({wmma, cycles});
    }

    void run() {
        Report report;
        for (BasicBlock& bb : func_)
            for (IRBase& node : bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (inst && !isPseudoInst(inst) && isAnyWmma(*inst)) check(bb, *inst, report);
            }
        printSummary(report);
    }

   private:
    // Whether EXEC may be zero entering each block. A kernel starts with lanes on; a callable
    // function inherits its caller's EXEC. A block that cannot be reached adds nothing.
    void computeExecAtEntry() {
        std::unordered_map<const BasicBlock*, bool> atExit;
        const BasicBlock* entry = func_.empty() ? nullptr : &*func_.begin();
        for (bool changed = true; changed;) {
            changed = false;
            for (BasicBlock& bb : func_) {
                bool mayBeZero = &bb == entry && func_.getIsCallable();
                for (BasicBlock* pred : bb.getPredecessors()) mayBeZero = mayBeZero || atExit[pred];
                execAtEntry_[&bb] = mayBeZero;
                for (IRBase& node : bb)
                    if (auto* inst = dyn_cast<StinkyInstruction>(&node);
                        inst && !isPseudoInst(inst))
                        mayBeZero = execMayBeZeroAfter(*inst, mayBeZero);
                auto [it, fresh] = atExit.try_emplace(&bb, mayBeZero);
                if (fresh || it->second != mayBeZero) changed = true;
                it->second = mayBeZero;
            }
        }
    }

    bool execMayBeZeroBefore(const BasicBlock& bb, const StinkyInstruction& at) const {
        bool mayBeZero = execAtEntry_.at(&bb);
        for (const IRBase& node : bb) {
            if (&node == &at) break;
            if (auto* inst = dyn_cast<StinkyInstruction>(&node); inst && !isPseudoInst(inst))
                mayBeZero = execMayBeZeroAfter(*inst, mayBeZero);
        }
        return mayBeZero;
    }

    const std::vector<Edge>& prevEdges(const StinkyInstruction& wmma) const {
        static const std::vector<Edge> kNone;
        auto it = prevEdges_.find(&wmma);
        return it == prevEdges_.end() ? kNone : it->second;
    }

    // The nearest WMMA after `from` on every path within the window, at the least time
    // over the paths that reach it.
    std::map<const StinkyInstruction*, int> nextWmmas(BasicBlock& bb,
                                                      const StinkyInstruction& from) const {
        std::map<const StinkyInstruction*, int> next;
        PathClock clock;
        clock.now = issueCycles(from);
        clock.execMayBeZero = execMayBeZeroBefore(bb, from);
        int budget = kWalkBudget;
        timedWalk(bb, from.getNext(), clock, budget, next);
        if (budget < 0) {
            std::unordered_map<const BasicBlock*, int> minCycles;
            issueWalk(bb, from.getNext(), issueCycles(from), minCycles, next);
        }
        return next;
    }

    // Every path, each with its own clock; a block may come up again on another path.
    void timedWalk(BasicBlock& bb, IRBase* node, PathClock clock, int& budget,
                   std::map<const StinkyInstruction*, int>& next) const {
        if (--budget < 0) return;
        for (; node; node = node->getNext()) {
            if (--budget < 0) return;
            auto* inst = dyn_cast<StinkyInstruction>(node);
            if (!inst || isPseudoInst(inst)) continue;
            if (isCall(*inst)) return;
            if (isAnyWmma(*inst)) {
                record(next, inst, clock.now);
                return;
            }
            clock.step(*inst);
            if (clock.now >= window_) return;
        }
        for (BasicBlock* succ : bb.getSuccessors())
            timedWalk(*succ, succ->empty() ? nullptr : &*succ->begin(), clock, budget, next);
    }

    // Issue cycles only, for a walk over its budget: fewer cycles than any wait allows, and a
    // block is walked again only when reached in fewer of them.
    void issueWalk(BasicBlock& bb, IRBase* node, int cycles,
                   std::unordered_map<const BasicBlock*, int>& minCycles,
                   std::map<const StinkyInstruction*, int>& next) const {
        for (; node; node = node->getNext()) {
            auto* inst = dyn_cast<StinkyInstruction>(node);
            if (!inst || isPseudoInst(inst)) continue;
            if (isCall(*inst)) return;
            if (isAnyWmma(*inst)) {
                record(next, inst, cycles);
                return;
            }
            cycles += issueCycles(*inst);
            if (cycles >= window_) return;
        }
        for (BasicBlock* succ : bb.getSuccessors()) {
            auto [it, fresh] = minCycles.try_emplace(succ, cycles);
            if (!fresh) {
                if (it->second <= cycles) continue;
                it->second = cycles;
            }
            issueWalk(*succ, succ->empty() ? nullptr : &*succ->begin(), cycles, minCycles, next);
        }
    }

    static void record(std::map<const StinkyInstruction*, int>& next, const StinkyInstruction* wmma,
                       int cycles) {
        auto [it, fresh] = next.try_emplace(wmma, cycles);
        if (!fresh) it->second = std::min(it->second, cycles);
    }

    // Cycles from `wmma`'s issue until it leaves the matrix pipe, at most.
    int drainCycles(const StinkyInstruction& wmma) const {
        return busyCycles(wmma, queueDepth(wmma) - 1) + kWritebackCycles;
    }

    // Cycles from `wmma`'s issue until the matrix pipe is free behind it, at most: WMMAs run
    // one at a time, and up to `ahead` earlier WMMAs can still be queued in front of it.
    int busyCycles(const StinkyInstruction& wmma, int ahead) const {
        if (ahead == 0) return latency(wmma);
        const auto key = std::make_pair(&wmma, ahead);
        if (auto it = busyCache_.find(key); it != busyCache_.end()) return it->second;
        int backlog = 0;
        for (const Edge& e : prevEdges(wmma))
            backlog = std::max(backlog, busyCycles(*e.wmma, ahead - 1) - e.cycles);
        return busyCache_[key] = latency(wmma) + backlog;
    }

    // Null: allowed.
    static const char* violation(const StinkyInstruction& wmma, Forward kind) {
        if (kind == Forward::Partial)
            return "switch the accumulator: it partly overlaps the forwarded one";
        if (kind == Forward::InPlace && !hasWideAccumulator(wmma)) return "switch the accumulator";
        return nullptr;
    }

    void check(BasicBlock& bb, const StinkyInstruction& wmma, Report& report) const {
        for (const Edge& e : prevEdges(wmma)) {
            const int drain = drainCycles(*e.wmma);
            if (e.cycles >= drain) continue;
            const char* reason = violation(wmma, forwardKind(*e.wmma, wmma));
            if (!reason) continue;
            ++report.violations;
            constexpr int maxPrintedDiagnostics = 3;
            if (report.printed < maxPrintedDiagnostics) {
                ++report.printed;
                printDiagnostic(bb, *e.wmma, wmma, reason, e.cycles, drain);
            }
            return;
        }
    }

    void printDiagnostic(BasicBlock& bb, const StinkyInstruction& prev,
                         const StinkyInstruction& wmma, const char* reason, int cycles,
                         int drain) const {
        std::cerr << "[WmmaInPlaceAccumulationCheckPass] violation: WMMA in function \""
                  << func_.getName() << "\" block \"" << bb.getLabel()
                  << "\" accumulates the previous WMMA's D in place: " << reason << " (issued "
                  << cycles << " cycles after it, which drains within " << drain << ")\n";
        prev.dump(std::cerr);
        wmma.dump(std::cerr);
    }

    void printSummary(const Report& report) const {
        if (report.violations == 0) return;
        std::cerr << "[WmmaInPlaceAccumulationCheckPass] violation: WMMA in function \""
                  << func_.getName() << "\" has " << report.violations
                  << " in-place accumulation violation(s); printed " << report.printed
                  << " representative diagnostic(s)\n";
    }

    Function& func_;
    // No WMMA past it can still be in the pipe.
    int window_ = 0;
    std::unordered_map<const BasicBlock*, bool> execAtEntry_;
    // The earlier WMMAs that reach each WMMA within the window.
    std::unordered_map<const StinkyInstruction*, std::vector<Edge>> prevEdges_;
    mutable std::map<std::pair<const StinkyInstruction*, int>, int> busyCache_;
};

class WmmaInPlaceAccumulationCheckPass : public StinkyInstPass {
   public:
    static char ID;

    const char* getName() const override {
        return "WmmaInPlaceAccumulationCheckPass";
    }

    PassID getPassID() const override {
        return &WmmaInPlaceAccumulationCheckPass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        const auto arch = passCtx.getGemmTileConfig().arch;
        if (isGfx125(getGfxArchID(arch[0], arch[1], arch[2]))) InPlaceChecker(func).run();
        return PreservedAnalyses::all();
    }
};

char WmmaInPlaceAccumulationCheckPass::ID = 0;

}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createWmmaInPlaceAccumulationCheckPass() {
    return std::make_unique<WmmaInPlaceAccumulationCheckPass>();
}
}  // namespace stinkytofu
