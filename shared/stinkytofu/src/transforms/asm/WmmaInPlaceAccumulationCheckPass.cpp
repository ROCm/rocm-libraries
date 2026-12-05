// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/WmmaInPlaceAccumulationCheckPass.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <map>
#include <string>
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

namespace {
using namespace stinkytofu;

//===----------------------------------------------------------------------===//
// In-place WMMA accumulation (gfx12.5). A WMMA that takes the previous WMMA's D
// through the C fast-forward path must write a different accumulator, unless its
// type allows the same one under InPlaceRule.
//
// Back to back: no WMMA issues between the two, and the earlier one may still be in
// the matrix pipe when the later one issues. WMMAs run one at a time, so the earlier
// one drains within its own latency, a writeback cycle, and whatever is left of the
// up to queueDepth-1 WMMAs still queued ahead of it when it issues. Instructions take
// at least their issue cycles, the fastest a single wave gets anywhere.
//
// Non-XDL WMMAs (FP32 input, gfx12-era 16x16x16) follow the same rules, but the rule
// is unconfirmed for them, so they only warn.
//
// TODO: chains stop at a call; follow them into callees once a callee has WMMAs.
//===----------------------------------------------------------------------===//

constexpr int kWritebackCycles = 1;

enum class InPlaceRule {
    Forbidden,
    DifferentAB,  // K=128 f8xf8, f8xf4, f4xf8, f6xf4, f4xf6
    Paired,       // f16, bf16, iu8, 16x16x128 f4xf4: WMMAs pair up, one 2xK tile each
    Allowed,      // 32x16x128 f4
};

enum class SmallFloat { F8, F6, F4 };

SmallFloat smallFloat(MatrixFmt fmt) {
    if (fmt == MatrixFmt::FP6 || fmt == MatrixFmt::BF6) return SmallFloat::F6;
    if (fmt == MatrixFmt::FP4) return SmallFloat::F4;
    return SmallFloat::F8;  // NONE selects FP8
}

std::pair<MatrixFmt, MatrixFmt> matrixFmts(const StinkyInstruction& wmma) {
    const auto* fmt = wmma.getModifier<MatrixFmtModifiers>();
    const auto orFp8 = [](MatrixFmt f) { return f == MatrixFmt::NONE ? MatrixFmt::FP8 : f; };
    if (!fmt) return {MatrixFmt::FP8, MatrixFmt::FP8};
    return {orFp8(fmt->fmtA), orFp8(fmt->fmtB)};
}

// SWMMAC follows the rule of its type.
InPlaceRule inPlaceRule(const StinkyInstruction& wmma) {
    const std::string_view m(wmma.getHwInstDesc()->mnemonic);
    if (m.ends_with("_32x16x128_f4")) return InPlaceRule::Allowed;
    if (m.ends_with("_16x16x128_f8f6f4")) {
        const auto [fmtA, fmtB] = matrixFmts(wmma);
        const SmallFloat a = smallFloat(fmtA);
        const SmallFloat b = smallFloat(fmtB);
        if (a == SmallFloat::F4 && b == SmallFloat::F4) return InPlaceRule::Paired;
        const bool hasF6 = a == SmallFloat::F6 || b == SmallFloat::F6;
        const bool hasF4 = a == SmallFloat::F4 || b == SmallFloat::F4;
        return hasF6 && !hasF4 ? InPlaceRule::Forbidden : InPlaceRule::DifferentAB;
    }
    if (m.ends_with("_f16") || m.ends_with("_bf16") || m.ends_with("_iu8"))
        return InPlaceRule::Paired;
    if (m.find("_16x16x128_") != std::string_view::npos)  // fp8/bf8 x fp8/bf8
        return InPlaceRule::DifferentAB;
    return InPlaceRule::Forbidden;
}

// The exceptions hold only between WMMAs of one opcode and one matrix format.
bool sameType(const StinkyInstruction& x, const StinkyInstruction& y) {
    return x.getUnifiedOpcode() == y.getUnifiedOpcode() && matrixFmts(x) == matrixFmts(y);
}

bool isAnyWmma(const StinkyInstruction& inst) {
    return isWMMA(inst) || isSWMMA(inst) || isMXWMMA(inst);
}

int latency(const StinkyInstruction& wmma) {
    return std::max(1, wmma.latencyCycles);
}

int queueDepth(const StinkyInstruction& wmma) {
    return std::max(1, static_cast<int>(wmma.getHwInstDesc()->wmmaQueueDepth));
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

bool abOverlap(const StinkyInstruction& wmma) {
    const auto& s = wmma.getSrcRegs();
    return s.size() > 1 && s[0].isOverlap(s[1]);
}

// A matrix reused as the other WMMA's A or B is still the same matrix.
bool differentAB(const StinkyInstruction& x, const StinkyInstruction& y) {
    const auto& xs = x.getSrcRegs();
    const auto& ys = y.getSrcRegs();
    if (xs.size() < 2 || ys.size() < 2) return false;
    for (size_t i = 0; i < 2; ++i)
        for (size_t j = 0; j < 2; ++j)
            if (xs[i].isOverlap(ys[j])) return false;
    return true;
}

// The nearest WMMA on one path, and the issue cycles from the earlier WMMA's issue to the
// later one's.
struct Neighbor {
    const StinkyInstruction* wmma;
    int cycles;
    bool inBlock;
};

// `open`: some path ends, reaches a call, or leaves the window without a WMMA.
struct Neighbors {
    std::vector<Neighbor> found;
    bool open = false;
};

// Where a WMMA sits in its in-place chain: its position counted from the chain's head in
// the block, the WMMAs right before it (newest first), and `continued` when the chain goes
// on in another block, where its pairing cannot be followed.
struct ChainPos {
    size_t pos = 0;
    bool continued = false;
    std::array<const StinkyInstruction*, 3> before{};
};

// Null reason: allowed. Unconfirmed: a paired chain from another block, which the check
// cannot follow.
struct Verdict {
    const char* reason = nullptr;
    bool confirmed = true;
};

struct Report {
    int violations = 0;
    int warnings = 0;
    std::vector<std::string> printedKeys;
};

class InPlaceChecker {
   public:
    explicit InPlaceChecker(Function& func) : func_(func) {
        int maxDepth = 1;
        int maxLatency = 1;
        for (BasicBlock& bb : func)
            for (IRBase& node : bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (!inst || isPseudoInst(inst) || !isAnyWmma(*inst)) continue;
                blockOf_[inst] = &bb;
                maxLatency = std::max(maxLatency, latency(*inst));
                maxDepth = std::max(maxDepth, queueDepth(*inst));
            }
        window_ = maxDepth * maxLatency + kWritebackCycles;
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
        for (const Neighbor& n : neighbors(*blockOf_.at(&wmma), wmma, /*forward=*/false).found)
            backlog = std::max(backlog, busyCycles(*n.wmma, ahead - 1) - n.cycles);
        return busyCache_[key] = latency(wmma) + backlog;
    }

    bool backToBack(const StinkyInstruction& earlier, int cycles) const {
        return cycles < drainCycles(earlier);
    }

    bool continuesChain(const StinkyInstruction& prod, const StinkyInstruction& cons,
                        int cycles) const {
        return backToBack(prod, cycles) && forwardKind(prod, cons) == Forward::InPlace &&
               sameType(prod, cons);
    }

    // The nearest WMMA before (or after) `from` on every path, within the window.
    Neighbors neighbors(BasicBlock& bb, const StinkyInstruction& from, bool forward) const {
        Neighbors out;
        std::unordered_map<const BasicBlock*, int> minCycles;
        if (forward)
            walk(bb, from.getNext(), from.issueCycles, /*inBlock=*/true, forward, minCycles, out);
        else
            walk(bb, from.getPrev(), 0, /*inBlock=*/true, forward, minCycles, out);
        return out;
    }

    // A block is walked again only when reached in fewer cycles.
    void walk(BasicBlock& bb, IRBase* node, int cycles, bool inBlock, bool forward,
              std::unordered_map<const BasicBlock*, int>& minCycles, Neighbors& out) const {
        for (; node; node = forward ? node->getNext() : node->getPrev()) {
            auto* inst = dyn_cast<StinkyInstruction>(node);
            if (!inst || isPseudoInst(inst)) continue;
            if (isCall(*inst)) {
                out.open = true;
                return;
            }
            if (isAnyWmma(*inst)) {
                out.found.push_back({inst, forward ? cycles : cycles + inst->issueCycles, inBlock});
                return;
            }
            cycles += inst->issueCycles;
            if (cycles >= window_) {
                out.open = true;
                return;
            }
        }
        const auto& next = forward ? bb.getSuccessors() : bb.getPredecessors();
        if (next.empty()) out.open = true;
        for (BasicBlock* nb : next) {
            auto [it, fresh] = minCycles.try_emplace(nb, cycles);
            if (!fresh) {
                if (it->second <= cycles) continue;
                it->second = cycles;
            }
            IRBase* start = forward ? (nb->empty() ? nullptr : &*nb->begin()) : nb->getTerminator();
            walk(*nb, start, cycles, /*inBlock=*/false, forward, minCycles, out);
        }
    }

    // The previous WMMA in `wmma`'s chain when it is in the same block; `continued` when the
    // chain comes from another block instead.
    std::pair<const StinkyInstruction*, bool> chainLink(const StinkyInstruction& wmma) const {
        for (const Neighbor& n : neighbors(*blockOf_.at(&wmma), wmma, /*forward=*/false).found) {
            if (!continuesChain(*n.wmma, wmma, n.cycles)) continue;
            if (n.inBlock) return {n.wmma, false};
            return {nullptr, true};
        }
        return {nullptr, false};
    }

    // Walks back only to the chain head or a WMMA already placed, then fills in forward.
    const ChainPos& chainPos(const StinkyInstruction& wmma) const {
        if (auto it = chainCache_.find(&wmma); it != chainCache_.end()) return it->second;
        const auto after = [](const ChainPos& p, const StinkyInstruction* inst) {
            return ChainPos{p.pos + 1, p.continued, {inst, p.before[0], p.before[1]}};
        };
        std::vector<const StinkyInstruction*> unplaced{&wmma};
        ChainPos pos;
        for (;;) {
            const auto [prev, continued] = chainLink(*unplaced.back());
            if (!prev) {
                pos.continued = continued;
                break;
            }
            if (auto it = chainCache_.find(prev); it != chainCache_.end()) {
                pos = after(it->second, prev);
                break;
            }
            unplaced.push_back(prev);
        }
        for (auto it = unplaced.rbegin(); it != unplaced.rend(); ++it) {
            chainCache_[*it] = pos;
            pos = after(pos, *it);
        }
        return chainCache_.at(&wmma);
    }

    // Every path from `wmma` reaches a next WMMA that continues its chain.
    bool pairedWithNext(BasicBlock& bb, const StinkyInstruction& wmma) const {
        const Neighbors next = neighbors(bb, wmma, /*forward=*/true);
        return !next.open && !next.found.empty() &&
               std::all_of(next.found.begin(), next.found.end(), [&](const Neighbor& n) {
                   return continuesChain(wmma, *n.wmma, n.cycles);
               });
    }

    // Pairs are chain positions (0,1), (2,3), ... `wmma` needs different A and B from the
    // rest of its pair and from the previous pair, and a pair needs both halves. Whichever
    // pair `wmma` is in, that covers the two WMMAs before it, so those are checked even
    // when the pairs start in another block.
    Verdict pairedVerdict(BasicBlock& bb, const StinkyInstruction& prev,
                          const StinkyInstruction& wmma) const {
        static constexpr const char* kDifferentAB =
            "needs different A and B from its pair and the previous pair";
        const ChainPos& chain = chainPos(wmma);
        const size_t pos = chain.pos;
        if (!differentAB(prev, wmma) || (pos >= 2 && !differentAB(*chain.before[1], wmma)))
            return {kDifferentAB};
        if (chain.continued)
            return {"the pairs continue from another block and cannot be checked", false};
        if (pos % 2 == 1) {
            if (pos >= 3 && !differentAB(*chain.before[2], wmma)) return {kDifferentAB};
            return {};
        }
        return pairedWithNext(bb, wmma) ? Verdict{} : Verdict{"must be paired with the next WMMA"};
    }

    Verdict verdict(BasicBlock& bb, const StinkyInstruction& prev, const StinkyInstruction& wmma,
                    Forward kind) const {
        if (kind == Forward::Partial)
            return {"switch the accumulator: it partly overlaps the forwarded one"};
        const InPlaceRule rule = inPlaceRule(wmma);
        if (rule == InPlaceRule::Forbidden || !sameType(prev, wmma))
            return {"switch the accumulator"};
        if (rule == InPlaceRule::Allowed) return {};
        if (abOverlap(prev) || abOverlap(wmma)) return {"A and B of one WMMA must not overlap"};
        if (rule == InPlaceRule::DifferentAB)
            return differentAB(prev, wmma) ? Verdict{} : Verdict{"needs different A and B"};
        return pairedVerdict(bb, prev, wmma);
    }

    void check(BasicBlock& bb, const StinkyInstruction& wmma, Report& report) const {
        for (const Neighbor& n : neighbors(bb, wmma, /*forward=*/false).found) {
            const int drain = drainCycles(*n.wmma);
            if (n.cycles >= drain) continue;
            const Forward kind = forwardKind(*n.wmma, wmma);
            if (kind == Forward::None) continue;
            const Verdict v = verdict(bb, *n.wmma, wmma, kind);
            if (!v.reason) continue;
            const bool xdl = isXDLWMMA(*n.wmma) && isXDLWMMA(wmma);
            const bool confirmed = v.confirmed && xdl;
            if (confirmed)
                ++report.violations;
            else
                ++report.warnings;
            if (shouldPrint(report, confirmed, xdl, v))
                printDiagnostic(bb, *n.wmma, wmma, v, confirmed, xdl, n.cycles, drain);
            return;
        }
    }

    static bool shouldPrint(Report& report, bool confirmed, bool xdl, const Verdict& v) {
        constexpr size_t maxPrintedDiagnostics = 3;
        const std::string key =
            std::string(confirmed ? "violation:" : "warning:") + v.reason + (xdl ? "" : ":non-xdl");
        if (std::find(report.printedKeys.begin(), report.printedKeys.end(), key) !=
            report.printedKeys.end())
            return false;
        if (report.printedKeys.size() >= maxPrintedDiagnostics) return false;
        report.printedKeys.push_back(key);
        return true;
    }

    void printDiagnostic(BasicBlock& bb, const StinkyInstruction& prev,
                         const StinkyInstruction& wmma, const Verdict& v, bool confirmed, bool xdl,
                         int cycles, int drain) const {
        std::cerr << "[WmmaInPlaceAccumulationCheckPass] " << (confirmed ? "violation" : "warning")
                  << ": WMMA in function \"" << func_.getName() << "\" block \"" << bb.getLabel()
                  << "\" accumulates the previous WMMA's D in place: " << v.reason
                  << (xdl ? "" : "; the rule is unconfirmed for non-XDL WMMAs") << " (issued "
                  << cycles << " cycles after it, which drains within " << drain << ")\n";
        prev.dump(std::cerr);
        wmma.dump(std::cerr);
    }

    void printSummary(const Report& report) const {
        if (report.violations + report.warnings == 0) return;
        std::cerr << "[WmmaInPlaceAccumulationCheckPass] "
                  << (report.violations ? "violation" : "warning") << ": WMMA in function \""
                  << func_.getName() << "\" has " << report.violations
                  << " in-place accumulation violation(s) and " << report.warnings
                  << " warning(s); printed " << report.printedKeys.size()
                  << " representative diagnostic(s)\n";
    }

    Function& func_;
    std::unordered_map<const StinkyInstruction*, BasicBlock*> blockOf_;
    // No WMMA past it can still be in the pipe.
    int window_ = 0;
    mutable std::map<std::pair<const StinkyInstruction*, int>, int> busyCache_;
    mutable std::unordered_map<const StinkyInstruction*, ChainPos> chainCache_;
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
