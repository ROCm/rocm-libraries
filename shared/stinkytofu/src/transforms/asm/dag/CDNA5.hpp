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
//
// CDNA5 (Gfx1250) ready-queue for StinkyDAGSchedulerPass.
//
// StinkyDAGSchedulerPass splits each basic block into regions at non-movable
// side effects (waits, stores, branches, etc.), builds a per-region dependency
// DAG from physical registers, then drains ready nodes via this queue. CDNA5
// models the WMMA–VALU co-issue timeline: WMMA issues in 1 cycle; VALU is only
// gated by the co-issue window. Memory ops and SALU use independent pipelines.
//
#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <span>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "DsSpreadPacer.hpp"
#include "InFlightQueue.hpp"
#include "ReadyQueue.hpp"
#include "RegionDAG.hpp"
#include "WmmaQueueTimeline.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/HWModel.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/transforms/asm/InsertWaitAluPass.hpp"
#include "stinkytofu/transforms/asm/dag/HazardRules.hpp"

namespace {
using namespace stinkytofu;
using namespace stinkytofu::dag;

enum NonWmmaKind { kGlobalRead = 0, kLocalRead, kOther, kValu, kPrefetch };

// -------------------------------------------------------------------------
// Hardware hazard rules (HazardRules.hpp). The queue keeps only the pipe-op rule
// (pipeOpGates_): a gap counted in issued matrix ops. The s_wait_alu waits are
// InsertWaitAlu's to decide, so the queue asks its scoreboard (waitAlu_); a SALU
// sgpr write read too soon as a memory address only stalls in hardware, so its
// producer is just placed first (needByWindow_).
// -------------------------------------------------------------------------

// -------------------------------------------------------------------------
// Per-arch CDNA5 scheduling POLICY. CDNA5.hpp is the CDNA5 *family* ready
// queue: both gfx1250 and gfx1250v0 compile against it, so these are selected
// per arch here rather than baked in as single family-wide constants. A new
// CDNA5-family arch adds one case to cdna5ConfigForArch(). User
// PassFeatureConfig overrides still win over these per-arch defaults.
//
// Only the scheduling *ratios* live here. The physical facts this queue also
// needs - LDS queue depth, drain latency and credit lifetime, and the hazard-rule table -
// are hardware, not policy, and live in HWModel
// (stinkytofu/hardware/HWModel.hpp), reached through passCtx.getHWModel().
// Keeping them there is what lets other passes see the same numbers instead of
// each redeclaring them.
// -------------------------------------------------------------------------
struct CDNA5Config {
    // Used when dagFeatures still hold the PassFeatureConfig INT_MAX sentinel;
    // explicit non-sentinel user config wins over these.
    int globalReadPerWmma;
    int tensorLoadWmmaSpace;
    // WMMA latency to assume where a region has no matrix op to take a real one from.
    int wmmaLatencyFallbackCycles;
    // Distance for PipeOps hazard rules whose table entry leaves it 0.
    // 0 here too = derive from the WMMA cost (deriveWarGateWmmas).
    int warGateWmmas;
};

constexpr CDNA5Config kGfx1250Config = {
    /*globalReadPerWmma=*/1,
    /*tensorLoadWmmaSpace=*/0,
    // v_wmma_* is .cost = {1, 8} (Gfx1250Formats.def): issue 1, latency 8. Used as the
    // fallback only; a region with a matrix op takes that op's real latency.
    /*wmmaLatencyFallbackCycles=*/8,
    /*warGateWmmas=*/0,
};

// gfx1250v0: starts from the gfx1250 values. TODO(tuning): fill in gfx1250v0's
// real per-WMMA ratios. Kept as its own case so those numbers can be changed
// here without touching gfx1250. Its physical facts are likewise a separate
// HWModel entry.
constexpr CDNA5Config kGfx1250v0Config = kGfx1250Config;

// Select the CDNA5-family policy for \p arch. Private to the ready queue /
// scheduler (not shared infrastructure): each CDNA5 arch's knobs live next to
// the family model that consumes them. gfx1250 is the default for any unlisted
// arch (the pipeline only runs the CDNA5 ready queue on CDNA5-family archs).
//
// Keyed off the shared kArchKey* constants (HWModel.hpp) so this policy table
// and the HWModel fact table cannot be restepped independently.
inline const CDNA5Config& cdna5ConfigForArch(const std::array<int, 3>& arch) {
    switch (archKey(arch)) {
        case kArchKeyGfx1250v0:
            return kGfx1250v0Config;
        case kArchKeyGfx1250:
        default:
            return kGfx1250Config;
    }
}

using WmmaQueueWindow = WmmaQueueTimeline::Window;

// A VALU feeding a WMMA is placed this many matrix windows before that consumer. Queue-fill
// profitability uses the same effective consumer position instead of maintaining a second lead.
inline constexpr int kWmmaParentValuLeadWindows = 2;

// Predict the consecutive WMMAs a queue reset can issue before the hardware queue fills. The
// issue cycles (including blocked scale cycles) retire older entries while the burst is forming,
// so the answer is deliberately not just `queueDepth`. It runs the same timeline model as the
// live queue on local state; no scheduler state is mutated.
inline int predictWmmaQueueFillBurst(std::span<const WmmaQueueWindow> wmmas, int queueDepth) {
    if (queueDepth <= 1) return 0;
    WmmaQueueTimeline::State state;
    WmmaQueueTimeline timeline(state);
    int issued = 0;
    for (const WmmaQueueWindow& wmma : wmmas) {
        if (timeline.outstanding() >= queueDepth) break;
        timeline.append(wmma);
        timeline.advance(std::max(1, wmma.issue), WmmaQueueTimeline::AdvanceKind::Issue);
        ++issued;
    }
    return issued;
}

// Matrix-pipe cycle at the start of `window`, using each instruction's resolved latency (including
// matrix-format cost overrides). A position beyond the region lands at its total matrix latency.
inline int wmmaWindowStartCycle(std::span<const WmmaQueueWindow> wmmas, int window) {
    const int end = std::clamp(window, 0, static_cast<int>(wmmas.size()));
    int cycles = 0;
    for (int i = 0; i < end; ++i) cycles += std::max(1, wmmas[i].latency);
    return cycles;
}

inline bool queueFillConsumerSlackAllows(int consumerCycle, int criticalDsReadyCycle,
                                         int safetyMarginCycles) {
    return consumerCycle - criticalDsReadyCycle >= std::max(0, safetyMarginCycles);
}

// WMMAs that must issue between a WMMA reading a vgpr and a ds_load overwriting it.
// va_vdst tracks completion, not the read, so the gap spans the whole WMMA latency;
// dividing by issue spacing restates it as a WMMA count, which varies per format.
inline int deriveWarGateWmmas(int wmmaLatency, int wmmaIssueCycles) {
    if (wmmaLatency <= 0) return 0;
    return wmmaLatency / std::max(1, wmmaIssueCycles);
}

// -------------------------------------------------------------------------
// Prefix / loop analysis (free functions; no CDNA5ReadyQueue state)
// -------------------------------------------------------------------------

// Register-file-aware key for the data-ready (RAW) and elapse-touch maps. These
// maps were keyed on reg.idx alone, which conflates register files: e.g. a WMMA
// writing its accumulator v[12:20) would stamp indices 12..19 and falsely gate
// a later SALU that reads s14/s15 (same indices, different file). Fold the
// register type into the key so vector, scalar, and accumulator registers of
// the same index never collide.
static inline int regDepKey(RegType type, uint32_t idx) {
    return (static_cast<int>(type) << 20) | static_cast<int>(idx & 0xFFFFF);
}

// Scheduling rule (2): simulate producer completion over [blockBegin,
// regionStart) — outstanding data-ready latencies decrease by each
// instruction's issueCycles; each producer overwrites its dest VGPRs with that
// op's latencyCycles. Remaining counts seed regDataReadyCounters so the first
// WMMA/consumer in a region sees preloop / in-BB producers the register DAG may
// not edge to (double-buffer: WMMA on X0 while in-loop ds fills X1).
// Generalized from ds_load-only to all producers, with the same latencyCycles >
// issueCycles self-clear skip used at issue time; short-latency ops decay away
// across the prefix, only long ones (ds_load) persist. Caller: onInitRegion.
//
// crossBBResiduals: data-ready residuals from predecessor BBs (merged in
// onInit). They decay through the prefix alongside within-BB producers so
// cross-BB loads properly gate consumers.
static void seedWmmaDsLatencyFromPrefix(IRList::iterator blockBegin, IRList::iterator regionStart,
                                        std::map<int, int>& regDataReadyCounters,
                                        const std::map<int, int>& crossBBResiduals) {
    regDataReadyCounters.clear();
    std::map<int, int> pending(crossBBResiduals);

    for (IRList::iterator it = blockBegin; it != regionStart; ++it) {
        auto* instPtr = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (!instPtr) continue;
        StinkyInstruction& inst = *instPtr;
        const int iss = inst.issueCycles;

        for (auto pit = pending.begin(); pit != pending.end();) {
            pit->second -= iss;
            if (pit->second <= 0)
                pit = pending.erase(pit);
            else
                ++pit;
        }

        if (inst.latencyCycles <= inst.issueCycles) continue;
        for (const StinkyRegister& dstReg : inst.getDestRegs()) {
            if (!dstReg.isRegister() || isPseudoReg(dstReg)) continue;
            for (unsigned off = 0; off < dstReg.reg.num; ++off)
                pending[regDepKey(dstReg.reg.type, dstReg.reg.idx + off)] = inst.latencyCycles;
        }
    }

    for (const auto& [regIdx, rem] : pending) {
        if (rem > 0) regDataReadyCounters[regIdx] = rem;
    }
}

// Scheduling rule (5) helper: walk backward from the end of a BB, skipping
// LABEL and branch ops; true if the first real instruction found is WMMA/SWMMA.
// Used to detect “tail WMMA” in the latch BB of a loop (cross-BB aware).
static bool latchBBTailIsWmma(BasicBlock& latchBB) {
    if (latchBB.empty()) return false;
    // Walk from tail toward head. Do not use std::prev(end()) on
    // IRList::iterator: end() is nullptr and IntrusiveListIterator::operator--
    // does not step to tail_.
    for (auto it = latchBB.rbegin(); it != latchBB.rend(); ++it) {
        auto* instPtr = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (!instPtr) continue;
        if (isLabel(*instPtr) || isBranch(*instPtr) || isCall(*instPtr)) continue;
        return isMatrixInstruction(*instPtr);
    }
    return false;
}

// Rule (5) — loop tail WMMA / head WMMA deferral (cross-BB aware via
// LoopDetection).
//
// Uses the Loop* from setLoopContext() to detect whether the loop’s latch BB
// ends with WMMA before its back-edge branch. If so, the header BB’s first WMMA
// should be deferred to avoid back-to-back WMMA across iterations.
//
// When the loop is split across multiple BBs (e.g. unrolled loops), the latch
// BB (containing the back-edge branch) may be different from the header BB.
//
// Steps (unchanged from the old pipeline, but loop detection is now cross-BB):
//   Step 1 — onInit: check latchBB tail for WMMA via latchBBTailIsWmma().
//   Step 2 — onInitRegion: deferHeadBalanceThisRegion_ if this BB is the loop
//   header. Step 3 — pickOne Phase B: block WMMA while non-WMMA queues have
//   work. Step 4 — pickOneFromWMMA / popNonWmmaByKind: clear deferral after
//   first pick.

// Collect non-pseudo VGPR destination register indices from an instruction.
static std::unordered_set<uint32_t> collectDestVGPRs(const StinkyInstruction& inst) {
    std::unordered_set<uint32_t> vgprs;
    for (const StinkyRegister& dst : inst.getDestRegs()) {
        if (!dst.isRegister() || isPseudoReg(dst)) continue;
        for (uint32_t off = 0; off < dst.reg.num; ++off) vgprs.insert(dst.reg.idx + off);
    }
    return vgprs;
}

// True if any non-pseudo src VGPR of inst overlaps the given VGPR index set.
static bool srcVGPRsOverlap(const StinkyInstruction& inst,
                            const std::unordered_set<uint32_t>& vgprs) {
    for (const StinkyRegister& src : inst.getSrcRegs()) {
        if (!src.isRegister() || isPseudoReg(src)) continue;
        for (uint32_t off = 0; off < src.reg.num; ++off) {
            if (vgprs.count(src.reg.idx + off)) return true;
        }
    }
    return false;
}

static inline int popcount16(uint16_t v) {
    return __builtin_popcount(static_cast<unsigned>(v));
}

// Prev WMMA's D feeds next WMMA's A/B (or SWMMAC index).
static bool wmmaToWmmaCoexecOverlap(const StinkyInstruction& prod, const StinkyInstruction& cons) {
    if (prod.getDestRegs().empty()) return false;
    const StinkyRegister& d = prod.getDestRegs()[0];
    const auto& srcs = cons.getSrcRegs();
    if (srcs.size() > 0 && d.isOverlap(srcs[0])) return true;                   // A
    if (srcs.size() > 1 && d.isOverlap(srcs[1])) return true;                   // B
    if (isSWMMA(cons) && srcs.size() > 2 && d.isOverlap(srcs[2])) return true;  // index
    return false;
}

// WMMA D vs a co-executable VALU consumer: RAW (D->src), WAW (D->dst), WAR
// (prod A/B or SWMMAC index -> cons dst).
static bool wmmaToValuCoexecOverlap(const StinkyInstruction& prod, const StinkyInstruction& cons) {
    if (prod.getDestRegs().empty()) return false;
    const StinkyRegister& d = prod.getDestRegs()[0];
    for (const StinkyRegister& s : cons.getSrcRegs())
        if (d.isOverlap(s)) return true;  // RAW
    for (const StinkyRegister& cd : cons.getDestRegs())
        if (d.isOverlap(cd)) return true;  // WAW
    const auto& psrc = prod.getSrcRegs();
    const size_t nWar = isSWMMA(prod) ? 3 : 2;
    for (size_t i = 0; i < psrc.size() && i < nWar; ++i)
        for (const StinkyRegister& cd : cons.getDestRegs())
            if (psrc[i].isOverlap(cd)) return true;  // WAR
    return false;
}

struct BarrierTokenEntry {
    StinkyInstruction* barrier;
    std::unordered_set<uint32_t> tokens;
    IRList::iterator it;
};

// Collect all movable barriers in [regionStart, regionEnd) with their PSEUDO
// token sets. useSrc: true → collect from getSrcRegs(), false → collect from
// getDestRegs().
static std::vector<BarrierTokenEntry> collectBarrierTokens(IRList::iterator regionStart,
                                                           IRList::iterator regionEnd,
                                                           bool useSrc) {
    std::vector<BarrierTokenEntry> barriers;
    for (IRList::iterator it = regionStart; it != regionEnd; ++it) {
        StinkyInstruction& inst = getStinkyInst(it);
        if (!isBarrier(inst) || inst.getDestRegs().empty()) continue;
        BarrierTokenEntry entry;
        entry.barrier = &inst;
        entry.it = it;
        const auto& regs = useSrc ? inst.getSrcRegs() : inst.getDestRegs();
        for (const StinkyRegister& r : regs) {
            if (isPseudoReg(r)) entry.tokens.insert(r.reg.idx);
        }
        if (!entry.tokens.empty()) barriers.push_back(std::move(entry));
    }
    return barriers;
}

// A run of barriers that share the same PSEUDO token set.
// barrier_signal/barrier_wait pairs (adjacent in the IR, same tokens) are
// merged so both get the same threshold.
struct BarrierTokenGroup {
    std::vector<StinkyInstruction*> barriers;
    std::unordered_set<uint32_t> tokens;
    IRList::iterator firstIt;
    IRList::iterator lastIt;
};

// Merge consecutive same-token barriers into groups of up to two (a signal/wait
// pair). Two barriers only pair when they carry identical tokens and are
// adjacent in the IR.
static std::vector<BarrierTokenGroup> groupBarrierTokens(
    const std::vector<BarrierTokenEntry>& entries) {
    std::vector<BarrierTokenGroup> groups;
    for (const BarrierTokenEntry& be : entries) {
        const bool canPairWithLast = !groups.empty() && groups.back().tokens == be.tokens &&
                                     groups.back().barriers.size() < 2 &&
                                     std::next(groups.back().lastIt) == be.it;
        if (canPairWithLast) {
            groups.back().barriers.push_back(be.barrier);
            groups.back().lastIt = be.it;
        } else {
            groups.push_back({{be.barrier}, be.tokens, be.it, be.it});
        }
    }
    return groups;
}

// -------------------------------------------------------------------------
// CDNA5ReadyQueue — WMMA scheduling policy (Gfx1250)
// -------------------------------------------------------------------------
//
// Scheduling model: WMMA issues in 1 cycle; its latency defines a co-issue
// timeline during which VALU can only execute in specific cycle slots given
// by HwInstDesc::coIssueWindow.  Memory ops (ds_load, global_read, tensor_load)
// and SALU use independent pipelines and have no co-issue constraint with WMMA.
//
// Scheduling rules (every pick still respects the DAG: in-degree 0 only):
//
//  (1) Program order — prefer WMMA in Phase B, but not before a pickable
//      non-WMMA node with a smaller DAG id (preload / double-buffer).
//  (1b) WMMA-parent VALU — a VALU/transcendental with a direct matrix DAG
//      successor is an ordinary valuQueue candidate. A DAG-only edge from the
//      WMMA two before its first consumer (kWmmaParentValuLeadWindows) holds it to that
//      WMMA's window (onInitRegion), so it does not hold its VGPR longer.
//  (2) DS / VGPR latency — block WMMA until modeled ds_load latency for WMMA
//      src VGPRs has decayed; seed from the BB prefix before each region.
//  (3) VALU is only gated by the co-issue window.
//  (4) ds_load pacing — the ds credit queue (dsReadQueueDepth) bounds ds_loads in flight; with
//      dagFeatures.dsSpread, DsSpreadPacer also spreads them evenly over the region's timeline
//      (cycles).
//  (5) Loop tail vs head — defer first WMMA in the loop header BB until
//      non-WMMA queues drain once. Cross-BB via LoopDetection.
//
class CDNA5ReadyQueue : public ReadyQueue {
    // Which phase, if any, decidePromote() forces this pick (None = normal
    // selection). Values name the phases a promotion issues through; isPromote(p)
    // is true when nothing is promoted (every phase runs) or when p is the
    // promoted phase (only it runs).
    enum class PromotePhase { None, NonWmmaFill, Barrier, Wmma };

    // --- Priority buckets (DAG ids compare smaller = earlier in source) ---
    ReadySetByDAGid wmmaQueue;
    ReadySetByDAGid globalReadQueue;  // tensor_load_to_lds when distributeGlobalRead
    ReadySetByDAGid localReadQueue;   // ds_load
    ReadySetByDAGid valuQueue;        // VALU and transcendental instructions
    ReadySetByDAGid barrierQueue;
    ReadySetByDAGid otherQueue;  // scalars, waits in region, etc.
    // global prefetches (flat ones appear only after PrefetchBridgeSubstitutionPass), placed
    // by the prefetch lead and never counted as fillers; used when prefetchLeadWmmas > 0.
    ReadySetByDAGid prefetchQueue;

    // Per-arch CDNA5 scheduling policy (the per-WMMA ratios), selected by arch in
    // the constructor. Points at a static constexpr CDNA5Config, so this is a
    // stable ref.
    const CDNA5Config& config_;

    // Physical hardware facts for this arch (LDS queue model, hazard-rule table).
    // Owned by the library, one object per arch, so this reference is stable too.
    const HWModel& hw_;

    // Hardware queue depth, read from the region's WMMA instruction metadata.
    int hardwareWmmaQueueDepth_ = 1;

    // Throttle tensor issues vs other work.
    int globalReadCounter = 0;
    int globalReadPerWMMA = config_.globalReadPerWmma;

    InFlightQueue globalReadInflight_;
    int crossBBGlobalReadCount_ = 0;
    int crossBBGlobalReadResidual_ = 0;

    InFlightQueue dsReadInflight_;
    // Each ds_load credit's own remaining drain latency, carried whole from the
    // predecessor BB (see BBScheduleState::dsReadResiduals). Not collapsed to a
    // count/worst-case pair -- see InFlightQueue::seed(vector<int>).
    std::vector<int> crossBBDsReadResiduals_;

    int globalReadQueueDepth() const {
        return getPassContext().getPassFeatureConfig().dagFeatures.globalReadQueueDepth;
    }
    int globalReadDrainLatency() const {
        return getPassContext().getPassFeatureConfig().dagFeatures.globalReadDrainLatency;
    }
    bool globalReadQueueFull() const {
        return globalReadInflight_.full();
    }

    bool dsSpreadOn() const {
        return getPassContext().getPassFeatureConfig().dagFeatures.dsSpread;
    }
    int dsReadQueueDepth() const {
        const int cfg = getPassContext().getPassFeatureConfig().dagFeatures.dsReadQueueDepth;
        return cfg > 0 ? cfg : hw_.lds.readQueueDepth;
    }
    // Barrier-timing only (computeBarrierAfterThresholds): the cycles a barrier
    // must wait for its dependent ds_reads to return. 0 means "derive dynamically
    // from the matching ds_read count and target ds_read latency." Queue
    // occupancy uses dsReadCreditLifetime, not this.
    int dsReadDrainLatency() const {
        const int cfg = getPassContext().getPassFeatureConfig().dagFeatures.dsReadDrainLatency;
        return cfg > 0 ? cfg : hw_.lds.readDrainLatency;
    }
    // Conservative/default lifetime of one in-flight ds_read credit.
    int dsReadCreditLifetime() const {
        if (hw_.lds.readCreditLifetime > 0) return hw_.lds.readCreditLifetime;
        return 4 * dsReadQueueDepth();
    }
    // Destination payload width from the instruction descriptor. Pseudo LDS
    // token operands are not part of operandFields and therefore cannot make a
    // narrow load look wide.
    static int dsReadDestWidthBits(const StinkyInstruction& inst) {
        const HwInstDesc* desc = inst.getHwInstDesc();
        if (desc == nullptr) return 0;
        int width = 0;
        for (const HwInstDesc::OperandFieldDesc& field : desc->operandFields)
            if (field.isDest) width = std::max(width, static_cast<int>(field.fieldSizeBits));
        return width;
    }
    // Per-instruction credit lifetime. DsReadCreditLifetimeB64 == 0 keeps every
    // load on the shared lifetime, which is the behavior before per-width
    // lifetimes. A positive value is the lifetime of a ds_read whose destination
    // payload is exactly 64 bits; every other width keeps the shared lifetime.
    // DsReadCreditLifetimeB32AsB64 also gives a 32-bit destination (ds_load_b32,
    // including the MX scale loads) that same lifetime.
    int dsReadCreditLifetime(const StinkyInstruction& inst) const {
        const auto& dagFeatures = getPassContext().getPassFeatureConfig().dagFeatures;
        const int b64 = dagFeatures.dsReadCreditLifetimeB64;
        const int widthBits = dsReadDestWidthBits(inst);
        if (b64 > 0 && (widthBits == 64 || (dagFeatures.dsReadCreditLifetimeB32AsB64 &&
                                            widthBits == 32)))
            return b64;
        return dsReadCreditLifetime();
    }
    // Effective ds issue cost for one wave. The ISA number is single-wave; the
    // ds issue pipe is shared, so resident waves round-robin it and one wave's
    // issues are spaced out (see HWModel::Lds::wavesPerDsIssuePipe).
    int dsIssueCost(const StinkyInstruction& inst) const {
        return dsIssueCyclesForWaves(
            hw_, inst.issueCycles, static_cast<int>(getPassContext().getGemmTileConfig().NumWaves));
    }
    // A feature value of 0, including an explicit user 0, falls back to
    // CDNA5Config::tensorLoadWmmaSpace. That config value is 0, so the
    // thresholds stay unshifted. Only a value > 0 is applied as-is.
    int tensorLoadWmmaSpace() const {
        const int cfg = getPassContext().getPassFeatureConfig().dagFeatures.tensorLoadWmmaSpace;
        return cfg > 0 ? cfg : config_.tensorLoadWmmaSpace;
    }
    // WMMA issue queue: the hardware metadata depth (hardwareWmmaQueueDepth_). Depth 1 is the
    // single-window model: a WMMA waits for the previous one to finish.
    // The queue model runs only with a cover (wmmaQueueCoverCycles) other than 0; otherwise the
    // depth is 1.
    int effectiveWmmaQueueDepth() const {
        const auto& f = getPassContext().getPassFeatureConfig().dagFeatures;
        return f.wmmaQueueCoverCycles != 0 ? std::max(1, hardwareWmmaQueueDepth_) : 1;
    }
    bool wmmaQueueOn() const {
        return effectiveWmmaQueueDepth() > 1;
    }
    // The refill line: cycles of queued WMMA work needed before a non-WMMA pick may issue.
    // Automatic (the option below 0): one WMMA short of a full queue, sized by the next WMMA's
    // latency, so a region that mixes WMMA latencies gets the line of the WMMA it refills for.
    int wmmaQueueCover(int wmmaLatency) const {
        if (!wmmaQueueOn()) return 0;
        const int cover = getPassContext().getPassFeatureConfig().dagFeatures.wmmaQueueCoverCycles;
        if (cover >= 0) return cover;
        return (effectiveWmmaQueueDepth() - 1) * std::max(1, wmmaLatency);
    }
    // WMMA refill (see PassFeatureConfig::DagFeatures::wmmaRefillMode). A refill starts when the
    // queued cover drops below the refill line (wmmaQueueCover) with room in the queue, and
    // keeps issuing WMMAs ahead of other work until it is done: Fixed after wmmaBatchSize
    // WMMAs, Dynamic once the queued cover reaches the refill target. wmmaLatency is the next
    // WMMA's latency (sizes the auto target).
    // wmmaRefillState() reads the state and says whether a refill is under way and how many
    // WMMAs it still has; wmmaRefillActive() also records that state.
    struct WmmaRefillState {
        bool active = false;
        int left = 0;
    };
    WmmaRefillState wmmaRefillState(int wmmaLatency) const {
        if (!wmmaQueueOn()) return {wmmaRefilling_, wmmaRefillLeft_};
        const auto& f = getPassContext().getPassFeatureConfig().dagFeatures;
        const bool room = outstandingWmmas() < effectiveWmmaQueueDepth();
        WmmaRefillState st{wmmaRefilling_, wmmaRefillLeft_};
        if (st.active) {
            const int target = f.wmmaRefillToCycles > 0
                                   ? f.wmmaRefillToCycles
                                   : effectiveWmmaQueueDepth() * std::max(1, wmmaLatency);
            const bool more = f.wmmaRefillMode == PassFeatureConfig::WmmaRefillMode::Fixed
                                  ? st.left > 0
                                  : queuedCoverCycles() < target;
            if (!room || !more) st.active = false;
        }
        if (!st.active && room && queuedCoverCycles() < wmmaQueueCover(wmmaLatency)) {
            st.active = true;
            st.left = std::max(1, f.wmmaBatchSize);
        }
        return st;
    }
    // Whether a refill is under way, as the pick sees it.
    bool wmmaRefillActive(int wmmaLatency) {
        if (!wmmaQueueOn()) return false;
        const WmmaRefillState st = wmmaRefillState(wmmaLatency);
        wmmaRefilling_ = st.active;
        wmmaRefillLeft_ = st.left;
        return st.active;
    }
    // Cycles until the pipe has run everything queued.
    int queuedCoverCycles() const {
        return WmmaQueueTimeline::coverCycles(queuedEnds_, coIssueCyclePos_);
    }
    // Extra cycles between an after-barrier and the before-side ds_loads on
    // the gap placement path. 0 disables the extra gap.
    int tensorLoadDsLoadGapCycles() const {
        return std::max(
            0, getPassContext().getPassFeatureConfig().dagFeatures.tensorLoadDsLoadGapCycles);
    }
    // Extra WMMAs issued before an exclusive ds_read-drain barrier pair.
    // Moving both halves together keeps the pair adjacent.
    int dsReadBarrierDelayWmmas() const {
        return std::max(
            0, getPassContext().getPassFeatureConfig().dagFeatures.dsReadBarrierDelayWmmas);
    }
    // Extra WMMAs issued before an exclusive ds_read-drain barrier pair, taken from the window
    // to the next tensor-side pair (which stays put); one WMMA is left in that window.
    int dsReadBarrierBorrowWmmas() const {
        return std::max(
            0, getPassContext().getPassFeatureConfig().dagFeatures.dsReadBarrierBorrowWmmas);
    }
    // WMMAs a tensor-side pair moves earlier, taken from the end of the window from the
    // preceding ds_read-drain pair (which stays put); one WMMA is left in that window.
    int tensorBarrierPullWmmas() const {
        return std::max(
            0, getPassContext().getPassFeatureConfig().dagFeatures.tensorBarrierPullWmmas);
    }
    // Cycles the LDS needs to return one ds_load (its return rate); 0 = off.
    int dsReadCyclesPerLoad() const {
        return std::max(0, getPassContext().getPassFeatureConfig().dagFeatures.dsReadCyclesPerLoad);
    }
    // dsReadCyclesPerLoad() capped at the even spread of the region's `dsTotal` loads over its
    // WMMAs: a ds-dense region overflows at an even pace instead of being held back until
    // deadlines force a burst. The pace and the barrier windows must use the same rate.
    int effectiveDsCyclesPerLoad(int dsTotal) const {
        int cpl = dsReadCyclesPerLoad();
        if (cpl > 0 && dsTotal > 0 && wmmaTotalThisRegion_ > 0) {
            const long long even = static_cast<long long>(wmmaTotalThisRegion_) *
                                   std::max(1, wmmaIssueConfig.latency) / dsTotal;
            cpl = static_cast<int>(std::max<long long>(1, std::min<long long>(cpl, even)));
        }
        return cpl;
    }
    bool dsReadQueueFull() const {
        return dsReadInflight_.full();
    }
    // --- VALU co-issue timeline tracker ---
    int coIssueCyclePos_ = 0;
    int activeWmmaLatency_ = 0;
    // Per-cycle flags of the pipe window, one latency segment per queued WMMA.
    // kValuSlot: coIssueWindow bit. kBlockedSlot: blockedScaleMask bit (nothing may issue).
    static constexpr uint8_t kValuSlot = WmmaQueueTimeline::kValuSlot;
    static constexpr uint8_t kBlockedSlot = WmmaQueueTimeline::kBlockedSlot;
    std::vector<uint8_t> activeWindowSlots_;
    // Last WMMA issued (valid while coIssueCyclePos_ < activeWmmaLatency_).
    DAGNode* activeWmmaNode_ = nullptr;
    // Outstanding WMMAs, oldest first, with the window position where each ends.
    std::vector<DAGNode*> queuedWmmas_;
    std::vector<int> queuedEnds_;
    WmmaQueueTimeline wmmaQueueTimeline() {
        return {coIssueCyclePos_, activeWmmaLatency_, activeWindowSlots_, queuedEnds_};
    }
    // Pointer-free copy of each queued WMMA's source registers, so the WAR gate can outlive
    // the region's DAG nodes (a region cut must not forget a WMMA still reading them).
    std::vector<std::vector<StinkyRegister>> queuedSrcs_;
    // Source registers of WMMAs still running when the last region ended: cycles from the
    // start of this region (compared with clock_) until the pipe has read them.
    struct CarriedWar {
        std::vector<StinkyRegister> srcs;
        int remaining;
    };
    std::vector<CarriedWar> carriedWar_;
    void carryQueuedWar();
    friend struct CDNA5ReadyQueueTestPeer;

    // Non-WMMA fills since the active WMMA opened its window. A dependent next
    // WMMA is held in Phase B until this reaches popcount(coIssueWindow)+1
    // (WMMA->WMMA coexec slots + 1).
    int nonWmmaFillsSinceActiveWmma_ = 0;
    // --- Even-spread fillers (dagFeatures.evenSpreadFillers) ---
    // A "filler" is any SALU/VALU op (otherQueue + valuQueue). A "window" is
    // the span between two consecutive WMMA issues.
    //
    // Problem: by default an open window is held until its full co-issue
    // length (popcount(coIssueWindow)+1, i.e. 7+1 on gfx1250) is consumed. A
    // loop body only supplies ~2 ds_loads per window, so the scheduler pulls
    // 3-6 fillers into each early window just to pad it, and the later windows
    // end up with none.
    //
    // Fix: each window is owed fillQuotaPerWindow_ fillers, computed once per
    // region in onInitRegion as ceil(fillers / WMMAs). Once the quota is met,
    // (1) the window closes early so the next WMMA can issue (Phase B), and
    // (2) further fillers are deferred unless nothing else can issue without
    // stalling (findSmallestPickableNonWmma). The quota only ever shortens a
    // window: when it cannot be met (fillers exhausted late in the region),
    // the original cycle limit still closes the window. A window can get more
    // than the quota when a hazard or dependency forces it, e.g. an
    // s_cmp/s_cmov SCC chain.
    //
    // Invariant: the quota does not touch ds_load selection (the ds pacer gates that).
    // fillsThisWindow_ is separate
    // from nonWmmaFillsSinceActiveWmma_, which counts VALU only and pads the
    // WMMA->WMMA / WMMA->VALU coexec hazards; those pads keep their full 7+1
    // length. 0 = feature off.
    int fillQuotaPerWindow_ = 0;
    int fillsThisWindow_ = 0;
    // DsOneWaitAluPerWindow: this WMMA window already issued a ds_load that
    // InsertWaitAlu would put an s_wait_alu before. Cleared when the next WMMA opens.
    bool windowTookWaitAluDs_ = false;
    // DsMaxLoadsPerGap: ds_loads issued since the last WMMA issued (one gap). Cleared when the
    // next WMMA opens and at every region start.
    int dsIssuedThisGap_ = 0;
    // Critical fillers: a SALU/VALU becomes critical kCriticalSlackWmmas windows before the
    // planned window of the prefetch / tensor_load / ds_load it feeds. It then skips the
    // quota and takes the earliest window with a free co-issue slot, or issues as soon as it
    // is ready once every remaining window is full.
    static constexpr int kCriticalSlackWmmas = 20;
    // Window by which each filler must issue so what it feeds is not delayed (INT_MAX: none).
    std::vector<int> needWindow_;
    // needWindow_ moved earlier by the WMMAs the scoreboard needs between the filler and the
    // placed op it feeds for that op to need no va_vdst. Ranks fillers, producer first.
    std::vector<int> needByWindow_;
    int regionCoIssueSlots_ = 0;
    bool isCriticalFiller(const DAGNode* n) const {
        return n->id < needWindow_.size() && needWindow_[n->id] != INT_MAX &&
               wmmaIssuedCountThisRegion_ >= needWindow_[n->id] - kCriticalSlackWmmas;
    }
    bool criticalMayIssue() const {
        if (activeWmmaNode_ == nullptr || coIssueCyclePos_ >= activeWmmaLatency_) return true;
        if (fillsThisWindow_ < popcount16(activeWmmaNode_->inst->coIssueWindow)) return true;
        const int windowsLeft = wmmaTotalThisRegion_ - wmmaIssuedCountThisRegion_;
        return regionFillerTotal_ - fillersIssuedThisRegion_ >= windowsLeft * regionCoIssueSlots_;
    }
    int regionFillerTotal_ = 0;
    int fillersIssuedThisRegion_ = 0;
    // Set by findSmallestPickableNonWmma: a ds_load / tensor_load fits this window even if
    // a free filler outranks it, so the quota must not close the window yet.
    mutable bool memWorkFitsWindow_ = false;
    bool fillQuotaMet() const {
        return fillQuotaPerWindow_ > 0 && fillsThisWindow_ >= fillQuotaPerWindow_;
    }

    // Filler v_nops to emit before the next pickOne() result (drained by
    // scheduleInDAG). Set at a dependent WMMA's issue point when no independent
    // VALU remained to fill the gap.
    int pendingFillerVNops_ = 0;

    // VGPR-MSB bank currently in effect (mirrors InsertVgprMsbPass); updated on
    // issue, reset per region. pickFreeBest prefers a free candidate matching it.
    // -1 = unknown.
    int currentMsb_ = -1;

    // WMMA gap budget (wmmaGapMsbBudget): non-WMMA picks and VGPR-MSB switches since the
    // last WMMA, and the MSB the issued order leaves in effect. Per BB, not per region:
    // InsertVgprMsbPass carries its MSB across region cuts.
    int wmmaGapInsts_ = 0;
    int wmmaGapMsbSwitches_ = 0;
    int wmmaGapMsb_ = -1;
    bool wmmaGapMsbBudgetOn() const {
        return getPassContext().getPassFeatureConfig().dagFeatures.wmmaGapMsbBudget;
    }
    bool wmmaGapSwitchesMsb(const DAGNode* n) const {
        return n->requiredMsb != -1 && n->requiredMsb != wmmaGapMsb_;
    }
    // Negative = no instruction cap.
    int wmmaGapMaxInsts() const {
        return getPassContext().getPassFeatureConfig().dagFeatures.wmmaGapMaxInsts;
    }
    // Negative = no switch cap.
    int wmmaGapMaxMsbSwitches() const {
        return getPassContext().getPassFeatureConfig().dagFeatures.wmmaGapMaxMsbSwitches;
    }
    // Whether issuing \p n keeps the gap within budget: <= wmmaGapMaxInsts instructions and
    // <= wmmaGapMaxMsbSwitches MSB switches.
    bool wmmaGapAllows(const DAGNode* n) const {
        const int maxInsts = wmmaGapMaxInsts();
        if (maxInsts >= 0 && wmmaGapInsts_ + 1 > maxInsts) return false;
        const int maxSwitches = wmmaGapMaxMsbSwitches();
        const int switches = wmmaGapMsbSwitches_ + (wmmaGapSwitchesMsb(n) ? 1 : 0);
        return maxSwitches < 0 || switches <= maxSwitches;
    }
    void noteWmmaGapPick(const DAGNode* n) {
        if (isMatrixInstruction(*n->inst)) {
            wmmaGapInsts_ = 0;
            wmmaGapMsbSwitches_ = 0;
        } else {
            ++wmmaGapInsts_;
            if (wmmaGapSwitchesMsb(n)) ++wmmaGapMsbSwitches_;
        }
        if (n->requiredMsb != -1) wmmaGapMsb_ = n->requiredMsb;
    }

    // Region ds_read totals: the relief paces against cumulative progress, so it needs the
    // region's totals as well as what has issued so far.
    int dsTotalThisRegion_ = 0;
    int dsIssuedThisRegion_ = 0;
    int wmmaTotalThisRegion_ = 0;
    // WMMAs of the region issued when its last ds_load issued (the gap it went into); -2 = none.
    int lastDsGapThisRegion_ = -2;
    // Whether that ds_load was catching up (DsSpreadPacer::catchingUp).
    bool lastDsCatchingUp_ = false;

    // (A) RAW data-ready gate. Per reg index: remaining modeled latency until a
    // producer's result is safe to consume (e.g. ds_load LDS->VGPR, 56 cyc). Any
    // long-latency producer stamps it; a consumer whose src is still in flight is
    // not "free". Decays in advanceTime. Crosses BBs via
    // BBScheduleState.dsResiduals.
    std::map<int, int> regDataReadyCounters;

    // (B) elapse-time ordering. Timeline (advanceTime clock) at which each reg
    // was last touched by any operand (dst or src) of an issued instruction. Used
    // to order already-free nodes within a bucket: prefer the node whose operands
    // were touched longest ago, so a register-overwrite (e.g. a VALU reusing a
    // just-read ds_load address) is naturally deferred behind other work.
    // Per-region; reset each region.
    std::map<int, int> regLastTouch_;
    int clock_ = 0;

    // PipeOps hazard lanes, one per rule (empty for Cycles rules). Per reg key: the
    // pipe-op ordinal at which a rule.isProducer instruction last touched that register.
    // The gap is (pipeOpCount_[rule] - stamp); only an isPipeOp issue closes it, so
    // unlike regDataReadyCounters these never decay in advanceTime. BB-wide, not per-region, so
    // distances stay meaningful across side-effect cuts.
    std::vector<std::map<int, int>> pipeOpGates_;
    // Monotonic per-rule count of isPipeOp instructions issued this BB.
    std::vector<int> pipeOpCount_;
    // Resolved distance per rule: table value, else arch policy, else derived.
    std::vector<int> pipeOpDistance_;

    WMMAIssueConfig wmmaIssueConfig;

    bool hasWMMAInRegion_ = false;

    // --- Loop head balancing ---
    bool deferFirstHeadWmmaActive_ = false;
    bool deferHeadBalanceThisRegion_ = false;

    // Per-barrier forced-issue threshold: maps StinkyInstruction* -> N.
    std::unordered_map<StinkyInstruction*, int> barrierWmmaThresholds_;
    // WMMAs dsReadBarrierBorrowWmmas moved each ds_read-drain barrier later by, both halves
    // (dsBorrowAsDeadline: not paced, only the deadline of the stage the barrier closes).
    std::unordered_map<const StinkyInstruction*, int> barrierBorrowWmmas_;
    // The threshold each tensor-side barrier half had before tensorBarrierPullWmmas moved it
    // earlier. Only a barrier the pull actually moved has an entry. The ds spread plan reads it
    // with dsPlanIgnoresTensorBarrierPull, so the pulled WMMAs do not stretch the stage the
    // barrier opens; the barrier itself keeps the pulled threshold in barrierWmmaThresholds_.
    std::unordered_map<const StinkyInstruction*, int> barrierUnpulledThresholds_;
    // Tensor-side barriers: the ones computeBarrierBeforeThresholds plans, whose dest LDS token the
    // ds_loads behind them read. That is the barrier an s_wait_tensorcnt lands on. The stage they
    // open can keep the default ds pacing (dsTensorSideBarrierDefaultPacing).
    std::unordered_set<const StinkyInstruction*> tensorSideBarriers_;
    // Per-barrier matching ds_load count collected in
    // computeBarrierBeforeThresholds.
    std::unordered_map<StinkyInstruction*, int> barrierDsLoadCounts_;
    // Per-barrier drain B (WMMA windows) the after threshold was planned with: N = base + B. The
    // last ds feeding the barrier goes at N - B, so the pacer ends its stage there.
    std::unordered_map<const StinkyInstruction*, int> barrierDrainWmmas_;
    // After barriers whose exclusive-overlap placement has spent their drain budget.
    // The overlap resolver allocates the available WMMA windows between the after and
    // before stages; it can keep the last ds_load's issue floor, but cannot also
    // promise this barrier's drain.
    std::unordered_set<const StinkyInstruction*> barrierDrainDropped_;
    // The drain the pacer keeps in front of `barrier`: its planned B, or the ds credit lifetime in
    // WMMA windows for a barrier with no after threshold.
    int barrierDrain(const StinkyInstruction& barrier) const {
        auto it = barrierDrainWmmas_.find(&barrier);
        if (it != barrierDrainWmmas_.end()) return it->second;
        const int window = std::max(1, wmmaIssueConfig.latency);
        return (dsReadCreditLifetime() + window - 1) / window;
    }
    struct BarrierBeforeOutput {
        int beforeThreshold = 0;
        int baseBeforeThreshold = 0;
        int wmmaWindowsNeeded = 0;
        int dsLoadCount = 0;
    };
    struct BarrierAfterOutput {
        int afterThreshold = 0;
        int baseAfterThreshold = 0;
        // Drain latency expressed in WMMA-window units from Step 4
        // ((latency / wmmaIssueConfig.latency) + 1). Used by Layer 2 with
        // wmmaWindowsNeeded to form the unclamped after claim window.
        int latencyWmmaBudget = 0;
        int wmmaWindowsNeeded = 0;
        int dsLoadCount = 0;
        // Step 4b parent-WMMA drain (maxParentWmmaIdx + budget). The overlap
        // afterThreshold can sit later than this. Averaging with a before
        // threshold may move earlier than that after value, but not earlier
        // than this dependency.
        int depThreshold = 0;
        // Parent WMMA index after the WmmaVgprSrcToDsWrite gap. 0 means the
        // ds_loads have no WMMA parent. Overlapping exclusive groups may pull
        // the after threshold down to this index + 1; the full drain in
        // depThreshold does not fit once the claim windows overlap.
        int maxParentWmmaIdx = 0;
    };

    int wmmaIssuedCountThisRegion_ = 0;
    bool wmmaRefilling_ = false;
    int wmmaRefillLeft_ = 0;
    DsSpreadPacer dsSpread_;
    // The region's ds_loads cost more issue cycles than its WMMAs take, so they cannot all hide
    // under a co-issue window: a ds_load the pace has released may issue outside one.
    bool dsOverflow_ = false;

    BasicBlock* currentBB_ = nullptr;
    std::vector<Layer2BarrierOverlapCandidate> layer2BarrierOverlapCandidates_;

    DAGNode* lastPickedNode_ = nullptr;

    // Set by decidePromote() each pick: which phase is forced (None = normal
    // selection) and the exact node that phase will issue. Read via isPromote()
    // to gate the phases.
    PromotePhase promotedPhase_ = PromotePhase::None;
    DAGNode* promotedNode_ = nullptr;
    // NonWmmaFill only: the queue (NonWmmaKind) promotedNode_ is popped from.
    int promotedKind_ = -1;

    // The WMMA queue was reset at the loop header's first WMMA region or by a barrier wait, and
    // promoteWmmaQueueFill() fills it before other work goes in. Ends once the queue is full; the
    // ds stages it held then count their batches from there (DsSpreadPacer::noteHeldUntil).
    bool wmmaQueueFillPending_ = false;
    bool headerFillPending_ = false;  // per BB: the loop header's first WMMA region is still ahead
    // The loop-header decision is shared by every queue reset in this loop. Keeping it on the
    // per-loop ReadyQueue makes the policy scope explicit and avoids per-reset mode changes.
    std::optional<bool> loopQueueFillPolicy_;
    // Immutable region plan used by the queue-fill gate. Node positions are in WMMA program
    // order; remainingDs_ is cleared as loads are scheduled.
    std::vector<int> wmmaPosByNode_;
    std::vector<bool> remainingDs_;
    std::vector<WmmaQueueWindow> regionWmmaWindows_;
    std::unordered_map<const StinkyInstruction*, unsigned> regionNodeId_;

    // Open SCC chain blocks handshake barriers (see cluster-barrier.md).
    unsigned openSccChain_ = 0;
    unsigned sccReadersLeft_ = 0;

    bool sccChainBlocks(const DAGNode* node) const {
        if (!clusterBarrierEnabled()) return false;
        return openSccChain_ != 0 && node->handshakeBarrier;
    }

    // Split barriers (s_barrier_signal / s_barrier_wait): the hardware holds one signal per barrier
    // id in flight, so after a signal the next barrier on that id must be a wait. sig1 sig2 wait1
    // wait2 breaks. A wait is ready only after its own signal (they share LDS tokens), so the
    // ready wait is that signal's. Other ids are free (-1 pairs nest inside an open -3). Per BB.
    std::set<int> openBarrierIds_;
    static int barrierId(const StinkyInstruction& inst) {
        if (!isBarrierSignal(inst) && !isBarrierWait(inst)) return -1;  // s_barrier: workgroup
        const auto& srcs = inst.getSrcRegs();
        return !srcs.empty() && srcs[0].dataType == StinkyRegister::Type::LiteralInt
                   ? static_cast<int>(srcs[0].getLiteralInt())
                   : -1;
    }
    bool barrierPairBlocks(const DAGNode* node) const {
        return !isBarrierWait(*node->inst) && openBarrierIds_.count(barrierId(*node->inst)) != 0;
    }
    void noteBarrierPairIssue(const DAGNode* node);

    // True when decidePromote() / pickOne() may consider issuing this barrier
    // now. A prefetch group does not hold a barrier: the barrier level is above prefetch.
    bool isBarrierEligibleNow(const DAGNode* node) const {
        return !barrierPairBlocks(node) && !sccChainBlocks(node);
    }

    // kRule3CrossLoop false: no-op (earliestClock unset).
    bool heldBackForLead(const DAGNode* node) const {
        if (!clusterBarrierEnabled()) return false;
        return clock_ < node->earliestClock;
    }

    void noteSccChainIssue(DAGNode* node);

    std::map<int, int> crossBBDsResiduals_;

    // What the number of cycles given to advanceTime() means. There is no default: every caller
    // says which, so a span is never converted twice.
    //  Elapsed   - wall time already (a wait, the distance to a window end, barrier latency).
    //  Issue     - the wave needs this many issue cycles; a blocked (LD_SCALE) cycle inside the
    //              span stalls it for one more (queue model only, queued windows are concatenated).
    //  ValuIssue - the same for a VALU, which can only issue in the window's co-issue slots.
    enum class TimeKind { Elapsed, Issue, ValuIssue };
    void advanceTime(int cycles, TimeKind kind);
    void updateWMMAStatus(DAGNode* node);
    void stampDataReady(const StinkyInstruction& inst, int extraDelay = 0);
    void touchOperands(const StinkyInstruction& inst);
    int getMaxSrcDataWait(DAGNode* node) const;
    bool destOverlapsActiveWmmaSrc(DAGNode* node) const;
    bool pipeOpGateBlocks(DAGNode* node) const;
    bool warGateRelieved(DAGNode* ds) const;
    bool dsWarClear(DAGNode* ds) const;
    // dagFeatures.prefetchLeadWmmas for this basic block (StageWmmaCounter, set in onInit).
    int blockPrefetchLead_ = 0;
    // Earliest WMMA count at which each prefetch may issue (blockPrefetchLead_).
    std::unordered_map<const StinkyInstruction*, int> prefetchEarliestWmma_;
    // Single-stage loop body (tensilelite: no HalfPLR), signalled by a short prefetch lead.
    bool singleStageLoop() const {
        const int lead = blockPrefetchLead_;
        return lead > 0 && lead < StageWmmaCounter::kSingleStageLeadBelow;
    }
    // Issued now, `node` would cost an s_wait_alu: the scoreboard needs more instructions between
    // its address VALUs and it to hide the va_vdst wait. Only WMMAs are counted so far.
    bool needsMoreInstsBeforeIssue(const DAGNode* node) const {
        return waitAlu_ && waitAlu_->untilFree(*node->inst, WaitAluHideOp::Wmma, formWmma_) > 0;
    }
    bool prefetchHeldForLead(const DAGNode* node) const {
        auto it = prefetchEarliestWmma_.find(node->inst);
        if (it != prefetchEarliestWmma_.end() && wmmaIssuedCountThisRegion_ < it->second)
            return true;
        // Single-stage loop: the group waits until its address VALUs' va_vdst is hidden, as
        // develop's hazard gate did. This hold does not delay the stage barrier.
        return singleStageLoop() && isGlobalPrefetch(*node->inst) &&
               needsMoreInstsBeforeIssue(node);
    }
    // Some memory op the scoreboard still holds (unplacedMemWaitsOut) is waiting in a queue.
    bool heldMemOpPending() const {
        for (const ReadySetByDAGid* q : {&otherQueue, &valuQueue, &prefetchQueue})
            for (DAGNode* n : *q)
                if (unplacedMemWaitsOut(n)) return true;
        return false;
    }
    // A prefetch or VMEM load no level placed (no prefetch lead) whose va_vdst the WMMAs still
    // ready to issue would hide: it waits for them, as far as the scoreboard needs and no further.
    bool unplacedMemWaitsOut(const DAGNode* node) const {
        if (!waitAlu_) return false;
        const StinkyInstruction& inst = *node->inst;
        if (!isGlobalPrefetch(inst) && !isBufferMemLoad(inst) && !isGlobalMemLoad(inst))
            return false;
        if (prefetchEarliestWmma_.count(&inst)) return false;
        return needsMoreInstsBeforeIssue(node);
    }
    // A filler feeding a prefetch's address; never strict-held, or it lands right in
    // front of the prefetch and turns into a va_vdst stall.
    bool feedsPrefetch(const DAGNode* node, int depth) const {
        if (regionDag_ == nullptr || node->id >= regionDag_->graph.size()) return false;
        for (unsigned succ : regionDag_->graph[node->id]) {
            const DAGNode& s = regionDag_->nodes[succ];
            if (prefetchEarliestWmma_.count(s.inst)) return true;
            if (depth > 0 && (isVectorALU(*s.inst) || isScalarALU(*s.inst)) &&
                feedsPrefetch(&s, depth - 1))
                return true;
        }
        return false;
    }
    // Whether `node` (directly, or through up to `depth` ALU ops) feeds an op a higher level
    // places: a ds, VMEM, prefetch or tensor_load. Fillers and WMMAs do not count.
    bool feedsPlacedOp(const DAGNode* node, int depth) const {
        if (regionDag_ == nullptr || node->id >= regionDag_->graph.size()) return false;
        for (unsigned succ : regionDag_->graph[node->id]) {
            const DAGNode& s = regionDag_->nodes[succ];
            const StinkyInstruction& inst = *s.inst;
            const bool alu = isVectorALU(inst) || isScalarALU(inst) || isTranscendental(inst);
            if (!alu && !isMatrixInstruction(inst) && !isBarrier(inst)) return true;
            if (depth > 0 && alu && feedsPlacedOp(&s, depth - 1)) return true;
        }
        return false;
    }
    // InsertWaitAlu's own scoreboard over this BB's final order
    // (dagFeatures.waitAluHoldStrictCount). A filler it would put an s_wait_alu before is held, so
    // the DAG and the pass agree.
    std::unique_ptr<WaitAluTracker> waitAlu_;
    // A filler InsertWaitAlu would put a strict s_wait_alu before (count <=
    // waitAluHoldStrictCount; in multi-stage loops any vm_vsrc count) is held until the
    // holdWindows (waitAluHoldWindows if set, else waitAluHoldWideWindows ? 6 : 2) WMMA windows before the next s_barrier_wait,
    // where the wave stalls anyway. With waitAluHoldFirstWaitOnly that wait is the first one after
    // the filler became ready, and a filler with no dependency path to it is held until the wait
    // has issued, so it lands after the barrier instead of in those windows. A filler the wait
    // depends on stays in those windows. Not held when it is the last pending predecessor of real
    // work, feeds a prefetch's address, or no barrier wait is ahead.
    bool needsWaitAlu(const DAGNode* node) const {
        return waitAlu_ && needsWaitAlu(node, waitAlu_->query(*node->inst));
    }
    // A ds_load InsertWaitAlu would put an s_wait_alu immediately before.
    bool dsNeedsWaitAlu(const DAGNode* node) const {
        return waitAlu_ && node && waitAlu_->query(*node->inst).any();
    }
    // Hold a second wait-alu ds_load until the next WMMA. With no WMMA queued the
    // ds_load still issues, so a window that cannot advance does not stall.
    // dsCatchUpSkipWmma: a ds_load skips the N gaps after a gap that issued a ds_load when
    // either of them is catching up. With no WMMA queued it still issues.
    // A ds_load of a stage that keeps the default pacing (dsTensorSideBarrierDefaultPacing) runs
    // with the default skip, not the configured one. A stage that only has its own batch width
    // (dsTensorSideBatchWmmas) keeps the configured skip.
    // A ds_load that is catching up, or (dsCatchUpSkipPastEnd) one whose stage is past its end.
    // dsBorrowAsDeadline: a load of a stage with a grace span that is past its paced batches keeps
    // the skip until the deadline, whatever dsCatchUpSkipPastEnd says, and not from it on.
    bool dsCatchingUpForSkip(const DAGNode* ds) const {
        if (dsSpread_.catchingUp(ds->id, wmmaIssuedCountThisRegion_)) return true;
        if (getPassContext().getPassFeatureConfig().dagFeatures.dsBorrowAsDeadline &&
            dsSpread_.hasGrace(ds->id))
            return dsSpread_.inGrace(ds->id, wmmaIssuedCountThisRegion_);
        return getPassContext().getPassFeatureConfig().dagFeatures.dsCatchUpSkipPastEnd &&
               dsSpread_.pastEnd(ds->id, wmmaIssuedCountThisRegion_);
    }
    bool dsCatchUpGapHeld(const DAGNode* ds) const {
        const auto& dagFeatures = getPassContext().getPassFeatureConfig().dagFeatures;
        const int skip = dagFeatures.dsTensorSideBarrierDefaultPacing &&
                                 dsSpread_.defaultPacing(ds->id)
                             ? PassFeatureConfig::DagFeatures{}.dsCatchUpSkipWmma
                             : dagFeatures.dsCatchUpSkipWmma;
        const int sinceDs = wmmaIssuedCountThisRegion_ - lastDsGapThisRegion_;
        if (dagFeatures.dsBorrowAsDeadline &&
            dsSpread_.pastDeadline(ds->id, wmmaIssuedCountThisRegion_))
            return false;
        if (skip <= 0 || wmmaQueue.empty() || sinceDs < 1 || sinceDs > skip) return false;
        return lastDsCatchingUp_ || dsCatchingUpForSkip(ds);
    }
    bool dsSecondWaitAluHeld(const DAGNode* ds) const {
        if (!windowTookWaitAluDs_ || wmmaQueue.empty()) return false;
        if (!getPassContext().getPassFeatureConfig().dagFeatures.dsOneWaitAluPerWindow)
            return false;
        return dsNeedsWaitAlu(ds);
    }
    // dsMaxLoadsPerGap: no more than N ds_loads between two WMMAs. Past the cap the ds_load waits
    // for the next WMMA. With no WMMA queued it still issues, so the cap never stalls the region.
    // A value <= 0 (the default is -1) is no limit.
    bool dsGapCapHeld() const {
        const int cap = getPassContext().getPassFeatureConfig().dagFeatures.dsMaxLoadsPerGap;
        return cap > 0 && dsIssuedThisGap_ >= cap && !wmmaQueue.empty();
    }
    // A ds_load that may not issue in the current WMMA gap: the second wait-alu ds_load of a
    // window (DsOneWaitAluPerWindow) or one past the gap's cap (DsMaxLoadsPerGap).
    bool dsHeldThisGap(const DAGNode* ds) const {
        return dsSecondWaitAluHeld(ds) || dsGapCapHeld();
    }
    bool needsWaitAlu(const DAGNode* node, const WaitAluNeed& need) const {
        if (!waitAlu_) return false;
        const int strict =
            getPassContext().getPassFeatureConfig().dagFeatures.waitAluHoldStrictCount;
        if (strict < 0) return false;
        // Multi-stage loops: any vm_vsrc wait drains older LDS reads, so it is strict at any
        // count. Single-stage loops run ds_loads up to the barrier and keep the count rule.
        const int lead = blockPrefetchLead_;
        const bool vsrcAlways = lead >= StageWmmaCounter::kSingleStageLeadBelow;
        const bool strictWait = (need.vmVsrc >= 0 && (vsrcAlways || need.vmVsrc <= strict)) ||
                                (need.vaVdst >= 0 && need.vaVdst <= strict);
        if (!strictWait || unblocksWork(node, 3) || feedsPrefetch(node, 2)) return false;
        // The wait it is held for: the first one it has not passed yet, or with
        // waitAluHoldFirstWaitOnly the first one after it became ready.
        const bool firstWaitOnly =
            getPassContext().getPassFeatureConfig().dagFeatures.waitAluHoldFirstWaitOnly;
        const auto& dagFeatures = getPassContext().getPassFeatureConfig().dagFeatures;
        const int holdWindows =
            dagFeatures.waitAluHoldWindows > 0 ? dagFeatures.waitAluHoldWindows
            : dagFeatures.waitAluHoldWideWindows ? 6
                                                 : 2;
        int since = wmmaIssuedCountThisRegion_;
        if (firstWaitOnly) {
            auto ready = readyWmmaCount_.find(node->inst);
            since = ready != readyWmmaCount_.end() ? ready->second : 0;
        }
        for (const auto& [w, barrier] : barrierWaitWindows_) {
            if (since > w) continue;  // already past this wait
            // Hold until holdWindows windows before the wait. A filler that would take one of
            // those windows, and that the wait does not depend on, stays held until the wait issues.
            if (!firstWaitOnly || reachesBarrier(node, barrier))
                return wmmaIssuedCountThisRegion_ < w - holdWindows;
            return !barriersIssuedThisRegion_.count(barrier);
        }
        return false;
    }
    // True when some successor chain of \p node reaches \p barrier, so the filler cannot move
    // past that wait.
    bool reachesBarrier(const DAGNode* node, StinkyInstruction* barrier) const {
        if (regionDag_ == nullptr || barrier == nullptr || node->inst == nullptr) return false;
        const auto from = regionDag_->instToId.find(node->inst);
        const auto to = regionDag_->instToId.find(barrier);
        if (from == regionDag_->instToId.end() || to == regionDag_->instToId.end()) return false;
        return hasPath(regionDag_->graph, from->second, to->second);
    }
    // Whether placing `node` later can drop the s_wait_alu it needs now. A wait no count of
    // WMMAs or FIFO ops hides, such as an EXEC writer's drain, stays wherever it goes. The
    // producer of a placed op (a ds, VMEM or prefetch address, the last input of real work) never
    // moves later: that only brings it closer to its consumer, where it costs a stricter wait.
    bool waitAluAvoidable(const DAGNode* node, const WaitAluNeed& need) const {
        if (!waitAlu_ || !need.any()) return false;
        if (unblocksWork(node, 3) || feedsPlacedOp(node, 2)) return false;
        if (need.vaVdst >= 0 &&
            waitAlu_->untilFree(*node->inst, WaitAluHideOp::Wmma, formWmma_) < 0)
            return false;
        if (need.vmVsrc >= 0 &&
            waitAlu_->untilFree(*node->inst, WaitAluHideOp::Flat, formWmma_) < 0)
            return false;
        return true;
    }
    // The BB's first matrix op, which fixes the form the va_vdst hide counts before one issues.
    const StinkyInstruction* formWmma_ = nullptr;
    // Planned WMMA window and the s_barrier_wait, ascending by window.
    std::vector<std::pair<int, StinkyInstruction*>> barrierWaitWindows_;
    // Barrier instructions already issued in this region.
    std::unordered_set<const StinkyInstruction*> barriersIssuedThisRegion_;
    // WMMAs issued in this region when each node became ready (push), for
    // waitAluHoldFirstWaitOnly.
    std::unordered_map<const StinkyInstruction*, int> readyWmmaCount_;
    // The region DAG being drained (live inDegree), for unblocksWork().
    const RegionDAG* regionDag_ = nullptr;
    bool unblocksWork(const DAGNode* node, int depth) const {
        if (regionDag_ == nullptr || node->id >= regionDag_->graph.size()) return true;
        for (unsigned succ : regionDag_->graph[node->id]) {
            const DAGNode& s = regionDag_->nodes[succ];
            if (s.inDegree != 1) continue;
            const bool filler = isVectorALU(*s.inst) || isScalarALU(*s.inst);
            if (!filler || (depth > 0 && unblocksWork(&s, depth - 1))) return true;
        }
        return false;
    }
    void stampPipeOpGates(const StinkyInstruction& inst);
    int nodeElapseKey(DAGNode* node) const;
    DAGNode* pickFreeBest(const ReadySetByDAGid& queue, int* outWait = nullptr,
                          bool allowHiddenStall = false) const;
    std::pair<DAGNode*, int> findMostReadyWMMA() const;
    DAGNode* pickOneFromWMMA(DAGNode* pick = nullptr);
    bool findSmallestPickableNonWmma(DAGNode* pickedDS, DAGNode** outNode, int* kindOut,
                                     int* outWait = nullptr) const;

    bool findOldestFallbackNonWmma(DAGNode* pickedDS, DAGNode** outNode, int* kindOut,
                                   int* outWait = nullptr) const;

    // Promotion = a pure decision + a per-phase gate, run once before the normal
    // phases. decidePromote() records which phase must fire now (promotedPhase_)
    // and the exact node it will issue (promotedNode_), mutating no queue. Each
    // phase guards its body with isPromote(ThisPhase): when nothing is promoted
    // every phase runs normally; when something is promoted only that phase runs,
    // so the promoted node issues through its own existing phase.
    //
    // Forcing rules are ranked by the placement priority chain, highest first. A
    // new rule is a promoteDue*() function plus one row in decidePromote()'s rule
    // table at its level; a rule at an in-between level is a new enumerator.
    // A rule returns true once it has set promotedNode_.
    enum class PlacementLevel { Barrier, LastDs, Prefetch, WmmaQueue, DsPacer, Filler };
    void decidePromote();
    void promote(PromotePhase phase, DAGNode* node, int kind = -1);
    bool promoteDueBarrier();
    bool promoteDueLastDs();
    bool promotePrefetchAddressValu();
    bool promotePrefetchAtWindow();
    bool promoteWmmaQueueFill();
    bool loopHeadQueueFillPolicyAllowsBurst();
    bool issuableNow(DAGNode* node) const;
    DAGNode* bestDsRead() const;
    bool loopHeadBalanceHoldsWmma() const;
    bool coexecSpacingHoldsWmma(const DAGNode* wmma, bool hasPickableNonWmma) const;
    bool isPromote(PromotePhase phase) const {
        return promotedPhase_ == PromotePhase::None || promotedPhase_ == phase;
    }
    std::unordered_map<StinkyInstruction*, BarrierAfterOutput> computeBarrierAfterThresholds(
        IRList::iterator regionStart, IRList::iterator regionEnd);
    std::unordered_map<StinkyInstruction*, BarrierBeforeOutput> computeBarrierBeforeThresholds(
        IRList::iterator regionStart, IRList::iterator regionEnd);
    int computeWmmaWindowsNeeded(int dsLoadCount) const;
    bool isValuPickable() const;
    bool isBlockedCycle(int pos) const;
    void appendWindowSegment(const StinkyInstruction& wmma);
    void resetActiveWindow();
    void pruneWmmaQueue();
    int outstandingWmmas() const;
    int soonestQueueEnd() const;
    int freeCoIssueSpace() const;
    int preFirstWmmaStallShadow() const;
    DAGNode* popNonWmma(DAGNode* node, int pickKind);

    void restoreCrossBBStateFromLoop();

   public:
    explicit CDNA5ReadyQueue(const PassContext& passCtx)
        : ReadyQueue(passCtx),
          config_(cdna5ConfigForArch(passCtx.getGemmTileConfig().arch)),
          hw_(passCtx.getHWModel()),
          pipeOpGates_(hw_.hazards.numRules),
          pipeOpCount_(hw_.hazards.numRules, 0),
          pipeOpDistance_(hw_.hazards.numRules, 0) {}

    DAGNode* pickOne() override;
    void push(DAGNode* node) override;
    std::vector<Layer2BarrierOverlapCandidate> takeLayer2BarrierOverlapCandidates() override {
        return std::exchange(layer2BarrierOverlapCandidates_, {});
    }
    bool empty() const override;

    // Build the coexec filler v_nops counted during the last pickOne() as
    // detached insts.
    std::vector<StinkyInstruction*> takePendingFillerInsts() override {
        std::vector<StinkyInstruction*> fillers;
        if (pendingFillerVNops_ > 0) {
            const auto& arch = getPassContext().getGemmTileConfig().arch;
            const GfxArchID archId = getGfxArchID(arch[0], arch[1], arch[2]);
            const HwInstDesc* vnopDesc = getMCIDByUOp(GFX::v_nop, archId);
            fillers.reserve(pendingFillerVNops_);
            for (int i = 0; i < pendingFillerVNops_; ++i)
                fillers.push_back(IRBase::createIR<StinkyInstruction>(vnopDesc));
        }
        pendingFillerVNops_ = 0;
        return fillers;
    }

    void onInit(IRList::iterator regionStart, IRList::iterator regionEnd) override;

    void onInitRegion(IRList::iterator regionStart, IRList::iterator regionEnd,
                      IRList::iterator blockBegin, const RegionDependencies& deps) override;

    void onFinishBB() override;
    void onScheduled(const StinkyInstruction& inst) override {
        PASS_DEBUG({
            if (isBarrier(inst))
                std::cerr << "[CDNA5 barrierCover] wmmaIssued=" << wmmaIssuedCountThisRegion_
                          << " queuedCover=" << queuedCoverCycles() << "\n";
        });
        if (waitAlu_) waitAlu_->commit(inst);
        const auto nodeIt = regionNodeId_.find(&inst);
        if (nodeIt != regionNodeId_.end()) {
            const unsigned id = nodeIt->second;
            if (id < remainingDs_.size() && isDSRead(inst)) remainingDs_[id] = false;
        }
        if (wmmaQueueFillPending_ && outstandingWmmas() >= effectiveWmmaQueueDepth()) {
            wmmaQueueFillPending_ = false;
            dsSpread_.noteHeldUntil(wmmaIssuedCountThisRegion_);
        }
    }
};

// True when \p pos -- cycles elapsed since the active matrix op issued -- lands
// on a cycle of its window the hardware occupies outright (LD_SCALE, on a scale
// WMMA). No instruction of any pipe can issue there. The mask is end-anchored,
// so bit 0 is the window's last cycle.
bool CDNA5ReadyQueue::isBlockedCycle(int pos) const {
    return WmmaQueueTimeline::isBlocked(activeWindowSlots_, activeWmmaLatency_, pos);
}

// Append \p wmma's latency cycles to the pipe window, each keeping its own coIssueWindow /
// blockedScaleMask bit. A WMMA queued behind another starts in the matrix pipe when the
// previous one finishes, so its segment follows on.
void CDNA5ReadyQueue::appendWindowSegment(const StinkyInstruction& wmma) {
    wmmaQueueTimeline().append({wmma.latencyCycles, wmma.issueCycles, wmma.coIssueWindow,
                                wmma.getHwInstDesc()->blockedScaleMask});
}

void CDNA5ReadyQueue::resetActiveWindow() {
    wmmaQueueTimeline().reset();
    activeWmmaNode_ = nullptr;
    queuedWmmas_.clear();
    queuedSrcs_.clear();
}

// Region cut: the WMMAs still in the pipe keep reading their sources, so remember them for
// the WAR gate (pointer-free; the nodes die with the region). Queue model only.
void CDNA5ReadyQueue::carryQueuedWar() {
    std::vector<CarriedWar> next;
    if (wmmaQueueOn()) {
        for (CarriedWar& c : carriedWar_) {
            if (c.remaining > clock_) next.push_back({std::move(c.srcs), c.remaining - clock_});
        }
        for (size_t i = 0; i < queuedEnds_.size(); ++i) {
            if (queuedEnds_[i] > coIssueCyclePos_)
                next.push_back({queuedSrcs_[i], queuedEnds_[i] - coIssueCyclePos_});
        }
    }
    carriedWar_ = std::move(next);
}

// Number of queued WMMAs the pipe has not finished yet.
int CDNA5ReadyQueue::outstandingWmmas() const {
    return WmmaQueueTimeline::outstanding(queuedEnds_, coIssueCyclePos_);
}

// Cycles until the oldest unfinished queued WMMA ends (INT_MAX if none).
int CDNA5ReadyQueue::soonestQueueEnd() const {
    return WmmaQueueTimeline::soonestEnd(queuedEnds_, coIssueCyclePos_);
}

// Drop the queued WMMAs the pipe has finished (the newest stays as the active WMMA). A continuously
// fed queue never closes its window, so drop the cycles already behind the position now and then to
// keep the window short.
void CDNA5ReadyQueue::pruneWmmaQueue() {
    const int removed = wmmaQueueTimeline().prune();
    for (int i = 0; i < removed; ++i) {
        queuedWmmas_.erase(queuedWmmas_.begin());
        queuedSrcs_.erase(queuedSrcs_.begin());
    }
}

// Cycles of genuinely free latency shadow left in the active op's window: it
// ends at the window close, or at the first blocked cycle if one comes sooner.
int CDNA5ReadyQueue::freeCoIssueSpace() const {
    return WmmaQueueTimeline::freeCoIssueSpace(activeWindowSlots_, coIssueCyclePos_,
                                               activeWmmaLatency_);
}

// Before the region's first WMMA there is no co-issue window, but the most-ready
// WMMA still stalls on its own sources. Work that finishes issuing within that
// stall does not delay the WMMA. 0 once a WMMA has issued or when it is ready.
int CDNA5ReadyQueue::preFirstWmmaStallShadow() const {
    if (wmmaIssuedCountThisRegion_ != 0 || wmmaQueue.empty()) return 0;
    return std::max(0, findMostReadyWMMA().second);
}

// Advance the co-issue timeline and the elapse-time clock, and decay the RAW
// data-ready counters. \p kind says what \p cycles is (see TimeKind).
void CDNA5ReadyQueue::advanceTime(int cycles, TimeKind kind) {
    WmmaQueueTimeline::AdvanceKind timelineKind = WmmaQueueTimeline::AdvanceKind::Elapsed;
    if (kind == TimeKind::ValuIssue)
        timelineKind = WmmaQueueTimeline::AdvanceKind::ValuIssue;
    else if (kind == TimeKind::Issue && wmmaQueueOn())
        timelineKind = WmmaQueueTimeline::AdvanceKind::Issue;
    cycles = wmmaQueueTimeline().advance(cycles, timelineKind);
    clock_ += cycles;
    globalReadInflight_.advance(cycles);
    dsReadInflight_.advance(cycles);
    for (auto it = regDataReadyCounters.begin(); it != regDataReadyCounters.end();) {
        it->second -= cycles;
        if (it->second <= 0)
            it = regDataReadyCounters.erase(it);
        else
            ++it;
    }
}

// After a picked instruction: advance the co-issue timeline. Barriers use
// result latency (latencyCycles); VALU/transcendentals use co-issue-aware issue
// progress; others use issueCycles.
void CDNA5ReadyQueue::updateWMMAStatus(DAGNode* node) {
    int cycles = node->inst->issueCycles;
    TimeKind kind = TimeKind::Issue;
    if (isBarrier(*node->inst)) {
        cycles = node->inst->latencyCycles;
        kind = TimeKind::Elapsed;
    } else if (isVectorALU(*node->inst) || isTranscendental(*node->inst)) {
        kind = TimeKind::ValuIssue;
    } else if (isDSRead(*node->inst)) {
        cycles = dsIssueCost(*node->inst);
    }
    advanceTime(cycles, kind);
}

// True if VALU can be picked in the current co-issue timeline position.
bool CDNA5ReadyQueue::isValuPickable() const {
    if (coIssueCyclePos_ >= activeWmmaLatency_) return true;
    return (activeWindowSlots_[coIssueCyclePos_] & WmmaQueueTimeline::kValuSlot) != 0;
}

// Remove a specific non-WMMA node from its queue by kind (0=global, 1=local, 4=prefetch,
// 2=other, 3=valu), update all scheduling counters, and return the node.
DAGNode* CDNA5ReadyQueue::popNonWmma(DAGNode* node, int pickKind) {
    assert(node != nullptr);
    if (pickKind == kGlobalRead) {
        globalReadQueue.erase(node);
        globalReadCounter++;
        if (globalReadQueueDepth() > 0) globalReadInflight_.push(globalReadDrainLatency());
    } else if (pickKind == kLocalRead) {
        localReadQueue.erase(node);
        ++dsIssuedThisRegion_;
        lastDsGapThisRegion_ = wmmaIssuedCountThisRegion_;
        ++dsIssuedThisGap_;
        lastDsCatchingUp_ = dsCatchingUpForSkip(node);
        dsReadInflight_.push(dsReadCreditLifetime(*node->inst));
        dsSpread_.noteIssue(node->id, wmmaIssuedCountThisRegion_);
        // Query before onScheduled commits this ds, so the flag is the wait
        // InsertWaitAlu would place in front of it.
        if (getPassContext().getPassFeatureConfig().dagFeatures.dsOneWaitAluPerWindow &&
            dsNeedsWaitAlu(node))
            windowTookWaitAluDs_ = true;
    } else if (pickKind == kOther) {
        otherQueue.erase(node);
    } else if (pickKind == kPrefetch) {
        prefetchQueue.erase(node);
    } else {
        assert(pickKind == kValu);
        valuQueue.erase(node);
    }
    // WMMA->VALU: if this VALU depends on the active WMMA's D and fewer than
    // slots fills landed (no independent VALU left to space it), emit the
    // shortfall as v_nops before it.
    if (pickKind == kValu) {
        for (const DAGNode* wmma : queuedWmmas_) {
            if (!wmmaToValuCoexecOverlap(*wmma->inst, *node->inst)) continue;
            const int slots = popcount16(wmma->inst->coIssueWindow);
            const int shortfall = slots - nonWmmaFillsSinceActiveWmma_;
            if (shortfall > 0) {
                pendingFillerVNops_ = std::max(pendingFillerVNops_, shortfall);
                // Credit fillers as slot fills so a later dependent VALU in this window
                // is not re-padded.
                nonWmmaFillsSinceActiveWmma_ += shortfall;
            }
        }
    }
    // Only VALU-pipe ops fill a coexec slot.
    if (pickKind == kValu) nonWmmaFillsSinceActiveWmma_++;
    if (pickKind == kOther || pickKind == kValu) {
        fillsThisWindow_++;  // a prefetch issued from otherQueue (no lead) still takes a slot
        if (!isGlobalPrefetch(*node->inst)) fillersIssuedThisRegion_++;  // as regionFillerCount
    }
    // (A) RAW: stamp this producer's dest data-ready latency (e.g. ds_load).
    // (B) elapse: record the timeline touch for all operands (dst + src).
    touchOperands(*node->inst);
    updateWMMAStatus(node);
    stampDataReady(*node->inst);
    // Advance the tracked MSB bank; ops with no opinion (-1) leave it unchanged.
    if (node->requiredMsb != -1) currentMsb_ = node->requiredMsb;
    if (deferHeadBalanceThisRegion_) deferFirstHeadWmmaActive_ = false;
    return node;
}

// (A) RAW stamp: record each dest reg's data-ready latency. Skip when
// latencyCycles <= issueCycles: after a pick, updateWMMAStatus ->
// advanceTime(issueCycles) runs before the next pickOne and would immediately
// decay such a stamp to 0, so it can never gate a consumer. Skipping it makes
// the dominant gfx1250 case (VALU/SALU latency == issue == 1) a no-op with no
// map churn; only ds_load (56) and rare latency-2 ops persist.
void CDNA5ReadyQueue::stampDataReady(const StinkyInstruction& inst, int extraDelay) {
    if (inst.latencyCycles <= inst.issueCycles) return;
    for (const StinkyRegister& dst : inst.getDestRegs()) {
        if (!dst.isRegister() || isPseudoReg(dst)) continue;
        for (unsigned off = 0; off < dst.reg.num; ++off)
            regDataReadyCounters[regDepKey(dst.reg.type, dst.reg.idx + off)] =
                inst.latencyCycles - inst.issueCycles + extraDelay;
    }
}

// (B) elapse touch: record the current timeline clock for every operand reg
// (dst + src) of an issued instruction, so a later node reusing a just-touched
// reg can be deferred.
void CDNA5ReadyQueue::touchOperands(const StinkyInstruction& inst) {
    for (const StinkyRegister& dst : inst.getDestRegs()) {
        if (!dst.isRegister() || isPseudoReg(dst)) continue;
        for (unsigned off = 0; off < dst.reg.num; ++off)
            regLastTouch_[regDepKey(dst.reg.type, dst.reg.idx + off)] = clock_;
    }
    for (const StinkyRegister& src : inst.getSrcRegs()) {
        if (!src.isRegister() || isPseudoReg(src)) continue;
        for (unsigned off = 0; off < src.reg.num; ++off)
            regLastTouch_[regDepKey(src.reg.type, src.reg.idx + off)] = clock_;
    }
}

// (A) RAW data-ready gate: max outstanding data-ready latency over a node's src
// VGPRs. Returns 0 if all src data is ready (safe to consume), >0 if hardware
// would stall.
int CDNA5ReadyQueue::getMaxSrcDataWait(DAGNode* node) const {
    int maxLat = 0;
    for (const StinkyRegister& srcReg : node->inst->getSrcRegs()) {
        if (!srcReg.isRegister()) continue;
        for (unsigned off = 0; off < srcReg.reg.num; ++off) {
            auto it = regDataReadyCounters.find(regDepKey(srcReg.reg.type, srcReg.reg.idx + off));
            if (it != regDataReadyCounters.end() && it->second > maxLat) maxLat = it->second;
        }
    }
    return maxLat;
}

// True if issuing \p node now would risk a co-execution hazard: while the WMMA
// that opened the current latency window is still in flight, \p node's dest
// VGPRs overlap that WMMA's src VGPRs, so the write could clobber a source the
// WMMA is still reading.
bool CDNA5ReadyQueue::destOverlapsActiveWmmaSrc(DAGNode* node) const {
    if (node == nullptr) return false;
    for (const CarriedWar& c : carriedWar_) {
        if (c.remaining <= clock_) continue;  // finished: sources read
        for (const StinkyRegister& dstReg : node->inst->getDestRegs()) {
            if (!dstReg.isRegister() || isPseudoReg(dstReg)) continue;
            for (const StinkyRegister& srcReg : c.srcs) {
                if (!srcReg.isRegister() || isPseudoReg(srcReg)) continue;
                if (dstReg.isOverlap(srcReg)) return true;
            }
        }
    }
    if (activeWmmaNode_ == nullptr) return false;
    if (coIssueCyclePos_ >= activeWmmaLatency_) return false;
    for (const StinkyRegister& dstReg : node->inst->getDestRegs()) {
        if (!dstReg.isRegister() || isPseudoReg(dstReg)) continue;
        for (size_t i = 0; i < queuedWmmas_.size(); ++i) {
            if (queuedEnds_[i] <= coIssueCyclePos_) continue;  // finished: sources read
            for (const StinkyRegister& srcReg : queuedWmmas_[i]->inst->getSrcRegs()) {
                if (!srcReg.isRegister() || isPseudoReg(srcReg)) continue;
                if (dstReg.isOverlap(srcReg)) return true;
            }
        }
    }
    return false;
}

// mode2 WAR gate relief: a gated load may issue before its pipe-op distance closes when its stage
// is behind its even line (DsSpreadPacer), or when the region's last WMMA has issued, since no
// later WMMA can close the gap. warGateStrictFirst: the first ds_load of a WMMA gap is not relieved
// by being behind, so it waits out the gate; the ds_loads after it in the gap still are.
bool CDNA5ReadyQueue::warGateRelieved(DAGNode* ds) const {
    if (wmmaTotalThisRegion_ > 0 && wmmaIssuedCountThisRegion_ >= wmmaTotalThisRegion_) return true;
    if (dsIssuedThisGap_ == 0 &&
        getPassContext().getPassFeatureConfig().dagFeatures.warGateStrictFirst)
        return false;
    return dsSpreadOn() && dsSpread_.behind(ds->id, wmmaIssuedCountThisRegion_) > 0;
}

// May \p ds issue without overwriting a register a queued WMMA still reads? Two checks, one answer:
// the pipe-op gate holds a load too close after its WMMA reader (a heuristic that avoids an
// s_wait_alu, lifted when the region is behind its ds rate), and the overlap check against the
// queued WMMAs' sources (what the hardware does).
bool CDNA5ReadyQueue::dsWarClear(DAGNode* ds) const {
    if (!warGateRelieved(ds) && pipeOpGateBlocks(ds)) return false;
    return !destOverlapsActiveWmmaSrc(ds);
}

// PipeOps hazard lanes: true when node is a rule.isConsumer whose dest regs are still
// inside the gap opened by a rule.isProducer read. The gap is measured in issued pipe ops
// (what va_vdst encodes), so no amount of elapsed time closes it -- only issuing another
// isPipeOp instruction does. That is why this reports a veto rather than joining the
// cycles wait channel of getMaxSrcDataWait.
bool CDNA5ReadyQueue::pipeOpGateBlocks(DAGNode* node) const {
    // Nothing to recover without va_vsrc tracking: the gate is pure cost there.
    if (!getPassContext().getPassFeatureConfig().dagFeatures.enableESM2TrackValuVsrc) return false;
    if (node == nullptr) return false;
    for (int ruleIdx = 0; ruleIdx < hw_.hazards.numRules; ++ruleIdx) {
        const HazardRule& rule = hw_.hazards.rules[ruleIdx];
        if (rule.unit != HazardUnit::PipeOps || rule.dir != HazardDir::ReadThenWrite) continue;
        const int distance = pipeOpDistance_[ruleIdx];
        if (distance <= 0 || !rule.isConsumer(*node->inst)) continue;
        const auto& gate = pipeOpGates_[ruleIdx];
        if (gate.empty()) continue;
        for (const StinkyRegister& dstReg : node->inst->getDestRegs()) {
            if (!dstReg.isRegister() || isPseudoReg(dstReg) || dstReg.reg.type != rule.regType)
                continue;
            for (unsigned off = 0; off < dstReg.reg.num; ++off) {
                auto it = gate.find(regDepKey(dstReg.reg.type, dstReg.reg.idx + off));
                if (it != gate.end() && (pipeOpCount_[ruleIdx] - it->second) < distance)
                    return true;
            }
        }
    }
    return false;
}

// Advance each PipeOps lane whose isPipeOp matches, and stamp the regs this instruction
// reads as a rule.isProducer, so a later isConsumer write to them is held off.
void CDNA5ReadyQueue::stampPipeOpGates(const StinkyInstruction& inst) {
    for (int ruleIdx = 0; ruleIdx < hw_.hazards.numRules; ++ruleIdx) {
        const HazardRule& rule = hw_.hazards.rules[ruleIdx];
        if (rule.unit != HazardUnit::PipeOps || rule.dir != HazardDir::ReadThenWrite) continue;
        if (rule.isPipeOp != nullptr && rule.isPipeOp(inst)) ++pipeOpCount_[ruleIdx];
        if (!rule.isProducer(inst)) continue;
        for (const StinkyRegister& src : inst.getSrcRegs()) {
            if (!src.isRegister() || isPseudoReg(src) || src.reg.type != rule.regType) continue;
            for (unsigned off = 0; off < src.reg.num; ++off)
                pipeOpGates_[ruleIdx][regDepKey(src.reg.type, src.reg.idx + off)] =
                    pipeOpCount_[ruleIdx];
        }
    }
}

// (B) elapse key: min over the node's operand regs (dst + src) of (clock_ - lastTouch).
// The most-recently-touched operand binds (smallest elapse), so a node reusing a
// just-touched reg ranks low and is deferred. Regs never touched => INT_MAX (very old).
int CDNA5ReadyQueue::nodeElapseKey(DAGNode* node) const {
    int minElapse = INT_MAX;
    auto consider = [&](const StinkyRegister& r) {
        if (!r.isRegister() || isPseudoReg(r)) return;
        for (unsigned off = 0; off < r.reg.num; ++off) {
            auto it = regLastTouch_.find(regDepKey(r.reg.type, r.reg.idx + off));
            const int elapse = (it == regLastTouch_.end()) ? INT_MAX : (clock_ - it->second);
            if (elapse < minElapse) minElapse = elapse;
        }
    };
    for (const StinkyRegister& dst : node->inst->getDestRegs()) consider(dst);
    for (const StinkyRegister& src : node->inst->getSrcRegs()) consider(src);
    return minElapse;
}

// Updates (best, bestKey) to (cand, key) if key sorts before bestKey
// (lexicographic std::tuple compare) or best is not yet set. Shared by the "min
// by (metric, id)" candidate pickers below; each caller supplies its own key
// shape.
template <typename Key>
static bool considerBest(DAGNode* cand, Key key, DAGNode*& best, Key& bestKey) {
    if (!cand) return false;
    if (best == nullptr || key < bestKey) {
        best = cand;
        bestKey = key;
        return true;
    }
    return false;
}

// Best issuable node in \p queue: RAW/hazard-free nodes are preferred; when
// none is free and \p allowHiddenStall is set, a node whose remaining wait (RAW
// data-ready or hazard-gate, whichever is larger) still fits under the active
// WMMA's latency shadow is also eligible (the wait is hidden by the in-flight
// WMMA, so it is free to co-issue). Within the same free/hazard tier the
// operand touched longest ago wins (largest elapse), tie broken by DAG id.
// Producer-side hazard hoisting is handled separately by decidePromote(), not
// here — this function only decides whether a candidate is safe to issue *now*,
// not whether it should be forced early. \p outWait (optional) receives the
// cycles the caller must advanceTime() before issuing the returned node (0 for
// a free pick). Returns nullptr if none is eligible.
DAGNode* CDNA5ReadyQueue::pickFreeBest(const ReadySetByDAGid& queue, int* outWait,
                                       bool allowHiddenStall) const {
    // A stall is only hidden if the instruction can actually issue when it
    // expires, so the shadow stops at the first blocked cycle.
    const int coIssueSpace = freeCoIssueSpace();
    const int preWmmaShadow = allowHiddenStall && coIssueSpace <= 0 ? preFirstWmmaStallShadow() : 0;
    DAGNode* best = nullptr;
    int bestElapse = INT_MIN;
    int bestWait = 0;
    int bestAff = 0;
    int bestNeed = INT_MAX;
    bool bestYields = false;
    for (DAGNode* n : queue) {  // iterates smallest-id first, so ties keep the oldest id
        const WaitAluNeed need = waitAlu_ ? waitAlu_->query(*n->inst) : WaitAluNeed{};
        if (heldBackForLead(n) || needsWaitAlu(n, need) || prefetchHeldForLead(n) ||
            unplacedMemWaitsOut(n))
            continue;
        const int wait = getMaxSrcDataWait(n);
        // Tolerate a wait only if it fits the WMMA latency shadow and the dest does
        // not clobber a live WMMA src, or if the node finishes issuing before the
        // first WMMA's own source stall ends (then the stall is free).
        const bool hiddenInWindow =
            coIssueSpace > 0 && wait <= coIssueSpace && !destOverlapsActiveWmmaSrc(n);
        const bool hiddenBeforeFirstWmma = wait + n->inst->issueCycles <= preWmmaShadow;
        if (wait > 0 && (!allowHiddenStall || !(hiddenInWindow || hiddenBeforeFirstWmma))) continue;
        const int elapse = nodeElapseKey(n);
        // MSB bank affinity: a tiebreak BELOW the free/hazard tier and ABOVE elapse
        // — prefer a same-bank candidate to avoid an s_set_vgpr_msb switch. Inert
        // when currentMsb_ == -1 (nothing matches), so unchanged behavior until a
        // real tie.
        const int aff = (n->requiredMsb != -1 && n->requiredMsb == currentMsb_) ? 1 : 0;
        // Producer first: the earlier its need-by window, the sooner it goes.
        const int needBy = n->id < needByWindow_.size() ? needByWindow_[n->id] : INT_MAX;
        // A filler whose s_wait_alu a later slot would drop ranks last (fillerYieldsSlot); then
        // free nodes rank above hidden-stall ones; within a tier, prefer same-bank (larger aff),
        // then largest elapse.
        const bool nHazard = wait > 0;
        const bool curHazard = bestWait > 0;
        const bool nYields = waitAluAvoidable(n, need);
        bool better;
        if (best == nullptr)
            better = true;
        else if (nYields != bestYields)
            better = !nYields;
        else if (nHazard != curHazard)
            better = !nHazard;
        else if (needBy != bestNeed)
            better = needBy < bestNeed;
        else
            better = aff > bestAff || (aff == bestAff && elapse > bestElapse);
        if (better) {
            best = n;
            bestElapse = elapse;
            bestWait = wait;
            bestAff = aff;
            bestNeed = needBy;
            bestYields = nYields;
        }
    }
    if (best && outWait) *outWait = bestWait;
    return best;
}

// Find the WMMA in wmmaQueue with the smallest max data-ready latency (most
// ready). Returns the node and its latency. Ties broken by DAG id (program
// order).
std::pair<DAGNode*, int> CDNA5ReadyQueue::findMostReadyWMMA() const {
    DAGNode* best = nullptr;
    std::tuple<int, int> bestKey{INT_MAX, 0};
    for (DAGNode* n : wmmaQueue) {
        considerBest(n, std::make_tuple(getMaxSrcDataWait(n), (int)n->id), best, bestKey);
    }
    return {best, std::get<0>(bestKey)};
}

// Pick a WMMA: start a new co-issue timeline from its coIssueWindow,
// update DS distribution counters, clear loop-head deferral.
DAGNode* CDNA5ReadyQueue::pickOneFromWMMA(DAGNode* pick) {
    assert(!wmmaQueue.empty() && "The WMMA queue must not be empty");
    pruneWmmaQueue();
    DAGNode* node;
    if (pick) {
        node = pick;
        wmmaQueue.erase(pick);
    } else {
        node = wmmaQueue.top();
        wmmaQueue.pop();
    }

    // Dependent b2b WMMA with too few fills: emit the shortfall as v_nops.
    int shortfall = 0;
    for (const DAGNode* w : queuedWmmas_) {
        if (!wmmaToWmmaCoexecOverlap(*w->inst, *node->inst)) continue;
        shortfall = std::max(shortfall,
                             popcount16(w->inst->coIssueWindow) + 1 - nonWmmaFillsSinceActiveWmma_);
    }
    if (shortfall > 0) pendingFillerVNops_ = shortfall;

    // Wait until the queue has room (depth 1: until the previous WMMA finished). The
    // queue never waits for a window end while it has room.
    while (outstandingWmmas() >= effectiveWmmaQueueDepth())
        advanceTime(soonestQueueEnd(), TimeKind::Elapsed);
    if (coIssueCyclePos_ >= activeWmmaLatency_) resetActiveWindow();
    // A WMMA queued behind others starts when the previous one ends: its D is ready later.
    const int queueDelay = queuedCoverCycles();
    // Appended before the advanceTime() below so its blocked cycles are never picked into.
    appendWindowSegment(*node->inst);
    activeWmmaNode_ = node;
    queuedWmmas_.push_back(node);
    {
        std::vector<StinkyRegister> srcs;
        for (const StinkyRegister& r : node->inst->getSrcRegs()) srcs.push_back(r);
        queuedSrcs_.push_back(std::move(srcs));
    }
    nonWmmaFillsSinceActiveWmma_ = 0;  // new window: restart WMMA->WMMA fill count
    fillsThisWindow_ = 0;
    windowTookWaitAluDs_ = false;  // the next window may carry one wait-alu ds_load
    dsIssuedThisGap_ = 0;          // a new WMMA gap: the ds_load cap starts over
    // Advance by WMMA issue cycles after opening a new timeline window.
    // This keeps coIssueCyclePos_ aligned with elapsed cycles right after WMMA
    // issue.
    advanceTime(node->inst->issueCycles, TimeKind::Issue);
    wmmaIssueConfig.issuedCount--;

    if (deferHeadBalanceThisRegion_) deferFirstHeadWmmaActive_ = false;
    wmmaIssuedCountThisRegion_++;
    if (wmmaRefilling_ && wmmaRefillLeft_ > 0) --wmmaRefillLeft_;
    globalReadCounter = 0;
    // (A) RAW: stamp the WMMA's dest (accumulator) data-ready latency.
    // (B) elapse: record the timeline touch for all its operands.
    stampDataReady(*node->inst, queueDelay);
    touchOperands(*node->inst);
    if (node->requiredMsb != -1) currentMsb_ = node->requiredMsb;
    stampPipeOpGates(*node->inst);
    return node;
}

// Pick among ready non-WMMA nodes, preferring genuinely RAW-free work.
// Queues: globalReadQueue (throttled), localReadQueue, valuQueue (co-issue
// gated), otherQueue. SALU/other and VALU picks go through pickFreeBest (elapse
// ordering — defers a reg-overwrite behind other work). SALU/other may
// additionally be co-issued with a hidden stall when its src RAW wait fits
// under the active WMMA's latency shadow; that wait is returned via \p outWait
// so the caller advances the timeline before issuing. A hidden-stall candidate
// never outranks a genuinely free one. When nothing qualifies, these queues
// contribute nothing and Phase G falls back to the oldest. kind: 0=global,
// 1=local, 2=other, 3=valu, 4=prefetch.
bool CDNA5ReadyQueue::findSmallestPickableNonWmma(DAGNode* pickedDS, DAGNode** outNode,
                                                  int* kindOut, int* outWait) const {
    *outNode = nullptr;
    *kindOut = -1;
    if (outWait) *outWait = 0;
    memWorkFitsWindow_ = false;
    DAGNode* best = nullptr;
    int kind = -1;
    int bestWait = 0;
    std::tuple<int, int, int> bestKey{};
    const bool spread = dsSpreadOn();
    bool dsHeldBySpread = false;

    // Ordering, lowest key first: (1) genuinely free work; (2) a ds_load waiting
    // for a credit that fits what is left of the active WMMA's window; (3) work that
    // still needs a real RAW/hazard stall. Within a tier, global_read beats
    // other non-WMMA kinds, then smallest id wins.
    // Producer-side hazard hoisting is handled separately by
    // decidePromote(), not here — a flagged producer competes on equal terms with
    // everything else unless/until decidePromote() forces it.
    auto consider = [&](DAGNode* cand, int candKind, int candWait) {
        if (!cand) return;
        const int availabilityRank = candWait == 0 ? 0 : (candKind == kLocalRead ? 1 : 2);
        const int kindRank = (candKind == kGlobalRead) ? 0 : 1;
        if (considerBest(cand, std::make_tuple(availabilityRank, kindRank, (int)cand->id), best,
                         bestKey)) {
            kind = candKind;
            bestWait = candWait;
        }
    };

    const bool dsBaseOk = pickedDS && dsWarClear(pickedDS);
    int dsCreditWait = 0;
    if (dsBaseOk) {
        dsCreditWait = dsReadInflight_.full() ? std::max(1, dsReadInflight_.minResidual()) : 0;
        const int schedulingPos = coIssueCyclePos_;
        int schedulingSpace = activeWmmaLatency_ - schedulingPos;
        for (int pos = schedulingPos; pos < activeWmmaLatency_; ++pos) {
            if (isBlockedCycle(pos)) {
                schedulingSpace = pos - schedulingPos;
                break;
            }
        }
        // Out of a WMMA window activeWmmaLatency_ is 0, so the comparison below is false for
        // every wait and would drop the ds_load; it waits for the credit instead.
        const bool outOfWmmaWindow = activeWmmaLatency_ <= 0;
        const bool fitsSchedulingBudget =
            dsCreditWait == 0 || outOfWmmaWindow ||
            (schedulingPos < activeWmmaLatency_ &&
             dsCreditWait + dsIssueCost(*pickedDS->inst) <= schedulingSpace);
        if (fitsSchedulingBudget || (spread && dsOverflow_)) {
            if (dsHeldThisGap(pickedDS)) {
                // This gap already has its one wait-alu ds_load, or DsMaxLoadsPerGap ds_loads.
                // Credit may still have room; the next gap issues this one.
            } else if (spread && dsCatchUpGapHeld(pickedDS)) {
                dsHeldBySpread = true;
            } else if (!spread || dsSpread_.released(pickedDS->id, wmmaIssuedCountThisRegion_)) {
                consider(pickedDS, kLocalRead, dsCreditWait);
                memWorkFitsWindow_ = true;
            } else {
                dsHeldBySpread = true;
            }
        }
    }
    const bool dsWindowOk = dsBaseOk && dsCreditWait == 0;

    // Past the fill quota ordinary fillers are held back, which counts as an empty queue
    // here: the next tensor_load of a group still issues in this window instead of waiting
    // behind the next WMMA and its barrier.
    if (!globalReadQueue.empty() && !globalReadQueueFull() &&
        (globalReadCounter < globalReadPerWMMA || otherQueue.empty() || fillQuotaMet())) {
        // The RANK is the scoreboard's -- `getHazardWait` went with the s_wait_alu filler
        // placement -- so a load competes at 0 like any other free candidate.
        consider(globalReadQueue.top(), kGlobalRead, 0);
        memWorkFitsWindow_ = true;
    }
    // SALU/other allows hidden stalls (see pickFreeBest); VALU stays
    // RAW-free-only.
    // evenSpreadFillers: past this window's quota a filler is held back so it
    // is not pulled forward from a later window, unless nothing else can issue
    // without stalling (no candidate, or the best one carries a wait).
    const bool fillerAllowed = !fillQuotaMet() || best == nullptr || bestWait > 0;
    int otherWait = 0;
    if (DAGNode* t = pickFreeBest(otherQueue, &otherWait, /*allowHiddenStall=*/true)) {
        if (fillerAllowed) consider(t, kOther, otherWait);
    }
    if (!fillerAllowed && criticalMayIssue()) {
        for (DAGNode* n : otherQueue) {
            if (!isCriticalFiller(n) || heldBackForLead(n) || needsWaitAlu(n)) continue;
            if (getMaxSrcDataWait(n) > 0) continue;
            consider(n, kOther, 0);
            break;
        }
        if (isValuPickable() && !dsWindowOk) {
            for (DAGNode* n : valuQueue) {
                if (!isCriticalFiller(n) || !issuableNow(n)) continue;
                consider(n, kValu, 0);
                break;
            }
        }
    }
    // A released prefetch issues on its own schedule (the lead); the filler quota does not apply.
    for (DAGNode* n : prefetchQueue) {
        if (heldBackForLead(n) || prefetchHeldForLead(n)) continue;
        if (getMaxSrcDataWait(n) > 0) continue;
        consider(n, kPrefetch, 0);
        break;
    }
    if (isValuPickable() || best == nullptr) {
        if (DAGNode* t = pickFreeBest(valuQueue)) {
            if (!dsWindowOk && !destOverlapsActiveWmmaSrc(t) && fillerAllowed)
                consider(t, kValu, 0);
        }
    }

    // The spread holds a ds_load back only while a WMMA can still issue in its place; with none
    // ready, or nothing else to run, the ds_load goes.
    if (dsHeldBySpread && wmmaQueue.empty() && (best == nullptr || bestWait > 0) &&
        !dsHeldThisGap(pickedDS)) {
        consider(pickedDS, kLocalRead, dsCreditWait);
        memWorkFitsWindow_ = true;
    }
    PASS_DEBUG({
        if (pickedDS) {
            std::cerr << "[DSDEC] wmma=" << wmmaIssuedCountThisRegion_ << " ds=" << pickedDS->id
                      << " warClear=" << dsBaseOk
                      << " (pipeOpBlocks=" << pipeOpGateBlocks(pickedDS)
                      << " warRelieved=" << warGateRelieved(pickedDS)
                      << " destOverlapsWmmaSrc=" << destOverlapsActiveWmmaSrc(pickedDS) << ")"
                      << " creditWait=" << dsCreditWait << " credFull=" << dsReadInflight_.full()
                      << " secondWaitAluHeld=" << dsSecondWaitAluHeld(pickedDS)
                      << " pastEnd=" << dsSpread_.pastEnd(pickedDS->id, wmmaIssuedCountThisRegion_)
                      << " gapCapHeld=" << dsGapCapHeld() << " dsThisGap=" << dsIssuedThisGap_
                      << " catchUpGapHeld=" << (spread && dsCatchUpGapHeld(pickedDS))
                      << " sinceDsGap=" << (wmmaIssuedCountThisRegion_ - lastDsGapThisRegion_)
                      << " spreadReleased="
                      << (!spread || dsSpread_.released(pickedDS->id, wmmaIssuedCountThisRegion_))
                      << " heldBySpread=" << dsHeldBySpread
                      << " wmmaQueueEmpty=" << wmmaQueue.empty() << " | "
                      << dsSpread_.debugState(pickedDS->id, wmmaIssuedCountThisRegion_)
                      << " | best=" << (best ? static_cast<int>(best->id) : -1)
                      << " kind=" << kind << (best == pickedDS ? " (THIS ds)" : "") << "\n";
        }
    });
    if (!best) return false;
    *outNode = best;
    *kindOut = kind;
    if (outWait) *outWait = bestWait;
    return true;
}

// Final-fallback candidate search across non-WMMA queues. Ranks by smallest
// outstanding wait (not DAG id) so real work fills gaps where possible.
// kind: 0=global, 1=local, 2=other, 3=valu, 4=prefetch.
bool CDNA5ReadyQueue::findOldestFallbackNonWmma(DAGNode* pickedDS, DAGNode** outNode, int* kindOut,
                                                int* outWait) const {
    *outNode = nullptr;
    *kindOut = -1;
    if (outWait) *outWait = 0;
    DAGNode* best = nullptr;
    int kind = -1;
    std::tuple<int, int> bestKey{};

    auto consider = [&](DAGNode* cand, int candKind) {
        if (cand == nullptr) return;
        const int wait = getMaxSrcDataWait(cand);
        if (considerBest(cand, std::make_tuple(wait, (int)cand->id), best, bestKey))
            kind = candKind;
    };

    if (!globalReadQueue.empty()) consider(globalReadQueue.top(), kGlobalRead);
    if (!dsHeldThisGap(pickedDS)) consider(pickedDS, kLocalRead);
    // Held work (prefetch lead, strict-wait hold) is skipped while anything else can go;
    // it is still taken last, so the fallback always makes progress.
    auto firstUnheld = [&](const ReadySetByDAGid& q) -> DAGNode* {
        for (DAGNode* n : q)
            if (!prefetchHeldForLead(n) && !needsWaitAlu(n) && !unplacedMemWaitsOut(n)) return n;
        return nullptr;
    };
    if (!otherQueue.empty()) consider(firstUnheld(otherQueue), kOther);
    if (!valuQueue.empty()) consider(firstUnheld(valuQueue), kValu);
    if (!prefetchQueue.empty()) consider(firstUnheld(prefetchQueue), kPrefetch);
    if (best == nullptr) {
        if (!otherQueue.empty()) consider(otherQueue.top(), kOther);
        if (!valuQueue.empty()) consider(valuQueue.top(), kValu);
        if (!prefetchQueue.empty()) consider(prefetchQueue.top(), kPrefetch);
    }

    // The RAW-window premise normally leaves enough independent work to reach the floor. If all
    // such work is exhausted, release the oldest held load rather than inventing unencoded idle
    // cycles or deadlocking the topological schedule; end-to-end cycle checks diagnose a shortfall.
    if (best == nullptr && !globalReadQueue.empty()) consider(globalReadQueue.top(), kGlobalRead);

    if (best == nullptr) return false;
    *outNode = best;
    *kindOut = kind;
    if (outWait) *outWait = std::get<0>(bestKey);
    return true;
}

// Open the chain on its def, close it on its last reader. Between those two picks
// sccChainBlocks() holds back every workgroup barrier.
void CDNA5ReadyQueue::noteSccChainIssue(DAGNode* node) {
    if (!clusterBarrierEnabled()) return;
    if (node->sccChainId == 0) return;

    if (node->sccChainDef) {
        openSccChain_ = node->sccChainReaders > 0 ? node->sccChainId : 0;
        sccReadersLeft_ = node->sccChainReaders;
        return;
    }
    // A reader of a chain other than the open one means its def was never issued
    // here (a value defined in an earlier region); nothing to close.
    if (node->sccChainId != openSccChain_) return;
    if (--sccReadersLeft_ == 0) openSccChain_ = 0;
}

// A signal opens its barrier id until a wait on that id issues.
void CDNA5ReadyQueue::noteBarrierPairIssue(const DAGNode* node) {
    const StinkyInstruction& inst = *node->inst;
    if (isBarrierSignal(inst))
        openBarrierIds_.insert(barrierId(inst));
    else if (isBarrierWait(inst))
        openBarrierIds_.erase(barrierId(inst));
}

// Pure promotion decision, run once at the top of each pickOne(): the first rule
// in priority order that fires decides the pick.
void CDNA5ReadyQueue::decidePromote() {
    promotedPhase_ = PromotePhase::None;
    promotedNode_ = nullptr;
    promotedKind_ = -1;

    using Rule = bool (CDNA5ReadyQueue::*)();
    static constexpr std::pair<PlacementLevel, Rule> kRules[] = {
        {PlacementLevel::Barrier, &CDNA5ReadyQueue::promoteDueBarrier},
        {PlacementLevel::LastDs, &CDNA5ReadyQueue::promoteDueLastDs},
        {PlacementLevel::Prefetch, &CDNA5ReadyQueue::promotePrefetchAddressValu},
        {PlacementLevel::Prefetch, &CDNA5ReadyQueue::promotePrefetchAtWindow},
        {PlacementLevel::WmmaQueue, &CDNA5ReadyQueue::promoteWmmaQueueFill},
    };
    static_assert(std::is_sorted(std::begin(kRules), std::end(kRules),
                                 [](const auto& a, const auto& b) { return a.first < b.first; }),
                  "promotion rules must be listed in PlacementLevel order");
    for (const auto& entry : kRules) {
        if ((this->*entry.second)()) return;
    }
}

void CDNA5ReadyQueue::promote(PromotePhase phase, DAGNode* node, int kind) {
    promotedPhase_ = phase;
    promotedNode_ = node;
    promotedKind_ = kind;
}

// A barrier whose WMMA threshold is met. The threshold already waits out the last
// WMMA a feeding ds_load depends on, plus that load's drain, so a met barrier
// issues on this pick.
bool CDNA5ReadyQueue::promoteDueBarrier() {
    if (barrierQueue.empty() || barrierWmmaThresholds_.empty()) return false;
    for (DAGNode* node : barrierQueue) {
        if (!isBarrierEligibleNow(node)) continue;
        auto thIt = barrierWmmaThresholds_.find(node->inst);
        if (thIt == barrierWmmaThresholds_.end() || wmmaIssuedCountThisRegion_ < thIt->second)
            continue;
        promote(PromotePhase::Barrier, node);
        PASS_DEBUG(std::cerr << "[CDNA5 decidePromote] promote barrier=" << node->inst
                             << " wmmaIssuedCountThisRegion_=" << wmmaIssuedCountThisRegion_
                             << " threshold=" << thIt->second << "\n");
        return true;
    }
    return false;
}

// A prefetch at its pinned window (prefetchEarliestWmma_), once its source data is ready. The
// Prefetch level places it, so it issues here rather than wherever the lower levels leave it.
bool CDNA5ReadyQueue::promotePrefetchAtWindow() {
    DAGNode* best = nullptr;
    for (DAGNode* n : prefetchQueue) {
        auto it = prefetchEarliestWmma_.find(n->inst);
        if (it == prefetchEarliestWmma_.end() || wmmaIssuedCountThisRegion_ < it->second) continue;
        // In its window it goes after the window's fills, right before the next WMMA, as the
        // hoist did; a window already missed goes at once.
        if (wmmaIssuedCountThisRegion_ == it->second && activeWmmaNode_ != nullptr &&
            coIssueCyclePos_ < activeWmmaLatency_)
            continue;
        if (!issuableNow(n)) continue;
        if (!best || n->id < best->id) best = n;
    }
    if (!best) return false;
    promote(PromotePhase::NonWmmaFill, best, kPrefetch);
    return true;
}

// A filler feeding a prefetch whose need-by window has come: the prefetch's planned window less
// the WMMAs the scoreboard needs between them. The prefetch is placed (Prefetch level, above the
// ds pacer), so its producer goes now rather than lose its slot to a ds; the earliest need-by wins.
bool CDNA5ReadyQueue::promotePrefetchAddressValu() {
    DAGNode* best = nullptr;
    int bestKind = -1;
    for (int kind : {kValu, kOther}) {
        for (DAGNode* n : kind == kValu ? valuQueue : otherQueue) {
            if (n->id >= needByWindow_.size() || needByWindow_[n->id] == INT_MAX) continue;
            // A window below 0 can no longer be met. In a single-stage loop the whole prefetch
            // group is planned early, and promoting then only takes the slot of a ds the pacer
            // has released, with nothing gained. A multi-stage loop gains by it.
            if (needByWindow_[n->id] < 0 && singleStageLoop()) continue;
            if (wmmaIssuedCountThisRegion_ < needByWindow_[n->id]) continue;
            if (best && needByWindow_[n->id] >= needByWindow_[best->id]) continue;
            if (!feedsPrefetch(n, 2) || !issuableNow(n)) continue;
            best = n;
            bestKind = kind;
        }
    }
    if (!best) return false;
    promote(PromotePhase::NonWmmaFill, best, bestKind);
    return true;
}

// Whether \p node may issue now without a stall: no hold, no outstanding RAW/hazard wait, and no
// write to a source a queued WMMA still reads. Shared by the promotion rules and the normal
// phases. A VALU off a co-issue slot still qualifies: the shared queue timeline waits for the next
// slot when it issues, which a deadline is worth; the normal phases prefer a slot.
bool CDNA5ReadyQueue::issuableNow(DAGNode* node) const {
    if (heldBackForLead(node) || prefetchHeldForLead(node) || needsWaitAlu(node)) return false;
    if (getMaxSrcDataWait(node) > 0) return false;
    return !destOverlapsActiveWmmaSrc(node);
}

// The last ds before a barrier, once its stage has reached its end (DsSpreadPacer::due). LastDs
// is above the WMMA queue, so the load issues through the non-WMMA phase instead of waiting out
// a queue fill. The best dsReadPriority wins, matching the load the phases would pick.
bool CDNA5ReadyQueue::promoteDueLastDs() {
    // This L2 rule accompanies an enabled loop queue-fill policy. It remains above the L4 fill
    // across the loop, including after the initial burst has completed.
    if (!loopQueueFillPolicy_.value_or(false)) return false;
    DAGNode* due = nullptr;
    for (DAGNode* n : localReadQueue) {
        if (!dsSpread_.due(n->id, wmmaIssuedCountThisRegion_)) continue;
        if (!dsWarClear(n) || !issuableNow(n) || dsReadInflight_.full()) continue;
        if (dsHeldThisGap(n)) continue;
        // A due load past its stage end keeps the catch-up skip only with dsCatchUpSkipPastEnd;
        // otherwise the last loads before a barrier go as soon as they can.
        if (getPassContext().getPassFeatureConfig().dagFeatures.dsCatchUpSkipPastEnd &&
            dsCatchUpGapHeld(n))
            continue;
        if (!due || n->dsReadPriority < due->dsReadPriority) due = n;
    }
    if (!due) return false;
    promote(PromotePhase::NonWmmaFill, due, kLocalRead);
    return true;
}

// Queue-fill eligibility is estimated once at the loop head and remains fixed for all queue
// resets in that loop. The estimate may differ from the realized schedule, but every actual pick
// still respects DAG readiness and queue credits.
//
// This L4 policy consults the completed L5 DS plan only as a forecast; it is not an L5 run-time
// veto over an admitted L4 promotion. The header snapshot predicts the burst with the live queue
// model and predicts required ds_load issue windows with that DS plan.
//
// Permit the burst only when every required ds_load returns before the first in-region matrix
// consumer with the scheduling policy's additional cycle margin.
bool CDNA5ReadyQueue::loopHeadQueueFillPolicyAllowsBurst() {
    if (!dsSpread_.active() || !regionDag_) return true;

    const auto wmmas = std::span<const WmmaQueueWindow>(regionWmmaWindows_);
    const int burst = predictWmmaQueueFillBurst(wmmas, hardwareWmmaQueueDepth_);

    const int heldUntil = wmmaIssuedCountThisRegion_ + burst;

    unsigned firstConsumer = UINT_MAX;
    int firstConsumerWindow = INT_MAX;
    for (unsigned id = 0; id < remainingDs_.size(); ++id) {
        if (!remainingDs_[id]) continue;
        const DAGNode& ds = regionDag_->nodes[id];
        const unsigned consumer = ds.dsFirstMatrixConsumer;
        if (consumer == UINT_MAX || consumer >= wmmaPosByNode_.size() ||
            wmmaPosByNode_[consumer] < 0)
            continue;
        const int window =
            std::max(0, wmmaPosByNode_[consumer] -
                            (ds.dsConsumerThroughValu ? kWmmaParentValuLeadWindows : 0));
        if (window < firstConsumerWindow ||
            (window == firstConsumerWindow && consumer < firstConsumer)) {
            firstConsumerWindow = window;
            firstConsumer = consumer;
        }
    }
    if (firstConsumer == UINT_MAX) return true;

    int criticalDsWindow = -1;
    int criticalDsReadyCycle = -1;
    int requiredDs = 0;
    for (unsigned id = 0; id < remainingDs_.size(); ++id) {
        if (!remainingDs_[id] || regionDag_->nodes[id].dsFirstMatrixConsumer != firstConsumer)
            continue;
        const int issue = dsSpread_.plannedIssueWindow(id, heldUntil);
        if (issue < 0) continue;
        const int readyCycle = wmmaWindowStartCycle(regionWmmaWindows_, issue) +
                               std::max(0, regionDag_->nodes[id].inst->latencyCycles);
        if (readyCycle > criticalDsReadyCycle) {
            criticalDsReadyCycle = readyCycle;
            criticalDsWindow = issue;
        }
        ++requiredDs;
    }
    if (criticalDsReadyCycle < 0) return true;

    const int consumerCycle = wmmaWindowStartCycle(regionWmmaWindows_, firstConsumerWindow);
    const int safetyMargin =
        getPassContext().getPassFeatureConfig().dagFeatures.queueFillSafetyMarginCycles;
    const int consumerSlack = consumerCycle - criticalDsReadyCycle;
    const bool slackAllows =
        queueFillConsumerSlackAllows(consumerCycle, criticalDsReadyCycle, safetyMargin);
    PASS_DEBUG(std::cerr << "[CDNA5 queueFillGate] wmmaIssued=" << wmmaIssuedCountThisRegion_
                         << " burst=" << burst << " firstConsumer=" << firstConsumerWindow
                         << " consumerCycle=" << consumerCycle << " requiredDS=" << requiredDs
                         << " criticalDS=" << criticalDsWindow << " criticalReadyCycle="
                         << criticalDsReadyCycle << " consumerSlack=" << consumerSlack
                         << " safetyMargin=" << safetyMargin << " enable=" << slackAllows << "\n");
    return slackAllows;
}

// After a queue reset (wmmaQueueFillPending_) the most-ready WMMA goes ahead of ds_loads and
// fillers until the queue is full. A higher rule already won when it fired, and a tensor_load or
// prefetch that is the next pickable non-WMMA keeps its own schedule. The vetoes no queue fill
// overrides still hold the WMMA.
bool CDNA5ReadyQueue::promoteWmmaQueueFill() {
    if (!wmmaQueueFillPending_ || wmmaQueue.empty() ||
        outstandingWmmas() >= effectiveWmmaQueueDepth())
        return false;
    auto [best, latency] = findMostReadyWMMA();
    if (latency > 0 || !issuableNow(best)) return false;
    DAGNode* smallest = nullptr;
    int kind = -1;
    const bool hasPickableNonWmma = findSmallestPickableNonWmma(bestDsRead(), &smallest, &kind);
    if (kind == kGlobalRead || kind == kPrefetch) return false;
    if (loopHeadBalanceHoldsWmma() || coexecSpacingHoldsWmma(best, hasPickableNonWmma))
        return false;
    promote(PromotePhase::Wmma, best);
    return true;
}

// The ds_load the phases consider: the best by dsReadPriority among those the spread releases,
// else among all. A load the spread holds does not stand in for the ones it releases: its stage
// may open later than another's.
DAGNode* CDNA5ReadyQueue::bestDsRead() const {
    DAGNode* picked = nullptr;
    const bool spreadOn = dsSpreadOn();
    for (int pass = 0; pass < 2 && !picked; ++pass) {
        for (DAGNode* n : localReadQueue) {
            if (pass == 0 && spreadOn && !dsSpread_.released(n->id, wmmaIssuedCountThisRegion_))
                continue;
            if (!picked || n->dsReadPriority < picked->dsReadPriority) picked = n;
        }
    }
    return picked;
}

// Rule (5): the loop header's first WMMA waits while non-WMMA queues have work.
bool CDNA5ReadyQueue::loopHeadBalanceHoldsWmma() const {
    const bool otherQueuesHaveWork = !globalReadQueue.empty() || !localReadQueue.empty() ||
                                     !otherQueue.empty() || !valuQueue.empty() ||
                                     !prefetchQueue.empty();
    return deferHeadBalanceThisRegion_ && deferFirstHeadWmmaActive_ && otherQueuesHaveWork;
}

// Hold a dependent WMMA while non-WMMA work remains; else the shortfall is emitted as v_nops.
bool CDNA5ReadyQueue::coexecSpacingHoldsWmma(const DAGNode* wmma, bool hasPickableNonWmma) const {
    if (!hasPickableNonWmma) return false;
    for (const DAGNode* w : queuedWmmas_) {
        if (!wmmaToWmmaCoexecOverlap(*w->inst, *wmma->inst)) continue;
        if (nonWmmaFillsSinceActiveWmma_ < popcount16(w->inst->coIssueWindow) + 1) return true;
    }
    return false;
}

// WMMA windows needed to issue dsLoadCount ds_reads at the even-spread density of the region
// (wmmaTotal / dsTotal windows per ds_load, as DsSpreadPacer plans them).
int CDNA5ReadyQueue::computeWmmaWindowsNeeded(int dsLoadCount) const {
    // The LDS returns ds_loads at a limited rate (DsReadCyclesPerLoad, what the old throttle
    // latency / queue depth expressed). That rate, not an even spread over the whole region, is
    // the density the ds_loads are issued at, so it sets the windows they take.
    const int cyclesPerLoad = effectiveDsCyclesPerLoad(dsTotalThisRegion_);
    if (cyclesPerLoad > 0 && dsSpreadOn()) {
        const int window = std::max(1, wmmaIssueConfig.latency);
        return (dsLoadCount * cyclesPerLoad + window - 1) / window;
    }
    return DsSpreadPacer::windowsFor(dsLoadCount, wmmaTotalThisRegion_, dsTotalThisRegion_);
}

// Lead time per earlier ds_load already priced into the back-to-back drain.
// Used only when DsSpread is off and the credit queue is the only spacer.
// Spacing at or below this leaves that drain unchanged.
constexpr double kDrainNeutralThrottleCyclesPerDs = 4.0;

// How many ds_loads DsSpread issues back-to-back in one batch. issueWindows is
// the WMMA span those loads take (wmmaWindowsNeeded). They are spread evenly
// over batches of batchWmmas, so the barrier only waits out the last batch.
int dsSpreadConsecutiveLoadCount(int dsLoadCount, int issueWindows, int batchWmmas) {
    if (dsLoadCount <= 1) return std::max(0, dsLoadCount);
    const int batch = std::max(1, batchWmmas);
    const int batches = std::max(1, (std::max(0, issueWindows) + batch - 1) / batch);
    return std::max(1, (dsLoadCount + batches - 1) / batches);
}

// Residual cycles from the last ds_load to data-back when DsSpread is off.
// burstDrainLatency is the back-to-back estimate. A saturated credit queue
// spaces the loads past queueDepth at creditLifetime/queueDepth, and only the
// excess over kDrainNeutralThrottleCyclesPerDs reduces the burst. The result
// is not lower than lastDsLoadLatency.
int drainLatencyAfterIssueOffsets(int burstDrainLatency, int lastDsLoadLatency, int dsLoadCount,
                                  int queueDepth, int creditLifetime) {
    if (queueDepth <= 0 || creditLifetime <= 0 || dsLoadCount <= queueDepth)
        return burstDrainLatency;
    const double interval = static_cast<double>(creditLifetime) / static_cast<double>(queueDepth);
    if (interval <= kDrainNeutralThrottleCyclesPerDs) return burstDrainLatency;
    const int overflow = dsLoadCount - queueDepth;
    const double excess = interval - kDrainNeutralThrottleCyclesPerDs;
    const double reduced =
        static_cast<double>(burstDrainLatency) - static_cast<double>(overflow) * excess;
    return std::max(lastDsLoadLatency, static_cast<int>(std::lround(reduced)));
}

// Compute the "after" threshold of each barrier (barrierWmmaThresholds_) for this region from
// register dependencies.
//
//  Step 1a - collect all movable barriers with their PSEUDO src token sets.
//  Step 1b - for each barrier, find the latest ds_read whose dest PSEUDO token matches.
//  Step 2 & 3 - find the last WMMA in [regionStart, that ds_read] whose src VGPRs overlap the
//            ds_read's dest VGPRs; record its 1-based index (wmmaIdx).
//  Step 4 - threshold N = max(lastOverlap, wmmaWindowsNeeded) + latencyWmmaBudget;
//            latencyWmmaBudget = latency / wmmaIssueConfig.latency + 1.
//            wmmaWindowsNeeded is the WMMA windows the matching ds_reads need at the LDS
//            return rate (computeWmmaWindowsNeeded: DsReadCyclesPerLoad, capped at the even
//            spread). latency = dsReadDrainLatency when it is configured (> 0). With DsSpread
//            it is the back-to-back drain of the last batch only (dsSpreadConsecutiveLoadCount
//            loads, the ones issued together). Without DsSpread it is the full matching burst,
//            shortened when credit spacing exceeds kDrainNeutralThrottleCyclesPerDs.
//  Step 4b - second estimate from register dependencies already in regionDag_.
//            For every matching ds_load, walk its whole predecessor chain and keep the
//            largest 1-based WMMA index on it. A VALU or SALU has no index of its own; it
//            passes the WMMA index behind it forward, so WMMA → v_add → ds_load still sees
//            that WMMA. A direct parent WMMA is the same index as before. A ds_load that
//            overwrites a WMMA source also waits out WmmaVgprSrcToDsWrite
//            (pipeOpDistance_, the same WMMA count pickOne enforces), so that gap is
//            added once to the index. The cycles added to that index are the same
//            latencyForAfterThreshold Step 4 already computed (configured drain, the last
//            DsSpread batch, or the credit-spaced burst), converted with the same budget
//            formula. If index + gap + budget exceeds step 4, that base replaces the
//            step-4 threshold; the drain value itself stays. The WMMA-to-WMMA chain
//            requested later in onInitRegion is not in this graph, and neither are barrier
//            thresholds, which overlap adjustment can still move. earliestAt applies both
//            later, for the pacer. The gap is 0 when ESM2 VALU-src tracking is off, because
//            pickOne does not apply the rule then.
std::unordered_map<StinkyInstruction*, CDNA5ReadyQueue::BarrierAfterOutput>
CDNA5ReadyQueue::computeBarrierAfterThresholds(IRList::iterator regionStart,
                                               IRList::iterator regionEnd) {
    std::unordered_map<StinkyInstruction*, BarrierAfterOutput> result;
    struct BarrierAfterSummary {
        StinkyInstruction* barrierKey;
        std::vector<StinkyInstruction*> barriers;
        int afterThreshold;
        int lastOverlap;
        int wmmaWindowsNeeded;
        int latencyWmmaBudget;
        int dsLoadCount;
        int depThreshold;
        int maxParentWmmaIdx;
        // A schedulable tensor_load issues behind this group. The overlap step below separates
        // ds_load windows, which that load is not part of, so it may not carry the load along.
        bool gatesTensorLoad;
    };
    // The region's own tensor_loads: one that is a scheduling boundary is not inside the region,
    // so anything found here is a load the scheduler places, and the barrier it waits behind
    // decides where it can go.
    auto gatesTensorLoad = [&](const BarrierTokenGroup& group) {
        std::unordered_set<StinkyInstruction*> groupBarriers(group.barriers.begin(),
                                                             group.barriers.end());
        bool passedGroup = false;
        for (IRList::iterator it = regionStart; it != regionEnd; ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr) continue;
            if (groupBarriers.count(inst) != 0) {
                passedGroup = true;
                continue;
            }
            if (!passedGroup) continue;
            if (isBarrier(*inst)) break;
            if (!isTensorLoad(*inst)) continue;
            for (const auto* regs : {&inst->getSrcRegs(), &inst->getDestRegs()})
                for (const StinkyRegister& reg : *regs)
                    if (isPseudoReg(reg) && group.tokens.count(reg.reg.idx) != 0) return true;
        }
        return false;
    };

    // Step 1a: collect all movable barriers with their PSEUDO src token sets,
    // then merge
    //          signal/wait pairs so both halves share one threshold.
    auto barrierGroups =
        groupBarrierTokens(collectBarrierTokens(regionStart, regionEnd, /*useSrc=*/true));

    // Direct predecessors in the register DAG, plus each node's 1-based WMMA index
    // (0 when the node is not a WMMA). Same numbering as lastOverlap below.
    // ancestorWmmaIdx[n] is the latest such index on n's predecessor chain.
    std::vector<std::vector<unsigned>> predIds;
    std::vector<int> wmmaIndexByNode;
    std::vector<int> ancestorWmmaIdx;
    if (regionDag_ != nullptr) {
        const unsigned dagNodes = static_cast<unsigned>(regionDag_->nodes.size());
        predIds.resize(dagNodes);
        wmmaIndexByNode.assign(dagNodes, 0);
        int wmmaIdx = 0;
        for (unsigned id = 0; id < dagNodes; ++id) {
            if (isMatrixInstruction(*regionDag_->nodes[id].inst)) wmmaIndexByNode[id] = ++wmmaIdx;
            for (unsigned succ : regionDag_->graph[id]) {
                if (succ < dagNodes) predIds[succ].push_back(id);
            }
        }
        // Predecessors are earlier instructions, so one pass in node order sees their
        // chain index first. A non-WMMA keeps its predecessors' index and adds nothing.
        ancestorWmmaIdx.assign(dagNodes, 0);
        for (unsigned id = 0; id < dagNodes; ++id) {
            int idx = wmmaIndexByNode[id];
            for (unsigned pred : predIds[id]) idx = std::max(idx, ancestorWmmaIdx[pred]);
            ancestorWmmaIdx[id] = idx;
        }
    }
    // Same conversion Step 4 uses. latency is in cycles; the result is a WMMA count.
    auto latencyBudget = [&](int latency) {
        return std::max(0, latency) / wmmaIssueConfig.latency + 1;
    };
    // WMMAs that must issue between a WMMA read and a ds_load that overwrites it.
    // onInit already resolved this into pipeOpDistance_ (table, WarGateWmmas, or
    // deriveWarGateWmmas). pickOne only consults it when ESM2 VALU-src tracking is on.
    int wmmaToDsWarGate = 0;
    if (getPassContext().getPassFeatureConfig().dagFeatures.enableESM2TrackValuVsrc) {
        for (int ruleIdx = 0; ruleIdx < hw_.hazards.numRules; ++ruleIdx) {
            const HazardRule& rule = hw_.hazards.rules[ruleIdx];
            if (rule.unit != HazardUnit::PipeOps || rule.dir != HazardDir::ReadThenWrite) continue;
            wmmaToDsWarGate = std::max(wmmaToDsWarGate, pipeOpDistance_[ruleIdx]);
        }
    }

    std::vector<BarrierAfterSummary> overlapChecks;
    for (const BarrierTokenGroup& group : barrierGroups) {
        // For a signal/wait pair, use the first barrier as the "before barrier"
        // anchor.
        StinkyInstruction* groupBarrier = group.barriers.front();

        // Step 1b: scan [regionStart, groupBarrier) — collect every matching
        //          ds_read's drain entry (latency + HwInstDesc throughput /
        //          maxDrain) in order; the latest also anchors the VGPR / WMMA
        //          overlap scan below.
        StinkyInstruction* targetDSLoad = nullptr;
        IRList::iterator targetDSLoadIt = regionEnd;
        std::vector<DsLoadDrainEntry> matchingDsLoads;
        std::vector<StinkyInstruction*> matchingDsLoadInsts;
        for (IRList::iterator it = regionStart; it != regionEnd; ++it) {
            StinkyInstruction& inst = getStinkyInst(it);
            if (&inst == groupBarrier) break;
            if (!isDSRead(inst)) continue;
            for (const StinkyRegister& src : inst.getSrcRegs()) {
                if (isPseudoReg(src) && group.tokens.count(src.reg.idx)) {
                    const HwInstDesc* desc = inst.getHwInstDesc();
                    matchingDsLoads.push_back(makeDsLoadDrainEntry(
                        hw_, static_cast<int>(inst.latencyCycles), desc ? desc->dsThroughput : 0,
                        desc ? desc->dsMaxDrain : 0));
                    matchingDsLoadInsts.push_back(&inst);
                    targetDSLoad = &inst;
                    targetDSLoadIt = it;  // keep updating → ends up as latest
                    break;
                }
            }
        }
        if (!targetDSLoad) continue;

        // Step 2 & 3: collect VGPR dest regs of the latest ds_read, then scan
        //             [regionStart, targetDSLoad] (inclusive) for WMMAs — keep
        //             updating lastOverlap so the last matching WMMA is recorded.
        auto loadDestVGPRs = collectDestVGPRs(*targetDSLoad);
        int wmmaIdx = 0;
        int lastOverlap = 0;
        IRList::iterator wmmaEnd = std::next(targetDSLoadIt);
        for (IRList::iterator it = regionStart; it != wmmaEnd; ++it) {
            StinkyInstruction& inst = getStinkyInst(it);
            if (!isMatrixInstruction(inst)) continue;
            wmmaIdx++;
            if (srcVGPRsOverlap(inst, loadDestVGPRs)) lastOverlap = wmmaIdx;
        }

        // Step 4: threshold N = lastOverlap + (latency / wmmaIssueConfig.latency)
        // + 1. A positive dsReadDrainLatency pins the latency. A non-positive value
        // (default 0) means "use dynamic drain latency," derived from all matching
        // ds_loads via computeDynamicDrainLatencyForLoads (last-load latency,
        // count-weighted average throughput, max maxDrain over the burst), keyed
        // by this pass context's NumWaves. DsSpread issues one batch back-to-back
        // and the earlier batches have already been spaced out, so the barrier
        // waits for the last batch only. See dsSpreadConsecutiveLoadCount.
        const int configuredDrainLatency = dsReadDrainLatency();
        const int numWaves = static_cast<int>(getPassContext().getGemmTileConfig().NumWaves);
        const int matchingDsLoadCount = static_cast<int>(matchingDsLoads.size());
        const int wmmaWindowsNeeded = computeWmmaWindowsNeeded(matchingDsLoadCount);
        int latencyForAfterThreshold = configuredDrainLatency;
        if (latencyForAfterThreshold <= 0 && dsSpreadOn()) {
            const int batchWmmas =
                std::max(1, getPassContext().getPassFeatureConfig().dagFeatures.dsBatchWmmas);
            const int consecutive =
                dsSpreadConsecutiveLoadCount(matchingDsLoadCount, wmmaWindowsNeeded, batchWmmas);
            const auto tail = std::span<const DsLoadDrainEntry>(matchingDsLoads).last(consecutive);
            latencyForAfterThreshold = computeDynamicDrainLatencyForLoads(hw_, tail, numWaves);
        } else if (latencyForAfterThreshold <= 0) {
            const int burstDrainLatency =
                computeDynamicDrainLatencyForLoads(hw_, matchingDsLoads, numWaves);
            long long totalCreditLifetime = 0;
            for (const StinkyInstruction* load : matchingDsLoadInsts)
                totalCreditLifetime += dsReadCreditLifetime(*load);
            const int averageCreditLifetime =
                matchingDsLoadCount > 0
                    ? static_cast<int>((totalCreditLifetime + matchingDsLoadCount - 1) /
                                       matchingDsLoadCount)
                    : dsReadCreditLifetime();
            latencyForAfterThreshold = drainLatencyAfterIssueOffsets(
                burstDrainLatency, matchingDsLoads.back().latency, matchingDsLoadCount,
                dsReadQueueDepth(), averageCreditLifetime);
        }
        int latencyWmmaBudget = latencyBudget(latencyForAfterThreshold);
        int overlapOrWindowBase = std::max(lastOverlap, wmmaWindowsNeeded);
        int afterThreshold = overlapOrWindowBase + latencyWmmaBudget;
        // Step 4b. lastOverlap only sees the latest ds_read. An earlier matching ds_read can
        // still be waiting on a later WMMA that reaches it through a VALU or SALU. That WMMA
        // index is another dependency base. The latency added to it is the drain Step 4
        // already stored in latencyForAfterThreshold, converted with the same budget formula.
        // The pair replaces Step 4 only when its sum is strictly larger.
        int maxParentWmmaIdx = 0;
        if (regionDag_ != nullptr) {
            for (StinkyInstruction* load : matchingDsLoadInsts) {
                auto idIt = regionDag_->instToId.find(load);
                if (idIt == regionDag_->instToId.end() || idIt->second >= ancestorWmmaIdx.size())
                    continue;
                maxParentWmmaIdx = std::max(maxParentWmmaIdx, ancestorWmmaIdx[idIt->second]);
            }
        }
        // The ds_load cannot issue on that WMMA's index: WmmaVgprSrcToDsWrite holds it
        // until this many later WMMAs have issued. No WMMA on the chain means no gap.
        if (maxParentWmmaIdx > 0) maxParentWmmaIdx += wmmaToDsWarGate;
        const int depLatency = latencyForAfterThreshold;
        const int depLatencyBudget = latencyBudget(depLatency);
        const int depThreshold = maxParentWmmaIdx + depLatencyBudget;
        const bool usedParentDependency = depThreshold > afterThreshold;
        if (usedParentDependency) {
            latencyForAfterThreshold = depLatency;
            latencyWmmaBudget = depLatencyBudget;
            overlapOrWindowBase = maxParentWmmaIdx;
            afterThreshold = depThreshold;
        }
        for (StinkyInstruction* barrier : group.barriers) {
            barrierWmmaThresholds_[barrier] = afterThreshold;
            result[barrier] = {afterThreshold,    afterThreshold,      latencyWmmaBudget,
                               wmmaWindowsNeeded, matchingDsLoadCount, depThreshold,
                               maxParentWmmaIdx};
        }
        overlapChecks.push_back({groupBarrier, group.barriers, afterThreshold, lastOverlap,
                                 wmmaWindowsNeeded, latencyWmmaBudget, matchingDsLoadCount,
                                 depThreshold, maxParentWmmaIdx, gatesTensorLoad(group)});
        PASS_DEBUG(std::cerr << "[CDNA5 computeBarrierAfterThresholds] barrier=" << groupBarrier
                             << " barrierGroupSize=" << group.barriers.size() << " afterThreshold="
                             << afterThreshold << " matchingDsLoadCount=" << matchingDsLoadCount
                             << " latencyWmmaBudget=" << latencyWmmaBudget << " wmmaWindowsNeeded="
                             << wmmaWindowsNeeded << " overlapOrWindowBase=" << overlapOrWindowBase
                             << " latencyForAfterThreshold=" << latencyForAfterThreshold
                             << " lastOverlap=" << lastOverlap << " maxParentWmmaIdx="
                             << maxParentWmmaIdx << " wmmaToDsWarGate=" << wmmaToDsWarGate
                             << " depLatency=" << depLatency << " depThreshold=" << depThreshold
                             << " usedParentDependency=" << usedParentDependency << "\n");
    }

    // Step 5: each group's interval is [afterThreshold - wmmaWindowsNeeded,
    // afterThreshold). Process groups in ascending afterThreshold order so that a
    // "front" (earlier) barrier is always fully resolved before the "later"
    // barriers that it pushes back. A stable_sort keeps groups with equal
    // afterThreshold in their original appearance order, which gives the
    // tie-break: the earlier-appearing group is treated as the front (earlier)
    // one. After sorting, for any pair i < j we have afterThreshold[i] <=
    // afterThreshold[j], so j is always the later barrier and i the earlier one:
    //   - the later barrier (larger afterThreshold) is pushed back until its
    //   interval start
    //     clears the overlapping earlier barrier's end (== that barrier's
    //     afterThreshold): newAfterThreshold = maxEarlierAfterThreshold +
    //     wmmaWindowsNeeded.
    //   - the earlier barrier (smaller afterThreshold) keeps the prior behavior
    //   of extending
    //     afterThreshold by the shared overlap length.
    // Results are capped at issuedCount.
    std::stable_sort(overlapChecks.begin(), overlapChecks.end(),
                     [](const BarrierAfterSummary& a, const BarrierAfterSummary& b) {
                         return a.afterThreshold < b.afterThreshold;
                     });
    const size_t n = overlapChecks.size();
    // pushedStart[i] starts at the barrier's own interval start; overlapping
    // earlier barriers push it up to their end so (pushedStart +
    // wmmaWindowsNeeded) clears the overlap.
    std::vector<int> pushedStart(n);
    std::vector<int> frontOverlapBudget(n, 0);  // shared length with overlapping later barriers
    for (size_t i = 0; i < n; ++i)
        pushedStart[i] = overlapChecks[i].afterThreshold - overlapChecks[i].wmmaWindowsNeeded;

    for (size_t i = 0; i < n; ++i) {
        const int endI = overlapChecks[i].afterThreshold;
        for (size_t j = i + 1; j < n; ++j) {
            const int endJ = overlapChecks[j].afterThreshold;
            const int overlapLen = std::min(endI, endJ) - std::max(pushedStart[i], pushedStart[j]);
            if (overlapLen <= 0) continue;

            // Sorted ascending, so j is the later barrier and i the earlier (front)
            // one.
            pushedStart[j] = std::max(pushedStart[j], overlapChecks[i].afterThreshold);
            frontOverlapBudget[i] += overlapLen;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        const BarrierAfterSummary& summary = overlapChecks[i];
        // The separation above is between two groups' ds_load windows. A tensor_load waits
        // behind its barrier, so pushing the barrier for a window it is not in moves the load
        // too -- a cost this step does not weigh. Such a group keeps its own threshold; it can
        // still push the groups it overlaps.
        const int pushed = pushedStart[i] + summary.wmmaWindowsNeeded + frontOverlapBudget[i];
        const int adjustedAfterThreshold =
            std::min((int)wmmaIssueConfig.issuedCount,
                     summary.gatesTensorLoad ? summary.afterThreshold : pushed);

        for (StinkyInstruction* barrier : summary.barriers) {
            barrierWmmaThresholds_[barrier] = adjustedAfterThreshold;
            result[barrier] = {adjustedAfterThreshold,    summary.afterThreshold,
                               summary.latencyWmmaBudget, summary.wmmaWindowsNeeded,
                               summary.dsLoadCount,       summary.depThreshold,
                               summary.maxParentWmmaIdx};
        }
        PASS_DEBUG(
            std::cerr << "[CDNA5 computeBarrierAfterThresholds overlap] barrier="
                      << summary.barrierKey << " barrierGroupSize=" << summary.barriers.size()
                      << " baseAfterThreshold=" << summary.afterThreshold
                      << " adjustedAfterThreshold=" << adjustedAfterThreshold
                      << " latencyWmmaBudget=" << summary.latencyWmmaBudget
                      << " intervalStart=" << (summary.afterThreshold - summary.wmmaWindowsNeeded)
                      << " intervalEnd=" << summary.afterThreshold << " wmmaWindowsNeeded="
                      << summary.wmmaWindowsNeeded << " pushedStart=" << pushedStart[i]
                      << " frontOverlapBudget=" << frontOverlapBudget[i]
                      << " lastOverlap=" << summary.lastOverlap << "\n");
    }
    return result;
}

// Compute "before" forced-barrier thresholds for this region.
//
//  Step 1  — for each barrier, collect all ds_reads after the barrier whose src
//            PSEUDO token matches a dest token produced by that barrier.
//  Step 2  — for each matching ds_read, starting from its post-barrier WMMA
//  index,
//            find the first consumer WMMA whose src overlaps the ds_read dest
//            VGPRs (scan ds_read -> regionEnd, then wrap regionStart ->
//            ds_read). Keep the largest consumer index across ds_reads
//            (MaximumWMMAIdx), and remember the latency of the ds_read that
//            defines that max.
//  Step 3  — residualCycles = max(0, MaximumWMMAIdx * wmmaIssueConfig.latency
//                                    - targetDSLoadLatency)
//  Step 4  — build candidate "before" caps from:
//            - beforeN: residualCycles / wmmaIssueConfig.latency
//            - maxFinalWmmaIdx: targetDSLoadLatency / wmmaIssueConfig.latency
//            - wmmaWindowsNeeded: WMMA windows the even spread gives all matching
//            ds_reads. Final threshold = max(0, min(beforeN, issuedCount
//                                             - max(maxFinalWmmaIdx,
//                                             wmmaWindowsNeeded))).
//  Step 5  — overlap adjustment: detect barriers whose WMMA-window intervals
//  overlap,
//            then for each such barrier pull its forced start earlier by the
//            overlap budget and widen its window span (kept within the region),
//            so overlapping barriers leave enough WMMA-window space to issue
//            their ds_loads.
std::unordered_map<StinkyInstruction*, CDNA5ReadyQueue::BarrierBeforeOutput>
CDNA5ReadyQueue::computeBarrierBeforeThresholds(IRList::iterator regionStart,
                                                IRList::iterator regionEnd) {
    std::unordered_map<StinkyInstruction*, BarrierBeforeOutput> result;
    struct BarrierBeforeSummary {
        StinkyInstruction* barrierKey;
        std::vector<StinkyInstruction*> barriers;
        int beforeThreshold;
        int wmmaWindowsNeeded;
        int dsLoadCount;
    };
    std::vector<BarrierBeforeSummary> overlapChecks;

    auto barrierGroups =
        groupBarrierTokens(collectBarrierTokens(regionStart, regionEnd, /*useSrc=*/false));

    for (const BarrierTokenGroup& group : barrierGroups) {
        StinkyInstruction* groupBarrier = group.barriers.back();
        for (StinkyInstruction* barrier : group.barriers) barrierDsLoadCounts_[barrier] = 0;
        // Step 1: scan (barrier, regionEnd] — collect all ds_reads whose src
        //         PSEUDO token matches a dest token of this barrier.
        struct DSReadMatch {
            uint32_t latency;
            std::unordered_set<uint32_t> destVGPRs;
            IRList::iterator it;
            int dsWmmaIdx;
        };
        int dsWmmaIdx = 0;
        std::vector<DSReadMatch> matchingDSReads;
        bool isAfterBarrier = false;
        for (IRList::iterator it = regionStart; it != regionEnd; ++it) {
            StinkyInstruction& inst = getStinkyInst(it);
            if (&inst == groupBarrier) isAfterBarrier = true;
            if (isMatrixInstruction(inst)) dsWmmaIdx++;
            if (!isDSRead(inst) || !isAfterBarrier) continue;
            for (const StinkyRegister& src : inst.getSrcRegs()) {
                if (isPseudoReg(src) && group.tokens.count(src.reg.idx)) {
                    matchingDSReads.push_back({static_cast<uint32_t>(inst.latencyCycles),
                                               collectDestVGPRs(inst), it, dsWmmaIdx});
                    break;
                }
            }
            // NOTE: currently a no-op detection stub. It scans for another barrier
            // that carries a dest PSEUDO token overlapping this group's tokens, but
            // the result is not recorded or acted upon yet (kept as a placeholder for
            // future cross-barrier token handling).
            if (isBarrier(inst) && &inst != groupBarrier) {
                for (const StinkyRegister& dest : inst.getDestRegs()) {
                    if (isPseudoReg(dest) && group.tokens.count(dest.reg.idx)) {
                        // Found one matching token on this barrier; no need to keep
                        // scanning its remaining dest operands.
                        break;
                    }
                }
            }
        }
        if (matchingDSReads.empty()) continue;

        // Step 2: for each matching ds_read, find the first consumer WMMA (with
        // wrap-around
        //         search order) whose src VGPRs overlap the ds_read dest VGPRs;
        //         take the maximum resulting WMMA index across all ds_reads
        //         (MaximumWMMAIdx).
        int maximumWMMAIdx = -1;
        int targetDSLoadLatency = 0;
        for (const DSReadMatch& dse : matchingDSReads) {
            int wmmaIdx = dse.dsWmmaIdx;
            bool found = false;
            // Scan in two segments: first from the ds_read position to regionEnd,
            // then wrap around from regionStart up to (but not including) the
            // ds_read.
            auto scanWMMA = [&](IRList::iterator scanStart, IRList::iterator scanEnd) {
                for (IRList::iterator it = scanStart; it != scanEnd; ++it) {
                    StinkyInstruction& inst = getStinkyInst(it);
                    if (!isMatrixInstruction(inst)) continue;
                    wmmaIdx++;
                    if (srcVGPRsOverlap(inst, dse.destVGPRs)) {
                        if (wmmaIdx > maximumWMMAIdx) {
                            maximumWMMAIdx = wmmaIdx;
                            targetDSLoadLatency = (int)dse.latency;
                        }
                        found = true;
                        return;  // Keep the first consumer WMMA for this ds_read.
                    }
                }
            };
            scanWMMA(dse.it, regionEnd);
            if (!found) scanWMMA(regionStart, dse.it);
        }
        if (maximumWMMAIdx == -1) continue;

        // Step 3: residualCycles = max(0, MaximumWMMAIdx * wmmaIssueConfig.latency
        //                               - targetDSLoadLatency)
        int residualCycles =
            std::max(0, maximumWMMAIdx * (int)wmmaIssueConfig.latency - targetDSLoadLatency);

        // Step 4: base before cap (in WMMA count units) from residual cycles.
        int beforeN = (residualCycles / (int)wmmaIssueConfig.latency);
        int maxFinalWmmaIdx = targetDSLoadLatency / (int)wmmaIssueConfig.latency;
        // Step 4.1: Consider the number of ds_load to be issued in this range.
        const int dsLoadCount = static_cast<int>(matchingDSReads.size());
        for (StinkyInstruction* barrier : group.barriers)
            barrierDsLoadCounts_[barrier] = dsLoadCount;
        const int wmmaWindowsNeeded = computeWmmaWindowsNeeded(dsLoadCount);
        // WMMA issue count that forces the barrier early enough for all dependent
        // ds_reads. Take the latest of three constraints, then subtract from total
        // WMMAs in the region:
        //   beforeN — remaining latency after the last consumer WMMA
        //   maxFinalWmmaIdx — absolute cap after the 1st ds_load (DS load latency /
        //   WMMA latency) wmmaWindowsNeeded — the windows the even spread gives
        //       all of these ds_loads.
        int beforeThreshold =
            std::max(0, std::min(beforeN, wmmaIssueConfig.issuedCount -
                                              std::max(maxFinalWmmaIdx, wmmaWindowsNeeded)));
        for (StinkyInstruction* barrier : group.barriers)
            result[barrier] = {beforeThreshold, beforeThreshold, wmmaWindowsNeeded, dsLoadCount};
        overlapChecks.push_back(
            {groupBarrier, group.barriers, beforeThreshold, wmmaWindowsNeeded, dsLoadCount});
        PASS_DEBUG(std::cerr << "[CDNA5 computeBarrierBeforeThresholds] barrier="
                             << " beforeThreshold=" << beforeThreshold
                             << " barrierGroupSize=" << group.barriers.size()
                             << " beforeN=" << beforeN << " maxFinalWmmaIdx=" << maxFinalWmmaIdx
                             << " wmmaWindowsNeeded=" << wmmaWindowsNeeded
                             << " numDsLoad=" << dsLoadCount << "\n");
    }

    // Step 5: each group's interval is [beforeThreshold, beforeThreshold +
    // wmmaWindowsNeeded). Mirror of computeBarrierAfterThresholds but walking
    // back-to-front: scan from the last barrier group backward, comparing each
    // group only with the groups before it. For an overlapping pair, decide the
    // back barrier by beforeThreshold (smaller = earlier on the WMMA axis); on a
    // tie the later-appearing group (larger index) is the back one:
    //   - the back barrier (smaller beforeThreshold) is pulled earlier by its own
    //   window until
    //     its interval end clears the overlapping front barrier's start (== that
    //     barrier's beforeThreshold): newBeforeThreshold = frontBeforeThreshold -
    //     wmmaWindowsNeeded.
    //   - the front barrier (larger beforeThreshold) keeps the prior behavior of
    //   pulling its
    //     beforeThreshold earlier by the shared overlap length.
    // Results are clamped to [0, issuedCount].
    const size_t n = overlapChecks.size();
    // pulledEnd[i] starts at the barrier's own interval end; overlapping front
    // barriers pull it down to their start so (pulledEnd - wmmaWindowsNeeded)
    // clears the overlap.
    std::vector<int> pulledEnd(n);
    std::vector<int> frontOverlapBudget(n, 0);  // shared length with overlapping back barriers
    for (size_t i = 0; i < n; ++i)
        pulledEnd[i] = overlapChecks[i].beforeThreshold + overlapChecks[i].wmmaWindowsNeeded;

    for (size_t i = n; i-- > 0;) {
        const int startI = overlapChecks[i].beforeThreshold;
        for (size_t j = i; j-- > 0;) {
            const int startJ = overlapChecks[j].beforeThreshold;
            const int overlapLen = std::min(pulledEnd[i], pulledEnd[j]) - std::max(startI, startJ);
            if (overlapLen <= 0) continue;

            // On a tie, the later-appearing group (i) is the back one, so j is the
            // front.
            const size_t back = startJ < startI ? j : i;
            const size_t front = back == j ? i : j;
            pulledEnd[back] = std::min(pulledEnd[back], overlapChecks[front].beforeThreshold);
            frontOverlapBudget[front] += overlapLen;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        const BarrierBeforeSummary& summary = overlapChecks[i];
        const int adjustedBeforeThreshold =
            std::max(0, pulledEnd[i] - summary.wmmaWindowsNeeded - frontOverlapBudget[i]);
        const int adjustedWmmaWindowsNeeded =
            std::max(0, std::min((int)wmmaIssueConfig.issuedCount - adjustedBeforeThreshold,
                                 summary.wmmaWindowsNeeded + frontOverlapBudget[i]));
        for (StinkyInstruction* barrier : summary.barriers)
            result[barrier] = {adjustedBeforeThreshold, summary.beforeThreshold,
                               adjustedWmmaWindowsNeeded, summary.dsLoadCount};
        PASS_DEBUG(std::cerr << "[CDNA5 computeBarrierBeforeThresholds overlap] barrier="
                             << summary.barrierKey
                             << " barrierGroupSize=" << summary.barriers.size()
                             << " baseBeforeThreshold=" << summary.beforeThreshold
                             << " adjustedBeforeThreshold=" << adjustedBeforeThreshold
                             << " dsLoadCount=" << barrierDsLoadCounts_[summary.barrierKey]
                             << " baseWmmaWindowsNeeded=" << summary.wmmaWindowsNeeded
                             << " adjustedWmmaWindowsNeeded=" << adjustedWmmaWindowsNeeded
                             << " pulledEnd=" << pulledEnd[i]
                             << " frontOverlapBudget=" << frontOverlapBudget[i] << "\n");
    }

    return result;
}

// Main scheduling orchestration:
//   Phase A: forced barrier — when wmmaIssuedCountThisRegion_ reaches a
//   per-barrier threshold. Phase B: WMMA if DS latency gate (rule 2) passed, DS
//   window cap (rule 4) respected,
//            loop head balance (rule 5) ok, and program order (rule 1) allows.
//   Phase C: inside WMMA latency window — fill with non-WMMA work.
//   Phase D: outside WMMA latency — pick smallest-id from any non-WMMA queue.
//   Phase E: forced WMMA — pick most-ready WMMA when all non-WMMA queues are
//   empty. Phase F: barriers — only after all compute queues (WMMA + non-WMMA)
//   are drained.
DAGNode* CDNA5ReadyQueue::pickOne() {
    PASS_DEBUG(
        std::cerr << "[CDNA5 pickOne] prevPick="
                  << (lastPickedNode_ ? std::to_string(lastPickedNode_->id) : std::string("none"))
                  << "\n");
    auto rememberPick = [this](DAGNode* node) {
        noteWmmaGapPick(node);
        lastPickedNode_ = node;
        if (isBarrier(*node->inst)) barriersIssuedThisRegion_.insert(node->inst);
        noteSccChainIssue(node);
        noteBarrierPairIssue(node);
        return node;
    };

    // Promotion decision (formerly the forced-barrier phase). Records which phase
    // must fire now; the non-promoted phases below gate themselves off via
    // isPromote(), and the promoted node issues through its own phase — one entry
    // point, no side effects here.
    decidePromote();

    // Pre-compute the best DS read by dsReadPriority once for all phases.
    DAGNode* pickedDS = bestDsRead();

    // Phase B — the promoted WMMA (a queue fill), else try WMMA if all gates pass.
    if (promotedPhase_ == PromotePhase::Wmma) {
        DAGNode* node = pickOneFromWMMA(promotedNode_);
        PASS_DEBUG(std::cerr << "[CDNA5 pickOne] Phase B picked queue-fill WMMA dagId=" << node->id
                             << "\n");
        return rememberPick(node);
    }
    if (promotedPhase_ == PromotePhase::None && !wmmaQueue.empty()) {
        auto [bestWMMA, bestLatency] = findMostReadyWMMA();

        DAGNode* smallestPickable = nullptr;
        int pickKind = -1;
        // Returns false when no non-WMMA can be issued right now (e.g. the only
        // pending ds_load is held back by the co-exec hazard gate). In that case
        // there is nothing to interleave, so the next WMMA should be allowed to go.
        int pickWait = 0;
        const bool hasPickableNonWmma =
            findSmallestPickableNonWmma(pickedDS, &smallestPickable, &pickKind, &pickWait);

        const bool blockWmmaForLoopHeadBalance = loopHeadBalanceHoldsWmma();
        // evenSpreadFillers: meeting the fill quota closes an open window early,
        // so surplus fillers are not pulled in to pad it. The quota can only
        // shorten a window, never lengthen it: once a region's fillers run out
        // the quota is unreachable, and the original cycle limit must still
        // release the WMMA, or every pickable ds_load/tensor_load would drain first.
        // The quota only stops fillers: ready tensor_load / ds_load work still issues in
        // this window, and only a window with nothing but fillers left is closed early.
        const bool nonFillerPickable =
            smallestPickable != nullptr &&
            (pickKind == kGlobalRead || pickKind == kLocalRead || pickKind == kPrefetch ||
             (isCriticalFiller(smallestPickable) && criticalMayIssue()) || memWorkFitsWindow_);
        const bool quotaClosedWindow =
            activeWmmaNode_ != nullptr && fillQuotaMet() && !nonFillerPickable;
        // Too little queued WMMA work to hide a non-WMMA stall: the next WMMA goes first, while
        // the queue has room (a full queue already covers it, and the wait fits other work).
        const bool refillActive = wmmaRefillActive(bestWMMA->inst->latencyCycles);
        // The refill only hides a stall: a non-WMMA pick that carries no wait issues now, so a
        // ready ds_load at a region start does not wait for the queue to fill.
        // A promoted prefetch (decidePromote) goes before the refill: refill first measured 1.8%
        // slower on mxf8_tn_medium, the only yaml it changes.
        const bool preemptForQueue = refillActive && (!hasPickableNonWmma || pickWait > 0);
        const bool blockWmmaForActiveWindow = !preemptForQueue && !quotaClosedWindow &&
                                              (coIssueCyclePos_ < activeWmmaLatency_) &&
                                              (smallestPickable != nullptr);

        bool blockWmmaForAtLeastOneNonWmmaInterleaving = false;
        if (lastPickedNode_ != nullptr) {
            blockWmmaForAtLeastOneNonWmmaInterleaving = !preemptForQueue && hasPickableNonWmma &&
                                                        isMatrixInstruction(*lastPickedNode_->inst);
        }
        const bool blockWmmaForCoexecSpacing = coexecSpacingHoldsWmma(bestWMMA, hasPickableNonWmma);
        PASS_DEBUG(
            std::cerr
            << "[CDNA5 pickOne] Phase B candidate wmmaId=" << bestWMMA->id
            << " bestLatency=" << bestLatency << " blockLoopHead=" << blockWmmaForLoopHeadBalance
            << " blockActiveWindow=" << blockWmmaForActiveWindow
            << " blockAtLeastOneNonWmmaInterleaving=" << blockWmmaForAtLeastOneNonWmmaInterleaving
            << " blockCoexecSpacing=" << blockWmmaForCoexecSpacing
            << " hasPickable=" << hasPickableNonWmma << " pickKind=" << pickKind
            << " pickedDS=" << (pickedDS ? int(pickedDS->id) : -1) << " clock=" << clock_
            << " smallest=" << (smallestPickable ? int(smallestPickable->id) : -1)
            << " credFull=" << dsReadInflight_.full() << " preempt=" << preemptForQueue
            << " outstanding=" << outstandingWmmas() << " cover=" << queuedCoverCycles()
            << " fills=" << nonWmmaFillsSinceActiveWmma_ << " localReadQ=" << localReadQueue.size()
            << " nonWmmaMinId="
            << (smallestPickable ? std::to_string(smallestPickable->id) : std::string("none"))
            << "\n");
        if (bestLatency <= 0 && !blockWmmaForLoopHeadBalance && !blockWmmaForActiveWindow &&
            !blockWmmaForAtLeastOneNonWmmaInterleaving && !blockWmmaForCoexecSpacing) {
            DAGNode* node = pickOneFromWMMA(bestWMMA);
            PASS_DEBUG(std::cerr << "[CDNA5 pickOne] Phase B picked WMMA dagId=" << node->id
                                 << "\n");
            return rememberPick(node);
        }
    }

    // Phase C+D — NonWmmaFill: fill with non-WMMA work, inside or outside a WMMA window.
    if (isPromote(PromotePhase::NonWmmaFill)) {
        if (promotedPhase_ == PromotePhase::NonWmmaFill && promotedNode_)
            return rememberPick(popNonWmma(promotedNode_, promotedKind_));

        // Inside a window with nothing pickable, time moves on and the pick is tried once more.
        for (bool inWindow = coIssueCyclePos_ < activeWmmaLatency_;; inWindow = false) {
            DAGNode* smallestPickable = nullptr;
            int pickKind = -1;
            int pickWait = 0;
            if (findSmallestPickableNonWmma(pickedDS, &smallestPickable, &pickKind, &pickWait)) {
                // Over the WMMA gap budget: the next WMMA goes first (Phase E). With no WMMA
                // ready the budget is relaxed.
                if (wmmaGapMsbBudgetOn() && !wmmaGapAllows(smallestPickable)) {
                    PASS_DEBUG(std::cerr
                               << "[CDNA5 wmmaGapBudget] "
                               << (wmmaQueue.empty() ? "relaxed" : "yield to WMMA")
                               << " dagId=" << smallestPickable->id << " insts=" << wmmaGapInsts_
                               << " msbSwitches=" << wmmaGapMsbSwitches_
                               << " switches=" << wmmaGapSwitchesMsb(smallestPickable) << "\n");
                    if (!wmmaQueue.empty()) break;
                }
                PASS_DEBUG(std::cerr << "[CDNA5 pickOne] NonWmmaFill picked dagId="
                                     << smallestPickable->id << " kind=" << pickKind
                                     << " wait=" << pickWait << " inWindow=" << inWindow << "\n");
                // Every wait (ds credit, RAW, hazard) is elapsed time.
                if (pickWait > 0) advanceTime(pickWait, TimeKind::Elapsed);
                return rememberPick(popNonWmma(smallestPickable, pickKind));
            }
            if (!inWindow) break;
            // Only to the oldest queued WMMA's end: the queue is not drained (depth 1: window end).
            advanceTime(std::min(activeWmmaLatency_ - coIssueCyclePos_, soonestQueueEnd()),
                        TimeKind::Elapsed);
        }
    }

    // Phase G — final safety net: force-pick the least-blocked ready node to guarantee progress.
    auto pickFallback = [&]() -> DAGNode* {
        DAGNode* fallback = nullptr;
        int fallbackKind = -1;
        int fallbackWait = 0;
        if (!findOldestFallbackNonWmma(pickedDS, &fallback, &fallbackKind, &fallbackWait))
            return nullptr;
        // RAW/hazard and global credit-drain waits are real elapsed time.
        int realWait = fallbackWait;
        if (fallbackKind == kGlobalRead && globalReadQueueFull())
            realWait = std::max(realWait, globalReadInflight_.minResidual());
        if (realWait > 0) advanceTime(realWait, TimeKind::Elapsed);
        PASS_DEBUG(std::cerr << "[CDNA5 pickOne] Phase G fallback pick dagId=" << fallback->id
                             << " kind=" << fallbackKind << " wait=" << realWait << "\n");
        return rememberPick(popNonWmma(fallback, fallbackKind));
    };

    // Phase E — forced WMMA: pick the most-ready WMMA before barriers.
    if (promotedPhase_ == PromotePhase::None && !wmmaQueue.empty()) {
        auto [bestWMMA, bestLatency] = findMostReadyWMMA();
        PASS_DEBUG(std::cerr << "[CDNA5 pickOne] Phase E forced WMMA dagId=" << bestWMMA->id
                             << " bestLatency=" << bestLatency << " wmmaIssuedInRegion="
                             << wmmaIssuedCountThisRegion_ << " clock=" << clock_ << "\n");
        // No WMMA can issue yet: a memory op held for the scoreboard goes first (Phase G).
        if (bestLatency > 0 && heldMemOpPending())
            if (DAGNode* n = pickFallback()) return n;
        // The queued WMMA can only start once its sources arrive: that stall elapses.
        if (wmmaQueueOn() && bestLatency > 0) advanceTime(bestLatency, TimeKind::Elapsed);
        DAGNode* node = pickOneFromWMMA(bestWMMA);
        return rememberPick(node);
    }

    // Barrier phase — the single entry point for issuing a barrier. When a
    // barrier was promoted (threshold met), the phases above gated off and we
    // arrive here to issue that exact node (formerly the forced-barrier phase
    // ahead of WMMA). Otherwise this is the drain case: issue the lowest-id
    // eligible barrier once all compute has been picked. A barrier held back (an open
    // SCC chain, an open barrier pair) waits for a later phase to clear it.
    if (isPromote(PromotePhase::Barrier) && !barrierQueue.empty()) {
        DAGNode* barrier = nullptr;
        if (promotedPhase_ == PromotePhase::Barrier) {
            barrier = promotedNode_;
            barrierQueue.erase(barrier);
        } else {
            for (DAGNode* cand : barrierQueue) {
                if (!isBarrierEligibleNow(cand)) continue;
                barrier = cand;
                break;
            }
            if (barrier) barrierQueue.erase(barrier);
        }
        if (barrier) {
            updateWMMAStatus(barrier);
            const bool queueReset = isBarrierWait(*barrier->inst);
            // The stall in front of a barrier wait (s_wait_dscnt / s_wait_tensorcnt, not simulated)
            // lets the queued WMMAs finish: take the WMMA queue as empty.
            if (queueReset) resetActiveWindow();
            // This barrier may be opening a ds stage whose batches were counted from its planned
            // window. It can issue later than that (a predecessor was held, an SCC chain, an open
            // barrier pair). Count the batches from here; the stage's planned end stays.
            dsSpread_.noteOpen(barrier->id, wmmaIssuedCountThisRegion_);
            if (queueReset)
                wmmaQueueFillPending_ = wmmaQueueOn() && loopQueueFillPolicy_.value_or(false);
            PASS_DEBUG(std::cerr << "[DAG CDNA5 pickOne] barrier dagId=" << barrier->id
                                 << " promoted=" << (promotedPhase_ == PromotePhase::Barrier)
                                 << "\n";
                       barrier->inst->dump(std::cerr); std::cerr << "\n");
            return rememberPick(barrier);
        }
    }

    if (DAGNode* n = pickFallback()) return n;

    // Only barriers are left and an SCC chain is still holding them back.
    // applyClusterBarrierSccRule only locks chains whose readers can all issue
    // without the barrier going first, so a locked chain always has a reader to
    // make progress on; reaching here means the SCC/barrier ordering invariant
    // broke.
    if (clusterBarrierEnabled() && openSccChain_ != 0 && !barrierQueue.empty()) {
        STINKY_UNREACHABLE("CDNA5ReadyQueue::pickOne: open SCC chain but only barriers are ready");
    }
    // Only barriers are left and an open signal holds them all: its wait is not ready, yet a wait
    // depends only on its own signal and its own token's memory ops.
    if (!openBarrierIds_.empty() && !barrierQueue.empty()) {
        STINKY_UNREACHABLE("CDNA5ReadyQueue::pickOne: open barrier signal but no wait is ready");
    }

    assert(false && "CDNA5ReadyQueue::pickOne: all buckets empty");
    return nullptr;
}

// Route ready DAG nodes into priority buckets.
void CDNA5ReadyQueue::push(DAGNode* node) {
    readyWmmaCount_[node->inst] = wmmaIssuedCountThisRegion_;
    if (isMatrixInstruction(*node->inst)) {
        wmmaQueue.push(node);
        return;
    }

    if (getPassContext().getPassFeatureConfig().dagFeatures.distributeGlobalRead &&
        isTensorLoad(*node->inst)) {
        globalReadQueue.push(node);
        return;
    }

    if (isDSRead(*node->inst)) {
        localReadQueue.push(node);
        return;
    }

    if (isVectorALU(*node->inst) || isTranscendental(*node->inst)) {
        valuQueue.push(node);
        return;
    }

    if (isBarrier(*node->inst)) {
        barrierQueue.push(node);
        return;
    }

    if (blockPrefetchLead_ > 0 && isGlobalPrefetch(*node->inst)) {
        prefetchQueue.push(node);
        return;
    }

    otherQueue.push(node);
}

bool CDNA5ReadyQueue::empty() const {
    return wmmaQueue.empty() && globalReadQueue.empty() && localReadQueue.empty() &&
           valuQueue.empty() && otherQueue.empty() && barrierQueue.empty() && prefetchQueue.empty();
}

// Per-BB init. Rule (5): cross-BB loop tail WMMA detection.
// Resets co-issue timeline. Sets WMMA issue config from first WMMA in block.
void CDNA5ReadyQueue::onInit(IRList::iterator regionStart, IRList::iterator regionEnd) {
    regionDag_ = nullptr;  // set per region in onInitRegion; the previous region's DAG is gone
    deferFirstHeadWmmaActive_ = false;
    deferHeadBalanceThisRegion_ = false;
    headerFillPending_ = true;

    // Per-BB like the PipeOps lanes: the tracker walks the BB's final order from an empty
    // state.
    const auto& feats = getPassContext().getPassFeatureConfig().dagFeatures;
    // Per-BB prefetch lead: a block of short stages runs with none (StageWmmaCounter).
    StageWmmaCounter stage;
    formWmma_ = nullptr;
    for (IRList::iterator it = regionStart; it != regionEnd; ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (!inst) continue;
        stage.add(*inst);
        if (!formWmma_ && isMatrixInstruction(*inst)) formWmma_ = inst;
    }
    blockPrefetchLead_ =
        stage.effectiveLead(feats.prefetchLeadWmmas, feats.prefetchLeadMinStageWmmas);
    waitAlu_ =
        feats.waitAluScoreboard || feats.waitAluHoldStrictCount >= 0 || feats.dsOneWaitAluPerWindow
            ? std::make_unique<WaitAluTracker>(
                  getPassContext(), gfx1250InsertWaitAluOptions(feats.enableESM2TrackValuVsrc))
            : nullptr;

    // PipeOps lanes are per-BB (not per-region — they persist across side-effect cuts).
    for (auto& gate : pipeOpGates_) gate.clear();
    std::fill(pipeOpCount_.begin(), pipeOpCount_.end(), 0);

    resetActiveWindow();
    carriedWar_.clear();
    openBarrierIds_.clear();
    wmmaGapInsts_ = 0;
    wmmaGapMsbSwitches_ = 0;
    wmmaGapMsb_ = -1;
    nonWmmaFillsSinceActiveWmma_ = 0;
    fillsThisWindow_ = 0;
    windowTookWaitAluDs_ = false;
    dsIssuedThisGap_ = 0;
    globalReadInflight_ = InFlightQueue(globalReadQueueDepth());
    dsReadInflight_ = InFlightQueue(dsReadQueueDepth());
    currentBB_ = (regionStart != regionEnd) ? regionStart->getParent() : nullptr;

    if (getPassContext().getPassFeatureConfig().loopConfig.unrollGemm == false) return;

    const Loop* loop = getLoop();
    if (loop && loop->headerBB && loop->latchBB) {
        if (latchBBTailIsWmma(*loop->latchBB)) deferFirstHeadWmmaActive_ = true;
    }

    wmmaIssueConfig.latency = 0;
    wmmaIssueConfig.issueCycles = 1;
    for (IRList::iterator it = regionStart; it != regionEnd; ++it) {
        auto* instPtr = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (!instPtr) continue;
        if (isMatrixInstruction(*instPtr)) {
            wmmaIssueConfig.latency = instPtr->latencyCycles;
            wmmaIssueConfig.issueCycles = instPtr->issueCycles;
            break;
        }
    }
    // Resolve each PipeOps rule's distance: table value, else arch policy, else derived
    // from this BB's WMMA cost.
    for (int ruleIdx = 0; ruleIdx < hw_.hazards.numRules; ++ruleIdx) {
        const HazardRule& rule = hw_.hazards.rules[ruleIdx];
        if (rule.unit != HazardUnit::PipeOps) continue;
        const int warGateOverride =
            getPassContext().getPassFeatureConfig().dagFeatures.warGateWmmas;
        int distance = rule.distance > 0     ? rule.distance
                       : warGateOverride > 0 ? warGateOverride
                                             : config_.warGateWmmas;
        if (distance <= 0)
            distance = deriveWarGateWmmas(wmmaIssueConfig.latency, wmmaIssueConfig.issueCycles);
        pipeOpDistance_[ruleIdx] = distance;
    }

    restoreCrossBBStateFromLoop();

    // Seed the in-flight credit pool from loop-carried state:
    // crossBBGlobalReadCount_ credits, each stamped with the worst-case remaining
    // drain (reconstructs the most-constrained predecessor so no incoming path
    // over-issues).
    if (globalReadQueueDepth() > 0 && crossBBGlobalReadCount_ > 0)
        globalReadInflight_.seed(crossBBGlobalReadCount_, crossBBGlobalReadResidual_);
    // Same credit-pool seeding for the ds_load (LDS return queue) pacer, so a
    // real loop re-entry doesn't model the queue as empty while hardware still
    // has the prior iteration's tail draining -- each credit keeps its own
    // remaining drain latency (see crossBBDsReadResiduals_) rather than
    // collapsing to one worst-case value.
    if (dsReadQueueDepth() > 0 && !crossBBDsReadResiduals_.empty())
        dsReadInflight_.seed(crossBBDsReadResiduals_);
}

// KNOWN LIMITATION: on the scheduler's single RPO pass this currently carries
// nothing across a loop back-edge. StinkyDAGSchedulerPass walks blocks in RPO
// and ScheduleAnalysisCache is written in onFinishBB, so a loop header is
// visited BEFORE its latch: the back-edge predecessor has no stored state yet,
// lookup() returns null, and sawLoopPred stays false -- the header falls back to
// its (cold) preheader. A single-BB loop body hits the same thing via its own
// self-edge. So the seeding below only takes effect if a block is scheduled
// twice, which nothing does today.
//
// Confirm with a PASS_DEBUG on sawLoopPred before relying on it. Making it live
// needs either a second pass over loop bodies, a fixed-point iteration, or an
// analytical steady-state estimate at region init -- not a change here.
void CDNA5ReadyQueue::restoreCrossBBStateFromLoop() {
    crossBBDsResiduals_.clear();
    crossBBGlobalReadCount_ = 0;
    crossBBGlobalReadResidual_ = 0;
    crossBBDsReadResiduals_.clear();
    const Loop* loop = getLoop();
    if (!currentBB_ || !loop || !loop->contains(currentBB_) || !getAnalysisCache()) return;

    // Global-read credits: loop predecessors take priority over non-loop ones
    // (the loop body runs many iterations, so its carried state governs steady
    // state). Take the max within the chosen group on both axes — occupancy and
    // residual drain — so no predecessor path is left over-issuing.
    //
    // ds_load credits follow the same loop-vs-non-loop priority, but keep each
    // credit's own residual instead of collapsing to a count/worst-case pair:
    // within the chosen group, the predecessor with more credits still in
    // flight is the more-constrained one, so its whole residual list wins.
    int loopCount = 0, loopRes = 0, nonLoopCount = 0, nonLoopRes = 0;
    std::vector<int> dsLoopResiduals, dsNonLoopResiduals;
    bool sawLoopPred = false;

    for (BasicBlock* pred : currentBB_->getPredecessors()) {
        const BBScheduleState* state = getAnalysisCache()->lookup(pred);
        if (!state) continue;
        for (const auto& [regIdx, rem] : state->dsResiduals) {
            if (rem > 0) crossBBDsResiduals_[regIdx] = std::max(crossBBDsResiduals_[regIdx], rem);
        }
        if (loop->contains(pred)) {
            sawLoopPred = true;
            loopCount = std::max(loopCount, state->globalReadInflightCount);
            loopRes = std::max(loopRes, state->globalReadResidual);
            if (state->dsReadResiduals.size() > dsLoopResiduals.size())
                dsLoopResiduals = state->dsReadResiduals;
        } else {
            nonLoopCount = std::max(nonLoopCount, state->globalReadInflightCount);
            nonLoopRes = std::max(nonLoopRes, state->globalReadResidual);
            if (state->dsReadResiduals.size() > dsNonLoopResiduals.size())
                dsNonLoopResiduals = state->dsReadResiduals;
        }
    }
    crossBBGlobalReadCount_ = sawLoopPred ? loopCount : nonLoopCount;
    crossBBGlobalReadResidual_ = sawLoopPred ? loopRes : nonLoopRes;
    crossBBDsReadResiduals_ = sawLoopPred ? dsLoopResiduals : dsNonLoopResiduals;
}

void CDNA5ReadyQueue::onFinishBB() {
    if (!currentBB_ || !getAnalysisCache()) return;
    getAnalysisCache()->store(currentBB_,
                              {0, regDataReadyCounters, globalReadInflight_.size(),
                               globalReadInflight_.maxResidual(), dsReadInflight_.residuals()});
}

// Per scheduling region. Rule (4): per-WMMA-window DS cap (computed in
// pickOneFromWMMA). Rule (2): seedWmmaDsLatencyFromPrefix. Rule (5): head
// balance. Barrier thresholds: computeBarrierAfterThresholds /
// computeBarrierBeforeThresholds.
void CDNA5ReadyQueue::onInitRegion(IRList::iterator regionStart, IRList::iterator regionEnd,
                                   IRList::iterator blockBegin, const RegionDependencies& deps) {
    regionDag_ = &deps.dag;
    carryQueuedWar();
    hardwareWmmaQueueDepth_ = 1;
    for (const auto& n : deps.dag.nodes) {
        if (!isMatrixInstruction(*n.inst)) continue;
        const int depth = n.inst->getHwInstDesc()->wmmaQueueDepth;
        if (depth > 0) {
            hardwareWmmaQueueDepth_ = depth;
            break;
        }
    }
    wmmaIssuedCountThisRegion_ = 0;
    readyWmmaCount_.clear();
    barriersIssuedThisRegion_.clear();
    wmmaRefilling_ = false;
    wmmaRefillLeft_ = 0;
    wmmaQueueFillPending_ = false;
    lastPickedNode_ = nullptr;
    // SCC chain locks are per-region: chain ids index the prior region's
    // DAGNodeList, and region boundaries are side-effect cuts no reordering
    // crosses anyway.
    openSccChain_ = 0;
    sccReadersLeft_ = 0;
    // (B) elapse ordering state is per-region: reset the touch map and clock so a
    // new region starts with all regs "very old" (no spurious deferrals from a
    // prior region).
    regLastTouch_.clear();
    // pipeOpGates_ NOT cleared here — they persist across regions (cleared per-BB). A later
    // WMMA region still needs them, and a WMMA-free region defers a gated ds_load to its end.
    clock_ = 0;
    // Per-region: MSB state is not carried across a region boundary (side-effect
    // cut).
    currentMsb_ = -1;
    // Clear per-region node ptr; it dangles into the previous region's freed
    // DAGNodeList.
    resetActiveWindow();
    nonWmmaFillsSinceActiveWmma_ = 0;
    fillsThisWindow_ = 0;
    windowTookWaitAluDs_ = false;
    dsIssuedThisGap_ = 0;
    fillQuotaPerWindow_ = 0;
    wmmaPosByNode_.clear();
    remainingDs_.clear();
    regionWmmaWindows_.clear();
    regionNodeId_.clear();

    // A VALU feeding a WMMA (splat v_perm) issues no earlier than the WMMA
    // kWmmaParentValuLeadWindows before its first consumer: a v_perm in the window right before
    // its consumer delays it; one window earlier hides that. A DAG-only edge: the VALU stays an
    // ordinary valuQueue candidate.
    {
        std::vector<unsigned> wmmaIds;
        std::vector<int> wmmaPos(deps.dag.nodes.size(), -1);
        for (unsigned n = 0; n < deps.dag.nodes.size(); ++n) {
            if (!isMatrixInstruction(*deps.dag.nodes[n].inst)) continue;
            wmmaPos[n] = static_cast<int>(wmmaIds.size());
            wmmaIds.push_back(n);
        }
        for (unsigned n = 0; n < deps.dag.nodes.size(); ++n) {
            // feedsWmma also marks a WMMA whose D a later WMMA accumulates into.
            if (!deps.dag.nodes[n].feedsWmma || isMatrixInstruction(*deps.dag.nodes[n].inst))
                continue;
            unsigned firstConsumer = UINT_MAX;
            for (unsigned succ : deps.dag.graph[n])
                if (isMatrixInstruction(*deps.dag.nodes[succ].inst))
                    firstConsumer = std::min(firstConsumer, succ);
            if (firstConsumer == UINT_MAX || wmmaPos[firstConsumer] <= 0) continue;
            const int lead = std::max(0, wmmaPos[firstConsumer] - kWmmaParentValuLeadWindows);
            deps.requestedConstraints.emplace_back(
                const_cast<StinkyInstruction*>(deps.dag.nodes[wmmaIds[lead]].inst),
                const_cast<StinkyInstruction*>(deps.dag.nodes[n].inst));
        }
    }

    if (getPassContext().getPassFeatureConfig().loopConfig.unrollGemm == false) return;

    const Loop* loop = getLoop();
    deferHeadBalanceThisRegion_ = deferFirstHeadWmmaActive_ && loop &&
                                  loop->headerBB == blockBegin->getParent() &&
                                  regionStart != blockBegin;

    seedWmmaDsLatencyFromPrefix(blockBegin, regionStart, regDataReadyCounters, crossBBDsResiduals_);

    wmmaIssueConfig.issuedCount = 0;
    dsTotalThisRegion_ = 0;
    dsIssuedThisRegion_ = 0;
    wmmaTotalThisRegion_ = 0;
    lastDsGapThisRegion_ = -2;
    lastDsCatchingUp_ = false;
    hasWMMAInRegion_ = false;
    std::unordered_set<StinkyInstruction*> regionInsts;
    const auto& dagFeatures = getPassContext().getPassFeatureConfig().dagFeatures;
    int regionFillerCount = 0;
    regionCoIssueSlots_ = 0;
    for (IRList::iterator it = regionStart; it != regionEnd; ++it) {
        auto* instPtr = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (!instPtr) continue;
        StinkyInstruction& inst = *instPtr;
        regionInsts.insert(instPtr);

        // Fillers are what push() routes to otherQueue/valuQueue, minus global prefetches: with
        // PrefetchLeadWmmas = 0 a prefetch sits in otherQueue but is not counted here.
        if (!isMatrixInstruction(inst) && !isDSRead(inst) && !isBarrier(inst) &&
            !(dagFeatures.distributeGlobalRead && isTensorLoad(inst)) && !isGlobalPrefetch(inst))
            ++regionFillerCount;

        if (isMatrixInstruction(inst) && regionCoIssueSlots_ == 0)
            regionCoIssueSlots_ = popcount16(inst.coIssueWindow);
        if (isMatrixInstruction(inst)) {
            wmmaIssueConfig.issuedCount++;
            ++wmmaTotalThisRegion_;
            hasWMMAInRegion_ = true;
        } else if (isDSRead(inst)) {
            ++dsTotalThisRegion_;
        }
    }

    wmmaPosByNode_.assign(deps.dag.nodes.size(), -1);
    remainingDs_.assign(deps.dag.nodes.size(), false);
    regionWmmaWindows_.clear();
    regionNodeId_.clear();
    for (unsigned id = 0; id < deps.dag.nodes.size(); ++id) {
        const DAGNode& node = deps.dag.nodes[id];
        regionNodeId_[node.inst] = id;
        if (isMatrixInstruction(*node.inst)) {
            wmmaPosByNode_[id] = static_cast<int>(regionWmmaWindows_.size());
            regionWmmaWindows_.push_back({node.inst->latencyCycles, node.inst->issueCycles,
                                          node.inst->coIssueWindow,
                                          node.inst->getHwInstDesc()->blockedScaleMask});
        } else if (isDSRead(*node.inst)) {
            remainingDs_[id] = true;
        }
    }

    // The queue starts empty at the loop header's first WMMA region and in a region cut by a
    // barrier wait: fill it first. The loop-head deferral wins over the fill.
    if (wmmaQueueOn() && hasWMMAInRegion_) {
        const bool headerStart =
            headerFillPending_ && loop && loop->headerBB == blockBegin->getParent();
        bool afterWait = false;
        if (regionStart != blockBegin) {
            auto* prev = dyn_cast<StinkyInstruction>(std::prev(regionStart).getNodePtr());
            afterWait = prev != nullptr && isBarrierWait(*prev);
        }
        if (headerStart) headerFillPending_ = false;
        const bool resetCandidate = (headerStart || afterWait) && !deferHeadBalanceThisRegion_;
        wmmaQueueFillPending_ =
            resetCandidate && (headerStart || loopQueueFillPolicy_.value_or(false));
    }

    // Ceil, not floor: a typical loop has far fewer fillers than WMMAs (e.g.
    // 25 / 128), and floor would give a quota of 0 that never closes a window.
    if (dagFeatures.evenSpreadFillers && wmmaTotalThisRegion_ > 0)
        fillQuotaPerWindow_ = (regionFillerCount + wmmaTotalThisRegion_ - 1) / wmmaTotalThisRegion_;
    regionFillerTotal_ = regionFillerCount;
    fillersIssuedThisRegion_ = 0;

    barrierWmmaThresholds_.clear();
    barrierBorrowWmmas_.clear();
    barrierUnpulledThresholds_.clear();
    tensorSideBarriers_.clear();
    barrierDsLoadCounts_.clear();
    barrierDrainWmmas_.clear();
    barrierDrainDropped_.clear();
    if (hasWMMAInRegion_) {
        // Layer 1/3 (base merge):
        // Build one threshold map from two independent estimators:
        //   - afterThresholds : step-4 overlap/window placement. Step 4b may
        //     replace it when the parent-WMMA drain is later.
        //   - beforeThresholds: where the barrier should sit so the
        //     post-barrier ds_loads can issue and be consumed.
        // A barrier in both maps averages the two. The average may pull the
        // step-4 after earlier, but not earlier than depThreshold (the
        // parent-WMMA index plus the same drain budget). That dependency is
        // the floor even when it did not replace the overlap after, because
        // overlap can sit later than the parent drain. Example: overlap after
        // 50, dep 45, before 30 averages to 40, and the barrier keeps 45.
        auto afterThresholds = computeBarrierAfterThresholds(regionStart, regionEnd);
        auto beforeThresholds = computeBarrierBeforeThresholds(regionStart, regionEnd);
        for (auto& [barrier, afterOutput] : afterThresholds) {
            barrierWmmaThresholds_[barrier] = afterOutput.afterThreshold;
            barrierDrainWmmas_[barrier] = afterOutput.latencyWmmaBudget;
        }
        for (auto& [barrier, beforeOutput] : beforeThresholds) {
            tensorSideBarriers_.insert(barrier);
            auto it = barrierWmmaThresholds_.find(barrier);
            if (it != barrierWmmaThresholds_.end()) {
                const int afterThreshold = it->second;
                const int beforeThreshold = beforeOutput.beforeThreshold;
                const int averaged = (afterThreshold + beforeThreshold) / 2;
                const int depThreshold = afterThresholds.find(barrier)->second.depThreshold;
                it->second = std::max(depThreshold, averaged);
                PASS_DEBUG(std::cerr << "[CDNA5 onInitRegion after-before floor] barrier="
                                     << barrier << " afterThreshold=" << afterThreshold
                                     << " beforeThreshold=" << beforeThreshold
                                     << " depThreshold=" << depThreshold << " averaged=" << averaged
                                     << " merged=" << it->second << "\n");
            } else {
                barrierWmmaThresholds_[barrier] = beforeOutput.beforeThreshold;
            }
        }
        // Layer 2/3 (exclusive overlap reconcile):
        // Some signal/wait-like pairs are split: one member only lands in the
        // "after" model while its counterpart only lands in the "before" model.
        // For those cross-map-only pairs, compare their implied WMMA ranges.
        // On overlap, pull after toward before minus the separation slack when
        // both issue demands plus that slack fit in the region and in front of
        // the before threshold. Otherwise split totalWmma proportionally: pull
        // after earlier (min) and push before later (max). Overlap means the
        // full parent drain does not fit, so neither path may pull after
        // earlier than maxParentWmmaIdx + 1. Separation that after cannot give
        // up past that parent is added to before.
        struct BarrierGroupThresholdSummary {
            StinkyInstruction* anchor = nullptr;
            std::vector<StinkyInstruction*> barriers;
            int threshold = 0;      // current promote threshold
            int baseThreshold = 0;  // unclamped estimator end/begin for overlap
            // Claimed WMMA span for overlap detection:
            //   after:  unclamped wmmaWindowsNeeded + latencyWmmaBudget
            //   before: wmmaWindowsNeeded
            int claimWindow = 0;
            // Proportional-split demand. After intentionally uses issue-only
            // windows (no drain); before uses the same value as claimWindow.
            int splitNeeded = 0;
            // Layer-2 target across overlapping pairs. After keeps the earliest
            // target (min) that is still after its parent WMMA. Before moves
            // later on the proportional-split path, and also when a gap cannot
            // be opened by pulling after earlier than maxParentWmmaIdx + 1.
            int pendingThreshold = 0;
            // Latest parent WMMA among the group's after-map barriers. 0 when
            // none of those ds_loads has a WMMA parent.
            int maxParentWmmaIdx = 0;
            // Descendants used when publishing hard orderings on overlap.
            std::vector<StinkyInstruction*> descendantLoads;
            // A proportional placement keeps the signal/wait pair together for
            // MergeBarrierPass.
            bool sawProportionalPlacement = false;
        };
        auto setGroupThreshold = [&](const BarrierGroupThresholdSummary& group, int threshold) {
            for (StinkyInstruction* barrier : group.barriers) {
                auto it = barrierWmmaThresholds_.find(barrier);
                if (it != barrierWmmaThresholds_.end()) it->second = threshold;
            }
        };

        auto buildExclusiveAfterGroups = [&]() {
            std::vector<BarrierGroupThresholdSummary> groups;
            auto grouped =
                groupBarrierTokens(collectBarrierTokens(regionStart, regionEnd, /*useSrc=*/true));
            for (const auto& group : grouped) {
                int thresholdSum = 0;
                int thresholdCount = 0;
                int baseThresholdSum = 0;
                int baseThresholdCount = 0;
                int maxClaimWindow = 0;
                int maxSplitNeeded = 0;
                int maxParentWmmaIdx = 0;
                bool hasPrimary = false;
                bool hasCross = false;
                for (StinkyInstruction* barrier : group.barriers) {
                    auto thIt = barrierWmmaThresholds_.find(barrier);
                    if (thIt == barrierWmmaThresholds_.end()) continue;
                    thresholdSum += thIt->second;
                    thresholdCount++;
                    auto pIt = afterThresholds.find(barrier);
                    if (pIt != afterThresholds.end()) {
                        hasPrimary = true;
                        baseThresholdSum += pIt->second.baseAfterThreshold;
                        baseThresholdCount++;
                        // Full unclamped after demand for overlap detection.
                        maxClaimWindow = std::max(maxClaimWindow,
                                                  std::max(0, pIt->second.wmmaWindowsNeeded +
                                                                  pIt->second.latencyWmmaBudget));
                        maxSplitNeeded =
                            std::max(maxSplitNeeded, std::max(0, pIt->second.wmmaWindowsNeeded));
                        maxParentWmmaIdx = std::max(maxParentWmmaIdx, pIt->second.maxParentWmmaIdx);
                    }
                    if (beforeThresholds.find(barrier) != beforeThresholds.end()) hasCross = true;
                }
                if (!hasPrimary || hasCross || thresholdCount == 0 || baseThresholdCount == 0)
                    continue;
                BarrierGroupThresholdSummary summary;
                summary.anchor = group.barriers.front();
                summary.barriers = group.barriers;
                summary.threshold = thresholdSum / thresholdCount;
                summary.baseThreshold = baseThresholdSum / baseThresholdCount;
                summary.claimWindow = maxClaimWindow;
                summary.splitNeeded = maxSplitNeeded;
                summary.maxParentWmmaIdx = maxParentWmmaIdx;
                summary.pendingThreshold = summary.threshold;
                groups.push_back(std::move(summary));
            }
            return groups;
        };

        auto buildExclusiveBeforeGroups = [&]() {
            std::vector<BarrierGroupThresholdSummary> groups;
            auto grouped =
                groupBarrierTokens(collectBarrierTokens(regionStart, regionEnd, /*useSrc=*/false));
            for (const auto& group : grouped) {
                int thresholdSum = 0;
                int thresholdCount = 0;
                int baseThresholdSum = 0;
                int baseThresholdCount = 0;
                int maxClaimWindow = 0;
                bool hasPrimary = false;
                bool hasCross = false;
                for (StinkyInstruction* barrier : group.barriers) {
                    auto thIt = barrierWmmaThresholds_.find(barrier);
                    if (thIt == barrierWmmaThresholds_.end()) continue;
                    thresholdSum += thIt->second;
                    thresholdCount++;
                    auto pIt = beforeThresholds.find(barrier);
                    if (pIt != beforeThresholds.end()) {
                        hasPrimary = true;
                        baseThresholdSum += pIt->second.baseBeforeThreshold;
                        baseThresholdCount++;
                        maxClaimWindow =
                            std::max(maxClaimWindow, std::max(0, pIt->second.wmmaWindowsNeeded));
                    }
                    if (afterThresholds.find(barrier) != afterThresholds.end()) hasCross = true;
                }
                if (!hasPrimary || hasCross || thresholdCount == 0 || baseThresholdCount == 0)
                    continue;
                BarrierGroupThresholdSummary summary;
                summary.anchor = group.barriers.front();
                summary.barriers = group.barriers;
                summary.threshold = thresholdSum / thresholdCount;
                summary.baseThreshold = baseThresholdSum / baseThresholdCount;
                summary.claimWindow = maxClaimWindow;
                // before: split demand matches claim window (prior window usage).
                summary.splitNeeded = maxClaimWindow;
                summary.pendingThreshold = summary.threshold;
                groups.push_back(std::move(summary));
            }
            return groups;
        };

        auto exclusiveAfterGroups = buildExclusiveAfterGroups();
        auto exclusiveBeforeGroups = buildExclusiveBeforeGroups();
        const int totalWmma = std::max(1, wmmaIssueConfig.issuedCount);
        const int targetTensorLoadWmmaSpace = this->tensorLoadWmmaSpace();

        // Collect transitive def-use descendants of \p seeds matching \p isMatch.
        // Traversal stops at instructions outside this scheduling region: their own
        // descendants can never map to a valid hard constraint (the scheduler only
        // knows about in-region instructions), so there is nothing to gain by
        // walking past them.
        auto collectDescendants = [&](const std::vector<StinkyInstruction*>& seeds,
                                      auto&& isMatch) {
            std::vector<StinkyInstruction*> pending(seeds.begin(), seeds.end());
            std::unordered_set<StinkyInstruction*> visited;
            std::vector<StinkyInstruction*> result;
            while (!pending.empty()) {
                StinkyInstruction* descendant = pending.back();
                pending.pop_back();
                if (!visited.insert(descendant).second) continue;
                if (isMatch(*descendant)) result.push_back(descendant);
                if (!regionInsts.contains(descendant)) continue;
                for (StinkyInstruction* user : descendant->getUsers()) pending.push_back(user);
            }
            return result;
        };

        auto pseudoTokens = [](const StinkyInstruction& inst) {
            std::unordered_set<uint32_t> tokens;
            for (const auto* regs : {&inst.getSrcRegs(), &inst.getDestRegs()}) {
                for (const StinkyRegister& reg : *regs)
                    if (isPseudoReg(reg)) tokens.insert(reg.reg.idx);
            }
            return tokens;
        };
        // Computed once per group (not once per after x before pair).
        // Register descendants miss the real shape: a tensor_load is the next
        // LDS producer, so it defines the token instead of using the barrier's
        // definition. Take the same-token tensor_loads that follow the after
        // group until the next barrier.
        for (auto& afterGroup : exclusiveAfterGroups) {
            afterGroup.descendantLoads = collectDescendants(
                afterGroup.barriers, [](StinkyInstruction& inst) { return isTensorLoad(inst); });
            std::unordered_set<uint32_t> tokens;
            std::unordered_set<StinkyInstruction*> groupBarriers(afterGroup.barriers.begin(),
                                                                 afterGroup.barriers.end());
            for (StinkyInstruction* barrier : afterGroup.barriers) {
                auto barrierTokens = pseudoTokens(*barrier);
                tokens.insert(barrierTokens.begin(), barrierTokens.end());
            }
            std::unordered_set<StinkyInstruction*> seen(afterGroup.descendantLoads.begin(),
                                                        afterGroup.descendantLoads.end());
            bool passedGroup = false;
            for (IRList::iterator it = regionStart; it != regionEnd; ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr) continue;
                if (groupBarriers.count(inst) != 0) {
                    passedGroup = true;
                    continue;
                }
                if (!passedGroup) continue;
                if (isBarrier(*inst)) break;
                if (!isTensorLoad(*inst)) continue;
                auto loadTokens = pseudoTokens(*inst);
                if (std::none_of(loadTokens.begin(), loadTokens.end(),
                                 [&](uint32_t token) { return tokens.count(token) != 0; }))
                    continue;
                if (seen.insert(inst).second) afterGroup.descendantLoads.push_back(inst);
            }
        }
        for (auto& beforeGroup : exclusiveBeforeGroups) {
            beforeGroup.descendantLoads = collectDescendants(
                beforeGroup.barriers, [](StinkyInstruction& inst) { return isDSRead(inst); });
        }

        // Performance placement only; dependencies stay valid either way.
        // Gap vs proportional reads pendingThreshold while the loop updates
        // it, so the intended spacing is for one exclusive after group and
        // one exclusive before group. With more groups, an earlier
        // proportional pair can raise the shared before threshold and change
        // a later pair's demandFits / afterAtGap. The schedule stays legal;
        // the overlap gap may just be tighter or looser than each pair's own
        // threshold would choose.
        // TODO: multiple after or before groups. Compute each pair from the
        // unmodified group threshold, then combine candidates after the loop.
        // When the issue demands plus the separation slack fit, pull after to
        // before minus that slack. Otherwise split the WMMA windows in
        // proportion to each side's demand. Overlap cannot fit the parent
        // drain, so after cannot move earlier than maxParentWmmaIdx + 1.
        // before moves later by whatever separation is left.
        // The two groups keep one window apart for the tensor load.
        const int separationSlack = 1;
        for (auto& afterGroup : exclusiveAfterGroups) {
            for (auto& beforeGroup : exclusiveBeforeGroups) {
                // separationSlack is a gap between the two thresholds, so the
                // claim windows themselves stay unchanged.
                // Extra gap so a tensor load is not issued next to the
                // before-side ds_loads. ModuleOptions::TensorLoadDsLoadGapCycles
                // cycles, rounded up to whole WMMA windows of this region's
                // matrix latency. 0 disables the extra gap.
                const int tensorLoadDsLoadGapCycles = this->tensorLoadDsLoadGapCycles();
                const int wmmaLatency = wmmaIssueConfig.latency > 0
                                            ? wmmaIssueConfig.latency
                                            : std::max(1, config_.wmmaLatencyFallbackCycles);
                const int tensorLoadDsLoadGapWmma =
                    (tensorLoadDsLoadGapCycles + wmmaLatency - 1) / wmmaLatency;
                // The after group ends where it promotes, so its own front-overlap push counts:
                // the estimator end alone hides a push that carries it past the before group.
                const int baseAfterEnd = std::max(afterGroup.baseThreshold, afterGroup.threshold);
                const int baseBeforeBegin = beforeGroup.baseThreshold;
                const int baseAfterBegin = std::max(0, baseAfterEnd - afterGroup.claimWindow);
                const int baseBeforeEnd = baseBeforeBegin + beforeGroup.claimWindow;
                const bool overlap = (baseAfterBegin < baseBeforeEnd) &&
                                     (baseBeforeBegin < baseAfterEnd + separationSlack);
                // Even when the two claimed windows do not overlap, an after
                // group whose threshold is earlier than the before group has
                // room for its tensor load. Keep that load in the gap instead
                // of allowing the later barrier to overtake it.
                const bool tensorLoadFitsBetween = afterGroup.threshold < beforeGroup.threshold;
                int proportionalSplit = -1;
                const char* placement = "none";
                if (overlap || tensorLoadFitsBetween) {
                    auto requireOrdering = [&](StinkyInstruction* predecessor,
                                               StinkyInstruction* successor) {
                        deps.requestedConstraints.emplace_back(predecessor, successor);
                    };

                    // barrierAfter -> tensor_load -> barrierBefore. The
                    // tensor_load is the next producer of the after token, so
                    // def-use does not put it after the barrier; request that
                    // edge explicitly.
                    for (StinkyInstruction* barrierAfter : afterGroup.barriers) {
                        for (StinkyInstruction* barrierBefore : beforeGroup.barriers)
                            requireOrdering(barrierAfter, barrierBefore);
                        for (StinkyInstruction* tensorLoad : afterGroup.descendantLoads)
                            requireOrdering(barrierAfter, tensorLoad);
                    }
                    for (StinkyInstruction* tensorLoad : afterGroup.descendantLoads) {
                        for (StinkyInstruction* barrierBefore : beforeGroup.barriers) {
                            requireOrdering(tensorLoad, barrierBefore);
                        }
                        for (StinkyInstruction* dsLoad : beforeGroup.descendantLoads) {
                            requireOrdering(tensorLoad, dsLoad);
                        }
                    }
                }
                if (overlap) {
                    // afterNeeded is issue-only (no drain); beforeNeeded is the
                    // before claim window.
                    const int afterNeeded = std::max(0, afterGroup.splitNeeded);
                    const int beforeNeeded = std::max(0, beforeGroup.splitNeeded);
                    const int totalNeeded = afterNeeded + beforeNeeded;
                    proportionalSplit = totalNeeded > 0
                                            ? static_cast<int>(static_cast<long long>(totalWmma) *
                                                               afterNeeded / totalNeeded)
                                            : totalWmma / 2;
                    const int afterTarget = std::clamp(proportionalSplit - 1, 0, totalWmma);
                    const int beforeTarget = std::clamp(proportionalSplit + 1, 0, totalWmma);

                    // Do not publish overlap yet: some policy constraints can be rejected
                    // later when merged into the register DAG. The scheduler validates
                    // every requested ordering against final instruction order first.
                    Layer2BarrierOverlapCandidate overlapCandidate{
                        afterGroup.barriers, beforeGroup.barriers, {}};
                    auto requireOverlapOrdering = [&](StinkyInstruction* predecessor,
                                                      StinkyInstruction* successor) {
                        overlapCandidate.requiredConstraints.emplace_back(predecessor, successor);
                    };

                    // The same hard orderings were requested above. Record
                    // their provenance only for overlap candidates, which are
                    // the only pairs eligible for barrier merging.
                    for (StinkyInstruction* barrierAfter : afterGroup.barriers) {
                        for (StinkyInstruction* barrierBefore : beforeGroup.barriers)
                            requireOverlapOrdering(barrierAfter, barrierBefore);
                        for (StinkyInstruction* tensorLoad : afterGroup.descendantLoads)
                            requireOverlapOrdering(barrierAfter, tensorLoad);
                    }
                    for (StinkyInstruction* tensorLoad : afterGroup.descendantLoads) {
                        for (StinkyInstruction* barrierBefore : beforeGroup.barriers)
                            requireOverlapOrdering(tensorLoad, barrierBefore);
                        for (StinkyInstruction* dsLoad : beforeGroup.descendantLoads)
                            requireOverlapOrdering(tensorLoad, dsLoad);
                    }
                    layer2BarrierOverlapCandidates_.push_back(std::move(overlapCandidate));

                    const bool demandFits =
                        totalNeeded + separationSlack < totalWmma &&
                        beforeGroup.pendingThreshold >= afterNeeded + separationSlack;
                    // Issue windows are a floor. A parent WMMA is the other floor:
                    // overlap does not leave room for the full drain in
                    // depThreshold, so after only has to stay one WMMA after
                    // maxParentWmmaIdx. No parent means that floor is absent.
                    const int issueFloor = std::clamp(afterGroup.splitNeeded, 0, totalWmma);
                    const int parentFloor =
                        afterGroup.maxParentWmmaIdx > 0
                            ? std::clamp(afterGroup.maxParentWmmaIdx + 1, 0, totalWmma)
                            : 0;
                    // The full drain does not fit once the after and before windows overlap.
                    // Keep that Layer 2 decision: the stage anchor may restore the last ds_load's
                    // issue floor, but must not reintroduce this drain afterward.
                    auto noteDrainDropped = [&]() {
                        for (StinkyInstruction* barrier : afterGroup.barriers)
                            barrierDrainDropped_.insert(barrier);
                    };
                    if (demandFits) {
                        // Room for both issue windows and the slack: pull after
                        // earlier by the slack plus the configured
                        // TensorLoadDsLoadGapCycles (default 64) worth of WMMA
                        // windows so tensor loads stay off the ds_loads.
                        placement = "gap";
                        const int separation = separationSlack + tensorLoadDsLoadGapWmma;
                        const int afterAtGap = std::clamp(beforeGroup.pendingThreshold - separation,
                                                          issueFloor, totalWmma);
                        const int pulledByIssueFloor =
                            std::max(issueFloor, std::min(afterGroup.pendingThreshold, afterAtGap));
                        const int pulledAfter = std::max(pulledByIssueFloor, parentFloor);
                        afterGroup.pendingThreshold = pulledAfter;
                        noteDrainDropped();
                        // after is already one WMMA after its parent, so it
                        // cannot open the rest of the gap. Push before later
                        // by that remainder.
                        if (pulledAfter > pulledByIssueFloor) {
                            const int beforeAtGap =
                                std::clamp(pulledAfter + separation, 0, totalWmma);
                            beforeGroup.pendingThreshold =
                                std::max(beforeGroup.pendingThreshold, beforeAtGap);
                        }
                    } else {
                        placement = "proportional";
                        afterGroup.sawProportionalPlacement = true;
                        beforeGroup.sawProportionalPlacement = true;
                        const int pulledAfter = std::max(
                            parentFloor, std::min(afterGroup.pendingThreshold, afterTarget));
                        afterGroup.pendingThreshold = pulledAfter;
                        noteDrainDropped();
                        // Keep the split's after/before spacing when the
                        // dependency stops after short of afterTarget.
                        const int splitSeparation = std::max(0, beforeTarget - afterTarget);
                        const int beforeGoal =
                            pulledAfter > afterTarget
                                ? std::clamp(pulledAfter + splitSeparation, 0, totalWmma)
                                : beforeTarget;
                        beforeGroup.pendingThreshold =
                            std::max(beforeGroup.pendingThreshold, beforeGoal);
                    }
                }

                PASS_DEBUG(std::cerr
                           << "[CDNA5 onInitRegion after-before exclusive overlap] "
                              "baseAfterThreshold="
                           << afterGroup.baseThreshold
                           << " baseBeforeThreshold=" << beforeGroup.baseThreshold
                           << " currentAfterThreshold=" << afterGroup.threshold
                           << " currentBeforeThreshold=" << beforeGroup.threshold << " afterWindow="
                           << afterGroup.claimWindow << " beforeWindow=" << beforeGroup.claimWindow
                           << " totalWmma=" << totalWmma << " afterGroupAnchor="
                           << afterGroup.anchor << " afterGroupSize=" << afterGroup.barriers.size()
                           << " beforeGroupAnchor=" << beforeGroup.anchor
                           << " beforeGroupSize=" << beforeGroup.barriers.size()
                           << " afterWmmaWindow=" << afterGroup.claimWindow
                           << " beforeWmmaWindow=" << beforeGroup.claimWindow
                           << " overlap=" << overlap << " baseAfterEnd=" << baseAfterEnd
                           << " baseBeforeBegin=" << baseBeforeBegin
                           << " maxParentWmmaIdx=" << afterGroup.maxParentWmmaIdx
                           << " proportionalSplit=" << proportionalSplit
                           << " separationSlack=" << separationSlack << " tensorLoadDsLoadGapWmma="
                           << tensorLoadDsLoadGapWmma << " placement=" << placement
                           << " pendingAfterThreshold=" << afterGroup.pendingThreshold
                           << " pendingBeforeThreshold=" << beforeGroup.pendingThreshold << "\n");
            }
        }

        for (auto& group : exclusiveAfterGroups) group.threshold = group.pendingThreshold;
        for (auto& group : exclusiveBeforeGroups) group.threshold = group.pendingThreshold;

        // Apply tensor-load WMMA spacing once per exclusive group (not once per
        // after×before pair), so thresholds do not compound with group count.
        // Thresholds are written back once below after this optional adjust.
        if (targetTensorLoadWmmaSpace > 0) {
            const int deltaAfter = targetTensorLoadWmmaSpace / 2;
            const int deltaBefore = (targetTensorLoadWmmaSpace + 1) / 2;
            for (auto& afterGroup : exclusiveAfterGroups) {
                afterGroup.threshold = std::clamp(afterGroup.threshold - deltaAfter, 0, totalWmma);
                PASS_DEBUG(std::cerr << "[CDNA5 onInitRegion tensorLoadWmmaSpace] afterGroupAnchor="
                                     << afterGroup.anchor << " threshold=" << afterGroup.threshold
                                     << " deltaAfter=" << deltaAfter
                                     << " targetTensorLoadWmmaSpace=" << targetTensorLoadWmmaSpace
                                     << "\n");
            }
            for (auto& beforeGroup : exclusiveBeforeGroups) {
                beforeGroup.threshold =
                    std::clamp(beforeGroup.threshold + deltaBefore, 0, totalWmma);
                PASS_DEBUG(std::cerr
                           << "[CDNA5 onInitRegion tensorLoadWmmaSpace] beforeGroupAnchor="
                           << beforeGroup.anchor << " threshold=" << beforeGroup.threshold
                           << " deltaBefore=" << deltaBefore
                           << " targetTensorLoadWmmaSpace=" << targetTensorLoadWmmaSpace << "\n");
            }
        }

        for (const auto& group : exclusiveAfterGroups) setGroupThreshold(group, group.threshold);
        for (const auto& group : exclusiveBeforeGroups) setGroupThreshold(group, group.threshold);

        // Final pair normalization: first put each barrier_signal/barrier_wait
        // pair on one threshold. The 2 WMMA windows reserved for each pair are
        // applied once after both groupings.
        auto normalizeBarrierPairs = [&](bool useSrcTokens) {
            auto barrierGroups =
                groupBarrierTokens(collectBarrierTokens(regionStart, regionEnd, useSrcTokens));
            for (const auto& group : barrierGroups) {
                if (group.barriers.size() < 2) continue;
                int sum = 0;
                int count = 0;
                for (StinkyInstruction* barrier : group.barriers) {
                    auto it = barrierWmmaThresholds_.find(barrier);
                    if (it == barrierWmmaThresholds_.end()) continue;
                    sum += it->second;
                    count++;
                }
                if (count < 2) continue;
                const int mergedThreshold = sum / count;
                for (StinkyInstruction* barrier : group.barriers) {
                    auto it = barrierWmmaThresholds_.find(barrier);
                    if (it != barrierWmmaThresholds_.end()) it->second = mergedThreshold;
                }
                PASS_DEBUG(std::cerr << "[CDNA5 onInitRegion pair normalize] groupSize="
                                     << group.barriers.size() << " mergedThreshold="
                                     << mergedThreshold << " useSrcTokens=" << useSrcTokens
                                     << " sum=" << sum << " count=" << count << "\n");
            }
        };
        // Layer 3/3 (final pair normalize):
        // Run once with source-token grouping and once with destination-token
        // grouping, because different barrier forms expose their pseudo token on
        // different operand sides. Both passes only average a pair onto one
        // threshold. The half slack below runs once, so a pair found by both
        // groupings is not shifted twice.
        normalizeBarrierPairs(/*useSrcTokens=*/true);
        normalizeBarrierPairs(/*useSrcTokens=*/false);

        // Translate the whole dscnt-to-tensor barrier window. The after-group is
        // the dscnt-side fence and the before-group is its tensor-side end.
        // Moving both pair halves at both ends preserves their WMMA spacing.
        const int barrierDelayWmmas = dsReadBarrierDelayWmmas();
        if (barrierDelayWmmas > 0) {
            auto delayBarrierGroups = [&](const auto& groups, const char* side) {
                for (const auto& group : groups) {
                    int pairThreshold = -1;
                    bool hasSignal = false;
                    bool hasWait = false;
                    for (StinkyInstruction* barrier : group.barriers) {
                        auto it = barrierWmmaThresholds_.find(barrier);
                        if (it == barrierWmmaThresholds_.end()) continue;
                        if (isBarrierSignal(*barrier)) {
                            pairThreshold = it->second;
                            hasSignal = true;
                        }
                        if (isBarrierWait(*barrier)) hasWait = true;
                    }
                    if (pairThreshold < 0 || !hasSignal || !hasWait) continue;

                    const int delayedThreshold =
                        std::clamp(pairThreshold + barrierDelayWmmas, 0, totalWmma);
                    for (StinkyInstruction* barrier : group.barriers) {
                        if (!isBarrierSignal(*barrier) && !isBarrierWait(*barrier)) continue;
                        auto it = barrierWmmaThresholds_.find(barrier);
                        if (it != barrierWmmaThresholds_.end()) it->second = delayedThreshold;
                    }
                    PASS_DEBUG(std::cerr
                               << "[CDNA5 onInitRegion dsReadBarrierDelayWmmas] side=" << side
                               << " anchor=" << group.anchor << " pairThreshold=" << pairThreshold
                               << " delayedThreshold=" << delayedThreshold
                               << " requested=" << barrierDelayWmmas << "\n");
                }
            };
            delayBarrierGroups(exclusiveAfterGroups, "dscnt");
            delayBarrierGroups(exclusiveBeforeGroups, "tensor");
        }

        // Move only the dscnt-side pair later, taking the WMMAs from the window up to the next
        // tensor-side pair. One WMMA stays in that window so the tensor_load still follows it.
        // The tensorLoadWmmaSpace pull on the dscnt side is undone first: that pair cannot issue
        // before its ds_loads drain, so the pull only lowers the base the borrow counts from.
        auto pairThresholdOf = [&](const BarrierGroupThresholdSummary& group) {
            for (StinkyInstruction* barrier : group.barriers) {
                if (!isBarrierSignal(*barrier)) continue;
                auto it = barrierWmmaThresholds_.find(barrier);
                if (it != barrierWmmaThresholds_.end()) return it->second;
            }
            return -1;
        };
        auto setPairThreshold = [&](const BarrierGroupThresholdSummary& group, int threshold) {
            for (StinkyInstruction* barrier : group.barriers) {
                if (!isBarrierSignal(*barrier) && !isBarrierWait(*barrier)) continue;
                auto it = barrierWmmaThresholds_.find(barrier);
                if (it != barrierWmmaThresholds_.end()) it->second = threshold;
            }
        };
        const int borrowWmmas = dsReadBarrierBorrowWmmas();
        if (borrowWmmas > 0) {
            const int spacePull = targetTensorLoadWmmaSpace > 0 ? targetTensorLoadWmmaSpace / 2 : 0;
            for (const auto& afterGroup : exclusiveAfterGroups) {
                const int pairThreshold = pairThresholdOf(afterGroup);
                if (pairThreshold < 0) continue;
                int nextTensorThreshold = INT_MAX;
                for (const auto& beforeGroup : exclusiveBeforeGroups) {
                    const int t = pairThresholdOf(beforeGroup);
                    if (t >= pairThreshold) nextTensorThreshold = std::min(nextTensorThreshold, t);
                }
                if (nextTensorThreshold == INT_MAX) continue;
                const int borrowedThreshold =
                    std::clamp(pairThreshold + spacePull + borrowWmmas, pairThreshold,
                               std::max(pairThreshold, nextTensorThreshold - 1));
                setPairThreshold(afterGroup, borrowedThreshold);
                for (StinkyInstruction* barrier : afterGroup.barriers)
                    if (borrowedThreshold > pairThreshold)
                        barrierBorrowWmmas_[barrier] = borrowedThreshold - pairThreshold;
                PASS_DEBUG(std::cerr << "[CDNA5 onInitRegion dsReadBarrierBorrowWmmas] anchor="
                                     << afterGroup.anchor << " pairThreshold=" << pairThreshold
                                     << " nextTensorThreshold=" << nextTensorThreshold
                                     << " spacePull=" << spacePull << " borrowedThreshold="
                                     << borrowedThreshold << " requested=" << borrowWmmas << "\n");
            }
        }

        // Move only the tensor-side pair earlier: the last WMMAs of the window from the preceding
        // dscnt-side pair go behind it. Runs after the borrow, so the window it shrinks is the one
        // the borrow left; one WMMA stays in it.
        const int pullWmmas = tensorBarrierPullWmmas();
        if (pullWmmas > 0) {
            for (const auto& beforeGroup : exclusiveBeforeGroups) {
                const int pairThreshold = pairThresholdOf(beforeGroup);
                if (pairThreshold < 0) continue;
                int prevDscntThreshold = -1;
                for (const auto& afterGroup : exclusiveAfterGroups) {
                    const int t = pairThresholdOf(afterGroup);
                    if (t >= 0 && t <= pairThreshold)
                        prevDscntThreshold = std::max(prevDscntThreshold, t);
                }
                if (prevDscntThreshold < 0) continue;
                const int pulledThreshold =
                    std::clamp(pairThreshold - pullWmmas,
                               std::min(pairThreshold, prevDscntThreshold + 1), pairThreshold);
                setPairThreshold(beforeGroup, pulledThreshold);
                if (pulledThreshold < pairThreshold)
                    for (StinkyInstruction* barrier : beforeGroup.barriers)
                        if (isBarrierSignal(*barrier) || isBarrierWait(*barrier))
                            barrierUnpulledThresholds_[barrier] = pairThreshold;
                PASS_DEBUG(std::cerr << "[CDNA5 onInitRegion tensorBarrierPullWmmas] anchor="
                                     << beforeGroup.anchor << " pairThreshold=" << pairThreshold
                                     << " prevDscntThreshold=" << prevDscntThreshold
                                     << " pulledThreshold=" << pulledThreshold
                                     << " requested=" << pullWmmas << "\n");
            }
        }

        // Keep the thresholds of the exclusive groups' barriers inside the region, except for a
        // pair Layer 2 packed proportionally. After: the wait half; before: the signal half.
        auto clampPairHalf = [&](const BarrierGroupThresholdSummary& group, bool waitHalf) {
            if (group.sawProportionalPlacement) return;
            for (StinkyInstruction* barrier : group.barriers) {
                if (!(waitHalf ? isBarrierWait(*barrier) : isBarrierSignal(*barrier))) continue;
                auto it = barrierWmmaThresholds_.find(barrier);
                if (it != barrierWmmaThresholds_.end())
                    it->second = std::clamp(it->second, 0, totalWmma);
            }
        };
        for (const auto& group : exclusiveAfterGroups) clampPairHalf(group, /*waitHalf=*/true);
        for (const auto& group : exclusiveBeforeGroups) clampPairHalf(group, /*waitHalf=*/false);

        // A before-only all-wave pair is a loop-carried RAW fence when its LDS token is consumed
        // by a later ds_load and that token reaches another later all-wave pair. This is the
        // A -> ds_load -> B token chain: A publishes a stage, the load consumes it, and B fences
        // the next use of the same slot. It identifies the pipeline head from token lifetime,
        // rather than assuming a CFG header or the first barrier in the region is the head.
        if (wmmaQueueOn()) {
            const int headThreshold = effectiveWmmaQueueDepth();
            const auto barrierGroups =
                groupBarrierTokens(collectBarrierTokens(regionStart, regionEnd, /*useSrc=*/true));
            std::unordered_map<StinkyInstruction*, unsigned> instOrder;
            unsigned order = 0;
            for (IRList::iterator it = regionStart; it != regionEnd; ++it) {
                if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr()))
                    instOrder.emplace(inst, order);
                ++order;
            }

            for (size_t groupIdx = 0; groupIdx < barrierGroups.size(); ++groupIdx) {
                const BarrierTokenGroup& group = barrierGroups[groupIdx];
                bool beforeOnlyPair = group.barriers.size() == 2;
                int shared = std::numeric_limits<int>::max();
                for (StinkyInstruction* barrier : group.barriers) {
                    if (!(isBarrierSignal(*barrier) || isBarrierWait(*barrier)) ||
                        !isSplitBarrierAllWave(*barrier)) {
                        beforeOnlyPair = false;
                        break;
                    }
                    auto it = barrierWmmaThresholds_.find(barrier);
                    if (it == barrierWmmaThresholds_.end() || !beforeThresholds.contains(barrier) ||
                        afterThresholds.contains(barrier)) {
                        beforeOnlyPair = false;
                        break;
                    }
                    shared = std::min(shared, it->second);
                }
                if (!beforeOnlyPair || shared <= headThreshold) continue;

                bool hasLoopCarriedTokenChain = false;
                const unsigned groupEnd = instOrder.at(group.barriers.back());
                for (IRList::iterator dsIt = std::next(group.lastIt); dsIt != regionEnd; ++dsIt) {
                    auto* ds = dyn_cast<StinkyInstruction>(dsIt.getNodePtr());
                    if (ds == nullptr || !isDSRead(*ds)) continue;

                    std::unordered_set<uint32_t> consumedTokens;
                    for (const StinkyRegister& src : ds->getSrcRegs())
                        if (isPseudoReg(src) && group.tokens.contains(src.reg.idx))
                            consumedTokens.insert(src.reg.idx);
                    if (consumedTokens.empty()) continue;

                    const unsigned dsOrder = instOrder.at(ds);
                    for (size_t laterIdx = groupIdx + 1;
                         laterIdx < barrierGroups.size() && !hasLoopCarriedTokenChain; ++laterIdx) {
                        const BarrierTokenGroup& later = barrierGroups[laterIdx];
                        if (instOrder.at(later.barriers.front()) <= dsOrder) continue;
                        bool laterAllWavePair = later.barriers.size() == 2;
                        for (StinkyInstruction* barrier : later.barriers)
                            laterAllWavePair &=
                                (isBarrierSignal(*barrier) || isBarrierWait(*barrier)) &&
                                isSplitBarrierAllWave(*barrier);
                        if (!laterAllWavePair) continue;
                        for (uint32_t token : consumedTokens)
                            hasLoopCarriedTokenChain |= later.tokens.contains(token);
                    }
                }
                if (!hasLoopCarriedTokenChain) continue;

                for (StinkyInstruction* barrier : group.barriers) {
                    barrierWmmaThresholds_[barrier] = headThreshold;
                    // The head threshold replaces the pulled one, so there is nothing to undo.
                    barrierUnpulledThresholds_.erase(barrier);
                }
                PASS_DEBUG(std::cerr << "[CDNA5 onInitRegion loop-carried barrier] threshold="
                                     << headThreshold << " was=" << shared
                                     << " groupSize=" << group.barriers.size()
                                     << " regionOrder=" << groupEnd << "\n");
            }
        }
    }

    // Install the single DS priority plan after the queue-fill gate. The requested constraints
    // are merged into the DAG after onInitRegion returns.
    auto lockDsReadOrder = [&]() {
        if (!getPassContext().getPassFeatureConfig().dagFeatures.lockDsReadOrder) return;
        auto dsReadPriorityOf = [&](StinkyInstruction* inst) -> unsigned {
            auto it = deps.dag.instToId.find(inst);
            if (it == deps.dag.instToId.end()) return std::numeric_limits<unsigned>::max();
            return deps.dag.nodes[it->second].dsReadPriority;
        };
        auto dagIdOf = [&](StinkyInstruction* inst) -> unsigned {
            auto it = deps.dag.instToId.find(inst);
            return it == deps.dag.instToId.end() ? std::numeric_limits<unsigned>::max()
                                                 : it->second;
        };
        auto tokenKeyOf = [](const StinkyInstruction& inst) {
            std::vector<uint32_t> tokens;
            for (const StinkyRegister& src : inst.getSrcRegs()) {
                if (isPseudoReg(src)) tokens.push_back(src.reg.idx);
            }
            std::sort(tokens.begin(), tokens.end());
            tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
            return tokens;
        };
        std::map<std::vector<uint32_t>, std::vector<StinkyInstruction*>> loadsByToken;
        for (IRList::iterator it = regionStart; it != regionEnd; ++it) {
            auto* instPtr = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (instPtr == nullptr || !isDSRead(*instPtr)) continue;
            std::vector<uint32_t> tokens = tokenKeyOf(*instPtr);
            if (tokens.empty()) continue;
            loadsByToken[std::move(tokens)].push_back(instPtr);
        }
        for (auto& entry : loadsByToken) {
            auto& loads = entry.second;
            std::stable_sort(loads.begin(), loads.end(),
                             [&](StinkyInstruction* a, StinkyInstruction* b) {
                                 const unsigned priA = dsReadPriorityOf(a);
                                 const unsigned priB = dsReadPriorityOf(b);
                                 if (priA != priB) return priA < priB;
                                 return dagIdOf(a) < dagIdOf(b);
                             });
            for (size_t i = 1; i < loads.size(); ++i) {
                deps.requestedConstraints.emplace_back(loads[i - 1], loads[i]);
                PASS_DEBUG(std::cerr
                           << "[CDNA5 onInitRegion ds priority] predecessor=" << loads[i - 1]
                           << " pri=" << dsReadPriorityOf(loads[i - 1]) << " successor=" << loads[i]
                           << " pri=" << dsReadPriorityOf(loads[i]) << "\n");
            }
        }
    };

    // Prefetch lead: hold the prefetches ahead of a tensor_load until they are within
    // prefetchLeadWmmas windows of it, staggered so the k-th of n lands at
    // lead - k * lead / n (20, 15, 10, 5 for 4). The load issues right after its barrier,
    // so the barrier's planned WMMA window stands in for the load's. A prefetch whose load
    // or barrier is not in this region is left free.
    prefetchEarliestWmma_.clear();
    barrierWaitWindows_.clear();
    for (const auto& [barrier, window] : barrierWmmaThresholds_)
        if (isBarrierWait(*barrier)) barrierWaitWindows_.emplace_back(window, barrier);
    std::sort(barrierWaitWindows_.begin(), barrierWaitWindows_.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    const int lead = blockPrefetchLead_;
    std::unordered_map<const StinkyInstruction*, int> loadPlannedWindow;
    if (!barrierWmmaThresholds_.empty()) {
        std::vector<StinkyInstruction*> order;
        for (IRList::iterator it = regionStart; it != regionEnd; ++it)
            if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr())) order.push_back(inst);
        // Group prefetches by the tensor_load that follows them, scanning backwards.
        int loadWindow = -1;  // -2: saw a tensor_load, waiting for its barrier
        std::map<int, std::vector<StinkyInstruction*>> byLoad;  // load window -> prefetches
        std::vector<StinkyInstruction*> pendingLoads;
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            StinkyInstruction* inst = *it;
            if (isTensorLoad(*inst)) {
                pendingLoads.push_back(inst);
                loadWindow = -2;
            } else if (loadWindow == -2) {
                auto th = barrierWmmaThresholds_.find(inst);
                if (th != barrierWmmaThresholds_.end()) {
                    loadWindow = th->second;
                    for (StinkyInstruction* tl : pendingLoads) loadPlannedWindow[tl] = loadWindow;
                    pendingLoads.clear();
                }
            }
            if (isGlobalPrefetch(*inst) && loadWindow >= 0) byLoad[loadWindow].push_back(inst);
        }
        // The windows every tensor_load of this region is planned at, newest first. A lead walks
        // its group back from its OWN load, which with one load per movement can carry it onto
        // another movement's -- two memory issues one window apart, down the same path. The
        // group is pushed clear of those, never later: the pin is a floor, so moving it earlier
        // only widens the window the load may issue in.
        std::vector<int> otherLoadWindows;
        for (const auto& [load, planned] : loadPlannedWindow) {
            (void)load;
            otherLoadWindows.push_back(planned);
        }
        std::sort(otherLoadWindows.begin(), otherLoadWindows.end(), std::greater<int>());
        const int wmmaLatency = wmmaIssueConfig.latency > 0
                                    ? static_cast<int>(wmmaIssueConfig.latency)
                                    : std::max(1, config_.wmmaLatencyFallbackCycles);
        // Same spacing the exclusive rule keeps between a tensor_load and the ds_loads behind it.
        const int loadGap = (tensorLoadDsLoadGapCycles() + wmmaLatency - 1) / wmmaLatency;
        const int spacing =
            getPassContext().getPassFeatureConfig().dagFeatures.prefetchLeadSpacingWmmas;
        for (auto& [window, prefetches] : byLoad) {
            std::reverse(prefetches.begin(), prefetches.end());  // back to original order
            const int n = static_cast<int>(prefetches.size());
            for (int k = 0; k < n; ++k) {
                // A single-stage loop, or a stage too short for a lead, puts the whole group in the
                // load's window. prefetchLeadSpacingWmmas > 0 replaces the lead / n stagger.
                const int offset = spacing > 0 ? k * spacing : k * lead / n;
                int earliest = singleStageLoop() || lead <= 0 ? std::max(0, window)
                                                              : std::max(0, window - lead + offset);
                for (int planned : otherLoadWindows)
                    if (planned != window && earliest > planned - loadGap &&
                        earliest < planned + loadGap)
                        earliest = std::max(0, planned - loadGap);
                prefetchEarliestWmma_[prefetches[k]] = earliest;
                PASS_DEBUG(std::cerr << "[CDNA5 prefetchLead] load window=" << window << " #" << k
                                     << " earliest=" << earliest << " loadGap=" << loadGap << "\n");
            }
        }
    }

    // Deadline per filler: the planned window of the nearest consumer it feeds, minus the
    // chain hops still to go. A ds_load is planned at its ordinal's even-spread window; it only
    // dates the fillers feeding it (the pacer, not this plan, decides when a ds_load issues).
    needWindow_.assign(deps.dag.nodes.size(), INT_MAX);
    std::vector<int> planned(deps.dag.nodes.size(), INT_MAX);
    int dsOrdinal = 0;
    for (unsigned id = 0; id < deps.dag.nodes.size(); ++id) {
        const StinkyInstruction* inst = deps.dag.nodes[id].inst;
        if (isGlobalPrefetch(*inst)) {
            auto it = prefetchEarliestWmma_.find(inst);
            planned[id] = it != prefetchEarliestWmma_.end() ? it->second : 0;
        } else if (isTensorLoad(*inst)) {
            auto it = loadPlannedWindow.find(inst);
            if (it != loadPlannedWindow.end()) planned[id] = it->second;
        } else if (isDSRead(*inst) && dsTotalThisRegion_ > 0) {
            planned[id] = dsOrdinal++ * wmmaTotalThisRegion_ / dsTotalThisRegion_;
        }
    }
    std::vector<int> wmmaPos;
    auto lockWmmaOrder = [&]() {
        StinkyInstruction* prevWmma = nullptr;
        for (unsigned n = 0; n < wmmaPos.size(); ++n) {
            if (wmmaPos[n] < 0) continue;
            auto* wmma = const_cast<StinkyInstruction*>(deps.dag.nodes[n].inst);
            if (prevWmma != nullptr) deps.requestedConstraints.emplace_back(prevWmma, wmma);
            prevWmma = wmma;
        }
    };
    auto planDsSpread = [&]() {
        dsSpread_.reset();
        dsOverflow_ = false;
        if (!dagFeatures.dsSpread) return;
        const int windowCycles = std::max(1, wmmaIssueConfig.latency);
        // The ds_loads in the order they issue: the scheduler chains them by dsReadPriority (the
        // hard constraints are merged into the DAG only after this runs), not by node id.
        std::vector<unsigned> dsOrder;
        for (unsigned id = 0; id < deps.dag.nodes.size(); ++id)
            if (isDSRead(*deps.dag.nodes[id].inst)) dsOrder.push_back(id);
        std::stable_sort(dsOrder.begin(), dsOrder.end(), [&](unsigned a, unsigned b) {
            return deps.dag.nodes[a].dsReadPriority < deps.dag.nodes[b].dsReadPriority;
        });
        // The stage of a ds_load: opened by the barrier whose data it reads (the latest cut it
        // depends on), closed by the barrier it feeds (the earliest cut it must be drained
        // before). Tensor_loads and workgroup barriers are the cuts, at the WMMA windows the
        // barrier logic already placed them; WMMA and ds dependencies are not.
        auto preds = deps.dag.graph;
        for (auto& edges : preds) edges.clear();
        for (unsigned n = 0; n < deps.dag.nodes.size(); ++n)
            for (unsigned succ : deps.dag.graph[n]) preds[succ].insert(n);
        auto borrowOf = [&](unsigned n) {
            if (!dagFeatures.dsBorrowAsDeadline) return 0;
            auto it = barrierBorrowWmmas_.find(deps.dag.nodes[n].inst);
            return it == barrierBorrowWmmas_.end() ? 0 : it->second;
        };
        auto cutWindow = [&](unsigned n) {
            auto th =
                barrierWmmaThresholds_.find(const_cast<StinkyInstruction*>(deps.dag.nodes[n].inst));
            return th == barrierWmmaThresholds_.end() ? -1 : th->second;
        };
        // The window a barrier opens its stage at. With dsPlanIgnoresTensorBarrierPull a
        // tensor-side barrier that tensorBarrierPullWmmas moved earlier opens it where it stood
        // before the pull, so the pulled WMMAs are not counted in the stage. The window it
        // closes a stage at (cutWindow) is its real, pulled one: its loads must be done by then.
        auto openWindow = [&](unsigned n) {
            if (dagFeatures.dsPlanIgnoresTensorBarrierPull) {
                auto it = barrierUnpulledThresholds_.find(deps.dag.nodes[n].inst);
                // A later raise (raiseStageAnchors) past the unpulled window still counts.
                if (it != barrierUnpulledThresholds_.end())
                    return std::max(it->second, cutWindow(n));
            }
            return cutWindow(n);
        };
        const auto& predsRef = preds;
        // A barrier more than kStageHops dependency hops away (through non-WMMA, non-ds nodes) is
        // not a stage edge of the load.
        constexpr int kStageHops = 3;
        // Where each node can first issue, in WMMA counts: after a WMMA it must wait for (write
        // after read) at its position + 1 + the queue depth, after any other node at that node's
        // position; a barrier not before its window. The graph fixes it, the pacer cannot move it.
        wmmaPos.assign(deps.dag.nodes.size(), -1);
        {
            int pos = 0;
            for (unsigned n = 0; n < deps.dag.nodes.size(); ++n)
                if (isMatrixInstruction(*deps.dag.nodes[n].inst)) wmmaPos[n] = pos++;
        }
        // Keep the WMMAs in program order. The plan above counts positions in that order, and the
        // ready queue is first come first serve, so in a rare case it could issue them in
        // another one. A DAG-only edge between consecutive WMMAs, the way the ds read order is
        // locked, makes what is scheduled equal what was planned.
        const int queueDelay = effectiveWmmaQueueDepth() > 1 ? effectiveWmmaQueueDepth() : 0;
        const int batch = std::max(1, dagFeatures.dsBatchWmmas);
        const int cyclesPerLoad = effectiveDsCyclesPerLoad(dsTotalThisRegion_);
        // Signal and wait of one barrier share an LDS token. Two tokens at the same window are
        // two barriers; the anchor then leaves the threshold alone.
        auto ldsTokenOf = [](const StinkyInstruction& inst) -> uint32_t {
            for (const StinkyRegister& reg : inst.getSrcRegs())
                if (isPseudoReg(reg)) return reg.reg.idx;
            for (const StinkyRegister& reg : inst.getDestRegs())
                if (isPseudoReg(reg)) return reg.reg.idx;
            return UINT32_MAX;
        };
        struct StageCloser {
            std::vector<StinkyInstruction*> barriers;
            uint32_t token = UINT32_MAX;
        };
        std::vector<DsSpreadPacer::Load> loads;
        std::vector<StageCloser> closers;
        // earliestAt follows cutWindow, so a raised barrier changes the next stage's start.
        // Rebuild after each raise; the WMMA order edges above stay put.
        auto buildStageLoads = [&]() {
            std::vector<int> earliestAt(deps.dag.nodes.size(), 0);
            for (unsigned n = 0; n < deps.dag.nodes.size(); ++n) {
                int e = std::max(0, openWindow(n));
                for (unsigned pr : predsRef[n])
                    e = std::max(e,
                                 wmmaPos[pr] >= 0 ? wmmaPos[pr] + 1 + queueDelay : earliestAt[pr]);
                earliestAt[n] = e;
            }
            loads.clear();
            closers.clear();
            for (unsigned id : dsOrder) {
                int start = 0;
                int end = INT_MAX;
                int drain = 0;  // the drain of the barrier that sets `end`
                // WMMAs that barrier was borrowed later by; 0 unless dsBorrowAsDeadline.
                int endBorrow = 0;
                // The nearest cut that sets `start`: the barrier this load waits behind. noteOpen
                // moves the stage when that barrier issues. A farther cut replaces it only by being
                // strictly later; a tie keeps the nearer cut, then the smaller node id.
                unsigned opener = UINT_MAX;
                int openerHop = INT_MAX;
                std::vector<unsigned> closerNodes;
                for (const auto* edges : {&deps.dag.graph, &predsRef}) {
                    const bool forward = edges == &deps.dag.graph;
                    std::vector<unsigned> frontier{id};
                    for (int hop = 0; hop < kStageHops && !frontier.empty(); ++hop) {
                        std::vector<unsigned> next;
                        for (unsigned n : frontier) {
                            for (unsigned m : (*edges)[n]) {
                                const int w = cutWindow(m);
                                if (w >= 0) {
                                    if (!forward) {
                                        const int at = std::max(openWindow(m), earliestAt[m]);
                                        const bool first = opener == UINT_MAX;
                                        const bool later = at > start;
                                        const bool nearer = at == start && hop < openerHop;
                                        const bool smallerId =
                                            at == start && hop == openerHop && m < opener;
                                        if (first || later || nearer || smallerId) {
                                            start = at;
                                            opener = m;
                                            openerHop = hop;
                                        }
                                    } else if (w < end) {
                                        end = w;
                                        endBorrow = borrowOf(m);
                                        drain = barrierDrain(*deps.dag.nodes[m].inst);
                                        closerNodes.clear();
                                        closerNodes.push_back(m);
                                    } else if (w == end) {
                                        closerNodes.push_back(m);
                                    }
                                } else if (!isMatrixInstruction(*deps.dag.nodes[m].inst) &&
                                           !isDSRead(*deps.dag.nodes[m].inst)) {
                                    next.push_back(m);
                                }
                            }
                        }
                        frontier = std::move(next);
                    }
                }
                StageCloser closer;
                bool sawCloser = false;
                bool ambiguousCloser = false;
                for (unsigned m : closerNodes) {
                    auto* inst = const_cast<StinkyInstruction*>(deps.dag.nodes[m].inst);
                    const uint32_t token = ldsTokenOf(*inst);
                    if (!sawCloser) {
                        closer.token = token;
                        sawCloser = true;
                    } else if (token != closer.token) {
                        ambiguousCloser = true;
                    }
                    closer.barriers.push_back(inst);
                }
                if (!sawCloser || ambiguousCloser) {
                    closer.barriers.clear();
                    closer.token = UINT32_MAX;
                }
                // The stage opened by a tensor-side barrier keeps the default pacing, or has its
                // own batch width (dsTensorSideBatchWmmas).
                const bool defaultPacing =
                    (dagFeatures.dsTensorSideBarrierDefaultPacing ||
                     dagFeatures.dsTensorSideBatchWmmas > 0) &&
                    opener != UINT_MAX && tensorSideBarriers_.count(deps.dag.nodes[opener].inst) != 0;
                // A stage opened by a barrier that was pulled earlier waits for its unpulled
                // window, so the pulled WMMAs hold no ds_load of it.
                const bool holdToStart = dagFeatures.dsPlanIgnoresTensorBarrierPull &&
                                         opener != UINT_MAX &&
                                         barrierUnpulledThresholds_.count(
                                             deps.dag.nodes[opener].inst) != 0;
                loads.push_back({id, start, end, earliestAt[id], drain, opener, defaultPacing,
                                 endBorrow, holdToStart});
                closers.push_back(std::move(closer));
            }
        };
        // WMMA window when the credits already in flight leave room for the stage's last batch.
        // 0 when they expire before that batch, or when this region entered with an empty queue.
        auto creditFreeWindow = [&](int lastBatch) {
            if (lastBatch <= 0 || windowCycles <= 0) return 0;
            const int depth = dsReadQueueDepth();
            if (depth <= 0) return 0;
            auto residuals = dsReadInflight_.residuals();
            if (residuals.empty()) return 0;
            std::sort(residuals.begin(), residuals.end());
            const int keep = depth - lastBatch;
            if (keep < 0 || static_cast<int>(residuals.size()) <= keep) return 0;
            const int waitCycles = residuals[residuals.size() - static_cast<size_t>(keep) - 1];
            return (waitCycles + windowCycles - 1) / windowCycles;
        };
        // Raise each closing barrier so its drain still fits after the stage start, the
        // dependency chain (earliestAt, including WMMA queue delay), and the LDS issue rate.
        // Thresholds only move later, and never past the region's last WMMA.
        auto raiseStageAnchors = [&]() {
            struct Group {
                int start = 0;
                int drain = 0;
                int count = 0;
                int earliest = 0;
                std::vector<StinkyInstruction*> barriers;
                bool dropped = false;
            };
            struct Key {
                uint32_t token = 0;
                int start = 0;
                int end = 0;
                bool operator<(const Key& other) const {
                    return std::tie(token, start, end) <
                           std::tie(other.token, other.start, other.end);
                }
            };
            std::map<Key, Group> groups;
            for (size_t i = 0; i < loads.size(); ++i) {
                const StageCloser& closer = closers[i];
                if (closer.barriers.empty() || loads[i].end == INT_MAX) continue;
                Group& group = groups[{closer.token, loads[i].start, loads[i].end}];
                if (group.count == 0) {
                    group.start = loads[i].start;
                    group.drain = loads[i].drain;
                    group.barriers = closer.barriers;
                }
                ++group.count;
                group.earliest = std::max(group.earliest, loads[i].earliest);
                for (StinkyInstruction* barrier : closer.barriers)
                    if (barrierDrainDropped_.count(barrier) != 0) group.dropped = true;
            }
            bool raised = false;
            for (auto& entry : groups) {
                Group& group = entry.second;
                const int issueWindows =
                    cyclesPerLoad > 0
                        ? (group.count * cyclesPerLoad + windowCycles - 1) / windowCycles
                        : 0;
                const int lastBatch =
                    dsSpreadConsecutiveLoadCount(group.count, issueWindows, batch);
                const int predicted =
                    std::max(group.earliest,
                             std::max(group.start + issueWindows, creditFreeWindow(lastBatch)));
                const int drain = group.dropped ? 0 : std::max(0, group.drain);
                const int anchored = std::min(predicted + drain, wmmaTotalThisRegion_);
                for (StinkyInstruction* barrier : group.barriers) {
                    auto it = barrierWmmaThresholds_.find(barrier);
                    if (it == barrierWmmaThresholds_.end() || anchored <= it->second) continue;
                    PASS_DEBUG(std::cerr << "[CDNA5 stageAnchor] barrier=" << barrier
                                         << " predictedLastDs=" << predicted << " drain=" << drain
                                         << " from=" << it->second << " to=" << anchored << "\n");
                    it->second = anchored;
                    raised = true;
                }
            }
            return raised;
        };
        buildStageLoads();
        for (int pass = 0; pass < std::max(1, wmmaTotalThisRegion_); ++pass) {
            if (!raiseStageAnchors()) break;
            buildStageLoads();
        }
        // Do not let the pacer impose a stricter cap than the fastest load in
        // this region. The actual mixed b64/b128 limit is enforced exactly by
        // dsReadInflight_, where every entry carries its own lifetime.
        int fastestCreditLifetime = dsReadCreditLifetime();
        for (const DsSpreadPacer::Load& load : loads)
            fastestCreditLifetime =
                std::min(fastestCreditLifetime,
                         dsReadCreditLifetime(*deps.dag.nodes[load.nodeId].inst));
        // What one batch of `batchWmmas` WMMAs takes at the LDS return rate.
        auto maxPerBatchFor = [&](int batchWmmas) {
            return static_cast<int>(
                (static_cast<long long>(batchWmmas) * windowCycles *
                     std::max(1, dsReadQueueDepth()) +
                 fastestCreditLifetime - 1) /
                std::max(1, fastestCreditLifetime));
        };
        const int maxPerBatch = maxPerBatchFor(batch);
        // The stage a tensor-side barrier opens keeps the default batch, whatever DsBatchWmmas is,
        // unless dsTensorSideBatchWmmas gives it a batch width of its own.
        const int defaultBatch =
            dagFeatures.dsTensorSideBatchWmmas > 0
                ? dagFeatures.dsTensorSideBatchWmmas
                : std::max(1, PassFeatureConfig::DagFeatures{}.dsBatchWmmas);
        dsSpread_.plan(loads, wmmaTotalThisRegion_, batch, dagFeatures.dsCatchUpPace, maxPerBatch,
                       effectiveDsCyclesPerLoad(dsTotalThisRegion_), windowCycles, defaultBatch,
                       maxPerBatchFor(defaultBatch),
                       dagFeatures.dsSpreadProportional
                           ? DsSpreadPacer::Spacing::Proportional
                       : dagFeatures.dsSpreadMergeTailBatch ? DsSpreadPacer::Spacing::MergeTail
                                                            : DsSpreadPacer::Spacing::Equal);
        dsOverflow_ =
            !loads.empty() && static_cast<long long>(loads.size()) *
                                      dsIssueCost(*deps.dag.nodes[loads.front().nodeId].inst) >
                                  static_cast<long long>(wmmaTotalThisRegion_) * windowCycles;
        PASS_DEBUG(std::cerr << "[CDNA5 dsSpread] stages:\n" << dsSpread_.planSummary());
        for (const auto& r : dsSpread_.rateLimited())
            PASS_DEBUG(std::cerr << "[CDNA5 dsSpread] WARNING: "
                                 << DsSpreadPacer::rateLimitedMessage(
                                        r, effectiveDsCyclesPerLoad(dsTotalThisRegion_))
                                 << "\n");
        PASS_DEBUG(std::cerr << "[CDNA5 dsSpread] loads=" << loads.size()
                             << " wmmas=" << wmmaTotalThisRegion_ << " batch=" << batch
                             << " catchUp=" << dagFeatures.dsCatchUpPace << "\n");
    };
    planDsSpread();
    // The loop header owns the policy decision. Later barrier resets reuse it rather than
    // switching scheduling policy from one segment to the next.
    if (wmmaQueueFillPending_ && !loopQueueFillPolicy_.has_value())
        loopQueueFillPolicy_ = loopHeadQueueFillPolicyAllowsBurst();
    if (wmmaQueueFillPending_) wmmaQueueFillPending_ = *loopQueueFillPolicy_;
    lockDsReadOrder();
    lockWmmaOrder();

    auto isFillerInst = [](const StinkyInstruction& i) {
        return isVectorALU(i) || isTranscendental(i) || isScalarALU(i);
    };
    // WMMAs the scoreboard needs between a filler and the placed op it feeds for the op to need no
    // va_vdst; 0 when no count of WMMAs hides it.
    std::unordered_map<uint64_t, int> gapCache;
    auto gapWmmas = [&](unsigned id, unsigned succ) {
        if (!waitAlu_) return 0;
        auto [it, fresh] = gapCache.try_emplace((uint64_t(id) << 32) | succ, 0);
        if (fresh)
            it->second = std::max(
                0, waitAlu_->requiredGap(*deps.dag.nodes[id].inst, *deps.dag.nodes[succ].inst,
                                         WaitAluHideOp::Wmma, formWmma_));
        return it->second;
    };
    // Latest window per filler: the planned window of the nearest placed op it feeds, less `gap`
    // for that edge, less one per filler hop still to go.
    auto planNeed = [&](std::vector<int>& need, bool withGap) {
        need.assign(deps.dag.nodes.size(), INT_MAX);
        for (bool changed = true; changed;) {
            changed = false;
            for (unsigned id = deps.dag.nodes.size(); id-- > 0;) {
                if (!isFillerInst(*deps.dag.nodes[id].inst)) continue;
                int w = need[id];
                for (unsigned succ : deps.dag.graph[id]) {
                    const int via = planned[succ] != INT_MAX
                                        ? planned[succ] - (withGap ? gapWmmas(id, succ) : 0)
                                    : need[succ] != INT_MAX ? need[succ] - 1
                                                            : INT_MAX;
                    w = std::min(w, via);
                }
                if (w < need[id]) {
                    need[id] = w;
                    changed = true;
                }
            }
        }
    };
    planNeed(needWindow_, false);
    planNeed(needByWindow_, true);
}
}  // namespace
