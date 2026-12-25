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
#include "stinkytofu/transforms/asm/waitcnt/WaitDataflow.hpp"

#include <algorithm>
#include <iostream>
#include <optional>
#include <unordered_set>

#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"

#define DEBUG_TYPE "WaitDataflow"

namespace stinkytofu {
namespace waitcnt {

namespace {
// Hardware in-flight window: at most kMaxInFlight - 1 ops can be named by a
// wait immediate.
constexpr size_t kMaxInFlight = 64;
constexpr int kMaxWaitCount = static_cast<int>(kMaxInFlight) - 1;

int clampWaitCount(int w) {
    return std::min(w, kMaxWaitCount);
}
}  // namespace

// ---------------------------------------------------------------------------
// Per-counter policy
//
// Everything that is *specific to one hardware counter* lives in this table
// so the dataflow transfer (transferBlock) stays counter-agnostic. To add a
// counter, or to change WHEN a counter drains or in what order it completes,
// edit this table -- not the transfer loop.
// ---------------------------------------------------------------------------

/// Whether a counter retires its ops in issue order.
///
/// InOrder: a wait of N names a specific set of completed ops -- the queue
/// minus its N newest -- so a wait immediate can be derived from a queue
/// position.
///
/// OutOfOrder: a nonzero wait cannot be tied to any particular op, so the only
/// value with a usable meaning is 0 ("everything issued so far has landed").
enum class CounterOrder { InOrder, OutOfOrder };

struct CounterPolicy {
    bool (*isProducer)(const StinkyInstruction&);
    bool (*rawNeedsWait)(const StinkyInstruction&);
    CounterOrder order;
};

static const CounterPolicy& defaultCounterPolicy(CounterKind c) {
    // Indexed by CounterKind; row order MUST match the enum. Captureless
    // lambdas decay to plain function pointers, so this stays a constant
    // table with no per-call allocation.
    static const CounterPolicy kPolicies[CK_Count] = {
        // CK_DS: ds_read / ds_write / ds_atomic; every consumer drains.
        {[](const StinkyInstruction& i) { return isDSRead(i) || isDSWrite(i) || isDSAtomic(i); },
         [](const StinkyInstruction&) { return true; }, CounterOrder::InOrder},

        // CK_Load: LOADcnt only -- vector global/buffer loads plus returning
        // MUBUF/FLAT/GLOBAL atomics (their result completes on the same loadcnt
        // counter as an ordinary load -- see isReturningAtomic() in
        // StinkyAsmIR.hpp for why scalar-memory atomics are excluded); every
        // consumer drains.
        //
        // Vector STORES belong to STOREcnt (ISA "Memory Dependency Counters"),
        // not here: including them would shift later loads' queue positions --
        // see the pass doc for the two hazards that caused. Excluding them is
        // lossless (a store has no dest register and no CK_Load anti-dep scan
        // reads the queue), and STOREcnt is not modelled yet.
        {[](const StinkyInstruction& i) { return isBufferMemLoad(i) || isReturningAtomic(i); },
         [](const StinkyInstruction&) { return true; }, CounterOrder::InOrder},

        // CK_KM: SMRD scalar loads (s_load_*); every consumer drains.
        //
        // Two independent reasons a nonzero kmcnt cannot name a specific load:
        //   - kmcnt does not count instructions. Per the ISA spec it increments
        //     by 1 per single-DWORD fetch (or cache invalidate) and by 2 per
        //     fetch of two or more DWORDs, decrementing by the same amount on
        //     completion, so a queue index does not convert to an immediate.
        //   - Completion order is unspecified: scalar loads can return in any
        //     order, and one crossing two cache lines returns its halves at
        //     different times.
        // Only s_wait_kmcnt 0 has a well-defined meaning for a consumer.
        //
        // This pass is not the sole source of kmcnt waits: it is region-scoped,
        // so StinkyRemoveWaitCntPass keeps the incoming ones (see
        // RemoveWaitCntOptions::removeKmcnt).
        {[](const StinkyInstruction& i) { return isSMemLoad(i); },
         [](const StinkyInstruction&) { return true; }, CounterOrder::OutOfOrder},

        // CK_Tensor: tensor_load_to_lds and tensor_store_from_lds; every consumer drains.
        {[](const StinkyInstruction& i) { return isTensorOp(i); },
         [](const StinkyInstruction& i) { return true; }, CounterOrder::InOrder},

        // CK_Async: global_store_async_from_lds_*; drains via the LDS WAR
        // anti-dep scan (scanAsyncAntiDeps), not via SSA consumers.
        {[](const StinkyInstruction& i) { return isAsyncMemOp(i); },
         [](const StinkyInstruction&) { return true; }, CounterOrder::InOrder},
    };
    return kPolicies[c];
}

CounterKind classifyMemOp(const StinkyInstruction& inst) {
    for (int c = 0; c < CK_Count; ++c) {
        if (defaultCounterPolicy(static_cast<CounterKind>(c)).isProducer(inst)) {
            return static_cast<CounterKind>(c);
        }
    }
    return CK_Count;
}

// A new counter needs a WaitCountSpec field, an emitOneSpec() case, and a
// waitReconstruction() entry. This tripwire fires if one is added without a
// look at the other two.
static_assert(CK_Count == 5, "adding a CounterKind means revisiting waitReconstruction()");

WaitReconstruction waitReconstruction(const StinkyInstruction& inst) {
    switch (inst.getUnifiedOpcode()) {
        // One counter each, all emitted by emitOneSpec().
        case GFX::s_wait_dscnt:
        case GFX::s_wait_loadcnt:
        case GFX::s_wait_kmcnt:
        case GFX::s_wait_tensorcnt:
        case GFX::s_wait_asynccnt:
        // Both halves are tracked counters; emitOneSpec() rebuilds them as two
        // separate waits, and conversion re-packs on the way back in.
        case GFX::s_wait_loadcnt_dscnt:
            return WaitReconstruction::WaitCntInsertion;

        case GFX::s_wait_xcnt:
            return WaitReconstruction::HazardPass;

        // STOREcnt has no CounterKind, so nothing here can rebuild these. The
        // packed form loses only its MEM half, but half a wait is not a wait.
        // s_waitcnt can carry vscnt too; on gfx1250 legalizeWaitCnt splits it
        // during conversion, so one reaching this far is hand-written IR.
        case GFX::s_wait_storecnt:
        case GFX::s_wait_storecnt_dscnt:
        case GFX::s_waitcnt:
            return WaitReconstruction::None;

        // Fail safe: an unrecognised wait is preserved, never dropped.
        default:
            return WaitReconstruction::None;
    }
}

int waitToDrain(CounterKind c, int countFrom) {
    if (countFrom <= 0) return WaitCountSpec::kUnused;
    if (defaultCounterPolicy(c).order == CounterOrder::OutOfOrder) return 0;
    return clampWaitCount(countFrom - 1);
}

namespace {

bool completesOutOfOrder(CounterKind c) {
    return defaultCounterPolicy(c).order == CounterOrder::OutOfOrder;
}

bool isPhi(const StinkyInstruction& inst) {
    return inst.getUnifiedOpcode() == GFX::PHI;
}

bool isTensorAnchor(const StinkyInstruction& inst) {
    return isBarrier(inst) || isDSRead(inst) || isDSWrite(inst) || isDSAtomic(inst);
}

/// True when the GIR frame pipeline owns this function's LDS and tensor ordering.
///
/// The conservative fallbacks below read a missing `MemTokenData` as "cannot prove disjoint" and
/// drain to 0.  Under the frame contract the proof moved to the frame map, which grades the same
/// hazards across the rotation, so the token's absence proves nothing and the drain only discards
/// what the frame counter flow derived.
///
/// `girFrameWaits` is that second half and is not implied by the first: the backend imports the
/// contract on EnableGirFramePipeline alone, while emitting waits from it also needs
/// EnableGirFrameWaitCntInsertion. With the map imported but no waits derived from it, dropping
/// the fallback leaves the hazard guarded by nothing.
bool girOwnsOrdering(const StinkyInstruction& inst, bool girFrameWaits) {
    if (!girFrameWaits) return false;
    const BasicBlock* block = inst.getParent();
    const Function* function = block ? block->getParentFunc() : nullptr;
    return function != nullptr && hasGirFrameContract(*function);
}

/// A fence GirFencePlacementPass placed, found in the record it left. Placement names the WAIT
/// half; a split signal is the same fence, so it answers for its pair -- found by walking to the
/// next BARRIER, since the scheduler issues ordinary work between the two halves.
bool girPlacedFence(const StinkyInstruction& inst) {
    const BasicBlock* block = inst.getParent();
    const Function* function = block ? block->getParentFunc() : nullptr;
    if (!function) return false;
    const auto* placed = function->getStructMetaData<GirFenceCoverage>(kGirFenceCoverageKey);
    if (placed == nullptr) return false;
    if (placed->fences.count(&inst) != 0) return true;
    if (!isBarrierSignal(inst) || !isSplitBarrierAllWave(inst)) return false;
    bool after = false;
    for (const IRBase& node : *block) {
        const auto* other = dyn_cast<const StinkyInstruction>(&node);
        if (!other) continue;
        if (other == &inst) {
            after = true;
            continue;
        }
        if (!after || !isBarrier(*other)) continue;
        return isBarrierWait(*other) && isSplitBarrierAllWave(*other) &&
               placed->fences.count(other) != 0;
    }
    return false;
}

bool takesNoWait(const StinkyInstruction& inst, bool girFrameWaits) {
    return girOwnsOrdering(inst, girFrameWaits);
}

/// True when the frame counter flow will actually STATE the waits for the storage this
/// instruction names.  A tag alone is the frontend's intent, not a derivation: `GirActionData`
/// says the model names the storage, so the relaxations below need the same two halves
/// `girOwnsOrdering` does -- a contract for the model to be real, and the waits to be derived
/// from it.  A tag carried into a function with neither turns the generic drain off and puts
/// nothing in its place.
bool girStatesStorageWaits(const StinkyInstruction& inst, bool girFrameWaits) {
    if (!girFrameWaits || !girNamesStorage(inst)) return false;
    const BasicBlock* block = inst.getParent();
    const Function* function = block ? block->getParentFunc() : nullptr;
    return function != nullptr && hasGirFrameContract(*function);
}

bool hasUntaggedTensorAnchor(BasicBlock& bb, bool girFrameWaits) {
    for (IRBase& ir : bb) {
        auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr) continue;
        if (isTensorAnchor(*inst) && !takesNoWait(*inst, girFrameWaits) &&
            inst->getModifier<MemTokenData>() == nullptr)
            return true;
    }
    return false;
}

bool isLdsWriterAnchor(const StinkyInstruction& inst) {
    return isTensorLoad(inst) || isDSWrite(inst);
}

bool isOnSamePipeline(const StinkyInstruction& a, const StinkyInstruction& b) {
    return classifyMemOp(a) == CK_DS && classifyMemOp(b) == CK_DS;
}

bool hasTokenOverlap(const std::vector<int>& a, const std::vector<int>& b) {
    for (int t : a) {
        if (std::find(b.begin(), b.end(), t) != b.end()) return true;
    }
    return false;
}

/// SCC value that taking the edge `pred -> succ` implies, when `pred` ends in an
/// `s_cbranch_scc0/1` and exactly one of its two successors is the branch target.
std::optional<bool> edgeScc(const BasicBlock& pred, const BasicBlock& succ) {
    const IRBase* terminator = pred.getTerminator();
    const auto* branch = terminator ? dyn_cast<const StinkyInstruction>(terminator) : nullptr;
    if (branch == nullptr) return std::nullopt;
    const auto opcode = branch->getUnifiedOpcode();
    if (opcode != GFX::s_cbranch_scc0 && opcode != GFX::s_cbranch_scc1) return std::nullopt;
    const auto& succs = pred.getSuccessors();
    const std::string& target = getBranchTarget(*branch);
    if (succs.size() != 2 || (succs[0]->getLabel() == target) == (succs[1]->getLabel() == target))
        return std::nullopt;
    const bool taken = succ.getLabel() == target;
    return taken == (opcode == GFX::s_cbranch_scc1);
}

/// Advance every path's scalar branch facts over `inst`. A PHI changes no value
/// along any one path, so it is skipped by the callers.
void transferBranchFacts(DataflowState& state, const StinkyInstruction& inst) {
    for (auto& queues : state.queues)
        for (auto& q : queues) q.facts.transfer(inst);
}

// Sorted-unique union of the memory tokens of the tensor_load ops a tensorcnt wait
// of value `tensorCount` drains: a wait of W keeps the W newest ops of each per-pred
// queue in flight and drains the older prefix q.ops[0 .. size-W-1]. Since the emitted
// W is a min across predecessor queues, at a CFG merge this union is a conservative
// superset of what any single path drains. Drained ops without MemTokenData
// contribute nothing (no token to add).
std::vector<int> drainedTensorTokens(const DataflowState& state, int tensorCount) {
    std::vector<int> out;
    if (tensorCount < 0) return out;
    for (const auto& q : state.queues[CK_Tensor]) {
        const int qsize = static_cast<int>(q.ops.size());
        const int drainedEnd = qsize - tensorCount;  // ops [0, drainedEnd) are drained
        for (int idx = 0; idx < drainedEnd; ++idx) {
            StinkyInstruction* op = q.ops[idx];
            if (op == nullptr) continue;
            const auto* mt = op->getModifier<MemTokenData>();
            if (mt == nullptr) continue;
            out.insert(out.end(), mt->tokens.begin(), mt->tokens.end());
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// PerPredQueue / DataflowState
// ---------------------------------------------------------------------------

int PerPredQueue::countFrom(StinkyInstruction* op) const {
    if (saturatedOps.find(op) != saturatedOps.end()) return static_cast<int>(kMaxInFlight);
    auto it = std::find(ops.begin(), ops.end(), op);
    if (it == ops.end()) return 0;
    return static_cast<int>(std::distance(it, ops.end()));
}

void DataflowState::clear() {
    for (auto& v : queues) v.clear();
    phiSummaries.clear();
}

bool DataflowState::operator==(const DataflowState& other) const {
    for (int c = 0; c < CK_Count; ++c) {
        if (queues[c] != other.queues[c]) return false;
    }
    if (phiSummaries.size() != other.phiSummaries.size()) return false;
    for (const auto& kv : phiSummaries) {
        auto it = other.phiSummaries.find(kv.first);
        if (it == other.phiSummaries.end()) return false;
        if (!(kv.second == it->second)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// WaitDataflow
// ---------------------------------------------------------------------------

WaitDataflow::WaitDataflow(Function& /*func*/, const DominanceInfo& /*domInfo*/,
                           const std::vector<BasicBlock*>& rpo)
    : rpo(rpo) {
    const unsigned n = static_cast<unsigned>(rpo.size());
    // Wait-count immediates are capped to the hardware window
    // (kMaxInFlight - 1). Keep a floor above that window so loop-carried
    // capped waits have enough sweeps to propagate before the conservative
    // cap-hit fallback fires. The solver breaks early on convergence.
    const unsigned floor = static_cast<unsigned>(kMaxInFlight) + 8u;
    iterationCap = std::min<unsigned>(256u, std::max<unsigned>(floor, 2u * n));

    // Seed each counter's RAW-wait constraint with the built-in default
    // from the policy table; callers may override via setRawNeedsWait().
    for (int c = 0; c < CK_Count; ++c) {
        rawNeedsWait[c] = defaultCounterPolicy(static_cast<CounterKind>(c)).rawNeedsWait;
    }
}

void WaitDataflow::setRawNeedsWait(CounterKind c, RawWaitPredicate pred) {
    rawNeedsWait[c] = pred ? std::move(pred) : defaultCounterPolicy(c).rawNeedsWait;
}

DataflowState WaitDataflow::mergeFromPredecessors(BasicBlock& bb) const {
    return mergeFromPredecessors(bb, result.exitState);
}

DataflowState WaitDataflow::mergeFromPredecessors(
    BasicBlock& bb, const std::unordered_map<const BasicBlock*, DataflowState>& exitState) const {
    DataflowState entry;
    const auto& preds = bb.getPredecessors();

    // Seed one PerPredQueue per pred per counter from each pred's exit
    // queues, retagged so the optimizer can identify the direct pred for
    // tail drains. Self-preds (back-edges) are seeded too: at fixed point
    // the back-edge's exit is the loop body's true exit, which is what
    // the header should see.
    //
    // Also forward each pred's PhiSummary table -- PHI summaries live with
    // their defining block but must reach every downstream consumer. If
    // the same PHI is summarised differently on different paths (transient
    // during fixed-point iteration), keep the strictest (min) wait per
    // counter so the consumer stays safe.
    bool uncoveredPred[CK_Count] = {};
    for (BasicBlock* p : preds) {
        auto it = exitState.find(p);
        if (it == exitState.end()) continue;
        const auto& predState = it->second;
        const std::optional<bool> scc = edgeScc(*p, bb);
        for (int c = 0; c < CK_Count; ++c) {
            if (predState.queues[c].empty()) uncoveredPred[c] = true;
            for (const auto& predQ : predState.queues[c]) {
                PerPredQueue q;
                q.pred = p;
                q.ops = predQ.ops;
                q.saturatedOps = predQ.saturatedOps;
                q.facts = predQ.facts;
                // The paths behind this queue cannot take this edge: none of its
                // ops can be in flight here.
                if (scc && !q.facts.assumeScc(*scc)) continue;
                // Dedup identical (pred, ops) queues. A back-edge otherwise
                // re-copies the same per-pred queue on every fixed-point
                // iteration: the predecessor's exit already contains the
                // queues it inherited from this block last round, so the
                // queue COUNT grows by one each iteration and the state
                // never stabilises (hitting the iteration cap and forcing
                // the conservative s_wait_* 0 fallback). Identical queues
                // yield identical countFrom() results, so collapsing them
                // is loss-free and restores convergence.
                // Queues that differ only in their facts keep the facts common
                // to both, so facts never add queues.
                bool dup = false;
                for (auto& existing : entry.queues[c]) {
                    if (existing.sameOps(q)) {
                        existing.facts.merge(q.facts);
                        dup = true;
                        break;
                    }
                }
                if (!dup) entry.queues[c].push_back(std::move(q));
            }
        }
        for (const auto& kv : predState.phiSummaries) {
            auto [sit, inserted] = entry.phiSummaries.emplace(kv.first, kv.second);
            if (!inserted) {
                for (int c = 0; c < CK_Count; ++c) {
                    int a = sit->second.waits[c];
                    int b = kv.second.waits[c];
                    if (b < 0) continue;
                    if (a < 0 || b < a) sit->second.waits[c] = b;
                }
            }
        }
    }

    // A predecessor with no queue has paths no queue stands for. Later ops join
    // the other queues on those paths too, so their facts no longer hold.
    for (int c = 0; c < CK_Count; ++c)
        if (uncoveredPred[c])
            for (auto& q : entry.queues[c]) q.facts = {};

    // Build PhiSummary for each PHI by walking incoming sources against the
    // matching pred's exit state.
    for (IRBase& ir : bb) {
        auto* phi = dyn_cast<StinkyInstruction>(&ir);
        if (phi == nullptr) continue;
        if (!isPhi(*phi)) break;

        const auto& srcs = phi->getSources();
        PhiSummary summary;
        // Per counter, the PHI's strictest wait is the smallest (countFrom
        // - 1) across all constrained incoming paths. A consumer that
        // reads the PHI must drain on every path that carries a memop, so
        // the shallowest constrained path defines the bound.
        auto recordWait = [&](CounterKind c, int w) {
            if (w < 0) return;
            if (summary.waits[c] == WaitCountSpec::kUnused || w < summary.waits[c]) {
                summary.waits[c] = w;
            }
        };

        for (size_t j = 0; j < preds.size() && j < srcs.size(); ++j) {
            StinkyInstruction* src = srcs[j];
            if (src == nullptr) continue;
            auto pit = exitState.find(preds[j]);
            if (pit == exitState.end()) continue;
            const auto& predState = pit->second;

            if (isPhi(*src)) {
                auto sit = predState.phiSummaries.find(src);
                if (sit != predState.phiSummaries.end()) {
                    for (int c = 0; c < CK_Count; ++c) {
                        recordWait(static_cast<CounterKind>(c), sit->second.waits[c]);
                    }
                }
                continue;
            }

            CounterKind c = classifyMemOp(*src);
            if (c == CK_Count) continue;
            // Pred has one collapsed queue per counter.
            for (const auto& q : predState.queues[c]) {
                int n = q.countFrom(src);
                if (n > 0) {
                    recordWait(c, waitToDrain(c, n));
                    break;
                }
            }
        }
        entry.phiSummaries[phi] = summary;
    }

    return entry;
}

// Per-counter local bookkeeping during a block walk. Mirrors the redundancy
// elision logic from the old pass: if the previously emitted wait plus the
// number of new ops issued since is already tight enough, suppress the
// new emit.
namespace {
struct CounterEmitState {
    int lastEmittedWait = WaitCountSpec::kUnused;
    int opsSinceLastWait = 0;

    void recordNewOp() {
        ++opsSinceLastWait;
    }
    bool needsNewWait(int required) const {
        return lastEmittedWait == WaitCountSpec::kUnused ||
               lastEmittedWait + opsSinceLastWait > required;
    }
    void recordEmittedWait(int v) {
        lastEmittedWait = v;
        opsSinceLastWait = 0;
    }
};

// Trim every per-pred queue in a counter to keep at most `keep` tail ops.
void trimQueues(std::vector<PerPredQueue>& qs, int keep) {
    for (auto& q : qs) {
        q.saturatedOps.clear();
        if (keep <= 0) {
            q.ops.clear();
        } else if (static_cast<int>(q.ops.size()) > keep) {
            q.ops.erase(q.ops.begin(), q.ops.end() - keep);
        }
    }
}

// Wait value carried by `inst`'s SWaitCntData-family modifier for counter `c`,
// or kUnused. Only a fallback for IR that has no literal operand; see
// observedWaitDrains.
int modifierWaitValue(const StinkyInstruction& inst, CounterKind c) {
    if (c == CK_Tensor) {
        const auto* m = inst.getModifier<SWaitTensorCntData>();
        return m == nullptr ? WaitCountSpec::kUnused : m->tlcnt;
    }
    if (c == CK_Async) {
        const auto* m = inst.getModifier<SWaitAsyncCntData>();
        return m == nullptr ? WaitCountSpec::kUnused : m->asynccnt;
    }
    const auto* w = inst.getModifier<SWaitCntData>();
    if (w == nullptr) return WaitCountSpec::kUnused;
    switch (c) {
        case CK_DS:
            // The insertion pass stores the ds count in dlcnt; legalized input
            // may use dscnt instead (or both).
            if (w->dlcnt >= 0 && w->dscnt >= 0) return std::min(w->dlcnt, w->dscnt);
            return w->dlcnt >= 0 ? w->dlcnt : w->dscnt;
        case CK_Load:
            return w->vlcnt;
        case CK_KM:
            return w->kmcnt;
        default:
            return WaitCountSpec::kUnused;
    }
}

// Drains already proved by an s_wait_* present in the input stream. Returns true
// when `inst` IS a wait instruction, so the caller stops treating it as a
// consumer or producer, and fills counts[c] with the immediate for every counter
// it drains (kUnused elsewhere).
//
// The counter comes from the OPCODE and the value from the literal operand:
// SWaitCntData cannot be trusted to describe one instruction because
// legalizeWaitCnt() attaches the whole pre-split spec to the last member of a
// split group and none to the others. The modifier is consulted only as a
// fallback, and only for the opcode's own counter. Anything undecodable credits
// nothing, which can cost a redundant wait but can never drop a required one.
}  // namespace

bool observedWaitDrains(const StinkyInstruction& inst, int counts[CK_Count]) {
    for (int c = 0; c < CK_Count; ++c) counts[c] = WaitCountSpec::kUnused;
    if (!isWaitCnt(inst) && !inst.is(InstFlag::IF_WaitTensorCnt)) return false;

    int literal = WaitCountSpec::kUnused;
    bool hasLiteral = false;
    for (const StinkyRegister& s : inst.getSrcRegs()) {
        if (s.dataType != StinkyRegister::Type::LiteralInt) continue;
        literal = s.getLiteralInt();
        hasLiteral = true;
        break;
    }

    auto decodeInto = [&](CounterKind c) {
        counts[c] = hasLiteral ? literal : modifierWaitValue(inst, c);
    };

    switch (inst.getUnifiedOpcode()) {
        case GFX::s_wait_dscnt:
            decodeInto(CK_DS);
            break;
        case GFX::s_wait_loadcnt:
            decodeInto(CK_Load);
            break;
        case GFX::s_wait_kmcnt:
            decodeInto(CK_KM);
            break;
        case GFX::s_wait_tensorcnt:
            decodeInto(CK_Tensor);
            break;
        case GFX::s_wait_asynccnt:
            decodeInto(CK_Async);
            break;
        case GFX::s_wait_loadcnt_dscnt:
            if (hasLiteral) {
                counts[CK_Load] = unpackMemWaitCnt(literal);
                counts[CK_DS] = unpackDsWaitCnt(literal);
            }
            break;
        case GFX::s_wait_storecnt_dscnt:
            // The MEM half is storecnt here, which is not a tracked counter, so
            // only the ds half is creditable.
            if (hasLiteral) counts[CK_DS] = unpackDsWaitCnt(literal);
            break;
        default:
            // s_wait_storecnt, s_wait_xcnt and the legacy packed s_waitcnt drain
            // nothing we can attribute to a tracked counter.
            break;
    }
    return true;
}

// Apply a wait already present in the stream: it drains the queues exactly like
// one we plan, and seeds the elision state so we do not emit a duplicate.
static void creditObservedWait(DataflowState& state, CounterEmitState emit[CK_Count], CounterKind c,
                               int w) {
    if (w < 0) return;
    // On an out-of-order counter a nonzero immediate proves nothing about any
    // particular op (see waitToDrain), so only a full drain is creditable.
    if (w != 0 && completesOutOfOrder(c)) return;
    trimQueues(state.queues[c], w);
    emit[c].recordEmittedWait(w);
}

namespace {

// Credit every counter an existing wait drains. Returns true when `inst` IS a
// wait, meaning the caller must skip it as both consumer and producer. Shared by
// the two block walks (transferBlock and finalizePlan) so they cannot drift.
bool creditIfObservedWait(const StinkyInstruction& inst, DataflowState& state,
                          CounterEmitState emit[CK_Count]) {
    int observed[CK_Count];
    if (!observedWaitDrains(inst, observed)) return false;
    for (int c = 0; c < CK_Count; ++c) {
        creditObservedWait(state, emit, static_cast<CounterKind>(c), observed[c]);
    }
    return true;
}

// Append a local in-block memop to every per-pred queue. Local ops are in
// flight on every CFG path through this block, so they join every path's
// tail. If no per-pred queue exists yet, create a synthetic one
// (pred == nullptr) so the in-block prefix is still tracked. Keep a bounded
// tail for convergence; older producers are moved to saturatedOps so a later
// consumer still observes the maximum representable wait.
bool appendToAllPaths(std::vector<PerPredQueue>& qs, StinkyInstruction* op) {
    if (qs.empty()) qs.push_back(PerPredQueue{});
    bool saturated = false;
    for (auto& q : qs) {
        q.ops.push_back(op);
        while (q.ops.size() > kMaxInFlight) {
            q.saturatedOps.insert(q.ops.front());
            q.ops.pop_front();
            saturated = true;
        }
    }
    return saturated;
}

// Human-readable name for a counter, for diagnostics.
const char* counterName(CounterKind c) {
    switch (c) {
        case CK_DS:
            return "ds (dscnt)";
        case CK_Load:
            return "buffer (loadcnt)";
        case CK_KM:
            return "scalar (kmcnt)";
        case CK_Tensor:
            return "tensor (tlcnt)";
        case CK_Async:
            return "async (asynccnt)";
        default:
            return "?";
    }
}

int getCounterField(const WaitCountSpec& spec, CounterKind c) {
    switch (c) {
        case CK_DS:
            return spec.dsCount;
        case CK_Load:
            return spec.loadCount;
        case CK_KM:
            return spec.kmCount;
        case CK_Tensor:
            return spec.tensorCount;
        case CK_Async:
            return spec.asyncCount;
        default:
            return WaitCountSpec::kUnused;
    }
}

void setCounterField(WaitCountSpec& spec, CounterKind c, int w) {
    switch (c) {
        case CK_DS:
            spec.dsCount = w;
            break;
        case CK_Load:
            spec.loadCount = w;
            break;
        case CK_KM:
            spec.kmCount = w;
            break;
        case CK_Tensor:
            spec.tensorCount = w;
            break;
        case CK_Async:
            spec.asyncCount = w;
            break;
        default:
            break;
    }
}

// Trim only the per-pred queues tagged with `pred` on counter `c`.
void trimPredQueues(std::vector<PerPredQueue>& qs, BasicBlock* pred, int keep) {
    for (auto& q : qs) {
        if (q.pred != pred) continue;
        q.saturatedOps.clear();
        if (keep <= 0) {
            q.ops.clear();
        } else if (static_cast<int>(q.ops.size()) > keep) {
            q.ops.erase(q.ops.begin(), q.ops.end() - keep);
        }
    }
}

const WaitCountSpec* findTailDrainSpec(const WaitInsertionPlan& plan, BasicBlock* predBB) {
    for (const TailDrain& td : plan.tailDrains) {
        if (td.predBB == predBB && td.spec.isValid()) return &td.spec;
    }
    return nullptr;
}

DataflowState adjustedEntry(BasicBlock& bb, const WaitInsertionPlan& plan,
                            const DataflowState& rawEntry) {
    DataflowState state = rawEntry;
    for (BasicBlock* pred : bb.getPredecessors()) {
        const WaitCountSpec* td = findTailDrainSpec(plan, pred);
        if (td == nullptr) continue;
        for (int c = 0; c < CK_Count; ++c) {
            int w = getCounterField(*td, static_cast<CounterKind>(c));
            if (w == WaitCountSpec::kUnused) continue;
            trimPredQueues(state.queues[c], pred, w);
        }
    }
    return state;
}

void restoreTensorState(DataflowState& state, const DataflowState& frozen,
                        bool keepLiveTensorState) {
    // Untagged tensor anchors are fences: if this block has one, live tensor
    // queues from back-edges must reach it instead of being replaced by the
    // sweep-0 frozen snapshot.
    if (keepLiveTensorState) return;

    state.queues[CK_Tensor] = frozen.queues[CK_Tensor];
    for (auto& kv : state.phiSummaries) {
        auto it = frozen.phiSummaries.find(kv.first);
        kv.second.waits[CK_Tensor] = (it == frozen.phiSummaries.end())
                                         ? WaitCountSpec::kUnused
                                         : it->second.waits[CK_Tensor];
    }
}

WaitCountSpec mergePlanAndComputed(const WaitInsertionPlan& plan, StinkyInstruction* inst,
                                   const int computed[CK_Count], CounterEmitState emit[CK_Count]) {
    WaitCountSpec applySpec;
    auto pit = plan.anchorWaits.find(inst);
    const bool inPlan = pit != plan.anchorWaits.end();

    for (int ci = 0; ci < CK_Count; ++ci) {
        CounterKind c = static_cast<CounterKind>(ci);
        int planned = inPlan ? getCounterField(pit->second, c) : WaitCountSpec::kUnused;
        int comp = computed[ci];

        // The optimizer's planned wait is a FLOOR (we must emit at least
        // that strong a drain), but the freshly recomputed requirement may
        // be STRICTER (a smaller count drains deeper). Take the strictest
        // (smallest) of the two so a relaxed planned value can never mask a
        // tighter residual the consumer actually needs -- otherwise the
        // drain slips to a later instruction and the first consumer of a
        // freshly produced operand runs unguarded.
        int w = WaitCountSpec::kUnused;
        if (planned != WaitCountSpec::kUnused) w = planned;
        if (comp != WaitCountSpec::kUnused && (w == WaitCountSpec::kUnused || comp < w)) w = comp;

        if (w == WaitCountSpec::kUnused) continue;
        if (!emit[c].needsNewWait(w)) continue;

        setCounterField(applySpec, c, w);
        emit[c].recordEmittedWait(w);
    }
    return applySpec;
}

int phiCurrentQueueWait(StinkyInstruction* phi, CounterKind c, const DataflowState& state,
                        std::unordered_set<StinkyInstruction*>& seen);

// Compute per-counter required waits for `inst` against the live `state`.
void computeRequiredWaits(StinkyInstruction* inst, DataflowState& state,
                          const std::array<WaitDataflow::RawWaitPredicate, CK_Count>& rawNeedsWait,
                          bool girFrameWaits, int required[CK_Count]) {
    // Required wait per counter. -1 = no constraint yet.
    for (int c = 0; c < CK_Count; ++c) required[c] = WaitCountSpec::kUnused;

    // Tighten required[c] = min(required[c], w). The min across deps on
    // the same counter is what's safe: it drains the closest-to-tail
    // dep, which is the most permissive wait that still satisfies it.
    auto tightenRequired = [&](CounterKind c, int w) {
        if (w < 0) return;
        if (required[c] == WaitCountSpec::kUnused || w < required[c]) required[c] = w;
    };

    // A barrier may carry a fixed pipeline completion contract. In a loop
    // whose physical LDS banks rotate, entry producers can already be drained
    // while later trips still require this partial wait. Static token SSA and
    // the sweep-0 tensor snapshot cannot reconstruct that requirement alone.
    // Inferred dependencies below may strengthen the contract, never weaken it.
    if (isBarrier(*inst)) {
        if (const auto* tensorWait = inst->getModifier<SWaitTensorCntData>())
            tightenRequired(CK_Tensor, tensorWait->tlcnt);
    }

    // A GIR fence's only sources are the LDS tokens of the hazards it discharges, and the frame
    // counter flow grades those across the rotation. Their SSA producers include the newest
    // in-flight load of every slot the fence answers for, so following them drains to 0.
    const bool girGradesSources = girFrameWaits && isBarrier(*inst) && girPlacedFence(*inst);

    // For each src dep on counter `c` that appears in some per-pred
    // queue, contribute its (countFrom - 1) wait via tightenRequired.
    // The final required[c] is min over all (dep, pred) hits because
    // the emitted wait must drain on every constrained path.
    for (StinkyInstruction* src : inst->getSources()) {
        if (girGradesSources) break;
        if (src == nullptr) continue;

        if (isPhi(*src)) {
            for (int c = 0; c < CK_Count; ++c) {
                if (!rawNeedsWait[c](*inst)) continue;
                std::unordered_set<StinkyInstruction*> seen;
                int w = phiCurrentQueueWait(src, static_cast<CounterKind>(c), state, seen);
                tightenRequired(static_cast<CounterKind>(c), w);
            }
            continue;
        }

        CounterKind c = classifyMemOp(*src);
        if (c == CK_Count) continue;
        // No same-pipeline filter here: an SSA RAW edge (e.g. ds_store
        // consuming ds_load's vreg output) needs the wait even though
        // both live on the same hardware FIFO. Same-pipeline only
        // skips ANTI-deps; see scanDsAntiDeps below.

        // Per-counter emit constraint (e.g. tlcnt only drains at a
        // barrier). Overridable via WaitDataflow::setRawNeedsWait();
        // defaults come from defaultCounterPolicy().
        if (!rawNeedsWait[c](*inst)) continue;

        for (const auto& q : state.queues[c]) {
            int n = q.countFrom(src);
            if (n > 0) tightenRequired(c, waitToDrain(c, n));
        }
    }

    auto anyOpInFlight = [&](CounterKind c) {
        for (const auto& q : state.queues[c]) {
            if (!q.ops.empty()) return true;
        }
        return false;
    };

    // WAR-on-LDS / barrier ordering: the SSA def-use chain captures
    // RAW (consumer's src == producer) but NOT anti-dependencies. An
    // LDS writer must wait for prior LDS readers on the same token,
    // and a barrier must wait for any prior DS op on a matching
    // token. Scan per-pred DS queues for token overlap and treat each
    // hit as an extra DS dep that flows through tightenRequired.
    //
    // Same-pipeline pairs (ds_write writer vs ds_read reader) are
    // skipped: the DS FIFO orders them in hardware.
    //
    // Conservative fallbacks live below: if either side lacks
    // MemTokenData we cannot prove disjointness and force wait 0.
    auto scanDsAntiDeps = [&](const StinkyInstruction& anchor, const std::vector<int>& anchorTokens,
                              bool barrierMode) {
        for (const auto& q : state.queues[CK_DS]) {
            const int qsize = static_cast<int>(q.ops.size());
            for (int idx = 0; idx < qsize; ++idx) {
                StinkyInstruction* op = q.ops[idx];
                if (op == inst) continue;
                // Barrier guards every DS op on a matching token; LDS
                // writer guards only readers/atomics.
                if (!barrierMode && !isDSRead(*op) && !isDSAtomic(*op)) continue;
                if (isOnSamePipeline(anchor, *op)) continue;
                auto* opTokens = op->getModifier<MemTokenData>();
                bool overlap =
                    (opTokens == nullptr) || hasTokenOverlap(opTokens->tokens, anchorTokens);
                if (!overlap) continue;
                tightenRequired(CK_DS, waitToDrain(CK_DS, qsize - idx));
            }
        }
    };

    // A GIR-named anchor's LDS anti-dependences come from the frame counter flow, which grades
    // them across the rotation.  The token scan answers the same question from residual tokens and
    // only ever tightens, so leaving it on pins the anchor to the newest overlapping read -- a
    // drain to 0 -- however finely the frame model graded it.
    if (isLdsWriterAnchor(*inst) && !girStatesStorageWaits(*inst, girFrameWaits)) {
        const auto* tk = inst->getModifier<MemTokenData>();
        if (tk != nullptr) scanDsAntiDeps(*inst, tk->tokens, /*barrierMode=*/false);
    }
    // A GIR fence's tokens name hazards the frame counter flow already grades.
    if (isBarrier(*inst) && !girPlacedFence(*inst)) {
        const auto* tk = inst->getModifier<MemTokenData>();
        if (tk != nullptr) scanDsAntiDeps(*inst, tk->tokens, /*barrierMode=*/true);
    }

    // Tensor-side conservative scan: any tensor_load_to_lds in flight
    // that lacks MemTokenData cannot be proven disjoint from a tensor
    // anchor, so treat it as an extra dep. Tagged overlaps are already
    // covered by the SSA UD chain through LDS<token> pseudo-regs.
    if (isTensorAnchor(*inst) && inst->getModifier<MemTokenData>() != nullptr &&
        !girOwnsOrdering(*inst, girFrameWaits)) {
        for (const auto& q : state.queues[CK_Tensor]) {
            const int qsize = static_cast<int>(q.ops.size());
            for (int idx = 0; idx < qsize; ++idx) {
                StinkyInstruction* op = q.ops[idx];
                if (op == inst) continue;
                if (op->getModifier<MemTokenData>() == nullptr) {
                    tightenRequired(CK_Tensor, waitToDrain(CK_Tensor, qsize - idx));
                }
            }
        }
    }

    // WAR-on-LDS for the async counter, mirroring scanDsAntiDeps. asynccnt
    // tracks global_store_async_from_lds_*, an LDS reader with no register dest;
    // an LDS writer (tensor_load / ds_write) or barrier reusing a buffer it is
    // still reading must drain asynccnt first.
    auto scanAsyncAntiDeps = [&](const std::vector<int>& anchorTokens) {
        for (const auto& q : state.queues[CK_Async]) {
            const int qsize = static_cast<int>(q.ops.size());
            for (int idx = 0; idx < qsize; ++idx) {
                StinkyInstruction* op = q.ops[idx];
                if (op == inst) continue;
                auto* opTokens = op->getModifier<MemTokenData>();
                bool overlap =
                    (opTokens == nullptr) || hasTokenOverlap(opTokens->tokens, anchorTokens);
                if (!overlap) continue;
                tightenRequired(CK_Async, waitToDrain(CK_Async, qsize - idx));
            }
        }
    };

    if (isLdsWriterAnchor(*inst) || isBarrier(*inst)) {
        const auto* tk = inst->getModifier<MemTokenData>();
        if (tk != nullptr) scanAsyncAntiDeps(tk->tokens);
    }

    // WAR-on-LDS for the tensor counter, mirroring scanAsyncAntiDeps. tensorcnt tracks
    // tensor_store_from_lds, an LDS reader with no register dest, so the SSA UD chain cannot
    // order a later LDS write against it; an LDS writer (tensor_load / ds_write) or a barrier
    // reusing a buffer the store is still reading must drain tensorcnt first. tensor_load_to_lds
    // needs no equivalent here: it WRITES LDS, so its consumers are ordinary UD-chain readers.
    // idx indexes the whole queue, loads included -- tensor loads and stores share TENSORcnt and
    // complete in order within a wave, so skipping a load's slot would under-drain.
    auto scanTensorAntiDeps = [&](const std::vector<int>& anchorTokens) {
        for (const auto& q : state.queues[CK_Tensor]) {
            const int qsize = static_cast<int>(q.ops.size());
            for (int idx = 0; idx < qsize; ++idx) {
                StinkyInstruction* op = q.ops[idx];
                if (op == inst) continue;
                if (!isTensorStore(*op)) continue;
                auto* opTokens = op->getModifier<MemTokenData>();
                bool overlap =
                    (opTokens == nullptr) || hasTokenOverlap(opTokens->tokens, anchorTokens);
                if (!overlap) continue;
                tightenRequired(CK_Tensor, waitToDrain(CK_Tensor, qsize - idx));
            }
        }
    };

    if (isLdsWriterAnchor(*inst) || isBarrier(*inst)) {
        const auto* tk = inst->getModifier<MemTokenData>();
        if (tk != nullptr) scanTensorAntiDeps(tk->tokens);
    }

    // Conservative MemTokenData fallbacks. An untagged anchor or
    // untagged producer means we cannot prove disjointness, so we
    // force the matching counter to 0.
    if (isTensorAnchor(*inst) && !takesNoWait(*inst, girFrameWaits) &&
        inst->getModifier<MemTokenData>() == nullptr &&
        !girStatesStorageWaits(*inst, girFrameWaits) && anyOpInFlight(CK_Tensor)) {
        required[CK_Tensor] = 0;
    }
    // A barrier is exempt only when GIR PLACED it, which is what the token scan above already
    // asks. A contract does not make every barrier in the function a frame fence.
    const bool asyncAnchor = (isLdsWriterAnchor(*inst) && !takesNoWait(*inst, girFrameWaits)) ||
                             (isBarrier(*inst) && !girPlacedFence(*inst));
    if (asyncAnchor && inst->getModifier<MemTokenData>() == nullptr && anyOpInFlight(CK_Async)) {
        required[CK_Async] = 0;
    }
    if (isLdsWriterAnchor(*inst) && inst->getModifier<MemTokenData>() == nullptr &&
        !girStatesStorageWaits(*inst, girFrameWaits) && !girOwnsOrdering(*inst, girFrameWaits) &&
        anyOpInFlight(CK_DS) && !isDSWrite(*inst)) {
        required[CK_DS] = 0;
    }
    if (isBarrier(*inst) && !girPlacedFence(*inst) && anyOpInFlight(CK_DS)) {
        bool needs = inst->getModifier<MemTokenData>() == nullptr;
        if (!needs) {
            for (const auto& q : state.queues[CK_DS]) {
                for (StinkyInstruction* op : q.ops) {
                    if (op->getModifier<MemTokenData>() == nullptr) {
                        needs = true;
                        break;
                    }
                }
                if (needs) break;
            }
        }
        if (needs) required[CK_DS] = 0;
    }
}

// Tightest wait for counter `c` from a (possibly nested) PHI consumer source.
// Recurses through the PHI inputs to the leaf memops and scans the LIVE per-pred
// queues for each leaf via countFrom() (countFrom == 1 => tail => wait 0). We
// scan the live queue rather than the frozen PhiSummary depth so intervening
// ops are counted, keeping the pipeline full. A leaf that has already drained
// out of the queue contributes no wait. `seen` guards against PHI cycles.
int phiCurrentQueueWait(StinkyInstruction* phi, CounterKind c, const DataflowState& state,
                        std::unordered_set<StinkyInstruction*>& seen) {
    if (!seen.insert(phi).second) return WaitCountSpec::kUnused;
    int best = WaitCountSpec::kUnused;
    auto tighten = [&](int w) {
        if (w < 0) return;
        if (best == WaitCountSpec::kUnused || w < best) best = w;
    };
    for (StinkyInstruction* src : phi->getSources()) {
        if (src == nullptr) continue;
        if (isPhi(*src)) {
            tighten(phiCurrentQueueWait(src, c, state, seen));
            continue;
        }
        if (classifyMemOp(*src) != c) continue;
        for (const auto& q : state.queues[c]) {
            int n = q.countFrom(src);
            if (n > 0) tighten(waitToDrain(c, n));
        }
    }
    return best;
}

}  // namespace

void WaitDataflow::transferBlock(BasicBlock& bb, DataflowState& state) {
    auto& plan = emitPlan[&bb];
    plan.clear();

    CounterEmitState emit[CK_Count];

    for (IRBase& ir : bb) {
        auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr) continue;
        if (isPhi(*inst)) continue;  // PhiSummary already computed in merge
        transferBranchFacts(state, *inst);

        // A wait already in the stream drains for us; credit it instead of
        // planning a duplicate.
        if (creditIfObservedWait(*inst, state, emit)) continue;

        int required[CK_Count];
        computeRequiredWaits(inst, state, rawNeedsWait, girFrameWaitsEnabled, required);

        // Decide what to emit (apply redundancy elision) and trim per-pred
        // queues accordingly.
        WaitCountSpec spec;
        for (int c = 0; c < CK_Count; ++c) {
            if (required[c] == WaitCountSpec::kUnused) continue;
            if (!emit[c].needsNewWait(required[c])) continue;

            switch (c) {
                case CK_DS:
                    spec.dsCount = required[c];
                    break;
                case CK_Load:
                    spec.loadCount = required[c];
                    break;
                case CK_KM:
                    spec.kmCount = required[c];
                    break;
                case CK_Tensor:
                    spec.tensorCount = required[c];
                    break;
                case CK_Async:
                    spec.asyncCount = required[c];
                    break;
                default:
                    break;
            }
            emit[c].recordEmittedWait(required[c]);
            trimQueues(state.queues[c], required[c]);
        }
        if (spec.isValid()) plan.emplace_back(inst, spec);

        // Append self to its counter queue (after the wait, so the wait's
        // snapshot of the queue excludes its own consumer).
        CounterKind self = classifyMemOp(*inst);
        if (self != CK_Count) {
            if (appendToAllPaths(state.queues[self], inst)) {
                overflowSites.emplace(&bb, self);
            }
            emit[self].recordNewOp();
        }
    }

    // Intentionally do NOT collapse per-pred queues at exit: a single
    // union queue would lose per-pred position info and force downstream
    // consumers to compute strictly conservative (over-deep) waits. Each
    // successor's mergeFromPredecessors copies all queues across,
    // retagging them as via-this-pred. Wait values derived from these queues
    // are capped to the hardware maximum immediate (kMaxInFlight - 1).
}

void WaitDataflow::reportCounterOverflow() const {
    // One line per (block, counter) whose bounded queue saturated in the
    // converged transfer pass, emitted in deterministic RPO order.
    // Non-fatal: saturated producers are still tracked in saturatedOps and
    // report the maximum representable wait count.
    for (BasicBlock* bb : rpo) {
        for (int c = 0; c < CK_Count; ++c) {
            // An out-of-order counter never emits anything but a full drain, so
            // a saturated queue cannot cause an under-deep wait there.
            if (completesOutOfOrder(static_cast<CounterKind>(c))) continue;
            if (overflowSites.find({bb, static_cast<CounterKind>(c)}) == overflowSites.end())
                continue;
            std::cerr << "[WaitDataflow] warning: block '" << bb->getLabel() << "' saturated the "
                      << counterName(static_cast<CounterKind>(c))
                      << " queue (kMaxInFlight=" << kMaxInFlight
                      << "): older producer(s) are tracked at the maximum wait count "
                      << kMaxWaitCount << ". Confirm a deeper drain is not required here.\n";
        }
    }
}

bool WaitDataflow::solve() {
    capHit = false;
    result.entryState.clear();
    result.exitState.clear();
    emitPlan.clear();

    // Seed every block with empty state so lookups during iteration always
    // succeed (an empty state is the lattice bottom).
    for (BasicBlock* bb : rpo) {
        result.entryState[bb] = DataflowState();
        result.exitState[bb] = DataflowState();
    }

    for (unsigned iter = 0; iter < iterationCap; ++iter) {
        bool changed = false;
        // Cleared each sweep so that, at the fixed point, overflowSites holds
        // exactly the steady-state queue saturations.
        overflowSites.clear();
        for (BasicBlock* bb : rpo) {
            const bool keepLiveTensorState = hasUntaggedTensorAnchor(*bb, girFrameWaitsEnabled);
            DataflowState entry = mergeFromPredecessors(*bb);
            if (!loopCarriedTokenDepsEnabled && iter > 0) {
                restoreTensorState(entry, result.entryState[bb], keepLiveTensorState);
            }
            DataflowState working = entry;
            transferBlock(*bb, working);
            if (!loopCarriedTokenDepsEnabled && iter > 0) {
                restoreTensorState(working, result.exitState[bb], keepLiveTensorState);
            }

            PASS_DEBUG({
                for (int c = 0; c < CK_Count; ++c) {
                    if (working.queues[c].empty()) continue;
                    size_t tot = 0;
                    size_t maxLen = 0;
                    for (const auto& q : working.queues[c]) {
                        tot += q.ops.size();
                        maxLen = std::max(maxLen, q.ops.size());
                    }
                    std::cerr << "[WaitDataflow] iter=" << iter << " bb=" << bb << " counter=" << c
                              << " nQueues=" << working.queues[c].size() << " totOps=" << tot
                              << " maxLen=" << maxLen << "\n";
                }
            });

            if (!(result.exitState[bb] == working)) {
                result.exitState[bb] = std::move(working);
                changed = true;
            }
            result.entryState[bb] = std::move(entry);
        }
        if (!changed) {
            PASS_DEBUG(reportCounterOverflow());
            PASS_DEBUG(
                { std::cerr << "[WaitDataflow] solver converged in " << iter << " iterations\n"; });
            return true;
        }
    }

    capHit = true;
    std::cerr << "[WaitDataflow] iteration cap " << iterationCap
              << " hit; falling back to s_wait_* 0 at every anchor.\n";
    return false;
}

void WaitDataflow::finalizePlan(WaitInsertionPlan& plan) const {
    // The conservative solver trims queues with PRE-optimizer wait values.
    // A WaitPlanOptimizer (e.g. ShallowPredPromotion) may then RELAX an
    // anchor's wait -- which leaves additional same-counter ops in flight
    // past that anchor than the conservative drain did. Those extra ops
    // must reach the successors so a downstream consumer can re-derive the
    // wait it now needs.
    //
    // Replaying each block in isolation from the solver's entry state
    // cannot see this: the solver's residual was computed with the
    // (deeper) conservative waits, so a relaxed dominating anchor would
    // silently drop the wait a dominated consumer requires (e.g. a tensor
    // load whose only producer is a conditional pred, consumed by a loop
    // header barrier). Instead, re-run the forward dataflow to a fixed
    // point using the FINAL plan's waits to drive the per-counter trims,
    // so the post-optimizer residual propagates across the CFG.
    //
    // The optimizer's anchor waits are the floor we must still emit;
    // finalize only ADDS waits that the relaxed residual now requires and
    // DROPS waits made redundant. Snapshot them before we rebuild.
    const WaitInsertionPlan optimizerPlan = plan;

    std::unordered_map<const BasicBlock*, DataflowState> finalEntry;
    std::unordered_map<const BasicBlock*, DataflowState> finalExit;
    std::unordered_map<StinkyInstruction*, WaitCountSpec> newAnchors;

    bool converged = false;
    for (unsigned iter = 0; iter < iterationCap; ++iter) {
        bool changed = false;
        newAnchors.clear();

        for (BasicBlock* bb : rpo) {
            const bool keepLiveTensorState = hasUntaggedTensorAnchor(*bb, girFrameWaitsEnabled);
            // Entry = merge of recomputed predecessor exits (back-edges
            // start at bottom and tighten over iterations), then apply the
            // optimizer's predecessor tail drains.
            DataflowState state = mergeFromPredecessors(*bb, finalExit);
            state = adjustedEntry(*bb, optimizerPlan, state);
            if (!loopCarriedTokenDepsEnabled && iter > 0) {
                auto eit = finalEntry.find(bb);
                if (eit != finalEntry.end())
                    restoreTensorState(state, eit->second, keepLiveTensorState);
            }
            finalEntry[bb] = state;
            CounterEmitState emit[CK_Count];

            for (IRBase& ir : *bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&ir);
                if (inst == nullptr) continue;
                if (isPhi(*inst)) continue;
                transferBranchFacts(state, *inst);

                if (creditIfObservedWait(*inst, state, emit)) continue;

                int computed[CK_Count];
                computeRequiredWaits(inst, state, rawNeedsWait, girFrameWaitsEnabled, computed);

                // Emit the optimizer's planned wait where present (floor),
                // else the freshly recomputed requirement.
                WaitCountSpec applySpec = mergePlanAndComputed(optimizerPlan, inst, computed, emit);

                // Capture the drained tensor-token union from the LIVE (pre-trim)
                // queues, so the emitted s_wait_tensorcnt can carry it. This is the
                // final anchor set (finalizePlan overwrites plan.anchorWaits below),
                // and the queues here are exactly those the wait drains.
                if (applySpec.tensorCount != WaitCountSpec::kUnused) {
                    applySpec.tensorTokens = drainedTensorTokens(state, applySpec.tensorCount);
                    // The explicit contract also names loop-carried producers
                    // absent from the first-trip queue. Preserve their token
                    // provenance for downstream wave/cluster synchronization.
                    const auto* contract = inst->getModifier<SWaitTensorCntData>();
                    const auto* tokens = inst->getModifier<MemTokenData>();
                    if (isBarrier(*inst) && contract != nullptr && contract->tlcnt >= 0 &&
                        tokens != nullptr) {
                        auto& drained = applySpec.tensorTokens;
                        drained.insert(drained.end(), tokens->tokens.begin(), tokens->tokens.end());
                        std::sort(drained.begin(), drained.end());
                        drained.erase(std::unique(drained.begin(), drained.end()), drained.end());
                    }
                }

                for (int c = 0; c < CK_Count; ++c) {
                    int w = getCounterField(applySpec, static_cast<CounterKind>(c));
                    if (w == WaitCountSpec::kUnused) continue;
                    trimQueues(state.queues[c], w);
                }

                if (applySpec.isValid()) newAnchors[inst] = applySpec;

                CounterKind self = classifyMemOp(*inst);
                if (self != CK_Count) {
                    appendToAllPaths(state.queues[self], inst);
                    emit[self].recordNewOp();
                }
            }

            auto it = finalExit.find(bb);
            if (!loopCarriedTokenDepsEnabled && iter > 0 && it != finalExit.end()) {
                restoreTensorState(state, it->second, keepLiveTensorState);
            }
            if (it == finalExit.end() || !(it->second == state)) {
                finalExit[bb] = std::move(state);
                changed = true;
            }
        }

        if (!changed) {
            PASS_DEBUG({
                std::cerr << "[WaitDataflow] finalizePlan converged in " << iter << " iterations\n";
            });
            converged = true;
            break;
        }
    }
    if (!converged) {
        std::cerr << "[WaitDataflow] finalizePlan iteration cap " << iterationCap << " hit\n";
    }

    plan.anchorWaits = std::move(newAnchors);
}

WaitInsertionPlan WaitDataflow::materializePlan() const {
    WaitInsertionPlan plan;

    if (capHit) {
        for (const auto& kv : emitPlan) {
            for (const auto& entry : kv.second) {
                WaitCountSpec spec;
                if (entry.second.dsCount != WaitCountSpec::kUnused) spec.dsCount = 0;
                if (entry.second.loadCount != WaitCountSpec::kUnused) spec.loadCount = 0;
                if (entry.second.kmCount != WaitCountSpec::kUnused) spec.kmCount = 0;
                if (entry.second.tensorCount != WaitCountSpec::kUnused) spec.tensorCount = 0;
                if (entry.second.asyncCount != WaitCountSpec::kUnused) spec.asyncCount = 0;
                if (spec.isValid()) plan.anchorWaits[entry.first] = spec;
            }
        }
        return plan;
    }

    for (const auto& kv : emitPlan) {
        for (const auto& entry : kv.second) {
            plan.anchorWaits[entry.first] = entry.second;
        }
    }
    return plan;
}

}  // namespace waitcnt
}  // namespace stinkytofu
