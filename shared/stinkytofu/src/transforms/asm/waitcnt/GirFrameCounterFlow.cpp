/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/waitcnt/GirFrameCounterFlow.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstdlib>
#include <deque>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "stinkytofu/analysis/asm/ScalarBranchFacts.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/transforms/asm/waitcnt/WaitDataflow.hpp"

// `StinkyTofuDebugPass: "GirFrameWaits"` traces every hazard the counter flow accepted
// and the wait each anchor ended on.
#define DEBUG_TYPE "GirFrameWaits"

namespace stinkytofu::waitcnt {

namespace {

struct IssueKey {
    StinkyInstruction* inst = nullptr;
    GirFrame frame;

    bool operator==(const IssueKey&) const = default;
    bool operator<(const IssueKey& other) const {
        if (inst != other.inst) return std::less<StinkyInstruction*>{}(inst, other.inst);
        return frame < other.frame;
    }
};

struct StaticSite {
    StinkyInstruction* anchor = nullptr;
    CounterKind counter = CK_Count;

    bool operator==(const StaticSite&) const = default;
    bool operator<(const StaticSite& other) const {
        if (anchor != other.anchor) return std::less<StinkyInstruction*>{}(anchor, other.anchor);
        return counter < other.counter;
    }
};

struct TailSite {
    BasicBlock* block = nullptr;
    CounterKind counter = CK_Count;

    bool operator==(const TailSite&) const = default;
    bool operator<(const TailSite& other) const {
        if (block != other.block) return std::less<BasicBlock*>{}(block, other.block);
        return counter < other.counter;
    }
};

struct DynamicSite {
    StinkyInstruction* anchor = nullptr;
    GirFrame frame;
    CounterKind counter = CK_Count;

    bool operator<(const DynamicSite& other) const {
        if (anchor != other.anchor) return std::less<StinkyInstruction*>{}(anchor, other.anchor);
        if (!(frame == other.frame)) return frame < other.frame;
        return counter < other.counter;
    }
};

struct Potential {
    IssueKey producer;
    size_t producerIndex = 0;
    int anchorGap = 0;
    GirHazardKind kind = GirHazardKind::RAW;
    /// The (producer, anchor) nodes the fence coverage found the hazard between, or empty when the
    /// anchor is the consumer itself. A block without an action holds the frame of the action block
    /// before it, so paths the hazard is not on reach an anchor there in the same frame.
    std::vector<std::pair<GirFrameNode, GirFrameNode>> nodes;
};

struct RequirementSummary {
    int strictest = WaitCountSpec::kUnused;
    std::map<BasicBlock*, int, std::less<BasicBlock*>> byPred;
    // The same requirement expressed where a per-edge drain would actually SIT: at the tail of
    // the arm, not at the consumer. The two differ by whatever issues on the same counter between
    // them, which is why the arm's own number has to be carried rather than reconstructed.
    std::map<BasicBlock*, int, std::less<BasicBlock*>> tailByPred;
    std::set<BasicBlock*, std::less<BasicBlock*>> tailUnproven;
    std::set<IssueKey> producers;
    std::map<BasicBlock*, std::set<IssueKey>, std::less<BasicBlock*>> producersByPred;
    std::set<GirHazardKind> kinds;

    void record(BasicBlock* pred, int wait, int tailWait, const IssueKey& producer,
                GirHazardKind kind) {
        if (wait < 0) return;
        if (strictest == WaitCountSpec::kUnused || wait < strictest) strictest = wait;
        auto [it, inserted] = byPred.emplace(pred, wait);
        if (!inserted) it->second = std::min(it->second, wait);
        if (tailWait < 0) {
            tailUnproven.insert(pred);
        } else {
            auto [tail, fresh] = tailByPred.emplace(pred, tailWait);
            if (!fresh) tail->second = std::min(tail->second, tailWait);
        }
        producers.insert(producer);
        producersByPred[pred].insert(producer);
        kinds.insert(kind);
    }
};

using DecisionMap = std::map<StaticSite, int>;
using TailDecisionMap = std::map<TailSite, int>;
using TailProducerMap = std::map<TailSite, std::set<IssueKey>>;
using PotentialMap = std::map<DynamicSite, std::vector<Potential>>;
using RequirementMap = std::map<StaticSite, RequirementSummary>;

// Whatever the kind, the consumer waits until the producer is done with the buffer.
CounterKind counterFor(const GirFrameHazard& hazard) {
    return classifyMemOp(*hazard.producer);
}

/// Which hazard a fatal frame-graph check is about; without it the abort names a rule and no case.
std::string hazardText(const GirFrameHazard& hazard) {
    std::ostringstream out;
    out << (hazard.kind == GirHazardKind::RAW   ? "RAW"
            : hazard.kind == GirHazardKind::WAR ? "WAR"
                                                : "WAW")
        << " LDS" << hazard.storage << " gap=" << hazard.gap
        << " prod=" << hazard.producer->getParent()->getLabel() << "#" << hazard.producerIndex
        << "/act" << girExternalActionId(hazard.producerAction)
        << " cons=" << hazard.consumer->getParent()->getLabel() << "#" << hazard.consumerIndex
        << "/act" << girExternalActionId(hazard.consumerAction);
    return out.str();
}

size_t indexInBlock(StinkyInstruction& inst);

PotentialMap buildPotentials(Function& function, const GirFrameAnalysis::Result& frames,
                             const GirFrameHazardAnalysis::Result& hazards,
                             const std::function<bool(const BasicBlock&)>& covers,
                             const std::function<bool(const StinkyInstruction&)>& alsoFences,
                             const GirPlanFenceCoverage* coverage) {
    PotentialMap result;
    // Each potential's index in its site's list.
    std::map<std::tuple<StinkyInstruction*, GirFrame, CounterKind, StinkyInstruction*, GirFrame,
                        size_t, int, int>,
             size_t>
        seen;
    std::set<const BasicBlock*> modeled;
    for (BasicBlock& block : function) modeled.insert(&block);
    GirPlanFenceCoverage walked;
    if (!coverage) walked = buildGirPlanFenceCoverage(frames, hazards, alsoFences);
    const GirPlanFenceCoverage& plan = coverage ? *coverage : walked;
    for (size_t h = 0; h < hazards.hazards.size(); ++h) {
        const GirFrameHazard& hazard = hazards.hazards[h];
        // GIR models exactly the scheduling region, so an endpoint outside this function is not a
        // hazard of it -- it is a tag riding on a fork that the region never modeled.
        if (!modeled.count(hazard.producer->getParent()) ||
            !modeled.count(hazard.consumer->getParent()))
            continue;
        if (!covers(*hazard.consumer->getParent())) continue;
        // One wave's DS instructions complete in the order they issue, which the scheduler edge
        // fixes, so a second DS store waits for nothing.
        if (hazard.kind == GirHazardKind::WAW && !hazard.crossAgent &&
            classifyMemOp(*hazard.producer) == CK_DS && classifyMemOp(*hazard.consumer) == CK_DS)
            continue;
        CounterKind counter = counterFor(hazard);
        if (counter != CK_DS && counter != CK_Tensor) continue;
        const auto addPotential = [&](StinkyInstruction* anchor, const GirFrame& anchorFrame,
                                      int anchorGap, const GirHazardFenceOwner* owner = nullptr) {
            auto key =
                std::make_tuple(anchor, anchorFrame, counter, hazard.producer, hazard.producerFrame,
                                hazard.producerIndex, hazard.gap, anchorGap);
            std::vector<Potential>& list = result[{anchor, anchorFrame, counter}];
            auto [known, fresh] = seen.try_emplace(key, list.size());
            if (!fresh) {
                if (owner)
                    list[known->second].nodes.emplace_back(owner->producerNode, owner->anchorNode);
                return;
            }
            PASS_DEBUG(std::cerr << "[gir-haz] fn=" << function.getName()
                                 << " counter=" << (counter == CK_DS ? "ds" : "tensor")
                                 << " kind=" << static_cast<int>(hazard.kind)
                                 << " crossAgent=" << hazard.crossAgent << " gap=" << hazard.gap
                                 << " prod=" << hazard.producer->getParent()->getLabel() << "#"
                                 << hazard.producerIndex << "/act"
                                 << girExternalActionId(hazard.producerAction)
                                 << " cons=" << hazard.consumer->getParent()->getLabel() << "#"
                                 << hazard.consumerIndex << "/act"
                                 << girExternalActionId(hazard.consumerAction)
                                 << " anchor=" << anchor->getParent()->getLabel() << "#"
                                 << indexInBlock(*anchor) << " anchorGap=" << anchorGap << "\n");
            list.push_back({{hazard.producer, hazard.producerFrame},
                            hazard.producerIndex,
                            anchorGap,
                            hazard.kind,
                            {}});
            if (owner) list.back().nodes.emplace_back(owner->producerNode, owner->anchorNode);
        };

        if (!hazard.crossAgent) {
            addPotential(hazard.consumer, hazard.consumerFrame, hazard.gap);
            continue;
        }

        const GirHazardFenceCover& cover = plan.byHazard[h];
        if (!cover.hasHazardPath)
            STINKY_UNREACHABLE(
                ("Cross-agent GIR hazard has no exact frame-graph path -- " + hazardText(hazard))
                    .c_str());
        if (cover.hasUnfencedPath)
            STINKY_UNREACHABLE(
                ("Cross-agent GIR hazard has an unfenced exact frame-graph path -- " +
                 hazardText(hazard))
                    .c_str());
        for (const GirHazardFenceOwner& owner : cover.owners)
            addPotential(owner.anchor, owner.anchorNode.frame, owner.producerToAnchorGap, &owner);
    }
    return result;
}

/// Decode from the opcode and the literal, never from SWaitCntData alone: on gfx1250 `dlcnt` is
/// never set, so reading it credited nothing and a second wait was emitted in front of every
/// anchor.  `observedWaitDrains` is the one implementation of this rule.
int observedWait(const StinkyInstruction& inst, CounterKind counter) {
    int counts[CK_Count];
    if (!observedWaitDrains(inst, counts)) return WaitCountSpec::kUnused;
    return counts[counter];
}

int decisionFor(const DecisionMap& decisions, StinkyInstruction* anchor, CounterKind counter) {
    auto found = decisions.find({anchor, counter});
    if (found == decisions.end() || found->second == WaitCountSpec::kUnused) return -1;
    return found->second;
}

size_t indexInBlock(StinkyInstruction& inst) {
    size_t index = 0;
    for (IRBase& node : *inst.getParent()) {
        auto* candidate = dyn_cast<StinkyInstruction>(&node);
        if (!candidate) continue;
        if (candidate == &inst) break;
        ++index;
    }
    return index;
}

/// What a span walk concluded.  `count` is the issue count; `unaccounted` records that at least
/// one path ended without either reaching the anchor or retiring, so the walk did not cover the
/// whole frame graph and `count` may be missing a constraint.
struct SpanResult {
    int count = -1;
    bool unaccounted = false;
};

/// What one walk at one span saw: the fewest issues on a path that reached the anchor, whether
/// any path reached it, whether one ended unmodelled, whether branch facts ruled out an edge, and
/// what the paths that reached it counted by predecessor (`perPred`, `perPredTail` below).
struct SpanWalk {
    int best = -1;
    bool reached = false;
    bool unaccounted = false;
    bool pruned = false;
    std::map<BasicBlock*, int, std::less<BasicBlock*>> perPred;
    std::map<BasicBlock*, int, std::less<BasicBlock*>> perPredTail;
};

/// Everything `facts` proves, as one hash: two span-walk states that differ only here stay two,
/// since the one with fewer facts may take edges the other cannot.
size_t factsKey(const ScalarBranchFacts& facts) {
    size_t key = 0;
    const auto mix = [&key](size_t part) { key = key * 1099511628211ULL ^ part; };
    mix(facts.scc ? 1 + static_cast<size_t>(*facts.scc) : 0);
    mix(facts.predicate ? 1 : 0);
    if (facts.predicate) {
        mix(facts.predicate->reg);
        mix(facts.predicate->value);
        mix(facts.predicate->equal);
    }
    for (const auto& [compare, equal] : facts.comparisons) {
        mix(compare.first);
        mix(compare.second);
        mix(equal);
    }
    return key;
}

/// An instruction a span walk has to look at. The rest of a block only moves the position on.
struct SpanEvent {
    size_t index = 0;
    const StinkyInstruction* inst = nullptr;
    CounterKind issues = CK_Count;
    /// The issues a wait at `inst` leaves standing: one already in the IR, and the tighter of that
    /// and the planned one. `kUnused` when there is none.
    std::array<int, CK_Count> observed{};
    std::array<int, CK_Count> keep{};
    bool planned = false;  ///< A wait may be planned here.
    bool facts = false;    ///< It can change the branch facts of a path.
};

struct SpanBlock {
    std::vector<SpanEvent> events;
    /// The planned drain at the block's end, `kUnused` when there is none.
    std::array<int, CK_Count> tailKeep{};
    /// `edgeScc` of the edges walked so far.
    std::vector<std::pair<const BasicBlock*, std::optional<bool>>> sccByEdge;

    std::optional<bool> sccTo(const BasicBlock& block, const BasicBlock& successor) {
        for (const auto& [to, scc] : sccByEdge)
            if (to == &successor) return scc;
        return sccByEdge.emplace_back(&successor, edgeScc(block, successor)).second;
    }
};

/// What span walks read of each block, scanned once. A plan walks the same blocks thousands of
/// times and changes only its own decisions meanwhile, which `decide` sets; the IR has to stay as
/// it is for as long as this lives.
class SpanBlocks {
   public:
    SpanBlocks() = default;
    explicit SpanBlocks(const DecisionMap& sites) {
        for (const auto& [site, _] : sites) plannedAt.insert(site.anchor);
    }

    /// The steps from each node to \p anchor.
    const GirFrameDistances::Steps& stepsTo(const GirFrameAnalysis::Result& frames,
                                            const GirFrameNode& anchor) {
        if (!distances) distances.emplace(frames);
        auto [entry, fresh] = steps.try_emplace(anchor);
        if (fresh) entry->second = distances->to({anchor});
        return entry->second;
    }

    void decide(const DecisionMap& newDecisions, const TailDecisionMap& newTails) {
        decisions = &newDecisions;
        tails = &newTails;
        for (auto& [block, summary] : blocks) applyDecisions(block, summary);
    }

    SpanBlock& operator[](BasicBlock* block) {
        auto [slot, fresh] = blocks.try_emplace(block);
        if (fresh) {
            scan(*block, slot->second);
            applyDecisions(block, slot->second);
        }
        return slot->second;
    }

    /// Drop from \p facts what no path from the start of \p block can read. Two paths apart in
    /// such a fact alone go on alike, and a walk through a row of branches that rejoin, as the
    /// setup of the next tile's prefetch is, would double its states at each of them.
    void keepLive(const GirFrameAnalysis::Result& frames, ScalarBranchFacts& facts,
                  BasicBlock* block) {
        if (!factsLiveness) factsLiveness = computeFactsLiveness(frames);
        const FactsLiveness& live = factsLiveness->at(block);
        std::erase_if(facts.comparisons, [&](const auto& comparison) {
            const uint32_t reg = comparison.first.first;
            return reg < live.compared.size() && !live.compared[reg];
        });
        if (live.scc) return;
        facts.scc.reset();
        facts.predicate.reset();
    }

   private:
    /// What a path from a point on can still read of its branch facts: the SGPRs an equality
    /// compare tests before they are written, and whether a branch reads SCC before it is.
    struct FactsLiveness {
        std::bitset<256> compared;
        bool scc = false;
        bool operator==(const FactsLiveness&) const = default;
    };
    using FactsLivenessByBlock = std::unordered_map<const BasicBlock*, FactsLiveness>;

    /// Backward over the block's instructions, as `ScalarBranchFacts::transfer` reads and drops
    /// facts. A write it cannot place only keeps more alive.
    FactsLiveness liveBefore(BasicBlock& block, FactsLiveness live) {
        const IRBase* terminator = block.getTerminator();
        const auto* branch = terminator ? dyn_cast<const StinkyInstruction>(terminator) : nullptr;
        if (branch && (branch->getUnifiedOpcode() == GFX::s_cbranch_scc0 ||
                       branch->getUnifiedOpcode() == GFX::s_cbranch_scc1))
            live.scc = true;
        const std::vector<SpanEvent>& events = (*this)[&block].events;
        for (auto event = events.rbegin(); event != events.rend(); ++event) {
            if (!event->facts) continue;
            const StinkyInstruction& inst = *event->inst;
            const bool compares = inst.getUnifiedOpcode() == GFX::s_cmp_eq_u32 ||
                                  inst.getUnifiedOpcode() == GFX::s_cmp_lg_u32;
            if (compares || inst.is(InstFlag::IF_ImplicitWriteSCC)) live.scc = false;
            for (const StinkyRegister& dst : inst.getDestRegs()) {
                if (!dst.isRegister()) continue;
                if (dst.reg.type == RegType::SCC) live.scc = false;
                if (dst.reg.type != RegType::S || dst.reg.offset != 0 || dst.isVirtualReg())
                    continue;
                for (size_t reg = dst.reg.idx;
                     reg < std::min<size_t>(dst.reg.idx + dst.reg.num, live.compared.size()); ++reg)
                    live.compared.reset(reg);
            }
            if (!compares) continue;
            for (const StinkyRegister& src : inst.getSrcRegs())
                if (src.isRegister() && src.reg.type == RegType::S &&
                    src.reg.idx < live.compared.size())
                    live.compared.set(src.reg.idx);
        }
        return live;
    }

    FactsLivenessByBlock computeFactsLiveness(const GirFrameAnalysis::Result& frames) {
        std::unordered_map<BasicBlock*, std::unordered_set<BasicBlock*>> successors;
        for (const auto& [node, tos] : frames.edges) {
            successors.try_emplace(node.block);
            for (const GirFrameNode& to : tos) {
                successors[node.block].insert(to.block);
                successors.try_emplace(to.block);
            }
        }
        FactsLivenessByBlock live;
        for (const auto& [block, _] : successors) live.try_emplace(block);
        for (bool changed = true; changed;) {
            changed = false;
            for (const auto& [block, tos] : successors) {
                FactsLiveness out;
                for (BasicBlock* to : tos) {
                    out.compared |= live.at(to).compared;
                    out.scc |= live.at(to).scc;
                }
                FactsLiveness in = liveBefore(*block, out);
                if (in == live.at(block)) continue;
                live.at(block) = in;
                changed = true;
            }
        }
        return live;
    }

    void scan(BasicBlock& block, SpanBlock& summary) const {
        ++girPlannerWork().blockScans;
        size_t position = 0;
        for (IRBase& node : block) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (!inst) continue;
            SpanEvent event{position++, inst, classifyMemOp(*inst)};
            int counts[CK_Count];
            const bool waits = observedWaitDrains(*inst, counts);
            for (int counter = 0; counter < CK_Count; ++counter)
                event.observed[counter] = waits ? counts[counter] : WaitCountSpec::kUnused;
            event.keep = event.observed;
            event.planned = plannedAt.contains(inst);
            // A PHI changes no value along any one path.
            event.facts =
                inst->getUnifiedOpcode() != GFX::PHI && ScalarBranchFacts::canTransfer(*inst);
            if (event.issues != CK_Count || waits || event.planned || event.facts)
                summary.events.push_back(event);
        }
        summary.tailKeep.fill(WaitCountSpec::kUnused);
    }

    void applyDecisions(BasicBlock* block, SpanBlock& summary) const {
        if (!decisions) return;
        for (SpanEvent& event : summary.events) {
            if (!event.planned) continue;
            event.keep = event.observed;
            for (CounterKind counter : {CK_DS, CK_Tensor}) {
                const int planned =
                    decisionFor(*decisions, const_cast<StinkyInstruction*>(event.inst), counter);
                int& keep = event.keep[counter];
                if (planned >= 0 && (keep < 0 || planned < keep)) keep = planned;
            }
        }
        for (CounterKind counter : {CK_DS, CK_Tensor}) {
            auto tail = tails->find({block, counter});
            summary.tailKeep[counter] =
                tail == tails->end() ? WaitCountSpec::kUnused : tail->second;
        }
    }

    const DecisionMap* decisions = nullptr;
    const TailDecisionMap* tails = nullptr;
    std::unordered_set<const StinkyInstruction*> plannedAt;
    std::unordered_map<BasicBlock*, SpanBlock> blocks;
    std::optional<FactsLivenessByBlock> factsLiveness;
    std::optional<GirFrameDistances> distances;
    std::unordered_map<GirFrameNode, GirFrameDistances::Steps, GirFrameNodeHash> steps;
};

/// How many same-counter issues stand at or after `potential`'s producer when control reaches the
/// anchor: 1 is the producer alone, so `waitToDrain` retires it at `n - 1`.
///
/// Walked over the producer-to-ANCHOR span rather than read out of a per-node state. A
/// cross-agent anchor may precede its consumer: a loop-tail fence is in the producer trip while
/// the overwrite it guards is at the next trip's head. A state keyed by `(instruction, frame)`
/// also cannot hold an occurrence a full ring period back -- with ring 2 the read two trips ago
/// and this trip's read are the same key, and the newer one overwrites the older, so the lookup
/// answers 1 for a producer a full loop of issues has since buried. The walk crosses the exact
/// producer-to-fence distance and counts those issues.
///
/// `count` is -1 when no path reaches the anchor with the producer still outstanding.  That is a
/// discharge proof ONLY when every path got there by retiring; a path that instead ran out of span
/// or off the end of the frame graph was never modelled at all, and `unaccounted` says so.  The
/// two must not share a return value: treating "I could not model this" as "no constraint" is how
/// a missing wait becomes silent.
///
/// `perPred` collects the MINIMUM over the paths arriving via each predecessor, which is the
/// quantity a per-edge requirement is about.  Reporting instead the predecessor of the single
/// cheapest path makes the answer depend on which of several equal paths the walk happened to
/// reach first -- and that order follows heap addresses, so the same kernel compiled twice got
/// different waits.
///
/// `perPredTail` is the same minimum taken where the path LEFT its arm.  A per-edge drain sits at
/// the arm's tail, so that is the point its number has to be measured at; the count at the
/// consumer is a different quantity whenever anything issues on the same counter in between.
///
/// With `branchFacts`, each path carries the `ScalarBranchFacts` its own instructions prove, from
/// the producer on, and does not take an SCC edge they contradict.
///
/// With `toAnchor`, the steps from each node to the anchor, the walk leaves a path as soon as it
/// can no longer arrive in time. What it says of the paths that do is the same, but `unaccounted`
/// and `pruned` then miss the paths it left.
///
/// `reading` is told each block the walk looks at: its answer holds for as long as what is decided
/// in those blocks does.
SpanWalk walkSpanAt(const GirFrameAnalysis::Result& frames, SpanBlocks& blocks, CounterKind counter,
                    const GirFrameNode& producerNode, size_t producerIndex, int span,
                    bool branchFacts, const GirFrameNode& anchorNode, size_t anchorIndex,
                    const std::function<void(const BasicBlock*)>& reading,
                    const GirFrameDistances::Steps* toAnchor = nullptr) {
    ++girPlannerWork().walks;
    struct Step {
        GirFrameNode node;
        size_t index = 0;
        int steps = 0;
        int count = 0;
        BasicBlock* pred = nullptr;
        // `count` frozen at the end of `pred`, or -1 before this path has left an arm. Carried
        // rather than recomputed: the blocks between the arm and the anchor are exactly what a
        // reader standing at either end cannot see.
        int armCount = -1;
        // Discharged by a wait already standing in the IR. The hazard model measured its gap
        // without seeing that wait, so such a path must still be WALKED -- it just stops
        // contributing a count.
        bool spent = false;
        ScalarBranchFacts facts;

        bool operator==(const Step&) const = default;
    };

    int best = -1;
    bool reached = false;  // the traversal got to the anchor, discharged or not
    bool unaccounted = false;
    bool pruned = false;
    std::map<BasicBlock*, int, std::less<BasicBlock*>> perPred, perPredTail;
    std::deque<Step> work{{producerNode, producerIndex + 1, 0, 1, nullptr, -1, false, {}}};
    // The frame graph is a graph, so the same state is reachable many ways and an unmemoised walk
    // re-expands it exponentially.  Truncating that with a budget is what made the answer depend
    // on exploration order; deduplicating the state makes the walk finite AND complete, because a
    // state already enqueued can contribute nothing a second time. States compare whole: two that
    // merely hash alike are two, and dropping one could drop the path a wait is needed on.
    const auto stateHash = [](const Step& step) {
        size_t key = GirFrameNodeHash{}(step.node);
        for (const size_t part :
             {step.index, static_cast<size_t>(step.steps), static_cast<size_t>(step.count),
              static_cast<size_t>(step.armCount), static_cast<size_t>(step.spent),
              std::hash<BasicBlock*>{}(step.pred), factsKey(step.facts)})
            key = key * 1099511628211ULL ^ part;
        return key;
    };
    std::unordered_set<Step, decltype(stateHash)> visited(64, stateHash);
    visited.insert(work.front());

    while (!work.empty()) {
        Step step = std::move(work.front());
        work.pop_front();

        SpanBlock& block = blocks[step.node.block];
        if (reading) reading(step.node.block);
        // Match the chosen dynamic anchor occurrence exactly. The same static fence can occur
        // more than once within a ring period; accepting another occurrence would either bind
        // a RAW to an unrelated publication point or let a WAR overwrite before its drain.
        const bool atAnchor =
            step.steps == span && anchorIndex >= step.index && step.node == anchorNode;
        for (const SpanEvent& event : block.events) {
            if (event.index < step.index) continue;
            if (atAnchor && event.index >= anchorIndex) break;

            // A wait already standing here discharges the producer, so this path asks for nothing
            // more. It keeps SCANNING, though: the hazard model measured its gap without seeing
            // this wait, and the anchor it measured to is usually further down this very block.
            const int keep = event.keep[counter];
            if (keep >= 0 && step.count > keep) step.spent = true;

            if (!step.spent && event.issues == counter) ++step.count;
            // Without branch facts nothing reads them, and leaving them empty keeps them out of
            // the state key.
            if (branchFacts && event.facts) step.facts.transfer(*event.inst);
        }
        if (atAnchor) {
            reached = true;  // the model's own path, found
            if (!step.spent) {
                if (best < 0 || step.count < best) best = step.count;
                auto [entry, inserted] = perPred.emplace(step.pred, step.count);
                if (!inserted) entry->second = std::min(entry->second, step.count);
                // A path that never left an arm proves nothing about an arm's tail, and
                // recording it as 0 would plant a drain no path has to run.
                if (step.armCount >= 0) {
                    auto [tail, fresh] = perPredTail.emplace(step.pred, step.armCount);
                    if (!fresh) tail->second = std::min(tail->second, step.armCount);
                }
            }
            continue;  // this path is answered; do not walk past its own anchor
        }

        const int tailKeep = block.tailKeep[counter];
        if (tailKeep >= 0 && step.count > tailKeep) step.spent = true;

        auto successors = frames.edges.find(step.node);
        // Span is counted in GIR blocks, so an edge within one spends none of it.
        const auto costOf = [&](const GirFrameNode& successor) {
            return frames.insideOneGirBlock(step.node, successor) ? 0 : 1;
        };
        // Every state the graph holds owns an edge entry, so a successor WITHOUT one was dropped
        // for having no feasible exit. It is not a path: following it reads a state that does not
        // exist, and finding nothing there reads as running off the end of the model.
        const auto holds = [&](const GirFrameNode& successor) {
            return frames.edges.find(successor) != frames.edges.end();
        };
        // Ran out of span, or off the end of the frame graph, without ever reaching the anchor:
        // this path was not modelled, so it proves nothing about the producer being retired. A
        // path whose own facts rule out every edge left ends where the program would, and asks
        // for nothing.
        if (successors == frames.edges.end()) {
            unaccounted = true;
            continue;
        }
        bool held = false, feasible = false, extended = false;
        for (const GirFrameNode& successor : successors->second) {
            if (!holds(successor)) continue;
            if (toAnchor) {
                auto left = toAnchor->find(successor);
                if (left == toAnchor->end() || step.steps + costOf(successor) + left->second > span)
                    continue;
            }
            held = true;
            ScalarBranchFacts facts = step.facts;
            if (const std::optional<bool> scc =
                    branchFacts ? block.sccTo(*step.node.block, *successor.block) : std::nullopt;
                scc && !facts.assumeScc(*scc)) {
                pruned = true;
                continue;
            }
            feasible = true;
            const int advance = costOf(successor);
            if (step.steps + advance > span) continue;
            extended = true;
            // Which ARM this path took, recorded going forward, because that is the direction the
            // walk runs. The block one step back is not it: a branch's arms rejoin before the
            // anchor through blocks the model forwards over, so reading the anchor's predecessors
            // finds the block they share and nothing that tells them apart.
            //
            // Every edge where this path parts from another names a new arm, and the LAST one
            // wins: that is the last point the path is still alone, and a drain any earlier
            // retires copies the arm has not reached its consumer for yet. On a split descriptor
            // those are the other regions, so draining at the first guard would leave the short
            // trip running as if it had never split.
            //
            // Two kinds of parting, because a guard shows up as neither branch nor frame alone: a
            // node with several successors is one the frame keeps open, while a guard has already
            // refused the arm it decided against, leaving one successor whose FRAME has moved.
            // The anchor's own block is never an arm -- entering a loop body is a choice both arms
            // face, and taking it would name the block the wait is already in.
            // Only a branch that crosses a GIR block boundary, or a guard edge that changes the
            // frame, names a new arm. An unmodelled scaffold diamond staying inside one GIR block
            // with an unchanged frame (e.g. SRD init, OptNLL checks, or an optional L2 prefetch)
            // is not a modelled fork; treating it as a parting either overwrites a real guard arm
            // or invents bogus arms inside the scaffold and plants drains there.
            const bool parts = !(successor.frame == step.node.frame) ||  // one a guard decided
                               (successors->second.size() > 1 &&  // or a branch the frame keeps
                                !frames.insideOneGirBlock(step.node, successor));
            BasicBlock* arm =
                parts && successor.block != anchorNode.block ? successor.block : step.pred;
            // Leaving the arm is the one moment its tail count is in hand: the block just
            // scanned IS the arm, so `count` is what stands outstanding at the drain's seat.
            const int armCount = arm == step.node.block ? step.count : step.armCount;
            Step next{successor, 0, step.steps + advance, step.count, arm, armCount, step.spent};
            if (branchFacts) blocks.keepLive(frames, facts, successor.block);
            next.facts = std::move(facts);
            if (!visited.insert(next).second) continue;
            ++girPlannerWork().walkSteps;
            work.push_back(std::move(next));
        }
        // A path every edge of which its facts rule out asks for nothing; one that had an edge in
        // hand and could not spend it within the span was not modelled.
        if (!extended && (!held || feasible)) unaccounted = true;
    }
    return {best, reached, unaccounted, pruned, std::move(perPred), std::move(perPredTail)};
}

/// How far past the hazard's distance `walkSpan` looks for a path that can run, in GIR blocks.
/// Each is a block the nearest path skipped, such as a prologue's second fill; past the bound the
/// walk answers without branch facts, which is never weaker.
constexpr int kMaxFeasibleDetour = 4;

/// `walkSpanAt` the hazard's distance, ruling out the edges the paths' own branch facts
/// contradict. A PrefetchGlobalRead=2 prologue skips its second fill when the loop counter is 1
/// and then sends that same counter to the one-trip exit, so the path with only the first fill in
/// flight never reaches the loop; without the facts, the loop's reads would wait for the newest
/// fill on every trip.
///
/// The hazard analysis keeps only the NEAREST distance of a pair, and in that prologue it is the
/// skipping path's: the path that runs crosses one GIR block more. When the facts rule out every
/// path that reaches the anchor at the hazard's distance -- a walk without them reaches it -- look
/// for the nearest distance a path that can run reaches it at, which is the one the hazard analysis
/// would have measured without the ruled-out paths. A walk that misses the anchor even without
/// the facts disagrees with the hazard model, and its answer says so.
SpanResult walkSpan(const GirFrameAnalysis::Result& frames, SpanBlocks& blocks, CounterKind counter,
                    const GirFrameNode& producerNode, size_t producerIndex, int gap,
                    const GirFrameNode& anchorNode, size_t anchorIndex,
                    std::map<BasicBlock*, int, std::less<BasicBlock*>>* perPred,
                    std::map<BasicBlock*, int, std::less<BasicBlock*>>* perPredTail,
                    const std::function<void(const BasicBlock*)>& reading = {}) {
    const int span = std::max(0, gap);
    const GirFrameDistances::Steps& toAnchor = blocks.stepsTo(frames, anchorNode);
    const auto walk = [&](int at, bool branchFacts) {
        // Only a walk that finds no path to the anchor has to say what became of the others.
        SpanWalk arrivals = walkSpanAt(frames, blocks, counter, producerNode, producerIndex, at,
                                       branchFacts, anchorNode, anchorIndex, reading, &toAnchor);
        if (arrivals.reached) return arrivals;
        return walkSpanAt(frames, blocks, counter, producerNode, producerIndex, at, branchFacts,
                          anchorNode, anchorIndex, reading);
    };
    // The hazard model asserted a path at this distance. If the traversal reached the anchor at
    // all -- even on a path a standing wait had already discharged -- the model is reproduced.
    const auto answer = [&](SpanWalk walked) {
        if (perPred) *perPred = std::move(walked.perPred);
        if (perPredTail) *perPredTail = std::move(walked.perPredTail);
        return SpanResult{walked.best, walked.unaccounted && !walked.reached};
    };
    SpanWalk nearest = walk(span, true);
    if (nearest.reached || !nearest.pruned) return answer(std::move(nearest));
    SpanWalk unpruned = walk(span, false);
    if (!unpruned.reached) return answer(std::move(unpruned));
    for (int detour = 1; detour <= kMaxFeasibleDetour; ++detour) {
        SpanWalk longer = walk(span + detour, true);
        if (longer.reached) return answer(std::move(longer));
    }
    return answer(std::move(unpruned));
}

/// One span walk's answer, and the decision state it was asked under.
struct Walk {
    std::vector<std::pair<uint32_t, uint32_t>> read;  // (slot, what was decided there)
    SpanResult span;
    std::map<BasicBlock*, int, std::less<BasicBlock*>> perPred;
    std::map<BasicBlock*, int, std::less<BasicBlock*>> perPredTail;
};

}  // namespace

/// A "slot" is one block and counter. Its state is the id of the waits currently decided there, so
/// a trial that is taken back returns to an id already seen and its walks are good again.
struct GirFrameWaitCache::Impl {
    using SlotState = std::vector<std::pair<const StinkyInstruction*, int>>;
    using WalkKey =
        std::tuple<int, uint32_t, size_t, int, const StinkyInstruction*, uint32_t, size_t>;
    // Variants kept per walk: the accepted decisions and the few trials around them.
    static constexpr size_t kVariants = 4;

    bool prepared = false;
    std::vector<GirFrameNode> nodes;
    std::map<std::pair<const BasicBlock*, GirFrame>, std::vector<uint32_t>> byOccurrence;
    std::unordered_map<const BasicBlock*, uint32_t> blockIds;
    std::map<SlotState, uint32_t> stateIds{{SlotState{}, 0}};
    std::vector<uint32_t> current;
    std::vector<SlotState> pending;
    std::map<WalkKey, std::vector<Walk>> walks;

    void prepare(const GirFrameAnalysis::Result& frames) {
        if (prepared) return;
        prepared = true;
        std::unordered_set<GirFrameNode, GirFrameNodeHash> known;
        const auto remember = [&](const GirFrameNode& node) {
            if (!known.insert(node).second) return;
            byOccurrence[{node.block, node.frame}].push_back(static_cast<uint32_t>(nodes.size()));
            blockIds.try_emplace(node.block, static_cast<uint32_t>(blockIds.size()));
            nodes.push_back(node);
        };
        for (const auto& [node, successors] : frames.edges) {
            remember(node);
            for (const GirFrameNode& successor : successors) remember(successor);
        }
        current.assign(blockIds.size() * 2, 0);
        pending.resize(current.size());
    }

    const std::vector<uint32_t>& nodesAt(const BasicBlock* block, const GirFrame& frame) const {
        static const std::vector<uint32_t> none;
        auto found = byOccurrence.find({block, frame});
        return found == byOccurrence.end() ? none : found->second;
    }

    std::optional<uint32_t> slotOf(const BasicBlock* block, CounterKind counter) const {
        auto found = blockIds.find(block);
        if (found == blockIds.end()) return std::nullopt;
        return found->second * 2 + (counter == CK_DS ? 0 : 1);
    }

    void refresh(const DecisionMap& decisions, const TailDecisionMap& tailDecisions) {
        for (SlotState& state : pending) state.clear();
        for (const auto& [site, wait] : decisions) {
            if (wait == WaitCountSpec::kUnused) continue;
            if (auto slot = slotOf(site.anchor->getParent(), site.counter))
                pending[*slot].emplace_back(site.anchor, wait);
        }
        for (const auto& [site, wait] : tailDecisions)
            if (auto slot = slotOf(site.block, site.counter))
                pending[*slot].emplace_back(nullptr, wait);
        for (size_t slot = 0; slot < pending.size(); ++slot)
            current[slot] =
                pending[slot].empty()
                    ? 0
                    : stateIds.try_emplace(pending[slot], static_cast<uint32_t>(stateIds.size()))
                          .first->second;
    }

    /// `blocks` must hold the decisions `refresh` was given last.
    const Walk& walk(const GirFrameAnalysis::Result& frames, SpanBlocks& blocks,
                     CounterKind counter, uint32_t producerId, const Potential& potential,
                     StinkyInstruction* anchor, uint32_t anchorId, size_t anchorIndex) {
        std::vector<Walk>& variants =
            walks[WalkKey{static_cast<int>(counter), producerId, potential.producerIndex,
                          potential.anchorGap, anchor, anchorId, anchorIndex}];
        for (const Walk& known : variants)
            if (std::all_of(known.read.begin(), known.read.end(),
                            [&](const auto& slot) { return current[slot.first] == slot.second; }))
                return known;

        Walk result;
        std::vector<char> asked(current.size(), 0);
        const auto note = [&](const BasicBlock* block) {
            const auto slot = slotOf(block, counter);
            if (slot && !asked[*slot]) {
                asked[*slot] = 1;
                result.read.emplace_back(*slot, current[*slot]);
            }
        };
        result.span = walkSpan(frames, blocks, counter, nodes[producerId], potential.producerIndex,
                               potential.anchorGap, nodes[anchorId], anchorIndex, &result.perPred,
                               &result.perPredTail, note);

        if (variants.size() == kVariants) variants.erase(variants.begin());
        variants.push_back(std::move(result));
        return variants.back();
    }
};

GirFrameWaitCache::GirFrameWaitCache() : impl(new Impl) {}
GirFrameWaitCache::~GirFrameWaitCache() = default;

namespace {

RequirementMap simulate(const GirFrameAnalysis::Result& frames, SpanBlocks& blocks,
                        const PotentialMap& potentials, const DecisionMap& decisions,
                        const TailDecisionMap& tailDecisions, GirFrameWaitCache::Impl& cache) {
    ++girPlannerWork().simulations;
    blocks.decide(decisions, tailDecisions);
    RequirementMap requirements;
    cache.refresh(decisions, tailDecisions);

    for (const auto& [site, list] : potentials) {
        const size_t anchorIndex = indexInBlock(*site.anchor);
        for (uint32_t anchorId : cache.nodesAt(site.anchor->getParent(), site.frame)) {
            const GirFrameNode& anchorNode = cache.nodes[anchorId];
            for (const Potential& potential : list) {
                for (uint32_t producerId : cache.nodesAt(potential.producer.inst->getParent(),
                                                         potential.producer.frame)) {
                    const GirFrameNode& producerNode = cache.nodes[producerId];
                    const bool named =
                        potential.nodes.empty() ||
                        std::find(potential.nodes.begin(), potential.nodes.end(),
                                  std::pair{producerNode, anchorNode}) != potential.nodes.end();
                    // Nothing arrives from a producer node this far away, and a pair the coverage
                    // did not name owes no path.
                    if (!named) {
                        const auto& toAnchor = blocks.stepsTo(frames, anchorNode);
                        auto steps = toAnchor.find(producerNode);
                        if (steps == toAnchor.end() ||
                            steps->second > potential.anchorGap + kMaxFeasibleDetour)
                            continue;
                    }
                    const Walk& walk = cache.walk(frames, blocks, site.counter, producerId,
                                                  potential, site.anchor, anchorId, anchorIndex);
                    const SpanResult& span = walk.span;
                    // Only a walk that reached the anchor on NO path and ended some path by
                    // exhaustion is a modelling failure.  In a branching graph most paths simply
                    // lead elsewhere, so counting every one of those measures the graph, not a bug.
                    // The hazard analysis asserted this producer-consumer pair and measured its
                    // distance. Reproducing no path at all, while one ran out short, means the
                    // counter flow disagrees with the pair it was handed -- and it then records
                    // no requirement, so a wait that is needed can simply go missing. A pair of
                    // nodes the coverage did not name is no such pair.
                    if (named && span.count < 0 && span.unaccounted)
                        STINKY_UNREACHABLE(
                            ("GIR counter flow found no path for a hazard it was given: anchor=" +
                             site.anchor->getParent()->getLabel() + "#" +
                             std::to_string(anchorIndex) +
                             " producer=" + producerNode.block->getLabel() + "#" +
                             std::to_string(potential.producerIndex) +
                             " span=" + std::to_string(potential.anchorGap) +
                             " counter=" + (site.counter == CK_DS ? "ds" : "tensor"))
                                .c_str());
                    if (span.count <= 0) continue;
                    for (const auto& [pred, arrived] : walk.perPred) {
                        auto tail = walk.perPredTail.find(pred);
                        const int atTail = tail == walk.perPredTail.end()
                                               ? -1
                                               : waitToDrain(site.counter, tail->second);
                        requirements[{site.anchor, site.counter}].record(
                            pred, waitToDrain(site.counter, arrived), atTail, potential.producer,
                            potential.kind);
                    }
                }
            }
        }
    }
    return requirements;
}

int& counterField(WaitCountSpec& spec, CounterKind counter) {
    if (counter == CK_DS) return spec.dsCount;
    if (counter == CK_Tensor) return spec.tensorCount;
    STINKY_UNREACHABLE("GIR frame wait plan asked for an unsupported counter field");
}

int counterField(const WaitCountSpec& spec, CounterKind counter) {
    if (counter == CK_DS) return spec.dsCount;
    if (counter == CK_Tensor) return spec.tensorCount;
    STINKY_UNREACHABLE("GIR frame wait plan asked for an unsupported counter field");
}

void tightenField(WaitCountSpec& spec, CounterKind counter, int wait) {
    int& field = counterField(spec, counter);
    if (field == WaitCountSpec::kUnused || wait < field) field = wait;
}

void attachTensorTokens(WaitCountSpec& spec, const std::set<IssueKey>& producers) {
    if (spec.tensorCount == WaitCountSpec::kUnused) return;
    for (const IssueKey& producer : producers) {
        const auto* tokens = producer.inst->getModifier<MemTokenData>();
        if (tokens)
            spec.tensorTokens.insert(spec.tensorTokens.end(), tokens->tokens.begin(),
                                     tokens->tokens.end());
    }
    std::sort(spec.tensorTokens.begin(), spec.tensorTokens.end());
    spec.tensorTokens.erase(std::unique(spec.tensorTokens.begin(), spec.tensorTokens.end()),
                            spec.tensorTokens.end());
}

void attachTensorTokens(WaitCountSpec& spec, const RequirementSummary& summary) {
    attachTensorTokens(spec, summary.producers);
}

/// Does a wait on this counter already stand ahead of \p anchor in its own block?
///
/// Such a wait has already moved the counter, so the requirement recorded at the anchor is the
/// residue after it and says nothing about what an arm further back owes.
bool waitStandsBefore(StinkyInstruction* anchor, CounterKind counter) {
    for (IRBase& node : *anchor->getParent()) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst) continue;
        if (inst == anchor) break;
        if (observedWait(*inst, counter) >= 0) return true;
    }
    return false;
}

using TailKindMap = std::map<TailSite, std::set<GirHazardKind>>;

struct PromotionPlan {
    DecisionMap anchors;
    TailDecisionMap tails;
    TailProducerMap tailProducers;
    TailKindMap tailKinds;
};

bool forwardReaches(BasicBlock* from, BasicBlock* to) {
    std::set<BasicBlock*> seen{from};
    std::deque<BasicBlock*> work{from};
    while (!work.empty()) {
        BasicBlock* here = work.front();
        work.pop_front();
        for (BasicBlock* successor : here->getSuccessors()) {
            if (successor == to) return true;
            if (seen.insert(successor).second) work.push_back(successor);
        }
    }
    return false;
}

bool reachesWithout(BasicBlock* from, BasicBlock* to, BasicBlock* stop) {
    std::set<BasicBlock*> seen{from};
    std::deque<BasicBlock*> work{from};
    while (!work.empty()) {
        BasicBlock* here = work.front();
        work.pop_front();
        for (BasicBlock* successor : here->getSuccessors()) {
            if (successor == to) return true;
            if (successor == stop) continue;
            if (seen.insert(successor).second) work.push_back(successor);
        }
    }
    return false;
}

/// May a wait at the end of \p arm answer for the paths through it into \p block?
///
/// Every path from \p arm into \p block runs that wait, so the requirement is covered; a path
/// out of \p arm that goes elsewhere -- the loop opener's zero-trip exit is one -- never runs the
/// consumer, so the wait is early there and nothing more. What the wait must NOT do is end up
/// inside the loop it is waiting for, so \p arm has to be a block \p block cannot reach back to.
bool armOnlyReaches(BasicBlock* arm, BasicBlock* block) {
    if (arm == block) return false;
    return forwardReaches(arm, block) && !forwardReaches(block, arm);
}

PromotionPlan derivePromotions(const RequirementMap& requirements, const DecisionMap& decisions,
                               const std::function<bool(const BasicBlock&)>& covers) {
    PromotionPlan result;
    for (const auto& [site, summary] : requirements) {
        auto current = decisions.find(site);
        if (current == decisions.end() || summary.strictest == WaitCountSpec::kUnused) continue;
        BasicBlock* block = site.anchor->getParent();
        size_t constrainedArms = 0;
        for (const auto& [arm, wait] : summary.byPred) {
            (void)wait;
            if (arm) ++constrainedArms;
        }
        if (constrainedArms < 2) continue;

        if (waitStandsBefore(site.anchor, site.counter)) continue;

        int common = WaitCountSpec::kUnused;
        for (const auto& [pred, wait] : summary.byPred)
            if (pred) common = std::max(common, wait);
        if (common <= current->second) continue;

        PromotionPlan local;
        bool valid = true;
        for (const auto& [pred, need] : summary.byPred) {
            if (!pred || need >= common) continue;
            if (!covers(*pred) || !armOnlyReaches(pred, block)) {
                valid = false;
                break;
            }
            // A block that still reaches a looser arm before the join is a shared fork, not an
            // exclusive arm: draining there would retire copies before the looser arm runs.
            bool reachesLooserArm = false;
            for (const auto& [other, otherNeed] : summary.byPred) {
                if (other && other != pred && otherNeed > need &&
                    reachesWithout(pred, other, block)) {
                    reachesLooserArm = true;
                    break;
                }
            }
            if (reachesLooserArm) {
                valid = false;
                break;
            }
            // The arm's OWN number, not the consumer's rebased by what shares the consumer's
            // block. Anything issued on this counter between the two sits in neither, and a drain
            // reframed across it waits for a depth the arm has not reached: too weak, and the
            // re-close then has to take the strict shared wait back, leaving a dead instruction.
            auto atTail = summary.tailByPred.find(pred);
            if (summary.tailUnproven.count(pred) != 0 || atTail == summary.tailByPred.end()) {
                valid = false;
                break;
            }
            const int edgeWait = atTail->second;
            if (edgeWait < 0) {
                valid = false;
                break;
            }
            TailSite edge{pred, site.counter};
            auto [tail, inserted] = local.tails.emplace(edge, edgeWait);
            if (!inserted) tail->second = std::min(tail->second, edgeWait);
            auto producers = summary.producersByPred.find(pred);
            if (producers != summary.producersByPred.end())
                local.tailProducers[edge].insert(producers->second.begin(),
                                                 producers->second.end());
            local.tailKinds[edge].insert(summary.kinds.begin(), summary.kinds.end());
        }
        if (!valid || local.tails.empty()) continue;
        result.anchors[site] = common;
        for (const auto& [edge, wait] : local.tails) {
            auto [tail, inserted] = result.tails.emplace(edge, wait);
            if (!inserted) tail->second = std::min(tail->second, wait);
        }
        for (const auto& [edge, producers] : local.tailProducers)
            result.tailProducers[edge].insert(producers.begin(), producers.end());
        for (const auto& [edge, edgeKinds] : local.tailKinds)
            result.tailKinds[edge].insert(edgeKinds.begin(), edgeKinds.end());
    }
    return result;
}

/// Closes the decisions by STRENGTHENING only, from "no wait" downwards.
///
/// Both directions reach a fixpoint, but only this one reaches the weakest safe assignment.
/// Seeding every anchor at 0 drains the queue at each anchor before the queue is ever read, so a
/// loop-carried producer is never in the FIFO, its rank is never observed, and 0 re-derives itself
/// -- self-consistent and maximally strong.  Seeding at kUnused leaves the pipeline at its real
/// depth, so each hazard reads the rank its own frame actually holds.
RequirementMap closeDecisions(Function& function, const GirFrameAnalysis::Result& frames,
                              SpanBlocks& blocks, const PotentialMap& potentials,
                              DecisionMap& decisions, const TailDecisionMap& tailDecisions,
                              GirFrameWaitCache::Impl& cache) {
    // Every round that does not close strictly lowers one site, and a site falls at most from its
    // first finite rank to 0, so the depth of the tracked queue bounds the descent.
    size_t depth = 0;
    for (BasicBlock& block : function)
        for (IRBase& node : block) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst && (classifyMemOp(*inst) == CK_DS || classifyMemOp(*inst) == CK_Tensor))
                ++depth;
        }
    const size_t rounds = decisions.size() * (depth + 2) + 1;

    for (size_t round = 0; round < rounds; ++round) {
        RequirementMap requirements =
            simulate(frames, blocks, potentials, decisions, tailDecisions, cache);
        DecisionMap next = decisions;
        for (auto& [site, wait] : next) {
            auto found = requirements.find(site);
            if (found == requirements.end()) continue;
            const int need = found->second.strictest;
            if (need == WaitCountSpec::kUnused) continue;
            if (wait == WaitCountSpec::kUnused || need < wait) wait = need;
        }
        if (next == decisions) return requirements;
        decisions = std::move(next);
    }
    STINKY_UNREACHABLE("GIR finite-frame counter flow did not close at its frame-node bound");
}

WaitInsertionPlan materializePlan(const DecisionMap& decisions,
                                  const TailDecisionMap& tailDecisions,
                                  const TailProducerMap& tailProducers,
                                  const RequirementMap& requirements, const TailKindMap& tailKinds,
                                  GirWaitKinds* kinds) {
    WaitInsertionPlan plan;
    for (const auto& [site, wait] : decisions) {
        if (wait == WaitCountSpec::kUnused) continue;
        WaitCountSpec& spec = plan.anchorWaits[site.anchor];
        tightenField(spec, site.counter, wait);
        auto summary = requirements.find(site);
        if (site.counter == CK_Tensor && summary != requirements.end())
            attachTensorTokens(spec, summary->second);
        if (kinds && summary != requirements.end())
            kinds->anchors[{site.anchor, site.counter}].insert(summary->second.kinds.begin(),
                                                               summary->second.kinds.end());
    }

    std::map<BasicBlock*, WaitCountSpec, std::less<BasicBlock*>> tailSpecs;
    for (const auto& [site, wait] : tailDecisions) {
        WaitCountSpec& spec = tailSpecs[site.block];
        tightenField(spec, site.counter, wait);
        auto producers = tailProducers.find(site);
        if (site.counter == CK_Tensor && producers != tailProducers.end())
            attachTensorTokens(spec, producers->second);
        if (kinds)
            if (auto edge = tailKinds.find(site); edge != tailKinds.end())
                kinds->tails[{site.block, site.counter}].insert(edge->second.begin(),
                                                                edge->second.end());
    }
    for (auto& [block, spec] : tailSpecs) plan.tailDrains.push_back({block, std::move(spec)});
    return plan;
}

/// Prove every planned wait can change its counter and identify existing dscnt-only waits that the
/// plan makes redundant. A redundant planned wait is a counter-model defect; an existing wait came
/// from an earlier producer and is returned for reconciliation by the caller.
std::vector<StinkyInstruction*> analyzeCombinedWaitStream(
    Function& function, const WaitInsertionPlan& plan,
    const std::function<bool(const BasicBlock&)>& removableCoverage) {
    using Bounds = std::array<int, CK_Count>;
    const std::array<CounterKind, 2> counters{CK_DS, CK_Tensor};
    constexpr int kBeyondEncodableWait = 64;
    std::vector<StinkyInstruction*> redundantObserved;
    const auto unknownBounds = [] {
        Bounds result;
        result.fill(-1);
        return result;
    };

    const auto scanBlock = [&](BasicBlock& block, Bounds upperBound, bool finalScan) {
        const auto applyPlanned = [&](const WaitCountSpec& spec, CounterKind counter,
                                      const StinkyInstruction* anchor) {
            const int wait = counterField(spec, counter);
            if (wait == WaitCountSpec::kUnused) return;
            int& bound = upperBound[counter];
            if (bound >= 0 && wait >= bound) {
                if (finalScan)
                    STINKY_UNREACHABLE(
                        (std::string("GIR counter flow produced redundant ") +
                         (counter == CK_DS ? "dscnt" : "tensorcnt") +
                         " wait=" + std::to_string(wait) + " after bound=" + std::to_string(bound) +
                         " in " + (anchor ? anchor->getParent()->getLabel() : block.getLabel()))
                            .c_str());
                return;
            }
            if (bound < 0 || wait < bound) bound = wait;
        };

        for (IRBase& node : block) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (!inst) continue;

            auto planned = plan.anchorWaits.find(inst);
            if (planned != plan.anchorWaits.end())
                for (CounterKind counter : counters) applyPlanned(planned->second, counter, inst);

            int observed[CK_Count];
            if (observedWaitDrains(*inst, observed)) {
                for (CounterKind counter : counters) {
                    const int wait = observed[counter];
                    if (wait < 0) continue;
                    int& bound = upperBound[counter];
                    if (bound >= 0 && wait >= bound) {
                        const bool dscntOnlyWait =
                            counter == CK_DS && inst->getUnifiedOpcode() == GFX::s_wait_dscnt;
                        if (finalScan && dscntOnlyWait && removableCoverage &&
                            removableCoverage(block))
                            redundantObserved.push_back(inst);
                        continue;
                    }
                    bound = wait;
                }
            }

            const CounterKind issue = classifyMemOp(*inst);
            if ((issue == CK_DS || issue == CK_Tensor) && upperBound[issue] >= 0)
                upperBound[issue] = std::min(kBeyondEncodableWait, upperBound[issue] + 1);
        }

        for (const TailDrain& drain : plan.tailDrains) {
            if (drain.predBB != &block) continue;
            for (CounterKind counter : counters) applyPlanned(drain.spec, counter, nullptr);
        }
        return upperBound;
    };

    std::map<BasicBlock*, Bounds, std::less<BasicBlock*>> out;
    std::deque<BasicBlock*> work;
    std::unordered_set<BasicBlock*> queued;
    for (BasicBlock& block : function) {
        out[&block] = unknownBounds();
        work.push_back(&block);
        queued.insert(&block);
    }
    const auto mergedInput = [&](BasicBlock& block) {
        Bounds merged = unknownBounds();
        const auto& predecessors = block.getPredecessors();
        if (predecessors.empty()) return merged;
        for (CounterKind counter : counters) {
            bool known = true;
            int bound = 0;
            for (BasicBlock* pred : predecessors) {
                auto found = out.find(pred);
                if (found == out.end() || found->second[counter] < 0) {
                    known = false;
                    break;
                }
                bound = std::max(bound, found->second[counter]);
            }
            if (known) merged[counter] = bound;
        }
        return merged;
    };

    while (!work.empty()) {
        BasicBlock* block = work.front();
        work.pop_front();
        queued.erase(block);
        Bounds next = scanBlock(*block, mergedInput(*block), false);
        if (next == out[block]) continue;
        out[block] = next;
        for (BasicBlock* successor : block->getSuccessors())
            if (out.contains(successor) && queued.insert(successor).second)
                work.push_back(successor);
    }

    for (BasicBlock& block : function) (void)scanBlock(block, mergedInput(block), true);
    return redundantObserved;
}

/// A planned wait that cannot change its counter is a solver defect. Existing waits are checked by
/// the same walk but left to the insertion pass, which owns whether that earlier producer's IR may
/// be rewritten.
void validateNoRedundantWaits(Function& function, const WaitInsertionPlan& plan) {
    (void)analyzeCombinedWaitStream(function, plan, {});
}

StinkyInstruction* instructionAt(BasicBlock* block, size_t index) {
    size_t position = 0;
    for (IRBase& node : *block) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (!inst) continue;
        if (position++ == index) return inst;
    }
    return nullptr;
}

}  // namespace

void removeObservedDsWaitsRedundantWithPlan(Function& function, const WaitInsertionPlan& plan,
                                            const std::function<bool(const BasicBlock&)>& covers) {
    const std::vector<StinkyInstruction*> redundant =
        analyzeCombinedWaitStream(function, plan, covers);
    if (redundant.empty()) return;

    const std::unordered_set<StinkyInstruction*> remove(redundant.begin(), redundant.end());
    for (BasicBlock& block : function) {
        for (auto it = block.begin(); it != block.end();) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (!inst || !remove.contains(inst)) {
                ++it;
                continue;
            }
            PASS_DEBUG(std::cerr << "[gir-wait-reconcile] remove redundant observed wait in "
                                 << block.getLabel() << "#" << indexInBlock(*inst) << "\n");
            it = block.eraseIR(it);
        }
    }
}

GirPlannerWork& girPlannerWork() {
    thread_local GirPlannerWork work;
    return work;
}

int girFrameIssuesAcrossSpan(const GirFrameAnalysis::Result& frames, CounterKind counter,
                             const GirFrameNode& producerNode, size_t producerIndex, int span,
                             const GirFrameNode& anchorNode, size_t anchorIndex) {
    ++girPlannerWork().spanQueries;
    if (!instructionAt(anchorNode.block, anchorIndex)) return -1;
    // No planned decisions yet -- a fence is placed before any wait is filled in, so the only
    // thing that can retire the producer early is a wait already standing in the IR.
    SpanBlocks blocks;
    const SpanResult result = walkSpan(frames, blocks, counter, producerNode, producerIndex, span,
                                       anchorNode, anchorIndex, nullptr, nullptr);
    if (result.count < 0 && result.unaccounted)
        STINKY_UNREACHABLE(("GIR fence placement found no path for a hazard it was given: anchor=" +
                            anchorNode.block->getLabel() + "#" + std::to_string(anchorIndex) +
                            " producer=" + producerNode.block->getLabel() + "#" +
                            std::to_string(producerIndex) + " span=" + std::to_string(span))
                               .c_str());
    return result.count;
}

int girFrameDistance(const GirFrameAnalysis::Result& frames, const GirFrameNode& from,
                     const GirFrameNode& to) {
    if (from == to) return 0;
    // Distance is counted in GIR blocks, so an edge within one costs nothing and a plain queue no
    // longer pops in distance order: this is a 0-1 BFS, and a node may be relaxed after its visit.
    std::unordered_map<GirFrameNode, int, GirFrameNodeHash> best{{from, 0}};
    std::deque<GirFrameNode> work{from};
    while (!work.empty()) {
        GirFrameNode node = std::move(work.front());
        work.pop_front();
        const int steps = best[node];
        auto successors = frames.edges.find(node);
        if (successors == frames.edges.end()) continue;
        for (const GirFrameNode& successor : successors->second) {
            const int advance = frames.insideOneGirBlock(node, successor) ? 0 : 1;
            auto [slot, fresh] = best.try_emplace(successor, steps + advance);
            if (!fresh) {
                if (slot->second <= steps + advance) continue;
                slot->second = steps + advance;
            }
            if (advance == 0)
                work.push_front(successor);
            else
                work.push_back(successor);
        }
    }
    auto found = best.find(to);
    return found == best.end() ? -1 : found->second;
}

WaitInsertionPlan buildGirFrameWaitPlan(
    Function& function, const GirFrameAnalysis::Result& frames,
    const GirFrameHazardAnalysis::Result& hazards,
    const std::function<bool(const BasicBlock&)>& covers,
    const std::function<bool(const StinkyInstruction&)>& alsoFences, GirWaitKinds* kinds,
    const GirPlanFenceCoverage* coverage, GirFrameWaitCache* cache) {
    const PotentialMap potentials =
        buildPotentials(function, frames, hazards, covers, alsoFences, coverage);
    if (potentials.empty()) return {};

    GirFrameWaitCache local;
    GirFrameWaitCache::Impl& walks = *(cache ? cache : &local)->impl;
    walks.prepare(frames);

    DecisionMap decisions;
    for (const auto& [dynamic, _] : potentials)
        decisions[{dynamic.anchor, dynamic.counter}] = WaitCountSpec::kUnused;
    SpanBlocks blocks(decisions);

    TailDecisionMap tailDecisions;
    TailProducerMap tailProducers;
    TailKindMap tailKinds;
    RequirementMap requirements =
        closeDecisions(function, frames, blocks, potentials, decisions, tailDecisions, walks);

    size_t joinSites = 0;
    for (const auto& [site, wait] : decisions) {
        (void)wait;
        if (site.anchor->getParent()->getPredecessors().size() > 1) ++joinSites;
    }
    for (size_t round = 0; round <= joinSites; ++round) {
        PromotionPlan promotions = derivePromotions(requirements, decisions, covers);
        bool changed = false;
        for (const auto& [site, wait] : promotions.anchors) {
            auto found = decisions.find(site);
            if (found == decisions.end() || found->second != wait) {
                decisions[site] = wait;
                changed = true;
            }
        }
        for (const auto& [site, wait] : promotions.tails) {
            auto [found, inserted] = tailDecisions.emplace(site, wait);
            if (inserted || wait < found->second) {
                found->second = std::min(found->second, wait);
                changed = true;
            }
        }
        for (const auto& [site, producers] : promotions.tailProducers)
            tailProducers[site].insert(producers.begin(), producers.end());
        for (const auto& [site, edgeKinds] : promotions.tailKinds)
            tailKinds[site].insert(edgeKinds.begin(), edgeKinds.end());
        if (!changed) break;
        // Closure only ever LOWERS a site, and the first one ran with no drain placed anywhere.
        // A path that was still undrained then forced its anchor low, and the drain this round
        // puts on that path makes the requirement looser -- which a falling-only decision can
        // never take back. Re-derive every site this round did not promote: starting from unused
        // is the fixpoint for the drains now in hand, and the promoted ones are the values this
        // round just asserted.
        for (auto& [site, wait] : decisions)
            if (!promotions.anchors.contains(site)) wait = WaitCountSpec::kUnused;
        requirements =
            closeDecisions(function, frames, blocks, potentials, decisions, tailDecisions, walks);
    }

    // Strengthening closure can make a later site unnecessary after an earlier wait is added.
    // Relax in program order, one site at a time: accepting all absent sites as one batch can make
    // closure re-add an alternating subset forever. A trial is accepted only when it and every
    // previously accepted removal remain kUnused after re-closing.
    //
    // Every trial is a whole closure, and an unrolled loop has thousands of these sites, so a batch
    // is tried first. It is accepted only when closing it moved no other decision. Taking a wait
    // away can only tighten what is asked of the rest, so each site of such a batch would also have
    // been accepted on its own, and the plan is the one the single steps give.
    std::vector<StaticSite> sites;
    for (BasicBlock& block : function)
        for (IRBase& node : block) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (!inst) continue;
            for (CounterKind counter : {CK_DS, CK_Tensor}) {
                StaticSite site{inst, counter};
                if (decisions.contains(site)) sites.push_back(site);
            }
        }

    std::set<StaticSite> removedSites;
    std::set<StaticSite> rejectedSites;
    size_t batchLimit = sites.size();
    // `requirements` always belongs to `decisions` here: the closure that settled them returned it.
    for (;;) {
        std::vector<StaticSite> batch;
        for (const StaticSite& site : sites) {
            if (batch.size() == batchLimit) break;
            if (removedSites.contains(site) || rejectedSites.contains(site)) continue;
            auto decision = decisions.find(site);
            if (decision == decisions.end() || decision->second == WaitCountSpec::kUnused) continue;
            auto found = requirements.find(site);
            if (found != requirements.end() && found->second.strictest != WaitCountSpec::kUnused)
                continue;
            batch.push_back(site);
        }
        if (batch.empty()) break;

        DecisionMap expected = decisions;
        for (const StaticSite& site : batch) expected[site] = WaitCountSpec::kUnused;
        DecisionMap trial = expected;
        RequirementMap trialRequirements =
            closeDecisions(function, frames, blocks, potentials, trial, tailDecisions, walks);
        const bool othersUnmoved = trial == expected;
        if (!othersUnmoved) {
            if (batch.size() > 1) {
                batchLimit = batch.size() / 2;
                continue;
            }
            bool stable = trial.at(batch.front()) == WaitCountSpec::kUnused;
            for (const StaticSite& removed : removedSites)
                stable &= trial.at(removed) == WaitCountSpec::kUnused;
            if (!stable) {
                rejectedSites.insert(batch.front());
                batchLimit = 2;
                continue;
            }
            // Another decision was lowered, which can cover a site that was refused before.
            rejectedSites.clear();
        }

        for (const StaticSite& site : batch) {
            PASS_DEBUG(std::cerr << "[gir-relax] anchor=" << site.anchor->getParent()->getLabel()
                                 << "#" << indexInBlock(*site.anchor) << " counter="
                                 << (site.counter == CK_DS ? "ds" : "tensor") << "\n");
            removedSites.insert(site);
        }
        decisions = std::move(trial);
        requirements = std::move(trialRequirements);
        batchLimit = 2 * batch.size();
    }

    // kUnused is "emit nothing", which is weaker than any count -- never a pass for a site the
    // final state still constrains.
    for (const auto& [site, summary] : requirements) {
        if (summary.strictest == WaitCountSpec::kUnused) continue;
        auto decision = decisions.find(site);
        if (decision == decisions.end() || decision->second == WaitCountSpec::kUnused ||
            decision->second > summary.strictest)
            STINKY_UNREACHABLE("GIR finite-frame counter flow produced an unsafe wait decision");
    }
    for (const auto& [site, wait] : decisions) {
        if (wait == WaitCountSpec::kUnused) continue;
        PASS_DEBUG({
            std::cerr << "[gir-wait] fn=" << function.getName()
                      << " anchor=" << site.anchor->getParent()->getLabel() << "#"
                      << indexInBlock(*site.anchor)
                      << " counter=" << (site.counter == CK_DS ? "ds" : "tensor")
                      << " wait=" << wait;
            auto summary = requirements.find(site);
            if (summary != requirements.end())
                for (const IssueKey& producer : summary->second.producers)
                    std::cerr << " <- " << producer.inst->getParent()->getLabel() << "#"
                              << indexInBlock(*producer.inst);
            std::cerr << "\n";
        });
    }
    WaitInsertionPlan plan =
        materializePlan(decisions, tailDecisions, tailProducers, requirements, tailKinds, kinds);
    validateNoRedundantWaits(function, plan);
    return plan;
}

}  // namespace stinkytofu::waitcnt
