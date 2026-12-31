/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/GirFencePlacementPass.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <cstdint>
#include <deque>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/analysis/LoopAnalysis.hpp"
#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/transforms/asm/waitcnt/GirFrameCounterFlow.hpp"

#define DEBUG_TYPE "GirFencePlacementPass"

namespace {
using namespace stinkytofu;

constexpr int kWorkgroupBarrierId = -1;

/// The hazard a fatal is about: without the frames and the gap there is nothing to compare the
/// frame graph against.
std::string describeHazard(const GirFrameHazard& hazard) {
    const auto frame = [](const GirFrame& value) {
        std::string out = "{";
        for (const auto& [gen, phase] : value.phases)
            out += (out.size() > 1 ? ", " : "") + std::to_string(gen) + "=" + std::to_string(phase);
        return out + "}";
    };
    const char* kind = hazard.kind == GirHazardKind::RAW   ? "RAW"
                       : hazard.kind == GirHazardKind::WAR ? "WAR"
                                                           : "WAW";
    return std::string(kind) + " storage=" + std::to_string(hazard.storage) +
           " gap=" + std::to_string(hazard.gap) + " producer=action" +
           std::to_string(girExternalActionId(hazard.producerAction)) + "@" +
           frame(hazard.producerFrame) + "[" + std::to_string(hazard.producerIndex) +
           "] consumer=action" + std::to_string(girExternalActionId(hazard.consumerAction)) + "@" +
           frame(hazard.consumerFrame) + "[" + std::to_string(hazard.consumerIndex) + "]";
}

/// Producer occurrences that have executed with no owned publication crossed since.  A physical
/// pre-existing fence publishes everything; a virtual marker publishes only the hazard kinds it
/// owns until the complete marker plan is materialized.  Stored as a bitset of hazard indices and
/// iterated in ascending order like the `std::set<size_t>` it replaces.
class Live {
   public:
    static constexpr size_t npos = ~size_t{0};

    Live() = default;
    template <class It>
    Live(It first, It last) {
        for (; first != last; ++first) insert(*first);
    }

    struct iterator {
        const Live* set = nullptr;
        size_t index = npos;

        size_t operator*() const {
            return index;
        }
        iterator& operator++() {
            index = set->next(index + 1);
            return *this;
        }
        bool operator==(const iterator& other) const {
            return index == other.index;
        }
        bool operator!=(const iterator& other) const {
            return index != other.index;
        }
    };

    iterator begin() const {
        return {this, next(0)};
    }
    iterator end() const {
        return {this, npos};
    }

    void insert(size_t h) {
        const size_t word = h / 64;
        if (word >= words_.size()) words_.resize(word + 1, 0);
        words_[word] |= uint64_t{1} << (h % 64);
    }

    void unite(const Live& other) {
        if (other.words_.size() > words_.size()) words_.resize(other.words_.size(), 0);
        for (size_t k = 0; k < other.words_.size(); ++k) words_[k] |= other.words_[k];
    }

    bool count(size_t h) const {
        const size_t word = h / 64;
        return word < words_.size() && ((words_[word] >> (h % 64)) & 1) != 0;
    }

    iterator erase(iterator it) {
        words_[it.index / 64] &= ~(uint64_t{1} << (it.index % 64));
        return {this, next(it.index + 1)};
    }

    void clear() {
        std::fill(words_.begin(), words_.end(), 0);
    }

    bool empty() const {
        for (uint64_t word : words_)
            if (word != 0) return false;
        return true;
    }

    bool operator==(const Live& other) const {
        const size_t n = std::max(words_.size(), other.words_.size());
        for (size_t k = 0; k < n; ++k) {
            const uint64_t a = k < words_.size() ? words_[k] : 0;
            const uint64_t b = k < other.words_.size() ? other.words_[k] : 0;
            if (a != b) return false;
        }
        return true;
    }

   private:
    size_t next(size_t i) const {
        size_t k = i / 64;
        if (k >= words_.size()) return npos;
        uint64_t bits = words_[k] & (~uint64_t{0} << (i % 64));
        while (bits == 0) {
            if (++k >= words_.size()) return npos;
            bits = words_[k];
        }
        return k * 64 + static_cast<size_t>(std::countr_zero(bits));
    }

    std::vector<uint64_t> words_;
};

/// `(block, frame)` is the finite quotient the frame model already repeats to, which is what
/// bounds this fixpoint exactly as it bounds the wait flow.
struct Node {
    BasicBlock* block = nullptr;
    GirFrame frame;

    bool operator<(const Node& other) const {
        if (block != other.block) return std::less<BasicBlock*>{}(block, other.block);
        return frame < other.frame;
    }
    bool operator==(const Node& other) const = default;
};

/// Instructions a fence has been DECIDED to precede.  Holding the plan here instead of in the IR
/// is what lets the fixpoint, the coverage check and the shrink all run over one unchanging
/// program: no index goes stale, ownership is intrinsic, and an undo is a set erase.
using Markers = std::set<const StinkyInstruction*>;
using HazardKinds = std::set<GirHazardKind>;

using HazardClasses = GirFrameHazards;
using MarkerCoverage = std::map<const StinkyInstruction*, HazardClasses>;

/// What each fence kills, per frame it executes in -- the token the barrier carries.
using FenceDischarge = std::map<const StinkyInstruction*, std::map<GirFrame, GirFrameHazards>>;

/// Cross-agent hazards by producer and by consumer instruction, in ascending hazard order, so a
/// walk visits only the hazards of the instruction it stands at.
class HazardIndex {
   public:
    explicit HazardIndex(const GirFrameHazardAnalysis::Result& hazards,
                         const HazardClasses* only = nullptr) {
        for (size_t h = 0; h < hazards.hazards.size(); ++h) {
            const GirFrameHazard& hazard = hazards.hazards[h];
            if (!hazard.crossAgent || (only && !coversHazard(*only, hazard))) continue;
            byProducer[hazard.producer].push_back(h);
            byConsumer[hazard.consumer].push_back(h);
        }
    }
    const std::vector<size_t>& producedAt(const StinkyInstruction* inst) const {
        return find(byProducer, inst);
    }
    const std::vector<size_t>& consumedAt(const StinkyInstruction* inst) const {
        return find(byConsumer, inst);
    }

   private:
    using ByInst = std::unordered_map<const StinkyInstruction*, std::vector<size_t>>;
    static const std::vector<size_t>& find(const ByInst& map, const StinkyInstruction* inst) {
        static const std::vector<size_t> none;
        auto found = map.find(inst);
        return found == map.end() ? none : found->second;
    }
    ByInst byProducer;
    ByInst byConsumer;
};

const char* hazardKindName(GirHazardKind kind) {
    switch (kind) {
        case GirHazardKind::RAW:
            return "RAW";
        case GirHazardKind::WAR:
            return "WAR";
        case GirHazardKind::WAW:
            return "WAW";
    }
    STINKY_UNREACHABLE("unknown GIR hazard kind");
}

HazardKinds hazardKinds(const HazardClasses& coverage) {
    HazardKinds result;
    for (const GirFrameHazard* hazard : coverage) result.insert(hazard->kind);
    return result;
}

/// A RAW whose producer is a tensor load: the one a tensorcnt wait retires. A RAW from an LDS
/// store is retired by a dscnt wait instead, and one marker can own both kinds.
bool isTensorRaw(const GirFrameHazard& hazard) {
    return hazard.kind == GirHazardKind::RAW &&
           waitcnt::classifyMemOp(*hazard.producer) == waitcnt::CK_Tensor;
}

/// A RAW whose producer is an LDS store, which a dscnt wait retires.
bool isLdsRaw(const GirFrameHazard& hazard) {
    return hazard.kind == GirHazardKind::RAW && !isTensorRaw(hazard);
}

std::string fenceStamp(const HazardKinds& kinds) {
    std::string result = "GIR fence (";
    bool first = true;
    for (GirHazardKind kind : kinds) {
        if (!first) result += ",";
        result += hazardKindName(kind);
        first = false;
    }
    result += ")";
    return result;
}

bool publishes(const StinkyInstruction& inst, const Markers& markers) {
    return isWorkgroupBarrier(inst) || markers.count(&inst) != 0;
}

/// \p onPublish sees every (fence, hazard) this walk discharges -- the ownership the plan implies.
/// When \p placedFor is non-null, the kill is gated on what this marker was placed for on \p frame
/// and narrowed to the same producer occurrence with `covered->gap <= hazard.gap`: placement asks
/// whether SOME generation of a storage is fenced here, ownership asks which one, and a fence that
/// answers for a storage in one frame (or at a larger loop distance) does not discharge another
/// frame's or newer generation's reader of the same storage.
template <class OnPublish>
void publishOwned(const StinkyInstruction& inst, const GirFrame& frame, Live& live,
                  const GirFrameHazardAnalysis::Result& hazards, const Markers& markers,
                  const MarkerCoverage& markerCoverage, const FenceDischarge* placedFor,
                  OnPublish onPublish) {
    if (isWorkgroupBarrier(inst)) {
        // Liveness moves on past a barrier; that is not a discharge, so nothing is killed here.
        live.clear();
        return;
    }
    if (!markers.count(&inst)) return;
    const HazardClasses* owned = nullptr;
    if (placedFor) {
        auto byFrame = placedFor->find(&inst);
        if (byFrame == placedFor->end()) return;
        auto onFrame = byFrame->second.find(frame);
        if (onFrame == byFrame->second.end()) return;
        owned = &onFrame->second;
    } else {
        auto found = markerCoverage.find(&inst);
        if (found == markerCoverage.end()) return;
        owned = &found->second;
    }
    for (auto it = live.begin(); it != live.end();) {
        const GirFrameHazard& hazard = hazards.hazards[*it];
        const auto sameFrameClass = [&](const GirFrameHazard* covered) {
            return covered->kind == hazard.kind && covered->storage == hazard.storage &&
                   covered->producer == hazard.producer &&
                   covered->producerFrame == hazard.producerFrame && covered->gap <= hazard.gap;
        };
        // Kind alone is not ownership: publish only the storage class this marker protects.
        if (placedFor ? std::any_of(owned->begin(), owned->end(), sameFrameClass)
                      : coversHazard(*owned, hazard)) {
            onPublish(&inst, *it);
            it = live.erase(it);
        } else {
            ++it;
        }
    }
}

/// Walk one node, applying gen at producers and the total kill at fences.  `report` sees every
/// consumer whose producer is still live -- an undischarged hazard.
template <class Report, class OnPublish = decltype([](const StinkyInstruction*, size_t) {})>
Live transfer(const Node& node, const std::vector<StinkyInstruction*>& body,
              const GirFrameHazardAnalysis::Result& hazards, const HazardIndex& index,
              const Live& in, const Markers& markers, const MarkerCoverage& markerCoverage,
              const FenceDischarge* placedFor, Report report, OnPublish onPublish = {}) {
    Live live = in;
    for (size_t i = 0; i < body.size(); ++i) {
        StinkyInstruction* inst = body[i];
        // A marker names the instruction the fence is inserted BEFORE, so it kills here, exactly
        // where a materialized barrier at this slot would.
        publishOwned(*inst, node.frame, live, hazards, markers, markerCoverage, placedFor,
                     onPublish);
        for (size_t h : index.consumedAt(inst))
            if (hazards.hazards[h].consumerFrame == node.frame && live.count(h)) report(i, h);
        for (size_t h : index.producedAt(inst))
            if (hazards.hazards[h].producerFrame == node.frame) live.insert(h);
    }
    return live;
}

struct FrameCFG {
    std::vector<Node> nodes;
    std::map<Node, size_t> id;
    std::vector<std::vector<size_t>> preds;
    std::vector<std::vector<size_t>> succs;  // ascending, each once
    std::vector<std::vector<StinkyInstruction*>> body;
};

/// The WMMA issue queue's depth, read off the first matrix instruction's hardware metadata
/// (5 for `v_wmma_scale*`, 8 otherwise). It is hardware, not a knob, and the DAG scheduler
/// reads the same field, so the RAW lead and the scheduler agree on one queue shape.
int hardwareWmmaQueueDepth(Function& function) {
    for (BasicBlock& block : function)
        for (IRBase& ir : block) {
            auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr || !isMatrixInstruction(*inst)) continue;
            const HwInstDesc* desc = inst->getHwInstDesc();
            if (desc != nullptr && desc->wmmaQueueDepth > 0) return desc->wmmaQueueDepth;
        }
    return 1;
}

/// Every block of the region, not just the schedulable ones: GIR's own CFG roles are spread over
/// `entry`/`skipPGR`/`LoopEndL` after ScaffoldMapPass renames them, and dropping one severs the
/// path a loop-carried producer travels to reach its consumer.
FrameCFG buildFrameCFG(Function& function, const GirFrameAnalysis::Result& frames) {
    FrameCFG cfg;
    for (BasicBlock& block : function) {
        for (const GirFrame& frame : frames.frames(&block)) {
            cfg.id[Node{&block, frame}] = cfg.nodes.size();
            cfg.nodes.push_back(Node{&block, frame});
            std::vector<StinkyInstruction*> body;
            for (IRBase& node : block)
                if (auto* inst = dyn_cast<StinkyInstruction>(&node)) body.push_back(inst);
            cfg.body.push_back(std::move(body));
        }
    }
    // A `(block, frame)` that appears only in the edge set still carries liveness; dropping its
    // edge for want of a node is what leaves a hazard undischarged.
    const auto nodeId = [&cfg](const GirFrameNode& node) {
        auto found = cfg.id.find(Node{node.block, node.frame});
        if (found != cfg.id.end()) return found->second;
        const size_t id = cfg.nodes.size();
        cfg.id[Node{node.block, node.frame}] = id;
        cfg.nodes.push_back(Node{node.block, node.frame});
        std::vector<StinkyInstruction*> body;
        for (IRBase& inner : *node.block)
            if (auto* inst = dyn_cast<StinkyInstruction>(&inner)) body.push_back(inst);
        cfg.body.push_back(std::move(body));
        return id;
    };
    std::vector<std::pair<size_t, size_t>> edges;
    for (const auto& [from, tos] : frames.edges) {
        const size_t source = nodeId(from);
        for (const GirFrameNode& to : tos) edges.emplace_back(source, nodeId(to));
    }
    cfg.preds.resize(cfg.nodes.size());
    for (const auto& [source, sink] : edges) cfg.preds[sink].push_back(source);
    cfg.succs.resize(cfg.nodes.size());
    for (size_t m = 0; m < cfg.nodes.size(); ++m)
        for (size_t source : cfg.preds[m])
            if (cfg.succs[source].empty() || cfg.succs[source].back() != m)
                cfg.succs[source].push_back(m);
    return cfg;
}

/// Least fixpoint of the may-reach set; meet is union, so a producer unfenced on ANY path in is
/// unfenced here.  Finite frames plus a monotone transfer bound the iteration.
std::vector<Live> solve(const FrameCFG& cfg, const GirFrameHazardAnalysis::Result& hazards,
                        const HazardIndex& index, const Markers& markers,
                        const MarkerCoverage& markerCoverage,
                        const FenceDischarge* placedFor = nullptr) {
    std::vector<Live> in(cfg.nodes.size());
    std::vector<Live> out(cfg.nodes.size());
    std::deque<size_t> work;
    for (size_t i = 0; i < cfg.nodes.size(); ++i) work.push_back(i);

    while (!work.empty()) {
        const size_t n = work.front();
        work.pop_front();
        Live merged;
        for (size_t p : cfg.preds[n]) merged.unite(out[p]);
        if (merged == in[n] && !out[n].empty()) continue;
        in[n] = merged;
        Live next = transfer(cfg.nodes[n], cfg.body[n], hazards, index, in[n], markers,
                             markerCoverage, placedFor, [](size_t, size_t) {});
        if (next == out[n]) continue;
        out[n] = std::move(next);
        for (size_t m : cfg.succs[n]) work.push_back(m);
    }
    return in;
}

/// The earliest consumer still seeing its own producer, and every hazard violating there.
bool firstViolation(const FrameCFG& cfg, const GirFrameHazardAnalysis::Result& hazards,
                    const HazardIndex& index, const std::vector<Live>& in, const Markers& markers,
                    const MarkerCoverage& markerCoverage, size_t& node, size_t& slot,
                    std::vector<size_t>& violating) {
    for (size_t n = 0; n < cfg.nodes.size(); ++n) {
        size_t found = cfg.body[n].size();
        std::vector<size_t> here;
        transfer(cfg.nodes[n], cfg.body[n], hazards, index, in[n], markers, markerCoverage, nullptr,
                 [&](size_t i, size_t h) {
                     if (i < found) {
                         found = i;
                         here.clear();
                     }
                     if (i == found) here.push_back(h);
                 });
        if (found < cfg.body[n].size()) {
            node = n;
            slot = found;
            violating = std::move(here);
            return true;
        }
    }
    return false;
}

enum class Counter { None, Ds, Tensor };

Counter counterOfProducer(const StinkyInstruction& inst) {
    if (isTensorLoad(inst)) return Counter::Tensor;
    if (isDSRead(inst) || isDSWrite(inst)) return Counter::Ds;
    return Counter::None;
}

bool countsFor(const StinkyInstruction& inst, Counter counter) {
    if (counter == Counter::Ds) return isDSRead(inst) || isDSWrite(inst);
    if (counter == Counter::Tensor) return isTensorLoad(inst);
    return false;
}

/// Give every tensor/DS RAW its own latest physical publication point. RAWs from one logical
/// producer action may share the earliest of their deadlines when that slot is legal for every
/// edge, both sides share at least one frame-graph distance (`gap`) -- so distinct dynamic
/// instances of a loop producer stay separate -- and either no issue on the producer's counter
/// lies between them -- so each edge's FIFO rank is unchanged -- or every edge names one producer
/// INSTRUCTION, which one wait discharges whole. Different groups that land on the same
/// instruction naturally share one marker.
GirRawPlacementPlan rawMarkers(const FrameCFG& cfg, const GirFrameHazardAnalysis::Result& hazards,
                               int wmmaLead, FenceDischarge* discharge = nullptr) {
    using Group = std::tuple<BasicBlock*, uint64_t, Counter>;
    using ByDeadline = std::map<size_t, std::vector<const GirFrameHazard*>>;
    std::map<Group, ByDeadline> deadlines;
    for (const GirFrameHazard& hazard : hazards.hazards) {
        if (!hazard.crossAgent || hazard.kind != GirHazardKind::RAW) continue;
        const Counter counter = counterOfProducer(*hazard.producer);
        if (counter == Counter::None) continue;
        deadlines[{hazard.consumer->getParent(), hazard.producerAction, counter}]
                 [hazard.consumerIndex]
                     .push_back(&hazard);
    }

    std::map<BasicBlock*, const std::vector<StinkyInstruction*>*, std::less<BasicBlock*>> bodies;
    for (size_t n = 0; n < cfg.nodes.size(); ++n) bodies.emplace(cfg.nodes[n].block, &cfg.body[n]);

    GirRawPlacementPlan plan;
    for (const auto& [group, byDeadline] : deadlines) {
        BasicBlock* block = std::get<0>(group);
        const Counter counter = std::get<2>(group);
        auto body = bodies.find(block);
        if (body == bodies.end() || byDeadline.empty())
            STINKY_UNREACHABLE("GirFencePlacementPass: RAW consumer block has no frame body");
        const std::vector<StinkyInstruction*>& instructions = *body->second;

        const auto legalAt = [block](const GirFrameHazard& hazard, size_t slot) {
            if (slot > hazard.consumerIndex) return false;
            return hazard.producer->getParent() != block || hazard.gap != 0 ||
                   slot > hazard.producerIndex;
        };
        for (const auto& [slot, edges] : byDeadline) {
            if (slot >= instructions.size() ||
                !std::all_of(edges.begin(), edges.end(),
                             [&](const GirFrameHazard* hazard) { return legalAt(*hazard, slot); }))
                STINKY_UNREACHABLE("GirFencePlacementPass: RAW has no legal consumer deadline");
        }

        auto deadline = byDeadline.rbegin();
        size_t clusterHigh = deadline->first;
        size_t clusterLow = deadline->first;
        std::vector<const GirFrameHazard*> cluster = deadline->second;
        const auto flush = [&] {
            if (clusterLow >= instructions.size())
                STINKY_UNREACHABLE("GirFencePlacementPass: RAW deadline is outside its block");
            size_t markerSlot = clusterLow;
            // Let one configured WMMA queue hide the tensor wait + barrier. The marker still
            // precedes the ds_load consumer, and no tensor issue is crossed, so its counter rank
            // is unchanged. Stop at the first non-WMMA or edge that cannot legally move earlier.
            int wmmaMoved = 0;
            for (; counter == Counter::Tensor && wmmaMoved < wmmaLead && markerSlot > 0 &&
                   isMatrixInstruction(*instructions[markerSlot - 1]) &&
                   std::all_of(cluster.begin(), cluster.end(),
                               [&](const GirFrameHazard* hazard) {
                                   return legalAt(*hazard, markerSlot - 1);
                               });
                 ++wmmaMoved)
                --markerSlot;
            const StinkyInstruction* marker = instructions[markerSlot];
            plan.markers.insert(marker);
            if (counter == Counter::Tensor) plan.tensorMarkers.insert(marker);
            // The cluster this mandatory marker was placed for, filed under the frame its
            // consumer reads in. No RAW ever reaches the cut loop, so this is the only RAW site.
            if (discharge)
                for (const GirFrameHazard* hazard : cluster)
                    (*discharge)[marker][hazard->consumerFrame].insert(hazard);
        };
        // A crossed issue re-ranks a wait only when the two sides name different producers. Edges
        // off ONE producer instruction -- a fused unit's accesses, A and MXSA under TDMFuse -- are
        // discharged together, so the earlier deadline is the same proof, taken sooner.
        const auto sharesOneProducer = [](const std::vector<const GirFrameHazard*>& held,
                                          const std::vector<const GirFrameHazard*>& joining) {
            if (held.empty() || joining.empty()) return false;
            const StinkyInstruction* producer = held.front()->producer;
            const auto same = [&](const GirFrameHazard* hazard) {
                return hazard->producer == producer;
            };
            return std::all_of(held.begin(), held.end(), same) &&
                   std::all_of(joining.begin(), joining.end(), same);
        };
        // One static producer in a software-pipelined loop has several dynamic instances in
        // flight, told apart by frame-graph distance (`gap`): a consumer block can read one that
        // an earlier trip already drained and, further down, one still being copied. Sharing a
        // marker between them would pull the live wait up to the first reader, where wait-aware
        // retirement can no longer drop it. A consumer reached over paths of different lengths
        // carries several gaps, so this asks for one in common rather than for a single value.
        const auto sharesGap = [](const std::vector<const GirFrameHazard*>& held,
                                  const std::vector<const GirFrameHazard*>& joining) {
            return std::any_of(joining.begin(), joining.end(), [&](const GirFrameHazard* j) {
                return std::any_of(held.begin(), held.end(),
                                   [&](const GirFrameHazard* h) { return h->gap == j->gap; });
            });
        };
        for (++deadline; deadline != byDeadline.rend(); ++deadline) {
            const size_t candidate = deadline->first;
            bool crossedIssue =
                candidate >= instructions.size() || clusterHigh > instructions.size();
            for (size_t i = candidate; !crossedIssue && i < clusterHigh; ++i) {
                StinkyInstruction& inst = *instructions[i];
                crossedIssue = countsFor(inst, counter) || isBarrier(inst);
                int observed[waitcnt::CK_Count];
                if (!crossedIssue && waitcnt::observedWaitDrains(inst, observed)) {
                    const waitcnt::CounterKind kind =
                        counter == Counter::Ds ? waitcnt::CK_DS : waitcnt::CK_Tensor;
                    crossedIssue = observed[kind] >= 0;
                }
            }
            const bool legal =
                std::all_of(
                    cluster.begin(), cluster.end(),
                    [&](const GirFrameHazard* hazard) { return legalAt(*hazard, candidate); }) &&
                std::all_of(
                    deadline->second.begin(), deadline->second.end(),
                    [&](const GirFrameHazard* hazard) { return legalAt(*hazard, candidate); });
            if ((crossedIssue && !sharesOneProducer(cluster, deadline->second)) || !legal ||
                !sharesGap(cluster, deadline->second)) {
                flush();
                clusterHigh = candidate;
                cluster = deadline->second;
            } else {
                cluster.insert(cluster.end(), deadline->second.begin(), deadline->second.end());
            }
            clusterLow = candidate;
        }
        flush();
    }
    return plan;
}

/// What is unfenced just before each instruction, so a candidate slot knows what it would
/// discharge -- and therefore which residuals its one wait must be the minimum of.
std::vector<Live> liveBefore(const Node& node, const std::vector<StinkyInstruction*>& body,
                             const GirFrameHazardAnalysis::Result& hazards,
                             const HazardIndex& index, const Live& in, const Markers& markers,
                             const MarkerCoverage& markerCoverage) {
    std::vector<Live> out(body.size() + 1);
    Live live = in;
    for (size_t i = 0; i < body.size(); ++i) {
        publishOwned(*body[i], node.frame, live, hazards, markers, markerCoverage, nullptr,
                     [](const StinkyInstruction*, size_t) {});
        out[i] = live;
        for (size_t h : index.producedAt(body[i]))
            if (hazards.hazards[h].producerFrame == node.frame) live.insert(h);
    }
    out[body.size()] = live;
    return out;
}

/// Cross-agent hazards that share their consumer occurrence, kind, storage, gap and counter and
/// whose producers sit in one producer node form one class, represented by its latest producer.
/// Every path from an earlier member's producer runs through the latest one before it leaves the
/// block, so a member is unfenced at the consumer exactly when the representative is and no
/// publication lies between the two producers: "is anything still unfenced" is answered on the
/// representatives, and what depends on where a member's producer stands (slot choice,
/// ownership) is answered on the members, recovered by `expand`.
class ProducerClasses {
   public:
    ProducerClasses(const GirFrameHazardAnalysis::Result& hazards, const FrameCFG& cfg)
        : hazards(hazards) {
        using Key = std::tuple<size_t, int, int, int, int, const BasicBlock*, GirFrame,
                               const StinkyInstruction*, size_t, GirFrame>;
        std::map<Key, std::vector<size_t>> grouped;
        for (size_t h = 0; h < hazards.hazards.size(); ++h) {
            const GirFrameHazard& hazard = hazards.hazards[h];
            // A hazard the walks do not track stays its own class.
            const size_t alone = hazard.crossAgent ? 0 : h + 1;
            grouped[{alone, static_cast<int>(hazard.kind), hazard.gap, hazard.storage,
                     static_cast<int>(counterOfProducer(*hazard.producer)),
                     hazard.producer->getParent(), hazard.producerFrame, hazard.consumer,
                     hazard.consumerOrder, hazard.consumerFrame}]
                .push_back(h);
        }
        std::vector<std::pair<GirFrameHazard, std::vector<size_t>>> classes;
        classes.reserve(grouped.size());
        for (auto& [key, members] : grouped) {
            size_t latest = members.front();
            for (size_t h : members) {
                const GirFrameHazard& member = hazards.hazards[h];
                const GirFrameHazard& best = hazards.hazards[latest];
                if (std::tie(member.producerIndex, member.producerOrder) >
                    std::tie(best.producerIndex, best.producerOrder))
                    latest = h;
            }
            classes.emplace_back(hazards.hazards[latest], std::move(members));
        }
        std::sort(classes.begin(), classes.end(), [](const auto& lhs, const auto& rhs) {
            return GirFrameHazardLess{}(lhs.first, rhs.first);
        });
        for (auto& [representative, members] : classes) {
            representatives.hazards.push_back(representative);
            memberLists.push_back(std::move(members));
        }
        for (size_t n = 0; n < cfg.nodes.size(); ++n)
            bodies.emplace(cfg.nodes[n].block, &cfg.body[n]);
    }

    const GirFrameHazardAnalysis::Result& reps() const {
        return representatives;
    }

    /// The members of the representatives in \p reps still live where those are.
    template <class Reps>
    Reps expand(const Reps& reps, const Markers& markers,
                const MarkerCoverage& markerCoverage) const {
        std::set<size_t> live;
        for (size_t r : reps)
            for (size_t m : memberLists[r])
                if (reachesRepresentative(m, r, markers, markerCoverage)) live.insert(m);
        return Reps(live.begin(), live.end());
    }

   private:
    /// Whether nothing between member \p m's producer and the representative's publishes \p m.
    bool reachesRepresentative(size_t m, size_t r, const Markers& markers,
                               const MarkerCoverage& markerCoverage) const {
        const GirFrameHazard& member = hazards.hazards[m];
        const GirFrameHazard& representative = representatives.hazards[r];
        if (member.producerIndex == representative.producerIndex) return true;
        const std::vector<StinkyInstruction*>& body = *bodies.at(member.producer->getParent());
        for (size_t k = member.producerIndex + 1; k <= representative.producerIndex; ++k) {
            const StinkyInstruction& inst = *body[k];
            if (isWorkgroupBarrier(inst)) return false;
            if (!markers.count(&inst)) continue;
            auto owned = markerCoverage.find(&inst);
            if (owned != markerCoverage.end() && coversHazard(owned->second, member)) return false;
        }
        return true;
    }

    const GirFrameHazardAnalysis::Result& hazards;
    GirFrameHazardAnalysis::Result representatives;
    std::vector<std::vector<size_t>> memberLists;
    std::map<const BasicBlock*, const std::vector<StinkyInstruction*>*,
             std::less<const BasicBlock*>>
        bodies;
};

waitcnt::CounterKind kindOf(Counter counter) {
    return counter == Counter::Ds ? waitcnt::CK_DS : waitcnt::CK_Tensor;
}

/// Every `GirFrameNode` sharing a `(block, frame)`: an occurrence names the pair, but the frame
/// graph distinguishes nodes by the action that entered them, so all of them carry it.
using NodesByKey = std::map<std::pair<BasicBlock*, GirFrame>, std::vector<GirFrameNode>>;

NodesByKey collectNodes(const GirFrameAnalysis::Result& frames) {
    NodesByKey byKey;
    const auto remember = [&byKey](const GirFrameNode& node) {
        auto& list = byKey[{node.block, node.frame}];
        for (const GirFrameNode& seen : list)
            if (seen == node) return;
        list.push_back(node);
    };
    for (const auto& [node, successors] : frames.edges) {
        remember(node);
        for (const GirFrameNode& successor : successors) remember(successor);
    }
    return byKey;
}

/// What each live hazard already has in flight when this node BEGINS: `base` issues counted over
/// the frame span from its producer, plus the index its in-block tail resumes from.  A residual is
/// then `base` plus the same-counter issues in `[from, slot)`, which is the count the wait pass
/// will measure for a fence at `slot` -- and the part before the block is exactly what a
/// block-local count cannot see.
struct Reach {
    Counter counter = Counter::None;
    int base = 0;
    size_t from = 0;
};

/// `girFrameIssuesAcrossSpan` for one pass run. It reads the frame graph and the waits standing in
/// the IR, and the pass changes neither before its plan is final, so an answer holds until then.
class SpanIssues {
   public:
    explicit SpanIssues(const GirFrameAnalysis::Result& frames) : frames(frames) {}

    int count(waitcnt::CounterKind counter, const GirFrameNode& producer, size_t producerIndex,
              int span, const GirFrameNode& anchor, size_t anchorIndex) {
        auto [slot, fresh] =
            known.try_emplace(Key{producer, anchor, producerIndex, anchorIndex, span, counter}, 0);
        if (fresh)
            slot->second = waitcnt::girFrameIssuesAcrossSpan(
                frames, counter, producer, producerIndex, span, anchor, anchorIndex);
        return slot->second;
    }

   private:
    struct Key {
        GirFrameNode producer, anchor;
        size_t producerIndex, anchorIndex;
        int span;
        waitcnt::CounterKind counter;
        bool operator==(const Key&) const = default;
    };
    struct KeyHash {
        size_t operator()(const Key& key) const {
            size_t hash = GirFrameNodeHash{}(key.producer);
            for (const size_t part :
                 {GirFrameNodeHash{}(key.anchor), key.producerIndex, key.anchorIndex,
                  static_cast<size_t>(key.span), static_cast<size_t>(key.counter)})
                hash = hash * 1099511628211ULL ^ part;
            return hash;
        }
    };
    const GirFrameAnalysis::Result& frames;
    std::unordered_map<Key, int, KeyHash> known;
};

/// Distance from a producer to the TOP of `anchorNode`. `girFrameDistance` answers 0 for a node
/// and itself, which is the same-trip answer for a point AFTER the producer; the top of the
/// producer's own node is behind it, reached only by leaving and coming back, so measure that
/// from the successors instead.
int spanToNodeTop(const GirFrameAnalysis::Result& frames, const GirFrameNode& producerNode,
                  const GirFrameNode& anchorNode) {
    if (!(producerNode == anchorNode))
        return waitcnt::girFrameDistance(frames, producerNode, anchorNode);
    auto successors = frames.edges.find(producerNode);
    if (successors == frames.edges.end()) return -1;
    int best = -1;
    for (const GirFrameNode& successor : successors->second) {
        const int onward = waitcnt::girFrameDistance(frames, successor, anchorNode);
        if (onward < 0) continue;
        const int step = frames.insideOneGirBlock(producerNode, successor) ? 0 : 1;
        if (best < 0 || step + onward < best) best = step + onward;
    }
    return best;
}

std::optional<Reach> reachAtBlockStart(
    const GirFrameAnalysis::Result& frames, const NodesByKey& byKey, const Node& node,
    const GirFrameHazard& hazard, const std::unordered_map<const StinkyInstruction*, size_t>& index,
    SpanIssues& issues) {
    const Counter counter = counterOfProducer(*hazard.producer);
    if (counter == Counter::None) return std::nullopt;

    // A producer in this very node is already positioned; the span is its own distance forward.
    auto producer = index.find(hazard.producer);
    if (hazard.gap == 0 && hazard.producerFrame == node.frame && producer != index.end())
        return Reach{counter, 1, producer->second + 1};

    auto producerNodes = byKey.find({hazard.producer->getParent(), hazard.producerFrame});
    auto anchorNodes = byKey.find({node.block, node.frame});
    if (producerNodes == byKey.end() || anchorNodes == byKey.end()) return std::nullopt;

    int base = -1;
    for (const GirFrameNode& anchorNode : anchorNodes->second)
        for (const GirFrameNode& producerNode : producerNodes->second) {
            // The hazard's own gap is the frame's answer wherever it lands in this node; a hazard
            // merely passing through is measured to here instead.
            const int span =
                hazard.consumer->getParent() == node.block && hazard.consumerFrame == node.frame
                    ? hazard.gap
                    : spanToNodeTop(frames, producerNode, anchorNode);
            if (span < 0) continue;
            const int count = issues.count(kindOf(counter), producerNode, hazard.producerIndex,
                                           span, anchorNode, 0);
            if (count > 0 && (base < 0 || count < base)) base = count;
        }
    if (base < 0) return std::nullopt;
    return Reach{counter, base, 0};
}

/// The slot the cut goes in.  The dataflow fixes how MANY cuts and which slots are legal; inside
/// that freedom the deepest wait wins, because one barrier carries one wait per counter and that
/// wait is the minimum over everything it discharges.
size_t chooseSlot(const GirFrameAnalysis::Result& frames, const NodesByKey& byKey, const Node& node,
                  const std::vector<StinkyInstruction*>& body,
                  const GirFrameHazardAnalysis::Result& hazards, const std::vector<Live>& live,
                  const std::vector<size_t>& violating, size_t consumerSlot, const Markers& markers,
                  SpanIssues& issues) {
    // A pure WAR/WAW cut protects the overwrite itself. Hoisting it toward the vacating read
    // creates a barrier before the tensor load exists and can split one logical DS action into
    // physical pieces. RAW may still move earlier to hide producer latency.
    if (std::all_of(violating.begin(), violating.end(),
                    [&](size_t h) { return hazards.hazards[h].kind != GirHazardKind::RAW; }))
        return consumerSlot;

    std::unordered_map<const StinkyInstruction*, size_t> index;
    for (size_t i = 0; i < body.size(); ++i) index[body[i]] = i;

    size_t low = 0;
    for (size_t i = consumerSlot; i-- > 0;)
        if (isBranch(*body[i]) || isLabel(*body[i]) || publishes(*body[i], markers)) {
            low = i + 1;
            break;
        }
    // A same-trip producer must already have run, or the cut kills nothing.
    for (size_t h : violating) {
        const GirFrameHazard& hazard = hazards.hazards[h];
        if (hazard.gap != 0) continue;
        auto producer = index.find(hazard.producer);
        if (producer != index.end() && producer->second < consumerSlot)
            low = std::max(low, producer->second + 1);
    }

    std::unordered_map<size_t, std::optional<Reach>> reach;
    const auto reachOf = [&](size_t h) -> const std::optional<Reach>& {
        auto found = reach.find(h);
        if (found == reach.end())
            found = reach
                        .emplace(h, reachAtBlockStart(frames, byKey, node, hazards.hazards[h],
                                                      index, issues))
                        .first;
        return found->second;
    };

    size_t chosen = consumerSlot;
    int best = -1;
    for (size_t slot = low; slot <= consumerSlot; ++slot) {
        int worst = INT_MAX;
        for (size_t h : live[slot]) {
            const std::optional<Reach>& here = reachOf(h);
            if (!here) continue;
            int residual = here->base;
            for (size_t k = here->from; k < slot; ++k)
                if (countsFor(*body[k], here->counter)) ++residual;
            worst = std::min(worst, residual);
        }
        if (worst != INT_MAX && worst > best) {
            best = worst;
            chosen = slot;
        }
    }
    return chosen;
}

/// Cloned realizations of one GIR loop (e.g. wave-specialized loop copies executing concurrently in
/// the same workgroup) rendezvous on the shared workgroup barrier id `-1`. Equal barrier count
/// prevents deadlock; identical ordered `(frame, kind, storage)` discharge signatures at each
/// barrier index prevent same-count shifted-cut cross-wave data races.
void verifyClonedLoopBarrierLockstep(const GirFrameAnalysis::Result& frames,
                                     const GirFenceCoverage& coverage) {
    using BarrierDischargeSig = std::set<std::tuple<GirFrame, GirHazardKind, int>>;
    for (const GirClonedLoopGroup& group : frames.clonedLoopGroups) {
        if (group.realizations.size() < 2) continue;
        std::vector<std::vector<BarrierDischargeSig>> allSigs;
        allSigs.reserve(group.realizations.size());
        for (const std::vector<BasicBlock*>& realization : group.realizations) {
            std::vector<BarrierDischargeSig> sigs;
            for (const BasicBlock* bb : realization) {
                if (!bb) continue;
                for (const IRBase& node : *bb) {
                    const auto* inst = dyn_cast<const StinkyInstruction>(&node);
                    if (!inst) continue;
                    if (auto cov = coverage.fences.find(inst); cov != coverage.fences.end()) {
                        BarrierDischargeSig sig;
                        for (const auto& [frame, covered] : cov->second)
                            for (const GirFrameHazard& hz : covered)
                                sig.emplace(frame, hz.kind, hz.storage);
                        sigs.push_back(std::move(sig));
                    } else if (isBarrier(*inst) && !isBarrierSignal(*inst)) {
                        sigs.emplace_back();
                    }
                }
            }
            allSigs.push_back(std::move(sigs));
        }

        const auto headerLabel = [&](size_t idx) -> std::string {
            if (idx < group.realizations.size() && !group.realizations[idx].empty() &&
                group.realizations[idx].front())
                return group.realizations[idx].front()->getLabel();
            return "<unknown>";
        };
        const auto& ref = allSigs.front();
        for (size_t i = 1; i < allSigs.size(); ++i) {
            if (allSigs[i].size() != ref.size()) {
                STINKY_UNREACHABLE(
                    ("GirFencePlacementPass: cloned GIR loops broke workgroup barrier lockstep "
                     "(anchor=" +
                     std::to_string(girExternalActionId(group.anchor)) + ", " + headerLabel(0) +
                     " has " + std::to_string(ref.size()) + " barriers vs " + headerLabel(i) +
                     " has " + std::to_string(allSigs[i].size()) + ")")
                        .c_str());
            }
            for (size_t k = 0; k < ref.size(); ++k) {
                if (allSigs[i][k] != ref[k]) {
                    STINKY_UNREACHABLE(
                        ("GirFencePlacementPass: cloned GIR loops broke workgroup barrier lockstep "
                         "at barrier #" +
                         std::to_string(k) + " (anchor=" +
                         std::to_string(girExternalActionId(group.anchor)) + ", " + headerLabel(0) +
                         " vs " + headerLabel(i) + ": discharge signatures differ)")
                            .c_str());
                }
            }
        }
    }
}

class GirFencePlacementPass final : public StinkyInstPass {
   public:
    static char ID;

    const char* getName() const override {
        return "GirFencePlacementPass";
    }
    PassID getPassID() const override {
        return &ID;
    }

    PreservedAnalyses run(Function& function, PassContext& passCtx, AnalysisManager& AM) override {
        const auto& frames = AM.getResult<GirFrameAnalysis>(function);
        const auto& hazards = AM.getResult<GirFrameHazardAnalysis>(function);
        if (frames.empty() || hazards.empty()) return PreservedAnalyses::all();
        if (std::none_of(hazards.hazards.begin(), hazards.hazards.end(),
                         [](const GirFrameHazard& hazard) { return hazard.crossAgent; }))
            return PreservedAnalyses::all();

        const GfxArchID archId =
            getGfxArchID(passCtx.getGemmTileConfig().arch[0], passCtx.getGemmTileConfig().arch[1],
                         passCtx.getGemmTileConfig().arch[2]);
        const HwInstDesc* signalDesc = getMCIDByUOp(GFX::s_barrier_signal, archId);
        const HwInstDesc* waitDesc = getMCIDByUOp(GFX::s_barrier_wait, archId);
        if (!signalDesc || !waitDesc)
            STINKY_UNREACHABLE("GirFencePlacementPass: no workgroup barrier on this architecture");

        const NodesByKey byKey = collectNodes(frames);
        SpanIssues issues(frames);
        // ONE program, decided over once.  Every phase below reads this CFG and writes only
        // `markers`; nothing touches the IR until the plan is final, so no hazard index goes
        // stale under an insertion and an undo costs a set erase instead of a block rebuild.
        const FrameCFG cfg = buildFrameCFG(function, frames);
        if (cfg.nodes.empty()) return PreservedAnalyses::all();
        const HazardIndex index(hazards);
        const ProducerClasses classes(hazards, cfg);
        const GirFrameHazardAnalysis::Result& reps = classes.reps();
        const HazardIndex repIndex(reps);
        const int wmmaLead = std::max(0, hardwareWmmaQueueDepth(function));
        FenceDischarge finalOwnership;
        const GirRawPlacementPlan rawPlan = rawMarkers(cfg, hazards, wmmaLead, &finalOwnership);
        const Markers& mandatoryRawMarkers = rawPlan.markers;
        Markers markers = mandatoryRawMarkers;
        MarkerCoverage markerCoverage;
        auto fenceCoverage = std::make_shared<GirFenceCoverage>();
        const auto marked = [&markers](const StinkyInstruction& inst) {
            return markers.count(&inst) != 0;
        };
        // Every query below is of `markers`, which changes by a few instructions at a time.
        GirPlanFenceCoverageCache coverageCache(frames, hazards);
        GirPlanFenceCoverageCache repCoverageCache(frames, reps);
        waitcnt::GirFrameWaitCache waitCache;
        const GirPlanFenceCoverage& seedPlan = coverageCache.update(markers);
        for (size_t h = 0; h < hazards.hazards.size(); ++h) {
            const GirFrameHazard& hazard = hazards.hazards[h];
            if (!hazard.crossAgent || hazard.kind != GirHazardKind::RAW) continue;
            const GirHazardFenceCover& cover = seedPlan.byHazard[h];
            for (const GirHazardFenceOwner& owner : cover.owners)
                if (owner.anchor && mandatoryRawMarkers.count(owner.anchor))
                    markerCoverage[owner.anchor].insert(&hazard);
        }
        const auto covers = [&passCtx](const BasicBlock& block) {
            return passCtx.shouldProcessBasicBlock(const_cast<BasicBlock&>(block));
        };
        std::unordered_map<const StinkyInstruction*, size_t> position;
        for (BasicBlock& block : function)
            for (IRBase& node : block)
                if (auto* inst = dyn_cast<StinkyInstruction>(&node))
                    position.emplace(inst, position.size());
        const auto inProgramOrder = [&position](const Markers& plan) {
            std::vector<const StinkyInstruction*> out(plan.begin(), plan.end());
            std::sort(out.begin(), out.end(), [&position](const auto* lhs, const auto* rhs) {
                auto left = position.find(lhs), right = position.find(rhs);
                const size_t l = left == position.end() ? SIZE_MAX : left->second;
                const size_t r = right == position.end() ? SIZE_MAX : right->second;
                return l < r;
            });
            return out;
        };

        // Close the fence cut after every wait-aware removal. A mandatory RAW marker can also
        // happen to cut a WAR/WAW path. If its tensor wait later proves redundant, deleting that
        // marker must expose the other hazard to Phase 1 instead of turning the incomplete
        // ownership summary into a fatal error.
        const auto closeFenceCut = [&] {
            // Phase 1: cut every violating hazard, greedily, at the slot with the deepest
            // residual.
            for (;;) {
                const std::vector<Live> in = solve(cfg, reps, repIndex, markers, markerCoverage);
                size_t node = 0, slot = 0;
                std::vector<size_t> violatingReps;
                if (!firstViolation(cfg, reps, repIndex, in, markers, markerCoverage, node, slot,
                                    violatingReps))
                    break;
                const std::vector<size_t> violating =
                    classes.expand(violatingReps, markers, markerCoverage);
                slot = chooseSlot(frames, byKey, cfg.nodes[node], cfg.body[node], hazards,
                                  liveBefore(cfg.nodes[node], cfg.body[node], hazards, index,
                                             classes.expand(in[node], markers, markerCoverage),
                                             markers, markerCoverage),
                                  violating, slot, markers, issues);
                const StinkyInstruction* marker = cfg.body[node][slot];
                bool extended = markers.insert(marker).second;
                for (size_t h : violating) {
                    const GirFrameHazard& hazard = hazards.hazards[h];
                    // The cut that answers this violation: the WAR site.
                    finalOwnership[marker][cfg.nodes[node].frame].insert(&hazard);
                    if (coversHazard(markerCoverage[marker], hazard)) continue;
                    markerCoverage[marker].insert(&hazard);
                    extended = true;
                }
                // A marker already at the consumer can acquire another storage class. If neither
                // the marker set nor its coverage changed, the transfer should have discharged
                // this violation and the fixpoint cannot make progress.
                if (!extended) STINKY_UNREACHABLE("GirFencePlacementPass failed to converge");
            }

            // Phase 2: the cut fixpoint answers LIVENESS; the wait pass asks POSITION -- does a
            // barrier stand before this consumer. Cover what the first question does not imply,
            // asking `lastBarrierBefore` about the plan so both phases speak of the same fences.
            const GirPlanFenceCoverage& positionPlan = coverageCache.update(markers);
            for (size_t h = 0; h < hazards.hazards.size(); ++h) {
                const GirFrameHazard& hazard = hazards.hazards[h];
                if (!hazard.crossAgent) continue;
                if (!passCtx.shouldProcessBasicBlock(*hazard.consumer->getParent())) continue;
                const GirHazardFenceCover& cover = positionPlan.byHazard[h];
                if (!cover.hasHazardPath)
                    STINKY_UNREACHABLE(("GirFencePlacementPass found no exact frame path for a "
                                        "GIR hazard: " +
                                        describeHazard(hazard))
                                           .c_str());
                if (!cover.hasUnfencedPath) continue;
                size_t index = 0;
                for (IRBase& node : *hazard.consumer->getParent()) {
                    auto* inst = dyn_cast<StinkyInstruction>(&node);
                    if (!inst) continue;
                    if (index++ == hazard.consumerIndex) {
                        markers.insert(inst);
                        markerCoverage[inst].insert(&hazard);
                        finalOwnership[inst][hazard.consumerFrame].insert(&hazard);
                        break;
                    }
                }
            }

            // Phase 3: greedy can over-place auxiliary WAR/WAW cuts, so drop any the rest cover.
            // RAW markers are ownership points, not hitting-set candidates: deleting a later one
            // would bind that RAW's wait to an earlier fence and shorten its in-flight interval.
            for (bool shrinking = true; shrinking;) {
                shrinking = false;
                for (const StinkyInstruction* candidate : inProgramOrder(markers)) {
                    if (mandatoryRawMarkers.count(candidate)) continue;
                    // Nothing is violating here, and dropping a fence can expose only the
                    // classes it publishes, so only those need solving again.
                    const HazardIndex exposed(reps, &markerCoverage[candidate]);
                    markers.erase(candidate);
                    size_t n = 0, sl = 0;
                    std::vector<size_t> v;
                    if (!firstViolation(cfg, reps, exposed,
                                        solve(cfg, reps, exposed, markers, markerCoverage), markers,
                                        markerCoverage, n, sl, v)) {
                        markerCoverage.erase(candidate);
                        finalOwnership.erase(candidate);
                        shrinking = true;
                        break;
                    }
                    markers.insert(candidate);
                }
            }
        };
        closeFenceCut();

        const auto dsCountAt = [](const waitcnt::WaitInsertionPlan& plan,
                                  const StinkyInstruction* marker) {
            auto wait = plan.anchorWaits.find(const_cast<StinkyInstruction*>(marker));
            return wait == plan.anchorWaits.end() ? waitcnt::WaitCountSpec::kUnused
                                                  : wait->second.dsCount;
        };

        // The waits of the plan as it stands, kept from one refused merge to the next: only a merge
        // that is made changes them.
        std::optional<waitcnt::WaitInsertionPlan> standingWaits;
        const auto waitsAsPlanned = [&] {
            return waitcnt::buildGirFrameWaitPlan(function, frames, reps, covers, marked, nullptr,
                                                  &repCoverageCache.update(markers), &waitCache);
        };

        const auto tryMergeInto = [&](const StinkyInstruction* first,
                                      const StinkyInstruction* candidate) {
            auto candidateCoverage = markerCoverage.find(candidate);
            if (candidateCoverage == markerCoverage.end()) return false;

            std::vector<size_t> ownedHazards;
            const GirPlanFenceCoverage& shrinkPlan = coverageCache.update(markers);
            for (size_t h = 0; h < hazards.hazards.size(); ++h) {
                const GirFrameHazard& hazard = hazards.hazards[h];
                if (!coversHazard(candidateCoverage->second, hazard)) continue;
                const GirHazardFenceCover& cover = shrinkPlan.byHazard[h];
                if (std::any_of(cover.owners.begin(), cover.owners.end(),
                                [&](const GirHazardFenceOwner& owner) {
                                    return owner.anchor == candidate;
                                }))
                    ownedHazards.push_back(h);
            }
            if (ownedHazards.empty()) return false;

            markers.erase(candidate);
            // The plan just changed under us, so ask what the REMAINING fences cover.
            const GirPlanFenceCoverage& adoptPlan = coverageCache.update(markers);
            HazardClasses adopted;
            bool legal = true;
            for (size_t h : ownedHazards) {
                const GirFrameHazard& hazard = hazards.hazards[h];
                const GirHazardFenceCover& cover = adoptPlan.byHazard[h];
                if (!cover.hasHazardPath || cover.hasUnfencedPath || cover.owners.empty()) {
                    legal = false;
                    break;
                }
                for (const GirHazardFenceOwner& owner : cover.owners)
                    if (owner.anchor != first) {
                        legal = false;
                        break;
                    }
                if (!legal) break;
                adopted.insert(&hazard);
            }
            if (!legal) {
                markers.insert(candidate);
                return false;
            }
            waitcnt::WaitInsertionPlan trial = waitsAsPlanned();
            markers.insert(candidate);
            if (!standingWaits) standingWaits = waitsAsPlanned();
            if (dsCountAt(trial, first) != dsCountAt(*standingWaits, first)) return false;
            markers.erase(candidate);
            standingWaits = std::move(trial);

            markerCoverage.erase(candidate);
            markerCoverage[first].insert(adopted.begin(), adopted.end());
            // The discharge moves with the coverage it answers for.
            if (auto moved = finalOwnership.find(candidate); moved != finalOwnership.end()) {
                for (const auto& [frame, covered] : moved->second)
                    finalOwnership[first][frame].insert(covered.begin(), covered.end());
                finalOwnership.erase(candidate);
            }
            return true;
        };

        // A pure WAR may reuse the preceding mandatory RAW marker when that marker's dscnt is
        // exactly unchanged.
        for (bool merged = true; merged;) {
            merged = false;
            const std::vector<const StinkyInstruction*> ordered = inProgramOrder(markers);
            for (size_t candidateIndex = 0; candidateIndex < ordered.size() && !merged;
                 ++candidateIndex) {
                const StinkyInstruction* candidate = ordered[candidateIndex];
                auto coverage = markerCoverage.find(candidate);
                if (coverage == markerCoverage.end() ||
                    hazardKinds(coverage->second) != HazardKinds{GirHazardKind::WAR})
                    continue;
                for (size_t firstIndex = candidateIndex; firstIndex-- > 0;) {
                    const StinkyInstruction* first = ordered[firstIndex];
                    if (first->getParent() != candidate->getParent()) break;
                    if (!mandatoryRawMarkers.count(first)) continue;
                    merged = tryMergeInto(first, candidate);
                    break;
                }
            }
        }

        // Phase 3b: plan waits against the still-virtual fence set. Tensor RAW ownership without a
        // tensor wait publishes no new completion, so drop that ownership. If the marker then owns
        // nothing else, retire it and close the fence cut again: another hazard that happened to
        // rely on this marker then receives its own marker and counter wait. Fence placement and
        // wait ownership therefore reach one fixpoint before IR materialization.
        bool waitAwareShrinkConverged = false;
        const size_t markerBound = position.size();
        Markers waitRetiredMarkers;
        waitcnt::WaitInsertionPlan finalVirtualWaits;
        // Kinds, what RAWs a marker owns, and the cross-agent RAW necessity check are shared
        // between the Phase 3b shrink and its post-convergence check so the two cannot disagree.
        const auto ownedKinds = [&](const StinkyInstruction* fence) {
            auto covered = markerCoverage.find(fence);
            return covered == markerCoverage.end() ? HazardKinds{} : hazardKinds(covered->second);
        };
        const auto owns = [&](const StinkyInstruction* fence, const auto& which) {
            auto covered = markerCoverage.find(fence);
            return covered != markerCoverage.end() &&
                   std::any_of(covered->second.begin(), covered->second.end(),
                               [&](const GirFrameHazard* hazard) { return which(*hazard); });
        };
        // Drops the hazards from the marker's coverage and from the per-frame discharge.
        const auto disown = [&](const StinkyInstruction* fence, const auto& which) {
            const auto eraseFrom = [&](HazardClasses& owned) {
                for (auto it = owned.begin(); it != owned.end();)
                    it = which(**it) ? owned.erase(it) : std::next(it);
            };
            if (auto covered = markerCoverage.find(fence); covered != markerCoverage.end())
                eraseFrom(covered->second);
            auto owned = finalOwnership.find(fence);
            if (owned == finalOwnership.end()) return;
            for (auto it = owned->second.begin(); it != owned->second.end();) {
                eraseFrom(it->second);
                it = it->second.empty() ? owned->second.erase(it) : std::next(it);
            }
            if (owned->second.empty()) finalOwnership.erase(owned);
        };
        const auto planWithout = [&](const StinkyInstruction* fence) -> const auto& {
            Markers without = markers;
            without.erase(fence);
            return coverageCache.update(without);
        };
        // A cross-agent tensor RAW of this marker that no other barrier covers on every path.
        const auto hasEssentialTensorRawBarrier = [&](const StinkyInstruction* fence) {
            auto covered = markerCoverage.find(fence);
            if (covered == markerCoverage.end()) return false;
            const GirPlanFenceCoverage& others = planWithout(fence);
            for (size_t h = 0; h < hazards.hazards.size(); ++h) {
                const GirFrameHazard& hazard = hazards.hazards[h];
                if (!hazard.crossAgent || !isTensorRaw(hazard)) continue;
                if (!coversHazard(covered->second, hazard)) continue;
                if (others.byHazard[h].hasUnfencedPath) return true;
            }
            return false;
        };
        // An LDS RAW with no dscnt wait here was retired at an earlier fence: a later read of
        // storage whose store a nearer read already waited for. Drop it only when the other
        // fences cover every path of the hazard; otherwise it stays and the final check aborts.
        const auto dropFencedLdsRaw = [&](const StinkyInstruction* fence) {
            const GirPlanFenceCoverage& others = planWithout(fence);
            HazardClasses fenced;
            for (size_t h = 0; h < hazards.hazards.size(); ++h) {
                const GirHazardFenceCover& cover = others.byHazard[h];
                if (isLdsRaw(hazards.hazards[h]) && cover.hasHazardPath && !cover.hasUnfencedPath)
                    fenced.insert(&hazards.hazards[h]);
            }
            disown(fence, [&](const GirFrameHazard& hazard) { return fenced.count(&hazard) != 0; });
        };
        for (size_t round = 0; round <= markerBound; ++round) {
            waitcnt::WaitInsertionPlan virtualWaits =
                standingWaits ? *std::exchange(standingWaits, std::nullopt) : waitsAsPlanned();

            bool removed = false;
            for (const StinkyInstruction* candidate : inProgramOrder(markers)) {
                auto wait =
                    virtualWaits.anchorWaits.find(const_cast<StinkyInstruction*>(candidate));
                const bool hasTensorWait =
                    wait != virtualWaits.anchorWaits.end() &&
                    wait->second.tensorCount != waitcnt::WaitCountSpec::kUnused;

                const bool hasDsWait = wait != virtualWaits.anchorWaits.end() &&
                                       wait->second.dsCount != waitcnt::WaitCountSpec::kUnused;
                if (!hasDsWait && owns(candidate, isLdsRaw)) dropFencedLdsRaw(candidate);

                // A marker that still owns LDS RAWs keeps them, with their dscnt wait, and so stays
                // a fence when its tensor RAWs go.
                //
                // Only drop a tensor RAW when another barrier still covers every cross-agent one
                // this marker owns: a bare tensor wait relaxes tensorcnt without synchronizing
                // waves across the workgroup.
                const bool dropsUnwaitedRaw = !hasTensorWait && owns(candidate, isTensorRaw) &&
                                              !hasEssentialTensorRawBarrier(candidate);
                if (dropsUnwaitedRaw) {
                    auto covered = markerCoverage.find(candidate);
                    if (covered != markerCoverage.end()) {
                        // This marker owns no wait of its own because a DEEPER wait at an earlier
                        // fence already retires its producer -- so that fence is what makes this
                        // RAW safe, and it kills this storage as surely as its own. Hand the
                        // hazards over instead of dropping them: a fence that kills two hazards
                        // has to name both tokens, and forgetting one leaves its storage unfenced.
                        const StinkyInstruction* heir = nullptr;
                        for (const StinkyInstruction* earlier : inProgramOrder(markers)) {
                            if (earlier == candidate) break;
                            if (earlier->getParent() != candidate->getParent()) continue;
                            auto earlierWait = virtualWaits.anchorWaits.find(
                                const_cast<StinkyInstruction*>(earlier));
                            if (earlierWait != virtualWaits.anchorWaits.end() &&
                                earlierWait->second.tensorCount != waitcnt::WaitCountSpec::kUnused)
                                heir = earlier;
                        }
                        if (heir != nullptr) {
                            for (const GirFrameHazard* hazard : covered->second)
                                if (isTensorRaw(*hazard)) markerCoverage[heir].insert(hazard);
                            if (auto moved = finalOwnership.find(candidate);
                                moved != finalOwnership.end())
                                for (const auto& [frame, owned] : moved->second)
                                    for (const GirFrameHazard* hazard : owned)
                                        if (isTensorRaw(*hazard))
                                            finalOwnership[heir][frame].insert(hazard);
                        }
                        disown(candidate, isTensorRaw);
                    }
                }
                const bool retiresUnwaitedRaw = dropsUnwaitedRaw &&
                                                !waitRetiredMarkers.count(candidate) &&
                                                !owns(candidate, isLdsRaw);
                if (!retiresUnwaitedRaw && !ownedKinds(candidate).empty()) continue;

                markers.erase(candidate);
                markerCoverage.erase(candidate);
                finalOwnership.erase(candidate);
                waitRetiredMarkers.insert(candidate);
                removed = true;
                break;
            }
            if (removed) {
                closeFenceCut();
                for (const StinkyInstruction* retired : waitRetiredMarkers) {
                    if (!markers.count(retired)) continue;
                    auto covered = markerCoverage.find(retired);
                    if (covered == markerCoverage.end()) continue;
                    disown(retired, isTensorRaw);
                    if (covered->second.empty()) {
                        markerCoverage.erase(covered);
                        finalOwnership.erase(retired);
                        markers.erase(retired);
                    }
                }
                continue;
            }

            finalVirtualWaits = std::move(virtualWaits);
            waitAwareShrinkConverged = true;
            break;
        }
        if (!waitAwareShrinkConverged)
            STINKY_UNREACHABLE("GirFencePlacementPass wait-aware shrink failed to converge");

        for (const auto& [marker, coverage] : markerCoverage) {
            auto wait = finalVirtualWaits.anchorWaits.find(const_cast<StinkyInstruction*>(marker));
            const bool hasWait = wait != finalVirtualWaits.anchorWaits.end();
            if (owns(marker, isTensorRaw) &&
                (!hasWait || wait->second.tensorCount == waitcnt::WaitCountSpec::kUnused) &&
                !hasEssentialTensorRawBarrier(marker))
                STINKY_UNREACHABLE("GirFencePlacementPass stamped RAW without a tensorcnt");
            if (owns(marker, isLdsRaw) &&
                (!hasWait || wait->second.dsCount == waitcnt::WaitCountSpec::kUnused))
                STINKY_UNREACHABLE("GirFencePlacementPass stamped LDS RAW without a dscnt");
        }

        // A pure WAR marker is movable toward the write it guards: a tensor fill, or a DS store
        // into LDS the epilogue reuses. If the next WAR-owning marker in the same block has no LDS
        // write before it, Phase 3 must have removed the earlier one. Keeping both would add an
        // earlier dscnt/barrier without ordering any extra write.
        for (BasicBlock& block : function) {
            const StinkyInstruction* earlierPureWar = nullptr;
            bool ldsWritten = false;
            for (IRBase& node : block) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (!inst) continue;
                if (markers.count(inst)) {
                    const HazardKinds kinds = hazardKinds(markerCoverage.at(inst));
                    if (kinds.contains(GirHazardKind::WAR)) {
                        if (earlierPureWar && !ldsWritten)
                            STINKY_UNREACHABLE("GirFencePlacementPass left mergeable WAR barriers");
                        earlierPureWar = kinds.size() == 1
                                             ? inst
                                             : static_cast<const StinkyInstruction*>(nullptr);
                        ldsWritten = false;
                    }
                }
                if (isTensorLoad(*inst) || isDSWrite(*inst)) ldsWritten = true;
            }
        }

        // A marker is placed at a deadline; what it DISCHARGES is decided only once the fence
        // set is final. Replay the materialization dataflow over it: a hazard is answered by the
        // first fence its liveness reaches that was placed for that same written generation.
        {
            // Gate the kill on what each marker was PLACED for on the current frame, not on
            // `markerCoverage` (widened by the phase-0 path-query seed) and not flattened across
            // frames (which would let an earlier marker in a ring >= 2 loop borrow another frame's
            // storage class and steal hazards from a later marker in the same block).
            const FenceDischarge placedFor = finalOwnership;
            const std::vector<Live> in =
                solve(cfg, hazards, index, markers, markerCoverage, &placedFor);
            finalOwnership.clear();
            for (size_t n = 0; n < cfg.nodes.size(); ++n)
                transfer(
                    cfg.nodes[n], cfg.body[n], hazards, index, in[n], markers, markerCoverage,
                    &placedFor, [](size_t, size_t) {},
                    [&](const StinkyInstruction* fence, size_t h) {
                        // Filed under the frame the CONSUMER reads in: that is the storage the
                        // query at the fence's block is asking about.
                        finalOwnership[fence][hazards.hazards[h].consumerFrame].insert(
                            &hazards.hazards[h]);
                    });
        }

        // A workgroup barrier is a rendezvous, so it cannot stand where only some agents arrive.
        // Lowering branches a conditionally-issued movement over itself, and the solver picks a
        // slot per asm block, so a cut whose deadline is that movement lands inside the seam --
        // half the waves then signal once more per trip than the rest. The GIR block is the unit:
        // move such a fence ahead of the branch that does the skipping. Nothing but that branch
        // is crossed, so the cut is the same one, taken a step earlier.
        const auto rendezvous = [&](const StinkyInstruction* target) -> StinkyInstruction* {
            auto* marker = const_cast<StinkyInstruction*>(target);
            BasicBlock* source = frames.girSkipSource(marker->getParent());
            if (!source) return marker;
            // The FIRST branch: everything after it is already on one arm.
            StinkyInstruction* branch = nullptr;
            for (IRBase& node : *source)
                if (auto* inst = dyn_cast<StinkyInstruction>(&node))
                    if (isBranch(*inst)) {
                        branch = inst;
                        break;
                    }
            // An arm that cannot hoist ABORTS: returning the marker leaves the barrier where only
            // some agents reach it, which hangs.
            if (!branch)
                STINKY_UNREACHABLE(("GirFencePlacementPass: skip source '" + source->getLabel() +
                                    "' forks in the CFG but has no branch")
                                       .c_str());
            // Only the skipped seam's own prefix may be passed over, and only if it moves no
            // memory; anything else would be a different cut, not the same one placed earlier.
            for (IRBase& node : *marker->getParent()) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (!inst || inst == marker) break;
                if (counterOfProducer(*inst) != Counter::None)
                    STINKY_UNREACHABLE(("GirFencePlacementPass: skippable seam '" +
                                        marker->getParent()->getLabel() +
                                        "' moves memory before the fence, so the fence cannot be "
                                        "hoisted out of it")
                                           .c_str());
            }
            return branch;
        };
        // The same rule for the branches the producer says only some agents take: the fence stands
        // ahead of the outermost one whose region holds it.
        const auto aheadOfDivergence = [&](const StinkyInstruction* target,
                                           StinkyInstruction* marker) -> StinkyInstruction* {
            // Memory without action data has no hazards to go by, so it counts as covered.
            const auto covers = [&](const StinkyInstruction* producer) {
                if (!producer->getModifier<GirActionData>()) return true;
                const auto& byFrame = finalOwnership[target];
                return std::any_of(byFrame.begin(), byFrame.end(), [&](const auto& entry) {
                    return std::any_of(
                        entry.second.begin(), entry.second.end(),
                        [&](const GirFrameHazard* h) { return h->producer == producer; });
                });
            };
            while (const GirDivergentRegion* region =
                       frames.divergentRegionOf(marker->getParent())) {
                const std::string where =
                    "the divergent branch of '" + region->source->getLabel() + "'";
                // The agents take the branch on different trips, and only meet again past the loop.
                if (region->blocks.contains(region->source))
                    STINKY_UNREACHABLE(("GirFencePlacementPass: a fence falls behind " + where +
                                        ", which lies in a loop that agents leave on different "
                                        "trips")
                                           .c_str());
                // A fence ahead of the branch does not order what the region moves before `marker`,
                // so none of that may be what the fence is there for.
                std::unordered_set<const BasicBlock*> seen;
                std::vector<const BasicBlock*> work{marker->getParent()};
                while (!work.empty()) {
                    const BasicBlock* block = work.back();
                    work.pop_back();
                    for (const IRBase& node : *block) {
                        const auto* inst = dyn_cast<StinkyInstruction>(&node);
                        if (inst == marker) break;
                        if (inst && counterOfProducer(*inst) != Counter::None && covers(inst))
                            STINKY_UNREACHABLE(
                                ("GirFencePlacementPass: memory moves between " + where +
                                 " and the fence, so the fence cannot be hoisted ahead of it")
                                    .c_str());
                    }
                    for (const BasicBlock* predecessor : block->getPredecessors())
                        if (region->blocks.contains(predecessor) && seen.insert(predecessor).second)
                            work.push_back(predecessor);
                }
                StinkyInstruction* branch = nullptr;
                for (IRBase& node : *region->source)
                    if (auto* inst = dyn_cast<StinkyInstruction>(&node))
                        if (isBranch(*inst)) branch = inst;
                if (!branch)
                    STINKY_UNREACHABLE(("GirFencePlacementPass: no branch ends '" +
                                        region->source->getLabel() + "'")
                                           .c_str());
                marker = branch;
            }
            return marker;
        };

        // Agents that swap an LDS address on one arm have the generation move on at the branch, so
        // the block a fence is hoisted to can run under other frames than the one it was placed in.
        // File what the fence covers under the frames that lead to its consumers from there. That
        // leaves out a consumer the fence never led to, such as one in the other copy of a cloned
        // loop, which has fences of its own.
        const auto refile = [&](const StinkyInstruction* target, const BasicBlock* source) {
            std::map<GirFrame, GirFrameHazards> byFrame;
            for (const auto& [frame, covered] : finalOwnership[target])
                for (const GirFrameHazard* hazard : covered) {
                    bool filed = false, ledTo = false;
                    std::set<size_t> seen;
                    std::vector<size_t> work;
                    const auto consumer =
                        cfg.id.find(Node{hazard->consumer->getParent(), hazard->consumerFrame});
                    if (consumer != cfg.id.end()) work.push_back(consumer->second);
                    while (!work.empty()) {
                        const size_t node = work.back();
                        work.pop_back();
                        if (!seen.insert(node).second) continue;
                        ledTo |= cfg.nodes[node].block == target->getParent();
                        if (cfg.nodes[node].block == source) {
                            byFrame[cfg.nodes[node].frame].insert(hazard);
                            filed = true;
                        } else {
                            work.insert(work.end(), cfg.preds[node].begin(), cfg.preds[node].end());
                        }
                    }
                    if (ledTo && !filed)
                        STINKY_UNREACHABLE(("GirFencePlacementPass: a fence hoisted to '" +
                                            source->getLabel() +
                                            "' no longer leads to a consumer it covers")
                                               .c_str());
                }
            finalOwnership[target] = std::move(byFrame);
        };

        // Phase 4: and only now does the plan become instructions.
        const size_t placed = markers.size();
        const size_t erased = 0;
        std::unordered_map<StinkyInstruction*, StinkyInstruction*> rendezvousWait;
        std::map<StinkyInstruction*, HazardKinds, std::less<StinkyInstruction*>> waitKinds;
        for (const StinkyInstruction* target : inProgramOrder(markers)) {
            auto* seam = rendezvous(target);
            auto* anchor = aheadOfDivergence(target, seam);
            if (anchor->getParent() != seam->getParent()) refile(target, anchor->getParent());
            // Two seams of one GIR block answer at the same branch; that is one rendezvous, and a
            // second signal there would reintroduce the count every agent has to match.
            StinkyInstruction* wait = rendezvousWait[anchor];
            if (!wait) {
                AsmIRBuilder builder(*anchor->getParent(), archId);
                StinkyInstruction* signal = builder.create(signalDesc, anchor);
                signal->addSrcReg(StinkyRegister(kWorkgroupBarrierId));
                wait = builder.create(waitDesc, anchor);
                wait->addSrcReg(StinkyRegister(kWorkgroupBarrierId));
                rendezvousWait[anchor] = wait;
            }
            auto covered = markerCoverage.find(target);
            if (covered == markerCoverage.end() || covered->second.empty())
                STINKY_UNREACHABLE("GirFencePlacementPass: barrier has no hazard-kind stamp");
            waitKinds[wait].merge(hazardKinds(covered->second));
            // One entry per fence. Both halves answer for the same cut, so a consumer that holds
            // either one reaches it through the signal/wait pairing it already knows.
            auto owned = finalOwnership.find(target);
            if (owned == finalOwnership.end() || owned->second.empty())
                STINKY_UNREACHABLE("GirFencePlacementPass: barrier covers no hazard");
            for (const auto& [frame, covered] : owned->second)
                for (const GirFrameHazard* hazard : covered)
                    fenceCoverage->add(wait, frame, *hazard);
        }
        // Stamped once the merge is settled: a shared rendezvous answers for every cut on it.
        for (auto& [wait, kinds] : waitKinds)
            wait->addModifier<CommentData>(CommentData{fenceStamp(kinds)});
        verifyClonedLoopBarrierLockstep(frames, *fenceCoverage);
        function.setStructMetaData<GirFenceCoverage>(kGirFenceCoverageKey, fenceCoverage);

        if (placed == 0 && erased == 0) return PreservedAnalyses::all();
        AM.invalidate(function, preserveCFGAnalyses());
        return preserveCFGAnalyses();
    }
};

char GirFencePlacementPass::ID = 0;
}  // namespace

namespace stinkytofu {
GirRawPlacementPlan computeGirRawPlacementPlan(Function& function,
                                               const GirFrameAnalysis::Result& frames,
                                               const GirFrameHazardAnalysis::Result& hazards,
                                               int wmmaLead) {
    const FrameCFG cfg = buildFrameCFG(function, frames);
    if (cfg.nodes.empty()) return {};
    return rawMarkers(cfg, hazards, std::max(0, wmmaLead));
}

std::unique_ptr<Pass> createGirFencePlacementPass() {
    return std::make_unique<GirFencePlacementPass>();
}
}  // namespace stinkytofu
