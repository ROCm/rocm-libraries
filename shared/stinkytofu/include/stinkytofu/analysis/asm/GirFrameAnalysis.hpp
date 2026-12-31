/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/core/AnalysisManager.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"

namespace stinkytofu {
struct StinkyInstruction;

//: Identifies the blob; NOT a version. The frontend that writes a contract and this parser ship
//: together, so a mismatch is a build error rather than something to negotiate.
inline constexpr const char* kGirFrameContractMarker = "gir-frame-contract";

enum class GirHazardKind : uint8_t { RAW, WAR, WAW };

struct GirGenerationSpec {
    int id = -1;
    int ring = 1;
    int entry = 0;
};

struct GirAccessSpec {
    uint64_t actionId = 0;
    bool isWrite = false;
    int genId = -1;
    int ring = 1;
    int gdelta = 0;
    int absoluteGeneration = -1;
    bool crossAgent = false;
    // The storage this touch names: one id per (operand, region) pair, assigned by the producer.
    int operand = -1;
};

struct GirFrameIncomingSpec {
    uint64_t destinationAction = 0;
    uint64_t sourceAction = 0;
    int genId = -1;
    int value = 0;
    bool relative = false;
};

struct GirActionSpec {
    uint64_t id = 0;
    uint64_t anchorAction = 0;
    GirActionKind kind = GirActionKind::Other;
    std::vector<size_t> accesses;
};

/// An edge is takeable only when `genId` carries one of `values`.  The mirror of
/// `GirFrameIncomingSpec`: incoming ASSIGNS a phase on an edge, this CONSTRAINS one, so a guard
/// generation can refuse the arms that cannot reach a successor.  Absence constrains nothing.
struct GirFrameRequiresSpec {
    uint64_t destinationAction = 0;
    uint64_t sourceAction = 0;
    int genId = -1;
    std::vector<int> values;
};

/// A GIR CFG edge between two anchors, as the `edge` record states it: `destinationAction` is
/// entered from `sourceAction`, crossing a back edge when `back`. A contract that states any edge
/// states all of them, and a physical transition it does not name is fatal (GirFrameEdgeCheckPass).
struct GirFrameEdgeSpec {
    uint64_t sourceAction = 0;
    uint64_t destinationAction = 0;
    bool back = false;
};

/// The phase `genId` has on the text path into the block of `anchorAction`, as the `text` record
/// states it. Paths can enter a block with different phases, but a memory token is one number, so
/// the producer chose one path to number the buffers along, the order the code is written in.
/// Only the lowering to memory tokens (GirLowerToMemTokenPass) reads it.
struct GirFrameTextSpec {
    uint64_t anchorAction = 0;
    int genId = -1;
    int phase = 0;
};

struct GirFrameContract {
    //: Whether a contract was supplied at all, as opposed to one that supplied no facts.
    bool loaded = false;
    std::map<int, GirGenerationSpec> generations;
    std::map<uint64_t, GirActionSpec> actions;
    std::vector<GirAccessSpec> accesses;
    std::vector<GirFrameIncomingSpec> incomings;
    std::vector<GirFrameRequiresSpec> requires_;
    std::vector<GirFrameEdgeSpec> cfgEdges;
    std::vector<GirFrameTextSpec> texts;
    /// The labels that branches only some agents of a workgroup take jump to. Only the producer can
    /// tell such a branch from one the whole workgroup takes together.
    std::vector<std::string> divergentLabels;
};

/// The blocks only some agents run after the divergent branch that ends `source`: both of its arms,
/// up to the first block every agent reaches again.
struct GirDivergentRegion {
    BasicBlock* source = nullptr;
    std::unordered_set<const BasicBlock*> blocks;
};

/// A `gir.frame_contract` metadata blob, for hand-written `.stir` tests. `text` is the body
/// without its braces. Null on a malformed or unknown record rather than a contract that silently
/// says less than its author wrote.
STINKYTOFU_EXPORT std::shared_ptr<const GirFrameContract> parseGirFrameContract(
    std::string_view text, std::string* error = nullptr);

/// A producer's contract as the module holds it. Handing one over declares it, even with no
/// record at all: a region whose accesses are all absolute needs no generation and no `incoming`.
STINKYTOFU_EXPORT std::shared_ptr<const GirFrameContract> declareGirFrameContract(
    GirFrameContract contract);

/// For a pass that copied blocks under new labels, `copyOf` giving the copy's label for each
/// original: a branch to the copy of a divergent label parts the agents as well, so name the copy
/// in `function`'s contract too. Does nothing without a contract.
STINKYTOFU_EXPORT void nameCopiedDivergentLabels(Function& function,
                                                 const std::map<std::string, std::string>& copyOf);

struct GirFrame {
    std::vector<std::pair<int, int>> phases;

    int phaseOf(int genId) const;
    void setPhase(int genId, int phase);

    bool operator==(const GirFrame&) const = default;
    bool operator<(const GirFrame& other) const {
        return phases < other.phases;
    }
};

struct GirFrameHash {
    size_t operator()(const GirFrame& frame) const;
};

struct GirFrameNode {
    BasicBlock* block = nullptr;
    GirFrame frame;
    uint64_t incomingAction = 0;

    bool operator==(const GirFrameNode&) const = default;
};

struct GirFrameNodeHash {
    size_t operator()(const GirFrameNode& node) const;
};

/// Frame-graph successors, iterated in INSERTION order; the fill walks blocks in program order.
/// Hashing on the block address let the heap decide it, and with it every tie downstream.
class GirFrameEdges {
   public:
    using Entry = std::pair<GirFrameNode, std::vector<GirFrameNode>>;
    using const_iterator = std::vector<Entry>::const_iterator;

    std::vector<GirFrameNode>& operator[](const GirFrameNode& node) {
        auto [slot, fresh] = index.try_emplace(node, entries.size());
        if (fresh) entries.emplace_back(node, std::vector<GirFrameNode>{});
        return entries[slot->second].second;
    }

    const_iterator find(const GirFrameNode& node) const {
        auto slot = index.find(node);
        return slot == index.end() ? entries.end() : entries.begin() + slot->second;
    }

    const_iterator begin() const {
        return entries.begin();
    }
    const_iterator end() const {
        return entries.end();
    }
    size_t size() const {
        return entries.size();
    }

   private:
    std::vector<Entry> entries;
    std::unordered_map<GirFrameNode, size_t, GirFrameNodeHash> index;
};

struct GirAccessOccurrence {
    StinkyInstruction* inst = nullptr;
    size_t instructionIndex = 0;
    size_t accessIndex = 0;
    GirFrame frame;
    int storage = 0;
    /// Stable construction order within the function. Pointer values are identity only and must
    /// never decide hazard or fence order.
    size_t occurrenceOrder = 0;
};

/// Physical realizations of a single logical GIR loop (e.g. wave-specialized loop clones sharing
/// one GIR anchor). Each realization lists its loop body blocks in deterministic RPO from its
/// header so passes can check cross-clone invariants such as workgroup barrier lockstep.
struct GirClonedLoopGroup {
    uint64_t anchor = 0;
    std::vector<std::vector<BasicBlock*>> realizations;
};

struct GirFrameAnalysis {
    STINKYTOFU_ANALYSIS_KEY("GirFrameAnalysis")

    class Result {
       public:
        GirFrameContract contract;
        std::unordered_map<uint64_t, std::vector<StinkyInstruction*>> actionInstructions;
        std::unordered_map<BasicBlock*, std::vector<GirFrame>> blockFrames;
        GirFrameEdges edges;
        std::vector<GirAccessOccurrence> occurrences;
        std::set<std::pair<const BasicBlock*, const BasicBlock*>> backEdges;
        /// Which GIR block an asm block lowered from, named by its canonical anchor action.
        /// Lowering may split one GIR block across several asm blocks -- a conditionally-issued
        /// movement branches over itself -- and those seams are not frame-graph distance.
        std::unordered_map<const BasicBlock*, uint64_t> girBlockOf;
        /// The ring each storage id belongs to: `GirAccessSpec::operand`, the first half of the
        /// `(operand, generation)` key that named the slot. Two storages share a ring iff they are
        /// slots of one operand's LDS buffer set.
        std::unordered_map<int, int> storageRing;
        /// Groups of two or more pairwise-disjoint loops whose headers lowered from the same GIR
        /// block anchor. Ordered deterministically by function block order.
        std::vector<GirClonedLoopGroup> clonedLoopGroups;
        /// One per branch to one of the contract's `divergentLabels`, in program order.
        std::vector<GirDivergentRegion> divergentRegions;

        bool empty() const {
            return !contract.loaded;
        }
        bool isBackEdge(const BasicBlock* from, const BasicBlock* to) const;
        /// Whether \p from -> \p to stays within one GIR block, so a hazard must not age over it.
        bool insideOneGirBlock(const BasicBlock* from, const BasicBlock* to) const;
        /// Same question asked of NODES. `girBlockOf` only answers for a block that carries an
        /// action, and `CFGBuilderPass` splits one GIR block at every branch, so the action-less
        /// pieces have no entry of their own. A node does: `advanceNode` carries `incomingAction`
        /// through them unchanged, so it names the GIR block the path is still inside -- and at a
        /// JOIN the same block is simply two nodes, which a per-block label can never express.
        bool insideOneGirBlock(const GirFrameNode& from, const GirFrameNode& to) const;
        /// The GIR block this node is in, or empty when no action has named one yet.
        std::optional<uint64_t> girBlockOfNode(const GirFrameNode& node) const;
        /// The block whose branch skips \p block from inside the same GIR block, or null when
        /// every agent that enters that GIR block runs \p block. A conditionally-issued movement
        /// branches over itself, so its seam is a place only some agents reach.
        BasicBlock* girSkipSource(const BasicBlock* block) const;
        /// The region of a divergent branch that holds \p block, or null when every agent that
        /// reaches it runs it. Regions can nest, so the source can lie in another one.
        const GirDivergentRegion* divergentRegionOf(const BasicBlock* block) const;
        const std::vector<GirFrame>& frames(const BasicBlock* block) const;
    };

    // Exported per-member, not on the struct: STINKYTOFU_ANALYSIS_KEY already marks Key
    // dllexport, which MSVC rejects inside an exported class.
    STINKYTOFU_EXPORT static Result run(Function& function, AnalysisManager& AM);
};

/// The GIR actions a block's instructions realize, in program order, and the anchors they hang
/// from.
struct GirBlockActions {
    std::vector<uint64_t> actions;
    std::set<uint64_t> anchors;

    bool realizes(uint64_t action) const {
        return std::find(actions.begin(), actions.end(), action) != actions.end();
    }
};

/// What each block of \p function realizes, read off its instructions' `GirActionData`. A block
/// that realizes nothing has an empty entry.
STINKYTOFU_EXPORT std::unordered_map<const BasicBlock*, GirBlockActions> girBlockActions(
    Function& function);

/// `(source anchor, destination anchor, crosses a back edge)`, in the internal action numbering.
using GirAnchorTransition = std::tuple<uint64_t, uint64_t, bool>;

/// Every anchor-to-anchor transition of \p function's physical CFG, walking through blocks that
/// carry no anchor. Staying in one anchor without a back edge continues the same GIR block, unless
/// the block entered realizes the anchor action itself: then the GIR block starts over, which is a
/// second physical copy of it.
STINKYTOFU_EXPORT std::set<GirAnchorTransition> girAnchorTransitions(
    Function& function, const GirFrameAnalysis::Result& frames);

struct GirFrameHazard {
    GirHazardKind kind = GirHazardKind::RAW;
    StinkyInstruction* producer = nullptr;
    StinkyInstruction* consumer = nullptr;
    // No cached block: it is always `producer->getParent()` / `consumer->getParent()`, and a copy
    // could only ever differ by being the stale one. The in-block INDEX is kept -- that one is not
    // cheap to recompute.
    size_t producerIndex = 0;
    size_t consumerIndex = 0;
    GirFrame producerFrame;
    GirFrame consumerFrame;
    // Frame-graph NODES traversed between the two occurrences, not generations: 0 means one
    // execution of the pair in one node, >=1 means another node was entered -- which is a later
    // trip only when both ends sit in the same block.
    int gap = 0;
    bool crossAgent = false;
    uint64_t producerAction = 0;
    uint64_t consumerAction = 0;
    // The concrete LDS slot both ends touch (`GirAccessOccurrence::storage`).
    int storage = -1;
    size_t producerOrder = 0;
    size_t consumerOrder = 0;
};

struct GirFrameHazardLess {
    bool operator()(const GirFrameHazard& lhs, const GirFrameHazard& rhs) const {
        return std::tie(lhs.producerAction, lhs.consumerAction, lhs.kind, lhs.producerFrame,
                        lhs.consumerFrame, lhs.producerIndex, lhs.consumerIndex, lhs.gap,
                        lhs.storage, lhs.crossAgent, lhs.producerOrder, lhs.consumerOrder) <
               std::tie(rhs.producerAction, rhs.consumerAction, rhs.kind, rhs.producerFrame,
                        rhs.consumerFrame, rhs.producerIndex, rhs.consumerIndex, rhs.gap,
                        rhs.storage, rhs.crossAgent, rhs.producerOrder, rhs.consumerOrder);
    }

    bool operator()(const GirFrameHazard* lhs, const GirFrameHazard* rhs) const {
        return operator()(*lhs, *rhs);
    }
};

struct GirHazardFenceOwner {
    StinkyInstruction* anchor = nullptr;
    GirFrameNode producerNode;
    GirFrameNode anchorNode;
    GirFrameNode consumerNode;
    int producerToAnchorGap = 0;
};

struct GirHazardFenceCover {
    std::vector<GirHazardFenceOwner> owners;
    bool hasHazardPath = false;
    bool hasUnfencedPath = false;
};

inline constexpr const char* kGirFenceCoverageKey = "gir.fence_coverage";

using GirFrameHazards = std::set<const GirFrameHazard*, GirFrameHazardLess>;

/// A fence distinguishes hazards by kind and slot, so one covered hazard answers for its class.
inline bool coversHazard(const GirFrameHazards& coverage, const GirFrameHazard& hazard) {
    return std::any_of(coverage.begin(), coverage.end(), [&](const GirFrameHazard* covered) {
        return covered->kind == hazard.kind && covered->storage == hazard.storage;
    });
}

/// Which hazards each materialized GIR fence covers, and on which frame. Placement is the only
/// thing that knows which hazards it placed a fence for, so it records them here and consumers
/// query instead of deriving ownership again -- the kinds give the fence stamp, the storages give
/// the memory tokens. Merging two fences unions their entries frame by frame.
struct STINKYTOFU_EXPORT GirFenceCoverage {
    /// Hazards are held BY VALUE: this outlives the hazard analysis that produced them, which
    /// placement invalidates before any consumer reads it.
    using Covered = std::vector<GirFrameHazard>;
    std::map<const StinkyInstruction*, std::map<GirFrame, Covered>> fences;

    void add(const StinkyInstruction* fence, const GirFrame& frame, const GirFrameHazard& hazard) {
        Covered& covered = fences[fence][frame];
        for (const GirFrameHazard& seen : covered)
            if (seen.kind == hazard.kind && seen.storage == hazard.storage) return;
        covered.push_back(hazard);
    }

    /// Hazards \p fence covers on \p frame, or nullptr when it covers none there.
    const Covered* on(const StinkyInstruction* fence, const GirFrame& frame) const {
        auto entry = fences.find(fence);
        if (entry == fences.end()) return nullptr;
        auto covered = entry->second.find(frame);
        return covered == entry->second.end() ? nullptr : &covered->second;
    }

    /// Fold \p from into \p into, as a barrier merge does to the fences it collapses.
    void merge(const StinkyInstruction* into, const StinkyInstruction* from) {
        auto source = fences.find(from);
        if (source == fences.end()) return;
        for (const auto& [frame, covered] : source->second)
            for (const GirFrameHazard& hazard : covered) add(into, frame, hazard);
        fences.erase(from);
    }
};

struct GirFrameHazardAnalysis {
    STINKYTOFU_ANALYSIS_KEY("GirFrameHazardAnalysis")

    struct Result {
        std::vector<GirFrameHazard> hazards;

        bool empty() const {
            return hazards.empty();
        }
    };

    STINKYTOFU_EXPORT static Result run(Function& function, AnalysisManager& AM);
};

/// Fence coverage of every cross-agent hazard under one marker plan: for hazard `h`,
/// `byHazard[h]` names the fences covering it on each exact dynamic path, the frame each stands
/// on, and whether any path is left unfenced. Built in one walk so every consumer reads the same
/// answer instead of deriving ownership for itself.
struct STINKYTOFU_EXPORT GirPlanFenceCoverage {
    std::vector<GirHazardFenceCover> byHazard;
};

/// How near the nodes of a frame graph are to a target, counted in GIR blocks: what a walk asks to
/// leave out the paths that cannot arrive.
class STINKYTOFU_EXPORT GirFrameDistances {
   public:
    using Steps = std::unordered_map<GirFrameNode, int, GirFrameNodeHash>;

    explicit GirFrameDistances(const GirFrameAnalysis::Result& frames);

    /// The steps from each node to the nearest of \p targets. A node that reaches none has no
    /// entry.
    Steps to(const std::vector<GirFrameNode>& targets) const;

   private:
    std::unordered_map<GirFrameNode, std::vector<std::pair<GirFrameNode, int>>, GirFrameNodeHash>
        incoming;
};

STINKYTOFU_EXPORT GirPlanFenceCoverage buildGirPlanFenceCoverage(
    const GirFrameAnalysis::Result& frames, const GirFrameHazardAnalysis::Result& hazards,
    const std::function<bool(const StinkyInstruction&)>& alsoFences = {});

/// `buildGirPlanFenceCoverage` for a plan that changes a few marks at a time. A hazard's walk
/// reads only the marks in the blocks it enters, so its cover stands until one of those changes.
/// The IR, \p frames and \p hazards must not change while this object is alive.
class STINKYTOFU_EXPORT GirPlanFenceCoverageCache {
   public:
    GirPlanFenceCoverageCache(const GirFrameAnalysis::Result& frames,
                              const GirFrameHazardAnalysis::Result& hazards);
    ~GirPlanFenceCoverageCache();

    /// Coverage with exactly \p marked standing as extra fences. Valid until the next call.
    const GirPlanFenceCoverage& update(const std::set<const StinkyInstruction*>& marked);

   private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

/// One logical WAR path's local realizations around a split fence. Classification belongs to GIR
/// analysis; the Asm DAG only filters these lists to its current region and applies the edges.
struct GirFenceWindowPath {
    std::vector<StinkyInstruction*> precedingExactReads;
    std::vector<StinkyInstruction*> readsBeforeSignal;
    std::vector<StinkyInstruction*> readsAfterWait;
};

/// Alternate-frame WAR paths that a split fence must not cross, keyed by the signal that owns the
/// pair. Built on incoming program order alongside GirPlanFenceCoverage.
struct STINKYTOFU_EXPORT GirFenceWindowConstraints {
    std::map<StinkyInstruction*, std::vector<GirFenceWindowPath>> byAnchor;
};

STINKYTOFU_EXPORT GirFenceWindowConstraints buildGirFenceWindowConstraints(
    const GirFrameAnalysis::Result& frames, const GirFrameHazardAnalysis::Result& hazards,
    const GirPlanFenceCoverage& coverage);

}  // namespace stinkytofu
