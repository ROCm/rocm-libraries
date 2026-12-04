// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/ra/LiveRangeSplit.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/ir/asm/StinkyRegister.hpp"
#include "stinkytofu/ir/asm/ssa/StinkyOpOperand.hpp"
#include "stinkytofu/ir/asm/ssa/StinkySSAValue.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/transforms/asm/ExecMaskGrouping.hpp"
#include "stinkytofu/transforms/asm/ra/BankCostModel.hpp"

namespace stinkytofu {
namespace {

using ValueSet = std::unordered_set<SSAValueID>;

std::string valueName(SSAValueID id) {
    return "%" + std::to_string(id);
}

std::string blockName(const BasicBlock* block) {
    return "^" + block->getLabel();
}

/// "v20:35" for a run, the registers joined with '+' otherwise.
std::string registerList(RegType regClass, std::vector<uint32_t> indexes) {
    std::sort(indexes.begin(), indexes.end());
    const std::string prefix = regTypeToString(regClass);
    if (indexes.empty()) return prefix + "?";
    if (indexes.back() - indexes.front() + 1 == indexes.size()) {
        if (indexes.size() == 1) return prefix + std::to_string(indexes.front());
        return prefix + std::to_string(indexes.front()) + ":" + std::to_string(indexes.back());
    }
    std::string text;
    for (const uint32_t index : indexes) {
        if (!text.empty()) text += "+";
        text += prefix + std::to_string(index);
    }
    return text;
}

/// True when \p range is live anywhere in [start, end).
bool liveWithin(const LiveRange& range, SlotIndex start, SlotIndex end) {
    for (const LiveSegment& segment : range.segments()) {
        if (segment.start < end && segment.end > start) return true;
    }
    return false;
}

/// The one block where \p a and \p b are both live, or null when they meet in
/// several blocks or nowhere.
const BasicBlock* meetingBlock(const SplitFacts& facts, const LiveRange& a, const LiveRange& b) {
    const SSASlotIndexes& slots = facts.intervals.slots();
    const BasicBlock* where = nullptr;
    for (const LiveSegment& left : a.segments()) {
        for (const LiveSegment& right : b.segments()) {
            const SlotIndex start = std::max(left.start, right.start);
            const SlotIndex end = std::min(left.end, right.end);
            if (start >= end) continue;
            const BasicBlock* first = slots.blockAt(start);
            if (first == nullptr || first != slots.blockAt(end - 1)) return nullptr;
            if (where != nullptr && where != first) return nullptr;
            where = first;
        }
    }
    return where;
}

/// The one block where every blocker at \p base meets the member it blocks, or
/// null when they meet in several blocks, nowhere, or there are none.
const BasicBlock* blockersMeetIn(const SplitFacts& facts, const SplitAdvice::Base& base) {
    const BasicBlock* where = nullptr;
    for (const SplitAdvice::Blocker& blocker : base.blockers) {
        const BasicBlock* meeting = meetingBlock(facts, facts.intervals.rangeOf(blocker.member),
                                                 facts.intervals.rangeOf(blocker.value));
        if (meeting == nullptr || (where != nullptr && meeting != where)) return nullptr;
        where = meeting;
    }
    return where;
}

/// The first of \p block's trailing control transfers, where a copy at the end
/// of the block goes, or null when the block falls through and it goes last.
const StinkyInstruction* endAnchor(const BasicBlock& block) {
    const StinkyInstruction* anchor = nullptr;
    for (const IRBase& ir : block) {
        const auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr || isPseudoInst(inst)) continue;
        if (isControlTransfer(*inst) || isEndOfFunction(*inst)) {
            if (anchor == nullptr) anchor = inst;
        } else {
            anchor = nullptr;
        }
    }
    return anchor;
}

/// True when a copy before \p anchor, or at the end of \p block when it is
/// null, would land among the instructions an s_clause there covers.
///
/// A clause is taken to cover the next simm16 + 1 instructions, the larger of
/// the two readings of its count, and one naming no count the rest of the block.
bool insideClause(const BasicBlock& block, const StinkyInstruction* anchor) {
    std::vector<std::pair<size_t, size_t>> clauses;
    size_t position = 0;
    std::optional<size_t> copyAt;
    for (const IRBase& ir : block) {
        const auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr || isPseudoInst(inst)) continue;
        if (inst == anchor) copyAt = position;
        if (inst->getUnifiedOpcode() == GFX::s_clause) {
            size_t length = std::numeric_limits<size_t>::max() / 2;
            const std::vector<StinkyRegister>& srcs = inst->getSrcRegs();
            if (!srcs.empty() && srcs.front().dataType == StinkyRegister::Type::LiteralInt)
                length = static_cast<size_t>(srcs.front().getLiteralInt()) + 1;
            clauses.emplace_back(position, length);
        }
        ++position;
    }
    const size_t at = copyAt.value_or(position);
    for (const auto& [clause, length] : clauses) {
        if (clause < at && at <= clause + length) return true;
    }
    return false;
}

/// True when a copy before \p anchor, or at the end of \p block when it is
/// null, would directly follow an s_getpc_b64. The instruction after one takes
/// the PC it returns as its own address: a long branch's
/// `s_add_i32 sX, label, 4` counts the offset to its label from there.
bool followsGetpc(const BasicBlock& block, const StinkyInstruction* anchor) {
    const StinkyInstruction* previous = nullptr;
    for (const IRBase& ir : block) {
        const auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr || isPseudoInst(inst)) continue;
        if (inst == anchor) break;
        previous = inst;
    }
    return previous != nullptr && previous->getUnifiedOpcode() == GFX::s_getpc_b64;
}

/// Whether \p def's results can still be on their way when a later instruction
/// reads the register: a memory read, whose data comes back after it issues.
bool arrivesLater(const StinkyInstruction& def) {
    return isDSAccess(def) || isGlobalMemLoad(def) || isGlobalMemAtomic(def) ||
           isReturningAtomic(def) || isVmemTex(def);
}

/// Each merge's defined inputs, by the merge.
using MergeInputs = std::unordered_map<SSAValueID, std::vector<SSAValueID>>;

MergeInputs mergeInputsOf(const Function& function) {
    MergeInputs inputs;
    for (const BasicBlock& block : function) {
        for (const SSABlockArgument& argument : block.ssaArguments()) {
            if (argument.value == nullptr) continue;
            std::vector<SSAValueID>& list = inputs[argument.value->valueId()];
            for (const SSABlockIncoming& incoming : argument.incoming) {
                const StinkySSAValue* input =
                    incoming.use == nullptr ? nullptr : incoming.use->value();
                if (input != nullptr && !input->isUndefined()) list.push_back(input->valueId());
            }
        }
    }
    return inputs;
}

/// True when no memory read can have written \p merge: every definition that
/// reaches it, through other merges too, has its results there when it is done.
bool holdsNoLoad(const SSAArena& arena, const MergeInputs& inputs, SSAValueID merge) {
    std::vector<SSAValueID> work{merge};
    ValueSet seen{merge};
    while (!work.empty()) {
        const SSAValueID id = work.back();
        work.pop_back();
        const StinkySSAValue* value = arena.get(id);
        if (value == nullptr) return false;
        if (const StinkyInstruction* def = value->defOp()) {
            if (arrivesLater(*def)) return false;
            continue;
        }
        const auto found = inputs.find(id);
        if (found == inputs.end()) return false;
        for (const SSAValueID input : found->second) {
            if (seen.insert(input).second) work.push_back(input);
        }
    }
    return true;
}

/// True when \p value holds what its definition wrote by \p point in \p block.
///
/// Waits were placed before allocation, for the program's own reads, so a
/// load's result is covered only by coming after such a read: one earlier in
/// \p block, or one in a block that every path to \p block passes through. A
/// merge, which no instruction defines, has arrived when no load reaches it
/// through \p merges; otherwise it needs such a read too, as a live-in does.
bool hasArrived(const SplitFacts& facts, const MergeInputs& merges, const StinkySSAValue& value,
                const BasicBlock& block, SlotIndex point) {
    const StinkyInstruction* def = value.defOp();
    if (def != nullptr ? !arrivesLater(*def)
                       : holdsNoLoad(facts.function.ssaArena(), merges, value.valueId()))
        return true;
    const SSASlotIndexes& slots = facts.intervals.slots();
    for (const StinkyOpOperand* use : value.uses()) {
        const StinkyInstruction* reader = use->owner();
        if (reader == nullptr) continue;
        const BasicBlock* home = reader->getParentBlock();
        if (home == nullptr) continue;
        if (home == &block) {
            if (slots.useSlot(reader) < point) return true;
            continue;
        }
        if (dominates(facts.dominance, home, &block)) return true;
    }
    return false;
}

/// The first block that ends with EXEC narrowed, or null. A copy moves only
/// the lanes EXEC enables, and past such a block nothing says which they are.
const BasicBlock* blockEndingNarrowed(const Function& function) {
    const uint32_t wavefrontSize = wavefrontSizeOf(function);
    for (const BasicBlock& block : function) {
        bool unmatched = false;
        (void)execMaskedInstructions(block, wavefrontSize, &unmatched);
        if (unmatched) return &block;
    }
    return nullptr;
}

/// What issuedUnderNarrowExec found in each block a plan has asked about.
using MaskedByBlock =
    std::unordered_map<const BasicBlock*, std::unordered_set<const StinkyInstruction*>>;

/// blockEndingNarrowed(\p function), worked out the first time a plan asks, so
/// one plan's merge and local splits walk the function for it once.
class NarrowedBlock {
   public:
    explicit NarrowedBlock(const Function& function) : function_(function) {}

    const BasicBlock* get() const {
        if (!known_) {
            block_ = blockEndingNarrowed(function_);
            known_ = true;
        }
        return block_;
    }

   private:
    const Function& function_;
    mutable const BasicBlock* block_ = nullptr;
    mutable bool known_ = false;
};

/// Union-find over a failed block's members, by position.
class Ties {
   public:
    explicit Ties(size_t count = 0) : parent_(count) {
        std::iota(parent_.begin(), parent_.end(), size_t{0});
    }

    size_t find(size_t node) {
        while (parent_[node] != node) {
            parent_[node] = parent_[parent_[node]];
            node = parent_[node];
        }
        return node;
    }

    void join(size_t a, size_t b) {
        parent_[find(a)] = find(b);
    }

   private:
    std::vector<size_t> parent_;
};

/// One merge among the failed block's members, with its defined inputs.
struct Merge {
    SSAValueID value = kInvalidSSAValueID;
    /// Each input, with the predecessor it comes from.
    std::vector<std::pair<const BasicBlock*, SSAValueID>> inputs;
};

/// The failed block's members, its merges, and everything else that ties them.
struct Web {
    std::vector<SSAValueID> members;
    std::unordered_map<SSAValueID, size_t> position;
    std::vector<Merge> merges;
    /// Tuple runs, and the affinity sets that are not merges.
    Ties ties;

    bool contains(SSAValueID id) const {
        return position.contains(id);
    }
};

Web webOf(const SplitFacts& facts, const SplitAdvice& advice) {
    Web web;
    for (const auto& [id, offset] : advice.members) {
        if (web.position.try_emplace(id, web.members.size()).second) web.members.push_back(id);
    }
    web.ties = Ties(web.members.size());

    for (const BasicBlock& block : facts.function) {
        for (const SSABlockArgument& argument : block.ssaArguments()) {
            if (argument.value == nullptr || argument.incoming.empty()) continue;
            if (!web.contains(argument.value->valueId())) continue;
            Merge merge{argument.value->valueId(), {}};
            for (const SSABlockIncoming& incoming : argument.incoming) {
                const StinkySSAValue* input =
                    incoming.use == nullptr ? nullptr : incoming.use->value();
                if (input == nullptr || input->isUndefined()) continue;
                merge.inputs.emplace_back(incoming.predecessor, input->valueId());
            }
            web.merges.push_back(std::move(merge));
        }
    }

    const auto joinAll = [&web](std::span<const SSAValueID> ids) {
        std::optional<size_t> first;
        for (const SSAValueID id : ids) {
            const auto found = web.position.find(id);
            if (found == web.position.end()) continue;
            if (first.has_value())
                web.ties.join(*first, found->second);
            else
                first = found->second;
        }
    };
    // The merges are what a split cuts, so their own sets tie nothing here;
    // a rule's tie or a read-write tie holds whatever is copied.
    for (const TupleRun& run : facts.constraints.tupleRuns()) joinAll(run.units);
    for (const AffinitySet& set : facts.constraints.affinitySets()) {
        if (set.origin != AffinitySet::Origin::Merge) joinAll(set.members);
    }
    return web;
}

/// The units of one definition that feed the failed web's merges from one
/// predecessor, which a copy at the end of that predecessor takes out of it.
struct Candidate {
    const StinkyInstruction* def = nullptr;
    const BasicBlock* predecessor = nullptr;
    std::vector<SSAValueID> units;
    /// The (input, merge) pairs the copies replace.
    std::vector<std::pair<SSAValueID, SSAValueID>> feeds;
    std::vector<uint32_t> indexes;
    const StinkyInstruction* anchor = nullptr;
    SlotIndex copySlot = 0;
    double cost = 0.0;
    std::string refusal;
};

/// \p copied says whether an input was skipped for being a split copy already.
std::vector<Candidate> candidatesOf(const SplitFacts& facts, const Web& web, bool& copied) {
    const SSAArena& arena = facts.function.ssaArena();
    copied = false;
    std::vector<Candidate> candidates;
    std::unordered_map<const StinkyInstruction*, std::unordered_map<const BasicBlock*, size_t>>
        index;
    for (const Merge& merge : web.merges) {
        for (const auto& [predecessor, input] : merge.inputs) {
            if (predecessor == nullptr || !web.contains(input)) continue;
            const StinkySSAValue* value = arena.get(input);
            // An input no instruction defines is a merge itself, or a live-in.
            if (value == nullptr || value->defOp() == nullptr) continue;
            // A merge split's copy is never split by a merge split again, which
            // is what ends the rounds.
            if (const SplitCopyData* copy = value->defOp()->getModifier<SplitCopyData>();
                copy != nullptr && copy->kind == static_cast<uint8_t>(SplitKind::Merge)) {
                copied = true;
                continue;
            }
            const auto [slot, fresh] =
                index[value->defOp()].try_emplace(predecessor, candidates.size());
            if (fresh) {
                Candidate candidate;
                candidate.def = value->defOp();
                candidate.predecessor = predecessor;
                candidates.push_back(std::move(candidate));
            }
            Candidate& candidate = candidates[slot->second];
            if (std::find(candidate.units.begin(), candidate.units.end(), input) ==
                candidate.units.end())
                candidate.units.push_back(input);
            candidate.feeds.emplace_back(input, merge.value);
        }
    }
    return candidates;
}

/// Why no copy may go at the end of \p candidate's predecessor, or empty.
std::string legality(const SplitFacts& facts, const MergeInputs& merges, const Candidate& candidate,
                     const BasicBlock* narrowed) {
    const BasicBlock& predecessor = *candidate.predecessor;
    if (loopNestDepth(facts.loops, &predecessor) > 0 && !facts.splitAll)
        return blockName(&predecessor) + " is in a loop, so the copies would run on every trip";
    // With no block ending narrowed, EXEC is full at every block's end, where
    // the copies go.
    if (narrowed != nullptr)
        return blockName(narrowed) +
               " ends with EXEC narrowed, so no copy can tell which lanes to move";
    if (insideClause(predecessor, candidate.anchor))
        return "the end of " + blockName(&predecessor) + " is inside an s_clause";
    if (followsGetpc(predecessor, candidate.anchor))
        return "a copy there would separate an s_getpc_b64 from the instruction after it";
    const SSAArena& arena = facts.function.ssaArena();
    for (const SSAValueID unit : candidate.units) {
        const StinkySSAValue* value = arena.get(unit);
        if (value == nullptr || !value->hasPhysicalBinding())
            return valueName(unit) + " has no register recorded";
        if (!hasArrived(facts, merges, *value, predecessor, candidate.copySlot)) {
            const HwInstDesc* desc = candidate.def->getHwInstDesc();
            const std::string what =
                desc != nullptr && desc->mnemonic != nullptr ? desc->mnemonic : "a memory read";
            return valueName(unit) + " may still be arriving from memory (" + what +
                   ") at the end of " + blockName(&predecessor);
        }
    }
    // Lifted again, the copy replaces its unit on every edge out of the
    // predecessor. Where a unit is live into another successor, the copy meets
    // there whatever the unit met, still tied to the merge it feeds, so the
    // base the split was meant to free may not be.
    const SSASlotIndexes& slots = facts.intervals.slots();
    for (const BasicBlock* successor : predecessor.getSuccessors()) {
        for (const SSAValueID unit : candidate.units) {
            if (facts.intervals.rangeOf(unit).covers(slots.blockStart(successor)))
                return valueName(unit) + " is live into " + blockName(successor) +
                       " too, where its copy would still be tied to the merge";
        }
    }
    return {};
}

/// The cheapest merge split that frees one of \p advice's bases, preferring one
/// no rule refuses. \p note says why there is none, for the report.
std::optional<Candidate> bestMergeSplit(const SplitFacts& facts, const SplitAdvice& advice,
                                        Web& web, const MergeInputs& merges,
                                        const NarrowedBlock& narrowedBlock, std::string& note) {
    if (web.merges.empty()) return std::nullopt;
    bool copied = false;
    std::vector<Candidate> candidates = candidatesOf(facts, web, copied);
    if (candidates.empty()) {
        note = copied ? "; the inputs of its merges are split copies already"
                      : "; the inputs of its merges are merges or live-ins themselves";
        return std::nullopt;
    }

    const SSAArena& arena = facts.function.ssaArena();
    const SSASlotIndexes& slots = facts.intervals.slots();
    const BasicBlock* narrowed = narrowedBlock.get();
    std::vector<Candidate> reaching;
    for (Candidate& candidate : candidates) {
        candidate.anchor = endAnchor(*candidate.predecessor);
        const SlotIndex end = slots.blockEnd(candidate.predecessor);
        candidate.copySlot =
            candidate.anchor != nullptr ? slots.useSlot(candidate.anchor) : (end > 0 ? end - 1 : 0);

        // Cut what the copies replace, and see whether the units leave the web.
        // An input tied to its merge another way, by a rule's tie or another
        // edge, stays in it whatever is copied.
        Ties ties = web.ties;
        const ValueSet units(candidate.units.begin(), candidate.units.end());
        for (const Merge& merge : web.merges) {
            for (const auto& [predecessor, input] : merge.inputs) {
                if (!web.contains(input)) continue;
                if (predecessor == candidate.predecessor && units.contains(input)) continue;
                ties.join(web.position.at(merge.value), web.position.at(input));
            }
        }
        bool separated = true;
        for (const auto& [input, merge] : candidate.feeds) {
            if (ties.find(web.position.at(input)) == ties.find(web.position.at(merge)))
                separated = false;
        }
        if (!separated) continue;

        // What leaves with the units, and a base where only that was in the way
        // and nothing holds the register where the copies go.
        std::unordered_set<size_t> roots;
        for (const SSAValueID unit : candidate.units)
            roots.insert(ties.find(web.position.at(unit)));
        ValueSet leaving;
        for (const SSAValueID member : web.members) {
            if (roots.contains(ties.find(web.position.at(member)))) leaving.insert(member);
        }
        bool frees = false;
        for (const SplitAdvice::Base& base : advice.bases) {
            if (base.blockers.empty()) continue;
            frees = std::all_of(
                base.blockers.begin(), base.blockers.end(), [&](const SplitAdvice::Blocker& b) {
                    return leaving.contains(b.member) &&
                           !liveWithin(facts.intervals.rangeOf(b.value), candidate.copySlot, end);
                });
            if (frees) break;
        }
        if (!frees) continue;

        std::sort(candidate.units.begin(), candidate.units.end(),
                  [&arena](SSAValueID a, SSAValueID b) {
                      const StinkySSAValue* left = arena.get(a);
                      const StinkySSAValue* right = arena.get(b);
                      const uint32_t l = left->hasPhysicalBinding() ? left->physical().idx : 0;
                      const uint32_t r = right->hasPhysicalBinding() ? right->physical().idx : 0;
                      return l != r ? l < r : a < b;
                  });
        for (const SSAValueID unit : candidate.units) {
            const StinkySSAValue* value = arena.get(unit);
            if (value->hasPhysicalBinding()) candidate.indexes.push_back(value->physical().idx);
        }
        candidate.cost = static_cast<double>(candidate.units.size()) *
                         loopNestWeight(loopNestDepth(facts.loops, candidate.predecessor));
        candidate.refusal = legality(facts, merges, candidate, narrowed);
        reaching.push_back(std::move(candidate));
    }
    if (reaching.empty()) {
        note = "; it is a web, but no copy of an input frees a base";
        return std::nullopt;
    }
    const auto key = [&slots](const Candidate& candidate) {
        return std::tuple(!candidate.refusal.empty(), candidate.cost,
                          *std::min_element(candidate.units.begin(), candidate.units.end()),
                          slots.defSlot(candidate.def));
    };
    return *std::min_element(
        reaching.begin(), reaching.end(),
        [&key](const Candidate& a, const Candidate& b) { return key(a) < key(b); });
}

/// The first loop \p id is live around the backedge of and defined outside of,
/// or null: a passenger or an invariant there, which a region split would move.
const Loop* loopLivedThrough(const SplitFacts& facts, SSAValueID id) {
    const StinkySSAValue* value = facts.function.ssaArena().get(id);
    if (value == nullptr || value->defOp() == nullptr) return nullptr;
    const BasicBlock* home = value->defOp()->getParentBlock();
    const LiveRange& range = facts.intervals.rangeOf(id);
    const SSASlotIndexes& slots = facts.intervals.slots();
    for (const Loop& loop : facts.loops) {
        if (loop.headerBB == nullptr || loop.latchBB == nullptr || loop.contains(home)) continue;
        const SlotIndex latchEnd = slots.blockEnd(loop.latchBB);
        if (latchEnd > 0 && range.covers(slots.blockStart(loop.headerBB)) &&
            range.covers(latchEnd - 1))
            return &loop;
    }
    return nullptr;
}

/// Erase the split copies \p erase picks, whatever their round.
template <typename Predicate>
size_t eraseSplitCopiesWhere(Function& function, Predicate erase) {
    size_t erased = 0;
    for (BasicBlock& block : function) {
        for (auto it = block.begin(); it != block.end();) {
            const auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst != nullptr && inst->getModifier<SplitCopyData>() != nullptr && erase(*inst)) {
                it = block.eraseIR(it);
                ++erased;
            } else {
                ++it;
            }
        }
    }
    return erased;
}

/// Instructions reading the members, which a use split would put a copy
/// before, and the block of the one in the deepest loop.
std::pair<size_t, const BasicBlock*> readsOf(const SplitFacts& facts, const SplitAdvice& advice) {
    size_t reads = 0;
    const BasicBlock* deepest = nullptr;
    uint32_t deepestDepth = 0;
    for (const auto& [id, offset] : advice.members) {
        const StinkySSAValue* value = facts.function.ssaArena().get(id);
        if (value == nullptr) continue;
        for (const StinkyOpOperand* use : value->uses()) {
            const StinkyInstruction* reader = use->owner();
            if (reader == nullptr) continue;
            ++reads;
            const BasicBlock* block = reader->getParentBlock();
            if (block == nullptr) continue;
            const uint32_t depth = loopNestDepth(facts.loops, block);
            if (deepest == nullptr || depth > deepestDepth) {
                deepest = block;
                deepestDepth = depth;
            }
        }
    }
    return {reads, deepest};
}

/// A kind of split the planner names but does not build, and where it would go.
struct NamedSplit {
    SplitKind kind = SplitKind::Local;
    const BasicBlock* where = nullptr;
    size_t copies = 0;
    double cost = 0.0;
};

/// What the closest base whose blockers all move one way would take: a region
/// split when they all live through a loop they are defined outside of, a
/// local split when they all meet the failed block in one block. Bases come
/// closest first, and those a pinned value holds part of last, where moving
/// the other values frees nothing, so the scan stops at the first of those.
std::optional<NamedSplit> namedSplitOf(const SplitFacts& facts, const SplitAdvice& advice) {
    for (const SplitAdvice::Base& base : advice.bases) {
        if (std::any_of(base.blockers.begin(), base.blockers.end(),
                        [](const SplitAdvice::Blocker& blocker) { return blocker.pinned; }))
            break;
        std::vector<SSAValueID> movable;
        for (const SplitAdvice::Blocker& blocker : base.blockers) {
            if (std::find(movable.begin(), movable.end(), blocker.value) == movable.end())
                movable.push_back(blocker.value);
        }
        // Nothing holds a base without blockers, so no split frees it.
        if (movable.empty()) continue;

        const Loop* around = nullptr;
        bool region = true;
        for (const SSAValueID id : movable) {
            const Loop* loop = loopLivedThrough(facts, id);
            if (loop == nullptr) {
                region = false;
                break;
            }
            if (around == nullptr) around = loop;
        }
        if (region) {
            // The copies go at the loop's borders, in whatever encloses it.
            const uint32_t depth = loopNestDepth(facts.loops, around->headerBB);
            const size_t copies = 2 * movable.size();
            return NamedSplit{
                SplitKind::Region, around->headerBB, copies,
                static_cast<double>(copies) * loopNestWeight(depth > 0 ? depth - 1 : 0)};
        }

        if (const BasicBlock* where = blockersMeetIn(facts, base)) {
            const size_t copies = 2 * movable.size();
            return NamedSplit{
                SplitKind::Local, where, copies,
                static_cast<double>(copies) * loopNestWeight(loopNestDepth(facts.loops, where))};
        }
    }
    return std::nullopt;
}

/// The points of \p block that \p range covers, as one run, or nullopt when it
/// is not live there.
std::optional<LiveSegment> runIn(const SplitFacts& facts, const LiveRange& range,
                                 const BasicBlock& block) {
    const SSASlotIndexes& slots = facts.intervals.slots();
    const SlotIndex start = slots.blockStart(&block);
    const SlotIndex end = slots.blockEnd(&block);
    std::optional<LiveSegment> run;
    for (const LiveSegment& segment : range.segments()) {
        if (segment.end <= start || segment.start >= end) continue;
        const LiveSegment part{std::max(segment.start, start), std::min(segment.end, end)};
        if (!run.has_value()) {
            run = part;
        } else {
            run->start = std::min(run->start, part.start);
            run->end = std::max(run->end, part.end);
        }
    }
    return run;
}

/// Where an instruction reads its operands or writes its results.
enum class Point { Read, Write };

/// The first instruction of \p block, pseudo instructions aside, whose \p point
/// is at or after \p slot, or null.
const StinkyInstruction* firstFrom(const SplitFacts& facts, const BasicBlock& block, SlotIndex slot,
                                   Point point) {
    const SSASlotIndexes& slots = facts.intervals.slots();
    for (const IRBase& ir : block) {
        const auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr || isPseudoInst(inst)) continue;
        const SlotIndex at = point == Point::Write ? slots.defSlot(inst) : slots.useSlot(inst);
        if (at != SSASlotIndexes::kInvalidSlot && at >= slot) return inst;
    }
    return nullptr;
}

/// The values tuple runs tie together. A tuple is read as consecutive
/// registers, so a unit copied without the rest would be held where it is.
class TupleIndex {
   public:
    explicit TupleIndex(const AllocationConstraints& constraints) : runs_(constraints.tupleRuns()) {
        for (size_t run = 0; run < runs_.size(); ++run) {
            for (const SSAValueID unit : runs_[run].units) runsOf_[unit].push_back(run);
        }
    }

    /// \p ids and every value a run ties them to, directly or through others.
    std::vector<SSAValueID> closure(std::span<const SSAValueID> ids) const {
        std::vector<SSAValueID> out(ids.begin(), ids.end());
        ValueSet seen(ids.begin(), ids.end());
        std::unordered_set<size_t> visited;
        for (size_t next = 0; next < out.size(); ++next) {
            const auto found = runsOf_.find(out[next]);
            if (found == runsOf_.end()) continue;
            for (const size_t run : found->second) {
                if (!visited.insert(run).second) continue;
                for (const SSAValueID unit : runs_[run].units) {
                    if (seen.insert(unit).second) out.push_back(unit);
                }
            }
        }
        return out;
    }

   private:
    std::span<const TupleRun> runs_;
    std::unordered_map<SSAValueID, std::vector<size_t>> runsOf_;
};

/// One point of a local split: the copies go before \p before, or at the end
/// of the block when it is null, and read their sources at \p slot.
struct LocalPoint {
    const StinkyInstruction* before = nullptr;
    SlotIndex slot = 0;
    std::vector<SSAValueID> values;
};

/// A local split that parts the failed block from what holds one base.
struct LocalSplit {
    const BasicBlock* where = nullptr;
    std::vector<SplitPoint> points;
    std::vector<uint32_t> indexes;
    size_t copies = 0;
    double cost = 0.0;
};

/// True when \p a and \p b are both live somewhere in [start, end).
bool meetWithin(const LiveRange& a, const LiveRange& b, SlotIndex start, SlotIndex end) {
    for (const LiveSegment& left : a.segments()) {
        const SlotIndex from = std::max(left.start, start);
        const SlotIndex to = std::min(left.end, end);
        if (from < to && liveWithin(b, from, to)) return true;
    }
    return false;
}

/// Whether a base other than \p held is free of the failed block's blockers
/// over [start, end), so the piece of the block cut out there has one to go to.
/// The advice lists every base the block could reach, so one missing is not.
bool landsElsewhere(const SplitFacts& facts, const SplitAdvice& advice,
                    const SplitAdvice::Base& held, SlotIndex start, SlotIndex end) {
    return std::any_of(
        advice.bases.begin(), advice.bases.end(), [&](const SplitAdvice::Base& base) {
            return &base != &held &&
                   std::none_of(base.blockers.begin(), base.blockers.end(),
                                [&](const SplitAdvice::Blocker& blocker) {
                                    return meetWithin(facts.intervals.rangeOf(blocker.member),
                                                      facts.intervals.rangeOf(blocker.value), start,
                                                      end);
                                });
        });
}

/// The copies that part the failed block from every blocker at \p base, all in
/// \p where, into \p split; or why they cannot be placed.
///
/// For each blocker, whichever of it and the member it meets outlives their
/// meeting is copied at the meeting's borders, the blocker when it does and
/// can move, so the piece that has to find another register is only the
/// meeting. A piece of the block needs another base free over the meeting. A
/// copy takes every value a tuple ties the copied one to and that is live
/// there.
std::string localCopiesAt(const SplitFacts& facts, const SplitAdvice& advice,
                          const SplitAdvice::Base& base, const BasicBlock& where,
                          const TupleIndex& tuples, const MergeInputs& merges,
                          const NarrowedBlock& narrowedBlock, MaskedByBlock& masked,
                          LocalSplit& split) {
    const SSASlotIndexes& slots = facts.intervals.slots();
    std::vector<SSAValueID> members;
    for (const auto& [id, offset] : advice.members) members.push_back(id);

    std::vector<LocalPoint> points;
    const auto copyAt = [&](const StinkyInstruction* before, std::span<const SSAValueID> moved) {
        const SlotIndex slot =
            before != nullptr ? slots.useSlot(before) : slots.blockEnd(&where) - 1;
        auto point = std::find_if(points.begin(), points.end(),
                                  [before](const LocalPoint& p) { return p.before == before; });
        if (point == points.end())
            point = points.insert(points.end(), LocalPoint{before, slot, {}});
        for (const SSAValueID id : tuples.closure(moved)) {
            if (!facts.intervals.rangeOf(id).covers(slot)) continue;
            if (std::find(point->values.begin(), point->values.end(), id) == point->values.end())
                point->values.push_back(id);
        }
    };

    for (const SplitAdvice::Blocker& blocker : base.blockers) {
        const std::optional<LiveSegment> member =
            runIn(facts, facts.intervals.rangeOf(blocker.member), where);
        const std::optional<LiveSegment> holder =
            runIn(facts, facts.intervals.rangeOf(blocker.value), where);
        const std::string pair = valueName(blocker.member) + " and " + valueName(blocker.value);
        if (!member.has_value() || !holder.has_value())
            return pair + " do not meet in " + blockName(&where);
        const SlotIndex start = std::max(member->start, holder->start);
        const SlotIndex end = std::min(member->end, holder->end);

        std::vector<SSAValueID> moved;
        bool before = false;
        bool after = false;
        if (!blocker.pinned && (holder->start < start || holder->end > end)) {
            moved = {blocker.value};
            before = holder->start < start;
            after = holder->end > end;
        } else if (member->start < start || member->end > end) {
            if (!landsElsewhere(facts, advice, base, start, end))
                return "while " + valueName(blocker.value) + " holds " +
                       regTypeToString(advice.regClass) + std::to_string(blocker.index) +
                       ", every other base is held too";
            moved = members;
            before = member->start < start;
            after = member->end > end;
        } else {
            return pair + " are live at the same points of " + blockName(&where) +
                   ", so no copy parts them";
        }
        if (before) {
            const StinkyInstruction* first = firstFrom(facts, where, start, Point::Write);
            if (start <= slots.blockArgDef(&where) || first == nullptr)
                return pair + " meet from the top of " + blockName(&where) +
                       ", so no copy in it parts them";
            copyAt(first, moved);
        }
        if (after) {
            if (end >= slots.blockEnd(&where))
                return pair + " meet until the end of " + blockName(&where) +
                       ", so no copy in it parts them";
            const StinkyInstruction* next = firstFrom(facts, where, end, Point::Read);
            if (next == nullptr && endAnchor(where) != nullptr)
                return pair + " meet until the end of " + blockName(&where) +
                       ", so no copy in it parts them";
            copyAt(next, moved);
        }
    }

    if (const BasicBlock* narrowed = narrowedBlock.get())
        return blockName(narrowed) +
               " ends with EXEC narrowed, so no copy can tell which lanes to move";
    // A copy runs under the mask in force before its anchor, which is still
    // narrow at the write that closes a span. Worked out once per block, for
    // every base whose blockers meet the failed block there.
    const auto [entry, fresh] = masked.try_emplace(&where);
    if (fresh) entry->second = issuedUnderNarrowExec(where, wavefrontSizeOf(facts.function));
    const std::unordered_set<const StinkyInstruction*>& underNarrowExec = entry->second;
    const SSAArena& arena = facts.function.ssaArena();
    std::sort(points.begin(), points.end(),
              [](const LocalPoint& a, const LocalPoint& b) { return a.slot < b.slot; });
    for (const LocalPoint& point : points) {
        // A point where nothing it would move is live makes no copy, so where
        // it is cannot refuse the split.
        if (point.values.empty()) continue;
        const StinkyInstruction* anchor = point.before != nullptr ? point.before : endAnchor(where);
        if (anchor != nullptr && underNarrowExec.contains(anchor))
            return "a copy in " + blockName(&where) + " would be under a narrowed EXEC";
        if (insideClause(where, anchor))
            return "a copy in " + blockName(&where) + " would be inside an s_clause";
        if (followsGetpc(where, anchor))
            return "a copy in " + blockName(&where) +
                   " would separate an s_getpc_b64 from the instruction after it";
        std::vector<uint32_t> indexes;
        for (const SSAValueID id : point.values) {
            const StinkySSAValue* value = arena.get(id);
            if (value == nullptr || !value->hasPhysicalBinding())
                return valueName(id) + " has no register recorded";
            if (facts.constraints.isPinned(id)) return valueName(id) + " cannot move";
            if (!hasArrived(facts, merges, *value, where, point.slot)) {
                const StinkyInstruction* def = value->defOp();
                if (def == nullptr)
                    return valueName(id) + " is a merge whose inputs may still be arriving where " +
                           "a copy in " + blockName(&where) + " would read it";
                const HwInstDesc* desc = def->getHwInstDesc();
                const std::string what =
                    desc != nullptr && desc->mnemonic != nullptr ? desc->mnemonic : "a memory read";
                return valueName(id) + " may still be arriving from memory (" + what +
                       ") where a copy in " + blockName(&where) + " would read it";
            }
            indexes.push_back(value->physical().idx);
        }
        std::sort(indexes.begin(), indexes.end());
        indexes.erase(std::unique(indexes.begin(), indexes.end()), indexes.end());
        if (indexes.empty()) continue;
        split.copies += indexes.size();
        split.indexes.insert(split.indexes.end(), indexes.begin(), indexes.end());
        split.points.push_back({&where, anchor, std::move(indexes)});
    }
    if (split.points.empty()) return "no copy in " + blockName(&where) + " parts them";
    std::sort(split.indexes.begin(), split.indexes.end());
    split.indexes.erase(std::unique(split.indexes.begin(), split.indexes.end()),
                        split.indexes.end());
    split.where = &where;
    split.cost =
        static_cast<double>(split.copies) * loopNestWeight(loopNestDepth(facts.loops, &where));
    return {};
}

/// The local split at the closest base whose blockers all meet the failed
/// block in one block and whose copies can be placed. A base a pinned value
/// holds part of can still be parted from the block, by copying the block
/// around that value. \p why says what stopped the first such base when none
/// can be split.
std::optional<LocalSplit> localSplitOf(const SplitFacts& facts, const SplitAdvice& advice,
                                       const MergeInputs& merges,
                                       const NarrowedBlock& narrowedBlock, std::string& why) {
    const TupleIndex tuples(facts.constraints);
    MaskedByBlock masked;
    for (const SplitAdvice::Base& base : advice.bases) {
        const BasicBlock* where = blockersMeetIn(facts, base);
        if (where == nullptr) continue;
        LocalSplit split;
        const std::string refusal = localCopiesAt(facts, advice, base, *where, tuples, merges,
                                                  narrowedBlock, masked, split);
        if (refusal.empty()) return split;
        if (why.empty()) why = refusal;
    }
    return std::nullopt;
}

}  // namespace

std::string copiesText(size_t copies) {
    return std::to_string(copies) + (copies == 1 ? " copy" : " copies");
}

const char* splitKindName(SplitKind kind) {
    switch (kind) {
        case SplitKind::Merge:
            return "merge";
        case SplitKind::Region:
            return "region";
        case SplitKind::Local:
            return "local";
        case SplitKind::Use:
            return "use";
    }
    return "merge";
}

SplitPlan planSplit(const SplitFacts& facts, const SplitAdvice& advice) {
    SplitPlan plan;
    plan.regClass = advice.regClass;
    if (advice.empty()) {
        plan.refusal = "the allocator said nothing about why it refused";
        return plan;
    }
    SSAValueID leader = advice.members.front().first;
    for (const auto& [id, offset] : advice.members) leader = std::min(leader, id);
    plan.subject = valueName(leader) + " (" + std::to_string(advice.width) +
                   (advice.width == 1 ? " unit" : " units");
    if (advice.ceiling.has_value())
        plan.subject +=
            ", capped at " + regTypeToString(advice.regClass) + std::to_string(*advice.ceiling);
    plan.subject += ")";
    if (advice.bases.empty()) {
        plan.refusal = "no base it could take is only occupied; every one is ruled out";
        return plan;
    }
    if (advice.regClass != RegType::V && advice.regClass != RegType::S) {
        plan.refusal = "only VGPRs and SGPRs are split";
        return plan;
    }

    // A merge split moves the failed block's own input, so it can reach a
    // refusal whoever the blockers are. A local split moves what meets the
    // block, or the block itself, inside one block. Region and use splits are
    // only named here.
    Web web = webOf(facts, advice);
    const MergeInputs merges = mergeInputsOf(facts.function);
    const NarrowedBlock narrowed(facts.function);
    std::string note;
    const std::optional<Candidate> merge =
        bestMergeSplit(facts, advice, web, merges, narrowed, note);
    const auto asMerge = [&plan, &merge]() {
        plan.kind = SplitKind::Merge;
        plan.indexes = merge->indexes;
        plan.points.push_back({merge->predecessor, merge->anchor, merge->indexes});
        plan.copies = merge->units.size();
        plan.cost = merge->cost;
        plan.refusal = merge->refusal;
        return plan;
    };
    // A ready merge split outside every loop costs one copy per unit, which no
    // other kind beats. One in a loop, which only split=all allows, gives way
    // to a cheaper local split.
    const bool mergeReady = merge.has_value() && merge->refusal.empty();
    if (mergeReady && merge->cost <= static_cast<double>(merge->units.size())) return asMerge();

    // A merge split a rule refuses may not be the only way to the refusal, so
    // the other kinds are named first and the refused one rides along.
    std::string refused;
    if (merge.has_value() && !mergeReady) {
        plan.mergeRefused = true;
        refused = "; a merge split of " + registerList(advice.regClass, merge->indexes) +
                  " at the end of " + blockName(merge->predecessor) +
                  " is refused: " + merge->refusal;
    }
    // A local split is planned in full whether or not it may be made, so the
    // advice says what split=all would do. A capped refusal names a use split
    // instead, unless the local split will be made.
    std::string localRefusal;
    const std::optional<LocalSplit> local =
        localSplitOf(facts, advice, merges, narrowed, localRefusal);
    const auto asLocal = [&plan, &local, &facts, &refused]() {
        plan.kind = SplitKind::Local;
        plan.where = local->where;
        plan.indexes = local->indexes;
        plan.points = local->points;
        plan.copies = local->copies;
        plan.cost = local->cost;
        if (!facts.splitAll) plan.refusal = "local splits are made under split=all" + refused;
        return plan;
    };
    if (mergeReady)
        return local.has_value() && facts.splitAll && local->cost < merge->cost ? asLocal()
                                                                                : asMerge();
    if (local.has_value() && (facts.splitAll || !advice.ceiling.has_value())) return asLocal();
    if (advice.ceiling.has_value()) {
        const auto [reads, deepest] = readsOf(facts, advice);
        plan.kind = SplitKind::Use;
        plan.where = deepest;
        plan.copies = reads;
        plan.cost = static_cast<double>(reads) *
                    loopNestWeight(deepest != nullptr ? loopNestDepth(facts.loops, deepest) : 0);
        plan.refusal = "use splits are not built yet" + refused;
        return plan;
    }
    if (const std::optional<NamedSplit> named = namedSplitOf(facts, advice)) {
        plan.kind = named->kind;
        plan.where = named->where;
        plan.copies = named->copies;
        plan.cost = named->cost;
        plan.refusal =
            named->kind == SplitKind::Local && !localRefusal.empty()
                ? localRefusal + refused
                : std::string(splitKindName(named->kind)) + " splits are not built yet" + refused;
        return plan;
    }
    if (merge.has_value()) return asMerge();

    // Bases a pinned value holds part of come last, so when the closest is one,
    // every base is, and moving the other values frees none.
    const std::vector<SplitAdvice::Blocker>& closest = advice.bases.front().blockers;
    if (std::any_of(closest.begin(), closest.end(),
                    [](const SplitAdvice::Blocker& blocker) { return blocker.pinned; })) {
        plan.refusal =
            "every base it could take has a register held by a value that cannot move" + note;
        return plan;
    }
    plan.refusal = "no kind of split reaches it" + note;
    return plan;
}

std::string describeSplitPlan(const SplitPlan& plan) {
    std::string text = plan.subject + ": ";
    if (!plan.kind.has_value()) return text + "no split, because " + plan.refusal;
    const std::string cost = std::to_string(static_cast<long long>(std::llround(plan.cost)));
    text += std::string(splitKindName(*plan.kind)) + " split";
    if (*plan.kind == SplitKind::Merge) {
        text += " of " + registerList(plan.regClass, plan.indexes);
        if (!plan.points.empty()) text += " at the end of " + blockName(plan.points.front().block);
        text += ", " + copiesText(plan.copies) + ", cost " + cost;
    } else if (!plan.points.empty()) {
        text += " of " + registerList(plan.regClass, plan.indexes);
        if (plan.where != nullptr) text += " in " + blockName(plan.where);
        text += ", " + copiesText(plan.copies) + ", cost " + cost;
    } else {
        if (plan.where != nullptr) {
            if (*plan.kind == SplitKind::Region)
                text += " around " + blockName(plan.where);
            else if (*plan.kind == SplitKind::Use)
                text += " with its deepest read in " + blockName(plan.where);
            else
                text += " in " + blockName(plan.where);
        }
        text += ", about " + copiesText(plan.copies) + ", cost " + cost;
    }
    if (!plan.refusal.empty()) text += "; " + plan.refusal;
    return text;
}

std::vector<SplitPlan> onePlanPerBlock(std::vector<SplitPlan> plans) {
    std::vector<SplitPlan> kept;
    for (SplitPlan& plan : plans) {
        const auto same = std::find_if(kept.begin(), kept.end(), [&plan](const SplitPlan& first) {
            return first.subject == plan.subject;
        });
        if (same == kept.end())
            kept.push_back(std::move(plan));
        else if (!same->ready() && plan.ready())
            *same = std::move(plan);
    }
    return kept;
}

namespace {

/// Where a copy before \p before goes once the split copies already in front
/// of it are passed over; null for the end of \p block.
const IRBase* pastSplitCopies(const BasicBlock& block, const IRBase* before) {
    bool reached = false;
    for (const IRBase& ir : block) {
        reached = reached || &ir == before;
        if (!reached) continue;
        const auto* inst = dyn_cast<StinkyInstruction>(&ir);
        if (inst == nullptr || inst->getModifier<SplitCopyData>() == nullptr) return &ir;
    }
    return nullptr;
}

}  // namespace

bool sameSplit(const SplitPlan& a, const SplitPlan& b) {
    if (a.kind != b.kind || a.regClass != b.regClass || a.points.size() != b.points.size())
        return false;
    for (size_t i = 0; i < a.points.size(); ++i) {
        const SplitPoint& left = a.points[i];
        const SplitPoint& right = b.points[i];
        if (left.block != right.block || left.indexes != right.indexes) return false;
        if (pastSplitCopies(*left.block, left.before) !=
            pastSplitCopies(*right.block, right.before))
            return false;
    }
    return true;
}

size_t insertSplitCopies(Function& function, const std::vector<SplitPlan>& plans, uint32_t round) {
    const std::array<int, 3> triple = function.getGemmTileConfig().arch;
    const GfxArchID arch =
        getGfxArchID(static_cast<uint32_t>(triple[0]), static_cast<uint32_t>(triple[1]),
                     static_cast<uint32_t>(triple[2]));
    size_t inserted = 0;
    for (uint32_t index = 0; index < plans.size(); ++index) {
        const SplitPlan& plan = plans[index];
        if (!plan.ready()) continue;
        const bool scalar = plan.regClass == RegType::S;
        const HwInstDesc* mov = getMCIDByUOp(scalar ? GFX::s_mov_b32 : GFX::v_mov_b32, arch);
        for (const SplitPoint& point : plan.points) {
            // The plan holds const pointers into this function; find the nodes
            // again to insert through them.
            for (BasicBlock& block : function) {
                if (&block != point.block) continue;
                IRBase* before = nullptr;
                for (IRBase& ir : block) {
                    if (&ir == point.before) before = &ir;
                }
                assert((point.before == nullptr || before != nullptr) &&
                       "a split point names an instruction its block does not hold");
                AsmIRBuilder builder(block, arch);
                for (const uint32_t unit : point.indexes) {
                    const StinkyRegister reg(scalar ? "s" : "v", static_cast<int>(unit), 1);
                    StinkyInstruction* copy =
                        before != nullptr ? builder.create(mov, before) : builder.create(mov);
                    copy->addDestReg(reg);
                    copy->addSrcReg(reg);
                    copy->addModifier<SplitCopyData>(
                        SplitCopyData{round, index, static_cast<uint8_t>(*plan.kind)});
                    ++inserted;
                }
            }
        }
    }
    return inserted;
}

size_t eraseSplitCopies(Function& function) {
    return eraseSplitCopiesWhere(function, [](const StinkyInstruction&) { return true; });
}

size_t eraseIdentitySplitCopies(Function& function) {
    return eraseSplitCopiesWhere(function, [](const StinkyInstruction& copy) {
        const std::vector<StinkyRegister>& dests = copy.getDestRegs();
        const std::vector<StinkyRegister>& srcs = copy.getSrcRegs();
        if (dests.size() != 1 || srcs.size() != 1) return false;
        const StinkyRegister& dest = dests.front();
        const StinkyRegister& src = srcs.front();
        return dest.isRegister() && src.isRegister() && dest.reg.type == src.reg.type &&
               dest.reg.idx == src.reg.idx && dest.reg.num == src.reg.num;
    });
}

size_t clearSplitCopyMarks(Function& function) {
    size_t cleared = 0;
    for (BasicBlock& block : function) {
        for (IRBase& ir : block) {
            if (auto* inst = dyn_cast<StinkyInstruction>(&ir);
                inst != nullptr && inst->removeModifier<SplitCopyData>())
                ++cleared;
        }
    }
    return cleared;
}

bool hasSplitCopies(const Function& function) {
    for (const BasicBlock& block : function) {
        for (const IRBase& ir : block) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst != nullptr && inst->getModifier<SplitCopyData>() != nullptr) return true;
        }
    }
    return false;
}

std::map<std::pair<uint32_t, uint32_t>, size_t> splitCopiesByPlan(const Function& function) {
    std::map<std::pair<uint32_t, uint32_t>, size_t> copies;
    for (const BasicBlock& block : function) {
        for (const IRBase& ir : block) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr) continue;
            if (const SplitCopyData* split = inst->getModifier<SplitCopyData>())
                ++copies[{split->round, split->plan}];
        }
    }
    return copies;
}

AllocationRule splitCopyCoalesceRule() {
    AllocationRule rule;
    rule.name = "SplitCopyCoalesce";
    rule.description = "a split copy's destination would rather reuse its source's register";
    rule.status = RuleStatus::Active;
    rule.satisfiedBy = [](RegKey a, RegKey b) { return a == b; };
    rule.addPreferences = [](const StinkyInstruction& inst, const OperandValues& values,
                             std::vector<Preference>& preferences) {
        if (inst.getModifier<SplitCopyData>() == nullptr) return;
        const std::span<const SSAValueID> dest = values(0, /*isDest=*/true);
        const std::span<const SSAValueID> src = values(0, /*isDest=*/false);
        if (dest.empty() || src.empty()) return;
        preferences.push_back({dest.front(), src.front(), 0, 1.0});
    };
    return rule;
}

}  // namespace stinkytofu
