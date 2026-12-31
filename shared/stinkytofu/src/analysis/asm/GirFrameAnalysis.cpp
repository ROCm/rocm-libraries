/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"

#include <algorithm>
#include <charconv>
#include <deque>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <tuple>

#include "stinkytofu/analysis/LoopAnalysis.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"

namespace stinkytofu {

namespace {

const Loop* containingLoop(const std::vector<Loop>& loops, const BasicBlock* block) {
    const Loop* best = nullptr;
    for (const Loop& loop : loops) {
        if (!loop.contains(block)) continue;
        if (best == nullptr || loop.bodyBBs.size() < best->bodyBBs.size()) best = &loop;
    }
    return best;
}

// Which of an action's instructions PERFORMS the access. Legalization splits one action across
// several instructions (address arithmetic, a second half), and only the memory op realizes it.
// A kind names the FAMILY, not one opcode: `GirAccessData` already carries the direction, so a
// ds_write realizes a Ds access exactly as a ds_read does.
bool instructionRealizes(GirActionKind kind, const StinkyInstruction& inst) {
    if (kind == GirActionKind::Ds) return isDSAccess(inst);
    if (kind == GirActionKind::Tensor) return isTensorAccess(inst);
    return false;
}

bool areDisjointLoops(const std::vector<const Loop*>& candidates) {
    for (size_t i = 0; i < candidates.size(); ++i)
        for (size_t j = i + 1; j < candidates.size(); ++j)
            if (candidates[i]->contains(candidates[j]->headerBB) ||
                candidates[j]->contains(candidates[i]->headerBB))
                return false;
    return true;
}

std::vector<BasicBlock*> loopBlocksInRPO(
    const Loop& loop, const std::unordered_map<const BasicBlock*, size_t>& blockPos) {
    std::vector<BasicBlock*> postOrder;
    std::unordered_set<const BasicBlock*> visited;
    std::function<void(BasicBlock*)> dfs = [&](BasicBlock* bb) {
        if (!bb || !loop.contains(bb) || !visited.insert(bb).second) return;
        for (BasicBlock* succ : bb->getSuccessors())
            if (loop.contains(succ)) dfs(succ);
        postOrder.push_back(bb);
    };
    dfs(loop.headerBB);
    std::reverse(postOrder.begin(), postOrder.end());
    if (postOrder.size() < loop.bodyBBs.size()) {
        std::vector<BasicBlock*> rest;
        for (BasicBlock* bb : loop.bodyBBs)
            if (!visited.contains(bb)) rest.push_back(bb);
        std::sort(rest.begin(), rest.end(), [&](const BasicBlock* a, const BasicBlock* b) {
            return blockPos.at(a) < blockPos.at(b);
        });
        postOrder.insert(postOrder.end(), rest.begin(), rest.end());
    }
    return postOrder;
}

std::optional<uint64_t> loopGirAnchor(
    const Loop& loop, const std::vector<Loop>& loops,
    const std::unordered_map<const BasicBlock*, uint64_t>& girBlockOf,
    const std::unordered_map<const BasicBlock*, size_t>& blockPos) {
    if (auto it = girBlockOf.find(loop.headerBB); it != girBlockOf.end()) return it->second;
    for (BasicBlock* bb : loopBlocksInRPO(loop, blockPos)) {
        if (containingLoop(loops, bb) != &loop) continue;
        if (auto it = girBlockOf.find(bb); it != girBlockOf.end()) return it->second;
    }
    return std::nullopt;
}

GirFrame advanceFrame(const GirFrame& input, BasicBlock* from, BasicBlock* to,
                      const std::vector<Loop>& loops,
                      const std::unordered_map<int, std::vector<const Loop*>>& genLoops,
                      const GirFrameContract& contract) {
    GirFrame result = input;
    for (const auto& [genId, targetLoops] : genLoops) {
        const int ring = contract.generations.at(genId).ring;
        // A back edge runs from inside the loop INTO the header.  Treating every edge out of the
        // latch as one rotated the loop's EXIT too, so a single-block loop handed its drain a
        // phase one trip ahead and a buffer aliased onto the wrong generation.
        // The back edge rotates by its relative `incoming`, applied in `advanceNode`. Keep the
        // setPhase here: a frame's identity is which generations appear in it, not only their
        // values, so dropping the call changes the node even when the phase would not.
        for (const Loop* loop : targetLoops) {
            const bool backEdge = to == loop->headerBB && loop->contains(from);
            if (backEdge) {
                result.setPhase(genId, result.phaseOf(genId) % ring);
                break;
            }
            if (to == loop->headerBB) {
                result.setPhase(genId, contract.generations.at(genId).entry % ring);
                break;
            }
        }
    }
    return result;
}

using StorageKey = std::pair<int, int>;

// (operand, generation) names exactly one slot, so a touch has exactly one storage id.
int concreteStorage(const GirAccessSpec& access, int generation,
                    std::map<StorageKey, int>& storageIds) {
    StorageKey key{access.operand, generation};
    return storageIds.emplace(std::move(key), static_cast<int>(storageIds.size())).first->second;
}

struct StaticTouchKey {
    size_t occurrenceOrder = 0;

    bool operator==(const StaticTouchKey&) const = default;
    bool operator<(const StaticTouchKey& other) const {
        return occurrenceOrder < other.occurrenceOrder;
    }
};

struct LiveTouchKey {
    GirFrame frame;
    StaticTouchKey touch;

    bool operator==(const LiveTouchKey&) const = default;
    bool operator<(const LiveTouchKey& other) const {
        if (!(frame == other.frame)) return frame < other.frame;
        return touch < other.touch;
    }
};

/// A live write, plus whether a read of the same slot has intervened on EVERY path that carries
/// it here.  That read is pinned after the write by RAW and before the next write by WAR, so it
/// already orders the write pair and the WAW adds nothing.
struct LiveWrite {
    int distance = 0;
    bool readOrdered = false;
};

struct SlotLive {
    std::map<LiveTouchKey, LiveWrite> writes;
    std::map<LiveTouchKey, int> reads;
};

using SlotState = std::map<int, SlotLive>;
using HazardState = std::map<GirFrame, SlotState>;
using OccurrenceRegistry = std::map<LiveTouchKey, const GirAccessOccurrence*>;
using OccurrencesByNode =
    std::unordered_map<GirFrameNode, std::vector<const GirAccessOccurrence*>, GirFrameNodeHash>;

using HazardEmitter =
    std::function<void(const GirAccessOccurrence&, const GirAccessOccurrence&, int)>;

HazardState walkHazards(const GirFrameNode& node,
                        const std::vector<const GirAccessOccurrence*>& touches, HazardState state,
                        const GirFrameContract& contract, const OccurrenceRegistry& registry,
                        const HazardEmitter* emit = nullptr) {
    for (const GirAccessOccurrence* touch : touches) {
        const GirAccessSpec& spec = contract.accesses.at(touch->accessIndex);
        const LiveTouchKey me{node.frame, {touch->occurrenceOrder}};
        const int storage = touch->storage;
        if (emit) {
            for (const auto& [storedFrame, slots] : state) {
                (void)storedFrame;
                auto slot = slots.find(storage);
                if (slot == slots.end()) continue;
                if (spec.isWrite)
                    for (const auto& [prior, distance] : slot->second.reads) {
                        auto occurrence = registry.find(prior);
                        if (occurrence == registry.end())
                            STINKY_UNREACHABLE(
                                "GirFrameHazardAnalysis lost a live reader occurrence");
                        (*emit)(*occurrence->second, *touch, distance);
                    }
                for (const auto& [prior, live] : slot->second.writes) {
                    // The read that retired this write still needs its own RAW against it.
                    if (spec.isWrite && live.readOrdered) continue;
                    auto occurrence = registry.find(prior);
                    if (occurrence == registry.end())
                        STINKY_UNREACHABLE("GirFrameHazardAnalysis lost a live writer occurrence");
                    (*emit)(*occurrence->second, *touch, live.distance);
                }
            }
        }

        if (spec.isWrite) {
            // A write kills this absolute storage slot in every frame picture.
            for (auto& [storedFrame, slots] : state) {
                (void)storedFrame;
                slots.erase(storage);
            }
            SlotLive replacement;
            replacement.writes.emplace(me, LiveWrite{0, false});
            state[node.frame][storage] = std::move(replacement);
        } else {
            bool filed = false;
            for (auto& [storedFrame, slots] : state) {
                (void)storedFrame;
                auto slot = slots.find(storage);
                if (slot == slots.end()) continue;
                // Only rotating storage claims the suppression; at ring 1 the write pair keeps
                // its own WAW.
                for (auto& [prior, live] : slot->second.writes) {
                    auto occurrence = registry.find(prior);
                    if (occurrence == registry.end())
                        STINKY_UNREACHABLE("GirFrameHazardAnalysis lost a live writer occurrence");
                    if (contract.accesses.at(occurrence->second->accessIndex).ring > 1)
                        live.readOrdered = true;
                }
                slot->second.reads[me] = 0;
                filed = true;
            }
            if (!filed) state[node.frame][storage].reads[me] = 0;
        }
    }
    return state;
}

HazardState stepHazards(HazardState state) {
    for (auto& [frame, slots] : state) {
        (void)frame;
        for (auto& [storage, live] : slots) {
            (void)storage;
            for (auto& [touch, write] : live.writes) {
                (void)touch;
                ++write.distance;
            }
            for (auto& [touch, distance] : live.reads) {
                (void)touch;
                ++distance;
            }
        }
    }
    return state;
}

template <typename Map>
bool mergeNearest(Map& destination, const Map& source) {
    bool changed = false;
    for (const auto& [key, distance] : source) {
        auto found = destination.find(key);
        if (found == destination.end() || distance < found->second) {
            destination[key] = distance;
            changed = true;
        }
    }
    return changed;
}

/// `readOrdered` must hold on every incoming path, so a join clears it; `distance` keeps the
/// nearest, exactly as `mergeNearest`.
bool mergeWrites(std::map<LiveTouchKey, LiveWrite>& destination,
                 const std::map<LiveTouchKey, LiveWrite>& source) {
    bool changed = false;
    for (const auto& [key, live] : source) {
        auto found = destination.find(key);
        if (found == destination.end()) {
            destination[key] = live;
            changed = true;
            continue;
        }
        if (live.distance < found->second.distance) {
            found->second.distance = live.distance;
            changed = true;
        }
        if (found->second.readOrdered && !live.readOrdered) {
            found->second.readOrdered = false;
            changed = true;
        }
    }
    return changed;
}

bool mergeHazardState(HazardState& destination, const HazardState& source) {
    bool changed = false;
    for (const auto& [frame, slots] : source)
        for (const auto& [storage, live] : slots) {
            SlotLive& target = destination[frame][storage];
            changed |= mergeWrites(target.writes, live.writes);
            changed |= mergeNearest(target.reads, live.reads);
        }
    return changed;
}

std::unordered_map<GirFrameNode, HazardState, GirFrameNodeHash> reachingHazards(
    const GirFrameAnalysis::Result& frames, const OccurrencesByNode& occurrences,
    const OccurrenceRegistry& registry) {
    std::unordered_map<GirFrameNode, HazardState, GirFrameNodeHash> incoming;
    std::deque<GirFrameNode> work;
    for (const auto& [node, successors] : frames.edges) {
        (void)successors;
        incoming.emplace(node, HazardState{});
        work.push_back(node);
    }

    while (!work.empty()) {
        GirFrameNode node = std::move(work.back());
        work.pop_back();
        auto touches = occurrences.find(node);
        static const std::vector<const GirAccessOccurrence*> empty;
        // Distance is counted in GIR blocks, so a hazard ages on the EDGE: an edge that stays
        // inside one GIR block is lowering, not a trip, and must leave the distance alone.
        HazardState walked =
            walkHazards(node, touches == occurrences.end() ? empty : touches->second,
                        incoming[node], frames.contract, registry);
        HazardState aged = stepHazards(walked);
        auto successors = frames.edges.find(node);
        if (successors == frames.edges.end()) continue;
        for (const GirFrameNode& successor : successors->second) {
            auto target = incoming.find(successor);
            if (target == incoming.end()) continue;
            const HazardState& outgoing = frames.insideOneGirBlock(node, successor) ? walked : aged;
            if (mergeHazardState(target->second, outgoing)) work.push_back(successor);
        }
    }
    return incoming;
}

uint64_t actionOf(const StinkyInstruction* inst) {
    const GirActionData* data = inst ? inst->getModifier<GirActionData>() : nullptr;
    return data ? data->actionId : 0;
}

}  // namespace

namespace {

std::string_view trimRecord(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r");
    if (first == std::string_view::npos) return {};
    return text.substr(first, text.find_last_not_of(" \t\r") - first + 1);
}

/// `tag [positional] key=value ...` split into its words. A bare word after the tag is a flag.
struct Record {
    std::string_view tag;
    std::vector<std::string_view> positional;
    std::map<std::string_view, std::string_view, std::less<>> fields;
    bool duplicateKey = false;
};

Record splitRecord(std::string_view line) {
    Record out;
    size_t pos = 0;
    while (pos < line.size()) {
        const size_t begin = line.find_first_not_of(" \t", pos);
        if (begin == std::string_view::npos) break;
        const size_t end = line.find_first_of(" \t", begin);
        const std::string_view word =
            line.substr(begin, end == std::string_view::npos ? end : end - begin);
        if (out.tag.empty())
            out.tag = word;
        else if (const size_t eq = word.find('='); eq != std::string_view::npos) {
            // A repeated key is an authoring mistake, not a last-one-wins override.
            if (!out.fields.emplace(word.substr(0, eq), word.substr(eq + 1)).second)
                out.duplicateKey = true;
        } else
            out.positional.push_back(word);
        if (end == std::string_view::npos) break;
        pos = end;
    }
    return out;
}

// from_chars reports only that a PREFIX parsed, so `ring=2abc` would read as 2. The contract is
// machine-written and a typo must fail, so require the whole token to be consumed.
bool readInt(std::string_view text, int& out) {
    const auto result = std::from_chars(text.data(), text.data() + text.size(), out);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size();
}

bool readField(const Record& record, std::string_view key, int& out) {
    auto found = record.fields.find(key);
    return found != record.fields.end() && readInt(found->second, out);
}

// The keys each record tag accepts. Returns the offending key, or an empty view when all are known.
std::string_view unknownKey(const Record& record) {
    static const std::map<std::string_view, std::set<std::string_view>, std::less<>> allowed = {
        {"gen", {"ring", "entry"}},
        {"incoming", {"dst", "src", "gen", "value", "relative"}},
        {"requires", {"dst", "src", "gen", "values"}},
        {"edge", {"src", "dst", "back"}},
        {"text", {"anchor", "gen", "phase"}},
        {"divergent", {"label"}},
    };
    const auto tag = allowed.find(record.tag);
    if (tag == allowed.end()) return {};  // an unknown TAG is reported by the dispatch
    for (const auto& [key, value] : record.fields) {
        (void)value;
        if (!tag->second.contains(key)) return key;
    }
    return {};
}

bool readAction(const Record& record, std::string_view key, uint64_t& out) {
    auto found = record.fields.find(key);
    if (found == record.fields.end()) return false;
    const std::string_view text = found->second;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), out);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size();
}

/// Whether every branch in \p source names another label than \p label, so that it only falls
/// through to it. A branch without a label is taken to jump there.
bool onlyFallsThroughTo(const BasicBlock& source, const std::string& label) {
    bool branches = false;
    for (const IRBase& node : source) {
        const auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst == nullptr || !isBranch(*inst)) continue;
        branches = true;
        const std::string target = getBranchTarget(*inst);
        if (target.empty() || target == label) return false;
    }
    return branches;
}

/// The blocks that run after \p source but not on every path: those reached from it without passing
/// its nearest post-dominator, or every block it reaches when it has none.
std::unordered_set<const BasicBlock*> divergentBlocks(const BasicBlock& source) {
    // What `source` reaches without passing `join`, and whether that includes an exit.
    const auto reach = [&source](const BasicBlock* join) {
        std::unordered_set<const BasicBlock*> seen;
        bool exits = false;
        std::vector<const BasicBlock*> work(source.getSuccessors().begin(),
                                            source.getSuccessors().end());
        while (!work.empty()) {
            const BasicBlock* block = work.back();
            work.pop_back();
            if (block == join || !seen.insert(block).second) continue;
            exits = exits || block->getSuccessors().empty();
            work.insert(work.end(), block->getSuccessors().begin(), block->getSuccessors().end());
        }
        return std::pair{std::move(seen), exits};
    };
    std::unordered_set<const BasicBlock*> nearest = reach(nullptr).first;
    for (const BasicBlock* join : std::unordered_set<const BasicBlock*>(nearest)) {
        auto [blocks, exits] = reach(join);
        if (!exits && blocks.size() < nearest.size()) nearest = std::move(blocks);
    }
    return nearest;
}

}  // namespace

std::shared_ptr<const GirFrameContract> parseGirFrameContract(std::string_view text,
                                                              std::string* error) {
    auto contract = std::make_shared<GirFrameContract>();
    bool marked = false;
    unsigned lineNumber = 0;
    const auto fail = [&](const std::string& what) {
        if (error) *error = "gir.frame_contract line " + std::to_string(lineNumber) + ": " + what;
        return nullptr;
    };

    std::istringstream stream{std::string(text)};
    for (std::string raw; std::getline(stream, raw);) {
        ++lineNumber;
        const std::string_view line = trimRecord(raw);
        if (line.empty() || line.front() == '#') continue;
        if (line == kGirFrameContractMarker) {
            marked = true;
            continue;
        }
        if (!marked) return fail("a record precedes the marker");

        const Record record = splitRecord(line);
        if (record.duplicateKey) return fail("'" + std::string(record.tag) + "' repeats a key");
        // A key this tag does not know is a typo, and splitRecord would otherwise drop it:
        // `relativ=1` would silently produce a non-relative incoming and shift every phase.
        // Only `gen` takes a positional word (its id); elsewhere one is a key that lost its `=`.
        if (record.positional.size() > (record.tag == "gen" ? 1u : 0u))
            return fail("'" + std::string(record.tag) + "' has a stray word '" +
                        std::string(record.positional.back()) + "'");
        if (const std::string_view unknown = unknownKey(record); !unknown.empty())
            return fail("'" + std::string(record.tag) + "' does not take '" + std::string(unknown) +
                        "='");
        if (record.tag == "gen") {
            GirGenerationSpec gen;
            if (record.positional.size() != 1 || !readInt(record.positional.front(), gen.id))
                return fail("gen needs one positional id");
            if (!readField(record, "ring", gen.ring) || !readField(record, "entry", gen.entry))
                return fail("gen needs ring= and entry=");
            if (gen.ring < 1) return fail("gen ring must be positive");
            if (!contract->generations.emplace(gen.id, gen).second)
                return fail("gen " + std::to_string(gen.id) + " is declared twice");
        } else if (record.tag == "incoming") {
            GirFrameIncomingSpec incoming;
            int relative = 0;
            if (record.fields.contains("relative") && !readField(record, "relative", relative))
                return fail("incoming relative= is not an integer");
            incoming.relative = relative != 0;
            if (!readAction(record, "dst", incoming.destinationAction) ||
                !readAction(record, "src", incoming.sourceAction) ||
                !readField(record, "gen", incoming.genId) ||
                !readField(record, "value", incoming.value))
                return fail("incoming needs dst=, src=, gen= and value=");
            contract->incomings.push_back(incoming);
        } else if (record.tag == "requires") {
            GirFrameRequiresSpec need;
            if (!readAction(record, "dst", need.destinationAction) ||
                !readAction(record, "src", need.sourceAction) ||
                !readField(record, "gen", need.genId))
                return fail("requires needs dst=, src= and gen=");
            auto values = record.fields.find("values");
            if (values == record.fields.end() || values->second.empty())
                return fail("requires needs a non-empty values=");
            std::string_view rest = values->second;
            while (!rest.empty()) {
                const size_t comma = rest.find(',');
                int value = 0;
                if (!readInt(rest.substr(0, comma), value))
                    return fail("requires values= is not a list of integers");
                need.values.push_back(value);
                if (comma == std::string_view::npos) break;
                rest = rest.substr(comma + 1);
            }
            contract->requires_.push_back(need);
        } else if (record.tag == "edge") {
            GirFrameEdgeSpec edge;
            int back = -1;
            if (!readAction(record, "src", edge.sourceAction) ||
                !readAction(record, "dst", edge.destinationAction) ||
                !readField(record, "back", back) || (back != 0 && back != 1))
                return fail("edge needs src=, dst= and back=0 or back=1");
            edge.back = back == 1;
            contract->cfgEdges.push_back(edge);
        } else if (record.tag == "text") {
            GirFrameTextSpec text;
            if (!readAction(record, "anchor", text.anchorAction) ||
                !readField(record, "gen", text.genId) || !readField(record, "phase", text.phase))
                return fail("text needs anchor=, gen= and phase=");
            contract->texts.push_back(text);
        } else if (record.tag == "divergent") {
            auto label = record.fields.find("label");
            if (label == record.fields.end() || label->second.empty())
                return fail("divergent needs a non-empty label=");
            contract->divergentLabels.emplace_back(label->second);
        } else {
            return fail("unknown record '" + std::string(record.tag) + "'");
        }
    }

    if (!marked) return fail("missing the marker line");
    contract->loaded = true;
    return contract;
}

std::shared_ptr<const GirFrameContract> declareGirFrameContract(GirFrameContract contract) {
    contract.loaded = true;
    return std::make_shared<const GirFrameContract>(std::move(contract));
}

void nameCopiedDivergentLabels(Function& function,
                               const std::map<std::string, std::string>& copyOf) {
    const auto copiesOf = [&](const GirFrameContract& contract) {
        std::vector<std::string> copies;
        for (const std::string& label : contract.divergentLabels)
            if (auto copy = copyOf.find(label); copy != copyOf.end())
                copies.push_back(copy->second);
        return copies;
    };
    if (const auto* contract = function.getStructMetaData<GirFrameContract>(kGirFrameContractKey)) {
        const std::vector<std::string> copies = copiesOf(*contract);
        if (copies.empty()) return;
        // The module and its other functions share the contract, so this function gets its own.
        auto named = std::make_shared<GirFrameContract>(*contract);
        named->divergentLabels.insert(named->divergentLabels.end(), copies.begin(), copies.end());
        function.setStructMetaData<GirFrameContract>(kGirFrameContractKey, std::move(named));
    } else if (auto text = function.getStringMetaData(kGirFrameContractKey); text) {
        // Left as it is when malformed: GirFrameAnalysis reports that.
        const auto parsed = parseGirFrameContract(*text);
        if (!parsed) return;
        for (const std::string& copy : copiesOf(*parsed)) *text += "\ndivergent label=" + copy;
        function.setStringMetaData(kGirFrameContractKey, std::move(*text));
    }
}

std::unordered_map<const BasicBlock*, GirBlockActions> girBlockActions(Function& function) {
    std::unordered_map<const BasicBlock*, GirBlockActions> perBlock;
    for (BasicBlock& block : function) {
        GirBlockActions& realized = perBlock[&block];
        for (IRBase& node : block) {
            const auto* inst = dyn_cast<StinkyInstruction>(&node);
            const auto* action = inst ? inst->getModifier<GirActionData>() : nullptr;
            if (!action) continue;
            if (!realized.realizes(action->actionId)) realized.actions.push_back(action->actionId);
            realized.anchors.insert(action->anchorAction);
        }
    }
    return perBlock;
}

std::set<GirAnchorTransition> girAnchorTransitions(Function& function,
                                                   const GirFrameAnalysis::Result& frames) {
    const auto realized = girBlockActions(function);
    std::set<GirAnchorTransition> transitions;
    for (BasicBlock& block : function) {
        const auto owner = frames.girBlockOf.find(&block);
        if (owner == frames.girBlockOf.end()) continue;
        std::vector<std::pair<BasicBlock*, bool>> work;
        for (BasicBlock* successor : block.getSuccessors())
            work.emplace_back(successor, frames.isBackEdge(&block, successor));
        std::set<std::pair<const BasicBlock*, bool>> seen;
        while (!work.empty()) {
            const auto [here, crossed] = work.back();
            work.pop_back();
            if (!seen.insert({here, crossed}).second) continue;
            const auto target = frames.girBlockOf.find(here);
            if (target == frames.girBlockOf.end()) {
                for (BasicBlock* successor : here->getSuccessors())
                    work.emplace_back(successor, crossed || frames.isBackEdge(here, successor));
                continue;
            }
            const auto entered = realized.find(here);
            const bool restarts =
                entered != realized.end() && entered->second.realizes(target->second);
            if (target->second != owner->second || crossed || restarts)
                transitions.insert({owner->second, target->second, crossed});
        }
    }
    return transitions;
}

int GirFrame::phaseOf(int genId) const {
    auto it = std::lower_bound(phases.begin(), phases.end(), genId,
                               [](const auto& item, int id) { return item.first < id; });
    return it != phases.end() && it->first == genId ? it->second : 0;
}

void GirFrame::setPhase(int genId, int phase) {
    auto it = std::lower_bound(phases.begin(), phases.end(), genId,
                               [](const auto& item, int id) { return item.first < id; });
    if (it != phases.end() && it->first == genId)
        it->second = phase;
    else
        phases.insert(it, {genId, phase});
}

size_t GirFrameHash::operator()(const GirFrame& frame) const {
    size_t result = 0;
    for (const auto& [gen, phase] : frame.phases)
        result ^= std::hash<int>{}(gen) ^
                  (std::hash<int>{}(phase) + 0x9e3779b9U + (result << 6U) + (result >> 2U));
    return result;
}

size_t GirFrameNodeHash::operator()(const GirFrameNode& node) const {
    size_t result = std::hash<const BasicBlock*>{}(node.block);
    result ^= GirFrameHash{}(node.frame) + 0x9e3779b9U + (result << 6U) + (result >> 2U);
    return result ^ (std::hash<uint64_t>{}(node.incomingAction) + 0x9e3779b9U + (result << 6U) +
                     (result >> 2U));
}

bool GirFrameAnalysis::Result::isBackEdge(const BasicBlock* from, const BasicBlock* to) const {
    return backEdges.contains({from, to});
}

bool GirFrameAnalysis::Result::insideOneGirBlock(const BasicBlock* from,
                                                 const BasicBlock* to) const {
    // The back edge IS the rotation, never a seam, however the two ends happen to be named.
    if (isBackEdge(from, to)) return false;
    auto source = girBlockOf.find(from);
    auto target = girBlockOf.find(to);
    if (source == girBlockOf.end() || target == girBlockOf.end()) return false;
    return source->second == target->second;
}

std::optional<uint64_t> GirFrameAnalysis::Result::girBlockOfNode(const GirFrameNode& node) const {
    auto owner = girBlockOf.find(node.block);
    if (owner != girBlockOf.end()) return owner->second;
    // An action-less piece carries the block it is still inside in `incomingAction`; 0 there is
    // the initial reset, i.e. no action has been seen on this path yet.
    if (node.incomingAction != 0) return node.incomingAction;
    return std::nullopt;
}

bool GirFrameAnalysis::Result::insideOneGirBlock(const GirFrameNode& from,
                                                 const GirFrameNode& to) const {
    if (isBackEdge(from.block, to.block)) return false;
    const std::optional<uint64_t> source = girBlockOfNode(from);
    const std::optional<uint64_t> target = girBlockOfNode(to);
    // Only two KNOWN and different GIR blocks are a crossing; an end no action has named says
    // nothing about distance.
    if (!source || !target) return true;
    return *source == *target;
}

BasicBlock* GirFrameAnalysis::Result::girSkipSource(const BasicBlock* block) const {
    auto owner = girBlockOf.find(block);
    if (owner == girBlockOf.end()) return nullptr;
    const uint64_t anchor = owner->second;
    const auto inGroup = [&](const BasicBlock* candidate) {
        auto found = girBlockOf.find(candidate);
        return found != girBlockOf.end() && found->second == anchor;
    };

    // Scope to the `inGroup`-connected component containing `block`: cloned realizations of one
    // GIR loop share an anchor across disjoint arms, so another clone's exit must not leak into
    // this realization's skip-source check.
    std::unordered_set<const BasicBlock*> component{block};
    std::deque<BasicBlock*> compWork{const_cast<BasicBlock*>(block)};
    while (!compWork.empty()) {
        BasicBlock* cur = compWork.front();
        compWork.pop_front();
        for (BasicBlock* pred : cur->getPredecessors())
            if (inGroup(pred) && component.insert(pred).second) compWork.push_back(pred);
        for (BasicBlock* succ : cur->getSuccessors())
            if (inGroup(succ) && component.insert(succ).second) compWork.push_back(succ);
    }

    // Walk the GIR block from where it is ENTERED, refusing `block`. Starting anywhere else would
    // call the group's own entry skippable, since leaving by the exit trivially avoids it.
    std::deque<BasicBlock*> work;
    std::unordered_set<const BasicBlock*> seen{block};
    for (const auto& [candidate, candidateAnchor] : girBlockOf) {
        if (candidateAnchor != anchor || candidate == block || !component.contains(candidate))
            continue;
        auto* entry = const_cast<BasicBlock*>(candidate);
        const auto& predecessors = entry->getPredecessors();
        if (!predecessors.empty() &&
            std::none_of(predecessors.begin(), predecessors.end(),
                         [&](BasicBlock* pred) { return !component.contains(pred); }))
            continue;
        if (seen.insert(entry).second) work.push_back(entry);
    }

    bool escapes = false;
    while (!work.empty()) {
        BasicBlock* node = work.front();
        work.pop_front();
        for (BasicBlock* successor : node->getSuccessors()) {
            if (successor == block) continue;
            if (!component.contains(successor)) {
                escapes = true;  // an agent left the GIR block without running `block`
                continue;
            }
            if (seen.insert(successor).second) work.push_back(successor);
        }
    }
    if (!escapes) return nullptr;

    // The branch that does the skipping enters `block`, so it is one of its PREDECESSORS. Reading
    // the answer off them, rather than off the blocks the walk reached, keeps the same candidates
    // in a CFG order: a hash map of pointers has none, and the seam must be the same every run.
    for (BasicBlock* predecessor : block->getPredecessors())
        if (predecessor != block && seen.contains(predecessor) &&
            predecessor->getSuccessors().size() > 1)
            return predecessor;
    return nullptr;
}

const GirDivergentRegion* GirFrameAnalysis::Result::divergentRegionOf(
    const BasicBlock* block) const {
    for (const GirDivergentRegion& region : divergentRegions)
        if (region.blocks.contains(block)) return &region;
    return nullptr;
}

const std::vector<GirFrame>& GirFrameAnalysis::Result::frames(const BasicBlock* block) const {
    static const std::vector<GirFrame> empty;
    auto it = blockFrames.find(const_cast<BasicBlock*>(block));
    return it == blockFrames.end() ? empty : it->second;
}

GirFrameAnalysis::Result GirFrameAnalysis::run(Function& function, AnalysisManager& AM) {
    Result result;
    const auto* encoded = function.getStructMetaData<GirFrameContract>(kGirFrameContractKey);
    std::shared_ptr<const GirFrameContract> parsed;
    if (!encoded) {
        // A hand-written contract arrives as text; the struct is what a producer installs.
        const auto text = function.getStringMetaData(kGirFrameContractKey);
        if (!text || text->empty()) return result;
        std::string problem;
        parsed = parseGirFrameContract(*text, &problem);
        if (!parsed) STINKY_UNREACHABLE(("GirFrameAnalysis: " + problem).c_str());
        encoded = parsed.get();
    }
    if (!encoded->loaded) return result;
    result.contract = *encoded;
    // A contract names actions in the producer's numbering; everything below this is internal.
    for (GirFrameIncomingSpec& in : result.contract.incomings) {
        in.destinationAction = girInternalActionId(in.destinationAction);
        in.sourceAction = girInternalActionId(in.sourceAction);
    }
    for (GirFrameRequiresSpec& need : result.contract.requires_) {
        need.destinationAction = girInternalActionId(need.destinationAction);
        need.sourceAction = girInternalActionId(need.sourceAction);
    }
    for (GirFrameEdgeSpec& edge : result.contract.cfgEdges) {
        edge.sourceAction = girInternalActionId(edge.sourceAction);
        edge.destinationAction = girInternalActionId(edge.destinationAction);
    }
    for (GirFrameTextSpec& text : result.contract.texts)
        text.anchorAction = girInternalActionId(text.anchorAction);

    std::unordered_map<StinkyInstruction*, size_t> instructionIndex;
    std::unordered_map<BasicBlock*, uint64_t> blockAnchorOrder;
    std::unordered_map<BasicBlock*, std::unordered_set<uint64_t>> blockActions;
    std::unordered_map<uint64_t, std::unordered_set<BasicBlock*>> anchorBlocks;
    std::unordered_set<uint64_t> realizedAnchors;
    for (BasicBlock& block : function) {
        size_t index = 0;
        for (IRBase& node : block) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (!inst) continue;
            instructionIndex[inst] = index++;
            if (const auto* action = inst->getModifier<GirActionData>()) {
                const uint64_t actionId = action->actionId;
                const uint64_t anchorAction = action->anchorAction;
                result.actionInstructions[actionId].push_back(inst);
                blockActions[&block].insert(actionId);
                // The action and what it touches are facts ABOUT THIS INSTRUCTION, so they come
                // off the modifier.  Legalization can split one rocisa instruction into several
                // carrying the same id, so only the first occurrence contributes its accesses.
                auto [spec, fresh] = result.contract.actions.try_emplace(
                    actionId, GirActionSpec{actionId, anchorAction, action->kind, {}});
                // A fence names what it guards and touches none of it, so it adds no access.
                if (fresh && action->kind != GirActionKind::Fence) {
                    for (const GirAccessData& touch : action->accesses) {
                        if (touch.ring < 1)
                            STINKY_UNREACHABLE("GirFrameAnalysis: access ring must be positive");
                        spec->second.accesses.push_back(result.contract.accesses.size());
                        result.contract.accesses.push_back(GirAccessSpec{
                            actionId, touch.isWrite, touch.genId, touch.ring, touch.gdelta,
                            touch.absolute, touch.crossAgent, touch.operand});
                    }
                }
                const uint64_t canonical = spec->second.anchorAction;
                realizedAnchors.insert(canonical);
                anchorBlocks[canonical].insert(&block);
                auto [order, inserted] = blockAnchorOrder.emplace(&block, actionId);
                if (inserted) {
                    result.girBlockOf[&block] = canonical;
                } else if (actionId > order->second) {
                    order->second = actionId;
                    result.girBlockOf[&block] = canonical;
                }
            }
        }
    }
    if (!result.contract.actions.empty() && result.actionInstructions.empty())
        STINKY_UNREACHABLE(
            "GirFrameAnalysis: frame contract imported but no GirActionData survived lowering");

    for (const std::string& label : result.contract.divergentLabels) {
        const auto target =
            std::find_if(function.begin(), function.end(),
                         [&](const BasicBlock& block) { return block.getLabel() == label; });
        // Overlooking the branch would let a fence stand where only some agents arrive.
        if (target == function.end())
            STINKY_UNREACHABLE(
                ("GirFrameAnalysis: no block has the divergent label " + label).c_str());
        for (BasicBlock& source : function) {
            const auto& successors = source.getSuccessors();
            if (std::find(successors.begin(), successors.end(), &*target) == successors.end())
                continue;
            // Such as the latch of a loop that ends right ahead of the label.
            if (onlyFallsThroughTo(source, label)) continue;
            GirDivergentRegion region{&source, divergentBlocks(source)};
            if (!region.blocks.empty()) result.divergentRegions.push_back(std::move(region));
        }
    }

    struct IncomingValue {
        int value = 0;
        bool relative = false;

        bool operator==(const IncomingValue&) const = default;
    };
    using IncomingValues = std::map<int, IncomingValue>;
    std::unordered_map<BasicBlock*, std::map<uint64_t, IncomingValues>> incomingValues;
    // `{destination block: {source action: {guard gen: values that may take this edge}}}` -- the
    // mirror of incomingValues: that one assigns a phase on an edge, this refuses one.
    std::unordered_map<BasicBlock*, std::map<uint64_t, std::map<int, std::set<int>>>>
        requiredValues;
    std::unordered_map<uint64_t, std::vector<BasicBlock*>> anchorEntries;
    for (const auto& [anchor, blocks] : anchorBlocks) {
        std::vector<BasicBlock*>& entries = anchorEntries[anchor];
        for (BasicBlock* block : blocks) {
            const auto& predecessors = block->getPredecessors();
            const bool entersGroup =
                predecessors.empty() ||
                std::any_of(predecessors.begin(), predecessors.end(),
                            [&](BasicBlock* pred) { return !blocks.contains(pred); });
            if (entersGroup) entries.push_back(block);
        }
        // A self-contained loop can have no predecessor outside its own logical action group.
        if (entries.empty()) entries.assign(blocks.begin(), blocks.end());
    }
    // An ANCHOR is a logical identity: a block names one whether or not an instruction carries
    // that exact id, so an edge endpoint is valid if it is a realized action OR a named anchor.
    std::unordered_set<uint64_t> namedActions;
    for (const auto& [actionId, action] : result.contract.actions) {
        namedActions.insert(actionId);
        namedActions.insert(action.anchorAction);
    }
    for (const GirFrameRequiresSpec& need : result.contract.requires_) {
        auto destinations = anchorEntries.find(need.destinationAction);
        if (destinations == anchorEntries.end()) continue;
        const std::set<int> values(need.values.begin(), need.values.end());
        for (BasicBlock* block : destinations->second) {
            auto [stored, inserted] =
                requiredValues[block][need.sourceAction].emplace(need.genId, values);
            if (!inserted && stored->second != values)
                STINKY_UNREACHABLE(
                    "GirFrameAnalysis: conflicting REQUIRES values for physical block");
        }
    }

    for (const GirFrameIncomingSpec& incoming : result.contract.incomings) {
        if (!result.contract.generations.contains(incoming.genId))
            STINKY_UNREACHABLE("GirFrameAnalysis: INCOMING names unknown generation");
        auto destinations = anchorEntries.find(incoming.destinationAction);
        const bool source = realizedAnchors.contains(incoming.sourceAction);
        const bool destination = destinations != anchorEntries.end();
        // The contract is MODULE scope and this is one function of it, so an edge between two
        // actions neither of which lands here belongs to another function. One end landing and the
        // other not is a dangling edge, which is still an error.
        if (!source && !destination) continue;
        if (!namedActions.contains(incoming.sourceAction) ||
            !namedActions.contains(incoming.destinationAction))
            STINKY_UNREACHABLE(
                ("GirFrameAnalysis: INCOMING names unknown action (src=" +
                 std::to_string(girExternalActionId(incoming.sourceAction)) +
                 (source ? " here" : " ABSENT") +
                 ", dst=" + std::to_string(girExternalActionId(incoming.destinationAction)) +
                 (destination ? " here" : " ABSENT") + ", function " + function.getName() + ")")
                    .c_str());
        if (!source || !destination)
            STINKY_UNREACHABLE(
                "GirFrameAnalysis: INCOMING action anchor has no physical realization");
        const int ring = result.contract.generations.at(incoming.genId).ring;
        int value = incoming.value % ring;
        if (value < 0) value += ring;
        for (BasicBlock* block : destinations->second) {
            auto [stored, inserted] = incomingValues[block][incoming.sourceAction].emplace(
                incoming.genId, IncomingValue{value, incoming.relative});
            if (!inserted && stored->second != IncomingValue{value, incoming.relative})
                STINKY_UNREACHABLE(
                    "GirFrameAnalysis: conflicting INCOMING values for physical block");
        }
    }

    std::unordered_map<const BasicBlock*, size_t> blockPos;
    for (BasicBlock& block : function) blockPos.emplace(&block, blockPos.size());
    const auto sortLoops = [&](const std::set<const Loop*>& loopSet) {
        std::vector<const Loop*> out(loopSet.begin(), loopSet.end());
        std::sort(out.begin(), out.end(), [&](const Loop* a, const Loop* b) {
            return blockPos.at(a->headerBB) < blockPos.at(b->headerBB);
        });
        return out;
    };

    const auto& loops = AM.getResult<LoopAnalysis>(function);
    std::unordered_map<int, std::vector<const Loop*>> genLoops;
    for (const auto& [genId, _gen] : result.contract.generations) {
        std::unordered_map<const Loop*, size_t> votes;
        bool realizedHere = false;
        for (const GirAccessSpec& access : result.contract.accesses) {
            if (access.genId != genId) continue;
            auto actionIt = result.actionInstructions.find(access.actionId);
            if (actionIt == result.actionInstructions.end()) continue;
            for (StinkyInstruction* inst : actionIt->second) {
                realizedHere = true;
                const Loop* loop = containingLoop(loops, inst->getParent());
                if (loop) ++votes[loop];
            }
        }
        // The contract is MODULE scope; a generation no access here realizes is another
        // function's and has no loop of ours to map to.
        if (!realizedHere) continue;
        const Loop* chosen = nullptr;
        size_t best = 0;
        bool tied = false;
        for (const Loop& candidate : loops) {
            auto vote = votes.find(&candidate);
            if (vote == votes.end()) continue;
            if (vote->second > best) {
                chosen = &candidate;
                best = vote->second;
                tied = false;
            } else if (vote->second == best) {
                tied = true;
            }
        }
        // An INCOMING names its destination block, so it says which loop rotates this generation
        // exactly; the vote only counts where accesses happen to sit, and an unequal split across
        // two loops is a silent majority rather than an error. When one logical GIR loop was
        // cloned into multiple pairwise-disjoint physical loops, all clones share the same
        // destinationAction anchor and map together.
        std::map<uint64_t, std::set<const Loop*>> relByDest;
        std::map<uint64_t, std::set<const Loop*>> allByDest;
        for (const GirFrameIncomingSpec& in : result.contract.incomings) {
            if (in.genId != genId) continue;
            auto destinations = anchorEntries.find(in.destinationAction);
            if (destinations == anchorEntries.end()) continue;
            for (BasicBlock* block : destinations->second) {
                const Loop* loop = containingLoop(loops, block);
                if (!loop) continue;
                allByDest[in.destinationAction].insert(loop);
                if (in.relative) relByDest[in.destinationAction].insert(loop);
            }
        }
        // A loop of several blocks can take an INCOMING at more than one of them: they agree when
        // each names the same loop, or the same clones of it.
        const auto singleDisjointGroup =
            [&](const std::map<uint64_t, std::set<const Loop*>>& byDest)
            -> std::vector<const Loop*> {
            if (byDest.empty()) return {};
            const std::set<const Loop*>& named = byDest.begin()->second;
            for (const auto& [_dest, landing] : byDest)
                if (landing != named) return {};
            std::vector<const Loop*> group = sortLoops(named);
            return areDisjointLoops(group) ? group : std::vector<const Loop*>{};
        };

        std::vector<const Loop*> resolved = singleDisjointGroup(relByDest);
        if (resolved.empty()) resolved = singleDisjointGroup(allByDest);
        if (!resolved.empty()) {
            genLoops[genId] = std::move(resolved);
        } else if (chosen && !tied) {
            genLoops[genId] = {chosen};
        } else if (!votes.empty()) {
            // Cloned realizations without an INCOMING inside the loop still tie identically on
            // votes; accept them only when every top-voted loop is pairwise disjoint and carries
            // the same GIR loop anchor.
            std::set<const Loop*> topSet;
            for (const Loop& candidate : loops) {
                auto vote = votes.find(&candidate);
                if (vote != votes.end() && vote->second == best) topSet.insert(&candidate);
            }
            std::vector<const Loop*> topLoops = sortLoops(topSet);
            std::optional<uint64_t> sharedAnchor;
            bool sameAnchor = topLoops.size() >= 2 && areDisjointLoops(topLoops);
            for (const Loop* loop : topLoops) {
                if (!sameAnchor) break;
                const std::optional<uint64_t> anchor =
                    loopGirAnchor(*loop, loops, result.girBlockOf, blockPos);
                if (!anchor) {
                    sameAnchor = false;
                } else if (!sharedAnchor) {
                    sharedAnchor = anchor;
                } else if (*sharedAnchor != *anchor) {
                    sameAnchor = false;
                }
            }
            if (sameAnchor)
                genLoops[genId] = std::move(topLoops);
            else
                STINKY_UNREACHABLE("GirFrameAnalysis: generation maps ambiguously to ST loops");
        } else if (std::any_of(result.contract.incomings.begin(), result.contract.incomings.end(),
                               [genId](const GirFrameIncomingSpec& in) {
                                   return in.genId == genId && in.relative;
                               })) {
            // Dropping it silently leaves its phase at 0 for the whole function, so every access
            // collapses onto `gdelta % ring` and distinct buffers alias onto one storage id.
            // A generation rotates exactly when a relative incoming advances it; a guard has none.
            STINKY_UNREACHABLE("GirFrameAnalysis: rotating generation maps to no ST loop");
        }
    }

    // Record cloned realizations of a single GIR loop (2+ pairwise-disjoint loops sharing one GIR
    // anchor) so downstream barrier placement can verify cross-clone workgroup barrier lockstep.
    std::map<uint64_t, std::set<const Loop*>> loopsByAnchor;
    for (const Loop& loop : loops) {
        const std::optional<uint64_t> anchor =
            loopGirAnchor(loop, loops, result.girBlockOf, blockPos);
        if (anchor) loopsByAnchor[*anchor].insert(&loop);
    }
    std::vector<std::pair<size_t, GirClonedLoopGroup>> orderedCloneGroups;
    for (const auto& [anchor, groupSet] : loopsByAnchor) {
        if (groupSet.size() < 2) continue;
        std::vector<const Loop*> groupLoops = sortLoops(groupSet);
        if (!areDisjointLoops(groupLoops)) continue;
        GirClonedLoopGroup group;
        group.anchor = anchor;
        for (const Loop* loop : groupLoops)
            group.realizations.push_back(loopBlocksInRPO(*loop, blockPos));
        orderedCloneGroups.emplace_back(blockPos.at(groupLoops.front()->headerBB),
                                        std::move(group));
    }
    std::sort(orderedCloneGroups.begin(), orderedCloneGroups.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (auto& [_pos, group] : orderedCloneGroups)
        result.clonedLoopGroups.push_back(std::move(group));

    for (const Loop& loop : loops) result.backEdges.emplace(loop.latchBB, loop.headerBB);

    GirFrame base;
    for (const auto& [genId, _] : result.contract.generations) base.setPhase(genId, 0);
    BasicBlock* entry = function.getEntryBlock();
    if (!entry) return result;

    using FrameState = std::pair<GirFrame, uint64_t>;
    std::unordered_map<BasicBlock*, std::set<FrameState>> frameSets;
    std::deque<GirFrameNode> work;
    frameSets[entry].insert({base, 0});
    work.push_back({entry, base, 0});
    size_t stateCount = 1;
    constexpr size_t kMaxFrameStates = 1U << 20U;
    // Can this frame take this edge?  A guard generation records which arm ran, so an edge the
    // arm cannot reach is refused -- an undecided guard satisfies every constraint, which is what
    // keeps a kernel with no correlated branches behaving exactly as before.
    auto edgeFeasible = [&](const GirFrameNode& node, BasicBlock* successor) {
        auto blockNeeds = requiredValues.find(successor);
        if (blockNeeds == requiredValues.end()) return true;
        uint64_t outgoingAction = node.incomingAction;
        auto anchor = result.girBlockOf.find(node.block);
        if (anchor != result.girBlockOf.end()) outgoingAction = anchor->second;
        auto source = blockNeeds->second.find(outgoingAction);
        if (source == blockNeeds->second.end()) return true;
        for (const auto& [genId, allowed] : source->second)
            if (!allowed.contains(node.frame.phaseOf(genId))) return false;
        return true;
    };

    auto advanceNode = [&](const GirFrameNode& node, BasicBlock* successor) {
        GirFrame next =
            advanceFrame(node.frame, node.block, successor, loops, genLoops, result.contract);
        uint64_t outgoingAction = node.incomingAction;
        auto anchor = result.girBlockOf.find(node.block);
        if (anchor != result.girBlockOf.end()) outgoingAction = anchor->second;
        auto blockIncoming = incomingValues.find(successor);
        if (blockIncoming != incomingValues.end()) {
            auto source = blockIncoming->second.find(outgoingAction);
            if (source != blockIncoming->second.end())
                for (const auto& [genId, incoming] : source->second) {
                    int value = incoming.value;
                    if (incoming.relative) {
                        const int ring = result.contract.generations.at(genId).ring;
                        value = (node.frame.phaseOf(genId) + value) % ring;
                    }
                    next.setPhase(genId, value);
                }
        }
        const bool successorHasActions = blockActions.find(successor) != blockActions.end() &&
                                         !blockActions.at(successor).empty();
        return GirFrameNode{successor, std::move(next), successorHasActions ? 0 : outgoingAction};
    };
    while (!work.empty()) {
        GirFrameNode node = std::move(work.front());
        work.pop_front();
        for (BasicBlock* succ : node.block->getSuccessors()) {
            if (!edgeFeasible(node, succ)) continue;
            GirFrameNode next = advanceNode(node, succ);
            if (frameSets[succ].insert({next.frame, next.incomingAction}).second) {
                if (++stateCount > kMaxFrameStates)
                    STINKY_UNREACHABLE("GirFrameAnalysis: finite frame graph exceeds bound");
                work.push_back(std::move(next));
            }
        }
    }

    // A state that can be entered and never left does not exist. Lowering spells one GIR edge as
    // a chain of scaffold branches, and those carry no action for a `requires` to name, so an arm
    // is admitted into a branch it cannot take and is only refused at the next block that owns an
    // action -- by then the state is built. Dropping it needs a fixpoint: losing one state can
    // leave the predecessor that reached it with no feasible exit of its own.
    for (bool pruned = true; pruned;) {
        pruned = false;
        for (BasicBlock& block : function) {
            auto states = frameSets.find(&block);
            if (states == frameSets.end() || block.getSuccessors().empty()) continue;
            for (auto state = states->second.begin(); state != states->second.end();) {
                const GirFrameNode node{&block, state->first, state->second};
                // An edge escapes only if the state it LANDS IN still stands: a successor dropped
                // on an earlier round is no exit either.
                const bool escapes = std::any_of(
                    block.getSuccessors().begin(), block.getSuccessors().end(),
                    [&](BasicBlock* succ) {
                        if (!edgeFeasible(node, succ)) return false;
                        const GirFrameNode next = advanceNode(node, succ);
                        auto landing = frameSets.find(succ);
                        return landing != frameSets.end() &&
                               landing->second.contains({next.frame, next.incomingAction});
                    });
                if (escapes) {
                    ++state;
                    continue;
                }
                state = states->second.erase(state);
                pruned = true;
            }
        }
    }

    // Program order, not `frameSets` order: a pointer-keyed hash map iterates differently
    // between runs, and the edge map keeps what it is given.
    for (BasicBlock& block : function) {
        auto states = frameSets.find(&block);
        if (states == frameSets.end()) continue;
        std::set<GirFrame> frames;
        for (const auto& [frame, _incomingAction] : states->second) frames.insert(frame);
        result.blockFrames[&block] = std::vector<GirFrame>(frames.begin(), frames.end());
        for (const auto& [frame, incomingAction] : states->second) {
            GirFrameNode node{&block, frame, incomingAction};
            auto& successors = result.edges[node];
            for (BasicBlock* succ : block.getSuccessors()) {
                if (!edgeFeasible(node, succ)) continue;
                // A state the prune dropped is gone: naming it here would hand a walk an edge to
                // a node the graph no longer holds, which reads as running off the end of it.
                GirFrameNode next = advanceNode(node, succ);
                auto landing = frameSets.find(succ);
                if (landing == frameSets.end() ||
                    !landing->second.contains({next.frame, next.incomingAction}))
                    continue;
                successors.push_back(std::move(next));
            }
        }
    }

    std::map<StorageKey, int> storageIds;
    for (size_t accessIndex = 0; accessIndex < result.contract.accesses.size(); ++accessIndex) {
        const GirAccessSpec& access = result.contract.accesses[accessIndex];
        auto actionSpec = result.contract.actions.find(access.actionId);
        auto instructions = result.actionInstructions.find(access.actionId);
        if (actionSpec == result.contract.actions.end() ||
            instructions == result.actionInstructions.end())
            continue;  // A folded GIR action can intentionally have no physical realization.
        bool realized = false;
        for (StinkyInstruction* inst : instructions->second) {
            if (!instructionRealizes(actionSpec->second.kind, *inst)) continue;
            realized = true;
            BasicBlock* block = inst->getParent();
            std::set<GirFrame> frames;
            for (const auto& [frame, _incomingAction] : frameSets.at(block)) frames.insert(frame);
            for (const GirFrame& frame : frames) {
                int generation = access.absoluteGeneration;
                if (generation < 0) {
                    if (access.genId < 0)
                        STINKY_UNREACHABLE(
                            "GirFrameAnalysis: relative shared access has no generation");
                    generation = frame.phaseOf(access.genId) + access.gdelta;
                }
                generation %= access.ring;
                if (generation < 0) generation += access.ring;
                const int storage = concreteStorage(access, generation, storageIds);
                result.storageRing[storage] = access.operand;
                result.occurrences.push_back({inst, instructionIndex.at(inst), accessIndex, frame,
                                              storage, result.occurrences.size()});
            }
        }
        // An action that survived lowering but whose kind matches none of its instructions drops
        // every access it declares -- no occurrence, so no hazard, no fence, and nothing says so.
        // Either the kind is mislabelled (an unknown `.stir` spelling parses to `Other`) or the
        // family above is missing the opcode that realizes it.
        if (!realized)
            STINKY_UNREACHABLE(("GirFrameAnalysis: action " +
                                std::to_string(girExternalActionId(access.actionId)) +
                                " declares kind " +
                                std::to_string(static_cast<int>(actionSpec->second.kind)) +
                                " but none of its instructions performs that access")
                                   .c_str());
    }

    return result;
}

GirFrameDistances::GirFrameDistances(const GirFrameAnalysis::Result& frames) {
    for (const auto& [node, successors] : frames.edges)
        for (const GirFrameNode& successor : successors)
            incoming[successor].emplace_back(node,
                                             frames.insideOneGirBlock(node, successor) ? 0 : 1);
}

GirFrameDistances::Steps GirFrameDistances::to(const std::vector<GirFrameNode>& targets) const {
    // An edge inside one GIR block costs nothing, so this is a 0-1 BFS: a node may be relaxed
    // after its visit.
    Steps best;
    std::deque<GirFrameNode> work;
    for (const GirFrameNode& target : targets)
        if (best.try_emplace(target, 0).second) work.push_back(target);
    while (!work.empty()) {
        const GirFrameNode node = std::move(work.front());
        work.pop_front();
        const int steps = best.at(node);
        auto from = incoming.find(node);
        if (from == incoming.end()) continue;
        for (const auto& [predecessor, advance] : from->second) {
            auto [slot, fresh] = best.try_emplace(predecessor, steps + advance);
            if (!fresh) {
                if (slot->second <= steps + advance) continue;
                slot->second = steps + advance;
            }
            if (advance == 0)
                work.push_front(predecessor);
            else
                work.push_back(predecessor);
        }
    }
    return best;
}

namespace {

/// Frame-graph facts every hazard walk shares, numbered once so a walk neither rescans the edge
/// map for its start nor hashes and copies a frame on every step.
struct CoverageGraph {
    static constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();

    struct Successor {
        uint32_t node = 0;
        int advance = 0;
    };

    std::vector<GirFrameNode> nodes;
    std::vector<std::vector<Successor>> successors;
    std::vector<uint32_t> blockOf;  // node -> block number
    std::unordered_map<const BasicBlock*, uint32_t> blockIds;
    /// Every node carrying a `(block, frame)`, in the order the edge map first names it.
    std::map<std::pair<const BasicBlock*, GirFrame>, std::vector<uint32_t>> byOccurrence;
    std::map<const BasicBlock*, std::map<const StinkyInstruction*, size_t>> pairWaitIndices;
    GirFrameDistances distances;
    std::map<std::pair<const BasicBlock*, GirFrame>, std::vector<int>> consumerSteps;

    explicit CoverageGraph(const GirFrameAnalysis::Result& frames) : distances(frames) {
        std::unordered_map<GirFrameNode, uint32_t, GirFrameNodeHash> ids;
        const auto idOf = [&](const GirFrameNode& node) {
            auto [entry, fresh] = ids.try_emplace(node, static_cast<uint32_t>(nodes.size()));
            if (fresh) {
                nodes.push_back(node);
                successors.emplace_back();
                blockOf.push_back(
                    blockIds.try_emplace(node.block, static_cast<uint32_t>(blockIds.size()))
                        .first->second);
                byOccurrence[{node.block, node.frame}].push_back(entry->second);
            }
            return entry->second;
        };
        for (const auto& [node, targets] : frames.edges) {
            const uint32_t source = idOf(node);
            for (const GirFrameNode& target : targets) {
                const uint32_t sink = idOf(target);
                successors[source].push_back(
                    {sink, frames.insideOneGirBlock(node, target) ? 0 : 1});
            }
        }
    }

    /// The steps from each node to the nearest one carrying `(block, frame)`, -1 when it reaches
    /// none.
    const std::vector<int>& stepsTo(const BasicBlock* block, const GirFrame& frame) {
        auto [entry, fresh] = consumerSteps.try_emplace({block, frame});
        if (!fresh) return entry->second;
        std::vector<GirFrameNode> targets;
        if (auto found = byOccurrence.find({block, frame}); found != byOccurrence.end())
            for (uint32_t node : found->second) targets.push_back(nodes[node]);
        const GirFrameDistances::Steps steps = distances.to(targets);
        entry->second.assign(nodes.size(), -1);
        for (size_t node = 0; node < nodes.size(); ++node)
            if (auto found = steps.find(nodes[node]); found != steps.end())
                entry->second[node] = found->second;
        return entry->second;
    }
};

/// A set of block numbers, for asking whether a walk entered any block that changed.
using BlockSet = std::vector<uint64_t>;

void addBlock(BlockSet& set, uint32_t block) {
    if (set.size() <= block / 64) set.resize(block / 64 + 1, 0);
    set[block / 64] |= uint64_t{1} << (block % 64);
}

bool intersects(const BlockSet& lhs, const BlockSet& rhs) {
    const size_t words = std::min(lhs.size(), rhs.size());
    for (size_t i = 0; i < words; ++i)
        if (lhs[i] & rhs[i]) return true;
    return false;
}

/// One hazard's cover. Internal: the walk is an implementation detail of the plan coverage, so
/// nothing outside asks a per-hazard path question for itself. \p entered collects the blocks
/// whose instructions were read, which are the only places \p alsoFences was asked about.
GirHazardFenceCover coverOfHazard(CoverageGraph& graph, const GirFrameHazard& hazard,
                                  const std::function<bool(const StinkyInstruction&)>& alsoFences,
                                  BlockSet* entered) {
    GirHazardFenceCover cover;

    struct Step {
        uint32_t producerNode = 0;
        uint32_t node = 0;
        size_t begin = 0;
        int gap = 0;
        StinkyInstruction* anchor = nullptr;
        uint32_t anchorNode = CoverageGraph::kNone;
        int anchorGap = 0;
    };

    const auto opensPair = [](const StinkyInstruction& inst) {
        return isBarrierSignal(inst) && isSplitBarrierAllWave(inst);
    };
    const auto closesPair = [](const StinkyInstruction& inst) {
        return isBarrierWait(inst) && isSplitBarrierAllWave(inst);
    };
    const auto matchingWaitIndex = [&](const StinkyInstruction* signal) -> std::optional<size_t> {
        const BasicBlock* block = signal ? signal->getParent() : nullptr;
        if (!block) return std::nullopt;
        auto [entry, fresh] = graph.pairWaitIndices.try_emplace(block);
        if (fresh) {
            const StinkyInstruction* pendingSignal = nullptr;
            size_t index = 0;
            for (const IRBase& ir : *block) {
                auto* inst = dyn_cast<const StinkyInstruction>(&ir);
                if (!inst) continue;
                const size_t here = index++;
                if (opensPair(*inst)) {
                    pendingSignal = inst;
                    continue;
                }
                if (closesPair(*inst) && pendingSignal) {
                    entry->second.emplace(pendingSignal, here);
                    pendingSignal = nullptr;
                    continue;
                }
                if (isBarrier(*inst)) pendingSignal = nullptr;
            }
        }
        auto wait = entry->second.find(signal);
        return wait == entry->second.end() ? std::nullopt : std::optional<size_t>{wait->second};
    };
    const auto scan = [&](Step& step, size_t end, bool includeVirtualAtEnd) {
        size_t index = 0;
        if (entered) addBlock(*entered, graph.blockOf[step.node]);
        for (IRBase& ir : *graph.nodes[step.node].block) {
            auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (!inst) continue;
            const size_t here = index++;
            if (here < step.begin) continue;
            if (here > end || (here == end && !includeVirtualAtEnd)) break;
            if (here == end) {
                if (alsoFences && alsoFences(*inst)) {
                    step.anchor = inst;
                    step.anchorNode = step.node;
                    step.anchorGap = step.gap;
                }
                break;
            }
            if (!(isWorkgroupBarrier(*inst) || (alsoFences && alsoFences(*inst)))) continue;
            // A signal is only the name of a completed split fence. If this path reaches its
            // consumer before the matching wait, keep the preceding completed fence as owner.
            if (opensPair(*inst) && end != std::numeric_limits<size_t>::max()) {
                const std::optional<size_t> wait = matchingWaitIndex(inst);
                if (wait && *wait >= end) continue;
            }
            if (closesPair(*inst) && step.anchor && step.anchorNode == step.node &&
                opensPair(*step.anchor))
                continue;
            step.anchor = inst;
            step.anchorNode = step.node;
            step.anchorGap = step.gap;
        }
    };

    const std::vector<int>& toConsumer =
        graph.stepsTo(hazard.consumer->getParent(), hazard.consumerFrame);
    std::deque<Step> work;
    if (auto producers =
            graph.byOccurrence.find({hazard.producer->getParent(), hazard.producerFrame});
        producers != graph.byOccurrence.end())
        for (uint32_t producerNode : producers->second)
            work.push_back({producerNode, producerNode, hazard.producerIndex + 1, 0, nullptr,
                            CoverageGraph::kNone, 0});

    using StateKey = std::tuple<uint32_t, uint32_t, size_t, int, StinkyInstruction*, uint32_t, int>;
    std::set<StateKey> seen;
    const auto keyOf = [](const Step& step) {
        return StateKey{step.producerNode, step.node,       step.begin,    step.gap,
                        step.anchor,       step.anchorNode, step.anchorGap};
    };
    for (const Step& step : work) seen.insert(keyOf(step));

    while (!work.empty()) {
        Step step = work.front();
        work.pop_front();
        const bool atConsumer = graph.nodes[step.node].block == hazard.consumer->getParent() &&
                                graph.nodes[step.node].frame == hazard.consumerFrame;

        // At the target gap but not yet at the consumer the walk must FALL THROUGH, not stop: a
        // successor inside the same GIR block costs nothing, so the consumer is still reachable.
        if (step.gap == hazard.gap && atConsumer && hazard.consumerIndex >= step.begin) {
            scan(step, hazard.consumerIndex, true);
            cover.hasHazardPath = true;
            if (!step.anchor) {
                cover.hasUnfencedPath = true;
                continue;
            }
            GirHazardFenceOwner owner{step.anchor, graph.nodes[step.producerNode],
                                      graph.nodes[step.anchorNode], graph.nodes[step.node],
                                      step.anchorGap};
            const bool duplicate = std::any_of(
                cover.owners.begin(), cover.owners.end(), [&](const GirHazardFenceOwner& prior) {
                    return prior.anchor == owner.anchor &&
                           prior.producerNode == owner.producerNode &&
                           prior.anchorNode == owner.anchorNode &&
                           prior.consumerNode == owner.consumerNode &&
                           prior.producerToAnchorGap == owner.producerToAnchorGap;
                });
            if (!duplicate) cover.owners.push_back(std::move(owner));
            continue;
        }

        if (atConsumer && hazard.consumerIndex >= step.begin) continue;

        scan(step, std::numeric_limits<size_t>::max(), false);
        for (const CoverageGraph::Successor& successor : graph.successors[step.node]) {
            // A path that cannot be at the consumer by then answers nothing. In an unrolled loop
            // that is nearly all of them.
            const int left = toConsumer[successor.node];
            if (left < 0 || step.gap + successor.advance + left > hazard.gap) continue;
            Step next{
                step.producerNode, successor.node, 0, step.gap + successor.advance, step.anchor,
                step.anchorNode,   step.anchorGap};
            if (seen.insert(keyOf(next)).second) work.push_back(next);
        }
    }

    return cover;
}

}  // namespace

GirPlanFenceCoverage buildGirPlanFenceCoverage(
    const GirFrameAnalysis::Result& frames, const GirFrameHazardAnalysis::Result& hazards,
    const std::function<bool(const StinkyInstruction&)>& alsoFences) {
    CoverageGraph graph(frames);
    GirPlanFenceCoverage coverage;
    coverage.byHazard.reserve(hazards.hazards.size());
    for (const GirFrameHazard& hazard : hazards.hazards)
        coverage.byHazard.push_back(coverOfHazard(graph, hazard, alsoFences, nullptr));
    return coverage;
}

struct GirPlanFenceCoverageCache::Impl {
    const GirFrameHazardAnalysis::Result& hazards;
    CoverageGraph graph;
    GirPlanFenceCoverage coverage;
    std::vector<BlockSet> entered;  // per hazard
    std::set<const StinkyInstruction*> marked;
    bool walked = false;
};

GirPlanFenceCoverageCache::GirPlanFenceCoverageCache(const GirFrameAnalysis::Result& frames,
                                                     const GirFrameHazardAnalysis::Result& hazards)
    : impl(new Impl{hazards, CoverageGraph(frames), {}, {}, {}, false}) {}

GirPlanFenceCoverageCache::~GirPlanFenceCoverageCache() = default;

const GirPlanFenceCoverage& GirPlanFenceCoverageCache::update(
    const std::set<const StinkyInstruction*>& marked) {
    std::vector<const StinkyInstruction*> flipped;
    std::set_symmetric_difference(marked.begin(), marked.end(), impl->marked.begin(),
                                  impl->marked.end(), std::back_inserter(flipped),
                                  marked.key_comp());
    BlockSet changed;
    for (const StinkyInstruction* inst : flipped) {
        auto block = impl->graph.blockIds.find(inst->getParent());
        if (block != impl->graph.blockIds.end()) addBlock(changed, block->second);
    }

    const std::function<bool(const StinkyInstruction&)> alsoFences =
        [&marked](const StinkyInstruction& inst) { return marked.count(&inst) != 0; };
    const size_t count = impl->hazards.hazards.size();
    impl->coverage.byHazard.resize(count);
    impl->entered.resize(count);
    for (size_t h = 0; h < count; ++h) {
        if (impl->walked && !intersects(impl->entered[h], changed)) continue;
        impl->entered[h].clear();
        impl->coverage.byHazard[h] =
            coverOfHazard(impl->graph, impl->hazards.hazards[h], alsoFences, &impl->entered[h]);
    }
    impl->marked = marked;
    impl->walked = true;
    return impl->coverage;
}

GirFenceWindowConstraints buildGirFenceWindowConstraints(
    const GirFrameAnalysis::Result& frames, const GirFrameHazardAnalysis::Result& hazards,
    const GirPlanFenceCoverage& coverage) {
    GirFenceWindowConstraints result;
    const size_t covered = std::min(hazards.hazards.size(), coverage.byHazard.size());
    if (covered == 0) return result;

    using PathKey = std::tuple<int, int, int, int, int, int>;
    const auto storageKey = [](int storage) { return PathKey{0, storage, 0, 0, 0, 0}; };
    const auto modeledRead = [](const GirAccessSpec& access) {
        return !access.isWrite && access.operand >= 0 && access.ring > 0 && access.genId >= 0 &&
               access.absoluteGeneration < 0;
    };
    const auto accessKey = [](const GirAccessSpec& access) {
        int phase = access.gdelta % access.ring;
        if (phase < 0) phase += access.ring;
        return PathKey{1,     access.operand,           access.ring, access.genId,
                       phase, access.absoluteGeneration};
    };

    std::vector<BasicBlock*> blocks;
    const auto rememberBlock = [&](BasicBlock* block) {
        if (block && std::find(blocks.begin(), blocks.end(), block) == blocks.end())
            blocks.push_back(block);
    };
    for (const auto& [action, instructions] : frames.actionInstructions) {
        (void)action;
        for (StinkyInstruction* inst : instructions)
            if (inst) rememberBlock(inst->getParent());
    }
    for (const GirAccessOccurrence& occurrence : frames.occurrences)
        if (occurrence.inst) rememberBlock(occurrence.inst->getParent());
    for (size_t h = 0; h < covered; ++h) {
        const GirFrameHazard& hazard = hazards.hazards[h];
        if (hazard.producer) rememberBlock(hazard.producer->getParent());
        if (hazard.consumer) rememberBlock(hazard.consumer->getParent());
        for (const GirHazardFenceOwner& owner : coverage.byHazard[h].owners)
            if (owner.anchor) rememberBlock(owner.anchor->getParent());
    }

    std::map<BasicBlock*, size_t> blockOrder;
    std::map<StinkyInstruction*, size_t> instructionOrder;
    std::map<StinkyInstruction*, StinkyInstruction*> splitWaits;
    for (size_t blockIndex = 0; blockIndex < blocks.size(); ++blockIndex) {
        BasicBlock* block = blocks[blockIndex];
        blockOrder[block] = blockIndex;
        size_t next = 0;
        StinkyInstruction* pendingSignal = nullptr;
        for (IRBase& ir : *block) {
            auto* here = dyn_cast<StinkyInstruction>(&ir);
            if (!here) continue;
            instructionOrder[here] = next++;
            if (isBarrierSignal(*here) && isSplitBarrierAllWave(*here)) {
                pendingSignal = here;
                continue;
            }
            if (isBarrierWait(*here) && isSplitBarrierAllWave(*here) && pendingSignal) {
                splitWaits[pendingSignal] = here;
                pendingSignal = nullptr;
                continue;
            }
            if (isBarrier(*here)) pendingSignal = nullptr;
        }
    }

    std::map<StinkyInstruction*, std::vector<const GirAccessSpec*>> reads;
    std::set<std::pair<StinkyInstruction*, size_t>> seen;
    for (const GirAccessOccurrence& occurrence : frames.occurrences) {
        if (occurrence.accessIndex >= frames.contract.accesses.size() ||
            !isDSRead(*occurrence.inst))
            continue;
        const GirAccessSpec& access = frames.contract.accesses[occurrence.accessIndex];
        if (modeledRead(access) && seen.emplace(occurrence.inst, occurrence.accessIndex).second)
            reads[occurrence.inst].push_back(&access);
        instructionOrder[occurrence.inst] = occurrence.instructionIndex;
    }

    std::map<StinkyInstruction*, std::set<PathKey>> ownedPaths;
    std::vector<StinkyInstruction*> anchors;
    std::set<StinkyInstruction*> seenAnchors;
    for (size_t h = 0; h < covered; ++h) {
        const GirFrameHazard& hazard = hazards.hazards[h];
        if (!hazard.crossAgent) continue;
        for (const GirHazardFenceOwner& owner : coverage.byHazard[h].owners)
            if (splitWaits.contains(owner.anchor) && seenAnchors.insert(owner.anchor).second)
                anchors.push_back(owner.anchor);
    }
    for (size_t h = 0; h < covered; ++h) {
        const GirFrameHazard& hazard = hazards.hazards[h];
        if (!hazard.crossAgent || hazard.kind != GirHazardKind::WAR || !hazard.producer) continue;
        std::set<PathKey> keys;
        if (auto producerReads = reads.find(hazard.producer); producerReads != reads.end())
            for (const GirAccessSpec* access : producerReads->second)
                keys.insert(accessKey(*access));
        if (keys.empty() && hazard.storage >= 0) keys.insert(storageKey(hazard.storage));
        for (const GirHazardFenceOwner& owner : coverage.byHazard[h].owners) {
            if (!splitWaits.contains(owner.anchor)) continue;
            ownedPaths[owner.anchor].insert(keys.begin(), keys.end());
        }
    }
    std::sort(anchors.begin(), anchors.end(), [&](StinkyInstruction* lhs, StinkyInstruction* rhs) {
        if (lhs->getParent() != rhs->getParent())
            return blockOrder.at(lhs->getParent()) < blockOrder.at(rhs->getParent());
        return instructionOrder.at(lhs) < instructionOrder.at(rhs);
    });

    struct PathMembers {
        std::vector<StinkyInstruction*> precedingExact;
        std::vector<StinkyInstruction*> before;
        std::vector<StinkyInstruction*> after;
    };
    for (StinkyInstruction* anchor : anchors) {
        StinkyInstruction* wait = splitWaits.at(anchor);
        BasicBlock* block = anchor->getParent();
        const size_t signalIndex = instructionOrder.at(anchor);
        const size_t waitIndex = instructionOrder.at(wait);
        std::map<PathKey, PathMembers> paths;
        const auto appendUnique = [](std::vector<StinkyInstruction*>& values,
                                     StinkyInstruction* value) {
            if (std::find(values.begin(), values.end(), value) == values.end())
                values.push_back(value);
        };
        const auto record = [&](const PathKey& key, StinkyInstruction* read) {
            if (!read || read->getParent() != block) return;
            const size_t readIndex = instructionOrder.at(read);
            if (readIndex < signalIndex)
                appendUnique(paths[key].before, read);
            else if (readIndex > waitIndex)
                appendUnique(paths[key].after, read);
        };
        const auto recordDirect = [&](const PathKey& key, StinkyInstruction* read) {
            if (!read || read->getParent() != block) return;
            if (instructionOrder.at(read) < signalIndex)
                appendUnique(paths[key].precedingExact, read);
            else
                record(key, read);
        };

        for (size_t h = 0; h < covered; ++h) {
            const GirFrameHazard& hazard = hazards.hazards[h];
            if (!hazard.crossAgent || hazard.kind != GirHazardKind::WAR || hazard.gap <= 0 ||
                !hazard.producer)
                continue;
            const bool alreadyOwned = std::any_of(
                coverage.byHazard[h].owners.begin(), coverage.byHazard[h].owners.end(),
                [&](const GirHazardFenceOwner& owner) { return owner.anchor == anchor; });
            auto producerReads = reads.find(hazard.producer);

            if (!alreadyOwned && hazard.producer->getParent() == block) {
                if (producerReads == reads.end() || producerReads->second.empty()) {
                    const PathKey key = storageKey(hazard.storage);
                    if (ownedPaths[anchor].contains(key)) recordDirect(key, hazard.producer);
                } else {
                    for (const GirAccessSpec* access : producerReads->second) {
                        const PathKey key = accessKey(*access);
                        if (ownedPaths[anchor].contains(key)) recordDirect(key, hazard.producer);
                    }
                }
            }
            if (producerReads == reads.end() || producerReads->second.empty()) continue;

            for (const auto& [localInst, localReads] : reads) {
                if (localInst->getParent() != block ||
                    (alreadyOwned && localInst == hazard.producer))
                    continue;
                for (const GirAccessSpec* local : localReads) {
                    for (const GirAccessSpec* source : producerReads->second) {
                        if (local->operand != source->operand || local->ring != source->ring ||
                            local->genId != source->genId ||
                            local->absoluteGeneration != source->absoluteGeneration)
                            continue;
                        const int delta = local->gdelta - source->gdelta;
                        const bool ringAlias = delta != 0 && delta % local->ring == 0;
                        const bool nonNeighbor = hazard.gap > 1 && delta == 0;
                        if (ringAlias && hazard.producerAction >= hazard.consumerAction) continue;
                        if (ringAlias || nonNeighbor) record(accessKey(*local), localInst);
                    }
                }
            }
        }

        if (paths.empty()) continue;
        auto& anchorPaths = result.byAnchor[anchor];
        const auto inProgramOrder = [&](StinkyInstruction* lhs, StinkyInstruction* rhs) {
            return instructionOrder.at(lhs) < instructionOrder.at(rhs);
        };
        for (auto& [key, members] : paths) {
            (void)key;
            std::sort(members.precedingExact.begin(), members.precedingExact.end(), inProgramOrder);
            std::sort(members.before.begin(), members.before.end(), inProgramOrder);
            std::sort(members.after.begin(), members.after.end(), inProgramOrder);
            GirFenceWindowPath path;
            path.precedingExactReads = std::move(members.precedingExact);
            path.readsBeforeSignal = std::move(members.before);
            path.readsAfterWait = std::move(members.after);
            anchorPaths.push_back(std::move(path));
        }
    }
    return result;
}

GirFrameHazardAnalysis::Result GirFrameHazardAnalysis::run(Function& function,
                                                           AnalysisManager& AM) {
    Result result;
    const auto& frames = AM.getResult<GirFrameAnalysis>(function);
    if (frames.empty()) return result;

    OccurrenceRegistry registry;
    OccurrencesByNode occurrences;
    for (const GirAccessOccurrence& occurrence : frames.occurrences) {
        LiveTouchKey key{occurrence.frame, {occurrence.occurrenceOrder}};
        if (!registry.emplace(key, &occurrence).second)
            STINKY_UNREACHABLE("GirFrameHazardAnalysis found a duplicate dynamic touch");
        occurrences[{occurrence.inst->getParent(), occurrence.frame}].push_back(&occurrence);
    }
    for (auto& [node, touches] : occurrences) {
        (void)node;
        std::sort(touches.begin(), touches.end(), [](const auto* a, const auto* b) {
            if (a->instructionIndex != b->instructionIndex)
                return a->instructionIndex < b->instructionIndex;
            return a->occurrenceOrder < b->occurrenceOrder;
        });
    }

    auto incoming = reachingHazards(frames, occurrences, registry);
    std::set<std::tuple<int, LiveTouchKey, LiveTouchKey, int>> emitted;
    const HazardEmitter emit = [&](const GirAccessOccurrence& producer,
                                   const GirAccessOccurrence& consumer, int gap) {
        const GirAccessSpec& producerSpec = frames.contract.accesses[producer.accessIndex];
        const GirAccessSpec& consumerSpec = frames.contract.accesses[consumer.accessIndex];
        GirHazardKind kind = GirHazardKind::WAR;
        if (producerSpec.isWrite)
            kind = consumerSpec.isWrite ? GirHazardKind::WAW : GirHazardKind::RAW;
        if (!producerSpec.isWrite && !consumerSpec.isWrite) return;

        // The LDS stores of one action are the pieces of one fill: each wave writes its own part of
        // the storage, so between two of them there is an order to keep but no other wave to fence.
        const bool oneFill = kind == GirHazardKind::WAW && gap == 0 &&
                             producer.frame == consumer.frame &&
                             producer.inst->getParent() == consumer.inst->getParent() &&
                             producer.instructionIndex < consumer.instructionIndex &&
                             actionOf(producer.inst) == actionOf(consumer.inst) &&
                             isDSWrite(*producer.inst) && isDSWrite(*consumer.inst);
        // NumWaves is the matrix instruction's wave group, and a kernel without one leaves it 0
        // whatever its workgroup holds, so only a stated single wave overrules the accesses.
        const bool crossAgent = !oneFill && function.getGemmTileConfig().NumWaves != 1 &&
                                (producerSpec.crossAgent || consumerSpec.crossAgent);
        // The walk counts frame-graph nodes, which reduces mod the ring: a loop-carried pair
        // exactly one ring period apart lands back on the SAME node and reports 0. The unreduced
        // gdeltas recover that span only when program order proves the edge wraps around the
        // block. If the producer already precedes the consumer, 0 is the real same-trip gap for
        // both same- and cross-agent hazards; a barrier does not turn logical generation distance
        // into execution distance or retire the producer's completion counter.
        // Only a reported 0 is repaired: the span is a GENERATION count the graph need not
        // spell in that many nodes, so it may not override a distance the walk realized.
        if (gap == 0 && producer.inst->getParent() == consumer.inst->getParent() &&
            producerSpec.genId == consumerSpec.genId &&
            producer.instructionIndex >= consumer.instructionIndex &&
            producerSpec.absoluteGeneration < 0 && consumerSpec.absoluteGeneration < 0) {
            const int span = consumerSpec.gdelta - producerSpec.gdelta;
            if (span > gap) gap = span;
        }

        LiveTouchKey producerKey{producer.frame, {producer.occurrenceOrder}};
        LiveTouchKey consumerKey{consumer.frame, {consumer.occurrenceOrder}};
        if (!emitted.emplace(static_cast<int>(kind), producerKey, consumerKey, gap).second) return;
        result.hazards.push_back({kind, producer.inst, consumer.inst, producer.instructionIndex,
                                  consumer.instructionIndex, producer.frame, consumer.frame, gap,
                                  crossAgent, actionOf(producer.inst), actionOf(consumer.inst),
                                  producer.storage, producer.occurrenceOrder,
                                  consumer.occurrenceOrder});
    };

    // Emit in program order, by POSITION: a label carries a per-run suffix, so ordering on it is
    // as unstable as the address it replaced.
    std::unordered_map<const BasicBlock*, size_t> position;
    for (BasicBlock& block : function) position.emplace(&block, position.size());
    const auto positionOf = [&position](const BasicBlock* block) {
        auto found = position.find(block);
        return found == position.end() ? std::numeric_limits<size_t>::max() : found->second;
    };
    std::vector<const GirFrameNode*> order;
    order.reserve(incoming.size());
    for (const auto& [node, _state] : incoming) order.push_back(&node);
    std::sort(order.begin(), order.end(), [&](const GirFrameNode* lhs, const GirFrameNode* rhs) {
        const size_t left = positionOf(lhs->block), right = positionOf(rhs->block);
        if (left != right) return left < right;
        if (!(lhs->frame == rhs->frame)) return lhs->frame < rhs->frame;
        return lhs->incomingAction < rhs->incomingAction;
    });
    for (const GirFrameNode* node : order) {
        auto touches = occurrences.find(*node);
        static const std::vector<const GirAccessOccurrence*> empty;
        (void)walkHazards(*node, touches == occurrences.end() ? empty : touches->second,
                          incoming.at(*node), frames.contract, registry, &emit);
    }

    std::sort(result.hazards.begin(), result.hazards.end(), GirFrameHazardLess{});
    return result;
}

}  // namespace stinkytofu
