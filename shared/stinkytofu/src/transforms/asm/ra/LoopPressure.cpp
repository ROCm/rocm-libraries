// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/ra/LoopPressure.hpp"

#include <algorithm>
#include <iterator>
#include <numeric>
#include <optional>
#include <span>
#include <unordered_set>

#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/VgprMsbEncoding.hpp"
#include "stinkytofu/ir/asm/ssa/SSAOperandUnits.hpp"
#include "stinkytofu/ir/asm/ssa/StinkyOpOperand.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationConstraints.hpp"

namespace stinkytofu {
namespace {

using Roles = std::vector<std::optional<PressureKind>>;
using BlockSet = std::unordered_set<const BasicBlock*>;

/// A merge and its inputs share a register by construction, so they share a
/// role: a fragment loaded for the next trip flows into the merge the WMMA
/// reads, and is as much a fragment as the merge is. Each value takes the
/// first-declared role anywhere in its group.
void shareRolesAcrossMerges(const Function& function, Roles& roles) {
    std::vector<SSAValueID> parent(roles.size());
    std::iota(parent.begin(), parent.end(), SSAValueID{0});
    auto find = [&](SSAValueID id) {
        while (parent[id] != id) id = parent[id] = parent[parent[id]];
        return id;
    };
    for (const BasicBlock& block : function) {
        for (const SSABlockArgument& argument : block.ssaArguments()) {
            if (argument.value == nullptr || argument.value->valueId() >= roles.size()) continue;
            for (const SSABlockIncoming& incoming : argument.incoming) {
                const StinkySSAValue* input = incoming.use ? incoming.use->value() : nullptr;
                if (input == nullptr || input->valueId() >= roles.size()) continue;
                parent[find(input->valueId())] = find(argument.value->valueId());
            }
        }
    }
    Roles best(roles.size());
    for (SSAValueID id = 1; id < roles.size(); ++id) {
        std::optional<PressureKind>& group = best[find(id)];
        if (roles[id].has_value() && (!group.has_value() || *roles[id] < *group)) group = roles[id];
    }
    for (SSAValueID id = 1; id < roles.size(); ++id) roles[id] = best[find(id)];
}

/// The matrix role of every value a matrix instruction names, indexed by ID.
/// A value named in two roles keeps the one declared first, so an accumulator
/// that another instruction reads as a fragment is still an accumulator.
Roles matrixRoles(const Function& function, size_t valueCount) {
    Roles roles(valueCount + 1);
    const RegClassSet& lifted = function.ssaArena().liftedClasses();
    for (const BasicBlock& block : function) {
        for (const IRBase& ir : block) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr || !inst->hasAttachedSSA() || !isMatrixInstruction(*inst)) continue;
            const OperandGroups groups = operandGroupsOf(*inst, lifted);
            forEachVgprOperandField(
                *inst, [&](const StinkyRegister& reg, size_t operand, bool isDest, int slot) {
                    if (!reg.isRegister() || reg.reg.type != RegType::V) return;
                    // The dst and src2 slots are the accumulator's, as in
                    // ProducerPinAccumulator.
                    PressureKind role = PressureKind::Fragment;
                    if (slot < 0)
                        role = PressureKind::Scale;
                    else if (slot >= 2)
                        role = PressureKind::Accumulator;
                    for (const SSAValueID id : groups.at(operand, isDest)) {
                        if (id == kInvalidSSAValueID || id > valueCount) continue;
                        if (!roles[id].has_value() || role < *roles[id]) roles[id] = role;
                    }
                });
        }
    }
    shareRolesAcrossMerges(function, roles);
    return roles;
}

/// The block each block argument belongs to, indexed by ID. Undefined live-ins
/// are arguments of the entry block, so this places them there.
std::vector<const BasicBlock*> argumentBlocks(const Function& function, size_t valueCount) {
    std::vector<const BasicBlock*> blocks(valueCount + 1, nullptr);
    for (const BasicBlock& block : function) {
        for (const SSABlockArgument& argument : block.ssaArguments()) {
            if (argument.value == nullptr || argument.value->valueId() > valueCount) continue;
            blocks[argument.value->valueId()] = &block;
        }
    }
    return blocks;
}

/// True when \p value is read in \p loop: by an instruction in one of its
/// blocks, or as an input to a merge at one of them.
bool readIn(const StinkySSAValue& value, const BlockSet& loop) {
    for (const StinkyOpOperand* use : value.uses()) {
        const BasicBlock* block =
            use->owner() != nullptr ? use->owner()->getParentBlock() : use->ownerBlock();
        if (block != nullptr && loop.contains(block)) return true;
    }
    return false;
}

/// The blocks of \p loop its header reaches without leaving them, which are
/// the blocks a trip can run. For a loop entered at two points, detectLoops
/// walks back from the latch past the other entry, to blocks no trip runs.
BlockSet cycleOf(const Loop& loop) {
    const BlockSet body(loop.bodyBBs.begin(), loop.bodyBBs.end());
    BlockSet cycle{loop.headerBB};
    std::vector<const BasicBlock*> work{loop.headerBB};
    while (!work.empty()) {
        const BasicBlock* block = work.back();
        work.pop_back();
        for (const BasicBlock* next : block->getSuccessors()) {
            if (body.contains(next) && cycle.insert(next).second) work.push_back(next);
        }
    }
    return cycle;
}

/// True when \p range covers every point of every block in \p blocks.
bool coversAll(const LiveRange& range, std::span<const LiveSegment> blocks) {
    const std::span<const LiveSegment> segments = range.segments();
    for (const LiveSegment& block : blocks) {
        // Segments are disjoint and never adjacent, so a covered block lies
        // inside the last segment starting at or before it.
        const auto after =
            std::upper_bound(segments.begin(), segments.end(), block.start,
                             [](SlotIndex point, const LiveSegment& s) { return point < s.start; });
        if (after == segments.begin() || std::prev(after)->end < block.end) return false;
    }
    return true;
}

}  // namespace

const char* pressureKindName(PressureKind kind) {
    switch (kind) {
        case PressureKind::Accumulator:
            return "acc";
        case PressureKind::Fragment:
            return "frag";
        case PressureKind::Scale:
            return "scale";
        case PressureKind::Passenger:
            return "passengers";
        case PressureKind::Invariant:
            return "invariant";
        case PressureKind::Local:
            return "local";
    }
    return "?";
}

std::vector<LoopPressure> measureLoopPressure(const Function& function,
                                              const SSALiveIntervals& intervals,
                                              const std::vector<Loop>& loops) {
    std::vector<LoopPressure> measured(loops.size());
    for (size_t i = 0; i < loops.size(); ++i) measured[i].loop = &loops[i];
    if (intervals.empty() || loops.empty()) return measured;

    const SSAArena& arena = function.ssaArena();
    const SSASlotIndexes& slots = intervals.slots();
    const size_t valueCount = intervals.valueCount();

    // VGPR units live at each point: a difference array over the segments,
    // then its running sum.
    std::vector<SSAValueID> vgprs;
    std::vector<int64_t> live(slots.slotCount() + 1, 0);
    for (SSAValueID id = 1; id <= valueCount; ++id) {
        const StinkySSAValue* value = arena.get(id);
        if (value == nullptr || value->type().regType != RegType::V) continue;
        vgprs.push_back(id);
        const int64_t width = std::max<int64_t>(1, value->type().dwordWidth);
        for (const LiveSegment& segment : intervals.rangeOf(id).segments()) {
            live[segment.start] += width;
            live[segment.end] -= width;
        }
    }
    for (size_t slot = 1; slot < live.size(); ++slot) live[slot] += live[slot - 1];

    const Roles roles = matrixRoles(function, valueCount);
    const std::vector<const BasicBlock*> arguments = argumentBlocks(function, valueCount);

    for (LoopPressure& entry : measured) {
        const Loop& loop = *entry.loop;
        const BlockSet members = cycleOf(loop);
        std::vector<LiveSegment> blocks;
        for (const BasicBlock* block : members)
            blocks.push_back({slots.blockStart(block), slots.blockEnd(block)});
        std::sort(blocks.begin(), blocks.end(),
                  [](const LiveSegment& a, const LiveSegment& b) { return a.start < b.start; });

        for (const LiveSegment& block : blocks) {
            for (SlotIndex slot = block.start; slot < block.end; ++slot) {
                if (live[slot] <= static_cast<int64_t>(entry.peak)) continue;
                entry.peak = static_cast<uint32_t>(live[slot]);
                entry.peakSlot = slot;
            }
        }

        // Only a value live at the peak is counted, and only one live at the
        // header can be a passenger, so nothing else needs a kind.
        const SlotIndex header = slots.blockStart(loop.headerBB);
        for (const SSAValueID id : vgprs) {
            const LiveRange& range = intervals.rangeOf(id);
            const bool atPeak =
                entry.peakSlot != SSASlotIndexes::kInvalidSlot && range.covers(entry.peakSlot);
            if (!atPeak && !range.covers(header)) continue;

            const StinkySSAValue& value = *arena.get(id);
            const BasicBlock* defined =
                value.defOp() != nullptr ? value.defOp()->getParentBlock() : arguments[id];
            const bool definedOutside = defined == nullptr || !members.contains(defined);
            const bool read = readIn(value, members);
            PressureKind kind = PressureKind::Local;
            if (roles[id].has_value())
                kind = *roles[id];
            else if (definedOutside && !read && coversAll(range, blocks))
                kind = PressureKind::Passenger;
            else if (definedOutside && read)
                kind = PressureKind::Invariant;

            if (kind == PressureKind::Passenger) entry.passengers.push_back(id);
            if (atPeak)
                entry.byKind[static_cast<size_t>(kind)] +=
                    std::max<uint32_t>(1, value.type().dwordWidth);
        }
    }
    return measured;
}

}  // namespace stinkytofu
