/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/GirFrameDumpPass.hpp"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <ostream>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"

namespace {
using namespace stinkytofu;

/// A record list: comma-separated, `-` when empty, so a value never holds a space.
template <typename Range, typename Format>
std::string joined(const Range& values, Format format) {
    std::string out;
    for (const auto& value : values) {
        if (!out.empty()) out += ',';
        out += format(value);
    }
    return out.empty() ? "-" : out;
}

std::string external(uint64_t internal) {
    return std::to_string(girExternalActionId(internal));
}

std::string labelOf(const BasicBlock* block) {
    return block == nullptr || block->getLabel().empty() ? "-" : block->getLabel();
}

const char* hazardName(GirHazardKind kind) {
    switch (kind) {
        case GirHazardKind::RAW:
            return "RAW";
        case GirHazardKind::WAR:
            return "WAR";
        case GirHazardKind::WAW:
            return "WAW";
    }
    return "?";
}

/// The actions a block realizes, in program order, and the anchors they hang from.
struct BlockActions {
    std::vector<uint64_t> actions;
    std::set<uint64_t> anchors;

    bool realizes(uint64_t action) const {
        for (uint64_t realized : actions)
            if (realized == action) return true;
        return false;
    }
};

class GirFrameDumpPass final : public Pass {
   public:
    static char ID;

    GirFrameDumpPass(std::string path, int64_t actionTagCount)
        : path(std::move(path)), actionTagCount(actionTagCount) {}

    const char* getName() const override {
        return "GIR Frame Dump";
    }

    PassID getPassID() const override {
        return &ID;
    }

    PreservedAnalyses run(Function& function, PassContext& ctx, AnalysisManager& AM) override {
        if (path.empty()) return PreservedAnalyses::all();
        const auto& frames = AM.getResult<GirFrameAnalysis>(function);
        if (frames.empty()) return PreservedAnalyses::all();
        const auto& hazards = AM.getResult<GirFrameHazardAnalysis>(function);
        if (path == "-") {
            dump(std::cout, function, ctx, frames, hazards);
            return PreservedAnalyses::all();
        }
        // Appended: one kernel can analyse more than one region function.
        std::ofstream out(path, std::ios::out | std::ios::app);
        if (!out)
            std::cerr << "[StinkyTofu] WARNING: cannot write the GIR frame dump to " << path
                      << "\n";
        else
            dump(out, function, ctx, frames, hazards);
        return PreservedAnalyses::all();
    }

   private:
    void dump(std::ostream& out, Function& function, PassContext& ctx,
              const GirFrameAnalysis::Result& frames,
              const GirFrameHazardAnalysis::Result& hazards) const {
        out << "gir-frame-dump side=backend function=" << function.getName()
            << " num_waves=" << ctx.getGemmTileConfig().NumWaves
            << " action_tag_count=" << actionTagCount << "\n";

        std::map<const BasicBlock*, BlockActions> perBlock;
        for (BasicBlock& block : function) {
            BlockActions& realized = perBlock[&block];
            for (IRBase& node : block) {
                const auto* inst = dyn_cast<StinkyInstruction>(&node);
                const auto* action = inst ? inst->getModifier<GirActionData>() : nullptr;
                if (!action) continue;
                if (!realized.realizes(action->actionId))
                    realized.actions.push_back(action->actionId);
                realized.anchors.insert(action->anchorAction);
            }
        }

        for (BasicBlock& block : function) {
            const auto owner = frames.girBlockOf.find(&block);
            const BlockActions& realized = perBlock[&block];
            out << "block label=" << labelOf(&block) << " anchor="
                << (owner == frames.girBlockOf.end() ? std::string("-") : external(owner->second))
                << " anchors=" << joined(realized.anchors, external)
                << " actions=" << joined(realized.actions, external) << " succ="
                << joined(block.getSuccessors(), [](const BasicBlock* s) { return labelOf(s); })
                << "\n";
        }

        // Walk from every block that has an anchor, through blocks that have none, to the next
        // anchor. Staying in one anchor without a back edge is a continuation of the same GIR
        // block, unless the block entered realizes the anchor action itself: then the GIR block
        // starts over, which is a second physical copy of it.
        std::set<std::tuple<uint64_t, uint64_t, bool>> transitions;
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
                if (target->second != owner->second || crossed ||
                    perBlock[here].realizes(target->second))
                    transitions.insert({owner->second, target->second, crossed});
            }
        }
        for (const auto& [source, destination, crossed] : transitions)
            out << "transition src=" << external(source) << " dst=" << external(destination)
                << " back=" << (crossed ? 1 : 0) << "\n";

        for (const auto& [action, instructions] :
             std::map<uint64_t, std::vector<StinkyInstruction*>>(frames.actionInstructions.begin(),
                                                                 frames.actionInstructions.end()))
            out << "action id=" << external(action) << " insts=" << instructions.size() << "\n";

        for (BasicBlock& block : function)
            for (const GirFrame& frame : frames.frames(&block))
                out << "frame block=" << labelOf(&block) << " phases="
                    << joined(frame.phases,
                              [](const std::pair<int, int>& phase) {
                                  return std::to_string(phase.first) + ":" +
                                         std::to_string(phase.second);
                              })
                    << "\n";

        for (const GirFrameHazard& hazard : hazards.hazards)
            out << "hazard kind=" << hazardName(hazard.kind)
                << " prod=" << external(hazard.producerAction)
                << " cons=" << external(hazard.consumerAction) << " gap=" << hazard.gap
                << " cross=" << (hazard.crossAgent ? 1 : 0) << " storage=" << hazard.storage
                << " prod_block=" << labelOf(hazard.producer->getParent())
                << " cons_block=" << labelOf(hazard.consumer->getParent()) << "\n";

        // The contract as this function holds it, in the producer's numbering.
        const GirFrameContract& contract = frames.contract;
        out << "contract-begin\n" << kGirFrameContractMarker << "\n";
        for (const auto& [id, generation] : contract.generations)
            out << "gen " << id << " ring=" << generation.ring << " entry=" << generation.entry
                << "\n";
        for (const GirFrameIncomingSpec& incoming : contract.incomings)
            out << "incoming dst=" << external(incoming.destinationAction)
                << " src=" << external(incoming.sourceAction) << " gen=" << incoming.genId
                << " value=" << incoming.value << (incoming.relative ? " relative=1" : "") << "\n";
        for (const GirFrameRequiresSpec& need : contract.requires_)
            out << "requires dst=" << external(need.destinationAction)
                << " src=" << external(need.sourceAction) << " gen=" << need.genId << " values="
                << joined(need.values, [](int value) { return std::to_string(value); }) << "\n";
        out << "contract-end\n";
    }

    std::string path;
    int64_t actionTagCount = -1;
};

char GirFrameDumpPass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createGirFrameDumpPass(std::string path, int64_t actionTagCount) {
    return std::make_unique<GirFrameDumpPass>(std::move(path), actionTagCount);
}

std::unique_ptr<Pass> createGirFrameDumpPass(const StinkyAsmModule& module) {
    return createGirFrameDumpPass(module.getModuleOptions().GirFrameDumpPath,
                                  module.getPluginDataI64("gir.action_tag_count", -1));
}
}  // namespace stinkytofu
