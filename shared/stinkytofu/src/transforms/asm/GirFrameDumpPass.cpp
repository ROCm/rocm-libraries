/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/GirFrameDumpPass.hpp"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <ostream>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/transforms/asm/GirFencePlacementPass.hpp"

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

/// Appends records about a function's GIR frame to a file, `-` meaning stdout, for every function
/// that has a frame. Changes no IR. Appended: one kernel can analyse more than one region function,
/// and a function's coverage records follow its dump section.
class GirFrameRecordPass : public Pass {
   public:
    explicit GirFrameRecordPass(std::string path) : path(std::move(path)) {}

    PreservedAnalyses run(Function& function, PassContext& ctx, AnalysisManager& AM) final {
        if (path.empty()) return PreservedAnalyses::all();
        const auto& frames = AM.getResult<GirFrameAnalysis>(function);
        if (frames.empty()) return PreservedAnalyses::all();
        const auto& hazards = AM.getResult<GirFrameHazardAnalysis>(function);
        if (path == "-") {
            write(std::cout, function, ctx, frames, hazards);
            return PreservedAnalyses::all();
        }
        std::ofstream out(path, std::ios::out | std::ios::app);
        if (out)
            write(out, function, ctx, frames, hazards);
        else
            std::cerr << "[StinkyTofu] WARNING: " << getName() << " cannot write to " << path
                      << "\n";
        return PreservedAnalyses::all();
    }

   protected:
    virtual void write(std::ostream& out, Function& function, PassContext& ctx,
                       const GirFrameAnalysis::Result& frames,
                       const GirFrameHazardAnalysis::Result& hazards) const = 0;

   private:
    std::string path;
};

class GirFrameDumpPass final : public GirFrameRecordPass {
   public:
    static char ID;

    GirFrameDumpPass(std::string path, int64_t actionTagCount)
        : GirFrameRecordPass(std::move(path)), actionTagCount(actionTagCount) {}

    const char* getName() const override {
        return "GIR Frame Dump";
    }

    PassID getPassID() const override {
        return &ID;
    }

   private:
    void write(std::ostream& out, Function& function, PassContext& ctx,
               const GirFrameAnalysis::Result& frames,
               const GirFrameHazardAnalysis::Result& hazards) const override {
        out << "gir-frame-dump side=backend function=" << function.getName()
            << " num_waves=" << ctx.getGemmTileConfig().NumWaves
            << " action_tag_count=" << actionTagCount << "\n";

        const auto perBlock = girBlockActions(function);
        for (BasicBlock& block : function) {
            const auto owner = frames.girBlockOf.find(&block);
            const GirBlockActions& realized = perBlock.at(&block);
            out << "block label=" << labelOf(&block) << " anchor="
                << (owner == frames.girBlockOf.end() ? std::string("-") : external(owner->second))
                << " anchors=" << joined(realized.anchors, external)
                << " actions=" << joined(realized.actions, external) << " succ="
                << joined(block.getSuccessors(), [](const BasicBlock* s) { return labelOf(s); })
                << "\n";
        }

        for (const auto& [source, destination, crossed] : girAnchorTransitions(function, frames))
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
        for (const GirFrameEdgeSpec& edge : contract.cfgEdges)
            out << "edge src=" << external(edge.sourceAction)
                << " dst=" << external(edge.destinationAction) << " back=" << (edge.back ? 1 : 0)
                << "\n";
        for (const GirFrameTextSpec& text : contract.texts)
            out << "text anchor=" << external(text.anchorAction) << " gen=" << text.genId
                << " phase=" << text.phase << "\n";
        for (const std::string& label : contract.divergentLabels)
            out << "divergent label=" << label << "\n";
        out << "contract-end\n";
    }

    int64_t actionTagCount = -1;
};

char GirFrameDumpPass::ID = 0;

/// Where an instruction sits, `(block position, index among the block's instructions)`, and the
/// `label:index` a record names it by.
struct Places {
    std::unordered_map<const StinkyInstruction*, std::pair<size_t, size_t>> position;
    std::unordered_map<const StinkyInstruction*, std::string> name;

    explicit Places(Function& function) {
        size_t blockPosition = 0;
        for (BasicBlock& block : function) {
            size_t index = 0;
            for (IRBase& node : block) {
                const auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (!inst) continue;
                position.emplace(inst, std::make_pair(blockPosition, index));
                name.emplace(inst, labelOf(&block) + ":" + std::to_string(index));
                ++index;
            }
            ++blockPosition;
        }
    }
};

class GirFrameCoverageDumpPass final : public GirFrameRecordPass {
   public:
    static char ID;

    using GirFrameRecordPass::GirFrameRecordPass;

    const char* getName() const override {
        return "GIR Frame Coverage Dump";
    }

    PassID getPassID() const override {
        return &ID;
    }

   private:
    void write(std::ostream& out, Function& function, PassContext&,
               const GirFrameAnalysis::Result& frames,
               const GirFrameHazardAnalysis::Result& hazards) const override {
        const Places places(function);
        // Only cross-agent hazards need a barrier: one wave orders its own touches by counters.
        const GirPlanFenceCoverage coverage = buildGirPlanFenceCoverage(frames, hazards);
        for (size_t index = 0; index < hazards.hazards.size(); ++index) {
            const GirFrameHazard& hazard = hazards.hazards[index];
            if (!hazard.crossAgent) continue;
            const GirHazardFenceCover& cover = coverage.byHazard[index];
            std::map<std::pair<size_t, size_t>, std::string> named;
            for (const GirHazardFenceOwner& owner : cover.owners)
                named.emplace(places.position.at(owner.anchor), places.name.at(owner.anchor));
            std::string list;
            for (const auto& [_position, name] : named) list += (list.empty() ? "" : ",") + name;
            out << "coverage kind=" << hazardName(hazard.kind)
                << " prod=" << external(hazard.producerAction)
                << " cons=" << external(hazard.consumerAction) << " gap=" << hazard.gap
                << " storage=" << hazard.storage << " paths=" << (cover.hasHazardPath ? 1 : 0)
                << " unfenced=" << (cover.hasUnfencedPath ? 1 : 0)
                << " fences=" << (list.empty() ? "-" : list) << "\n";
        }

        const GirRawPlacementPlan raw = computeGirRawPlacementPlan(function, frames, hazards);
        std::map<std::pair<size_t, size_t>, const StinkyInstruction*> markers;
        for (const StinkyInstruction* marker : raw.markers)
            markers.emplace(places.position.at(marker), marker);
        for (const auto& [_position, marker] : markers) {
            const auto* action = marker->getModifier<GirActionData>();
            out << "raw-fence at=" << places.name.at(marker)
                << " tensor=" << (raw.tensorMarkers.count(marker) ? 1 : 0)
                << " action=" << (action ? external(action->actionId) : std::string("-")) << "\n";
        }
    }
};

char GirFrameCoverageDumpPass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createGirFrameDumpPass(std::string path, int64_t actionTagCount) {
    return std::make_unique<GirFrameDumpPass>(std::move(path), actionTagCount);
}

std::unique_ptr<Pass> createGirFrameDumpPass(const StinkyAsmModule& module) {
    return createGirFrameDumpPass(module.getModuleOptions().GirFrameDumpPath,
                                  module.getPluginDataI64("gir.action_tag_count", -1));
}

std::unique_ptr<Pass> createGirFrameCoverageDumpPass(std::string path) {
    return std::make_unique<GirFrameCoverageDumpPass>(std::move(path));
}

std::unique_ptr<Pass> createGirFrameCoverageDumpPass(const StinkyAsmModule& module) {
    return createGirFrameCoverageDumpPass(module.getModuleOptions().GirFrameDumpPath);
}
}  // namespace stinkytofu
