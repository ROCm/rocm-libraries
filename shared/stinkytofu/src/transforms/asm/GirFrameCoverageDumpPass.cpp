/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/GirFrameCoverageDumpPass.hpp"

#include <cstddef>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <ostream>
#include <string>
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

std::string labelOf(const BasicBlock* block) {
    return block == nullptr || block->getLabel().empty() ? "-" : block->getLabel();
}

std::string actionOf(const StinkyInstruction& inst) {
    const auto* action = inst.getModifier<GirActionData>();
    return action ? std::to_string(girExternalActionId(action->actionId)) : "-";
}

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

class GirFrameCoverageDumpPass final : public Pass {
   public:
    static char ID;

    explicit GirFrameCoverageDumpPass(std::string path) : path(std::move(path)) {}

    const char* getName() const override {
        return "GIR Frame Coverage Dump";
    }

    PassID getPassID() const override {
        return &ID;
    }

    PreservedAnalyses run(Function& function, PassContext&, AnalysisManager& AM) override {
        if (path.empty()) return PreservedAnalyses::all();
        const auto& frames = AM.getResult<GirFrameAnalysis>(function);
        if (frames.empty()) return PreservedAnalyses::all();
        const auto& hazards = AM.getResult<GirFrameHazardAnalysis>(function);
        if (path == "-") {
            dump(std::cout, function, frames, hazards);
            return PreservedAnalyses::all();
        }
        // Appended after the function's gir-frame-dump section, which it belongs to.
        std::ofstream out(path, std::ios::out | std::ios::app);
        if (!out)
            std::cerr << "[StinkyTofu] WARNING: cannot write the GIR frame coverage dump to "
                      << path << "\n";
        else
            dump(out, function, frames, hazards);
        return PreservedAnalyses::all();
    }

   private:
    static void dump(std::ostream& out, Function& function, const GirFrameAnalysis::Result& frames,
                     const GirFrameHazardAnalysis::Result& hazards) {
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
                << " prod=" << girExternalActionId(hazard.producerAction)
                << " cons=" << girExternalActionId(hazard.consumerAction) << " gap=" << hazard.gap
                << " storage=" << hazard.storage << " paths=" << (cover.hasHazardPath ? 1 : 0)
                << " unfenced=" << (cover.hasUnfencedPath ? 1 : 0)
                << " fences=" << (list.empty() ? "-" : list) << "\n";
        }

        const GirRawPlacementPlan raw = computeGirRawPlacementPlan(function, frames, hazards);
        std::map<std::pair<size_t, size_t>, const StinkyInstruction*> markers;
        for (const StinkyInstruction* marker : raw.markers)
            markers.emplace(places.position.at(marker), marker);
        for (const auto& [_position, marker] : markers)
            out << "raw-fence at=" << places.name.at(marker)
                << " tensor=" << (raw.tensorMarkers.count(marker) ? 1 : 0)
                << " action=" << actionOf(*marker) << "\n";
    }

    std::string path;
};

char GirFrameCoverageDumpPass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createGirFrameCoverageDumpPass(std::string path) {
    return std::make_unique<GirFrameCoverageDumpPass>(std::move(path));
}

std::unique_ptr<Pass> createGirFrameCoverageDumpPass(const StinkyAsmModule& module) {
    return createGirFrameCoverageDumpPass(module.getModuleOptions().GirFrameDumpPath);
}
}  // namespace stinkytofu
