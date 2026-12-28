/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/GirFrameEdgeCheckPass.hpp"

#include <iostream>
#include <memory>
#include <set>
#include <string>

#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"

namespace {
using namespace stinkytofu;

class GirFrameEdgeCheckPass final : public Pass {
   public:
    static char ID;

    explicit GirFrameEdgeCheckPass(bool observe) : observe(observe) {}

    const char* getName() const override {
        return "GIR Frame Edge Check";
    }

    PassID getPassID() const override {
        return &ID;
    }

    PreservedAnalyses run(Function& function, PassContext& ctx, AnalysisManager& AM) override {
        const auto& frames = AM.getResult<GirFrameAnalysis>(function);
        if (frames.empty() || frames.contract.cfgEdges.empty()) return PreservedAnalyses::all();
        std::set<GirAnchorTransition> declared;
        for (const GirFrameEdgeSpec& edge : frames.contract.cfgEdges)
            declared.insert({edge.sourceAction, edge.destinationAction, edge.back});
        std::string undeclared;
        for (const auto& transition : girAnchorTransitions(function, frames)) {
            if (declared.contains(transition)) continue;
            const auto& [source, destination, back] = transition;
            undeclared += " " + std::to_string(girExternalActionId(source)) + "->" +
                          std::to_string(girExternalActionId(destination)) +
                          (back ? " (back edge)" : "");
        }
        if (undeclared.empty()) return PreservedAnalyses::all();
        const std::string what =
            "function " + function.getName() +
            " has physical anchor transitions the contract does not declare:" + undeclared;
        if (!observe) {
            ctx.rejectKernel("GirFrameEdgeCheck: " + what);
            return PreservedAnalyses::all();
        }
        std::cerr << "[StinkyTofu] WARNING: GirFrameMode Observe, but " << what << "\n";
        return PreservedAnalyses::all();
    }

   private:
    bool observe = false;
};

char GirFrameEdgeCheckPass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createGirFrameEdgeCheckPass() {
    return std::make_unique<GirFrameEdgeCheckPass>(/*observe=*/false);
}

std::unique_ptr<Pass> createGirFrameEdgeCheckPass(const StinkyAsmModule& module) {
    return std::make_unique<GirFrameEdgeCheckPass>(module.getModuleOptions().girFrameMode() ==
                                                   GirFrameMode::Observe);
}
}  // namespace stinkytofu
