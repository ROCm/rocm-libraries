/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/GirFrameEdgeCheckPass.hpp"

#include <memory>
#include <set>
#include <string>

#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"

namespace {
using namespace stinkytofu;

class GirFrameEdgeCheckPass final : public Pass {
   public:
    static char ID;

    const char* getName() const override {
        return "GIR Frame Edge Check";
    }

    PassID getPassID() const override {
        return &ID;
    }

    PreservedAnalyses run(Function& function, PassContext&, AnalysisManager& AM) override {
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
        if (!undeclared.empty())
            STINKY_UNREACHABLE(
                ("GirFrameEdgeCheck: function " + function.getName() +
                 " has physical anchor transitions the contract does not declare:" + undeclared)
                    .c_str());
        return PreservedAnalyses::all();
    }
};

char GirFrameEdgeCheckPass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createGirFrameEdgeCheckPass() {
    return std::make_unique<GirFrameEdgeCheckPass>();
}
}  // namespace stinkytofu
