/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/GirFrameContractImportPass.hpp"

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>

#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"

namespace {
using namespace stinkytofu;

class GirFrameContractImportPass final : public Pass {
   public:
    static char ID;

    explicit GirFrameContractImportPass(const StinkyAsmModule& module)
        : contract(module.getGirFrameContract()),
          actionTagCount(module.getPluginDataI64("gir.action_tag_count", 0)),
          observe(module.getModuleOptions().girFrameMode() == GirFrameMode::Observe) {}

    const char* getName() const override {
        return "GIR Frame Contract Import";
    }

    PassID getPassID() const override {
        return &ID;
    }

    PreservedAnalyses run(Function& function, PassContext&, AnalysisManager&) override {
        if (!contract || !contract->loaded) {
            if (!observe)
                STINKY_UNREACHABLE(
                    "GIR frame pipeline enabled but the module carries no frame contract");
            std::cerr << "[StinkyTofu] WARNING: GirFrameMode Observe, but the module carries no "
                         "frame contract; nothing is observed\n";
            return PreservedAnalyses::all();
        }
        if (actionTagCount == 0) {
            if (!observe)
                STINKY_UNREACHABLE(
                    "GIR frame contract imported but rocisa conversion produced no action tags");
            std::cerr << "[StinkyTofu] WARNING: GirFrameMode Observe, but rocisa conversion "
                         "produced no GIR action tags\n";
        }
        function.setStructMetaData<GirFrameContract>(kGirFrameContractKey, contract);
        return PreservedAnalyses::none();
    }

   private:
    std::shared_ptr<const GirFrameContract> contract;
    int64_t actionTagCount = 0;
    bool observe = false;
};

char GirFrameContractImportPass::ID = 0;

class GirFrameContractDropPass final : public Pass {
   public:
    static char ID;

    const char* getName() const override {
        return "GIR Frame Contract Drop";
    }

    PassID getPassID() const override {
        return &ID;
    }

    PreservedAnalyses run(Function& function, PassContext&, AnalysisManager&) override {
        if (!hasGirFrameContract(function)) return PreservedAnalyses::all();
        function.eraseStructMetaData(kGirFrameContractKey);
        function.eraseStringMetaData(kGirFrameContractKey);
        return PreservedAnalyses::none();
    }
};

char GirFrameContractDropPass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createGirFrameContractImportPass(const StinkyAsmModule& module) {
    return std::make_unique<GirFrameContractImportPass>(module);
}

std::unique_ptr<Pass> createGirFrameContractDropPass() {
    return std::make_unique<GirFrameContractDropPass>();
}
}  // namespace stinkytofu
