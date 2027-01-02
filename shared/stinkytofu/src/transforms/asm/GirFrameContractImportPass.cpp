/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/GirFrameContractImportPass.hpp"

#include <cstdint>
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
          mode(module.getModuleOptions().girFrameMode() == GirFrameMode::Own ? "Own" : "Lower") {}

    const char* getName() const override {
        return "GIR Frame Contract Import";
    }

    PassID getPassID() const override {
        return &ID;
    }

    PreservedAnalyses run(Function& function, PassContext&, AnalysisManager&) override {
        if (!contract || !contract->loaded) refuse("the module carries no frame contract");
        if (actionTagCount == 0) refuse("rocisa conversion produced no GIR action tags");
        function.setStructMetaData<GirFrameContract>(kGirFrameContractKey, contract);
        return PreservedAnalyses::none();
    }

   private:
    /// Neither mode can order LDS without what the producer promised.
    [[noreturn]] void refuse(const std::string& what) const {
        STINKY_UNREACHABLE(("GirFrameMode " + mode + ", but " + what).c_str());
    }

    std::shared_ptr<const GirFrameContract> contract;
    int64_t actionTagCount = 0;
    std::string mode;
};

char GirFrameContractImportPass::ID = 0;

}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createGirFrameContractImportPass(const StinkyAsmModule& module) {
    return std::make_unique<GirFrameContractImportPass>(module);
}
}  // namespace stinkytofu
