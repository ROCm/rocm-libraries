// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/analysis/asm/HazardVerifierPass.hpp"

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/transforms/asm/InstructionSizeCosting.hpp"

namespace stinkytofu {
namespace {

std::string describe(const IRBase* node) {
    if (node == nullptr) return "the end of the block";
    std::ostringstream os;
    node->dump(os);
    std::string text = os.str();
    while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
    return text;
}

/// TensorOpVNop: the node right after a tensor op, in its block, is a 32-bit v_nop.
void checkTensorOpVNop(const Function& func, std::vector<std::string>& violations) {
    for (const BasicBlock& bb : func) {
        int index = 0;
        for (const IRBase& node : bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst != nullptr && isTensorOp(*inst)) {
                const IRBase* next = node.getNext();
                const auto* nextInst =
                    next != nullptr ? dyn_cast<StinkyInstruction>(next) : nullptr;
                const bool ok = nextInst != nullptr && nextInst->getUnifiedOpcode() == GFX::v_nop &&
                                getEffectiveBaseSizeInBytes(*nextInst) == 4;
                if (!ok) {
                    violations.push_back("rule=TensorOpVNop bb=" + bb.getLabel() + " inst[" +
                                         std::to_string(index) + "] " + describe(inst) +
                                         "\n  followed by " + describe(next) +
                                         " (expected a 32-bit v_nop)");
                }
            }
            ++index;
        }
    }
}

class HazardVerifierPass : public Pass {
   public:
    static char ID;

    const char* getName() const override {
        return "HazardVerifierPass";
    }

    Pass::ID getPassID() const override {
        return &HazardVerifierPass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        std::vector<std::string> violations;
        if (passCtx.getAsmCapsConfig().requiresVNopAfterTensorOp)
            checkTensorOpVNop(func, violations);
        if (violations.empty()) return PreservedAnalyses::all();

        std::ostringstream report;
        for (const std::string& v : violations)
            report << "[HazardVerifierPass] VIOLATION " << v << "\n";
        report << "[HazardVerifierPass] " << violations.size() << " violation(s) in function \""
               << func.getName() << "\"\n";
        std::cerr << report.str();
        passCtx.setAnalysisFailed();
        func.setStringMetaData(kHazardVerifierReportKey, report.str());
        return PreservedAnalyses::all();
    }
};

char HazardVerifierPass::ID = 0;

}  // namespace

std::unique_ptr<Pass> createHazardVerifierPass() {
    return std::make_unique<HazardVerifierPass>();
}

}  // namespace stinkytofu
