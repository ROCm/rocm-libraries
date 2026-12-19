// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/InsertTensorOpVNopPass.hpp"

#include <iterator>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"

namespace {
using namespace stinkytofu;

class InsertTensorOpVNopPass : public Pass {
   public:
    static char ID;

    const char* getName() const override {
        return "Insert Tensor Op VNop";
    }

    Pass::ID getPassID() const override {
        return &InsertTensorOpVNopPass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        if (!passCtx.getAsmCapsConfig().requiresVNopAfterTensorOp) {
            return PreservedAnalyses::all();
        }
        const auto arch = passCtx.getGemmTileConfig().arch;
        const HwInstDesc* nopDesc =
            getMCIDByUOp(GFX::v_nop, getGfxArchID(arch[0], arch[1], arch[2]));

        bool changed = false;
        for (BasicBlock& bb : func) {
            for (auto it = bb.begin(); it != bb.end(); ++it) {
                const auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr || !tensorOpVNopPending(*inst)) continue;
                it = bb.insertIR(std::next(it), IRBase::createIR<StinkyInstruction>(nopDesc));
                changed = true;
            }
        }
        return changed ? preserveCFGAnalyses() : PreservedAnalyses::all();
    }
};

char InsertTensorOpVNopPass::ID = 0;
}  // namespace

namespace stinkytofu {
bool tensorOpVNopPending(const StinkyInstruction& inst) {
    if (!isTensorOp(inst)) return false;
    IRBase* next = inst.getNext();
    const auto* nextInst = next != nullptr ? dyn_cast<StinkyInstruction>(next) : nullptr;
    return nextInst == nullptr || nextInst->getUnifiedOpcode() != GFX::v_nop;
}

int trailingVNops(const StinkyInstruction& inst, const PassContext& passCtx) {
    const bool pending =
        passCtx.getAsmCapsConfig().requiresVNopAfterTensorOp && tensorOpVNopPending(inst);
    return pending ? 1 : 0;
}

std::unique_ptr<Pass> createInsertTensorOpVNopPass() {
    return std::make_unique<InsertTensorOpVNopPass>();
}
}  // namespace stinkytofu
