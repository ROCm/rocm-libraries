// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/InsertTensorOpVNopPass.hpp"

#include <iostream>
#include <iterator>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/IRBase.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/HWModel.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"

#define DEBUG_TYPE "InsertTensorOpVNopPass"

namespace {
using namespace stinkytofu;

class InsertTensorOpVNopPass : public Pass {
   public:
    static char ID;

    const char* getName() const override {
        return "InsertTensorOpVNopPass";
    }

    Pass::ID getPassID() const override {
        return &InsertTensorOpVNopPass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        const auto arch = passCtx.getGemmTileConfig().arch;
        const GfxArchID archId = getGfxArchID(arch[0], arch[1], arch[2]);
        const HwInstDesc* nopDesc = getMCIDByUOp(GFX::v_nop, archId);
        if (nopDesc == nullptr) return PreservedAnalyses::all();

        int inserted = 0;
        for (BasicBlock& bb : func) {
            for (IRList::iterator it = bb.begin(); it != bb.end(); ++it) {
                if (it.getNodePtr()->getType() != IRBase::IRType::StinkyTofu) continue;
                const int count = trailingVNops(getStinkyInst(it), passCtx);
                // Right after the tensor op, in the same block, so they precede any label,
                // directive or hazard filler that follows. insertIR(end(), x) appends.
                for (int i = 0; i < count; ++i) {
                    StinkyInstruction* nop = IRBase::createIR<StinkyInstruction>(nopDesc);
                    bb.insertIR(std::next(it), nop);
                    ++it;  // step onto the new v_nop; the next one goes after it
                    ++inserted;
                }
            }
        }

        PASS_DEBUG(std::cerr << "[InsertTensorOpVNopPass] inserted " << inserted
                             << " v_nop after tensor ops in \"" << func.getName() << "\"\n");
        return inserted > 0 ? preserveCFGAnalyses() : PreservedAnalyses::all();
    }
};

char InsertTensorOpVNopPass::ID = 0;
}  // namespace

namespace stinkytofu {
int trailingVNops(const StinkyInstruction& inst, const HWModel& hw, const AsmCapsConfig& caps) {
    if (!caps.requiresVNopAfterTensorOp || !isTensorOp(inst)) return 0;
    return hw.tensor.trailingVNops;
}

int trailingVNops(const StinkyInstruction& inst, const PassContext& passCtx) {
    return trailingVNops(inst, passCtx.getHWModel(), passCtx.getAsmCapsConfig());
}

std::unique_ptr<Pass> createInsertTensorOpVNopPass() {
    return std::make_unique<InsertTensorOpVNopPass>();
}
}  // namespace stinkytofu
