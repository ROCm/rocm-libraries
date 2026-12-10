// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/InsertTensorOpVNopPass.hpp"

#include <array>
#include <iostream>
#include <iterator>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/IRBase.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"

#define DEBUG_TYPE "InsertTensorOpVNopPass"

namespace {
using namespace stinkytofu;

bool isVNopNode(const IRBase* node) {
    if (node->getType() != IRBase::IRType::StinkyTofu) return false;
    return static_cast<const StinkyInstruction*>(node)->getUnifiedOpcode() == GFX::v_nop;
}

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
        // gfx1250-only. Also registered in stinkytofu-opt, where any --arch can reach it.
        if (arch != std::array<int, 3>{12, 5, 0}) return PreservedAnalyses::all();
        if (!passCtx.getAsmCapsConfig().requiresVNopAfterTensorOp) return PreservedAnalyses::all();

        const GfxArchID archId = getGfxArchID(arch[0], arch[1], arch[2]);
        const HwInstDesc* nopDesc = getMCIDByUOp(GFX::v_nop, archId);
        if (nopDesc == nullptr) return PreservedAnalyses::all();

        int inserted = 0;
        for (BasicBlock& bb : func) {
            for (IRList::iterator it = bb.begin(); it != bb.end(); ++it) {
                if (it.getNodePtr()->getType() != IRBase::IRType::StinkyTofu) continue;
                if (!isTensorOp(getStinkyInst(it))) continue;

                const IRList::iterator next = std::next(it);
                if (next != bb.end() && isVNopNode(next.getNodePtr())) continue;

                // Right after the tensor op, in the same block, so it precedes any label
                // or directive that follows. insertIR(end(), x) appends.
                StinkyInstruction* nop = IRBase::createIR<StinkyInstruction>(nopDesc);
                bb.insertIR(next, nop);
                ++inserted;
                ++it;  // step onto the new v_nop; the loop increment moves past it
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
std::unique_ptr<Pass> createInsertTensorOpVNopPass() {
    return std::make_unique<InsertTensorOpVNopPass>();
}
}  // namespace stinkytofu
