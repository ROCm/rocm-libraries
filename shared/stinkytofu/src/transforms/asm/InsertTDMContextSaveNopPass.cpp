// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/InsertTDMContextSaveNopPass.hpp"

#include <cassert>
#include <cstddef>
#include <iostream>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"

#define DEBUG_TYPE "InsertTDMContextSaveNopPass"

namespace {
using namespace stinkytofu;

bool isVNop(IRBase* node) {
    auto* inst = dyn_cast<StinkyInstruction>(node);
    return inst != nullptr && inst->getUnifiedOpcode() == GFX::v_nop;
}

class InsertTDMContextSaveNopPass : public Pass {
   public:
    static char ID;

    const char* getName() const override {
        return "InsertTDMContextSaveNopPass";
    }

    Pass::ID getPassID() const override {
        return &InsertTDMContextSaveNopPass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        const auto arch = passCtx.getGemmTileConfig().arch;
        if (!isGfx125(arch[0], arch[1])) return preserveCFGAnalyses();

        const GfxArchID archId = getGfxArchID(arch[0], arch[1], arch[2]);
        const HwInstDesc* nopDesc = getMCIDByUOp(GFX::v_nop, archId);
        assert(nopDesc && "v_nop unavailable on gfx12.5");
        if (!nopDesc) return preserveCFGAnalyses();

        // Every block, not only the scheduled regions: a tensor instruction anywhere in the
        // kernel can be the one a context save lands after.
        size_t inserted = 0;
        for (BasicBlock& bb : func) {
            AsmIRBuilder irBuilder(bb, archId);
            for (auto it = bb.begin(); it != bb.end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (!inst || !isTensorOp(*inst)) continue;
                auto next = it;
                ++next;
                if (next != bb.end() && isVNop(next.getNodePtr())) continue;
                // A null insertion point appends, which covers a tensor instruction that ends a
                // fall-through block.
                irBuilder.create(nopDesc, next == bb.end() ? nullptr : next.getNodePtr());
                ++inserted;
            }
        }
        PASS_DEBUG(std::cerr << "[InsertTDMContextSaveNopPass] func=\"" << func.getName()
                             << "\" inserted_v_nops=" << inserted << "\n");
        return preserveCFGAnalyses();
    }
};

char InsertTDMContextSaveNopPass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createInsertTDMContextSaveNopPass() {
    return std::make_unique<InsertTDMContextSaveNopPass>();
}
}  // namespace stinkytofu
