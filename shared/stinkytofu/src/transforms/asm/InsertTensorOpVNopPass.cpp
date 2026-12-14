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

/// The next instruction to issue from \p it in \p bbIt on, in layout order: labels, other
/// pseudo instructions and directives emit nothing. nullptr at the end of the function.
const StinkyInstruction* nextIssued(Function& func, BasicBlockList::iterator bbIt,
                                    IRList::iterator it) {
    for (;;) {
        for (; it != bbIt->end(); ++it) {
            const auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst != nullptr && !isPseudoInst(inst)) return inst;
        }
        if (++bbIt == func.end()) return nullptr;
        it = bbIt->begin();
    }
}

/// The instructions after which the MI400 guide asks for a second v_nop.
bool needsSecondVNop(const StinkyInstruction& inst) {
    const auto op = inst.getUnifiedOpcode();
    return op == GFX::s_wait_alu || op == GFX::s_delay_alu || op == GFX::s_set_vgpr_msb;
}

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
        // Inserts v_nop before \p pos and returns its position.
        auto insertVNop = [&](BasicBlock& bb, IRList::iterator pos) {
            changed = true;
            return bb.insertIR(pos, IRBase::createIR<StinkyInstruction>(nopDesc));
        };
        for (auto bbIt = func.begin(); bbIt != func.end(); ++bbIt) {
            BasicBlock& bb = *bbIt;
            for (auto it = bb.begin(); it != bb.end(); ++it) {
                const auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr || !isTensorOp(*inst)) continue;
                // The passes before this one costed these v_nops as part of the tensor op, so
                // a v_nop that already follows it (a co-issue hazard filler, say) is not one
                // of them: always insert our own.
                const int count = trailingVNops(*inst, passCtx);
                for (int i = 0; i < count; ++i) it = insertVNop(bb, std::next(it));
                const StinkyInstruction* next = nextIssued(func, bbIt, std::next(it));
                if (next != nullptr && needsSecondVNop(*next)) it = insertVNop(bb, std::next(it));
            }
        }
        return changed ? preserveCFGAnalyses() : PreservedAnalyses::all();
    }
};

char InsertTensorOpVNopPass::ID = 0;
}  // namespace

namespace stinkytofu {
int trailingVNops(const StinkyInstruction& inst, const PassContext& passCtx) {
    return passCtx.getAsmCapsConfig().requiresVNopAfterTensorOp && isTensorOp(inst) ? 1 : 0;
}

std::unique_ptr<Pass> createInsertTensorOpVNopPass() {
    return std::make_unique<InsertTensorOpVNopPass>();
}
}  // namespace stinkytofu
