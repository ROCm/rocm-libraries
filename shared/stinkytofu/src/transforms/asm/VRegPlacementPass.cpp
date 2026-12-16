/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/VRegPlacementPass.hpp"

#include <string>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/VRegTable.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/transforms/asm/VRegAnalysis.hpp"

namespace {
using namespace stinkytofu;

class VRegPlacementPassImpl : public Pass {
   public:
    static char ID;

    const char* getName() const override {
        return "VRegPlacementPass";
    }

    Pass::ID getPassID() const override {
        return &VRegPlacementPassImpl::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& /*passCtx*/,
                          AnalysisManager& /*AM*/) override {
        const auto* table = func.getStructMetaData<VRegTable>(kVRegTableKey);
        if (table == nullptr) return preserveCFGAnalyses();
        for (const VRegEntry& entry : table->entries) {
            if (!entry.constraint.fixedStart)
                report_fatal_error("VRegPlacementPass: virtual register '" + entry.name +
                                   "' has no fixed start, and this pass places none");
            const uint32_t budget = entry.type == RegType::V ? table->vgprBudget : table->sgprBudget;
            if (budget != 0 && *entry.constraint.fixedStart + entry.size > budget)
                report_fatal_error("VRegPlacementPass: the fixed start of '" + entry.name +
                                   "' places it outside the budget of " + std::to_string(budget));
        }
        // The function is still as the producer built it here, so its branches can be checked
        // against the blocks the table states.
        if (!table->blocks.empty())
            if (const auto mismatch = firstVRegControlFlowMismatch(func, *table))
                report_fatal_error("VRegPlacementPass: " + *mismatch);
        size_t expected = 0;
        for (const VRegPoint& point : table->points) expected += point.instructions;
        size_t found = 0;
        for (BasicBlock& bb : func) {
            for (IRBase& node : bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (inst == nullptr) continue;
                if (!isLabel(*inst)) ++found;
                std::vector<StinkyRegister> dests = inst->getDestRegs();
                std::vector<StinkyRegister> srcs = inst->getSrcRegs();
                // Both lists are written back only when one changed.
                const bool placedDests = place(dests, *table);
                const bool placedSrcs = place(srcs, *table);
                if (placedDests) inst->setDestRegs(dests);
                if (placedSrcs) inst->setSrcRegs(srcs);
            }
        }
        // The points count instructions in build order, so they only describe the function
        // while no instruction was added or removed since the producer built it.
        if (!table->points.empty() && found != expected)
            report_fatal_error("VRegPlacementPass: the VRegTable's points cover " +
                               std::to_string(expected) + " instructions, the function has " +
                               std::to_string(found));
        return preserveCFGAnalyses();
    }

   private:
    static bool place(std::vector<StinkyRegister>& regs, const VRegTable& table) {
        bool changed = false;
        for (StinkyRegister& reg : regs) {
            if (!reg.isVirtualReg()) continue;
            const uint32_t unit = reg.reg.idx & ~StinkyRegister::kVirtualBit;
            const VRegEntry* entry = table.find(reg.reg.type, unit, reg.reg.num);
            if (entry == nullptr)
                report_fatal_error("VRegPlacementPass: virtual operand " + std::to_string(unit) +
                                   " (" + std::to_string(reg.reg.num) +
                                   " registers) is not a range of one declared virtual register");
            reg.reg.idx = *entry->constraint.fixedStart + (unit - entry->base);
            changed = true;
        }
        return changed;
    }
};

char VRegPlacementPassImpl::ID = 0;

}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createVRegPlacementPass() {
    return std::make_unique<VRegPlacementPassImpl>();
}
}  // namespace stinkytofu
