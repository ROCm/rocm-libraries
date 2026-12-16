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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/VRegTable.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/transforms/asm/VRegAnalysis.hpp"
#include "stinkytofu/transforms/asm/VRegPlacement.hpp"

namespace stinkytofu {

namespace {

VRegPlacementRefusal refusedFor(std::string text) {
    return VRegPlacementRefusal{std::nullopt, VRegPlacementError{false, std::move(text)}};
}

}  // namespace

std::string describeVRegPlacementRefusal(const VRegPlacementRefusal& refusal) {
    if (refusal.failure)
        return "VRegPlacementPass: " + describeVRegAllocationFailure(*refusal.failure);
    return "VRegPlacementPass: " + (refusal.error ? refusal.error->text : std::string());
}

const VRegTable* unplacedVRegTable(const Function& function) {
    if (function.hasStructMetaData(kVRegPlacementKey)) return nullptr;
    return function.getStructMetaData<VRegTable>(kVRegTableKey);
}

std::optional<VRegPlacementRefusal> unplacedVirtualOperand(const Function& function) {
    if (unplacedVRegTable(function) != nullptr) return std::nullopt;
    for (const BasicBlock& bb : function) {
        for (const IRBase& node : bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr) continue;
            for (const std::vector<StinkyRegister>* regs :
                 {&inst->getDestRegs(), &inst->getSrcRegs()}) {
                for (const StinkyRegister& reg : *regs) {
                    if (!reg.isVirtualReg()) continue;
                    const std::string operand =
                        "virtual operand " +
                        std::to_string(reg.reg.idx & ~StinkyRegister::kVirtualBit) + " (" +
                        std::to_string(reg.reg.num) + " registers)";
                    if (function.hasStructMetaData(kVRegPlacementKey))
                        return refusedFor(operand + " in a function whose VRegTable is placed");
                    return refusedFor(operand + " in a function without a VRegTable");
                }
            }
        }
    }
    return std::nullopt;
}

std::optional<VRegPlacementRefusal> placeFunctionVRegs(const Function& function,
                                                       const VRegTable& table, VRegPlacement& out) {
    out = VRegPlacement{};
    if (!table.blocks.empty()) {
        if (auto mismatch = firstVRegControlFlowMismatch(function, table))
            return refusedFor(std::move(*mismatch));
        if (auto mismatch = firstVRegOperandMismatch(function, table))
            return refusedFor(std::move(*mismatch));
    }
    if (auto error = placeVRegs(table, out)) return VRegPlacementRefusal{std::nullopt, *error};
    if (out.failure) {
        VRegPlacementRefusal refusal{out.failure, std::nullopt};
        out = VRegPlacement{};
        return refusal;
    }
    return std::nullopt;
}

}  // namespace stinkytofu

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
        const VRegTable* table = unplacedVRegTable(func);
        if (table == nullptr) {
            if (const auto refusal = unplacedVirtualOperand(func))
                report_fatal_error(describeVRegPlacementRefusal(*refusal));
            return preserveCFGAnalyses();
        }
        VRegPlacement placement;
        if (const auto refusal = placeFunctionVRegs(func, *table, placement))
            report_fatal_error(describeVRegPlacementRefusal(*refusal));
        for (BasicBlock& bb : func) {
            for (IRBase& node : bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (inst == nullptr) continue;
                std::vector<StinkyRegister> dests = inst->getDestRegs();
                std::vector<StinkyRegister> srcs = inst->getSrcRegs();
                // Both lists are written back only when one changed.
                const bool placedDests = place(dests, *table, placement.starts);
                const bool placedSrcs = place(srcs, *table, placement.starts);
                if (placedDests) inst->setDestRegs(dests);
                if (placedSrcs) inst->setSrcRegs(srcs);
            }
        }
        func.setStructMetaData<VRegPlacementRecord>(
            kVRegPlacementKey, std::make_shared<const VRegPlacementRecord>(VRegPlacementRecord{
                                   std::move(placement.starts), placement.result}));
        return preserveCFGAnalyses();
    }

   private:
    /// Replaces each virtual operand of `regs` by its registers at `starts`, the start of each
    /// entry of `table`. placeFunctionVRegs found every virtual operand in the table: placeVRegs
    /// places no table without blocks, and for one with blocks firstVRegOperandMismatch ran.
    static bool place(std::vector<StinkyRegister>& regs, const VRegTable& table,
                      const std::vector<uint32_t>& starts) {
        bool changed = false;
        for (StinkyRegister& reg : regs) {
            if (!reg.isVirtualReg()) continue;
            const uint32_t unit = reg.reg.idx & ~StinkyRegister::kVirtualBit;
            const VRegEntry* entry = table.find(reg.reg.type, unit, reg.reg.num);
            reg.reg.idx =
                starts[static_cast<size_t>(entry - table.entries.data())] + (unit - entry->base);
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
