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
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/ModulePassManager.hpp"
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

/// "virtual operand UNIT (N registers)" for the first virtual operand of `function`; nullopt when
/// no operand is virtual.
std::optional<std::string> firstVirtualOperand(const Function& function) {
    for (const BasicBlock& bb : function) {
        for (const IRBase& node : bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr) continue;
            for (const std::vector<StinkyRegister>* regs :
                 {&inst->getDestRegs(), &inst->getSrcRegs()}) {
                for (const StinkyRegister& reg : *regs) {
                    if (!reg.isVirtualReg()) continue;
                    return "virtual operand " +
                           std::to_string(reg.reg.idx & ~StinkyRegister::kVirtualBit) + " (" +
                           std::to_string(reg.reg.num) + " registers)";
                }
            }
        }
    }
    return std::nullopt;
}

/// The first physical V or S operand of `function` that overlaps the registers `placement` gives
/// an entry of `table` without a fixed start, the entries the strategy placed
/// (VRegPlacement::order), and does not lie wholly in the registers of one entry with a fixed
/// start, as the refusal's text; nullopt when there is none. Instructions are counted as
/// firstVRegOperandMismatch counts them.
std::optional<std::string> firstPhysicalOperandInPlacedEntry(const Function& function,
                                                             const VRegTable& table,
                                                             const VRegPlacement& placement) {
    std::vector<bool> placedByStrategy(table.entries.size(), false);
    for (const VRegCandidateDomain& domain : placement.order) placedByStrategy[domain.vreg] = true;
    size_t instruction = 0;
    for (const BasicBlock& bb : function) {
        for (const IRBase& node : bb) {
            const auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr || isLabel(*inst)) continue;
            for (const std::vector<StinkyRegister>* regs :
                 {&inst->getDestRegs(), &inst->getSrcRegs()}) {
                for (const StinkyRegister& reg : *regs) {
                    if (!reg.isRegister() || reg.isVirtualReg() ||
                        (reg.reg.type != RegType::V && reg.reg.type != RegType::S))
                        continue;
                    const uint64_t first = reg.reg.idx;
                    const uint64_t end = first + reg.reg.num;
                    // The producer declared the registers of an entry with a fixed start and has
                    // to name it in the points of the instructions that use them (not checked).
                    bool declared = false;
                    for (size_t i = 0; i < table.entries.size() && !declared; ++i)
                        declared = !placedByStrategy[i] && table.entries[i].type == reg.reg.type &&
                                   placement.starts[i] <= first &&
                                   end <= uint64_t{placement.starts[i]} + table.entries[i].size;
                    if (declared) continue;
                    for (size_t i = 0; i < table.entries.size(); ++i) {
                        const VRegEntry& entry = table.entries[i];
                        const uint64_t start = placement.starts[i];
                        if (!placedByStrategy[i] || entry.type != reg.reg.type || end <= start ||
                            first >= start + entry.size)
                            continue;
                        const char* const type = reg.reg.type == RegType::V ? "v" : "s";
                        return std::string("physical operand ") + type +
                               std::to_string(reg.reg.idx) + " (" + std::to_string(reg.reg.num) +
                               " registers) of instruction " + std::to_string(instruction) +
                               " overlaps '" + entry.name +
                               "', which has no fixed start and is placed at " + type +
                               std::to_string(start) + " (" + std::to_string(entry.size) +
                               " registers); a physical register the function names has to be "
                               "declared as an entry with a fixed start";
                    }
                }
            }
            ++instruction;
        }
    }
    return std::nullopt;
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
    const std::optional<std::string> operand = firstVirtualOperand(function);
    if (!operand) return std::nullopt;
    if (function.hasStructMetaData(kVRegPlacementKey))
        return refusedFor(*operand + " in a function whose VRegTable is placed");
    return refusedFor(*operand + " in a function without a VRegTable");
}

std::optional<VRegPlacementRefusal> virtualOperandOutsideEntry(const StinkyAsmModule& module) {
    const Function& entry = module.getFunction();
    if (unplacedVRegTable(entry) == nullptr) return std::nullopt;
    for (const Function* function : module.getFunctions()) {
        if (function == nullptr || function == &entry) continue;
        if (const std::optional<std::string> operand = firstVirtualOperand(*function))
            return refusedFor(*operand + " in function '" + function->getName() +
                              "': a VRegTable describes the entry function only");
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
    if (auto error = placeVRegs(table, out)) return VRegPlacementRefusal{std::nullopt, error};
    if (out.failure) {
        VRegPlacementRefusal refusal{out.failure, std::nullopt};
        out = VRegPlacement{};
        return refusal;
    }
    if (auto overlap = firstPhysicalOperandInPlacedEntry(function, table, out)) {
        out = VRegPlacement{};
        return refusedFor(std::move(*overlap));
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
        // A function without a VRegTable is left unchanged, even with a virtual operand.
        if (func.getStructMetaData<VRegTable>(kVRegTableKey) == nullptr)
            return preserveCFGAnalyses();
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

/// Refuses a module for which virtualOperandOutsideEntry gives a refusal, then runs `placement`
/// under its name.
class VRegOutsideEntryCheck : public ModulePass {
   public:
    explicit VRegOutsideEntryCheck(std::unique_ptr<ModulePass> placement)
        : placement(std::move(placement)) {}

    const char* getName() const override {
        return placement->getName();
    }

    PreservedAnalyses run(StinkyAsmModule& M, PassContext& passCtx,
                          ModuleAnalysisManager& MAM) override {
        if (const auto refusal = virtualOperandOutsideEntry(M))
            report_fatal_error(describeVRegPlacementRefusal(*refusal));
        return placement->run(M, passCtx, MAM);
    }

   private:
    std::unique_ptr<ModulePass> placement;
};

}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createVRegPlacementPass() {
    return std::make_unique<VRegPlacementPassImpl>();
}

std::unique_ptr<ModulePass> createVRegOutsideEntryCheck(std::unique_ptr<ModulePass> placement) {
    return std::make_unique<VRegOutsideEntryCheck>(std::move(placement));
}
}  // namespace stinkytofu
