/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/GirLowerToMemTokenPass.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "stinkytofu/analysis/asm/GirFrameAnalysis.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/serialization/asm/StinkyAsmPrinter.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"

namespace {
using namespace stinkytofu;

std::string listOf(const std::set<int>& tokens) {
    std::string out = "{";
    for (int token : tokens) out += (out.size() > 1 ? "," : "") + std::to_string(token);
    return out + "}";
}

class GirLowerToMemTokenPass final : public Pass {
   public:
    static char ID;

    const char* getName() const override {
        return "GIR Lower To Memory Tokens";
    }

    PassID getPassID() const override {
        return &ID;
    }

    PreservedAnalyses run(Function& function, PassContext&, AnalysisManager& AM) override {
        if (!hasGirFrameContract(function)) return PreservedAnalyses::all();
        phases.clear();
        std::vector<std::pair<StinkyInstruction*, std::set<int>>> lowered;
        {
            const auto& frames = AM.getResult<GirFrameAnalysis>(function);
            for (const GirFrameTextSpec& text : frames.contract.texts)
                phases[{text.anchorAction, text.genId}] = text.phase;
            for (BasicBlock& block : function) {
                for (IRBase& node : block) {
                    auto* inst = dyn_cast<StinkyInstruction>(&node);
                    if (!inst) continue;
                    const std::set<int> tokens = tokensOf(*inst, block, frames);
                    if (!tokens.empty()) lowered.emplace_back(inst, tokens);
                }
            }
        }
        for (auto& [inst, tokens] : lowered)
            if (!inst->getModifier<MemTokenData>())
                inst->addModifier<MemTokenData>(
                    MemTokenData{std::vector<int>(tokens.begin(), tokens.end())});
        function.eraseStructMetaData(kGirFrameContractKey);
        function.eraseStringMetaData(kGirFrameContractKey);
        return PreservedAnalyses::none();
    }

   private:
    [[noreturn]] static void refuse(const StinkyInstruction& inst, const BasicBlock& block,
                                    const std::string& what) {
        STINKY_UNREACHABLE(("GirLowerToMemToken: " + what + ": " + toString(inst) + " in block " +
                            block.getLabel())
                               .c_str());
    }

    static bool isWorkgroupBarrier(const StinkyInstruction& inst) {
        const auto opcode = inst.getUnifiedOpcode();
        if (opcode == GFX::s_barrier) return true;
        if (opcode != GFX::s_barrier_signal && opcode != GFX::s_barrier_wait) return false;
        const auto& srcs = inst.getSrcRegs();
        return !srcs.empty() && srcs[0].dataType == StinkyRegister::Type::LiteralInt &&
               srcs[0].getLiteralInt() == -1;
    }

    std::set<int> tokensOf(const StinkyInstruction& inst, const BasicBlock& block,
                           const GirFrameAnalysis::Result& frames) const {
        const auto* action = inst.getModifier<GirActionData>();
        const auto* carried = inst.getModifier<MemTokenData>();
        if (isWorkgroupBarrier(inst) && (!action || action->kind != GirActionKind::Fence))
            refuse(inst, block, "a workgroup barrier names no buffer it guards");
        std::set<int> tokens;
        if (action)
            for (const GirAccessData& access : action->accesses)
                tokens.insert(tokenOf(access, *action, inst, block, frames));
        if (carried) {
            const std::set<int> given(carried->tokens.begin(), carried->tokens.end());
            if (given != tokens)
                refuse(inst, block,
                       "the contract gives tokens " + listOf(tokens) + " but the producer " +
                           listOf(given));
        }
        return tokens;
    }

    int tokenOf(const GirAccessData& access, const GirActionData& action,
                const StinkyInstruction& inst, const BasicBlock& block,
                const GirFrameAnalysis::Result& frames) const {
        if (access.ring >= 3)
            refuse(inst, block,
                   "no token names one of " + std::to_string(access.ring) + " rotating buffers");
        if (access.absolute >= 0) return access.absolute;
        const auto phase = phases.find({action.anchorAction, access.genId});
        if (phase == phases.end())
            refuse(inst, block,
                   "generation " + std::to_string(access.genId) + " has no text phase here");
        // The text path is a path, so the frame it names is one the block can be entered with.
        const auto& reached = frames.frames(&block);
        if (std::none_of(reached.begin(), reached.end(), [&](const GirFrame& frame) {
                return frame.phaseOf(access.genId) == phase->second;
            }))
            refuse(inst, block,
                   "no path enters the block with generation " + std::to_string(access.genId) +
                       " at its text phase " + std::to_string(phase->second));
        return (phase->second + access.gdelta) % access.ring;
    }

    /// (anchor action, generation) -> the generation's phase on the text path into that block.
    std::map<std::pair<uint64_t, int>, int> phases;
};

char GirLowerToMemTokenPass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createGirLowerToMemTokenPass() {
    return std::make_unique<GirLowerToMemTokenPass>();
}
}  // namespace stinkytofu
