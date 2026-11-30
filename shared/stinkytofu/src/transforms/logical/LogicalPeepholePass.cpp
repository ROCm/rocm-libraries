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

#include "stinkytofu/transforms/logical/LogicalPeepholePass.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/logical/LogicalInstructions.hpp"
#include "stinkytofu/support/Casting.hpp"

// Include generated pattern matchers
#include "LogicalIRPatterns.inc"

namespace {
using namespace stinkytofu;

/// Implementation of the LogicalPeepholePass using unified Pass infrastructure
class LogicalPeepholePassImpl : public Pass {
   public:
    static constexpr const char* PassName = "LogicalPeepholePass";
    static char ID;

    LogicalPeepholePassImpl() = default;
    explicit LogicalPeepholePassImpl(std::vector<std::string> enabledPatterns,
                                     bool convertExpCoeffToHex = false)
        : enabledPatterns(std::move(enabledPatterns)), convertExpCoeffToHex(convertExpCoeffToHex) {}

    PassID getPassID() const override {
        return &ID;
    }

    const char* getName() const override {
        return PassName;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        optimizationCount = 0;

        // Create pattern matcher registry
        std::vector<std::unique_ptr<hlir_patterns::PatternMatcher>> patterns =
            hlir_patterns::createAllPatterns();

        // Restrict to the requested subset by name when an allowlist was given.
        // Empty allowlist == run every pattern (unit tests / intrinsic-compiler).
        if (!enabledPatterns.empty()) {
            std::vector<std::unique_ptr<hlir_patterns::PatternMatcher>> selected;
            for (auto& pattern : patterns) {
                if (std::find(enabledPatterns.begin(), enabledPatterns.end(),
                              std::string(pattern->getName())) != enabledPatterns.end()) {
                    selected.push_back(std::move(pattern));
                }
            }
            patterns = std::move(selected);
        }

        // Process all basic blocks
        for (BasicBlock& bb : func) {
            // Skip filtered basic blocks
            if (!passCtx.shouldProcessBasicBlock(bb)) continue;

            runOnBasicBlock(bb, patterns);
        }
        return preserveCFGAnalyses();
    }

    size_t getOptimizationCount() const {
        return optimizationCount;
    }

   private:
    size_t optimizationCount = 0;
    std::vector<std::string> enabledPatterns;
    bool convertExpCoeffToHex = false;

    void runOnBasicBlock(BasicBlock& bb,
                         std::vector<std::unique_ptr<hlir_patterns::PatternMatcher>>& patterns) {
        // Collect all LogicalInstructions from the IRList.
        // NOTE: a basic block at this stage may be a *mixed* tree -- in the
        // gfx1250 logical-IR migration the function holds native asm-level nodes
        // (IRType::StinkyTofu, i.e. StinkyInstruction) interleaved with the
        // migrated high-level nodes (IRType::LogicalIR, i.e. LogicalInstruction).
        // Use dyn_cast so we pick up only genuine LogicalInstructions and quietly
        // skip everything else; a blind cast<> here would assert/abort the moment
        // it met a native StinkyInstruction.
        std::vector<LogicalInstruction*> instructions;
        for (IRBase& irNode : bb) {
            if (auto* logicalInst = dyn_cast<LogicalInstruction>(&irNode)) {
                instructions.push_back(logicalInst);
            }
        }

        // Build def-use chains for the IR
        std::unordered_map<StinkyRegister, LogicalInstruction*> defMap;
        std::unordered_map<StinkyRegister, int> useCount;

        auto buildDefUseChains = [&]() {
            defMap.clear();
            useCount.clear();

            for (LogicalInstruction* inst : instructions) {
                for (const auto& dest : inst->dests) {
                    defMap[dest] = inst;
                }
            }

            for (LogicalInstruction* inst : instructions) {
                for (const auto& src : inst->srcs) {
                    useCount[src]++;
                }
            }
        };

        buildDefUseChains();

        // Iterate over all instructions and try to apply patterns
        for (size_t i = 0; i < instructions.size(); ++i) {
            auto* inst = instructions[i];

            // Create match context. order/rootIndex give patterns a sequence-aware
            // view (gfx1250 logical-IR stage-2): the activation fusion patterns match
            // in-place self-ops that a register-keyed defMap/useCount cannot represent,
            // so they walk `instructions` positionally from the current index `i`.
            hlir_patterns::PatternMatcher::MatchContext context{defMap, useCount, &instructions, i};

            // Try each pattern in order
            bool matched = false;
            for (auto& pattern : patterns) {
                // Try matching with original operand order
                auto result = pattern->tryMatchAndRewrite(inst, context);
                if (result && result->applied) {
                    // Pattern matched! Remove instructions marked for removal
                    for (auto* toRemove : result->instructionsToRemove) {
                        // Remove from IRList
                        bb.removeIR(static_cast<IRBase*>(toRemove));

                        // Remove from instructions vector
                        auto it = std::find(instructions.begin(), instructions.end(), toRemove);
                        if (it != instructions.end()) {
                            instructions.erase(it);
                        }
                    }

                    optimizationCount++;
                    matched = true;

                    // Rebuild def-use chains after modification
                    buildDefUseChains();

                    // Retry on same position for cascading optimizations
                    if (i > 0) --i;
                    break;  // Don't try other patterns
                }
            }

            // If no pattern matched with original order, try swapping operands
            // for commutative instructions
            if (!matched && inst->isCommutative() && inst->srcs.size() >= 2) {
                std::swap(inst->srcs[0], inst->srcs[1]);

                for (auto& pattern : patterns) {
                    auto result = pattern->tryMatchAndRewrite(inst, context);
                    if (result && result->applied) {
                        // Pattern matched! Remove instructions marked for removal
                        for (auto* toRemove : result->instructionsToRemove) {
                            // Remove from IRList
                            bb.removeIR(static_cast<IRBase*>(toRemove));

                            // Remove from instructions vector
                            auto it = std::find(instructions.begin(), instructions.end(), toRemove);
                            if (it != instructions.end()) {
                                instructions.erase(it);
                            }
                        }

                        optimizationCount++;
                        // Keep operands swapped since the rewrite was applied

                        // Rebuild def-use chains after modification
                        buildDefUseChains();

                        // Retry on same position for cascading optimizations
                        if (i > 0) --i;
                        break;  // Don't try other patterns
                    }
                }

                // If no pattern matched with swapped operands, restore original order
                if (!matched) {
                    std::swap(inst->srcs[0], inst->srcs[1]);
                }
            }
        }

        // gfx1250 logical-IR migration (stage-2): port of Activation.ConvertCoeffToHex.
        // Runs after fusion so the folded (original-double) coefficient is converted
        // exactly once, matching Python's fuse-then-hex order.
        if (convertExpCoeffToHex) {
            rewriteExpCoeffToHex(instructions);
        }
    }

    // Port of Python Activation.ConvertCoeffToHex for the logical pipeline. Python
    // rewrites the first instruction (a v_mul) of every "Exp" module so its constant
    // coefficient becomes the f32 bit-pattern hex literal getMagic() returns. The
    // module boundary is gone at this stage, but the structural invariant survives:
    // that v_mul is exactly the instruction whose result feeds a v_exp. For each
    // v_exp_f32 we therefore find the nearest preceding writer of its source; if it
    // is a v_mul_f32 with a literal coefficient in src0, we replace src0 with the
    // f32-hex LiteralString, byte-identical to what the rocisa path emits.
    void rewriteExpCoeffToHex(const std::vector<LogicalInstruction*>& instructions) {
        for (size_t i = 0; i < instructions.size(); ++i) {
            LogicalInstruction* expInst = instructions[i];
            if (expInst->getOpcode() != logical::VExpF32) continue;
            // gfx1250 logical-IR (stage-2): only convert exps Python marked, i.e. the
            // nested Module("Exp") (sigmoid/tanh) exps that Activation.ConvertCoeffToHex
            // hexes. A flattened silu/swish exp is unmarked and stays decimal, byte-
            // identical to the Python path. Unmarked here also makes the pass a no-op on
            // the lazy route (Python already ran ConvertCoeffToHex), so eager == lazy.
            if (!expInst->hexExpCoeff) continue;
            if (expInst->srcs.empty()) continue;
            const StinkyRegister& expSrc = expInst->srcs[0];

            // Nearest preceding writer of the exp source (the exp-step v_mul).
            LogicalInstruction* mul = nullptr;
            for (long j = static_cast<long>(i) - 1; j >= 0; --j) {
                LogicalInstruction* cand = instructions[static_cast<size_t>(j)];
                bool writes = false;
                for (const auto& d : cand->dests) {
                    if (d == expSrc) {
                        writes = true;
                        break;
                    }
                }
                if (writes) {
                    mul = cand;
                    break;
                }
            }
            if (!mul || mul->getOpcode() != logical::VMulF32 || mul->srcs.empty()) continue;

            // The coefficient is src0. A LiteralString already means it has been
            // hex-converted (e.g. a non-fused exp whose Python ConvertCoeffToHex still
            // ran), so leave it alone; only fold a numeric literal.
            StinkyRegister& coeff = mul->srcs[0];
            double value;
            if (coeff.dataType == StinkyRegister::Type::LiteralDouble) {
                value = coeff.literalDouble;
            } else if (coeff.dataType == StinkyRegister::Type::LiteralInt) {
                value = static_cast<double>(coeff.literalInt);
            } else {
                continue;
            }

            // getMagic(cDataType=single): floatUnion(f=value).u, printed as hex().
            float asF32 = static_cast<float>(value);
            uint32_t bits = 0;
            std::memcpy(&bits, &asF32, sizeof(bits));
            char buf[16];
            std::snprintf(buf, sizeof(buf), "0x%x", bits);
            mul->srcs[0] = StinkyRegister(std::string(buf));
        }
    }
};

char LogicalPeepholePassImpl::ID = 0;

}  // anonymous namespace

namespace stinkytofu {
std::unique_ptr<Pass> createLogicalPeepholePass(std::vector<std::string> enabledPatterns,
                                                bool convertExpCoeffToHex) {
    return std::make_unique<LogicalPeepholePassImpl>(std::move(enabledPatterns),
                                                     convertExpCoeffToHex);
}

}  // namespace stinkytofu
