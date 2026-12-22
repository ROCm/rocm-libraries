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

#include <bit>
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

// Encode IEEE binary16 with round-to-nearest, ties-to-even. Work on the bits
// so the host compiler doesn't need to emit a runtime call to convert to _Float16.
uint16_t encodeF16Bits(float value) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000;
    const uint32_t exponent = (bits >> 23) & 0xff;
    const uint32_t fraction = bits & 0x7fffff;
    if (exponent == 0xff) {
        return static_cast<uint16_t>(sign | (fraction == 0 ? 0x7c00 : 0x7e00));
    }

    const int halfExponent = static_cast<int>(exponent) - 127 + 15;
    if (halfExponent >= 31) return static_cast<uint16_t>(sign | 0x7c00);
    // Below 2^-25 (half the smallest subnormal), rounding gives signed zero.
    if (halfExponent < -10) return static_cast<uint16_t>(sign);

    const bool normal = halfExponent > 0;
    const int shift = normal ? 13 : 14 - halfExponent;
    const uint32_t significand = normal ? fraction : (0x800000 | fraction);
    const uint32_t exponentBits = normal ? static_cast<uint32_t>(halfExponent) << 10 : 0;
    const uint32_t halfway = uint32_t{1} << (shift - 1);
    const uint32_t lowKeptBit = (significand >> shift) & 1;
    const uint32_t rounded = (significand + halfway - 1 + lowKeptBit) >> shift;
    // Addition lets the carry advance the exponent, including subnormal -> normal.
    return static_cast<uint16_t>(sign | (exponentBits + rounded));
}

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
    // rewrites the constant coefficient of every "Exp" module's exp step so it becomes
    // the type-correct bit-pattern hex literal getMagic() returns. The module boundary
    // is gone at this stage, but the structural invariant survives: a flagged v_exp is
    // fed by an exp-step v_mul that carries (f32) or references via s_mov_b32 (f16) the
    // coefficient. Two shapes, matching Activation.getExpModule:
    //   f32:  v_mul_f32 vR, <log2e literal>, vIn ; v_exp_f32 vR, vR
    //         -> coefficient is the v_mul's src0 inline literal
    //            (getMagic single = floatUnion.u, f32 bits).
    //   f16:  s_mov_b32 sM, <log2e literal> ; v_mul[_pk]_f16 vR, sM, vIn ; v_exp_f16 vR, vR
    //         -> coefficient is the s_mov_b32's src0 literal (getMagic half = f16 bits,
    //            packed to (u<<16)|u for the v_mul_pk_f16 / isPack path).
    // Both are byte-identical to what the rocisa/Python path emits.
    void rewriteExpCoeffToHex(const std::vector<LogicalInstruction*>& instructions) {
        for (size_t i = 0; i < instructions.size(); ++i) {
            LogicalInstruction* expInst = instructions[i];
            const logical::Opcode expOp = expInst->getOpcode();
            if (expOp != logical::VExpF32 && expOp != logical::VExpF16) continue;
            // gfx1250 logical-IR (stage-2): only convert exps Python marked, i.e. the
            // nested Module("Exp") (sigmoid/tanh/gelu/...) exps that
            // Activation.ConvertCoeffToHex hexes. A flattened silu/swish exp is unmarked
            // and stays decimal, byte-identical to the Python path. Unmarked here also
            // makes the pass a no-op on the lazy route (Python already ran
            // ConvertCoeffToHex), so eager == lazy.
            if (!expInst->hexExpCoeff) continue;
            if (expInst->srcs.empty()) continue;
            const StinkyRegister& expSrc = expInst->srcs[0];

            // Nearest preceding writer of the exp source (the exp-step v_mul).
            LogicalInstruction* mul = nullptr;
            size_t mulIdx = 0;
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
                    mulIdx = static_cast<size_t>(j);
                    break;
                }
            }
            if (!mul || mul->srcs.empty()) continue;

            const logical::Opcode mulOp = mul->getOpcode();
            const bool isF32 = (mulOp == logical::VMulF32);
            const bool isF16 = (mulOp == logical::VMulF16);
            const bool isPK16 = (mulOp == logical::VMulPKF16);
            if (!isF32 && !isF16 && !isPK16) continue;

            // Instruction holding the numeric coefficient literal in its src0.
            // f32: the v_mul itself. f16: the s_mov_b32 that loads the v_mul's src0
            // sgpr (the coefficient is not a foldable v_mul literal on the half path).
            LogicalInstruction* coeffInst = mul;
            if (isF16 || isPK16) {
                const StinkyRegister& sgprCoeff = mul->srcs[0];
                coeffInst = nullptr;
                for (long j = static_cast<long>(mulIdx) - 1; j >= 0; --j) {
                    LogicalInstruction* cand = instructions[static_cast<size_t>(j)];
                    bool writes = false;
                    for (const auto& d : cand->dests) {
                        if (d == sgprCoeff) {
                            writes = true;
                            break;
                        }
                    }
                    if (writes) {
                        coeffInst = cand;
                        break;
                    }
                }
                if (!coeffInst || coeffInst->getOpcode() != logical::SMovB32 ||
                    coeffInst->srcs.empty())
                    continue;
            }

            // The coefficient is src0. A LiteralString already means it has been
            // hex-converted (e.g. a non-fused exp whose Python ConvertCoeffToHex still
            // ran, or a shared s_mov already rewritten by an earlier packed-exp lane),
            // so leave it alone; only fold a numeric literal.
            StinkyRegister& coeff = coeffInst->srcs[0];
            double value;
            if (coeff.dataType == StinkyRegister::Type::LiteralDouble) {
                value = coeff.literalDouble;
            } else if (coeff.dataType == StinkyRegister::Type::LiteralInt) {
                value = static_cast<double>(coeff.literalInt);
            } else {
                continue;
            }

            char buf[16];
            if (isF32) {
                // getMagic(single): floatUnion(f=value).u, printed as hex().
                float asF32 = static_cast<float>(value);
                uint32_t bits = 0;
                std::memcpy(&bits, &asF32, sizeof(bits));
                std::snprintf(buf, sizeof(buf), "0x%x", bits);
            } else {
                // getMagic(half) stores the coefficient in floatUnion.f before
                // struct.pack('<e'). Keep that FP32 rounding step before encoding.
                const uint32_t h = encodeF16Bits(static_cast<float>(value));
                const uint32_t bits = isPK16 ? ((h << 16) | h) : h;
                std::snprintf(buf, sizeof(buf), "0x%x", bits);
            }
            coeff = StinkyRegister(std::string(buf));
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
