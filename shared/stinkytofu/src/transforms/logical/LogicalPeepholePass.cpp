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

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/logical/LogicalInstructions.hpp"
#include "stinkytofu/support/Casting.hpp"

namespace stinkytofu::hlir_patterns {
namespace {
enum class RewriteAt { Producer, Consumer };

bool isResolvedRegister(const StinkyRegister& reg) {
    return reg.isRegister() && !reg.hasSymbolicName() && !reg.isVirtualReg() && reg.reg.offset == 0;
}

bool isPlainVgpr(const StinkyRegister& reg) {
    return isResolvedRegister(reg) && reg.reg.type == RegType::V && reg.reg.num == 1 &&
           !reg.reg.isMinus && !reg.reg.isAbs;
}

bool isNumericLiteral(const StinkyRegister& operand) {
    return operand.dataType == StinkyRegister::Type::LiteralInt ||
           operand.dataType == StinkyRegister::Type::LiteralDouble;
}

// The tracked register is resolved. Treat unresolved aliases and non-numeric textual
// operands conservatively, and check overlapping ranges rather than operator==.
bool mayAccess(const StinkyRegister& operand, const StinkyRegister& reg) {
    if (!operand.isRegister()) return !isNumericLiteral(operand);
    if (operand.reg.type != RegType::V && operand.reg.type != RegType::S) return true;
    return operand.reg.type == reg.reg.type &&
           (!isResolvedRegister(operand) || operand.isOverlap(reg));
}

bool mayAccess(const std::vector<StinkyRegister>& operands, const StinkyRegister& reg) {
    return std::ranges::any_of(operands,
                               [&](const auto& operand) { return mayAccess(operand, reg); });
}

// Only scan through instructions whose explicit operands describe their VGPR/SGPR
// accesses and that cannot change EXEC or transfer control. The logical pipeline
// may still be a flat mixed tree, before CFG or implicit-register analysis.
bool hasKnownAccesses(const LogicalInstruction* inst) {
    if (!inst || inst->dpp || inst->sdwa || inst->true16 || inst->vop3) return false;
    switch (inst->getOpcode()) {
        case logical::SNop:
            return inst->dests.empty();
        case logical::VMovB32:
        case logical::VAddF32:
        case logical::VAddF16:
        case logical::VMulF32:
        case logical::VMulF16:
        case logical::VFmaF32:
        case logical::VFmaF16:
            return inst->dests.size() == 1 && inst->dests.front().isRegister() &&
                   inst->dests.front().reg.type == RegType::V;
        default:
            return false;
    }
}

// The caller has proved that EXEC is unchanged since the producer. Do not treat
// a half-width or unresolved write as killing a full VGPR.
bool overwritesVgpr(const LogicalInstruction& inst, const StinkyRegister& reg) {
    if (inst.dests.size() != 1 || inst.dests.front() != reg || !isPlainVgpr(inst.dests.front()))
        return false;
    switch (inst.getOpcode()) {
        case logical::VMovB32:
        case logical::VAddF32:
        case logical::VMulF32:
        case logical::VFmaF32:
            return true;
        default:
            return false;
    }
}

bool canRewriteSingleUse(const LogicalInstruction& producer, const LogicalInstruction& consumer,
                         const StinkyRegister& result, RewriteAt rewriteAt) {
    if (!hasKnownAccesses(&producer) || !hasKnownAccesses(&consumer) || !isPlainVgpr(result) ||
        producer.dests.size() != 1 || !isPlainVgpr(producer.dests.front()) ||
        consumer.dests.size() != 1 || !isPlainVgpr(consumer.dests.front()))
        return false;

    // The generic patterns replace one operand, not every occurrence in the consumer.
    const auto reads = std::ranges::count_if(
        consumer.srcs, [&](const auto& src) { return mayAccess(src, result); });
    if (reads != 1) return false;

    const bool atProducer = rewriteAt == RewriteAt::Producer;
    const auto& newDst = consumer.dests.front();
    if (!atProducer) {
        // Moving a copy source into a VALU is encoding-neutral for a plain VGPR.
        // SGPRs/literals may change encoding constraints or half-literal semantics.
        if (producer.getOpcode() == logical::VMovB32 &&
            (producer.srcs.size() != 1 || !isPlainVgpr(producer.srcs.front())))
            return false;
        for (const auto& src : producer.srcs) {
            if (isNumericLiteral(src)) continue;
            if (!isResolvedRegister(src) ||
                (src.reg.type != RegType::V && src.reg.type != RegType::S))
                return false;
        }
    }

    // Walk the actual block list: the pattern's logical-only view skips native IR.
    for (const IRBase* node = producer.getNext(); node != &consumer; node = node->getNext()) {
        const auto* mid = node ? dyn_cast<LogicalInstruction>(node) : nullptr;
        if (!hasKnownAccesses(mid) || mayAccess(mid->srcs, result) || mayAccess(mid->dests, result))
            return false;
        if (atProducer) {
            // The rewrite would write the consumer's destination earlier.
            if (mayAccess(mid->srcs, newDst) || mayAccess(mid->dests, newDst)) return false;
        } else {
            // The rewrite reads the producer's inputs later; their values must be unchanged.
            for (const auto& src : producer.srcs) {
                if (src.isRegister() && mayAccess(mid->dests, src)) return false;
            }
        }
    }

    // Either the rewrite still defines this register at the producer, or the
    // consumer kills the old value itself. In both cases later uses see the new value.
    if (atProducer ? newDst == result : overwritesVgpr(consumer, result)) return true;
    for (const IRBase* node = consumer.getNext(); node; node = node->getNext()) {
        const auto* post = dyn_cast<LogicalInstruction>(node);
        if (post && post->getOpcode() == logical::SEndpgm) return true;
        if (!hasKnownAccesses(post) || mayAccess(post->srcs, result)) return false;
        if (overwritesVgpr(*post, result)) return true;
    }
    // An empty successor list is not proof of deadness before CFG construction.
    // Only a standalone, non-callable single-block function can end implicitly.
    const auto* bb = consumer.getParent();
    const auto* func = bb->getParent();
    return func && func->size() == 1 && !func->getIsCallable() && bb->getSuccessors().empty();
}
}  // namespace
}  // namespace stinkytofu::hlir_patterns

// Include generated pattern matchers
#include "LogicalIRPatterns.inc"

namespace {
using namespace stinkytofu;
using hlir_patterns::PatternMatcher;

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
        auto patterns = hlir_patterns::createAllPatterns();

        // Restrict to the requested subset by name when an allowlist was given.
        // Empty allowlist == run every pattern (unit tests / intrinsic-compiler).
        if (!enabledPatterns.empty()) {
            std::vector<std::unique_ptr<PatternMatcher>> selected;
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
                         const std::vector<std::unique_ptr<PatternMatcher>>& patterns) {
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

        for (size_t i = 0; i < instructions.size();) {
            auto* inst = instructions[i];
            PatternMatcher::MatchContext context{&instructions, i};
            auto tryPatterns = [&]() -> std::optional<PatternMatcher::RewriteResult> {
                for (auto& pattern : patterns) {
                    if (auto result = pattern->tryMatchAndRewrite(inst, context);
                        result && result->applied)
                        return result;
                }
                return std::nullopt;
            };

            auto result = tryPatterns();
            if (!result && inst->isCommutative() && inst->srcs.size() >= 2) {
                std::swap(inst->srcs[0], inst->srcs[1]);
                result = tryPatterns();
                if (!result) std::swap(inst->srcs[0], inst->srcs[1]);
            }
            if (!result) {
                ++i;
                continue;
            }

            for (auto* toRemove : result->instructionsToRemove) {
                auto it = std::find(instructions.begin(), instructions.end(), toRemove);
                assert(it != instructions.end());
                if (static_cast<size_t>(it - instructions.begin()) < i) --i;
                instructions.erase(it);

                // Block-owned nodes notify through eraseIR. Externally owned leaves
                // are only detached, so notify their group observers explicitly.
                Function* parent = bb.getParent();
                if (toRemove->ownedExternally && parent && parent->eraseObserver())
                    parent->eraseObserver()(toRemove, toRemove->getNext(), toRemove->getPrev());
                toRemove->safeErase();
            }
            ++optimizationCount;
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
