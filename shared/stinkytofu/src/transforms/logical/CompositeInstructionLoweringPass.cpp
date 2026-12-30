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

#include "stinkytofu/transforms/logical/CompositeInstructionLoweringPass.hpp"

#include <cstdint>
#include <string>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/LogicalToAsmMappings_generated.inc"
#include "stinkytofu/ir/logical/LogicalInstructions.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"

namespace {
using namespace stinkytofu;

/**
 * @brief Get assembly mnemonic for a logical IR instruction on the given arch (per-arch map only).
 */
std::string getIRMnemonic(const char* logicalName, GfxArchID arch) {
    const char* m = getMnemonicForLogicalOnArch(logicalName, arch);
    return m ? std::string(m) : "";
}

/// Implementation of the CompositeInstructionLoweringPass using unified Pass infrastructure
class CompositeInstructionLoweringPassImpl : public Pass {
   public:
    static constexpr const char* PassName = "CompositeInstructionLoweringPass";
    static char ID;

    PassID getPassID() const override {
        return &ID;
    }

    const char* getName() const override {
        return PassName;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        // resolveArchId (not triple-only getGfxArchID) so composite expansion for a
        // stepping that shares its ISA triple with another (gfx1250 vs gfx1250v0)
        // resolves to the correct identity, matching ToStinkyAsmPass.
        const GemmTileConfig& tileConfig = passCtx.getGemmTileConfig();
        GfxArchID arch = resolveArchId(tileConfig.arch, tileConfig.archName);

        // Process all basic blocks
        for (BasicBlock& bb : func) {
            // Skip filtered basic blocks
            if (!passCtx.shouldProcessBasicBlock(bb)) continue;

            expandCompositeInstructions(bb, arch);
        }
        return preserveCFGAnalyses();
    }

   private:
    void expandCompositeInstructions(BasicBlock& bb, GfxArchID arch) {
        // Use iterators to allow insertion/removal during traversal
        auto it = bb.begin();
        while (it != bb.end()) {
            IRBase* irNode = &(*it);

            if (irNode->getType() == IRBase::IRType::LogicalIR) {
                LogicalInstruction* logicalInst = cast<LogicalInstruction>(irNode);
                if (logicalInst->isComposite()) {
                    // Expand this composite instruction
                    std::vector<LogicalInstruction*> expanded =
                        expandInstruction(logicalInst, arch);

                    if (expanded.empty()) {
                        // Third expansion state: the composite lowered to *zero*
                        // instructions (an arch-specific hazard pseudo whose wait-state
                        // collapses to nothing on this arch, e.g. SNopTransOpWait on a
                        // HasSchedMode arch). Delete the composite outright.
                        //
                        // There is no expansion to hand a group endpoint to, so retarget
                        // it onto a surviving neighbour -- forward for a `first`, backward
                        // for a `last` -- exactly like the normal BasicBlock::eraseIR erase
                        // path (removeIR/safeErase below bypass that observer).
                        if (Function* parent = bb.getParent(); parent && parent->eraseObserver())
                            parent->eraseObserver()(logicalInst, logicalInst->getNext(),
                                                    logicalInst->getPrev());

                        auto toRemove = it;
                        ++it;  // Move to next before removing
                        bb.removeIR(&(*toRemove));

                        logicalInst->safeErase();
                        continue;
                    }
                    if (expanded[0] != logicalInst) {
                        // Insert expanded instructions before the composite
                        for (auto* expandedInst : expanded) {
                            expandedInst->noSgprDedup = logicalInst->noSgprDedup;
                            bb.insertIR(it, static_cast<IRBase*>(expandedInst));
                        }

                        // removeIR/safeErase bypass the erase observer, so a group endpoint
                        // on the composite would dangle; hand it to its expansion.
                        if (Function* parent = bb.getParent(); parent && parent->eraseObserver())
                            parent->eraseObserver()(logicalInst, expanded.front(), expanded.back());

                        // Remove the composite instruction from the block
                        auto toRemove = it;
                        ++it;  // Move to next before removing
                        bb.removeIR(&(*toRemove));

                        logicalInst->safeErase();
                        continue;
                    }
                }
            }

            ++it;
        }
    }

    std::vector<LogicalInstruction*> expandInstruction(LogicalInstruction* irInst, GfxArchID arch) {
        std::vector<LogicalInstruction*> result;

        // ================================================================
        // VAddPKF32: Packed add F32
        // ================================================================
        if (irInst->getOpcode() == logical::VAddPKF32) {
            if (isInstructionSupported("VAddPKF32", arch)) {
                // Keep as-is (architecture supports it)
                result.push_back(irInst);
            } else {
                // Expand to v_add_f32 (simplified - only low part)
                const auto& dst = irInst->dests[0];
                const auto& src0 = irInst->srcs[0];
                const auto& src1 = irInst->srcs[1];

                auto* addLow = VAddF32(dst, src0, src1, std::nullopt, std::nullopt,
                                       irInst->comment + " (expanded)");
                result.push_back(addLow);
            }
        }
        // ================================================================
        // VMulPKF32: Packed multiply F32
        // ================================================================
        else if (irInst->getOpcode() == logical::VMulPKF32) {
            if (isInstructionSupported("VMulPKF32", arch)) {
                result.push_back(irInst);
            } else {
                const auto& dst = irInst->dests[0];
                const auto& src0 = irInst->srcs[0];
                const auto& src1 = irInst->srcs[1];

                auto* mulLow = VMulF32(dst, src0, src1, std::nullopt, std::nullopt,
                                       irInst->comment + " (expanded)");
                result.push_back(mulLow);
            }
        }
        // ================================================================
        // VMovB64: 64-bit move
        // ================================================================
        else if (irInst->getOpcode() == logical::VMovB64) {
            if (isInstructionSupported("VMovB64", arch)) {
                result.push_back(irInst);
            } else {
                // For now, keep as-is (TODO: implement proper 64-bit lowering)
                result.push_back(irInst);
            }
        }
        // ================================================================
        // VLShiftLeftOrB32: (src0 << shift) | src1
        // ================================================================
        else if (irInst->getOpcode() == logical::VLShiftLeftOrB32) {
            if (isInstructionSupported("VLShiftLeftOrB32", arch)) {
                result.push_back(irInst);
            } else {
                // For now, keep as-is (TODO: expand to lshlrev + or)
                result.push_back(irInst);
            }
        }
        // ================================================================
        // SAddU64: 64-bit scalar add (composite)
        // ================================================================
        else if (irInst->getOpcode() == logical::SAddU64) {
            if (isInstructionSupported("SAddU64", arch)) {
                result.push_back(irInst);
            } else {
                // Fallback: SAddU32(lo) + SAddCU32(hi) via SCC carry
                const auto& dst = irInst->dests[0];
                const auto& src0 = irInst->srcs[0];
                const auto& src1 = irInst->srcs[1];

                auto* addLo = SAddU32(dst, src0, src1, irInst->comment + " (lo)");
                auto* addHi = SAddCU32(dst, src0, src1, irInst->comment + " (hi+carry)");
                result.push_back(addLo);
                result.push_back(addHi);
            }
        }
        // ================================================================
        // VAddNCU64: 64-bit vector add no-carry (composite)
        // ================================================================
        else if (irInst->getOpcode() == logical::VAddNCU64) {
            if (isInstructionSupported("VAddNCU64", arch)) {
                result.push_back(irInst);
            } else {
                // Fallback: VAddCOU32(lo, carry->VCC) + VAddCCOU32(hi, VCC)
                const auto& dst = irInst->dests[0];
                const auto& src0 = irInst->srcs[0];
                const auto& src1 = irInst->srcs[1];

                auto* addLo = VAddCOU32(dst, src0, src1, std::nullopt, std::nullopt,
                                        irInst->comment + " (lo)");
                auto* addHi = VAddCCOU32(dst, src0, src1, std::nullopt, std::nullopt,
                                         irInst->comment + " (hi+carry)");
                result.push_back(addLo);
                result.push_back(addHi);
            }
        }
        // ================================================================
        // VAddLShiftLeftU32: dst = (src0 + src1) << src2
        // ================================================================
        else if (irInst->getOpcode() == logical::VAddLShiftLeftU32) {
            if (isInstructionSupported("VAddLShiftLeftU32", arch)) {
                result.push_back(irInst);
            } else {
                // Fallback: VAddU32(dst, src0, src1) + VLShiftLeftB32(dst, src2, dst)
                const auto& dst = irInst->dests[0];
                const auto& src0 = irInst->srcs[0];
                const auto& src1 = irInst->srcs[1];
                const auto& src2 = irInst->srcs[2];

                auto* add = VAddU32(dst, src0, src1, std::nullopt, std::nullopt,
                                    irInst->comment + " (add)");
                auto* shift = VLShiftLeftB32(dst, src2, dst, std::nullopt, std::nullopt,
                                             irInst->comment + " (lshl)");
                result.push_back(add);
                result.push_back(shift);
            }
        }
        // ================================================================
        // VLShiftLeftAddU32: dst = (src0 << src2) + src1
        // ================================================================
        else if (irInst->getOpcode() == logical::VLShiftLeftAddU32) {
            if (isInstructionSupported("VLShiftLeftAddU32", arch)) {
                result.push_back(irInst);
            } else {
                // Fallback: VLShiftLeftB32(dst, src2, src0) + VAddU32(dst, dst, src1)
                const auto& dst = irInst->dests[0];
                const auto& src0 = irInst->srcs[0];
                const auto& src1 = irInst->srcs[1];
                const auto& src2 = irInst->srcs[2];

                auto* shift = VLShiftLeftB32(dst, src2, src0, std::nullopt, std::nullopt,
                                             irInst->comment + " (lshl)");
                auto* add =
                    VAddU32(dst, dst, src1, std::nullopt, std::nullopt, irInst->comment + " (add)");
                result.push_back(shift);
                result.push_back(add);
            }
        }
        // ================================================================
        // VReadfirstlaneB32Crosslane: cross-lane read first lane into SGPR
        // (composite). Logicalir-side extension point for the CDNA cross-lane
        // wait-state, kept registered to mirror the rocisa composite
        // rocisa::VReadfirstlaneB32Crosslane::setupInstructions().
        //
        // The logical path only ever runs on gfx1250 (HasSchedMode: the scoreboard
        // interlocks the VGPR -> v_readfirstlane_b32 dependency), so there is
        // nothing to insert here and this simply lowers to v_readfirstlane_b32.
        // gfx9 (gfx942/gfx950, the archs that actually need the preceding
        // "s_nop 0 // 1 wait states required before reading vgpr by lane") has no
        // StinkyTofu and is not expected to run the logical path, so no arch check
        // is done. This is deliberately a do-nothing seam: if a future CrosslaneWait
        // arch ever runs the logical path, prepend the SNop here, matching the
        // rocisa composite's expansion.
        // ================================================================
        else if (irInst->getOpcode() == logical::VReadfirstlaneB32Crosslane) {
            const auto& dst = irInst->dests[0];
            const auto& src0 = irInst->srcs[0];
            result.push_back(VReadfirstlaneB32(dst, src0, irInst->comment));
        }
        // ================================================================
        // SNopCrosslaneWait: the lone retrospective cross-lane wait s_nop
        // (composite), mirroring rocisa::SNopCrosslaneWait::setupInstructions().
        //
        // The logical path only runs on gfx1250 (HasSchedMode interlocks the
        // cross-lane read), so the wait collapses to zero instructions and the
        // composite is deleted via the empty=delete state above. gfx9 keeps the
        // s_nop via the rocisa composite. Note gfx1250 never actually builds
        // site 3 (it uses TDM, not the DirectToLds LocalWriteUseSgpr path, and
        // CrosslaneWait is false), so this expand case is a defensive seam that
        // never executes today -- it exists to keep the W3 family uniformly
        // dual-wired.
        // ================================================================
        else if (irInst->getOpcode() == logical::SNopCrosslaneWait) {
            // Intentionally emit nothing: empty result -> composite deleted.
        }
        // ================================================================
        // SNopTransOpWait: the transcendental-op wait s_nop (composite).
        // Logicalir-side extension point mirroring the rocisa composite
        // rocisa::SNopTransOpWait::setupInstructions().
        //
        // The logical path only ever runs on gfx1250, whose TransOpWait cap is
        // set, so this mirrors the rocisa composite's bare-TransOpWait predicate
        // and emits the "s_nop 0 // 1 wait states" here. Keeping the s_nop (rather
        // than dropping it on HasSchedMode and leaning on the delay-alu TRANS32_DEP
        // scoreboard) is required for two reasons: the migration must stay
        // byte-identical to develop, and not every TransOpWait call site has a
        // delay-alu backstop (softmax's exp/rcp waits run no insertDelayAlu pass).
        // The hardcoded "1 wait states" and literal 0 match the rocisa lazy path's
        // SNop(0, "1 wait states"), so the trial (eager) and lazy paths stay
        // byte-identical. gfx9 (gfx942/gfx950) has no StinkyTofu and is not expected
        // to run the logical path; the rocisa composite owns its wait-state.
        // ================================================================
        else if (irInst->getOpcode() == logical::SNopTransOpWait) {
            result.push_back(SNop(StinkyRegister(0), "1 wait states"));
        }
        // ================================================================
        // SNopSdwaWait: the SDWA write->read wait s_nop (composite).
        // Logicalir-side extension point mirroring the rocisa composite
        // rocisa::SNopSdwaWait::setupInstructions().
        //
        // The logical path only ever runs on gfx1250, whose SDWAWait cap is set,
        // so this mirrors the rocisa composite's bare-SDWAWait predicate and emits
        // the "s_nop 0 // 1 wait states" here. Even though gfx1250 has NoSDWA (the
        // plain v_or path is taken, so the s_nop guards a hazard that no longer
        // exists there), we still emit it wherever SDWAWait is set: the migration
        // must stay byte-identical to develop rather than second-guessing its
        // output. The hardcoded "1 wait states" and literal 0 match the rocisa lazy
        // path's SNop(0, "1 wait states"), so the trial (eager) and lazy paths stay
        // byte-identical. gfx9 (gfx942/gfx950) has no StinkyTofu and is not expected
        // to run the logical path; the rocisa composite owns its wait-state.
        // ================================================================
        else if (irInst->getOpcode() == logical::SNopSdwaWait) {
            result.push_back(SNop(StinkyRegister(0), "1 wait states"));
        } else {
            // Unknown composite - keep as-is
            result.push_back(irInst);
        }

        return result;
    }

    bool isInstructionSupported(const std::string& logicalName, GfxArchID arch) const {
        std::string mnemonic = getIRMnemonic(logicalName.c_str(), arch);
        if (mnemonic.empty()) {
            return false;
        }

        uint16_t isaOpcode = getMnemonicToIsaOpcode(mnemonic, arch);
        if (isaOpcode == 0) {
            return false;
        }

        const HwInstDesc* desc = getMCIDByIsaOp(isaOpcode, arch);
        return desc != nullptr;
    }
};

char CompositeInstructionLoweringPassImpl::ID = 0;

}  // anonymous namespace

namespace stinkytofu {
std::unique_ptr<Pass> createCompositeInstructionLoweringPass() {
    return std::make_unique<CompositeInstructionLoweringPassImpl>();
}

}  // namespace stinkytofu
