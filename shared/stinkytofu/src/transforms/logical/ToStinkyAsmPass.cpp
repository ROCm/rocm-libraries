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

#include "stinkytofu/transforms/logical/ToStinkyAsmPass.hpp"

#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/HwRegHelpers.hpp"
#include "stinkytofu/hardware/MFMAEncoding.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/ir/logical/LogicalInstructions.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/transforms/asm/LegalizationUtils.hpp"

// Per-arch logical name -> ASM mnemonic (same data as Rocisa LogicalToArchMap; gives correct
// ds_read vs ds_load etc.)
#include "stinkytofu/ir/LogicalToAsmMappings_generated.inc"

// For ArchHelper access
using namespace stinkytofu;
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace stinkytofu;

/**
 * @brief Generate mnemonic for MFMA instructions
 *
 * Follows rocisa mnemonic format from rocisa/include/instruction/mfma.hpp:preStr()
 * CDNA (gfx942, gfx950): v_mfma_{accType}_{m}x{n}x{k}[_{blocks}b]_{instType}[_1k]
 * RDNA (gfx1250): v_wmma_{accType}_{m}x{n}x{k}_{instType}[_1k]
 */
std::string generateMFMAMnemonic(const std::string& accType, int m, int n, int k, int blocks,
                                 const std::string& instType, bool mfma1k, GfxArchID arch,
                                 bool scaled = false) {
    std::string variantStr = std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);

    // RDNA architectures (gfx12+) use v_wmma instead of v_mfma
    const auto* archInfo = ArchHelper::getInstance().getArchInfo(arch);
    bool isRDNA = (archInfo && archInfo->major >= 12);

    if (isRDNA) {
        // RDNA: v_wmma[_scale]_{accType}_{m}x{n}x{k}_{instType}[_1k]
        // gfx1250 forceScaledWMMA emits the scale-instruction encoding for
        // low-precision (f8f6f4/f4) WMMA (rocisa mfma.hpp:forceScaledWMMA()).
        std::string wmmaPrefix = scaled ? "v_wmma_scale_" : "v_wmma_";
        std::string mfma1kSuffix = mfma1k ? "_1k" : "";
        return wmmaPrefix + accType + "_" + variantStr + "_" + instType + mfma1kSuffix;
    } else {
        // CDNA: v_mfma_{accType}_{m}x{n}x{k}[_{blocks}b]_{instType}[_1k]
        std::string blocksSuffix = (blocks > 1) ? std::to_string(blocks) + "b_" : "";
        std::string mfma1kSuffix = mfma1k ? "_1k" : "";
        return "v_mfma_" + accType + "_" + variantStr + "_" + blocksSuffix + instType +
               mfma1kSuffix;
    }
}

/**
 * @brief Generate mnemonic for SMFMA (Sparse MFMA) instructions
 *
 * CDNA (gfx942, gfx950): v_smfmac_{accType}_{m}x{n}x{k}_{instType}
 * RDNA (gfx1250): v_swmmac_{accType}_{m}x{n}x{k}_{instType}
 * gfx1250 has no MFMA/SMFMA; the sparse matrix op is SWMMAC (v_swmmac_*),
 * mirroring how generateMFMAMnemonic maps MFMA->WMMA for RDNA.
 * Note: blocks parameter is NOT part of the mnemonic, it's an instruction modifier/operand
 */
std::string generateSMFMAMnemonic(const std::string& accType, int m, int n, int k, int blocks,
                                  const std::string& instType, GfxArchID arch) {
    std::string variantStr = std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);

    // RDNA architectures (gfx12+) use v_swmmac instead of v_smfmac (blocks is
    // not part of the mnemonic for either family).
    const auto* archInfo = ArchHelper::getInstance().getArchInfo(arch);
    bool isRDNA = (archInfo && archInfo->major >= 12);

    const char* prefix = isRDNA ? "v_swmmac_" : "v_smfmac_";
    return prefix + accType + "_" + variantStr + "_" + instType;
}

/**
 * @brief Generate mnemonic for MXMFMA (Mixed-precision scaled WMMA) instructions
 *
 * Follows rocisa mnemonic format from rocisa/include/instruction/mfma.hpp:preStr()
 * Format: v_wmma_scale[16]_f32_{m}x{n}x{k}_{instType}
 * Note: Uses "v_wmma_scale" prefix, not "v_mxmfma"
 */
std::string generateMXMFMAMnemonic(int m, int n, int k, int block, const std::string& instType) {
    std::string variantStr = std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
    std::string blockStr = (block == 16) ? "16" : "";

    return "v_wmma_scale" + blockStr + "_f32_" + variantStr + "_" + instType;
}

/**
 * Why negAcc is refused on this target and accumulator, or nullptr when it is lowered.
 *
 * neg_lo:[0,0,1] is emitted only on the forms printed as v_wmma (major >= 12,
 * as in getMfmaMnemonic) with an f16, bf16 or f32 accumulator, which is where
 * the gfx1250 / gfx1251 assembler accepts it. On gfx1250 / gfx1251 this is the
 * rule and the messages of rocisa MFMAInstruction::checkNegate. Older targets,
 * printed as v_mfma, are all refused here; rocisa refuses only those with the
 * HasMFMA capability.
 */
const char* negAccTargetError(const std::string& accType, GfxArchID arch) {
    const auto* archInfo = ArchHelper::getInstance().getArchInfo(arch);
    const bool isRDNA = (archInfo && archInfo->major >= 12);
    const bool floatAcc = accType == "f16" || accType == "bf16" || accType == "f32";
    if (!isRDNA || !floatAcc)
        return "MFMA: negAcc needs a WMMA with an f16, bf16 or f32 accumulator";
    return nullptr;
}

/// As negAccTargetError; an MFMA cannot combine negAcc with the operand negate either.
const char* mfmaNegAccError(const MFMAData& data, GfxArchID arch) {
    if (data.neg) return "MFMA: negAcc cannot be combined with neg";
    return negAccTargetError(data.accType, arch);
}

/// MXMFMA has no operand negate, so only the target and the accumulator can be wrong.
const char* mfmaNegAccError(const MXMFMAData& data, GfxArchID arch) {
    return negAccTargetError(data.accType, arch);
}

// gfx1250 logical-IR migration (W1): forceScaledWMMA verdict. Single source is
// stinkytofu mfma_encoding::forceScaled, shared with rocisa mfma.hpp so the two back
// ends cannot drift. isLowPrecision still tests the coarse instType (f8f6f4 / f4).
bool mfmaScaled(const MFMAData* data, const AsmCapsConfig& caps) {
    const bool isLowPrecision = (data->instType == "f8f6f4") || (data->instType == "f4");
    return mfma_encoding::forceScaled(caps.hasMFMA, caps.forceScaledWMMA, isLowPrecision);
}

// gfx1250 f8f6f4-family WMMA: whether the (un-gated) per-matrix formats carried on the
// logical MFMA should be emitted as matrix_*_fmt modifiers. Single source is stinkytofu
// mfma_encoding::emitMatrixFmt, shared with rocisa mfma.hpp getArgStr; here we only map
// the StinkyTofu MatrixFmt to the neutral MFMAFmt (1:1 by value).
bool emitMatrixFmt(MatrixFmt a, MatrixFmt b, int m, int n, int k, const AsmCapsConfig& caps) {
    const auto toFmt = [](MatrixFmt f) {
        return static_cast<mfma_encoding::MFMAFmt>(static_cast<uint8_t>(f));
    };
    return mfma_encoding::emitMatrixFmt(toFmt(a), toFmt(b), m, n, k, caps.hasWMMA_f8f6f4,
                                        caps.hasWMMA_V3, caps.forceScaledWMMA);
}

// gfx1250 MX (scaled) WMMA: whether the (un-gated) per-matrix formats carried on the
// logical MXMFMA should be emitted as matrix_*_fmt modifiers. Single source is stinkytofu
// mfma_encoding::emitMxMatrixFmt, shared with rocisa mfma.hpp
// MXMFMAInstruction::wmmaInputPermuteStr; here we only map the StinkyTofu MatrixFmt to the
// neutral MFMAFmt (1:1 by value). No caps term on this path (f4_t is a hard constexpr 32).
bool emitMxMatrixFmt(MatrixFmt a, MatrixFmt b, int m, int n, int k) {
    const auto toFmt = [](MatrixFmt f) {
        return static_cast<mfma_encoding::MFMAFmt>(static_cast<uint8_t>(f));
    };
    return mfma_encoding::emitMxMatrixFmt(toFmt(a), toFmt(b), m, n, k);
}

// Helper to create assembly instruction from IR
StinkyInstruction* createAsmFromIR(LogicalInstruction* irInst, GfxArchID arch,
                                   const AsmCapsConfig& caps) {
    const char* logicalName = irInst->getLogicalName();

    // Get the architecture-specific mnemonic
    uint16_t isaOpcode = 0;
    std::string mnemonic;

    // ====================================================================
    // Special Instructions: MFMA, SMFMA, MXMFMA
    // ====================================================================
    // Generate mnemonics dynamically from instruction metadata
    if (irInst->getOpcode() == logical::MFMA) {
        const MFMAData* data = irInst->asMFMA();
        if (!data) {
            STINKY_UNREACHABLE("MFMA instruction has no MFMAData");
            return nullptr;
        }
        mnemonic = generateMFMAMnemonic(data->accType, data->m, data->n, data->k, data->blocks,
                                        data->instType, data->mfma1k, arch, mfmaScaled(data, caps));
    } else if (irInst->getOpcode() == logical::SMFMA) {
        const SMFMAData* data = irInst->asSMFMA();
        if (!data) {
            STINKY_UNREACHABLE("SMFMA instruction has no SMFMAData");
            return nullptr;
        }
        mnemonic = generateSMFMAMnemonic(data->accType, data->m, data->n, data->k, data->blocks,
                                         data->instType, arch);
    } else if (irInst->getOpcode() == logical::MXMFMA) {
        const MXMFMAData* data = irInst->asMXMFMA();
        if (!data) {
            STINKY_UNREACHABLE("MXMFMA instruction has no MXMFMAData");
            return nullptr;
        }
        mnemonic = generateMXMFMAMnemonic(data->m, data->n, data->k, data->block, data->instType);
    }
    // ====================================================================
    // Special Instructions: SWaitAlu, SchedulingFence
    // ====================================================================
    else if (irInst->getOpcode() == logical::SWaitAlu) {
        const SWaitAluLogicalData* data = irInst->asSWaitAlu();
        if (!data) {
            STINKY_UNREACHABLE("SWaitAlu instruction has no SWaitAluLogicalData");
            return nullptr;
        }
        isaOpcode = getMnemonicToIsaOpcode("s_wait_alu", arch);
        const HwInstDesc* desc = getMCIDByIsaOp(isaOpcode, arch);
        if (!desc) {
            STINKY_UNREACHABLE("SWaitAlu: s_wait_alu not supported on this architecture");
            return nullptr;
        }
        StinkyInstruction* asmInst = IRBase::createIR<StinkyInstruction>(desc);
        SWaitAluData waitAluData(data->va_vdst, data->va_sdst, data->va_ssrc, data->hold_cnt,
                                 data->vm_vsrc, data->va_vcc, data->sa_sdst);
        asmInst->addModifier<SWaitAluData>(waitAluData);
        if (!irInst->comment.empty()) {
            asmInst->addModifier(CommentData(irInst->comment));
        }
        return asmInst;
    } else if (irInst->getOpcode() == logical::SchedulingFence) {
        static const HwInstDesc fenceMCID{
            GFX::FENCE, GFX::FENCE, 0, 0, 0, 0, "FENCE", makeFlagSet({InstFlag::IF_HasSideEffect})};
        StinkyInstruction* asmInst = IRBase::createIR<StinkyInstruction>(&fenceMCID);
        if (!irInst->comment.empty()) {
            asmInst->addModifier(CommentData(irInst->comment));
        }
        // A fence can be a GIR block's ONLY content -- an arm that moves nothing still has to be
        // a block the frame graph can name -- so it carries the action naming that block.
        if (irInst->giraction.has_value()) {
            asmInst->addModifier<GirActionData>(irInst->giraction.value());
        }
        return asmInst;
    }
    // ====================================================================
    // Regular instructions: per-arch map only (LogicalToAsmMappings_generated.inc)
    // Every lowering for each arch must be in the map; no fallback.
    // ====================================================================
    else {
        const char* archMnemonic = getMnemonicForLogicalOnArch(logicalName, arch);
        if (!archMnemonic) {
            STINKY_UNREACHABLE(
                ("ToStinkyAsmPass: No mapping for logical instruction '" +
                 std::string(logicalName) +
                 "' on this architecture; add to per-arch LogicalToArchMap (Gfx*.cpp).")
                    .c_str());
            return nullptr;
        }
        mnemonic = archMnemonic;
    }

    // Get the ISA opcode for this mnemonic on the target architecture
    isaOpcode = getMnemonicToIsaOpcode(mnemonic, arch);
    if (isaOpcode == GFX::INVALID) {
        // getMCIDByIsaOp indexes the MCID table directly, so an INVALID opcode
        // would read out of bounds and yield a non-null bogus pointer that the
        // !desc check below cannot catch (this used to segfault). Fail cleanly.
        STINKY_UNREACHABLE(
            ("ToStinkyAsmPass: No ISA opcode for mnemonic '" + mnemonic +
             "' on this architecture (missing hardware .def entry or wrong mnemonic).")
                .c_str());
        return nullptr;
    }
    const HwInstDesc* desc = getMCIDByIsaOp(isaOpcode, arch);

    if (!desc) {
        STINKY_UNREACHABLE(
            ("ToStinkyAsmPass: Instruction not supported on architecture: " + mnemonic).c_str());
        return nullptr;
    }

    // Create the assembly instruction
    StinkyInstruction* asmInst = IRBase::createIR<StinkyInstruction>(desc);

    // Copy operands from IR to assembly.
    // Handle the store-instruction mismatch: LogicalInstruction may place vdata
    // in dests (it's the "output" of the Python instruction), but the HW format
    // (e.g. MUBUF_STORE) defines ALL operand fields as sources (S0..S3).  When
    // the HW descriptor has zero dest fields but irInst has dests, prepend them
    // to srcRegs so that forEachVgprOperandField lines up registers with HW fields.
    bool hwHasDestField = false;
    if (desc) {
        for (const auto& f : desc->operandFields) {
            if (f.isDest || f.isReadWrite) {
                hwHasDestField = true;
                break;
            }
        }
    }

    // Adaptor / Python logical IR carries HWRegContainer as a LiteralString
    // ("hwreg(HW_REG_IB_STS2,6,4)"). Resolve it here — ToStinkyAsmPass already
    // has the target arch — so emit matches the rocisa converter (numeric id).
    auto canonicalizeHwregOperands = [arch](std::vector<StinkyRegister>& regs) {
        for (auto& r : regs) r = HwReg::canonicalizeOperand(arch, r);
    };

    if (!irInst->dests.empty() && !hwHasDestField) {
        // HW has no dest field — logical dests are really src operands.
        std::vector<StinkyRegister> merged;
        merged.reserve(irInst->dests.size() + irInst->srcs.size());
        merged.insert(merged.end(), irInst->dests.begin(), irInst->dests.end());
        merged.insert(merged.end(), irInst->srcs.begin(), irInst->srcs.end());
        canonicalizeHwregOperands(merged);
        asmInst->setSrcRegs(merged);
    } else {
        std::vector<StinkyRegister> destRegs = irInst->dests;
        std::vector<StinkyRegister> srcRegs = irInst->srcs;

        // Read-write operands encoded as extra dest-position fields.
        // v_swap_b32 / v_permlane16_swap_b32 model BOTH exchanged vgprs as RW
        // dest fields (D0, D1), yet the logical form carries the second vgpr as
        // a *source*. The generic mapping (logical dests->destRegs,
        // logical srcs->srcRegs) then leaves destRegs one register short, and
        // the emitter — which prints one operand per dest field and never emits
        // RW fields as sources (emitSrcCount counts only non-dest fields) —
        // silently drops it, producing e.g. "v_swap_b32 v0" (missing operand).
        // Mirror rocisa's VSwapB32::getDstParams/getSrcParams: every RW operand
        // must appear in BOTH destRegs (for emission) and srcRegs (so use-def
        // tracking still sees the read).
        size_t numDestFields = 0;
        bool hasRWDest = false;
        for (const auto& f : desc->operandFields) {
            if (f.isDest) {
                numDestFields++;
                if (f.isReadWrite) hasRWDest = true;
            }
        }
        if (hasRWDest) {
            // v_swap_b32 / v_permlane16_swap_b32 carry a RW dest as a logical
            // *source*, leaving destRegs one register short; pad it from the
            // leading srcRegs so the dest field is still emitted.
            if (numDestFields > destRegs.size()) {
                size_t need = numDestFields - destRegs.size();
                for (size_t k = 0; k < need && k < srcRegs.size(); ++k) {
                    destRegs.push_back(srcRegs[k]);
                }
            }
            // Every RW dest field is ALSO a read (v_swap exchange; s_cmov_b32
            // conditionally preserves its old dest). rocisa models these in both
            // getDstParams and getSrcParams; the generic logical->asm mapping only
            // put them in destRegs, so use-def tracking (and the DAG scheduler)
            // missed the read. Mirror rocisa: every RW dest must also appear in
            // srcRegs (emitSrcCount ignores dest fields, so it is not re-emitted).
            size_t destIdx = 0;
            for (const auto& f : desc->operandFields) {
                if (!f.isDest) continue;
                if (f.isReadWrite && destIdx < destRegs.size()) {
                    const StinkyRegister& rw = destRegs[destIdx];
                    bool present = false;
                    for (const auto& s : srcRegs) {
                        if (s == rw) {
                            present = true;
                            break;
                        }
                    }
                    if (!present) srcRegs.push_back(rw);
                }
                ++destIdx;
            }
        }

        canonicalizeHwregOperands(destRegs);
        canonicalizeHwregOperands(srcRegs);
        if (!destRegs.empty()) {
            asmInst->setDestRegs(destRegs);
        }
        if (!srcRegs.empty()) {
            asmInst->setSrcRegs(srcRegs);
        }
    }

    // gfx1250 forceScaledWMMA: the scale-instruction encoding (v_wmma_scale_*)
    // carries two extra scale source operands. rocisa emits them as literal 0
    // (no actual scaling), matching MXWMMA_SCALE fields S3/S4. Append them so
    // the operand list becomes acc, a, b, acc2, 0, 0.
    if (irInst->getOpcode() == logical::MFMA) {
        const MFMAData* mfmaData = irInst->asMFMA();
        // scaleOperands = scaled && HasWMMA_f8f6f4 (rocisa only appends the two zero
        // scale sources under getArgStr's HasWMMA_f8f6f4 branch). Re-derived from caps
        // rather than read off the converter-baked MFMAData flag.
        if (mfmaData && mfmaScaled(mfmaData, caps) && caps.hasWMMA_f8f6f4) {
            asmInst->addSrcReg(StinkyRegister(0));
            asmInst->addSrcReg(StinkyRegister(0));
        }
    }

    // v_add_co_u32 / v_sub_co_u32 / v_add_co_ci_u32 carry VCC as EXPLICIT ISA
    // operands: the carry-out is a second dest (dst1) and, for the _ci form, the
    // carry-in is a trailing src. rocisa emits these (dst1=VCC / src2=VCC) and the
    // rocisa->asm converter keeps them, so the DAG scheduler and wait passes see
    // the VCC def/use. The logical factory drops
    // them, which left the scheduler blind to the VCC hazard and relied on a text
    // post-process to re-insert vcc *after* scheduling. Re-attach them here so the
    // asm IR matches the native converter (dst, vcc, src0, src1[, vcc]).
    {
        const logical::Opcode op = irInst->getOpcode();
        if (op == logical::VAddCOU32 || op == logical::VSubCoU32 || op == logical::VAddCCOU32) {
            const StinkyRegister vcc = StinkyRegister::getVCCRegister(getWaveFrontSize(arch));
            // Add VCC only when the operand list does not already carry it. The logical
            // factory DROPS VCC, so it must be re-attached here. But the
            // rocisa->logical converter KEEPS it (CommonInstruction::getDstParams returns
            // {dst, dst1=VCC} and getSrcParams keeps the _ci carry-in), so re-adding
            // unconditionally would emit a duplicate "vcc_lo" operand and diverge from
            // path 1. Guard each side independently so both paths converge.
            auto contains = [&vcc](const std::vector<StinkyRegister>& regs) {
                for (const auto& r : regs) {
                    if (r == vcc) return true;
                }
                return false;
            };
            if (!contains(asmInst->getDestRegs())) {
                asmInst->addDestReg(vcc);  // carry-out (dst1)
            }
            if (op == logical::VAddCCOU32 && !contains(asmInst->getSrcRegs())) {
                asmInst->addSrcReg(vcc);  // carry-in (src2)
            }
        }
    }

    // Copy comment
    if (!irInst->comment.empty()) {
        asmInst->addModifier(CommentData(irInst->comment));
    }

    // Copy instruction modifiers from logical IR to assembly IR
    if (irInst->ds.has_value()) {
        asmInst->addModifier<DSModifiers>(irInst->ds.value());
    }
    if (irInst->flat.has_value()) {
        asmInst->addModifier<FLATModifiers>(irInst->flat.value());
    }
    if (irInst->global.has_value()) {
        asmInst->addModifier<GLOBALModifiers>(irInst->global.value());
    }
    if (irInst->cacheScope.has_value()) {
        asmInst->addModifier<CacheScopeModifiers>(irInst->cacheScope.value());
    }
    if (irInst->mubuf.has_value()) {
        asmInst->addModifier<MUBUFModifiers>(irInst->mubuf.value());
    }
    if (irInst->smem.has_value()) {
        asmInst->addModifier<SMEMModifiers>(irInst->smem.value());
    }
    if (irInst->tensor.has_value()) {
        asmInst->addModifier<TENSORModifiers>(irInst->tensor.value());
    }
    if (irInst->dpp.has_value()) {
        asmInst->addModifier<DPPModifiers>(irInst->dpp.value());
    }
    if (irInst->sdwa.has_value()) {
        asmInst->addModifier<SDWAModifiers>(irInst->sdwa.value());
    }
    if (irInst->vop3.has_value()) {
        asmInst->addModifier<VOP3PModifiers>(irInst->vop3.value());
    }
    if (irInst->true16.has_value()) {
        asmInst->addModifier<True16Modifiers>(irInst->true16.value());
    }
    if (irInst->memtoken.has_value()) {
        asmInst->addModifier<MemTokenData>(MemTokenData{irInst->memtoken.value()});
    }
    if (irInst->noDsSpread) asmInst->addModifier<NoDsSpreadData>(NoDsSpreadData{});
    if (irInst->noSgprDedup) asmInst->addModifier<NoSgprDedupData>(NoSgprDedupData{});
    if (irInst->longBranchLabel.has_value()) {
        // s_setpc_b64 long-branches jump to a compile-time-known label via a
        // computed address (register operand only, no label operand). Attach the
        // target as LabelData so CFGBuilderPass builds the CFG edge -- mirroring the
        // rocisa->asm path (ToStinkyTofuUtils::legalizeInstruction SSetPCB64 branch).
        // Without it the jump target (e.g. the FactorDim=1 epilogue) is unreachable
        // in the CFG and InsertWaitAluModulePass skips it, leaving mandatory
        // s_wait_alu hazard guards uninserted.
        asmInst->addModifier<LabelData>(LabelData{irInst->longBranchLabel.value()});
    }
    if (irInst->callTargets.has_value()) {
        // s_swappc_b64 callee labels. The rocisa->asm path attaches the same
        // CallTargetData in ToStinkyTofuUtils::legalizeInstruction (SSwapPCB64).
        // Calls have no label operand to fall back on (getCallTargets reads only
        // this modifier), so carrying it through logical IR is mandatory for the
        // asm IR to match path 1 rather than merely the emitted text.
        asmInst->addModifier<CallTargetData>(CallTargetData{irInst->callTargets.value()});
    }
    // Regular (non-long) branches carry their target as a LiteralString src operand
    // (rocisa getSrcParams()={labelName}); getBranchTargets() resolves it and the
    // emitter prints it, so the assembly text already matches. Path 1 additionally
    // attaches LabelData in legalizeInstruction, so attach it here too -- otherwise
    // the asm IR differs from path 1 by this modifier. Long branches (s_setpc_b64)
    // already received LabelData from longBranchLabel above (guard skips them), and
    // register-target returns carry no LiteralString operand (type check skips them).
    if (isBranch(*asmInst) && asmInst->getModifier<LabelData>() == nullptr &&
        !asmInst->getSrcRegs().empty()) {
        const StinkyRegister& target = asmInst->getSrcRegs()[0];
        if (target.dataType == StinkyRegister::Type::LiteralString) {
            asmInst->addModifier<LabelData>(LabelData{target.getLiteralString()});
        }
    }
    if (irInst->giraction.has_value()) {
        asmInst->addModifier<GirActionData>(irInst->giraction.value());
    }
    if (irInst->swaitcnt.has_value()) {
        // {vlcnt, vscnt, dlcnt, dscnt, kmcnt, maxLgkmcnt, maxVmcnt}. The rocisa
        // path attaches the same SWaitCntData so legalizeWaitCnt can split a
        // combined s_waitcnt into the gfx12+ typed waits. maxLgkmcnt and
        // maxVmcnt default to -1; the combined s_waitcnt emitter mins summed
        // lgkmcnt/vmcnt only when a max is present. Typed loadcnt/dscnt are
        // already clamped to MaxLoadcnt/MaxDscnt before they arrive here.
        const auto& w = irInst->swaitcnt.value();
        SWaitCntData wait{w[0], w[1], w[2], w[3], w[4], w[5], w[6]};
        wait.splitCounterWait = irInst->splitCounterWait;
        asmInst->addModifier<SWaitCntData>(wait);
    }
    if (irInst->sdelayalu.has_value()) {
        // s_delay_alu data carried from the adaptor's SDelayAlu shim. The
        // rocisa->asm path attaches the same SDelayAluData in
        // convertSDelayAluData; without it the emitter's s_delay_alu custom
        // operand path (StinkyAsmEmitter) asserts on the missing modifier, and
        // O0 kernels (RemoveDelayAlu gated off) would otherwise diverge from
        // native in the downstream wait/hazard passes.
        asmInst->addModifier<SDelayAluData>(irInst->sdelayalu.value());
    }

    // MFMA/SMFMA/MXMFMA: attach MFMAModifiers so downstream passes
    // (RegionClonePass, SetMatrixReusePass) can identify these instructions.
    if (irInst->getOpcode() == logical::MFMA || irInst->getOpcode() == logical::SMFMA ||
        irInst->getOpcode() == logical::MXMFMA) {
        MFMAModifiers mod;
        if (irInst->getOpcode() == logical::MFMA) {
            const MFMAData* data = irInst->asMFMA();
            if (data) {
                mod.reuseA = data->reuseA;
                mod.reuseB = data->reuseB;
                if (data->negAcc) {
                    // negAcc prints neg_lo:[0,0,1]; a request rocisa refuses to
                    // print is refused here too.
                    const char* negAccError = mfmaNegAccError(*data, arch);
                    if (negAccError) STINKY_UNREACHABLE(negAccError);
                    mod.negBits.numSrcs = 3;
                    mod.negBits.negLo = {0, 0, 1};
                } else if (data->neg) {
                    // rocisa MFMAInstruction::getArgStr: HasWMMA_V1 prints
                    // neg_lo:[1,1,1]; otherwise neg_lo:[1,1]. Single source is
                    // stinkytofu mfma_encoding::negSrcs, shared with rocisa mfma.hpp.
                    const int nSrcs = mfma_encoding::negSrcs(caps.hasWMMA_V1);
                    mod.negBits.numSrcs = static_cast<uint8_t>(nSrcs);
                    mod.negBits.negLo = {1, 1, static_cast<uint8_t>(nSrcs == 3 ? 1 : 0)};
                }
            }
            // gfx1250 f8f6f4-family WMMA carries per-matrix input formats
            // (matrix_a_fmt:MATRIX_FMT_FP6 ...). matrixAFmt/matrixBFmt now hold the
            // raw (un-gated) operand formats; apply rocisa's getArgStr gating here so
            // the modifier is emitted exactly when the native path would.
            if (data && (!data->matrixAFmt.empty() || !data->matrixBFmt.empty())) {
                const MatrixFmt rawA =
                    data->matrixAFmt.empty() ? MatrixFmt::NONE : parseMatrixFmt(data->matrixAFmt);
                const MatrixFmt rawB =
                    data->matrixBFmt.empty() ? MatrixFmt::NONE : parseMatrixFmt(data->matrixBFmt);
                if (emitMatrixFmt(rawA, rawB, data->m, data->n, data->k, caps)) {
                    MatrixFmtModifiers fmts;
                    fmts.fmtA = rawA;
                    fmts.fmtB = rawB;
                    asmInst->addModifier<MatrixFmtModifiers>(fmts);
                }
            }
        } else if (irInst->getOpcode() == logical::SMFMA) {
            const SMFMAData* data = irInst->asSMFMA();
            // SMFMA getArgStr always prints neg_lo:[1,1], including when HasWMMA_V1 is set.
            if (data && data->neg) {
                mod.negBits.negLo = {1, 1, 0};
                mod.negBits.numSrcs = 2;
            }
        } else if (irInst->getOpcode() == logical::MXMFMA) {
            const MXMFMAData* data = irInst->asMXMFMA();
            if (data) {
                mod.reuseA = data->reuseA;
                mod.reuseB = data->reuseB;
                if (data->negAcc) {
                    // Accumulator negate, as for MFMA above.
                    const char* negAccError = mfmaNegAccError(*data, arch);
                    if (negAccError) STINKY_UNREACHABLE(negAccError);
                    mod.negBits.numSrcs = 3;
                    mod.negBits.negLo = {0, 0, 1};
                }
                // gfx1250 f8f6f4-family scaled WMMA carries per-matrix input
                // formats (matrix_a_fmt:MATRIX_FMT_FP4 ...) and per-matrix scale
                // numeric formats (matrix_a_scale_fmt:N). Without the input format
                // the assembler assumes FP8 and rejects the FP4 register tuple
                // size; without the scale format the hardware misinterprets the
                // MX scale operands and produces numerically wrong results.
                // rocisa MXMFMAInstruction maps the scale datatype: f8 -> E4M3(2),
                // e5m3 -> E5M3(1), e8/other -> no modifier.
                auto scaleFmtFromStr = [](const std::string& s) {
                    if (s == "fp8" || s == "f8") return MatrixScaleFmt::E4M3;
                    if (s == "e5m3") return MatrixScaleFmt::E5M3;
                    return MatrixScaleFmt::NONE;
                };
                MatrixScaleFmt scaleFmtA = scaleFmtFromStr(data->mxScaleATypeStr);
                MatrixScaleFmt scaleFmtB = scaleFmtFromStr(data->mxScaleBTypeStr);
                // W1 S2: matrixAFmt/matrixBFmt now hold the raw (un-gated) operand
                // formats decoded from the InstType; apply rocisa's
                // wmmaInputPermuteStr emit gate here so the modifier is produced
                // exactly when the native path would. The scale_fmt / scale-select
                // modifiers are independent of this gate and still emit on their own.
                const MatrixFmt rawA =
                    data->matrixAFmt.empty() ? MatrixFmt::NONE : parseMatrixFmt(data->matrixAFmt);
                const MatrixFmt rawB =
                    data->matrixBFmt.empty() ? MatrixFmt::NONE : parseMatrixFmt(data->matrixBFmt);
                const bool emitFmt = emitMxMatrixFmt(rawA, rawB, data->m, data->n, data->k);
                const MatrixFmt gatedA = emitFmt ? rawA : MatrixFmt::NONE;
                const MatrixFmt gatedB = emitFmt ? rawB : MatrixFmt::NONE;
                if (gatedA != MatrixFmt::NONE || gatedB != MatrixFmt::NONE ||
                    scaleFmtA != MatrixScaleFmt::NONE || scaleFmtB != MatrixScaleFmt::NONE ||
                    data->mxScaleASel != 0 || data->mxScaleBSel != 0) {
                    MatrixFmtModifiers fmts;
                    fmts.fmtA = gatedA;
                    fmts.fmtB = gatedB;
                    fmts.scaleFmtA = scaleFmtA;
                    fmts.scaleFmtB = scaleFmtB;
                    fmts.scaleSelA = data->mxScaleASel;
                    fmts.scaleSelB = data->mxScaleBSel;
                    asmInst->addModifier<MatrixFmtModifiers>(fmts);
                }
            }
        }
        asmInst->addModifier<MFMAModifiers>(mod);
        asmInst->resolveMatrixFmtOverrides();
    }

    return asmInst;
}

/// Implementation of ToStinkyAsmPass using unified Pass infrastructure
class ToStinkyAsmPassImpl : public Pass {
   public:
    static constexpr const char* PassName = "ToStinkyAsmPass";
    static char ID;

    PassID getPassID() const override {
        return &ID;
    }

    const char* getName() const override {
        return PassName;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        // resolveArchId (not the triple-only getGfxArchID) so a kernel targeting a
        // stepping that shares its ISA triple with another (gfx1250 vs gfx1250v0)
        // selects the matching per-arch cost table, mirroring toStinkyTofuModule.
        const GemmTileConfig& tileConfig = passCtx.getGemmTileConfig();
        GfxArchID arch = resolveArchId(tileConfig.arch, tileConfig.archName);

        // gfx1250 logical-IR migration (W1): the MFMA/WMMA-family caps + strict toggle
        // ToStinkyAsmPass needs to re-derive the MFMA mnemonic / scale-operand /
        // matrix-fmt verdicts (forwarded from rocisa asmCaps via ModuleOptions).
        const AsmCapsConfig& caps = passCtx.getAsmCapsConfig();

        // Process all basic blocks
        for (BasicBlock& bb : func) {
            // Skip filtered basic blocks
            if (!passCtx.shouldProcessBasicBlock(bb)) continue;

            lowerToAsm(bb, arch, caps);
        }
        return PreservedAnalyses::none();
    }

   private:
    void lowerToAsm(BasicBlock& bb, GfxArchID arch, const AsmCapsConfig& caps) {
        // Builder used to legalize instructions that have no direct hardware
        // encoding on the target arch (e.g. ds_*_b192 on gfx1250).
        AsmIRBuilder irBuilder(bb, arch);

        // Use iterators to allow insertion/removal during traversal
        auto it = bb.begin();
        while (it != bb.end()) {
            IRBase* irNode = &(*it);

            if (irNode->getType() == IRBase::IRType::LogicalIR) {
                LogicalInstruction* logicalInst = cast<LogicalInstruction>(irNode);
                std::optional<SBarrierLogicalData> barrierData;
                if (const SBarrierLogicalData* data = logicalInst->asSBarrier())
                    barrierData = *data;

                // Lower to assembly
                StinkyInstruction* asmInst = createAsmFromIR(logicalInst, arch, caps);

                if (asmInst) {
                    // Insert assembly instruction before the logical instruction
                    bb.insertIR(it, asmInst);

                    // removeIR/safeErase bypass the erase observer, so a group endpoint
                    // on the logical node would dangle; hand it to its replacement.
                    if (Function* parent = bb.getParent(); parent && parent->eraseObserver())
                        parent->eraseObserver()(logicalInst, asmInst, asmInst);

                    // Remove the logical instruction from IRList
                    auto toRemove = it;
                    ++it;  // Move to next before removing
                    bb.removeIR(&(*toRemove));

                    logicalInst->safeErase();

                    // Attach implicit special registers (SCC/VCC/EXEC) declared by
                    // the HW flags (Flags.def: IF_ImplicitRead/WriteSCC,
                    // IF_ImplicitReadVCC, IF_ImplicitRead/WriteEXEC). The
                    // rocisa->asm path does this in
                    // ToStinkyTofuUtils::legalizeInstruction; the logical/adaptor
                    // path must do the same, otherwise scalar carry/compare/branch
                    // chains (s_add/s_addc/s_and/s_cmp/s_cbranch_scc ...) reach the
                    // DAG scheduler with no SCC def/use edges. The scheduler is then
                    // free to reorder across the hidden SCC dependency, which (via
                    // the software-prefetch/scheduling passes) duplicates LDS loads
                    // and corrupts results. Run it before the opcode-specific
                    // legalizations below so, e.g., v_cmpx gets its EXEC dest first.
                    legalizeImplicitSpecialRegisters(asmInst, getWaveFrontSize(arch));

                    // gfx1250 (and other RDNA) have no ds_*_b192 / ds_store_b256
                    // encoding. Match rocisa's DSStoreB192/DSLoadB192/DSStoreB256
                    // ::toString(), which always splits into a b128 + b64/b128 pair.
                    // The rocisa->stinky conversion path handles this in
                    // ToStinkyTofuUtils::legalizeInstruction; the logical->asm path
                    // (adaptor / PyLogicalModule) must do the same here. VGPR MSB
                    // is materialized later by InsertVgprMsbPass, so these splits
                    // do not apply an MSB offset themselves.
                    if (asmInst->getUnifiedOpcode() == GFX::ds_store_b192) {
                        legalizeDSStoreB192(asmInst, irBuilder, arch);
                    } else if (asmInst->getUnifiedOpcode() == GFX::ds_load_b192) {
                        legalizeDSLoadB192(asmInst, irBuilder, arch);
                    } else if (asmInst->getUnifiedOpcode() == GFX::ds_store_b256) {
                        legalizeDSStoreB256(asmInst, irBuilder, arch);
                    } else if (asmInst->getUnifiedOpcode() == GFX::s_barrier) {
                        // gfx1250 has no plain s_barrier; it must split into
                        // s_barrier_signal -1 / s_barrier_wait -1. The rocisa->stinky
                        // conversion path does this in ToStinkyTofuUtils::legalizeInstruction
                        // (GFX::s_barrier -> legalizeBarrier); the logical->asm path
                        // (adaptor / PyLogicalModule) must do the same here. Doing it now
                        // (before the asm pipeline) is also required so the workgroup
                        // s_barrier_wait -1 exists as a distinct instruction for
                        // InsertClusterBarrierPass to anchor its Rule 3/4 handshakes on.
                        if (barrierData) {
                            if (barrierData->tensorcnt >= 0)
                                asmInst->addModifier<SWaitTensorCntData>(SWaitTensorCntData{
                                    static_cast<int8_t>(barrierData->tensorcnt)});
                            const int barrierId = barrierData->clusterBarrier ? -3 : -1;
                            legalizeBarrier(asmInst, irBuilder, arch, barrierId,
                                            barrierData->separate, barrierData->wait);
                        } else {
                            legalizeBarrier(asmInst, irBuilder, arch);
                        }
                    } else if (asmInst->is(InstFlag::IF_VCmpX)) {
                        // gfx10/11/12 (RDNA, CMPXWritesSGPR=false) have no
                        // scheduler-visible exec-writing v_cmpx form; split into
                        // v_cmp (writes vcc) + s_mov exec, vcc — exactly what the
                        // rocisa->stinky path does in
                        // ToStinkyTofuUtils::legalizeInstruction (IF_VCmpX ->
                        // legalizeVCmpX). Doing it HERE (before the asm pipeline)
                        // makes the logical/adaptor path feed the DAG scheduler the
                        // same instruction stream native does, so scheduling and
                        // depctr_va_vdst wait-insertion match; leaving the raw
                        // v_cmpx (legalized only in a text post-process) perturbs
                        // the schedule and drops required waits.
                        const auto* archInfo = ArchHelper::getInstance().getArchInfo(arch);
                        std::map<std::string, int> archCaps;
                        archCaps["CMPXWritesSGPR"] =
                            (archInfo && archInfo->major != 10 && archInfo->major != 11 &&
                             archInfo->major != 12)
                                ? 1
                                : 0;
                        legalizeVCmpX(asmInst, irBuilder, arch, archCaps);
                    } else if (asmInst->getUnifiedOpcode() == GFX::s_waitcnt) {
                        // Split the combined s_waitcnt into the gfx12+ typed waits
                        // (s_wait_loadcnt / s_wait_dscnt / s_wait_kmcnt / ...) using
                        // the SWaitCntData forwarded above. The rocisa->stinky path
                        // does the same in ToStinkyTofuUtils::legalizeInstruction
                        // (GFX::s_waitcnt -> legalizeWaitCnt). Doing it before the
                        // asm pipeline is required: waitReconstruction() returns
                        // None for a bare s_waitcnt on gfx1250, so StinkyRemoveWaitCnt
                        // cannot strip it and the O3 wait/schedule passes are fed a
                        // spurious opaque barrier. legalizeWaitCnt no-ops when the
                        // SWaitCntData modifier is absent or the arch is not gfx12.5.
                        legalizeWaitCnt(asmInst, irBuilder, arch);
                    } else if (asmInst->getUnifiedOpcode() == GFX::v_nop &&
                               !asmInst->getSrcRegs().empty()) {
                        // v_nop carries its repeat count as the src0 literal (rocisa
                        // VNop::getSrcParams()={count}). Expand into `count` separate
                        // v_nop (or erase when count<=1) exactly as the rocisa->asm
                        // path does in ToStinkyTofuUtils::legalizeInstruction
                        // (GFX::v_nop -> legalizeVNop), so the asm IR matches path 1.
                        // Guard on a non-empty src list: the Logical IR `VNop` opcode
                        // is defined with numOperands=0 (LogicalInstructionDefs.inc), so
                        // a bare VNop() carries NO src0 count register at all -- unlike
                        // the rocisa path, which always attaches one. Calling
                        // legalizeVNop() unconditionally made getSrcReg(0) (srcRegs.at(0))
                        // throw std::out_of_range on a plain logical VNop, crashing
                        // LogicalToAsmComprehensive.AllInstructionsAllArchitectures.
                        // A bare, operand-less v_nop is already a single real nop, so
                        // skipping legalization here is correct -- nothing to expand.
                        legalizeVNop(asmInst, irBuilder, arch);
                    }
                    continue;
                }
            }

            ++it;
        }
    }
};

char ToStinkyAsmPassImpl::ID = 0;

}  // anonymous namespace

namespace stinkytofu {
std::unique_ptr<Pass> createToStinkyAsmPass() {
    return std::make_unique<ToStinkyAsmPassImpl>();
}

}  // namespace stinkytofu
