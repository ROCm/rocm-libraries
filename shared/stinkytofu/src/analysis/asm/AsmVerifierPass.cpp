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

#include "stinkytofu/analysis/asm/AsmVerifierPass.hpp"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <string_view>

#include "stinkytofu/ir/asm/ReadWriteOperands.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"

namespace stinkytofu {
char StinkyIRVerifierPass::ID = 0;

PreservedAnalyses StinkyIRVerifierPass::run(Function& func, PassContext&, AnalysisManager& /*AM*/) {
    std::string error = validateStinkyIR(func, config_);
    if (!error.empty()) {
        if (config_.abortOnError) {
            // Temporarily disable unreachable error due to rocisa
            // STINKY_UNREACHABLE(error.c_str());
        }
        std::cerr << "[StinkyIRVerifier] " << error;
    }
    return PreservedAnalyses::all();
}

// ===========================================================================
// Register width validation (ASM-only; uses HwInstDesc from hardware defs)
// ===========================================================================

static RegType fieldTypeToRegType(FieldType ft) {
    switch (ft) {
        case FieldType::vgpr:
        case FieldType::src_vgpr:
        case FieldType::src_vgpr_or_inline:
            return RegType::V;
        case FieldType::sreg:
        case FieldType::sreg_m0:
        case FieldType::sgpr:
        case FieldType::sdst:
        case FieldType::ssrc:
            return RegType::S;
        default:
            return RegType::UNKNOWN;
    }
}

static bool isScalarRegType(RegType type) {
    switch (type) {
        case RegType::S:
        // FieldType::sreg_m0 means "an sreg or m0", and fieldTypeToRegType folds it
        // to RegType::S, so the actual m0 register has to be accepted here too.
        case RegType::M:
        case RegType::SCC:
        case RegType::VCC:
        case RegType::VCC_LO:
        case RegType::VCC_HI:
        case RegType::EXEC:
        case RegType::EXEC_LO:
        case RegType::EXEC_HI:
            return true;
        default:
            return false;
    }
}

static bool isExpectedTypeMatch(FieldType fieldType, RegType expectedType, RegType actualType) {
    if (expectedType == RegType::UNKNOWN) return true;

    switch (fieldType) {
        case FieldType::sreg:
        case FieldType::sreg_m0:
        case FieldType::sgpr:
        case FieldType::sdst:
        case FieldType::ssrc:
            return isScalarRegType(actualType);
        default:
            return actualType == expectedType;
    }
}

// TODO: We should fix this by adding a new field to the HwInstDesc to indicate if the instruction
// can use less operands.
static bool canUseLessOperand(const StinkyInstruction* inst) {
    if (inst->getUnifiedOpcode() == GFX::tensor_load_to_lds) return true;
    if (inst->getUnifiedOpcode() == GFX::tensor_store_from_lds) return true;
    if (inst->getUnifiedOpcode() == GFX::s_delay_alu) return true;
    if (inst->getUnifiedOpcode() == GFX::s_wait_alu) return true;
    return false;
}

static unsigned matrixFmtWidthInRegs(MatrixFmt fmt) {
    switch (fmt) {
        case MatrixFmt::FP8:
        case MatrixFmt::BF8:
            return 16;
        case MatrixFmt::FP6:
        case MatrixFmt::BF6:
            return 12;
        case MatrixFmt::FP4:
            return 8;
        default:
            return 0;
    }
}

// global_store_b16 / b32 / d16_hi_b16 take a 64-bit vaddr with saddr 'off', or a 32-bit vaddr
// offset from an SGPR-pair saddr (`global_store_b16 v3, v1, s[2:3]`). Their descriptor names the
// 64-bit vaddr; this is the SGPR-base form, whose vaddr is one VGPR.
static bool isSaddrOffsetGlobalStore(const StinkyInstruction* inst) {
    const HwInstDesc* hwDesc = inst->getHwInstDesc();
    if (!hwDesc || !hwDesc->mnemonic) return false;
    const std::string_view mnemonic(hwDesc->mnemonic);
    if (mnemonic != "global_store_b16" && mnemonic != "global_store_b32" &&
        mnemonic != "global_store_d16_hi_b16")
        return false;
    const auto& srcs = inst->getSrcRegs();
    return srcs.size() >= 3 && srcs[2].dataType == StinkyRegister::Type::Register &&
           srcs[2].reg.type == RegType::S;
}

// F8F6F4-family WMMA source operands are packed according to mod.matrix_fmt:
// FP8/BF8 => 512 bits, FP6/BF6 => 384 bits, FP4 => 256 bits.
static unsigned getDynamicWmmaSrcExpectedWidth(const StinkyInstruction* inst, bool isDest,
                                               unsigned operandIndex,
                                               unsigned staticExpectedWidth) {
    const HwInstDesc* hwDesc = inst->getHwInstDesc();
    if (!hwDesc || !hwDesc->mnemonic || isDest) return 0;
    if (operandIndex > 1) return 0;  // only src0/src1 are dynamic
    if (staticExpectedWidth != 16) return 0;
    std::string_view mnemonic(hwDesc->mnemonic);
    if (mnemonic != "v_wmma_f32_16x16x128_f8f6f4" &&
        mnemonic != "v_wmma_scale_f32_16x16x128_f8f6f4" &&
        mnemonic != "v_wmma_scale16_f32_16x16x128_f8f6f4")
        return 0;

    const auto* matrixFmt = inst->getModifier<MatrixFmtModifiers>();
    if (!matrixFmt) return 0;

    MatrixFmt fmt = operandIndex == 0 ? matrixFmt->fmtA : matrixFmt->fmtB;
    return matrixFmtWidthInRegs(fmt);
}

static std::string checkRegisterWidths(const StinkyInstruction* inst,
                                       const AsmVerifierConfig& config) {
    const HwInstDesc* hwDesc = inst->getHwInstDesc();
    if (!hwDesc || !hwDesc->mnemonic) return "";

    if (hwDesc->operandFields.empty()) return "";

    std::stringstream errors;

    // A tensor store takes its two mandatory descriptor groups or all four; canUseLessOperand
    // lets it omit the optional pair only.
    if (inst->getUnifiedOpcode() == GFX::tensor_store_from_lds) {
        const size_t groups = inst->getSrcRegs().size();
        if (groups != 2 && groups != 4)
            errors << "Instruction 'tensor_store_from_lds' expects 2 or 4 descriptor groups, got "
                   << groups << "\n";
    }

    unsigned destIdx = 0;
    unsigned srcIdx = 0;
    for (const auto& field : hwDesc->operandFields) {
        bool isDest = field.isDest;
        unsigned operandIndex = isDest ? destIdx++ : srcIdx++;
        const auto& regs = isDest ? inst->getDestRegs() : inst->getSrcRegs();

        if (field.fieldSizeBits == 0) continue;

        unsigned expectedWidth = field.fieldSizeBits / 32;

        if (operandIndex >= regs.size() && !canUseLessOperand(inst)) {
            errors << "Instruction '" << hwDesc->mnemonic << "' missing operand "
                   << (isDest ? "dest[" : "src[") << operandIndex << "]\n";
            continue;
        }

        if (operandIndex >= regs.size()) {
            break;
        }

        const StinkyRegister& reg = regs[operandIndex];
        // Non-register operands (e.g. the "off" keyword used as MUBUF vaddr,
        // or integer/double literals) carry no register-level constraints.
        if (reg.dataType != StinkyRegister::Type::Register) continue;

        // Width check: only meaningful for operands wider than one DWORD.
        if (expectedWidth > 1) {
            if (unsigned dynamicExpectedWidth =
                    getDynamicWmmaSrcExpectedWidth(inst, isDest, operandIndex, expectedWidth)) {
                expectedWidth = dynamicExpectedWidth;
            }
            if (isSaddrOffsetGlobalStore(inst) && !isDest &&
                field.encodeField == EncodeField::vaddr)
                expectedWidth = 1;

            // M64 operands are 64-bit lane masks that may be truncated to
            // 32 bits in wave32 mode, so width 1 is valid when expected is 2.
            bool m64Truncated = field.isM64 && expectedWidth == 2 && reg.reg.num == 1;

            if (reg.reg.num != expectedWidth && !m64Truncated) {
                errors << "Instruction '";
                inst->dump(errors);
                errors << "' operand " << (isDest ? "dest[" : "src[") << operandIndex << "] "
                       << "has register width " << reg.reg.num << ", expected " << expectedWidth
                       << "\n";
            }
        }

        // Type check: applies to all fields — a 32-bit VGPR field must still
        // receive a VGPR, not a SGPR (and vice versa).
        RegType expectedType = fieldTypeToRegType(field.fieldType);
        if (!isExpectedTypeMatch(field.fieldType, expectedType, reg.reg.type)) {
            // Check promoted encoding: e.g. VOP2 src1 is vgpr-only, but VOP3
            // promotion widens it to src (accepts SGPR).  The assembler will
            // promote automatically, so accept the promoted field type too.
            unsigned fieldIdx = static_cast<unsigned>(&field - hwDesc->operandFields.data());
            bool promotedOk = false;
            if (fieldIdx < hwDesc->promotedFields.size()) {
                auto promotedFT = hwDesc->promotedFields[fieldIdx].fieldType;
                auto promotedET = fieldTypeToRegType(promotedFT);
                promotedOk = isExpectedTypeMatch(promotedFT, promotedET, reg.reg.type);
            }
            if (!promotedOk) {
                errors << "Instruction '";
                inst->dump(errors);
                errors << "' operand " << (isDest ? "dest[" : "src[") << operandIndex << "] "
                       << "has register type '" << regTypeToString(reg.reg.type) << "', expected '"
                       << regTypeToString(expectedType) << "'\n";
            }
        }
    }

    return errors.str();
}

// ===========================================================================
// Read-write operand validation
// ===========================================================================

static std::string checkReadWriteOperands(const StinkyInstruction* inst) {
    const HwInstDesc* hwDesc = inst->getHwInstDesc();
    if (!hwDesc || !hwDesc->mnemonic) return "";

    if (hwDesc->operandFields.empty()) return "";

    const auto& destRegs = inst->getDestRegs();
    const auto& srcRegs = inst->getSrcRegs();

    std::stringstream errors;
    unsigned destIdx = 0, srcIdx = 0;

    for (const auto& field : hwDesc->operandFields) {
        // A destination is read-write when the opcode always reads it, and also
        // when this instance's write keeps part of the register.
        const bool isReadWrite =
            field.isDest ? readsDestination(*inst, destIdx) : field.isReadWrite;
        if (!isReadWrite) {
            if (field.isDest)
                destIdx++;
            else
                srcIdx++;
            continue;
        }

        const StinkyRegister* reg = nullptr;
        if (field.isDest && destIdx < destRegs.size()) {
            reg = &destRegs[destIdx];
            destIdx++;
        } else if (srcIdx < srcRegs.size()) {
            reg = &srcRegs[srcIdx];
            srcIdx++;
        }

        if (!reg || reg->dataType != StinkyRegister::Type::Register) continue;

        bool inDest = std::find(destRegs.begin(), destRegs.end(), *reg) != destRegs.end();
        bool inSrc = std::find(srcRegs.begin(), srcRegs.end(), *reg) != srcRegs.end();

        if (!inDest || !inSrc) {
            errors << "Instruction '" << hwDesc->mnemonic << "' has read-write field '"
                   << static_cast<int>(field.encodeField) << "' with register that is missing "
                   << "from " << (!inDest ? "destRegs" : "srcRegs") << "\n";
        }
    }

    return errors.str();
}

// ===========================================================================
// StinkyTofu Assembly IR validation (ASM pipeline only)
// ===========================================================================

std::string validateStinkyIR(Function& func, const AsmVerifierConfig& config) {
    if (config.verbose) {
        std::cout << "[StinkyIRVerifier] Verifying StinkyTofu Assembly IR...\n";
    }

    if (func.empty()) return "Function is empty (no basic blocks)";

    if (!func.getEntryBlock()) return "Function has no entry basic block";

    size_t logicalCount = 0;
    size_t stinkyCount = 0;
    size_t totalBlocks = 0;
    size_t invalidHwDesc = 0;
    std::stringstream widthErrors;
    std::stringstream rwErrors;

    for (BasicBlock& bb : func) {
        totalBlocks++;

        for (IRBase& ir : bb) {
            if (ir.getType() == IRBase::IRType::LogicalIR) {
                logicalCount++;
            } else if (ir.getType() == IRBase::IRType::StinkyTofu) {
                stinkyCount++;

                auto* stinkyInst = static_cast<StinkyInstruction*>(&ir);
                const HwInstDesc* hwDesc = stinkyInst->getHwInstDesc();
                if (!hwDesc || !hwDesc->mnemonic || hwDesc->mnemonic[0] == '\0') {
                    invalidHwDesc++;
                } else {
                    if (config.checkRegisterWidths) {
                        std::string widthError = checkRegisterWidths(stinkyInst, config);
                        if (!widthError.empty()) widthErrors << widthError;
                    }
                    if (config.checkReadWriteOperands) {
                        std::string rwError = checkReadWriteOperands(stinkyInst);
                        if (!rwError.empty()) rwErrors << rwError;
                    }
                }
            }
        }
    }

    if (logicalCount > 0) {
        std::stringstream ss;
        ss << "StinkyTofu Assembly IR contains " << logicalCount << " Logical instructions. "
           << "This suggests IR is not fully lowered or mixed.";
        return ss.str();
    }

    if (stinkyCount == 0) return "Function contains no StinkyTofu instructions (empty IR)";

    if (invalidHwDesc > 0) {
        std::stringstream ss;
        ss << "Found " << invalidHwDesc << " StinkyTofu instruction(s) with invalid or missing "
           << "hardware instruction descriptors";
        return ss.str();
    }

    std::string widthErrorStr = widthErrors.str();
    if (!widthErrorStr.empty()) {
        std::stringstream ss;
        ss << "Register width validation failed:\n" << widthErrorStr;
        return ss.str();
    }

    std::string rwErrorStr = rwErrors.str();
    if (!rwErrorStr.empty()) {
        std::stringstream ss;
        ss << "Read-write operand validation failed:\n" << rwErrorStr;
        return ss.str();
    }

    if (config.verbose) {
        std::cout << "[StinkyIRVerifier] OK: " << totalBlocks << " blocks, " << stinkyCount
                  << " stinky instructions\n";
    }

    return "";
}
}  // namespace stinkytofu
