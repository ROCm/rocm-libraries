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
#pragma once
#include "enum.hpp"
#include "instruction/instruction.hpp"

#include <stdexcept>

// Single source of truth for the MFMA/WMMA encoding verdicts (scaled / neg_lo width /
// matrix_*_fmt emit gate). Shared with the gfx1250 logical-IR lowering
// (stinkytofu ToStinkyAsmPass); rocisa links stinkytofu so it can include this header.
#include "stinkytofu/hardware/MFMAEncoding.hpp"

namespace rocisa
{
    using ParamVariant = std::variant<std::shared_ptr<rocisa::Container>, int, std::string>;

    DataType instTypeToDataType(InstType instType);

    bool is8bitFloat(DataType value);

    template <bool isSparse>
    auto getMFMAIssueLatency(DataType dataType, int matrixInstM, int matrixInstB)
    {
        auto        numBytes       = dataTypeToBytes(dataType);
        int         mi_divisor     = 2;
        int         miIssueLatency = 2;
        const auto& archCaps       = rocIsa::getInstance().getArchCaps();
        if(capOrDefault(archCaps, "MFMASmallTypeFastIssue") && matrixInstB == 1)
        {
            if(dataType == DataType::Half || dataType == DataType::BFloat16
               || dataType == DataType::Int8 || is8bitFloat(dataType) || numBytes < 1)
            {
                mi_divisor     = 4;
                miIssueLatency = 1;
            }
        }

        // need some way to distinguish between sparse and non-sparse
        // for F32Xdl we can use InstType::XFloat32
        if(isSparse || dataType == DataType::XFloat32)
        {
            mi_divisor = 4;
        }

        // special checking : F8 MFMA takes 2x more cycles and computes 4xK in gfx950
        if(capOrDefault(archCaps, "MFMAF8HalfDivisor") && is8bitFloat(dataType))
        {
            mi_divisor = 2;
        }
        return std::make_pair(matrixInstM / mi_divisor, miIssueLatency);
    }

    struct MFMAInstruction : public Instruction
    {
        InstType                           accType;
        std::vector<int>                   variant;
        bool                               mfma1k;
        std::shared_ptr<RegisterContainer> acc;
        std::shared_ptr<RegisterContainer> a;
        std::shared_ptr<RegisterContainer> b;
        std::optional<InstructionInput>    acc2;
        int                                acc2_imm=0;
        bool                               neg;
        bool                               reuseA = false;
        bool                               reuseB = false;
        // Negate only the accumulator input (dst = a*b - acc2), printed as neg_lo:[0,0,1]. The
        // kernel writer sets this on the WMMA forms of complex kernels that split interleaved
        // operands (v_wmma_f32_16x16x32_f16 / _bf16 and v_wmma_f32_16x16x4_f32). It is
        // accepted only on a WMMA with an f16, bf16 or f32 accumulator and never together with
        // neg; see checkNegate().
        bool                               negAcc = false;

        MFMAInstruction(InstType                                  instType,
                        InstType                                  accType,
                        const std::vector<int>&                   variant,
                        bool                                      mfma1k,
                        const std::shared_ptr<RegisterContainer>& acc,
                        const std::shared_ptr<RegisterContainer>& a,
                        const std::shared_ptr<RegisterContainer>& b,
                        const std::optional<InstructionInput>&    acc2    = std::nullopt,
                        bool                                      neg     = false,
                        const std::string&                        comment = "",
                        bool                                      reuseA  = false,
                        bool                                      reuseB  = false)
            : Instruction(instType, comment)
            , accType(accType)
            , variant(variant)
            , mfma1k(mfma1k)
            , acc(acc)
            , a(a)
            , b(b)
            , acc2(acc2.has_value() ? acc2.value() : InstructionInput(acc))
            , acc2_imm(0)
            , neg(neg)
            , reuseA(reuseA)
            , reuseB(reuseB)
        {
        }

        MFMAInstruction(InstType                                  instType,
                        InstType                                  accType,
                        const std::vector<int>&                   variant,
                        bool                                      mfma1k,
                        const std::shared_ptr<RegisterContainer>& acc,
                        const std::shared_ptr<RegisterContainer>& a,
                        const std::shared_ptr<RegisterContainer>& b,
                        int                                       acc2_imm,
                        bool                                      neg     = false,
                        const std::string&                        comment = "",
                        bool                                      reuseA  = false,
                        bool                                      reuseB  = false)
            : Instruction(instType, comment)
            , accType(accType)
            , variant(variant)
            , mfma1k(mfma1k)
            , acc(acc)
            , a(a)
            , b(b)
            , acc2(std::nullopt)
            , acc2_imm(acc2_imm)
            , neg(neg)
            , reuseA(reuseA)
            , reuseB(reuseB)
        {
        }

        MFMAInstruction(const MFMAInstruction& other)
            : Instruction(other.instType, other.comment)
            , accType(other.accType)
            , variant(other.variant)
            , mfma1k(other.mfma1k)
            , acc(other.acc ? other.acc->clone2() : nullptr)
            , a(other.a ? other.a->clone2() : nullptr)
            , b(other.b ? other.b->clone2() : nullptr)
            , acc2(other.acc2.has_value() ? copyInstructionInput(other.acc2.value()) : std::optional<InstructionInput>(std::nullopt))
            , neg(other.neg)
            , reuseA(other.reuseA)
            , reuseB(other.reuseB)
            , negAcc(other.negAcc)
        {
            acc2_imm = other.acc2_imm;
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<MFMAInstruction>(*this);
        }

        // Scheduler seam: MFMA family (countMFMA / getMFMAs).
        SchedCategory schedCategory() const override
        {
            return SchedCategory::MFMA;
        }

        // Workaround for gfx1250 V0/strict silicon: low-precision WMMA must use the
        // _scale instruction with scale=0 to avoid a Base layer issue where
        // VOP3PX2/VOP3PX3 instructions may not execute atomically. This is NOT needed
        // on the base gfx1250 build, so it is gated on a per-build toggle set only for
        // gfx1250-strict (see rocIsa::setForceScaledWMMA, driven from
        // StinkyTofuArchName in KernelWriter) rather than on the shared ISA (12,5,0),
        // which cannot tell the steppings apart.
        bool forceScaledWMMA() const
        {
            std::string instTypeStr = typeConvert(instType);
            // Affected instructions: v_wmma_f32_16x16x128_f8f6f4, v_wmma_f32_32x16x128_f4
            bool isLowPrecision = (instTypeStr == "f8f6f4") || (instTypeStr == "f4");
            // Single source for the scaled verdict (stinkytofu mfma_encoding), shared with
            // the gfx1250 logical-IR lowering (ToStinkyAsmPass::mfmaScaled).
            return stinkytofu::mfma_encoding::forceScaled(
                capOrDefault(getAsmCaps(), "HasMFMA"), rocIsa::getInstance().getForceScaledWMMA(),
                isLowPrecision);
        }

        // gfx1250 K=128 FP8/BF8 uses the dedicated v_wmma_*_16x16x128_{fp8,bf8}_{fp8,bf8}
        // opcodes instead of f8f6f4. They are absent on V0 (gfx1250-strict), so the
        // strict build (forceScaledWMMA toggle) keeps the scaled f8f6f4 form.
        bool useNativeFp8WMMA() const
        {
            return stinkytofu::mfma_encoding::useNativeFp8(capOrDefault(getAsmCaps(), "HasWMMA_V3"),
                                                           variant[2],
                                                           rocIsa::getInstance().getForceScaledWMMA());
        }

        std::string typeConvert(InstType iType) const
        {
            size_t f8f6f4_k = capOrDefault(getAsmCaps(), "HasWMMA_V3") ? 128 : 64;
            size_t f4_t     = capOrDefault(getAsmCaps(), "HasWMMA_V3") ? 32 : 0;
            bool   useF8f6f4 = (variant[2] >= f8f6f4_k) && !useNativeFp8WMMA();

            switch(iType)
            {
            case InstType::INST_F16:
                return "f16";
            case InstType::INST_F32:
                return "f32";
            case InstType::INST_F64:
                return "f64";
            case InstType::INST_BF16:
                return "bf16";
            case InstType::INST_I8:
                return "i8";
            case InstType::INST_U8:
                return "iu8";
            case InstType::INST_I32:
                return "i32";
            case InstType::INST_XF32:
                return "xf32";
            case InstType::INST_F8:
                return useF8f6f4 ? "f8f6f4" : "fp8_fp8";
            case InstType::INST_BF8:
                return useF8f6f4 ? "f8f6f4" : "bf8_bf8";
            case InstType::INST_F8_BF8:
                return useF8f6f4 ? "f8f6f4" : "fp8_bf8";
            case InstType::INST_BF8_F8:
                return useF8f6f4 ? "f8f6f4" : "bf8_fp8";
            case InstType::INST_F6:
            case InstType::INST_BF6:
            case InstType::INST_F6_B6:
            case InstType::INST_B6_F6:
                return "f8f6f4";
            case InstType::INST_F4:
                return ((variant[0] < f4_t) && (variant[1] < f4_t)) ? "f8f6f4" : "f4";
            case InstType::INST_F8_F4:
            case InstType::INST_F4_F8:
            case InstType::INST_F6_F4:
            case InstType::INST_F4_F6:
            case InstType::INST_F8_F6:
            case InstType::INST_F6_F8:
            case InstType::INST_F8_B6:
            case InstType::INST_B6_F8:
            case InstType::INST_B8_F4:
            case InstType::INST_F4_B8:
            case InstType::INST_B6_F4:
            case InstType::INST_F4_B6:
            case InstType::INST_B8_F6:
            case InstType::INST_F6_B8:
            case InstType::INST_B8_B6:
            case InstType::INST_B6_B8:
                return "f8f6f4";
            default:
                std::string msg("Type not found");
                msg += std::to_string(int(iType));
                throw std::runtime_error(msg);
            }
        }

        std::vector<InstructionInput> getParams() const override
        {
            std::string negStr = negModifier();
            return {acc, a, b, acc2.has_value() ? acc2.value() : InstructionInput(acc2_imm), negStr};
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {acc};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            if(forceScaledWMMA())
            {
                // Keep operand model consistent with emitted assembly:
                // v_wmma_scale_* requires two explicit scale operands.
                return {a, b, acc2.has_value() ? acc2.value() : InstructionInput(acc2_imm), 0, 0};
            }
            return {a, b, acc2.has_value() ? acc2.value() : InstructionInput(acc2_imm)};
        }

        std::string preStr() const override
        {
            std::string variantStr = std::to_string(variant[0]) + "x" + std::to_string(variant[1])
                                     + "x" + std::to_string(variant[2]);
            if(capOrDefault(getAsmCaps(), "HasMFMA_explictB") && !mfma1k)
            {
                int const   blocks = variant.size() > 3 ? variant[3] : 1;
                std::string strB   = blocks > 1 ? std::to_string(blocks) + "b_" : "";
                return "v_mfma_" + typeConvert(accType) + "_" + variantStr + "_" + strB
                       + typeConvert(instType);
            }
            else
            {
                bool        is_mfma         = capOrDefault(getAsmCaps(), "HasMFMA");
                std::string instructionName = is_mfma ? "mfma" : "wmma";
                std::string instructionStep = is_mfma ? "" : "_";
                std::string mfma_1k         = mfma1k ? "_1k" : "";
                if(forceScaledWMMA())
                {
                    return "v_wmma_scale_" + typeConvert(accType) + "_" + variantStr
                           + instructionStep + typeConvert(instType);
                }
                return "v_" + instructionName + "_" + typeConvert(accType) + "_" + variantStr
                       + instructionStep + typeConvert(instType) + mfma_1k;
            }
        }

        std::string getArgStr() const
        {
            std::string negStr          = negModifier();
            std::string inputPermuteStr = "";
            std::string scaleStr        = "";
            // Only f8f6f4 opcodes use CBSZ/BLGP to select operand formats.
            if(capOrDefault(getAsmCaps(), "HasMFMA_f8f6f4") && typeConvert(instType) == "f8f6f4")
            {
                switch(instType)
                {
                case InstType::INST_F8:
                    inputPermuteStr = " cbsz:0 blgp:0";
                    break;
                case InstType::INST_BF8:
                    inputPermuteStr = " cbsz:1 blgp:1";
                    break;
                case InstType::INST_F8_BF8:
                    inputPermuteStr = " cbsz:0 blgp:1";
                    break;
                case InstType::INST_BF8_F8:
                    inputPermuteStr = " cbsz:1 blgp:0";
                    break;
                case InstType::INST_F6:
                    inputPermuteStr = " cbsz:2 blgp:2";
                    break;
                case InstType::INST_BF6:
                    inputPermuteStr = " cbsz:3 blgp:3";
                    break;
                case InstType::INST_F4:
                    inputPermuteStr = " cbsz:4 blgp:4";
                    break;
                case InstType::INST_F8_F6:
                    inputPermuteStr = " cbsz:0 blgp:2";
                    break;
                case InstType::INST_F6_F8:
                    inputPermuteStr = " cbsz:2 blgp:0";
                    break;
                case InstType::INST_F8_F4:
                    inputPermuteStr = " cbsz:0 blgp:4";
                    break;
                case InstType::INST_F4_F8:
                    inputPermuteStr = " cbsz:4 blgp:0";
                    break;
                case InstType::INST_F6_B6:
                    inputPermuteStr = " cbsz:2 blgp:3";
                    break;
                case InstType::INST_B6_F6:
                    inputPermuteStr = " cbsz:3 blgp:2";
                    break;
                case InstType::INST_F6_F4:
                    inputPermuteStr = " cbsz:2 blgp:4";
                    break;
                case InstType::INST_F4_F6:
                    inputPermuteStr = " cbsz:4 blgp:2";
                    break;
                case InstType::INST_B6_F4:
                    inputPermuteStr = " cbsz:3 blgp:4";
                    break;
                case InstType::INST_F4_B6:
                    inputPermuteStr = " cbsz:4 blgp:3";
                    break;
                default:
                    break;
                }
            }
            else if(capOrDefault(getAsmCaps(), "HasWMMA_f8f6f4"))
            {
                // matrix_*_fmt emit gate: single source (stinkytofu mfma_encoding). The
                // per-operand format strings in the switch below stay as the rocisa data map;
                // only the gate condition is shared with ToStinkyAsmPass::emitMatrixFmt.
                // fp8Fmt covers the fp8/bf8 pairs, wide (== variant[2] > 64) the f6/bf6 pairs
                // and every mixed pair, f4mod the pure-f4 case.
                namespace me       = stinkytofu::mfma_encoding;
                const bool hasV3   = capOrDefault(getAsmCaps(), "HasWMMA_V3");
                const bool fscaled = rocIsa::getInstance().getForceScaledWMMA();
                const bool fp8Fmt  = me::emitMatrixFmt(me::MFMAFmt::FP8, me::MFMAFmt::FP8, variant[0],
                                                       variant[1], variant[2], true, hasV3, fscaled);
                const bool wide    = me::emitMatrixFmt(me::MFMAFmt::FP6, me::MFMAFmt::FP6, variant[0],
                                                       variant[1], variant[2], true, hasV3, fscaled);
                switch(instType)
                {
                case InstType::INST_F8:
                    inputPermuteStr
                        = fp8Fmt ? " matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_FP8" : "";
                    break;
                case InstType::INST_BF8:
                    inputPermuteStr
                        = fp8Fmt ? " matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_BF8" : "";
                    break;
                case InstType::INST_F8_BF8:
                    inputPermuteStr
                        = fp8Fmt ? " matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_BF8" : "";
                    break;
                case InstType::INST_BF8_F8:
                    inputPermuteStr
                        = fp8Fmt ? " matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_FP8" : "";
                    break;
                case InstType::INST_F6:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_FP6 matrix_b_fmt:MATRIX_FMT_FP6"
                              : "";
                    break;
                case InstType::INST_BF6:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_BF6 matrix_b_fmt:MATRIX_FMT_BF6"
                              : "";
                    break;
                case InstType::INST_F6_B6:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_FP6 matrix_b_fmt:MATRIX_FMT_BF6"
                              : "";
                    break;
                case InstType::INST_B6_F6:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_BF6 matrix_b_fmt:MATRIX_FMT_FP6"
                              : "";
                    break;
                case InstType::INST_F4:
                {
                    const bool f4mod = me::emitMatrixFmt(me::MFMAFmt::FP4, me::MFMAFmt::FP4, variant[0],
                                                         variant[1], variant[2], true, hasV3, fscaled);
                    inputPermuteStr
                        = f4mod ? " matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP4"
                                : "";
                    break;
                }
                case InstType::INST_F8_F4:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_FP4"
                              : "";
                    break;
                case InstType::INST_F4_F8:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP8"
                              : "";
                    break;
                case InstType::INST_F6_F4:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_FP6 matrix_b_fmt:MATRIX_FMT_FP4"
                              : "";
                    break;
                case InstType::INST_F4_F6:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP6"
                              : "";
                    break;
                case InstType::INST_F8_F6:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_FP6"
                              : "";
                    break;
                case InstType::INST_F6_F8:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_FP6 matrix_b_fmt:MATRIX_FMT_FP8"
                              : "";
                    break;
                case InstType::INST_F8_B6:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_BF6"
                              : "";
                    break;
                case InstType::INST_B6_F8:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_BF6 matrix_b_fmt:MATRIX_FMT_FP8"
                              : "";
                    break;
                case InstType::INST_B8_F4:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_FP4"
                              : "";
                    break;
                case InstType::INST_F4_B8:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_BF8"
                              : "";
                    break;
                case InstType::INST_B6_F4:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_BF6 matrix_b_fmt:MATRIX_FMT_FP4"
                              : "";
                    break;
                case InstType::INST_F4_B6:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_BF6"
                              : "";
                    break;
                case InstType::INST_B8_F6:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_FP6"
                              : "";
                    break;
                case InstType::INST_F6_B8:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_FP6 matrix_b_fmt:MATRIX_FMT_BF8"
                              : "";
                    break;
                case InstType::INST_B8_B6:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_BF6"
                              : "";
                    break;
                case InstType::INST_B6_B8:
                    inputPermuteStr
                        = wide
                              ? " matrix_a_fmt:MATRIX_FMT_BF6 matrix_b_fmt:MATRIX_FMT_BF8"
                              : "";
                    break;
                default:
                    break;
                }
                if(forceScaledWMMA())
                {
                    scaleStr = ", 0, 0";
                }
            }
            // Matrix-reuse hints: cache the A/B source from the previous identical WMMA.
            std::string reuseStr = "";
            if(reuseA)
                reuseStr += " matrix_a_reuse";
            if(reuseB)
                reuseStr += " matrix_b_reuse";
            return acc->toString() + ", " + a->toString() + ", " + b->toString() + ", "
                   + (!acc2.has_value() ? std::to_string(acc2_imm) : InstructionInputToString(acc2.value()))
                   + scaleStr + (negAcc ? std::string() : negStr) + inputPermuteStr
                   + reuseStr
                   // The assembler accepts neg_lo only after the matrix reuse hints. The accumulator
                   // negate is printed there; the operand negate keeps its position ahead of the hints.
                   + (negAcc ? negStr : std::string());
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            kStr = formatWithComment(kStr);
            setMsb(kStr, {a, b, acc2.has_value() ? acc2.value() : InstructionInput(acc2_imm)}, acc);
            return kStr;
        }

        int getIssueLatency() const override
        {
            auto dataType = instTypeToDataType(instType);
            auto [issueLatency, miLatency]
                = getMFMAIssueLatency<false>(dataType, variant[0], variant.size() > 3 ? variant[3] : 1);
            return issueLatency;
        }

        // Throw on a negAcc request that is not printed. negAcc prints neg_lo:[0,0,1], which the
        // gfx1250 / gfx1251 assembler accepts on the WMMA forms with an f16, bf16 or f32
        // accumulator; on those forms it rejects the operand bits, so negAcc and neg are not
        // combined. MFMA targets (HasMFMA) and other accumulator types are refused. On gfx1250 /
        // gfx1251 StinkyTofu's ToStinkyAsmPass applies the same rule (mfmaNegAccError); it also
        // refuses every target older than gfx12, which this check does not.
        void checkNegate() const
        {
            if(!negAcc)
                return;
            if(neg)
                throw std::runtime_error("MFMA: negAcc cannot be combined with neg");
            const bool floatAcc = accType == InstType::INST_F16 || accType == InstType::INST_BF16
                                  || accType == InstType::INST_F32;
            if(capOrDefault(getAsmCaps(), "HasMFMA") || !floatAcc)
                throw std::runtime_error(
                    "MFMA: negAcc needs a WMMA with an f16, bf16 or f32 accumulator");
        }

    private:
        // Text of the neg_lo modifier, or empty. Throws on a negAcc request checkNegate() refuses.
        std::string negModifier() const
        {
            checkNegate();
            if(negAcc)
                return " neg_lo:[0,0,1]";
            if(!neg)
                return "";
            // Single source for the neg_lo width (stinkytofu mfma_encoding::negSrcs), shared
            // with the gfx1250 logical-IR lowering (ToStinkyAsmPass) so the two cannot drift.
            return stinkytofu::mfma_encoding::negSrcs(capOrDefault(getAsmCaps(), "HasWMMA_V1")) == 3
                       ? " neg_lo:[1,1,1]"
                       : " neg_lo:[1,1]";
        }
    };

    struct MXMFMAInstruction : public Instruction
    {
        InstType                           accType;
        InstType                           mxScaleAType;
        InstType                           mxScaleBType;
        std::vector<int>                   variant;
        std::shared_ptr<RegisterContainer> acc;
        std::shared_ptr<RegisterContainer> a;
        std::shared_ptr<RegisterContainer> b;
        std::shared_ptr<RegisterContainer> acc2;
        int                                acc2_imm=0;
        std::shared_ptr<RegisterContainer> mxsa;
        std::shared_ptr<RegisterContainer> mxsb;
        std::optional<VOP3PModifiers>      vop3;
        int                                block;
        // gfx1250 WMMA matrix-reuse hints (see MFMAInstruction).
        bool                               reuseA = false;
        bool                               reuseB = false;
        // Negate only the accumulator input (see MFMAInstruction::negAcc).
        bool                               negAcc = false;
        // gfx1250 MX scale-select (matrix_a_scale:N / matrix_b_scale:N). Selects which MX
        // scale slot the WMMA reads: 0 = default (lower half-wave), 1 = partner (upper
        // half-wave). Used by the MXS TileSpan optimization to read the partner block's
        // scale directly from a single wave-split ds_load. 0 is emitted implicitly (no
        // modifier).
        int                                mxScaleASel = 0;
        int                                mxScaleBSel = 0;

        MXMFMAInstruction(InstType                                  instType,
                          InstType                                  accType,
                          const std::vector<int>&                   variant,
                          const std::shared_ptr<RegisterContainer>& acc,
                          const std::shared_ptr<RegisterContainer>& a,
                          const std::shared_ptr<RegisterContainer>& b,
                          const std::shared_ptr<RegisterContainer>& acc2         = nullptr,
                          const std::shared_ptr<RegisterContainer>& mxsa         = nullptr,
                          const std::shared_ptr<RegisterContainer>& mxsb         = nullptr,
                          const std::optional<VOP3PModifiers>&      vop3         = std::nullopt,
                          InstType                                  mxScaleAType = InstType::INST_F32,
                          InstType                                  mxScaleBType = InstType::INST_F32,
                          int                                       block        = 0,
                          const std::string&                        comment      = "",
                          bool                                      reuseA       = false,
                          bool                                      reuseB       = false,
                          int                                       mxScaleASel  = 0,
                          int                                       mxScaleBSel  = 0)
            : Instruction(instType, comment)
            , accType(accType)
            , mxScaleAType(mxScaleAType)
            , mxScaleBType(mxScaleBType)
            , variant(variant)
            , acc(acc)
            , a(a)
            , b(b)
            , acc2(acc2 ? acc2 : acc)
            , acc2_imm(0)
            , mxsa(mxsa)
            , mxsb(mxsb)
            , vop3(vop3)
            , block(block)
            , reuseA(reuseA)
            , reuseB(reuseB)
            , mxScaleASel(mxScaleASel)
            , mxScaleBSel(mxScaleBSel)
        {
        }

        MXMFMAInstruction(InstType                                  instType,
                          InstType                                  accType,
                          const std::vector<int>&                   variant,
                          const std::shared_ptr<RegisterContainer>& acc,
                          const std::shared_ptr<RegisterContainer>& a,
                          const std::shared_ptr<RegisterContainer>& b,
                          int                                       acc2_imm = 0,
                          const std::shared_ptr<RegisterContainer>& mxsa         = nullptr,
                          const std::shared_ptr<RegisterContainer>& mxsb         = nullptr,
                          const std::optional<VOP3PModifiers>&      vop3         = std::nullopt,
                          InstType                                  mxScaleAType = InstType::INST_F32,
                          InstType                                  mxScaleBType = InstType::INST_F32,
                          int                                       block        = 0,
                          const std::string&                        comment      = "",
                          bool                                      reuseA       = false,
                          bool                                      reuseB       = false,
                          int                                       mxScaleASel  = 0,
                          int                                       mxScaleBSel  = 0)
            : Instruction(instType, comment)
            , accType(accType)
            , mxScaleAType(mxScaleAType)
            , mxScaleBType(mxScaleBType)
            , variant(variant)
            , acc(acc)
            , a(a)
            , b(b)
            , acc2(nullptr)
            , acc2_imm(acc2_imm)
            , mxsa(mxsa)
            , mxsb(mxsb)
            , vop3(vop3)
            , block(block)
            , reuseA(reuseA)
            , reuseB(reuseB)
            , mxScaleASel(mxScaleASel)
            , mxScaleBSel(mxScaleBSel)
        {
        }

        MXMFMAInstruction(const MXMFMAInstruction& other)
            : Instruction(other.instType, other.comment)
            , accType(other.accType)
            , mxScaleAType(other.mxScaleAType)
            , mxScaleBType(other.mxScaleBType)
            , variant(other.variant)
            , acc(other.acc ? other.acc->clone2() : nullptr)
            , a(other.a ? other.a->clone2() : nullptr)
            , b(other.b ? other.b->clone2() : nullptr)
            , acc2(other.acc2 ? other.acc2->clone2() : nullptr)
            , mxsa(other.mxsa ? other.mxsa->clone2() : nullptr)
            , mxsb(other.mxsb ? other.mxsb->clone2() : nullptr)
            , vop3(other.vop3)
            , block(other.block)
            , reuseA(other.reuseA)
            , reuseB(other.reuseB)
            , negAcc(other.negAcc)
            , mxScaleASel(other.mxScaleASel)
            , mxScaleBSel(other.mxScaleBSel)
        {
            acc2_imm = other.acc2_imm;
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<MXMFMAInstruction>(*this);
        }

        // Scheduler seam: MFMA family (countMFMA / getMFMAs).
        SchedCategory schedCategory() const override
        {
            return SchedCategory::MFMA;
        }

        std::string typeConvert() const
        {
            constexpr size_t f4_t = 32;
            return ((variant[0] >= f4_t) || (variant[1] >= f4_t)) && instType == InstType::INST_F4
                       ? "f4"
                       : "f8f6f4";
        }

        std::vector<InstructionInput> getParams() const override
        {
            if(capOrDefault(getAsmCaps(), "HasMFMA"))
                return {acc, a, b, acc2, mxsa, mxsb};
            return {acc, a, b, acc2, mxsa, mxsb, block};
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {acc};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            // ignore block parameter since it's not an operand in mxmfma instruction.
            return {a, b, (acc2 ? InstructionInput(acc2) : InstructionInput(acc2_imm)), mxsa, mxsb};
        }

        std::string preStr() const override
        {
            std::string variantStr = std::to_string(variant[0]) + "x" + std::to_string(variant[1])
                                     + "x" + std::to_string(variant[2]);
            if(capOrDefault(getAsmCaps(), "HasMFMA"))
            {
                return "v_mfma_scale_f32_" + variantStr + "_f8f6f4";
            }
            else
            {
                std::string blkStr = (block == 16) ? "16" : "";
                return "v_wmma_scale" + blkStr + "_f32_" + variantStr + "_" + typeConvert();
            }
        }

        std::string mfmaInputPermuteStr() const
        {
            if(capOrDefault(getAsmCaps(), "HasMFMA_f8f6f4") && variant[2] > 32)
            {
                switch(instType)
                {
                case InstType::INST_F8:
                    return " cbsz:0 blgp:0";
                case InstType::INST_BF8:
                    return " cbsz:1 blgp:1";
                case InstType::INST_F8_BF8:
                    return " cbsz:0 blgp:1";
                case InstType::INST_BF8_F8:
                    return " cbsz:1 blgp:0";
                case InstType::INST_F6:
                    return " cbsz:2 blgp:2";
                case InstType::INST_BF6:
                    return " cbsz:3 blgp:3";
                case InstType::INST_F4:
                    return " cbsz:4 blgp:4";
                case InstType::INST_F8_F6:
                    return " cbsz:0 blgp:2";
                case InstType::INST_F6_F8:
                    return " cbsz:2 blgp:0";
                case InstType::INST_F8_F4:
                    return " cbsz:0 blgp:4";
                case InstType::INST_F4_F8:
                    return " cbsz:4 blgp:0";
                case InstType::INST_F6_B6:
                    return " cbsz:2 blgp:3";
                case InstType::INST_B6_F6:
                    return " cbsz:3 blgp:2";
                case InstType::INST_F6_F4:
                    return " cbsz:2 blgp:4";
                case InstType::INST_F4_F6:
                    return " cbsz:4 blgp:2";
                case InstType::INST_B6_F4:
                    return " cbsz:3 blgp:4";
                case InstType::INST_F4_B6:
                    return " cbsz:4 blgp:3";
                case InstType::INST_B8_F4:
                    return " cbsz:1 blgp:4";
                case InstType::INST_F4_B8:
                    return " cbsz:4 blgp:1";
                default:
                    break;
                }
            }
            return "";
        }

        std::string wmmaInputPermuteStr() const
        {
            // matrix_*_fmt emit gate: single source (stinkytofu mfma_encoding), shared with
            // the gfx1250 logical-IR lowering (ToStinkyAsmPass::emitMxMatrixFmt). The per-
            // operand format strings in the switch below stay as the rocisa data map; only
            // the gate condition is shared. wide (== variant[2] > 64) covers every non-f4
            // pair, f4mod the pure-f4 case. No caps term (f4_t is a hard constexpr 32).
            namespace me     = stinkytofu::mfma_encoding;
            const bool wide  = me::emitMxMatrixFmt(me::MFMAFmt::FP6, me::MFMAFmt::FP6, variant[0],
                                                   variant[1], variant[2]);
            const bool f4mod = me::emitMxMatrixFmt(me::MFMAFmt::FP4, me::MFMAFmt::FP4, variant[0],
                                                   variant[1], variant[2]);
            std::string inputPermuteStr = "";
            switch(instType)
            {
            case InstType::INST_F8:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_FP8"
                                      : "";
                break;
            case InstType::INST_BF8:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_BF8"
                                      : "";
                break;
            case InstType::INST_F8_BF8:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_BF8"
                                      : "";
                break;
            case InstType::INST_BF8_F8:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_FP8"
                                      : "";
                break;
            case InstType::INST_F6:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP6 matrix_b_fmt:MATRIX_FMT_FP6"
                                      : "";
                break;
            case InstType::INST_BF6:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_BF6 matrix_b_fmt:MATRIX_FMT_BF6"
                                      : "";
                break;
            case InstType::INST_F6_B6:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP6 matrix_b_fmt:MATRIX_FMT_BF6"
                                      : "";
                break;
            case InstType::INST_B6_F6:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_BF6 matrix_b_fmt:MATRIX_FMT_FP6"
                                      : "";
                break;
            case InstType::INST_F4:
            {
                inputPermuteStr
                    = f4mod ? " matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP4" : "";
                break;
            }
            case InstType::INST_F8_F4:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_FP4"
                                      : "";
                break;
            case InstType::INST_F4_F8:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP8"
                                      : "";
                break;
            case InstType::INST_F6_F4:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP6 matrix_b_fmt:MATRIX_FMT_FP4"
                                      : "";
                break;
            case InstType::INST_F4_F6:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP6"
                                      : "";
                break;
            case InstType::INST_F8_F6:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_FP6"
                                      : "";
                break;
            case InstType::INST_F6_F8:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP6 matrix_b_fmt:MATRIX_FMT_FP8"
                                      : "";
                break;
            case InstType::INST_F8_B6:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_BF6"
                                      : "";
                break;
            case InstType::INST_B6_F8:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_BF6 matrix_b_fmt:MATRIX_FMT_FP8"
                                      : "";
                break;
            case InstType::INST_B8_F4:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_FP4"
                                      : "";
                break;
            case InstType::INST_F4_B8:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_BF8"
                                      : "";
                break;
            case InstType::INST_B6_F4:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_BF6 matrix_b_fmt:MATRIX_FMT_FP4"
                                      : "";
                break;
            case InstType::INST_F4_B6:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_BF6"
                                      : "";
                break;
            case InstType::INST_B8_F6:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_FP6"
                                      : "";
                break;
            case InstType::INST_F6_B8:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_FP6 matrix_b_fmt:MATRIX_FMT_BF8"
                                      : "";
                break;
            case InstType::INST_B8_B6:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_BF6"
                                      : "";
                break;
            case InstType::INST_B6_B8:
                inputPermuteStr = wide
                                      ? " matrix_a_fmt:MATRIX_FMT_BF6 matrix_b_fmt:MATRIX_FMT_BF8"
                                      : "";
                break;
            default:
                break;
            }

            // MX scale-select (gfx1250): matrix_{a,b}_scale must be emitted BEFORE the
            // matrix_{a,b}_scale_fmt modifiers. The assembler enforces the modifier order
            // matrix_*_fmt -> matrix_*_scale -> matrix_*_scale_fmt and rejects any other
            // ordering with "not a valid operand". 0 is the default (no modifier emitted).
            if(mxScaleASel)
                inputPermuteStr += " matrix_a_scale:" + std::to_string(mxScaleASel);
            if(mxScaleBSel)
                inputPermuteStr += " matrix_b_scale:" + std::to_string(mxScaleBSel);

            switch(mxScaleAType)
            {
            case InstType::INST_E5M3:
                inputPermuteStr += " matrix_a_scale_fmt:1";
                break;
            case InstType::INST_F8:
                inputPermuteStr += " matrix_a_scale_fmt:2";
                break;
            default:
                break;
            }

            switch(mxScaleBType)
            {
            case InstType::INST_E5M3:
                inputPermuteStr += " matrix_b_scale_fmt:1";
                break;
            case InstType::INST_F8:
                inputPermuteStr += " matrix_b_scale_fmt:2";
                break;
            default:
                break;
            }

            return inputPermuteStr;
        }

        std::string getArgStr() const
        {
            // Matrix-reuse hints (gfx1250): trailing assembler keyword modifiers.
            std::string reuseStr = "";
            if(reuseA)
                reuseStr += " matrix_a_reuse";
            if(reuseB)
                reuseStr += " matrix_b_reuse";
            if(negAcc)
                reuseStr += " neg_lo:[0,0,1]"; // the assembler accepts it only after the reuse hints
            // The scale operands are part of the MX instruction's syntax on every target;
            // without them the text is not valid assembly.
            if(!mxsa || !mxsb)
                throw std::runtime_error(
                    "MXMFMAInstruction needs both scale registers (mxsa and mxsb) to be printed");
            // MX scale-select (gfx1250): pick the partner scale slot from a single wave-split
            // ds_load. 0 is the default and emitted implicitly (no modifier).
            std::string scaleSelStr = "";
            if(mxScaleASel)
                scaleSelStr += " matrix_a_scale:" + std::to_string(mxScaleASel);
            if(mxScaleBSel)
                scaleSelStr += " matrix_b_scale:" + std::to_string(mxScaleBSel);
            if(capOrDefault(getAsmCaps(), "HasMFMA"))
            {
                std::string mxsaStr = mxsa->toString();
                std::string mxsbStr = mxsb->toString();
                // op_sel/op_sel_hi must appear before cbsz/blgp for the assembler
                std::string result  = acc->toString() + ", " + a->toString() + ", " + b->toString() + ", "
                                    + (acc2==nullptr ? std::to_string(acc2_imm) : acc2->toString()) + ", "
                                    + mxsaStr + ", " + mxsbStr;
                if(vop3)
                {
                    result += vop3->toString();
                }
                result += mfmaInputPermuteStr();
                result += scaleSelStr;
                result += reuseStr;
                return result;
            }
            else
            {
                // Note: scale-select (matrix_{a,b}_scale) is emitted inside
                // wmmaInputPermuteStr() so it precedes matrix_{a,b}_scale_fmt as the
                // assembler requires; do not append scaleSelStr here again.
                return acc->toString() + ", " + a->toString() + ", " + b->toString() + ", "
                       + (acc2==nullptr ? std::to_string(acc2_imm) : acc2->toString()) + ", "
                       + mxsa->toString() + ", " + mxsb->toString() + wmmaInputPermuteStr()
                       + reuseStr;
            }
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            setMsb(kStr, {a, b, acc2}, acc);
            return formatWithComment(kStr);
        }

        int getIssueLatency() const override
        {
            auto dataType                  = instTypeToDataType(instType);
            auto [issueLatency, miLatency] = getMFMAIssueLatency<false>(
                dataType, variant[0], variant.size() > 3 ? variant[3] : 1);
            return issueLatency;
        }
    };

    struct SMFMAInstruction : public Instruction
    {
        InstType                           accType;
        std::vector<int>                   variant;
        bool                               mfma1k;
        std::shared_ptr<RegisterContainer> acc;
        std::shared_ptr<RegisterContainer> a;
        std::shared_ptr<RegisterContainer> b;
        std::shared_ptr<RegisterContainer> metadata;
        bool                               neg;

        SMFMAInstruction(InstType                                  instType,
                         InstType                                  accType,
                         const std::vector<int>&                   variant,
                         bool                                      mfma1k,
                         const std::shared_ptr<RegisterContainer>& acc,
                         const std::shared_ptr<RegisterContainer>& a,
                         const std::shared_ptr<RegisterContainer>& b,
                         const std::shared_ptr<RegisterContainer>& metadata,
                         bool                                      neg     = false,
                         const std::string&                        comment = "")
            : Instruction(instType, comment)
            , accType(accType)
            , variant(variant)
            , mfma1k(mfma1k)
            , acc(acc)
            , a(a)
            , b(b)
            , metadata(metadata)
            , neg(neg)
        {
        }

        SMFMAInstruction(const SMFMAInstruction& other)
            : Instruction(other.instType, other.comment)
            , accType(other.accType)
            , variant(other.variant)
            , mfma1k(other.mfma1k)
            , acc(other.acc ? other.acc->clone2() : nullptr)
            , a(other.a ? other.a->clone2() : nullptr)
            , b(other.b ? other.b->clone2() : nullptr)
            , metadata(other.metadata ? other.metadata->clone2() : nullptr)
            , neg(other.neg)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SMFMAInstruction>(*this);
        }

        // Scheduler seam: MFMA family (countMFMA / getMFMAs).
        SchedCategory schedCategory() const override
        {
            return SchedCategory::MFMA;
        }

        std::string typeConvert(InstType iType) const
        {
            switch(iType)
            {
            case InstType::INST_F16:
                return "f16";
            case InstType::INST_F32:
                return "f32";
            case InstType::INST_BF16:
                return "bf16";
            case InstType::INST_I8:
                return "i8";
            case InstType::INST_U8:
                return "iu8";
            case InstType::INST_I32:
                return "i32";
            case InstType::INST_F8:
                return "fp8_fp8";
            case InstType::INST_BF8:
                return "bf8_bf8";
            case InstType::INST_F8_BF8:
                return "fp8_bf8";
            case InstType::INST_BF8_F8:
                return "bf8_fp8";
            default:
                throw std::runtime_error("Type not found");
            }
        }

        std::vector<InstructionInput> getParams() const override
        {
            std::string negStr = !neg ? "" : " neg_lo:[1,1]";
            return {acc, a, b, metadata, negStr};
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {acc};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {a, b, metadata, acc};
        }

        std::string preStr() const override
        {
            if(variant.size() == 4)
            {
                bool is_smfma = capOrDefault(getAsmCaps(), "HasSMFMA");
                std::string instructionName = is_smfma ? "smfmac" : "swmmac";
                std::string variantStr = std::to_string(variant[0]) + "x"
                                         + std::to_string(variant[1]) + "x"
                                         + std::to_string(variant[2]);
                std::string strB = variant[3] > 1 ? std::to_string(variant[3]) + "ub_" : "";
                return "v_" + instructionName + "_" + typeConvert(accType) + "_" + variantStr + "_" + strB
                       + typeConvert(instType);
            }
            else
            {
                throw std::runtime_error("Currently only support smfma and swmma variant 4");
            }
        }

        std::string getArgStr() const
        {
            std::string negStr = !neg ? "" : " neg_lo:[1,1]";
            return acc->toString() + ", " + a->toString() + ", " + b->toString() + ", "
                   + metadata->toString() + negStr;
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            kStr = formatWithComment(kStr);
            setMsb(kStr, {a, b, metadata}, acc);
            return kStr;
        }

        int getIssueLatency() const override
        {
            auto dataType = instTypeToDataType(instType);
            auto [issueLatency, miLatency]
                = getMFMAIssueLatency<true>(dataType, variant[0], variant.size() > 3 ? variant[3] : 1);
            return issueLatency;
        }
    };
} // namespace rocisa
