/* ************************************************************************
 * Copyright (C) 2025 Advanced Micro Devices, Inc.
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
#include "base.hpp"
#include "code.hpp"
#include "container.hpp"
#include "instruction/branch.hpp"
#include "instruction/cmp.hpp"
#include "instruction/common.hpp"
#include "instruction/cvt.hpp"

#include <stdexcept>

namespace rocisa
{
    ////////////////////////////////////////
    // Branch
    ////////////////////////////////////////

    // Add an s_setpc_b64 to \p module with \p labelName recorded as the
    // long-branch target hint (SSetPCB64::longBranchLabel). Used by every
    // SLongBranch* helper below so the StinkyTofu IR converter can recover the
    // static target without re-pattern-matching the surrounding sequence.
    //
    // The hint has no effect on the emitted assembly; it only travels along
    // with the IR through the rocisa -> stinkytofu lowering boundary.
    inline void addSSetPCB64WithLongBranchLabel(const std::shared_ptr<Module>&    module,
                                                const std::shared_ptr<Container>& src,
                                                const std::string&                labelName,
                                                const std::string&                comment)
    {
        auto inst             = std::make_shared<SSetPCB64>(src, comment);
        inst->longBranchLabel = labelName;
        module->add(inst);
    }

    //////////////////////////////////////////////////////////////////////////////
    // longBranch - 32 bit offset
    // s_branch class instructions take a label operand which is truncated to 16 bit
    // If the target label address offset is greater than 16 bits, then
    // we must use a longer 32 bit version.
    // Use when erroring out "invalid operand due to label > SIMM16"
    //////////////////////////////////////////////////////////////////////////////
    inline std::shared_ptr<Module> SLongBranch(const Label&        label,
                                               ContinuousRegister& tmpSgprRes,
                                               const std::string&  positiveLabelStr,
                                               const std::string&  comment = "")
    {
        std::string labelName = label.getLabelName();
        auto        module    = std::make_shared<Module>("SLongBranch " + labelName);
        if(!comment.empty())
        {
            module->addComment(comment);
        }

        if(tmpSgprRes.size < 3)
        {
            throw std::runtime_error("ContinuousRegister size must be at least 3.");
        }
        int   tmpSgpr = tmpSgprRes.idx;
        Label positiveLabel(positiveLabelStr, "");
        module->addT<SGetPCB64>(sgpr(tmpSgpr, 2), "addr of next instr");
        module->addT<SAddI32>(sgpr(tmpSgpr + 2), labelName, 4, "target branch offset");
        module->addT<SCmpGeI32>(sgpr(tmpSgpr + 2), 0, "check positive or negative");
        module->addT<SCBranchSCC1>(positiveLabel.getLabelName(), "jump when positive");

        // negative offset
        module->addT<SAbsI32>(sgpr(tmpSgpr + 2), sgpr(tmpSgpr + 2), "abs offset");
        module->addT<SSubU32>(
            sgpr(tmpSgpr), sgpr(tmpSgpr), sgpr(tmpSgpr + 2), "sub target branch offset");
        module->addT<SSubBU32>(sgpr(tmpSgpr + 1), sgpr(tmpSgpr + 1), 0, "sub high and carry");
        addSSetPCB64WithLongBranchLabel(module, sgpr(tmpSgpr, 2), labelName,
                                        "branch to " + labelName);

        // positive offset
        module->addT<Label>(positiveLabel);
        module->addT<SAddU32>(
            sgpr(tmpSgpr), sgpr(tmpSgpr), sgpr(tmpSgpr + 2), "add target branch offset");
        module->addT<SAddCU32>(sgpr(tmpSgpr + 1), sgpr(tmpSgpr + 1), 0, "add high and carry");
        addSSetPCB64WithLongBranchLabel(module, sgpr(tmpSgpr, 2), labelName,
                                        "branch to " + labelName);

        return module;
    }

    ////////////////////////////////////////////////////////////////////////////////
    // longBranchPositive - 32 bit offset (positive offset only)
    // s_branch class instructions take a label operand which is truncated to 16 bit
    // If the target label address offset is greater than 16 bits, then
    // we must use a longer 32 bit version.
    // Use when erroring out "invalid operand due to label > SIMM16"
    ////////////////////////////////////////////////////////////////////////////////
    inline std::shared_ptr<Module>
        SGetPositivePCOffset(int sgprIdx, const Label& label, ContinuousRegister& tmpSgprRes)
    {
        std::string labelName = label.getLabelName();
        auto        module    = std::make_shared<Module>("SGetPositivePCOffset " + labelName);
        if(tmpSgprRes.size < 1)
        {
            throw std::runtime_error("ContinuousRegister size must be at least 1.");
        }
        int tmpSgpr = tmpSgprRes.idx;
        module->addT<SGetPCB64>(sgpr(sgprIdx, 2), "addr of next instr");
        module->addT<SAddI32>(sgpr(tmpSgpr), labelName, 4, "target branch offset");

        // positive offset
        module->addT<SAddU32>(
            sgpr(sgprIdx), sgpr(sgprIdx), sgpr(tmpSgpr), "add target branch offset");
        module->addT<SAddCU32>(sgpr(sgprIdx + 1), sgpr(sgprIdx + 1), 0, "add high and carry");

        return module;
    }

    inline std::shared_ptr<Module> SLongBranchPositive(const Label&        label,
                                                       ContinuousRegister& tmpSgprRes,
                                                       const std::string&  comment = "")
    {
        std::string labelName = label.getLabelName();
        auto        module    = std::make_shared<Module>("SLongBranchPositive " + labelName);
        if(!comment.empty())
        {
            module->addComment(comment);
        }

        if(capOrDefault(rocIsa::getInstance().getAsmCaps(), "HasAdd_PC_i64"))
        {
            //what '.' does is to create a label right before that instruction
            //So s_add_pc_i64 (target_label - .) effectively becomes:
            //      .temp_label
            //      s_add_pc_i64 (target_label - temp_label)
            //the size of s_add_pc_i64 (target_label - temp_label) is 8 + 4 bytes, so you will need to do -12 as well

            //TODO: remove hardcore "-.-12" when compiler update for label value calculation
            module->addT<SAddPCI64_SIMM>(
                labelName + "-.-12",
                "Add PC to " + labelName
                    + ", the constant correction is dependent on the current assembler behavior.");
        }
        else
        {
            if(tmpSgprRes.size < 3)
            {
                throw std::runtime_error("ContinuousRegister size must be at least 3.");
            }
            int tmpSgprX2, tmpSgprX1;
            if(tmpSgprRes.idx % 2 == 0)
            {
                tmpSgprX2 = tmpSgprRes.idx;
                tmpSgprX1 = tmpSgprRes.idx + 2;
            }
            else
            {
                tmpSgprX2 = tmpSgprRes.idx + 1;
                tmpSgprX1 = tmpSgprRes.idx;
            }
            auto cr = ContinuousRegister(tmpSgprX1, 1);
            module->add(SGetPositivePCOffset(tmpSgprX2, label, cr));
            addSSetPCB64WithLongBranchLabel(module, sgpr(tmpSgprX2, 2), labelName,
                                            "branch to " + labelName);
        }

        return module;
    }

    inline std::shared_ptr<Module> SLongBranchNegative(const Label&        label,
                                                       ContinuousRegister& tmpSgprRes,
                                                       const std::string&  comment = "")
    {
        std::string labelName = label.getLabelName();
        auto        module    = std::make_shared<Module>("SLongBranchNegative " + labelName);
        if(!comment.empty())
        {
            module->addComment(comment);
        }

        if(tmpSgprRes.size < 3)
        {
            throw std::runtime_error("ContinuousRegister size must be at least 3.");
        }

        int tmpSgprX2, tmpSgprX1;
        if(tmpSgprRes.idx % 2 == 0)
        {
            tmpSgprX2 = tmpSgprRes.idx;
            tmpSgprX1 = tmpSgprRes.idx + 2;
        }
        else
        {
            tmpSgprX2 = tmpSgprRes.idx + 1;
            tmpSgprX1 = tmpSgprRes.idx;
        }

        module->addT<SGetPCB64>(sgpr(tmpSgprX2, 2), "addr of next instr");
        module->addT<SAddI32>(sgpr(tmpSgprX1), labelName, 4, "target branch offset");

        // negative offset
        module->addT<SAbsI32>(sgpr(tmpSgprX1), sgpr(tmpSgprX1), "abs offset");
        module->addT<SSubU32>(
            sgpr(tmpSgprX2), sgpr(tmpSgprX2), sgpr(tmpSgprX1), "sub target branch offset");
        module->addT<SSubBU32>(sgpr(tmpSgprX2 + 1), sgpr(tmpSgprX2 + 1), 0, "sub high and carry");
        addSSetPCB64WithLongBranchLabel(module, sgpr(tmpSgprX2, 2), labelName,
                                        "branch to " + labelName);

        return module;
    }

    // Split-register overloads: accept a 2-aligned pair and a separate offset SGPR
    // so the caller does not need 3 contiguous SGPRs.

    inline std::shared_ptr<Module>
        SGetPositivePCOffset(int sgprIdx, const Label& label, int tmpSgprOff)
    {
        auto cr = ContinuousRegister(tmpSgprOff, 1);
        return SGetPositivePCOffset(sgprIdx, label, cr);
    }

    inline std::shared_ptr<Module> SLongBranchPositive(const Label&       label,
                                                       ContinuousRegister& pcPair,
                                                       ContinuousRegister& offSgpr,
                                                       const std::string&  comment = "")
    {
        std::string labelName = label.getLabelName();
        auto        module    = std::make_shared<Module>("SLongBranchPositive " + labelName);
        if(!comment.empty())
            module->addComment(comment);
        if(pcPair.size < 2 || pcPair.idx % 2 != 0)
            throw std::runtime_error("pcPair must be a 2-aligned pair.");
        if(offSgpr.size < 1)
            throw std::runtime_error("offSgpr must have at least 1 register.");
        module->add(SGetPositivePCOffset(pcPair.idx, label, offSgpr.idx));
        addSSetPCB64WithLongBranchLabel(module, sgpr(pcPair.idx, 2), labelName,
                                        "branch to " + labelName);
        return module;
    }

    inline std::shared_ptr<Module> SLongBranchNegative(const Label&       label,
                                                       ContinuousRegister& pcPair,
                                                       ContinuousRegister& offSgpr,
                                                       const std::string&  comment = "")
    {
        std::string labelName = label.getLabelName();
        auto        module    = std::make_shared<Module>("SLongBranchNegative " + labelName);
        if(!comment.empty())
            module->addComment(comment);
        if(pcPair.size < 2 || pcPair.idx % 2 != 0)
            throw std::runtime_error("pcPair must be a 2-aligned pair.");
        if(offSgpr.size < 1)
            throw std::runtime_error("offSgpr must have at least 1 register.");
        int tmpSgprX2 = pcPair.idx;
        int tmpSgprX1 = offSgpr.idx;
        module->addT<SGetPCB64>(sgpr(tmpSgprX2, 2), "addr of next instr");
        module->addT<SAddI32>(sgpr(tmpSgprX1), labelName, 4, "target branch offset");
        module->addT<SAbsI32>(sgpr(tmpSgprX1), sgpr(tmpSgprX1), "abs offset");
        module->addT<SSubU32>(
            sgpr(tmpSgprX2), sgpr(tmpSgprX2), sgpr(tmpSgprX1), "sub target branch offset");
        module->addT<SSubBU32>(sgpr(tmpSgprX2 + 1), sgpr(tmpSgprX2 + 1), 0, "sub high and carry");
        addSSetPCB64WithLongBranchLabel(module, sgpr(tmpSgprX2, 2), labelName,
                                        "branch to " + labelName);
        return module;
    }

    inline std::shared_ptr<Module> SLongBranch(const Label&        label,
                                               ContinuousRegister& pcPair,
                                               ContinuousRegister& offSgpr,
                                               const std::string&  positiveLabelStr,
                                               const std::string&  comment = "")
    {
        std::string labelName = label.getLabelName();
        auto        module    = std::make_shared<Module>("SLongBranch " + labelName);
        if(!comment.empty())
            module->addComment(comment);
        if(pcPair.size < 2 || pcPair.idx % 2 != 0)
            throw std::runtime_error("pcPair must be a 2-aligned pair.");
        if(offSgpr.size < 1)
            throw std::runtime_error("offSgpr must have at least 1 register.");
        int tmpSgprX2 = pcPair.idx;
        int tmpSgprX1 = offSgpr.idx;
        Label positiveLabel(positiveLabelStr, "");
        module->addT<SGetPCB64>(sgpr(tmpSgprX2, 2), "addr of next instr");
        module->addT<SAddI32>(sgpr(tmpSgprX1), labelName, 4, "target branch offset");
        module->addT<SCmpGeI32>(sgpr(tmpSgprX1), 0, "check positive or negative");
        module->addT<SCBranchSCC1>(positiveLabel.getLabelName(), "jump when positive");
        // negative offset
        module->addT<SAbsI32>(sgpr(tmpSgprX1), sgpr(tmpSgprX1), "abs offset");
        module->addT<SSubU32>(
            sgpr(tmpSgprX2), sgpr(tmpSgprX2), sgpr(tmpSgprX1), "sub target branch offset");
        module->addT<SSubBU32>(sgpr(tmpSgprX2 + 1), sgpr(tmpSgprX2 + 1), 0, "sub high and carry");
        addSSetPCB64WithLongBranchLabel(module, sgpr(tmpSgprX2, 2), labelName,
                                        "branch to " + labelName);
        // positive offset
        module->addT<Label>(positiveLabel);
        module->addT<SAddU32>(
            sgpr(tmpSgprX2), sgpr(tmpSgprX2), sgpr(tmpSgprX1), "add target branch offset");
        module->addT<SAddCU32>(sgpr(tmpSgprX2 + 1), sgpr(tmpSgprX2 + 1), 0, "add high and carry");
        addSSetPCB64WithLongBranchLabel(module, sgpr(tmpSgprX2, 2), labelName,
                                        "branch to " + labelName);
        return module;
    }

    //////////////////////////////////////////////////////////////////////////////
    // longBranchScc0 - 32 bit offset
    // Conditional branch to label when SCC == 0
    // Use when erroring out "invalid operand due to label > SIMM16"
    //////////////////////////////////////////////////////////////////////////////
    inline std::shared_ptr<Module> SCLongBranchScc0(const Label&        label,
                                                    ContinuousRegister& tmpSgprRes,
                                                    const std::string&  noBranchLabelStr,
                                                    const std::string&  positiveLabelStr,
                                                    int                 posNeg  = 0,
                                                    const std::string&  comment = "")
    {
        auto  module = std::make_shared<Module>("SCLongBranchScc0 " + label.getLabelName());
        Label noBranchLabel(noBranchLabelStr, "");
        module->addT<SCBranchSCC1>(noBranchLabel.getLabelName(), "Only branch on scc0");
        if(posNeg > 0)
        {
            module->add(SLongBranchPositive(label, tmpSgprRes, comment));
        }
        else if(posNeg < 0)
        {
            module->add(SLongBranchNegative(label, tmpSgprRes, comment));
        }
        else
        {
            module->add(SLongBranch(label, tmpSgprRes, positiveLabelStr, comment));
        }
        module->addT<Label>(noBranchLabel);
        return module;
    }

    //////////////////////////////////////////////////////////////////////////////
    // longBranchScc1 - 32 bit offset
    // Conditional branch to label when SCC == 1
    // Use when erroring out "invalid operand due to label > SIMM16"
    //////////////////////////////////////////////////////////////////////////////
    inline std::shared_ptr<Module> SCLongBranchScc1(const Label&        label,
                                                    ContinuousRegister& tmpSgprRes,
                                                    const std::string&  noBranchLabelStr,
                                                    const std::string&  positiveLabelStr,
                                                    int                 posNeg  = 0,
                                                    const std::string&  comment = "")
    {
        auto  module = std::make_shared<Module>("SCLongBranchScc1 " + label.getLabelName());
        Label noBranchLabel(noBranchLabelStr, "");
        module->addT<SCBranchSCC0>(noBranchLabel.getLabelName(), "Only branch on scc1");
        if(posNeg > 0)
        {
            module->add(SLongBranchPositive(label, tmpSgprRes, comment));
        }
        else if(posNeg < 0)
        {
            module->add(SLongBranchNegative(label, tmpSgprRes, comment));
        }
        else
        {
            module->add(SLongBranch(label, tmpSgprRes, positiveLabelStr, comment));
        }
        module->addT<Label>(noBranchLabel);
        return module;
    }

    //////////////////////////////////////////////////////////////////////////////
    // longBranchVccnz - 32 bit offset
    // Conditional branch to label when VCC != 0
    // Use when erroring out "invalid operand due to label > SIMM16"
    // VCC != 0 executes long branch, VCC == 0 do SCBranchVCCZ to skip long branch.
    //////////////////////////////////////////////////////////////////////////////
    inline std::shared_ptr<Module> SCLongBranchVccnz(const Label&        label,
                                                     ContinuousRegister& tmpSgprRes,
                                                     const std::string&  noBranchLabelStr,
                                                     const std::string&  positiveLabelStr,
                                                     int                 posNeg  = 0,
                                                     const std::string&  comment = "")
    {
        auto  module = std::make_shared<Module>("SCLongBranchVccnz " + label.getLabelName());
        Label noBranchLabel(noBranchLabelStr, "");
        module->addT<SCBranchVCCZ>(noBranchLabel.getLabelName(), "Only branch on vccz");
        if(posNeg > 0)
        {
            module->add(SLongBranchPositive(label, tmpSgprRes, comment));
        }
        else if(posNeg < 0)
        {
            module->add(SLongBranchNegative(label, tmpSgprRes, comment));
        }
        else
        {
            module->add(SLongBranch(label, tmpSgprRes, positiveLabelStr, comment));
        }
        module->addT<Label>(noBranchLabel);
        return module;
    }

    // Perform 32-bit scalar mul and save 64-bit result in two SGPR
    // src0 and src1 are 32-bit ints in scalar sgpr or small int constants (<64?))
    // sign indicates if input and output data is signed
    // return returns in dst0:dest (lower 32-bit in dst0, high 64-bit in dst1))
    // Requires 2 tmp vgprs
    inline std::shared_ptr<Module> SMulInt64to32(const std::shared_ptr<RegisterContainer>& dst0,
                                                 const std::shared_ptr<RegisterContainer>& dst1,
                                                 const InstructionInput&                   src0,
                                                 const InstructionInput&                   src1,
                                                 const ContinuousRegister& tmpVgprRes,
                                                 bool                      hasSMulHi,
                                                 bool                      sign,
                                                 const std::string&        comment = "")
    {
        auto module = std::make_shared<Module>("SMulInt64to32");
        if(tmpVgprRes.size < 2)
        {
            throw std::runtime_error("ContinuousRegister size must be at least 2.");
        }
        if(auto src0data = std::get_if<std::shared_ptr<Container>>(&src0))
        {
            if(auto src0Reg = std::dynamic_pointer_cast<RegisterContainer>(*src0data))
            {
                if(dst1 == src0Reg)
                {
                    throw std::runtime_error("dst1 cannot be the same as src0.");
                }
            }
        }
        if(auto src1data = std::get_if<std::shared_ptr<Container>>(&src1))
        {
            if(auto src1Reg = std::dynamic_pointer_cast<RegisterContainer>(*src1data))
            {
                if(dst1 == src1Reg)
                {
                    throw std::runtime_error("dst1 cannot be the same as src1.");
                }
            }
        }
        // the else path below has less restrictions but prefer consistency
        if(hasSMulHi)
        {
            if(sign)
            {
                module->addT<SMulHII32>(dst1, src0, src1, comment);
            }
            else
            {
                module->addT<SMulHIU32>(dst1, src0, src1, comment);
            }
            module->addT<SMulI32>(dst0, src0, src1, comment);
        }
        else
        {
            auto swapSrc = [&src0, &src1]() {
                if(auto src1data = std::get_if<std::shared_ptr<Container>>(&src1))
                {
                    return std::make_pair(src0, src1);
                }
                return std::make_pair(src1, src0);
            };
            auto [swapSrc0, swapSrc1] = swapSrc();
            auto vgprTmp              = vgpr(tmpVgprRes.idx);
            auto vgprTmp1             = vgpr(tmpVgprRes.idx + 1);
            module->addT<VMovB32>(vgprTmp, swapSrc0, std::nullopt, comment);
            if(sign)
            {
                module->addT<VMulHII32>(vgprTmp1, vgprTmp, swapSrc1, comment);
            }
            else
            {
                module->addT<VMulHIU32>(vgprTmp1, vgprTmp, swapSrc1, comment);
            }
            module->addT<VReadfirstlaneB32>(dst1, vgprTmp1, comment);
            module->addT<VMulLOU32>(vgprTmp1, vgprTmp, swapSrc1, comment);
            module->addT<VReadfirstlaneB32>(dst0, vgprTmp1, comment);
        }
        return module;
    }

    ////////////////////////////////////////////////////////////////////////////////
    // True16 conversion helpers.
    // These query the NoSDWA arch cap at runtime and emit either:
    //   - true16 encoding (op_sel / byte_sel) on NoSDWA targets (gfx11+), or
    //   - SDWA encoding (src0_sel / dst_sel)  on legacy targets.
    // Callers only provide a semantic `sel` (HighBitSel::LOW or HighBitSel::HIGH).
    ////////////////////////////////////////////////////////////////////////////////

    // Copy of an InstructionInput with its register operand tagged .l/.h; non-register inputs pass through.
    inline InstructionInput inputWithHalf(const InstructionInput& src, HighBitSel sel)
    {
        if(auto pc = std::get_if<std::shared_ptr<Container>>(&src))
        {
            if(auto rc = std::dynamic_pointer_cast<RegisterContainer>(*pc))
            {
                // clone() (not make_shared) keeps the dynamic type so a Holder still lowers to its VGPR.
                auto copy = std::static_pointer_cast<RegisterContainer>(rc->clone());
                copy->setHalfSelect(sel);
                return std::static_pointer_cast<Container>(copy);
            }
        }
        return src;
    }

    // Copy of a register container tagged with a true16 half-select.
    inline std::shared_ptr<RegisterContainer>
        regWithHalf(const std::shared_ptr<RegisterContainer>& reg, HighBitSel sel)
    {
        // clone() (not make_shared) keeps the dynamic type so a Holder still lowers to its VGPR.
        auto copy = std::static_pointer_cast<RegisterContainer>(reg->clone());
        copy->setHalfSelect(sel);
        return copy;
    }

    // NoSDWA-gated true16 half-select: tags reg .l/.h on true16 (NoSDWA) targets,
    // returns it unchanged on legacy (SDWA). Wrap operands at the call site.
    inline std::shared_ptr<RegisterContainer>
        t16(const std::shared_ptr<RegisterContainer>& reg, HighBitSel sel)
    {
        if(reg && capOrDefault(rocIsa::getInstance().getArchCaps(), "NoSDWA"))
        {
            return regWithHalf(reg, sel);
        }
        return reg;
    }
    /// Convert F16 → F32, selecting src half-word by `sel`.
    inline std::shared_ptr<Item>
        ECvtF16toF32(const std::shared_ptr<RegisterContainer>& dst,
                     const InstructionInput&                   src,
                     HighBitSel                                sel,
                     const std::string&                        comment = "")
    {
        rocIsa& instance = rocIsa::getInstance();
        if(capOrDefault(instance.getArchCaps(), "NoSDWA"))
        {
            return std::make_shared<VCvtF16toF32>(
                dst, inputWithHalf(src, sel), std::nullopt, comment);
        }

        SDWAModifiers sdwa;
        sdwa.src0_sel = (sel == HighBitSel::HIGH) ? SelectBit::WORD_1
                                                  : SelectBit::WORD_0;
        return std::make_shared<VCvtF16toF32>(
            dst, src, sdwa, comment);
    }

    // Convert F32->F16. sel=nullopt writes the low half (plain cvt on legacy;
    // true16 requires a half, so it defaults to LOW).
    inline std::shared_ptr<Item>
        ECvtF32toF16(const std::shared_ptr<RegisterContainer>& dst,
                     const InstructionInput&                   src,
                     std::optional<HighBitSel>                 sel     = std::nullopt,
                     const std::string&                        comment = "")
    {
        rocIsa& instance = rocIsa::getInstance();
        const bool noSDWA = capOrDefault(instance.getArchCaps(), "NoSDWA");

        if(!sel.has_value())
        {
            // Plain 16-bit cvt is legal only on legacy; true16 must select a half.
            if(!noSDWA)
            {
                return std::make_shared<VCvtF32toF16>(
                    dst, src, std::nullopt, comment);
            }
            sel = HighBitSel::LOW;
        }

        if(noSDWA)
        {
            return std::make_shared<VCvtF32toF16>(
                regWithHalf(dst, *sel), src, std::nullopt, comment);
        }

        SDWAModifiers sdwa;
        sdwa.dst_sel = (*sel == HighBitSel::HIGH) ? SelectBit::WORD_1
                                                  : SelectBit::WORD_0;
        return std::make_shared<VCvtF32toF16>(
            dst, src, sdwa, comment);
    }

    /// Unpack packed-FP8 → 2×F32, selecting src half-word by `sel`.
    inline std::shared_ptr<Item>
        ECvtPkFP8toF32(const std::shared_ptr<RegisterContainer>& dst,
                       const InstructionInput&                   src,
                       HighBitSel                                sel,
                       const std::string&                        comment = "")
    {
        rocIsa& instance = rocIsa::getInstance();
        if(capOrDefault(instance.getArchCaps(), "NoSDWA"))
        {
            return std::make_shared<VCvtPkFP8toF32>(
                dst, inputWithHalf(src, sel), std::nullopt, std::nullopt,
                comment);
        }

        SDWAModifiers sdwa;
        sdwa.src0_sel = (sel == HighBitSel::HIGH) ? SelectBit::WORD_1
                                                  : SelectBit::WORD_0;
        return std::make_shared<VCvtPkFP8toF32>(
            dst, src, sdwa, std::nullopt, comment);
    }

    /// Unpack packed-BF8 → 2×F32, selecting src half-word by `sel`.
    inline std::shared_ptr<Item>
        ECvtPkBF8toF32(const std::shared_ptr<RegisterContainer>& dst,
                       const InstructionInput&                   src,
                       HighBitSel                                sel,
                       const std::string&                        comment = "")
    {
        rocIsa& instance = rocIsa::getInstance();
        if(capOrDefault(instance.getArchCaps(), "NoSDWA"))
        {
            return std::make_shared<VCvtPkBF8toF32>(
                dst, inputWithHalf(src, sel), std::nullopt, std::nullopt,
                comment);
        }

        SDWAModifiers sdwa;
        sdwa.src0_sel = (sel == HighBitSel::HIGH) ? SelectBit::WORD_1
                                                  : SelectBit::WORD_0;
        return std::make_shared<VCvtPkBF8toF32>(
            dst, src, sdwa, std::nullopt, comment);
    }

    /// Convert one FP8 byte of `src` → F32, picking the byte-select encoding by
    /// the `VOP3ByteSel` arch cap: VOP3 `byte_sel`/`op_sel` when supported,
    /// else SDWA `src0_sel`. `hiByte` selects byte 2 (vs byte 0); within the
    /// VOP3 form `byteSelSyntax` chooses `byte_sel` (clang>=19) vs `op_sel`
    /// (older assembler) — a toolchain concern, not a hardware cap.
    inline std::shared_ptr<Item>
        ECvtFP8toF32(const std::shared_ptr<RegisterContainer>& dst,
                     const InstructionInput&                   src,
                     bool                                      hiByte,
                     bool                                      byteSelSyntax,
                     const std::string&                        comment = "")
    {
        rocIsa& instance = rocIsa::getInstance();
        if(capOrDefault(instance.getArchCaps(), "VOP3ByteSel"))
        {
            VOP3PModifiers vop;
            if(byteSelSyntax)
                vop.byte_sel = std::vector<int>{hiByte ? 1 : 0};
            else
                vop.op_sel = std::vector<int>{0, hiByte ? 1 : 0};
            return std::make_shared<VCvtFP8toF32>(
                dst, src, std::nullopt, vop, comment);
        }

        SDWAModifiers sdwa;
        sdwa.src0_sel = hiByte ? SelectBit::BYTE_2 : SelectBit::BYTE_0;
        return std::make_shared<VCvtFP8toF32>(dst, src, sdwa, std::nullopt, comment);
    }

    /// BF8 counterpart of `ECvtFP8toF32` (see it for semantics).
    inline std::shared_ptr<Item>
        ECvtBF8toF32(const std::shared_ptr<RegisterContainer>& dst,
                     const InstructionInput&                   src,
                     bool                                      hiByte,
                     bool                                      byteSelSyntax,
                     const std::string&                        comment = "")
    {
        rocIsa& instance = rocIsa::getInstance();
        if(capOrDefault(instance.getArchCaps(), "VOP3ByteSel"))
        {
            VOP3PModifiers vop;
            if(byteSelSyntax)
                vop.byte_sel = std::vector<int>{hiByte ? 1 : 0};
            else
                vop.op_sel = std::vector<int>{0, hiByte ? 1 : 0};
            return std::make_shared<VCvtBF8toF32>(
                dst, src, std::nullopt, vop, comment);
        }

        SDWAModifiers sdwa;
        sdwa.src0_sel = hiByte ? SelectBit::BYTE_2 : SelectBit::BYTE_0;
        return std::make_shared<VCvtBF8toF32>(dst, src, sdwa, std::nullopt, comment);
    }

    /// Merge the half-word `srcHalf` into the high 16 bits of `dst`, choosing the
    /// form by the `DSLow16NotPreserve` arch cap: when the ds_read did not place
    /// the half in `dst`'s high word (`srcHalf` sits in its low 16), shift it up
    /// via `VLShiftLeftOrB32`; otherwise the half is already positioned and a
    /// plain `VOrB32` suffices. No scratch either way (operates on dst + srcHalf).
    inline std::shared_ptr<Item>
        EPackHiHalfB32(const std::shared_ptr<Container>& dst,
                       const InstructionInput&           srcHalf,
                       const std::string& comment = "pack two half Vgpr to one Vgpr")
    {
        rocIsa& instance = rocIsa::getInstance();
        if(capOrDefault(instance.getArchCaps(), "DSLow16NotPreserve"))
        {
            return std::make_shared<VLShiftLeftOrB32>(
                dst, InstructionInput(std::string("0x10")), srcHalf, dst, comment);
        }
        return std::make_shared<VOrB32>(dst, dst, srcHalf, std::nullopt, comment);
    }

    inline std::shared_ptr<Item>
        VCvtBF16toFP32(const std::shared_ptr<RegisterContainer>&         dst,
                       const std::shared_ptr<RegisterContainer>&         src,
                       std::optional<std::shared_ptr<RegisterContainer>> vgprMask,
                       int                                               vi,
                       const std::string&                                comment = "")
    {
        rocIsa& instance = rocIsa::getInstance();
        if(!capOrDefault(instance.getAsmCaps(), "HasBF16CVT"))
        {
            if((vi % 2) == 1)
            {
                if(!vgprMask.has_value())
                    throw std::runtime_error("vgprMask is null");
                return std::make_shared<VAndB32>(
                    dst, src, *vgprMask, "cvt bf16 to fp32. " + comment);
            }
            return std::make_shared<VLShiftLeftB32>(
                dst, 16, src, "cvt bf16 to fp32. " + comment);
        }

        if(capOrDefault(instance.getArchCaps(), "NoSDWA"))
        {
            const HighBitSel sel = (vi % 2) ? HighBitSel::HIGH : HighBitSel::LOW;
            return std::make_shared<PVCvtBF16toFP32>(
                dst, regWithHalf(src, sel), std::nullopt, std::nullopt,
                "cvt bf16 to fp32. " + comment);
        }

        SDWAModifiers sdwa;
        sdwa.src0_sel = (vi % 2 == 1) ? SelectBit::WORD_1 : SelectBit::WORD_0;
        return std::make_shared<PVCvtBF16toFP32>(
            dst, src, sdwa, std::nullopt, "cvt bf16 to fp32. " + comment);
    }

    ////////////////////////////////////////
    // Logical-IR neutral pack op (W5-S3)
    ////////////////////////////////////////

    // Split the 2-VGPR fp8 convert scratch into lo/hi halves. splitRegContainer()
    // only offsets the hi half, so a bare named lo half would print as `CvtTemp`;
    // the legacy writer spelled it `CvtTemp+0`, and the emitted text must match.
    inline std::pair<std::shared_ptr<RegisterContainer>, std::shared_ptr<RegisterContainer>>
        splitCvtTemp(const std::shared_ptr<RegisterContainer>& cvtTemp)
    {
        // The fallback (SDWA, e.g. gfx942) expansion needs a real 2-VGPR scratch.
        // cvtTemp is a required ctor arg, but guard anyway: a null (or non-register
        // Container that failed the dynamic_pointer_cast upstream) must raise a
        // clear error here rather than segfault on the dereference below.
        if(!cvtTemp)
        {
            throw std::runtime_error(
                "fp8->f16 convert fallback requires a cvtTemp scratch (a 2-VGPR "
                "RegisterContainer); got null. The gfx950/gfx12 cap paths do not "
                "use cvtTemp, but this fallback (e.g. gfx942) does.");
        }
        auto [lo, hi] = cvtTemp->splitRegContainer();
        if(lo->regName && lo->regName->offsets.empty())
        {
            lo->regName->offsets.push_back(0);
        }
        return {lo, hi};
    }

    // Architecture-neutral "pack a packed-FP8 source into two F16 destinations"
    // pseudo instruction. The front-end (LocalRead) emits this single logical op
    // without branching on asm caps; the convert encoding is chosen here, in
    // setupInstructions(). The writer expands the op in place via
    // getInstructions() rather than leaving it to compositeToInstruction(),
    // because the CDNA ScheduleIterAlg 2/3 scheduler counts the individual pack
    // instructions before that pass runs. Both native branches need a packed cap:
    //   * HasCvtScalePkFP8toF16 -> 2x v_cvt_scalef32_pk_f16_fp8 (scale=1.0, op_sel)
    //   * HasCvtPkFP8toF16      -> 2x v_cvt_pk_f16_fp8 (unscaled, op_sel)
    //   * otherwise (fallback) -> fp8->f32 (hi/lo) then f32->f16 (6 insts)
    // dstHi receives valu+1 (op_sel picks the high half), dstLo receives valu+0.
    // `cvtTemp` is a 2-VGPR scratch. Only the fallback path reads it, but it is a
    // required ctor arg (not optional): the op cannot expand on the fallback
    // without it, and the sole caller (LocalRead) always supplies one, so making
    // it mandatory matches the real contract and fails loudly on misuse.
    struct CvtFp8ToF16Pack : public CompositeInstruction
    {
        std::shared_ptr<Container> dstHi;
        std::shared_ptr<Container> srcReg;
        std::shared_ptr<Container> cvtTemp;

        CvtFp8ToF16Pack(const std::shared_ptr<Container>& dstLo,
                        const std::shared_ptr<Container>& dstHi,
                        const std::shared_ptr<Container>& src,
                        const std::shared_ptr<Container>& cvtTemp,
                        const std::string&                comment = "")
            : CompositeInstruction(InstType::INST_CVT, dstLo, {}, comment)
            , dstHi(dstHi)
            , srcReg(src)
            , cvtTemp(cvtTemp)
        {
            setInst("cvt_fp8_to_f16_pack");
        }

        CvtFp8ToF16Pack(const CvtFp8ToF16Pack& other)
            : CompositeInstruction(other)
            , dstHi(other.dstHi)
            , srcReg(other.srcReg)
            , cvtTemp(other.cvtTemp)
        {
        }

        std::vector<std::shared_ptr<Instruction>> setupInstructions() const override
        {
            std::vector<std::shared_ptr<Instruction>> instructions;

            auto dstLoReg = std::dynamic_pointer_cast<RegisterContainer>(dst);
            auto dstHiReg = std::dynamic_pointer_cast<RegisterContainer>(dstHi);

            if(capOrDefault(getAsmCaps(), "HasCvtScalePkFP8toF16"))
            {
                VOP3PModifiers vopHi;
                vopHi.op_sel = {1, 0, 0, 0};
                VOP3PModifiers vopLo;
                vopLo.op_sel = {0, 0, 0, 0};
                instructions = {
                    std::make_shared<VCvtScalePkFP8toF16>(
                        dstHiReg, srcReg, InstructionInput(0x3f800000), std::nullopt,
                        vopHi, "convert fp8 to f16"),
                    std::make_shared<VCvtScalePkFP8toF16>(
                        dstLoReg, srcReg, InstructionInput(0x3f800000), std::nullopt,
                        vopLo, "convert fp8 to f16")};
            }
            else if(capOrDefault(getAsmCaps(), "HasCvtPkFP8toF16"))
            {
                // gfx125x uses the unscaled encoding. op_sel selects the FP8
                // byte pair: Hi=[1,0], Lo=[0,0].
                VOP3PModifiers vopHi;
                vopHi.op_sel = {1, 0};
                VOP3PModifiers vopLo;
                vopLo.op_sel = {0, 0};
                instructions = {
                    std::make_shared<VCvtPkFP8toF16>(
                        dstHiReg, srcReg, std::nullopt, vopHi, "convert F8 to F16"),
                    std::make_shared<VCvtPkFP8toF16>(
                        dstLoReg, srcReg, std::nullopt, vopLo, "convert fp8 to f16")};
            }
            else
            {
                auto cvtTempReg = std::dynamic_pointer_cast<RegisterContainer>(cvtTemp);
                auto [tmpLo, tmpHi]          = splitCvtTemp(cvtTempReg);
                InstructionInput tmpLoInput  = std::static_pointer_cast<Container>(tmpLo);
                InstructionInput tmpHiInput  = std::static_pointer_cast<Container>(tmpHi);
                InstructionInput srcInput    = srcReg;
                instructions = {
                    std::dynamic_pointer_cast<Instruction>(
                        ECvtPkFP8toF32(cvtTempReg, srcInput, HighBitSel::HIGH, "convert to F32")),
                    std::dynamic_pointer_cast<Instruction>(
                        ECvtF32toF16(dstHiReg, tmpLoInput, HighBitSel::LOW, "Convert to FP16")),
                    std::dynamic_pointer_cast<Instruction>(
                        ECvtF32toF16(dstHiReg, tmpHiInput, HighBitSel::HIGH, "Convert to FP16")),
                    std::dynamic_pointer_cast<Instruction>(
                        ECvtPkFP8toF32(cvtTempReg, srcInput, HighBitSel::LOW, "convert to F32")),
                    std::dynamic_pointer_cast<Instruction>(
                        ECvtF32toF16(dstLoReg, tmpLoInput, HighBitSel::LOW, "Convert to FP16")),
                    std::dynamic_pointer_cast<Instruction>(
                        ECvtF32toF16(dstLoReg, tmpHiInput, HighBitSel::HIGH, "Convert to FP16"))};
            }
            return instructions;
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<CvtFp8ToF16Pack>(*this);
        }
    };

    // Arch-neutral single-element fp8->f16 convert (LocalRead lrvwTile==1 site).
    // The FP8 input is in byte 0; `isEven` selects the destination half.
    //   * Hascvtf16_fp8_sf32 -> v_cvt_scalef32_f16_fp8 (scale=1.0, op_sel parity)
    //   * HasCvtFP8toF16      -> v_cvt_f16_fp8 (true16 dst half)
    //   * otherwise           -> v_cvt_f32_fp8 (byte0) then f32->f16 (sel parity)
    struct CvtFp8ToF16Single : public CompositeInstruction
    {
        std::shared_ptr<Container> srcReg;
        bool                       isEven;

        CvtFp8ToF16Single(const std::shared_ptr<Container>& dst,
                          const std::shared_ptr<Container>&  src,
                          bool                               isEven  = true,
                          const std::string&                 comment = "")
            : CompositeInstruction(InstType::INST_CVT, dst, {}, comment)
            , srcReg(src)
            , isEven(isEven)
        {
            setInst("cvt_fp8_to_f16_single");
        }

        CvtFp8ToF16Single(const CvtFp8ToF16Single& other)
            : CompositeInstruction(other)
            , srcReg(other.srcReg)
            , isEven(other.isEven)
        {
        }

        std::vector<std::shared_ptr<Instruction>> setupInstructions() const override
        {
            std::vector<std::shared_ptr<Instruction>> instructions;
            auto dstReg = std::dynamic_pointer_cast<RegisterContainer>(dst);
            auto srcRC  = std::dynamic_pointer_cast<RegisterContainer>(srcReg);

            if(capOrDefault(getAsmCaps(), "Hascvtf16_fp8_sf32"))
            {
                VOP3PModifiers vop;
                vop.op_sel = isEven ? std::vector<int>{0, 0, 0, 0}
                                    : std::vector<int>{0, 0, 1, 0};
                instructions = {std::make_shared<VCvtScaleFP8toF16>(
                    dstReg, srcReg, InstructionInput(0x3f800000), std::nullopt, vop,
                    "convert fp8 to f16")};
            }
            else if(capOrDefault(getAsmCaps(), "HasCvtFP8toF16"))
            {
                VOP3PModifiers vop;
                // byte_sel addresses the source, not the destination half.
                vop.byte_sel = {0};
                auto dstHalf = regWithHalf(dstReg, isEven ? HighBitSel::LOW : HighBitSel::HIGH);
                instructions = {std::make_shared<VCvtFP8toF16>(
                    dstHalf, srcReg, std::nullopt, vop, "convert F8 to F16")};
            }
            else
            {
                SDWAModifiers sdwa;
                sdwa.src0_sel             = SelectBit::BYTE_0;
                InstructionInput srcInput = srcReg;
                instructions              = {
                    std::make_shared<VCvtFP8toF32>(srcRC, srcInput, sdwa, std::nullopt, ""),
                    std::dynamic_pointer_cast<Instruction>(ECvtF32toF16(
                        dstReg, srcInput, isEven ? HighBitSel::LOW : HighBitSel::HIGH,
                        "Convert to FP16"))};
            }
            return instructions;
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<CvtFp8ToF16Single>(*this);
        }
    };

    // Arch-neutral in-place packed fp8->f16 convert (LocalRead lrvwTile==2/4/8).
    // One VGPR is converted in place; lrvwTile 4/8 just emit several of these.
    //   * HasCvtScalePkFP8toF16 -> v_cvt_scalef32_pk_f16_fp8 (scale=1.0, op_sel=sfOpSel)
    //   * HasCvtPkFP8toF16      -> v_cvt_pk_f16_fp8 (op_sel [0])
    //   * otherwise           -> fp8->f32 (low) then f32->f16 (lo/hi) via cvtTemp
    // `sfOpSel` is the op_sel for the sf32 path: empty => no VOP3P modifier
    // (matches lrvwTile 4/8), [0,0,0,0] => explicit op_sel (matches lrvwTile 2).
    struct CvtFp8ToF16PkInplace : public CompositeInstruction
    {
        std::shared_ptr<Container> cvtTemp;
        std::vector<int>           sfOpSel;

        CvtFp8ToF16PkInplace(const std::shared_ptr<Container>& dst,
                             const std::shared_ptr<Container>&  cvtTemp,
                             const std::vector<int>&            sfOpSel = {},
                             const std::string&                 comment = "")
            : CompositeInstruction(InstType::INST_CVT, dst, {}, comment)
            , cvtTemp(cvtTemp)
            , sfOpSel(sfOpSel)
        {
            setInst("cvt_fp8_to_f16_pk_inplace");
        }

        CvtFp8ToF16PkInplace(const CvtFp8ToF16PkInplace& other)
            : CompositeInstruction(other)
            , cvtTemp(other.cvtTemp)
            , sfOpSel(other.sfOpSel)
        {
        }

        std::vector<std::shared_ptr<Instruction>> setupInstructions() const override
        {
            std::vector<std::shared_ptr<Instruction>> instructions;
            auto dstReg = std::dynamic_pointer_cast<RegisterContainer>(dst);

            if(capOrDefault(getAsmCaps(), "HasCvtScalePkFP8toF16"))
            {
                std::optional<VOP3PModifiers> vop = std::nullopt;
                if(!sfOpSel.empty())
                {
                    VOP3PModifiers m;
                    m.op_sel = sfOpSel;
                    vop      = m;
                }
                instructions = {std::make_shared<VCvtScalePkFP8toF16>(
                    dstReg, dst, InstructionInput(0x3f800000), std::nullopt, vop,
                    "convert F8 to F16")};
            }
            else if(capOrDefault(getAsmCaps(), "HasCvtPkFP8toF16"))
            {
                VOP3PModifiers vop;
                vop.op_sel   = std::vector<int>{0};
                instructions = {std::make_shared<VCvtPkFP8toF16>(
                    dstReg, dst, std::nullopt, vop, "convert F8 to F16")};
            }
            else
            {
                auto cvtTempReg = std::dynamic_pointer_cast<RegisterContainer>(cvtTemp);
                auto [tmpLo, tmpHi]         = splitCvtTemp(cvtTempReg);
                InstructionInput dstInput   = dst;
                InstructionInput tmpLoInput = std::static_pointer_cast<Container>(tmpLo);
                InstructionInput tmpHiInput = std::static_pointer_cast<Container>(tmpHi);
                instructions                = {
                    std::dynamic_pointer_cast<Instruction>(
                        ECvtPkFP8toF32(cvtTempReg, dstInput, HighBitSel::LOW, "convert to F32")),
                    std::dynamic_pointer_cast<Instruction>(
                        ECvtF32toF16(dstReg, tmpLoInput, HighBitSel::LOW, "Convert to FP16")),
                    std::dynamic_pointer_cast<Instruction>(
                        ECvtF32toF16(dstReg, tmpHiInput, HighBitSel::HIGH, "Convert to FP16"))};
            }
            return instructions;
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<CvtFp8ToF16PkInplace>(*this);
        }
    };

    // Architecture-neutral "copy the first active lane of a VGPR into an SGPR,
    // honoring the CDNA cross-lane wait-state" pseudo instruction. The front-end
    // (KernelWriterAssembly.lwaFirstOffset) emits this single op without branching
    // on asm caps; whether an explicit s_nop ("1 wait states required before
    // reading vgpr by lane") must precede the v_readfirstlane_b32 is decided here,
    // in setupInstructions(), from archCaps -- expanded in the rocisa lowering
    // (rocIsaPass' compositeToInstruction), not hand-placed by the writer. The
    // predicate is EXACTLY develop's original condition (bare CrosslaneWait): on CDNA
    // (gfx9, CrosslaneWait set) the cross-lane read is not hardware-interlocked
    // against its VGPR producer, so the s_nop guards it; on gfx12+ (incl. gfx1250)
    // CrosslaneWait is false (the scoreboard interlocks the dependency) so the s_nop
    // is omitted. Same W3 hazard family / same bare-cap predicate as TransOpWait /
    // SDWAWait: the arch decision lives in lowering, not the writer.
    struct VReadfirstlaneB32Crosslane : public CompositeInstruction
    {
        VReadfirstlaneB32Crosslane(const std::shared_ptr<Container>& dst,
                                   const std::shared_ptr<Container>& src,
                                   const std::string&                comment = "")
            : CompositeInstruction(InstType::INST_B32, dst, {InstructionInput(src)}, comment)
        {
            setInst("readfirstlane_b32_crosslane");
        }

        VReadfirstlaneB32Crosslane(const VReadfirstlaneB32Crosslane& other)
            : CompositeInstruction(other)
        {
        }

        // The source VGPR is carried in the base `srcs` (not a private member) so the
        // StinkyTofu converter (createLogicalFromRocisa -> fillLogicalOperands, which
        // reads getSrcParams()) sees it and the parallel logical composite
        // (CompositeInstructionLoweringPass) can rebuild v_readfirstlane_b32 with the
        // right operand -- same convention as SAddU64 / VAddNCU64.
        std::vector<std::shared_ptr<Instruction>> setupInstructions() const override
        {
            std::vector<std::shared_ptr<Instruction>> instructions;
            if(capOrDefault(getArchCaps(), "CrosslaneWait"))
            {
                instructions.push_back(std::make_shared<SNop>(
                    0, "1 wait states required before reading vgpr by lane"));
            }
            instructions.push_back(std::make_shared<VReadfirstlaneB32>(dst, srcs[0], comment));
            return instructions;
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<VReadfirstlaneB32Crosslane>(*this);
        }
    };

    // Architecture-neutral CDNA cross-lane wait-state pseudo (W3 CrosslaneWait
    // family, site 3). This is the *lone retrospective* wait with NO adjacent
    // v_readfirstlane_b32 to fold into VReadfirstlaneB32Crosslane: in the
    // StoreSwapAddr block the first consumer (s_add_u32) reads the SGPR that the
    // prior block's cross-lane read produced, and on CDNA that cross-lane read
    // needs an s_nop ahead of it. The front-end (KernelWriterAssembly.lwaFirstOffset)
    // emits this single op WITHOUT branching on asm caps; whether the s_nop is
    // actually needed is decided here from archCaps -- expanded in the rocisa
    // lowering (rocIsaPass' compositeToInstruction), not hand-placed by the writer.
    // The predicate is EXACTLY develop's original condition (bare CrosslaneWait):
    // gfx9 (CrosslaneWait set) -> one s_nop; gfx12+ (incl. gfx1250, CrosslaneWait
    // false) -> nothing (empty expansion). Same W3 hazard family / same bare-cap
    // predicate as VReadfirstlaneB32Crosslane -- it just carries no payload
    // instruction of its own.
    //
    // Dual-wired into the StinkyTofu logical path (logical opcode + isComposite +
    // an empty expand case), mirroring VReadfirstlaneB32Crosslane. Its gfx1250
    // expansion is EMPTY; CompositeInstructionLoweringPass represents that via its
    // "empty expansion = delete composite" state, so the composite is removed
    // cleanly rather than aborting in ToStinkyAsmPass. gfx1250 never actually builds
    // this anyway -- it does not take the DirectToLds LocalWriteUseSgpr path (uses
    // TDM) and CrosslaneWait is false -- so the logical expand case is a defensive
    // seam that never executes today; it keeps the whole W3 family uniformly
    // dual-wired.
    struct SNopCrosslaneWait : public CompositeInstruction
    {
        SNopCrosslaneWait(const std::string& comment = "")
            : CompositeInstruction(InstType::INST_NOTYPE, nullptr, {}, comment)
        {
            setInst("s_nop_crosslane_wait");
        }

        SNopCrosslaneWait(const SNopCrosslaneWait& other)
            : CompositeInstruction(other)
        {
        }

        std::vector<InstructionInput> getParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {};
        }

        std::vector<std::shared_ptr<Instruction>> setupInstructions() const override
        {
            std::vector<std::shared_ptr<Instruction>> instructions;
            if(capOrDefault(getArchCaps(), "CrosslaneWait"))
            {
                instructions.push_back(std::make_shared<SNop>(0, "1 wait states"));
            }
            return instructions;
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SNopCrosslaneWait>(*this);
        }
    };

    // Payload-free transcendental-op wait pseudo. A transcendental (v_exp/v_rcp/...)
    // needs a following "s_nop 0 // 1 wait states" before its result is read on every
    // arch whose TransOpWait cap is set (gfx9 and gfx12, incl. gfx1250/gfx1251).
    // Sinking the wait here lets the writer emit one arch-neutral composite instead of
    // an `if archCaps` branch. The predicate is EXACTLY develop's original condition
    // (bare TransOpWait): the migration must stay byte-identical to develop, and not
    // every TransOpWait call site has a delay-alu TRANS32_DEP backstop (softmax's
    // exp/rcp waits in _extops/softmax_generator.py run no insertDelayAlu pass), so we
    // keep the s_nop on HasSchedMode archs rather than relying on the scoreboard.
    // Mirror of SNopCrosslaneWait, with the TransOpWait cap predicate. TransOpWait set
    // -> [s_nop]; otherwise -> [] (which the logical CompositeInstructionLoweringPass
    // deletes). On gfx1250 (TransOpWait set) both the rocisa lazy path and the
    // StinkyTofu logical path emit the s_nop so the two stay byte-identical.
    struct SNopTransOpWait : public CompositeInstruction
    {
        SNopTransOpWait(const std::string& comment = "")
            : CompositeInstruction(InstType::INST_NOTYPE, nullptr, {}, comment)
        {
            setInst("s_nop_transop_wait");
        }

        SNopTransOpWait(const SNopTransOpWait& other)
            : CompositeInstruction(other)
        {
        }

        std::vector<InstructionInput> getParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {};
        }

        std::vector<std::shared_ptr<Instruction>> setupInstructions() const override
        {
            std::vector<std::shared_ptr<Instruction>> instructions;
            if(capOrDefault(getArchCaps(), "TransOpWait"))
            {
                instructions.push_back(std::make_shared<SNop>(0, "1 wait states"));
            }
            return instructions;
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SNopTransOpWait>(*this);
        }
    };

    // Payload-free SDWA wait pseudo. On CDNA (gfx9) an SDWA write->read is not
    // hardware-interlocked, so the int8 byte/word pack (PackData_INT8) needs a
    // following "s_nop 0 // 1 wait states" after its SDWA v_or_b32. Sinking the wait
    // here lets PackData emit one arch-neutral composite instead of an `if archCaps`
    // branch. The predicate is EXACTLY develop's original condition (bare SDWAWait):
    // the migration must stay byte-identical to develop, so even though gfx1250 has
    // NoSDWA (plain v_or path, no SDWA op emitted) and the s_nop guards a hazard that
    // no longer exists there, we still emit it wherever SDWAWait is set rather than
    // second-guessing develop's output. Mirror of SNopTransOpWait, with the SDWAWait
    // cap predicate. SDWAWait set -> [s_nop]; otherwise -> [] (which the logical
    // CompositeInstructionLoweringPass deletes). On gfx1250 (SDWAWait set) both the
    // rocisa lazy path and the StinkyTofu logical path emit the s_nop so the two stay
    // byte-identical.
    struct SNopSdwaWait : public CompositeInstruction
    {
        SNopSdwaWait(const std::string& comment = "")
            : CompositeInstruction(InstType::INST_NOTYPE, nullptr, {}, comment)
        {
            setInst("s_nop_sdwa_wait");
        }

        SNopSdwaWait(const SNopSdwaWait& other)
            : CompositeInstruction(other)
        {
        }

        std::vector<InstructionInput> getParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {};
        }

        std::vector<std::shared_ptr<Instruction>> setupInstructions() const override
        {
            std::vector<std::shared_ptr<Instruction>> instructions;
            if(capOrDefault(getArchCaps(), "SDWAWait"))
            {
                instructions.push_back(std::make_shared<SNop>(0, "1 wait states"));
            }
            return instructions;
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SNopSdwaWait>(*this);
        }
    };
} // namespace rocisa
