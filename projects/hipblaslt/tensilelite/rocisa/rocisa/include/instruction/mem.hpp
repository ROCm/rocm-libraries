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
#include "instruction/instruction.hpp"

#include <algorithm>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

namespace rocisa
{
    struct ReadWriteInstruction : public Instruction
    {
        enum class RWType
        {
            RW_TYPE0 = 1,
            RW_TYPE1 = 2
        };

        RWType rwType;

        ReadWriteInstruction(InstType instType, RWType rwType, const std::string& comment = "")
            : Instruction(instType, comment)
            , rwType(rwType)
        {
        }

        ReadWriteInstruction(const ReadWriteInstruction& other)
            : Instruction(other)
            , rwType(other.rwType)
        {
        }

        virtual std::string typeConvert() const
        {
            std::string kStr;
            auto        isa = kernel().isaVersion;
            if(rwType == RWType::RW_TYPE0)
            {
                switch(instType)
                {
                case InstType::INST_U16:
                    kStr = isa[0] < 11 ? "ushort" : "u16";
                    break;
                case InstType::INST_B8:
                    kStr = isa[0] < 11 ? "byte" : "b8";
                    break;
                case InstType::INST_U8:
                    kStr = isa[0] < 11 ? "ubyte" : "u8";
                    break;
                case InstType::INST_B16:
                    kStr = isa[0] < 11 ? "short" : "b16";
                    break;
                case InstType::INST_B32:
                    kStr = isa[0] < 11 ? "dword" : "b32";
                    break;
                case InstType::INST_B64:
                    kStr = isa[0] < 11 ? "dwordx2" : "b64";
                    break;
                case InstType::INST_B96:
                    kStr = isa[0] < 11 ? "dwordx3" : "b96";
                    break;
                case InstType::INST_B128:
                    kStr = isa[0] < 11 ? "dwordx4" : "b128";
                    break;
                case InstType::INST_B256:
                    kStr = isa[0] < 11 ? "dwordx8" : "b256";
                    break;
                case InstType::INST_B512:
                    kStr = isa[0] < 11 ? "dwordx16" : "b512";
                    break;
                case InstType::INST_D16_U8:
                    kStr = isa[0] < 11 ? "ubyte_d16" : "d16_u8";
                    break;
                case InstType::INST_D16_HI_U8:
                    kStr = isa[0] < 11 ? "ubyte_d16_hi" : "d16_hi_u8";
                    break;
                case InstType::INST_D16_HI_B8:
                    kStr = isa[0] < 11 ? "byte_d16_hi" : "d16_hi_b8";
                    break;
                case InstType::INST_D16_B16:
                    kStr = isa[0] < 11 ? "short_d16" : "d16_b16";
                    break;
                case InstType::INST_D16_HI_B16:
                    kStr = isa[0] < 11 ? "short_d16_hi" : "d16_hi_b16";
                    break;
                case InstType::INST_TR8_B64:
                    // All gfx12 (RDNA4 12.0/12.1 and CDNA5 gfx1250 12.5+) accept
                    // "tr_b64" as a compatibility alias (same encoding as the
                    // gfx1250 canonical "tr8_b64"; amdclang normalizes on disasm).
                    kStr = isa < std::array<int, 3>{13, 0, 0} ? "tr_b64" : "";
                    break;
                case InstType::INST_TR16_B128:
                    kStr = isa < std::array<int, 3>{13, 0, 0} ? "tr_b128" : "";
                    break;
                default:
                    break;
                }
            }
            return kStr;
        }

        std::string preStr() const override
        {
            return instStr + typeConvert();
        }

        static int issueLatency()
        {
            // In Quad-Cycle
            return 1;
        }

        int getIssueLatency() const override
        {
            return issueLatency();
        }
    };

    struct GlobalReadInstruction : public ReadWriteInstruction
    {
        std::shared_ptr<Container> dst;

        GlobalReadInstruction(InstType                          instType,
                              const std::shared_ptr<Container>& dst,
                              const std::string&                comment = "")
            : ReadWriteInstruction(instType, RWType::RW_TYPE0, comment)
            , dst(dst)
        {
        }

        GlobalReadInstruction(const GlobalReadInstruction& other)
            : ReadWriteInstruction(other)
            , dst(other.dst ? other.dst->clone() : nullptr)
        {
        }
    };

    struct FLATReadInstruction : public GlobalReadInstruction
    {
        std::shared_ptr<Container>   vaddr;
        std::optional<FLATModifiers> flat;

        FLATReadInstruction(InstType                          instType,
                            const std::shared_ptr<Container>& dst,
                            const std::shared_ptr<Container>& vaddr,
                            std::optional<FLATModifiers>      flat    = std::nullopt,
                            const std::string&                comment = "")
            : GlobalReadInstruction(instType, dst, comment)
            , vaddr(vaddr)
            , flat(flat)
        {
            instStr = "flat_load_";
        }

        FLATReadInstruction(const FLATReadInstruction& other)
            : GlobalReadInstruction(other)
            , vaddr(other.vaddr ? other.vaddr->clone() : nullptr)
            , flat(other.flat)
        {
        }

        size_t getParamCount() const
        {
            return 2;
        }

        template <typename Visitor>
        void forEachParam(Visitor&& visit) const
        {
            visit(dst);
            visit(vaddr);
        }

        std::vector<InstructionInput> getParams() const final
        {
            std::vector<InstructionInput> params;
            params.reserve(getParamCount());
            forEachParam([&](const auto& param) { params.emplace_back(param); });
            return params;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {dst};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {vaddr};
        }

        virtual std::string getArgStr() const
        {
            return dst->toString() + ", " + vaddr->toString();
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            if(flat)
            {
                kStr += flat->toString();
            }
            kStr = formatWithComment(kStr);
            setMsb(kStr, {vaddr}, dst);
            return kStr;
        }
    };

    struct GLOBALLoadInstruction : public GlobalReadInstruction
    {
        std::shared_ptr<Container>     vaddr;
        std::shared_ptr<Container>     saddr;
        std::optional<GLOBALModifiers> modifier;

        GLOBALLoadInstruction(InstType                          instType,
                              const std::shared_ptr<Container>& dst,
                              const std::shared_ptr<Container>& vaddr,
                              const std::shared_ptr<Container>& saddr,
                              std::optional<GLOBALModifiers>    modifier = std::nullopt,
                              const std::string&                comment  = "")
            : GlobalReadInstruction(instType, dst, comment)
            , vaddr(vaddr)
            , saddr(saddr)
            , modifier(modifier)
        {
            instStr = "global_load_";
        }

        GLOBALLoadInstruction(const GLOBALLoadInstruction& other)
            : GlobalReadInstruction(other)
            , vaddr(other.vaddr ? other.vaddr->clone() : nullptr)
            , saddr(other.saddr ? other.saddr->clone() : nullptr)
            , modifier(other.modifier)
        {
        }

        size_t getParamCount() const
        {
            return 3;
        }

        template <typename Visitor>
        void forEachParam(Visitor&& visit) const
        {
            visit(dst);
            visit(vaddr);
            visit(saddr);
        }

        std::vector<InstructionInput> getParams() const final
        {
            std::vector<InstructionInput> params;
            params.reserve(getParamCount());
            forEachParam([&](const auto& param) { params.emplace_back(param); });
            return params;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {dst};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {vaddr, saddr};
        }

        virtual std::string getArgStr() const
        {
            return dst->toString() + ", " + vaddr->toString() + ", " + saddr->toString();
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            if(modifier)
            {
                kStr += modifier->toString();
            }
            return formatWithComment(kStr);
        }
    };

    /// Returns true when vaddr is the MUBUF "off" keyword.
    inline bool isOffVAddr(const std::shared_ptr<Container>& vaddr)
    {
        if(auto* regCont = dynamic_cast<const RegisterContainer*>(vaddr.get()))
        {
            return regCont->isOff;
        }
        return false;
    }

    struct MUBUFReadInstruction : public GlobalReadInstruction
    {
        std::shared_ptr<Container>    vaddr;
        std::shared_ptr<Container>    saddr;
        InstructionInput              soffset;
        std::optional<MUBUFModifiers> mubuf;

        MUBUFReadInstruction(InstType                          instType,
                             const std::shared_ptr<Container>& dst,
                             const std::shared_ptr<Container>& vaddr,
                             const std::shared_ptr<Container>& saddr,
                             const InstructionInput&           soffset,
                             std::optional<MUBUFModifiers>     mubuf   = std::nullopt,
                             const std::string&                comment = "")
            : GlobalReadInstruction(instType, dst, comment)
            , vaddr(vaddr)
            , saddr(saddr)
            , soffset(soffset)
            , mubuf(mubuf)
        {
            instStr = "buffer_load_";
        }

        MUBUFReadInstruction(const MUBUFReadInstruction& other)
            : GlobalReadInstruction(other)
            , vaddr(other.vaddr ? other.vaddr->clone() : nullptr)
            , saddr(other.saddr ? other.saddr->clone() : nullptr)
            , soffset(copyInstructionInput(other.soffset))
            , mubuf(other.mubuf)
        {
        }

        size_t getParamCount() const
        {
            return 4;
        }

        template <typename Visitor>
        void forEachParam(Visitor&& visit) const
        {
            visit(dst);
            visit(vaddr);
            visit(saddr);
            visit(soffset);
        }

        std::vector<InstructionInput> getParams() const final
        {
            std::vector<InstructionInput> params;
            params.reserve(getParamCount());
            forEachParam([&](const auto& param) { params.emplace_back(param); });
            return params;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {dst};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {vaddr, saddr, soffset};
        }

        std::string getArgStr() const
        {
            std::string dstStr     = dst ? dst->toString() + ", " : "";
            auto        soffsetStr = InstructionInputToString(soffset);
            if(capOrDefault(getAsmCaps(), "HasMUBUFConst"))
            {
                return dstStr + vaddr->toString() + ", " + saddr->toString() + ", " + soffsetStr;
            }
            else
            {
                if(soffsetStr == "0")
                {
                    return dstStr + vaddr->toString() + ", " + saddr->toString() + ", null";
                }
                else
                {
                    return dstStr + vaddr->toString() + ", " + saddr->toString() + ", "
                           + soffsetStr;
                }
            }
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            if(mubuf)
            {
                kStr += mubuf->toString();
            }
            if((!mubuf || !mubuf->offen) && !isOffVAddr(vaddr))
            {
                kStr += " offen offset:0";
            }
            kStr = formatWithComment(kStr);
            setMsb(kStr, {vaddr}, dst);
            return kStr;
        }
    };

    struct AtomicReadWriteInstruction : public ReadWriteInstruction
    {
        std::shared_ptr<Container>   dst;
        std::shared_ptr<Container>   base;
        InstructionInput             soffset;
        std::optional<SMEMModifiers> smem;

        AtomicReadWriteInstruction(InstType                          instType,
                                   const std::shared_ptr<Container>& dst,
                                   const std::shared_ptr<Container>& base,
                                   const InstructionInput&           soffset = 0,
                                   std::optional<SMEMModifiers>      smem    = std::nullopt,
                                   const std::string&                comment = "")
            : ReadWriteInstruction(instType, RWType::RW_TYPE1, comment)
            , dst(dst)
            , base(base)
            , soffset(soffset)
            , smem(smem)
        {
        }

        AtomicReadWriteInstruction(const AtomicReadWriteInstruction& other)
            : ReadWriteInstruction(other)
            , dst(other.dst ? other.dst->clone() : nullptr)
            , base(other.base ? other.base->clone() : nullptr)
            , soffset(copyInstructionInput(other.soffset))
            , smem(other.smem)
        {
        }

        std::vector<InstructionInput> getParams() const override
        {
            return {dst, base, soffset};
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {dst};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {base, soffset};
        }

        virtual std::string getArgStr() const
        {
            return dst->toString() + ", " + base->toString() + ", "
                   + InstructionInputToString(soffset);
        }

        std::string toString() const override
        {
            std::string kStr = preStr() + " " + getArgStr();
            if(smem)
            {
                kStr += smem->toString();
            }
            return formatWithComment(kStr);
        }
    };

    struct SMemAtomicIncInstruction : public AtomicReadWriteInstruction
    {
        using AtomicReadWriteInstruction::AtomicReadWriteInstruction;

        SMemAtomicIncInstruction(InstType                          instType,
                                 const std::shared_ptr<Container>& dst,
                                 const std::shared_ptr<Container>& base,
                                 const InstructionInput&           soffset,
                                 std::optional<SMEMModifiers>      smem    = std::nullopt,
                                 const std::string&                comment = "")
            : AtomicReadWriteInstruction(instType, dst, base, soffset, smem, comment)
        {
            instStr = "s_atomic_inc";
        }
    };

    struct SMemAtomicDecInstruction : public AtomicReadWriteInstruction
    {
        SMemAtomicDecInstruction(InstType                          instType,
                                 const std::shared_ptr<Container>& dst,
                                 const std::shared_ptr<Container>& base,
                                 std::optional<SMEMModifiers>      smem    = std::nullopt,
                                 const std::string&                comment = "")
            : AtomicReadWriteInstruction(instType, dst, base, 0, smem, comment)
        {
            instStr = "s_atomic_dec";
        }

        std::vector<InstructionInput> getParams() const override
        {
            return {dst, base};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {base};
        }

        std::string getArgStr() const override
        {
            return dst->toString() + ", " + base->toString();
        }
    };

    struct SMemLoadInstruction : public GlobalReadInstruction
    {
        std::shared_ptr<Container>   base;
        InstructionInput             soffset;
        std::optional<SMEMModifiers> smem;

        SMemLoadInstruction(InstType                          instType,
                            const std::shared_ptr<Container>& dst,
                            const std::shared_ptr<Container>& base,
                            const InstructionInput&           soffset,
                            std::optional<SMEMModifiers>      smem    = std::nullopt,
                            const std::string&                comment = "")
            : GlobalReadInstruction(instType, dst, comment)
            , base(base)
            , soffset(soffset)
            , smem(smem)
        {
            instStr = "s_load_";
        }

        SMemLoadInstruction(const SMemLoadInstruction& other)
            : GlobalReadInstruction(other)
            , base(other.base ? other.base->clone() : nullptr)
            , soffset(copyInstructionInput(other.soffset))
            , smem(other.smem)
        {
        }

        size_t getParamCount() const
        {
            return 3;
        }

        template <typename Visitor>
        void forEachParam(Visitor&& visit) const
        {
            visit(dst);
            visit(base);
            visit(soffset);
        }

        std::vector<InstructionInput> getParams() const final
        {
            std::vector<InstructionInput> params;
            params.reserve(getParamCount());
            forEachParam([&](const auto& param) { params.emplace_back(param); });
            return params;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {dst};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {base, soffset};
        }

        std::string getArgStr() const
        {
            return dst->toString() + ", " + base->toString() + ", "
                   + InstructionInputToString(soffset);
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            if(smem)
            {
                kStr += smem->toString();
            }
            return formatWithComment(kStr);
        }
    };

    struct GlobalWriteInstruction : public ReadWriteInstruction
    {
        std::shared_ptr<Container> srcData;

        GlobalWriteInstruction(InstType                          instType,
                               const std::shared_ptr<Container>& srcData,
                               const std::string&                comment = "")
            : ReadWriteInstruction(instType, RWType::RW_TYPE0, comment)
            , srcData(srcData)
        {
        }

        GlobalWriteInstruction(const GlobalWriteInstruction& other)
            : ReadWriteInstruction(other)
            , srcData(other.srcData ? other.srcData->clone() : nullptr)
        {
        }
    };

    struct SMemStoreInstruction : public GlobalWriteInstruction
    {
        std::shared_ptr<Container>   base;
        InstructionInput             soffset;
        std::optional<SMEMModifiers> smem;

        SMemStoreInstruction(InstType                          instType,
                             const std::shared_ptr<Container>& srcData,
                             const std::shared_ptr<Container>& base,
                             const InstructionInput&           soffset,
                             std::optional<SMEMModifiers>      smem    = std::nullopt,
                             const std::string&                comment = "")
            : GlobalWriteInstruction(instType, srcData, comment)
            , base(base)
            , soffset(soffset)
            , smem(smem)
        {
            instStr = "s_store_";
        }

        SMemStoreInstruction(const SMemStoreInstruction& other)
            : GlobalWriteInstruction(other)
            , base(other.base ? other.base->clone() : nullptr)
            , soffset(copyInstructionInput(other.soffset))
            , smem(other.smem)
        {
        }

        size_t getParamCount() const
        {
            return 3;
        }

        template <typename Visitor>
        void forEachParam(Visitor&& visit) const
        {
            visit(srcData);
            visit(base);
            visit(soffset);
        }

        std::vector<InstructionInput> getParams() const final
        {
            std::vector<InstructionInput> params;
            params.reserve(getParamCount());
            forEachParam([&](const auto& param) { params.emplace_back(param); });
            return params;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {srcData, base, soffset};
        }

        std::string getArgStr() const
        {
            return srcData->toString() + ", " + base->toString() + ", "
                   + InstructionInputToString(soffset);
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            if(smem)
            {
                kStr += smem->toString();
            }
            return formatWithComment(kStr);
        }
    };

    struct FLATStoreInstruction : public GlobalWriteInstruction
    {
        std::shared_ptr<Container>   vaddr;
        std::optional<FLATModifiers> flat;

        FLATStoreInstruction(InstType                          instType,
                             const std::shared_ptr<Container>& vaddr,
                             const std::shared_ptr<Container>& srcData,
                             std::optional<FLATModifiers>      flat    = std::nullopt,
                             const std::string&                comment = "")
            : GlobalWriteInstruction(instType, srcData, comment)
            , vaddr(vaddr)
            , flat(flat)
        {
            instStr = "flat_store_";
        }

        FLATStoreInstruction(const FLATStoreInstruction& other)
            : GlobalWriteInstruction(other)
            , vaddr(other.vaddr ? other.vaddr->clone() : nullptr)
            , flat(other.flat)
        {
        }

        size_t getParamCount() const
        {
            return 2;
        }

        template <typename Visitor>
        void forEachParam(Visitor&& visit) const
        {
            visit(vaddr);
            visit(srcData);
        }

        std::vector<InstructionInput> getParams() const final
        {
            std::vector<InstructionInput> params;
            params.reserve(getParamCount());
            forEachParam([&](const auto& param) { params.emplace_back(param); });
            return params;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {vaddr, srcData};
        }

        virtual std::string getArgStr() const
        {
            return vaddr->toString() + ", " + srcData->toString();
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            if(flat)
            {
                kStr += flat->toString();
            }
            kStr = formatWithComment(kStr);
            setMsb(kStr, {vaddr, srcData}, nullptr);
            return kStr;
        }
    };

    struct MUBUFStoreInstruction : public GlobalWriteInstruction
    {
        std::shared_ptr<Container>    vaddr;
        std::shared_ptr<Container>    saddr;
        InstructionInput              soffset;
        std::optional<MUBUFModifiers> mubuf;

        MUBUFStoreInstruction(InstType                          instType,
                              const std::shared_ptr<Container>& srcData,
                              const std::shared_ptr<Container>& vaddr,
                              const std::shared_ptr<Container>& saddr,
                              const InstructionInput&           soffset,
                              std::optional<MUBUFModifiers>     mubuf   = std::nullopt,
                              const std::string&                comment = "")
            : GlobalWriteInstruction(instType, srcData, comment)
            , vaddr(vaddr)
            , saddr(saddr)
            , soffset(soffset)
            , mubuf(mubuf)
        {
            instStr = "buffer_store_";
        }

        MUBUFStoreInstruction(const MUBUFStoreInstruction& other)
            : GlobalWriteInstruction(other)
            , vaddr(other.vaddr ? other.vaddr->clone() : nullptr)
            , saddr(other.saddr ? other.saddr->clone() : nullptr)
            , soffset(copyInstructionInput(other.soffset))
            , mubuf(other.mubuf)
        {
        }

        size_t getParamCount() const
        {
            return 4;
        }

        template <typename Visitor>
        void forEachParam(Visitor&& visit) const
        {
            visit(srcData);
            visit(vaddr);
            visit(saddr);
            visit(soffset);
        }

        std::vector<InstructionInput> getParams() const final
        {
            std::vector<InstructionInput> params;
            params.reserve(getParamCount());
            forEachParam([&](const auto& param) { params.emplace_back(param); });
            return params;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {srcData, vaddr, saddr, soffset};
        }

        std::string getArgStr() const
        {
            auto soffsetStr = InstructionInputToString(soffset);
            if(capOrDefault(getAsmCaps(), "HasMUBUFConst"))
            {
                return srcData->toString() + ", " + vaddr->toString() + ", " + saddr->toString()
                       + ", " + soffsetStr;
            }
            else
            {
                if(soffsetStr == "0")
                {
                    return srcData->toString() + ", " + vaddr->toString() + ", " + saddr->toString()
                           + ", null";
                }
                else
                {
                    return srcData->toString() + ", " + vaddr->toString() + ", " + saddr->toString()
                           + ", " + soffsetStr;
                }
            }
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            if(mubuf)
            {
                kStr += mubuf->toString();
            }
            if((!mubuf || !mubuf->offen) && !isOffVAddr(vaddr))
            {
                kStr += " offen offset:0";
            }
            kStr = formatWithComment(kStr);
            setMsb(kStr, {vaddr}, srcData);
            return kStr;
        }
    };

    struct LocalReadInstruction : public ReadWriteInstruction
    {
        std::shared_ptr<Container> dst;
        std::shared_ptr<Container> srcs;

        LocalReadInstruction(InstType                          instType,
                             const std::shared_ptr<Container>& dst,
                             const std::shared_ptr<Container>& srcs,
                             const std::string&                comment = "")
            : ReadWriteInstruction(instType, RWType::RW_TYPE1, comment)
            , dst(dst)
            , srcs(srcs)
        {
        }

        LocalReadInstruction(const LocalReadInstruction& other)
            : ReadWriteInstruction(other)
            , dst(other.dst ? other.dst->clone() : nullptr)
            , srcs(other.srcs ? other.srcs->clone() : nullptr)
        {
        }
    };

    struct DSLoadInstruction : public LocalReadInstruction
    {
        std::optional<DSModifiers> ds;

        DSLoadInstruction(InstType                          instType,
                          const std::shared_ptr<Container>& dst,
                          const std::shared_ptr<Container>& srcs,
                          std::optional<DSModifiers>        ds      = std::nullopt,
                          const std::string&                comment = "")
            : LocalReadInstruction(instType, dst, srcs, comment)
            , ds(ds)
        {
        }

        DSLoadInstruction(const DSLoadInstruction& other)
            : LocalReadInstruction(other)
            , ds(other.ds)
        {
        }

        size_t getParamCount() const
        {
            return 2;
        }

        template <typename Visitor>
        void forEachParam(Visitor&& visit) const
        {
            visit(dst);
            visit(srcs);
        }

        std::vector<InstructionInput> getParams() const final
        {
            std::vector<InstructionInput> params;
            params.reserve(getParamCount());
            forEachParam([&](const auto& param) { params.emplace_back(param); });
            return params;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {dst};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {srcs};
        }

        std::string preStr() const override
        {
            if(kernel().isaVersion[0] < 11)
            {
                std::string copy = instStr;
                auto        pos  = copy.find("load");
                if(pos != std::string::npos)
                {
                    copy.replace(pos, 4, "read");
                }
                return copy;
            }
            return instStr;
        }

        std::string getArgStr() const
        {
            return dst->toString() + ", " + srcs->toString();
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            if(ds)
            {
                kStr += ds->toString();
            }
            kStr = formatWithComment(kStr);
            setMsb(kStr, {srcs}, dst);
            return kStr;
        }
    };

    struct LocalWriteInstruction : public ReadWriteInstruction
    {
        std::shared_ptr<Container> dstAddr;
        std::shared_ptr<Container> src0;
        std::shared_ptr<Container> src1;

        LocalWriteInstruction(InstType                          instType,
                              const std::shared_ptr<Container>& dstAddr,
                              const std::shared_ptr<Container>& src0,
                              const std::shared_ptr<Container>& src1,
                              const std::string&                comment = "")
            : ReadWriteInstruction(instType, RWType::RW_TYPE1, comment)
            , dstAddr(dstAddr)
            , src0(src0)
            , src1(src1)
        {
        }

        LocalWriteInstruction(const LocalWriteInstruction& other)
            : ReadWriteInstruction(other)
            , dstAddr(other.dstAddr ? other.dstAddr->clone() : nullptr)
            , src0(other.src0 ? other.src0->clone() : nullptr)
            , src1(other.src1 ? other.src1->clone() : nullptr)
        {
        }
    };

    struct DSStoreInstruction : public LocalWriteInstruction
    {
        std::optional<DSModifiers> ds;

        DSStoreInstruction(InstType                          instType,
                           const std::shared_ptr<Container>& dstAddr,
                           const std::shared_ptr<Container>& src0,
                           const std::shared_ptr<Container>& src1,
                           std::optional<DSModifiers>        ds      = std::nullopt,
                           const std::string&                comment = "")
            : LocalWriteInstruction(instType, dstAddr, src0, src1, comment)
            , ds(ds)
        {
        }

        DSStoreInstruction(const DSStoreInstruction& other)
            : LocalWriteInstruction(other)
            , ds(other.ds)
        {
        }

        // TODO: Not returning ds
        size_t getParamCount() const
        {
            return 3;
        }

        template <typename Visitor>
        void forEachParam(Visitor&& visit) const
        {
            visit(dstAddr);
            visit(src0);
            visit(src1);
        }

        std::vector<InstructionInput> getParams() const final
        {
            std::vector<InstructionInput> params;
            params.reserve(getParamCount());
            forEachParam([&](const auto& param) { params.emplace_back(param); });
            return params;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {dstAddr, src0, src1};
        }

        std::string preStr() const override
        {
            if(kernel().isaVersion[0] < 11)
            {
                std::string copy = instStr;
                auto        pos  = copy.find("store");
                if(pos != std::string::npos)
                {
                    copy.replace(pos, 5, "write");
                }
                return copy;
            }
            return instStr;
        }

        std::string getArgStr() const
        {
            std::string kStr = dstAddr->toString() + ", " + src0->toString();
            if(src1)
            {
                kStr += ", " + src1->toString();
            }
            return kStr;
        }

        virtual const std::vector<InstructionInput> getMsbSrcParams() const
        {
            return {dstAddr, src0, src1};
        }

        virtual const std::shared_ptr<Container> getMsbDstParam() const
        {
            return {};
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            if(ds)
            {
                kStr += ds->toString();
            }
            kStr = formatWithComment(kStr);
            setMsb(kStr, getMsbSrcParams(), getMsbDstParam());
            return kStr;
        }
    };

    struct BufferLoadU8 : public MUBUFReadInstruction
    {
        BufferLoadU8(const std::shared_ptr<RegisterContainer>& dst,
                     const std::shared_ptr<RegisterContainer>& vaddr,
                     const std::shared_ptr<RegisterContainer>& saddr,
                     const InstructionInput&                   soffset,
                     std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                     const std::string&                        comment = "")
            : MUBUFReadInstruction(InstType::INST_U8, dst, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferLoadU8(const BufferLoadU8& other)
            : MUBUFReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferLoadU8>(*this);
        }
    };

    struct BufferLoadD16HIU8 : public MUBUFReadInstruction
    {
        BufferLoadD16HIU8(const std::shared_ptr<RegisterContainer>& dst,
                          const std::shared_ptr<RegisterContainer>& vaddr,
                          const std::shared_ptr<RegisterContainer>& saddr,
                          const InstructionInput&                   soffset,
                          std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                          const std::string&                        comment = "")
            : MUBUFReadInstruction(
                InstType::INST_D16_HI_U8, dst, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferLoadD16HIU8(const BufferLoadD16HIU8& other)
            : MUBUFReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferLoadD16HIU8>(*this);
        }
    };

    struct BufferLoadD16U8 : public MUBUFReadInstruction
    {
        BufferLoadD16U8(const std::shared_ptr<RegisterContainer>& dst,
                        const std::shared_ptr<RegisterContainer>& vaddr,
                        const std::shared_ptr<RegisterContainer>& saddr,
                        const InstructionInput&                   soffset,
                        std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                        const std::string&                        comment = "")
            : MUBUFReadInstruction(
                InstType::INST_D16_U8, dst, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferLoadD16U8(const BufferLoadD16U8& other)
            : MUBUFReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferLoadD16U8>(*this);
        }
    };

    struct BufferLoadD16HIB16 : public MUBUFReadInstruction
    {
        BufferLoadD16HIB16(const std::shared_ptr<RegisterContainer>& dst,
                           const std::shared_ptr<RegisterContainer>& vaddr,
                           const std::shared_ptr<RegisterContainer>& saddr,
                           const InstructionInput&                   soffset,
                           std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                           const std::string&                        comment = "")
            : MUBUFReadInstruction(
                InstType::INST_D16_HI_B16, dst, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferLoadD16HIB16(const BufferLoadD16HIB16& other)
            : MUBUFReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferLoadD16HIB16>(*this);
        }
    };

    struct BufferLoadD16B16 : public MUBUFReadInstruction
    {
        BufferLoadD16B16(const std::shared_ptr<RegisterContainer>& dst,
                         const std::shared_ptr<RegisterContainer>& vaddr,
                         const std::shared_ptr<RegisterContainer>& saddr,
                         const InstructionInput&                   soffset,
                         std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                         const std::string&                        comment = "")
            : MUBUFReadInstruction(
                InstType::INST_D16_B16, dst, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferLoadD16B16(const BufferLoadD16B16& other)
            : MUBUFReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferLoadD16B16>(*this);
        }
    };

    struct BufferLoadB16 : public MUBUFReadInstruction
    {
        BufferLoadB16(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& vaddr,
                      const std::shared_ptr<RegisterContainer>& saddr,
                      const InstructionInput&                   soffset,
                      std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                      const std::string&                        comment = "")
            : MUBUFReadInstruction(InstType::INST_B16, dst, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferLoadB16(const BufferLoadB16& other)
            : MUBUFReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferLoadB16>(*this);
        }
    };

    struct BufferLoadU16 : public MUBUFReadInstruction
    {
        BufferLoadU16(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& vaddr,
                      const std::shared_ptr<RegisterContainer>& saddr,
                      const InstructionInput&                   soffset,
                      std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                      const std::string&                        comment = "")
            : MUBUFReadInstruction(InstType::INST_U16, dst, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferLoadU16(const BufferLoadU16& other)
            : MUBUFReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferLoadU16>(*this);
        }
    };

    struct BufferLoadB32 : public MUBUFReadInstruction
    {
        BufferLoadB32(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& vaddr,
                      const std::shared_ptr<RegisterContainer>& saddr,
                      const InstructionInput&                   soffset,
                      std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                      const std::string&                        comment = "")
            : MUBUFReadInstruction(InstType::INST_B32, dst, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferLoadB32(const BufferLoadB32& other)
            : MUBUFReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferLoadB32>(*this);
        }
    };

    struct BufferLoadB64 : public MUBUFReadInstruction
    {
        BufferLoadB64(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& vaddr,
                      const std::shared_ptr<RegisterContainer>& saddr,
                      const InstructionInput&                   soffset,
                      std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                      const std::string&                        comment = "")
            : MUBUFReadInstruction(InstType::INST_B64, dst, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferLoadB64(const BufferLoadB64& other)
            : MUBUFReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferLoadB64>(*this);
        }
    };

    struct BufferLoadB96 : public MUBUFReadInstruction
    {
        BufferLoadB96(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& vaddr,
                      const std::shared_ptr<RegisterContainer>& saddr,
                      const InstructionInput&                   soffset,
                      std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                      const std::string&                        comment = "")
            : MUBUFReadInstruction(InstType::INST_B96, dst, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferLoadB96(const BufferLoadB96& other)
            : MUBUFReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferLoadB96>(*this);
        }
    };

    struct BufferLoadB128 : public MUBUFReadInstruction
    {
        BufferLoadB128(const std::shared_ptr<RegisterContainer>& dst,
                       const std::shared_ptr<RegisterContainer>& vaddr,
                       const std::shared_ptr<RegisterContainer>& saddr,
                       const InstructionInput&                   soffset,
                       std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                       const std::string&                        comment = "")
            : MUBUFReadInstruction(InstType::INST_B128, dst, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferLoadB128(const BufferLoadB128& other)
            : MUBUFReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferLoadB128>(*this);
        }
    };

    struct BufferLoadB192 : public MUBUFReadInstruction
    {
        BufferLoadB192(const std::shared_ptr<RegisterContainer>& dst,
                       const std::shared_ptr<RegisterContainer>& vaddr,
                       const std::shared_ptr<RegisterContainer>& saddr,
                       const InstructionInput&                   soffset,
                       std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                       const std::string&                        comment = "")
            : MUBUFReadInstruction(InstType::INST_B192, dst, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferLoadB192(const BufferLoadB192& other)
            : MUBUFReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferLoadB192>(*this);
        }
    };

    struct FlatLoadD16HIU8 : public FLATReadInstruction
    {
        FlatLoadD16HIU8(const std::shared_ptr<RegisterContainer>& dst,
                        const std::shared_ptr<RegisterContainer>& vaddr,
                        std::optional<FLATModifiers>              flat    = std::nullopt,
                        const std::string&                        comment = "")
            : FLATReadInstruction(InstType::INST_D16_HI_U8, dst, vaddr, flat, comment)
        {
        }

        FlatLoadD16HIU8(const FlatLoadD16HIU8& other)
            : FLATReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatLoadD16HIU8>(*this);
        }
    };

    struct FlatLoadD16U8 : public FLATReadInstruction
    {
        FlatLoadD16U8(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& vaddr,
                      std::optional<FLATModifiers>              flat    = std::nullopt,
                      const std::string&                        comment = "")
            : FLATReadInstruction(InstType::INST_D16_U8, dst, vaddr, flat, comment)
        {
        }

        FlatLoadD16U8(const FlatLoadD16U8& other)
            : FLATReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatLoadD16U8>(*this);
        }
    };

    struct FlatLoadD16HIB16 : public FLATReadInstruction
    {
        FlatLoadD16HIB16(const std::shared_ptr<RegisterContainer>& dst,
                         const std::shared_ptr<RegisterContainer>& vaddr,
                         std::optional<FLATModifiers>              flat    = std::nullopt,
                         const std::string&                        comment = "")
            : FLATReadInstruction(InstType::INST_D16_HI_B16, dst, vaddr, flat, comment)
        {
        }

        FlatLoadD16HIB16(const FlatLoadD16HIB16& other)
            : FLATReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatLoadD16HIB16>(*this);
        }
    };

    struct FlatLoadD16B16 : public FLATReadInstruction
    {
        FlatLoadD16B16(const std::shared_ptr<RegisterContainer>& dst,
                       const std::shared_ptr<RegisterContainer>& vaddr,
                       std::optional<FLATModifiers>              flat    = std::nullopt,
                       const std::string&                        comment = "")
            : FLATReadInstruction(InstType::INST_D16_B16, dst, vaddr, flat, comment)
        {
        }

        FlatLoadD16B16(const FlatLoadD16B16& other)
            : FLATReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatLoadD16B16>(*this);
        }
    };

    struct FlatLoadB32 : public FLATReadInstruction
    {
        FlatLoadB32(const std::shared_ptr<RegisterContainer>& dst,
                    const std::shared_ptr<RegisterContainer>& vaddr,
                    std::optional<FLATModifiers>              flat    = std::nullopt,
                    const std::string&                        comment = "")
            : FLATReadInstruction(InstType::INST_B32, dst, vaddr, flat, comment)
        {
        }

        FlatLoadB32(const FlatLoadB32& other)
            : FLATReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatLoadB32>(*this);
        }
    };

    struct FlatLoadB64 : public FLATReadInstruction
    {
        FlatLoadB64(const std::shared_ptr<RegisterContainer>& dst,
                    const std::shared_ptr<RegisterContainer>& vaddr,
                    std::optional<FLATModifiers>              flat    = std::nullopt,
                    const std::string&                        comment = "")
            : FLATReadInstruction(InstType::INST_B64, dst, vaddr, flat, comment)
        {
        }

        FlatLoadB64(const FlatLoadB64& other)
            : FLATReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatLoadB64>(*this);
        }
    };

    struct FlatLoadB128 : public FLATReadInstruction
    {
        FlatLoadB128(const std::shared_ptr<RegisterContainer>& dst,
                     const std::shared_ptr<RegisterContainer>& vaddr,
                     std::optional<FLATModifiers>              flat    = std::nullopt,
                     const std::string&                        comment = "")
            : FLATReadInstruction(InstType::INST_B128, dst, vaddr, flat, comment)
        {
        }

        FlatLoadB128(const FlatLoadB128& other)
            : FLATReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatLoadB128>(*this);
        }
    };

    struct FlatLoadB192 : public FLATReadInstruction
    {
        FlatLoadB192(const std::shared_ptr<RegisterContainer>& dst,
                     const std::shared_ptr<RegisterContainer>& vaddr,
                     std::optional<FLATModifiers>              flat    = std::nullopt,
                     const std::string&                        comment = "")
            : FLATReadInstruction(InstType::INST_B192, dst, vaddr, flat, comment)
        {
        }

        FlatLoadB192(const FlatLoadB192& other)
            : FLATReadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatLoadB192>(*this);
        }
    };

    struct GlobalLoadTR8B64 : public GLOBALLoadInstruction
    {
        GlobalLoadTR8B64(const std::shared_ptr<RegisterContainer>& dst,
                         const std::shared_ptr<RegisterContainer>& vaddr,
                         const std::shared_ptr<RegisterContainer>& saddr,
                         std::optional<GLOBALModifiers>            modifier = std::nullopt,
                         const std::string&                        comment  = "")
            : GLOBALLoadInstruction(InstType::INST_TR8_B64, dst, vaddr, saddr, modifier, comment)
        {
        }

        GlobalLoadTR8B64(const GlobalLoadTR8B64& other)
            : GLOBALLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalLoadTR8B64>(*this);
        }
    };

    struct GlobalLoadTR16B128 : public GLOBALLoadInstruction
    {
        GlobalLoadTR16B128(const std::shared_ptr<RegisterContainer>& dst,
                           const std::shared_ptr<RegisterContainer>& vaddr,
                           const std::shared_ptr<RegisterContainer>& saddr,
                           std::optional<GLOBALModifiers>            modifier = std::nullopt,
                           const std::string&                        comment  = "")
            : GLOBALLoadInstruction(InstType::INST_TR16_B128, dst, vaddr, saddr, modifier, comment)
        {
        }

        GlobalLoadTR16B128(const GlobalLoadTR16B128& other)
            : GLOBALLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalLoadTR16B128>(*this);
        }
    };

    struct GlobalLoadD16HIB16 : public GLOBALLoadInstruction
    {
        GlobalLoadD16HIB16(const std::shared_ptr<RegisterContainer>& dst,
                           const std::shared_ptr<RegisterContainer>& vaddr,
                           const std::shared_ptr<RegisterContainer>& saddr,
                           std::optional<GLOBALModifiers>            modifier = std::nullopt,
                           const std::string&                        comment  = "")
            : GLOBALLoadInstruction(InstType::INST_D16_HI_B16, dst, vaddr, saddr, modifier, comment)
        {
        }

        GlobalLoadD16HIB16(const GlobalLoadD16HIB16& other)
            : GLOBALLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalLoadD16HIB16>(*this);
        }
    };

    struct GlobalLoadD16B16 : public GLOBALLoadInstruction
    {
        GlobalLoadD16B16(const std::shared_ptr<RegisterContainer>& dst,
                         const std::shared_ptr<RegisterContainer>& vaddr,
                         const std::shared_ptr<RegisterContainer>& saddr,
                         std::optional<GLOBALModifiers>            modifier = std::nullopt,
                         const std::string&                        comment  = "")
            : GLOBALLoadInstruction(InstType::INST_D16_B16, dst, vaddr, saddr, modifier, comment)
        {
        }

        GlobalLoadD16B16(const GlobalLoadD16B16& other)
            : GLOBALLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalLoadD16B16>(*this);
        }
    };

    struct GlobalLoadB32 : public GLOBALLoadInstruction
    {
        GlobalLoadB32(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& vaddr,
                      const std::shared_ptr<RegisterContainer>& saddr,
                      std::optional<GLOBALModifiers>            modifier = std::nullopt,
                      const std::string&                        comment  = "")
            : GLOBALLoadInstruction(InstType::INST_B32, dst, vaddr, saddr, modifier, comment)
        {
        }

        GlobalLoadB32(const GlobalLoadB32& other)
            : GLOBALLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalLoadB32>(*this);
        }
    };

    struct GlobalLoadB64 : public GLOBALLoadInstruction
    {
        GlobalLoadB64(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& vaddr,
                      const std::shared_ptr<RegisterContainer>& saddr,
                      std::optional<GLOBALModifiers>            modifier = std::nullopt,
                      const std::string&                        comment  = "")
            : GLOBALLoadInstruction(InstType::INST_B64, dst, vaddr, saddr, modifier, comment)
        {
        }

        GlobalLoadB64(const GlobalLoadB64& other)
            : GLOBALLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalLoadB64>(*this);
        }
    };

    struct GlobalLoadB128 : public GLOBALLoadInstruction
    {
        GlobalLoadB128(const std::shared_ptr<RegisterContainer>& dst,
                       const std::shared_ptr<RegisterContainer>& vaddr,
                       const std::shared_ptr<RegisterContainer>& saddr,
                       std::optional<GLOBALModifiers>            modifier = std::nullopt,
                       const std::string&                        comment  = "")
            : GLOBALLoadInstruction(InstType::INST_B128, dst, vaddr, saddr, modifier, comment)
        {
        }

        GlobalLoadB128(const GlobalLoadB128& other)
            : GLOBALLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalLoadB128>(*this);
        }
    };

    struct GlobalLoadB192 : public GLOBALLoadInstruction
    {
        GlobalLoadB192(const std::shared_ptr<RegisterContainer>& dst,
                       const std::shared_ptr<RegisterContainer>& vaddr,
                       const std::shared_ptr<RegisterContainer>& saddr,
                       std::optional<GLOBALModifiers>            modifier = std::nullopt,
                       const std::string&                        comment  = "")
            : GLOBALLoadInstruction(InstType::INST_B192, dst, vaddr, saddr, modifier, comment)
        {
        }

        GlobalLoadB192(const GlobalLoadB192& other)
            : GLOBALLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalLoadB192>(*this);
        }
    };

    struct GlobalLoadB96 : public GLOBALLoadInstruction
    {
        GlobalLoadB96(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& vaddr,
                      const std::shared_ptr<RegisterContainer>& saddr,
                      std::optional<GLOBALModifiers>            modifier = std::nullopt,
                      const std::string&                        comment  = "")
            : GLOBALLoadInstruction(InstType::INST_B96, dst, vaddr, saddr, modifier, comment)
        {
        }

        GlobalLoadB96(const GlobalLoadB96& other)
            : GLOBALLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalLoadB96>(*this);
        }
    };

    struct GlobalLoadD16U8 : public GLOBALLoadInstruction
    {
        GlobalLoadD16U8(const std::shared_ptr<RegisterContainer>& dst,
                        const std::shared_ptr<RegisterContainer>& vaddr,
                        const std::shared_ptr<RegisterContainer>& saddr,
                        std::optional<GLOBALModifiers>            modifier = std::nullopt,
                        const std::string&                        comment  = "")
            : GLOBALLoadInstruction(InstType::INST_D16_U8, dst, vaddr, saddr, modifier, comment)
        {
        }

        GlobalLoadD16U8(const GlobalLoadD16U8& other)
            : GLOBALLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalLoadD16U8>(*this);
        }
    };

    struct GlobalLoadD16HIU8 : public GLOBALLoadInstruction
    {
        GlobalLoadD16HIU8(const std::shared_ptr<RegisterContainer>& dst,
                          const std::shared_ptr<RegisterContainer>& vaddr,
                          const std::shared_ptr<RegisterContainer>& saddr,
                          std::optional<GLOBALModifiers>            modifier = std::nullopt,
                          const std::string&                        comment  = "")
            : GLOBALLoadInstruction(
                InstType::INST_D16_HI_U8, dst, vaddr, saddr, modifier, comment)
        {
        }

        GlobalLoadD16HIU8(const GlobalLoadD16HIU8& other)
            : GLOBALLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalLoadD16HIU8>(*this);
        }
    };

    struct BufferStoreB8 : public MUBUFStoreInstruction
    {
        BufferStoreB8(const std::shared_ptr<RegisterContainer>& src,
                      const std::shared_ptr<RegisterContainer>& vaddr,
                      const std::shared_ptr<RegisterContainer>& saddr,
                      const InstructionInput&                   soffset,
                      std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                      const std::string&                        comment = "")
            : MUBUFStoreInstruction(InstType::INST_B8, src, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferStoreB8(const BufferStoreB8& other)
            : MUBUFStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferStoreB8>(*this);
        }
    };

    struct BufferStoreD16HIU8 : public MUBUFStoreInstruction
    {
        BufferStoreD16HIU8(const std::shared_ptr<RegisterContainer>& src,
                           const std::shared_ptr<RegisterContainer>& vaddr,
                           const std::shared_ptr<RegisterContainer>& saddr,
                           const InstructionInput&                   soffset,
                           std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                           const std::string&                        comment = "")
            : MUBUFStoreInstruction(
                InstType::INST_D16_HI_U8, src, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferStoreD16HIU8(const BufferStoreD16HIU8& other)
            : MUBUFStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferStoreD16HIU8>(*this);
        }
    };

    struct BufferStoreD16U8 : public MUBUFStoreInstruction
    {
        BufferStoreD16U8(const std::shared_ptr<RegisterContainer>& src,
                         const std::shared_ptr<RegisterContainer>& vaddr,
                         const std::shared_ptr<RegisterContainer>& saddr,
                         const InstructionInput&                   soffset,
                         std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                         const std::string&                        comment = "")
            : MUBUFStoreInstruction(
                InstType::INST_D16_U8, src, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferStoreD16U8(const BufferStoreD16U8& other)
            : MUBUFStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferStoreD16U8>(*this);
        }
    };

    struct BufferStoreD16HIB16 : public MUBUFStoreInstruction
    {
        BufferStoreD16HIB16(const std::shared_ptr<RegisterContainer>& src,
                            const std::shared_ptr<RegisterContainer>& vaddr,
                            const std::shared_ptr<RegisterContainer>& saddr,
                            const InstructionInput&                   soffset,
                            std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                            const std::string&                        comment = "")
            : MUBUFStoreInstruction(
                InstType::INST_D16_HI_B16, src, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferStoreD16HIB16(const BufferStoreD16HIB16& other)
            : MUBUFStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferStoreD16HIB16>(*this);
        }
    };

    struct BufferStoreD16B16 : public MUBUFStoreInstruction
    {
        BufferStoreD16B16(const std::shared_ptr<RegisterContainer>& src,
                          const std::shared_ptr<RegisterContainer>& vaddr,
                          const std::shared_ptr<RegisterContainer>& saddr,
                          const InstructionInput&                   soffset,
                          std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                          const std::string&                        comment = "")
            : MUBUFStoreInstruction(
                InstType::INST_D16_B16, src, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferStoreD16B16(const BufferStoreD16B16& other)
            : MUBUFStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferStoreD16B16>(*this);
        }
    };

    struct BufferStoreB16 : public MUBUFStoreInstruction
    {
        BufferStoreB16(const std::shared_ptr<RegisterContainer>& src,
                       const std::shared_ptr<RegisterContainer>& vaddr,
                       const std::shared_ptr<RegisterContainer>& saddr,
                       const InstructionInput&                   soffset,
                       std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                       const std::string&                        comment = "")
            : MUBUFStoreInstruction(InstType::INST_B16, src, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferStoreB16(const BufferStoreB16& other)
            : MUBUFStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferStoreB16>(*this);
        }
    };

    struct BufferStoreB32 : public MUBUFStoreInstruction
    {
        BufferStoreB32(const std::shared_ptr<RegisterContainer>& src,
                       const std::shared_ptr<RegisterContainer>& vaddr,
                       const std::shared_ptr<RegisterContainer>& saddr,
                       const InstructionInput&                   soffset,
                       std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                       const std::string&                        comment = "")
            : MUBUFStoreInstruction(InstType::INST_B32, src, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferStoreB32(const BufferStoreB32& other)
            : MUBUFStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferStoreB32>(*this);
        }
    };

    struct BufferStoreB64 : public MUBUFStoreInstruction
    {
        BufferStoreB64(const std::shared_ptr<RegisterContainer>& src,
                       const std::shared_ptr<RegisterContainer>& vaddr,
                       const std::shared_ptr<RegisterContainer>& saddr,
                       const InstructionInput&                   soffset,
                       std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                       const std::string&                        comment = "")
            : MUBUFStoreInstruction(InstType::INST_B64, src, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferStoreB64(const BufferStoreB64& other)
            : MUBUFStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferStoreB64>(*this);
        }
    };

    struct BufferStoreB128 : public MUBUFStoreInstruction
    {
        BufferStoreB128(const std::shared_ptr<RegisterContainer>& src,
                        const std::shared_ptr<RegisterContainer>& vaddr,
                        const std::shared_ptr<RegisterContainer>& saddr,
                        const InstructionInput&                   soffset,
                        std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                        const std::string&                        comment = "")
            : MUBUFStoreInstruction(InstType::INST_B128, src, vaddr, saddr, soffset, mubuf, comment)
        {
        }

        BufferStoreB128(const BufferStoreB128& other)
            : MUBUFStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferStoreB128>(*this);
        }
    };

    struct BufferAtomicAddF32 : public MUBUFStoreInstruction
    {
        BufferAtomicAddF32(const std::shared_ptr<RegisterContainer>& src,
                           const std::shared_ptr<RegisterContainer>& vaddr,
                           const std::shared_ptr<RegisterContainer>& saddr,
                           const InstructionInput&                   soffset,
                           std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                           const std::string&                        comment = "")
            : MUBUFStoreInstruction(InstType::INST_F32, src, vaddr, saddr, soffset, mubuf, comment)
        {
            setInst("buffer_atomic_add_f32");
        }

        std::string typeConvert() const override
        {
            return "";
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferAtomicAddF32>(*this);
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            // srcData is both src and dst.
            return {srcData};
        }

        std::string toString() const override
        {
            std::string kStr = instStr + " " + getArgStr();
            if(mubuf)
                kStr += mubuf->toString();
            if((!mubuf || !mubuf->offen) && !isOffVAddr(vaddr))
            {
                kStr += " offen offset:0";
            }
            kStr = formatWithComment(kStr);
            setMsb(kStr, {vaddr}, srcData);
            return kStr;
        }
    };

    struct BufferAtomicPkAddBF16 : public MUBUFStoreInstruction
    {
        // srcData is a single dword holding two packed BF16 lanes; the hardware
        // performs both adds in BF16. The old value is returned only when the
        // temporal hint asks for it, so leave mubuf unset for fire-and-forget.
        BufferAtomicPkAddBF16(const std::shared_ptr<RegisterContainer>& src,
                              const std::shared_ptr<RegisterContainer>& vaddr,
                              const std::shared_ptr<RegisterContainer>& saddr,
                              const InstructionInput&                   soffset,
                              std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                              const std::string&                        comment = "")
            : MUBUFStoreInstruction(InstType::INST_BF16, src, vaddr, saddr, soffset, mubuf, comment)
        {
            setInst("buffer_atomic_pk_add_bf16");
        }

        BufferAtomicPkAddBF16(const BufferAtomicPkAddBF16& other)
            : MUBUFStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferAtomicPkAddBF16>(*this);
        }

        // Deliberately no getDstParams() override: srcData is read-only. The
        // hardware only returns the pre-add value when a temporal hint asks for
        // it, and we never do, so modelling vdata as a destination would make
        // the emitter append th:TH_ATOMIC_RETURN and clobber a register the
        // store code has already reused.

        std::string typeConvert() const override
        {
            return "";
        }
    };

    struct BufferAtomicCmpswapB32 : public MUBUFStoreInstruction
    {
        BufferAtomicCmpswapB32(const std::shared_ptr<RegisterContainer>& src,
                               const std::shared_ptr<RegisterContainer>& vaddr,
                               const std::shared_ptr<RegisterContainer>& saddr,
                               const InstructionInput&                   soffset,
                               std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                               const std::string&                        comment = "")
            : MUBUFStoreInstruction(InstType::INST_B32, src, vaddr, saddr, soffset, mubuf, comment)
        {
            setInst("buffer_atomic_cmpswap_b32");
        }

        BufferAtomicCmpswapB32(const BufferAtomicCmpswapB32& other)
            : MUBUFStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferAtomicCmpswapB32>(*this);
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            // srcData is both src and dst.
            return {srcData};
        }

        std::string typeConvert() const override
        {
            return "";
        }
    };

    struct BufferAtomicCmpswapB64 : public MUBUFStoreInstruction
    {
        BufferAtomicCmpswapB64(const std::shared_ptr<RegisterContainer>& src,
                               const std::shared_ptr<RegisterContainer>& vaddr,
                               const std::shared_ptr<RegisterContainer>& saddr,
                               const InstructionInput&                   soffset,
                               std::optional<MUBUFModifiers>             mubuf   = std::nullopt,
                               const std::string&                        comment = "")
            : MUBUFStoreInstruction(InstType::INST_B32, src, vaddr, saddr, soffset, mubuf, comment)
        {
            setInst("buffer_atomic_cmpswap_b64");
        }

        BufferAtomicCmpswapB64(const BufferAtomicCmpswapB64& other)
            : MUBUFStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<BufferAtomicCmpswapB64>(*this);
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            // srcData is both src and dst.
            return {srcData};
        }

        std::string typeConvert() const override
        {
            return "";
        }
    };

    struct FlatStoreD16HIB16 : public FLATStoreInstruction
    {
        FlatStoreD16HIB16(const std::shared_ptr<RegisterContainer>& vaddr,
                          const std::shared_ptr<RegisterContainer>& src,
                          std::optional<FLATModifiers>              flat    = std::nullopt,
                          const std::string&                        comment = "")
            : FLATStoreInstruction(InstType::INST_D16_HI_B16, vaddr, src, flat, comment)
        {
        }

        FlatStoreD16HIB16(const FlatStoreD16HIB16& other)
            : FLATStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatStoreD16HIB16>(*this);
        }
    };

    struct FlatStoreD16B16 : public FLATStoreInstruction
    {
        FlatStoreD16B16(const std::shared_ptr<RegisterContainer>& vaddr,
                        const std::shared_ptr<RegisterContainer>& src,
                        std::optional<FLATModifiers>              flat    = std::nullopt,
                        const std::string&                        comment = "")
            : FLATStoreInstruction(InstType::INST_D16_B16, vaddr, src, flat, comment)
        {
        }

        FlatStoreD16B16(const FlatStoreD16B16& other)
            : FLATStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatStoreD16B16>(*this);
        }
    };

    struct FlatStoreB32 : public FLATStoreInstruction
    {
        FlatStoreB32(const std::shared_ptr<RegisterContainer>& vaddr,
                     const std::shared_ptr<RegisterContainer>& src,
                     std::optional<FLATModifiers>              flat    = std::nullopt,
                     const std::string&                        comment = "")
            : FLATStoreInstruction(InstType::INST_B32, vaddr, src, flat, comment)
        {
        }

        FlatStoreB32(const FlatStoreB32& other)
            : FLATStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatStoreB32>(*this);
        }
    };

    struct FlatStoreB64 : public FLATStoreInstruction
    {
        FlatStoreB64(const std::shared_ptr<RegisterContainer>& vaddr,
                     const std::shared_ptr<RegisterContainer>& src,
                     std::optional<FLATModifiers>              flat    = std::nullopt,
                     const std::string&                        comment = "")
            : FLATStoreInstruction(InstType::INST_B64, vaddr, src, flat, comment)
        {
        }

        FlatStoreB64(const FlatStoreB64& other)
            : FLATStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatStoreB64>(*this);
        }
    };

    struct FlatStoreB128 : public FLATStoreInstruction
    {
        FlatStoreB128(const std::shared_ptr<RegisterContainer>& vaddr,
                      const std::shared_ptr<RegisterContainer>& src,
                      std::optional<FLATModifiers>              flat    = std::nullopt,
                      const std::string&                        comment = "")
            : FLATStoreInstruction(InstType::INST_B128, vaddr, src, flat, comment)
        {
        }

        FlatStoreB128(const FlatStoreB128& other)
            : FLATStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatStoreB128>(*this);
        }
    };

    struct FlatAtomicCmpswapB32 : public FLATStoreInstruction
    {
        FlatAtomicCmpswapB32(const std::shared_ptr<RegisterContainer>& vaddr,
                             const std::shared_ptr<RegisterContainer>& tmp,
                             const std::shared_ptr<RegisterContainer>& src,
                             std::optional<FLATModifiers>              flat    = std::nullopt,
                             const std::string&                        comment = "")
            : FLATStoreInstruction(InstType::INST_B32, vaddr, src, flat, comment)
            , tmp(tmp)
        {
            setInst("flat_atomic_cmpswap_b32");
        }

        FlatAtomicCmpswapB32(const FlatAtomicCmpswapB32& other)
            : FLATStoreInstruction(other)
            , tmp(other.tmp ? other.tmp->clone2() : nullptr)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatAtomicCmpswapB32>(*this);
        }

        std::string getArgStr() const override
        {
            return vaddr->toString() + ", " + tmp->toString() + ", " + srcData->toString();
        }

        std::string typeConvert() const override
        {
            return "";
        }

        std::string toString() const override
        {
            std::string kStr = instStr + " " + getArgStr();
            if(flat)
                kStr += flat->toString();
            kStr = formatWithComment(kStr);
            setMsb(kStr, {tmp, srcData}, vaddr);
            return kStr;
        }

    private:
        std::shared_ptr<RegisterContainer> tmp;
    };

    struct FlatAtomicDecU32 : public FLATStoreInstruction
    {
        FlatAtomicDecU32(const std::shared_ptr<RegisterContainer>& dst,
                         const std::shared_ptr<RegisterContainer>& addr,
                         const std::shared_ptr<RegisterContainer>& data,
                         std::optional<FLATModifiers>              modifier = std::nullopt,
                         const std::string&                        comment = "")
            : FLATStoreInstruction(InstType::INST_B32, addr, data, modifier, comment)
            , dst(dst)
        {
            setInst("flat_atomic_dec_u32");
        }

        FlatAtomicDecU32(const FlatAtomicDecU32& other)
            : FLATStoreInstruction(other)
            , dst(other.dst ? other.dst->clone2() : nullptr)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<FlatAtomicDecU32>(*this);
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {dst};
        }

        std::string getArgStr() const override
        {
            std::string kStr = dst ? dst->toString() + ", " : "";
            return kStr + vaddr->toString() + ", " + srcData->toString();
        }

        std::string typeConvert() const override
        {
            return "";
        }

        std::string toString() const override
        {
            std::string kStr = instStr + " " + getArgStr();
            kStr += " th:TH_ATOMIC_RETURN";
            if(flat)
                kStr += flat->toString();
            kStr = formatWithComment(kStr);
            return kStr;
        }
    private:
        std::shared_ptr<RegisterContainer> dst;
    };

    struct GLOBALStoreInstruction : public GlobalWriteInstruction
    {
        std::shared_ptr<Container>     vaddr;
        std::shared_ptr<Container>     saddr;
        std::optional<GLOBALModifiers> modifier;

        GLOBALStoreInstruction(InstType                          instType,
                               const std::shared_ptr<Container>& vaddr,
                               const std::shared_ptr<Container>& srcData,
                               const std::shared_ptr<Container>& saddr,
                               std::optional<GLOBALModifiers>    modifier = std::nullopt,
                               const std::string&                comment  = "")
            : GlobalWriteInstruction(instType, srcData, comment)
            , vaddr(vaddr)
            , saddr(saddr)
            , modifier(modifier)
        {
            instStr = "global_store_";
        }

        GLOBALStoreInstruction(const GLOBALStoreInstruction& other)
            : GlobalWriteInstruction(other)
            , vaddr(other.vaddr ? other.vaddr->clone() : nullptr)
            , saddr(other.saddr ? other.saddr->clone() : nullptr)
            , modifier(other.modifier)
        {
        }

        size_t getParamCount() const
        {
            return 3;
        }

        template <typename Visitor>
        void forEachParam(Visitor&& visit) const
        {
            visit(vaddr);
            visit(srcData);
            visit(saddr);
        }

        std::vector<InstructionInput> getParams() const final
        {
            std::vector<InstructionInput> params;
            params.reserve(getParamCount());
            forEachParam([&](const auto& param) { params.emplace_back(param); });
            return params;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {vaddr, srcData, saddr};
        }

        virtual std::string getArgStr() const
        {
            return vaddr->toString() + ", " + srcData->toString() + ", " + saddr->toString();
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            if(modifier)
            {
                kStr += modifier->toString();
            }
            return formatWithComment(kStr);
        }
    };

    struct GLOBALAtomicSaddrInstruction : public GLOBALStoreInstruction
    {
        GLOBALAtomicSaddrInstruction(InstType                          instType,
                                     const std::string&                mnemonic,
                                     const std::shared_ptr<Container>& dst,
                                     const std::shared_ptr<Container>& vaddr,
                                     const std::shared_ptr<Container>& data,
                                     const std::shared_ptr<Container>& saddr,
                                     std::optional<GLOBALModifiers>    modifier,
                                     const std::string&                comment)
            : GLOBALStoreInstruction(instType, vaddr, data, saddr, modifier, comment)
            , dst(dst)
        {
            setInst(mnemonic);
        }

        GLOBALAtomicSaddrInstruction(const GLOBALAtomicSaddrInstruction& other)
            : GLOBALStoreInstruction(other)
            , dst(other.dst ? other.dst->clone() : nullptr)
        {
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {dst};
        }

        std::string getArgStr() const override
        {
            std::string kStr = dst ? dst->toString() + ", " : "";
            return kStr + vaddr->toString() + ", " + srcData->toString() + ", " + saddr->toString();
        }

        std::string typeConvert() const override
        {
            return "";
        }

        std::string toString() const override
        {
            // SADDR returning atomic: "<mnemonic> vdst, vaddr, vsrc, saddr".
            // th:TH_ATOMIC_RETURN is emitted unconditionally; scope: (when the ISA caps
            // allow) is rendered first to match StinkyTofu's canonical order.
            std::string kStr = instStr + " " + getArgStr();
            if(modifier)
                kStr += modifier->toString();
            kStr += " th:TH_ATOMIC_RETURN";
            kStr = formatWithComment(kStr);
            setMsb(kStr, {vaddr, srcData, saddr}, dst);
            return kStr;
        }

    private:
        std::shared_ptr<Container> dst;
    };

    struct GlobalAtomicIncU32Saddr : public GLOBALAtomicSaddrInstruction
    {
        GlobalAtomicIncU32Saddr(const std::shared_ptr<Container>& dst,
                                const std::shared_ptr<Container>& vaddr,
                                const std::shared_ptr<Container>& data,
                                const std::shared_ptr<Container>& saddr,
                                std::optional<GLOBALModifiers>    modifier = std::nullopt,
                                const std::string&                comment  = "")
            : GLOBALAtomicSaddrInstruction(InstType::INST_B32,
                                           "global_atomic_inc_u32",
                                           dst,
                                           vaddr,
                                           data,
                                           saddr,
                                           modifier,
                                           comment)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalAtomicIncU32Saddr>(*this);
        }
    };

    struct GlobalAtomicCmpswapB64Saddr : public GLOBALAtomicSaddrInstruction
    {
        GlobalAtomicCmpswapB64Saddr(const std::shared_ptr<Container>& dst,
                                    const std::shared_ptr<Container>& vaddr,
                                    const std::shared_ptr<Container>& data,
                                    const std::shared_ptr<Container>& saddr,
                                    std::optional<GLOBALModifiers>    modifier = std::nullopt,
                                    const std::string&                comment  = "")
            : GLOBALAtomicSaddrInstruction(InstType::INST_B64,
                                           "global_atomic_cmpswap_b64",
                                           dst,
                                           vaddr,
                                           data,
                                           saddr,
                                           modifier,
                                           comment)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalAtomicCmpswapB64Saddr>(*this);
        }
    };

    struct GlobalAtomicMaxU64Saddr : public GLOBALAtomicSaddrInstruction
    {
        GlobalAtomicMaxU64Saddr(const std::shared_ptr<Container>& dst,
                                const std::shared_ptr<Container>& vaddr,
                                const std::shared_ptr<Container>& data,
                                const std::shared_ptr<Container>& saddr,
                                std::optional<GLOBALModifiers>    modifier = std::nullopt,
                                const std::string&                comment  = "")
            : GLOBALAtomicSaddrInstruction(InstType::INST_U64,
                                           "global_atomic_max_u64",
                                           dst,
                                           vaddr,
                                           data,
                                           saddr,
                                           modifier,
                                           comment)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalAtomicMaxU64Saddr>(*this);
        }
    };

    struct GlobalStoreB8 : public GLOBALStoreInstruction
    {
        GlobalStoreB8(const std::shared_ptr<RegisterContainer>& vaddr,
                      const std::shared_ptr<RegisterContainer>& src,
                      const std::shared_ptr<RegisterContainer>& saddr,
                      std::optional<GLOBALModifiers>            modifier = std::nullopt,
                      const std::string&                        comment  = "")
            : GLOBALStoreInstruction(InstType::INST_B8, vaddr, src, saddr, modifier, comment)
        {
        }

        GlobalStoreB8(const GlobalStoreB8& other)
            : GLOBALStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalStoreB8>(*this);
        }
    };

    struct GlobalStoreB16 : public GLOBALStoreInstruction
    {
        GlobalStoreB16(const std::shared_ptr<RegisterContainer>& vaddr,
                       const std::shared_ptr<RegisterContainer>& src,
                       const std::shared_ptr<RegisterContainer>& saddr,
                       std::optional<GLOBALModifiers>            modifier = std::nullopt,
                       const std::string&                        comment  = "")
            : GLOBALStoreInstruction(InstType::INST_B16, vaddr, src, saddr, modifier, comment)
        {
        }

        GlobalStoreB16(const GlobalStoreB16& other)
            : GLOBALStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalStoreB16>(*this);
        }
    };

    struct GlobalStoreD16HIB16 : public GLOBALStoreInstruction
    {
        GlobalStoreD16HIB16(const std::shared_ptr<RegisterContainer>& vaddr,
                            const std::shared_ptr<RegisterContainer>& src,
                            const std::shared_ptr<RegisterContainer>& saddr,
                            std::optional<GLOBALModifiers>            modifier = std::nullopt,
                            const std::string&                        comment  = "")
            : GLOBALStoreInstruction(InstType::INST_D16_HI_B16, vaddr, src, saddr, modifier, comment)
        {
        }

        GlobalStoreD16HIB16(const GlobalStoreD16HIB16& other)
            : GLOBALStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalStoreD16HIB16>(*this);
        }
    };

    struct GlobalStoreB32 : public GLOBALStoreInstruction
    {
        GlobalStoreB32(const std::shared_ptr<RegisterContainer>& vaddr,
                       const std::shared_ptr<RegisterContainer>& src,
                       const std::shared_ptr<RegisterContainer>& saddr,
                       std::optional<GLOBALModifiers>            modifier = std::nullopt,
                       const std::string&                        comment  = "")
            : GLOBALStoreInstruction(InstType::INST_B32, vaddr, src, saddr, modifier, comment)
        {
        }

        GlobalStoreB32(const GlobalStoreB32& other)
            : GLOBALStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalStoreB32>(*this);
        }
    };

    struct GlobalStoreB64 : public GLOBALStoreInstruction
    {
        GlobalStoreB64(const std::shared_ptr<RegisterContainer>& vaddr,
                       const std::shared_ptr<RegisterContainer>& src,
                       const std::shared_ptr<RegisterContainer>& saddr,
                       std::optional<GLOBALModifiers>            modifier = std::nullopt,
                       const std::string&                        comment  = "")
            : GLOBALStoreInstruction(InstType::INST_B64, vaddr, src, saddr, modifier, comment)
        {
        }

        GlobalStoreB64(const GlobalStoreB64& other)
            : GLOBALStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalStoreB64>(*this);
        }
    };

    struct GlobalStoreB128 : public GLOBALStoreInstruction
    {
        GlobalStoreB128(const std::shared_ptr<RegisterContainer>& vaddr,
                        const std::shared_ptr<RegisterContainer>& src,
                        const std::shared_ptr<RegisterContainer>& saddr,
                        std::optional<GLOBALModifiers>            modifier = std::nullopt,
                        const std::string&                        comment  = "")
            : GLOBALStoreInstruction(InstType::INST_B128, vaddr, src, saddr, modifier, comment)
        {
        }

        GlobalStoreB128(const GlobalStoreB128& other)
            : GLOBALStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalStoreB128>(*this);
        }
    };

    struct GlobalStoreAsyncFromLdsInstruction : public GLOBALStoreInstruction
    {
        GlobalStoreAsyncFromLdsInstruction(InstType                                  instType,
                                           const std::shared_ptr<RegisterContainer>& vaddr,
                                           const std::shared_ptr<RegisterContainer>& dsaddr,
                                           const std::shared_ptr<RegisterContainer>& saddr,
                                           std::optional<GLOBALModifiers> modifier = std::nullopt,
                                           const std::string&             comment  = "")
            : GLOBALStoreInstruction(instType, vaddr, dsaddr, saddr, modifier, comment)
        {
            instStr = "global_store_async_from_lds_";
        }

        GlobalStoreAsyncFromLdsInstruction(const GlobalStoreAsyncFromLdsInstruction& other)
            : GLOBALStoreInstruction(other)
        {
        }

        std::string toString() const override
        {
            std::string kStr = preStr() + " " + getArgStr();
            if(modifier)
            {
                kStr += modifier->toString();
            }
            kStr = formatWithComment(kStr);
            setMsb(kStr, {vaddr, srcData}, nullptr);
            return kStr;
        }
    };

    struct GlobalStoreAsyncFromLdsB8 : public GlobalStoreAsyncFromLdsInstruction
    {
        GlobalStoreAsyncFromLdsB8(const std::shared_ptr<RegisterContainer>& vaddr,
                                  const std::shared_ptr<RegisterContainer>& dsaddr,
                                  const std::shared_ptr<RegisterContainer>& saddr,
                                  std::optional<GLOBALModifiers>            modifier = std::nullopt,
                                  const std::string&                        comment  = "")
            : GlobalStoreAsyncFromLdsInstruction(InstType::INST_B8, vaddr, dsaddr, saddr, modifier,
                                                 comment)
        {
        }

        GlobalStoreAsyncFromLdsB8(const GlobalStoreAsyncFromLdsB8& other)
            : GlobalStoreAsyncFromLdsInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalStoreAsyncFromLdsB8>(*this);
        }
    };

    struct GlobalStoreAsyncFromLdsB32 : public GlobalStoreAsyncFromLdsInstruction
    {
        GlobalStoreAsyncFromLdsB32(const std::shared_ptr<RegisterContainer>& vaddr,
                                   const std::shared_ptr<RegisterContainer>& dsaddr,
                                   const std::shared_ptr<RegisterContainer>& saddr,
                                   std::optional<GLOBALModifiers>            modifier = std::nullopt,
                                   const std::string&                        comment  = "")
            : GlobalStoreAsyncFromLdsInstruction(InstType::INST_B32, vaddr, dsaddr, saddr, modifier,
                                                 comment)
        {
        }

        GlobalStoreAsyncFromLdsB32(const GlobalStoreAsyncFromLdsB32& other)
            : GlobalStoreAsyncFromLdsInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalStoreAsyncFromLdsB32>(*this);
        }
    };

    struct GlobalStoreAsyncFromLdsB64 : public GlobalStoreAsyncFromLdsInstruction
    {
        GlobalStoreAsyncFromLdsB64(const std::shared_ptr<RegisterContainer>& vaddr,
                                   const std::shared_ptr<RegisterContainer>& dsaddr,
                                   const std::shared_ptr<RegisterContainer>& saddr,
                                   std::optional<GLOBALModifiers>            modifier = std::nullopt,
                                   const std::string&                        comment  = "")
            : GlobalStoreAsyncFromLdsInstruction(InstType::INST_B64, vaddr, dsaddr, saddr, modifier,
                                                 comment)
        {
        }

        GlobalStoreAsyncFromLdsB64(const GlobalStoreAsyncFromLdsB64& other)
            : GlobalStoreAsyncFromLdsInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalStoreAsyncFromLdsB64>(*this);
        }
    };

    struct GlobalStoreAsyncFromLdsB128 : public GlobalStoreAsyncFromLdsInstruction
    {
        GlobalStoreAsyncFromLdsB128(const std::shared_ptr<RegisterContainer>& vaddr,
                                    const std::shared_ptr<RegisterContainer>& dsaddr,
                                    const std::shared_ptr<RegisterContainer>& saddr,
                                    std::optional<GLOBALModifiers>            modifier = std::nullopt,
                                    const std::string&                        comment  = "")
            : GlobalStoreAsyncFromLdsInstruction(InstType::INST_B128, vaddr, dsaddr, saddr, modifier,
                                                 comment)
        {
        }

        GlobalStoreAsyncFromLdsB128(const GlobalStoreAsyncFromLdsB128& other)
            : GlobalStoreAsyncFromLdsInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalStoreAsyncFromLdsB128>(*this);
        }
    };

    struct DSLoadU8 : public DSLoadInstruction
    {
        DSLoadU8(const std::shared_ptr<RegisterContainer>& dst,
                 const std::shared_ptr<RegisterContainer>& src,
                 std::optional<DSModifiers>                ds      = std::nullopt,
                 const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_U8, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_u8");
        }

        DSLoadU8(const DSLoadU8& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadU8>(*this);
        }
    };

    struct DSLoadD16HIU8 : public DSLoadInstruction
    {
        DSLoadD16HIU8(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& src,
                      std::optional<DSModifiers>                ds      = std::nullopt,
                      const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_D16_HI_U8, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_u8_d16_hi");
        }

        DSLoadD16HIU8(const DSLoadD16HIU8& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadD16HIU8>(*this);
        }
    };

    struct DSLoadU16 : public DSLoadInstruction
    {
        DSLoadU16(const std::shared_ptr<RegisterContainer>& dst,
                  const std::shared_ptr<RegisterContainer>& src,
                  std::optional<DSModifiers>                ds      = std::nullopt,
                  const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_U16, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_u16");
        }

        DSLoadU16(const DSLoadU16& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadU16>(*this);
        }
    };

    struct DSLoadD16HIU16 : public DSLoadInstruction
    {
        DSLoadD16HIU16(const std::shared_ptr<RegisterContainer>& dst,
                       const std::shared_ptr<RegisterContainer>& src,
                       std::optional<DSModifiers>                ds      = std::nullopt,
                       const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_D16_HI_U16, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_u16_d16_hi");
        }

        DSLoadD16HIU16(const DSLoadD16HIU16& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadD16HIU16>(*this);
        }
    };

    struct DSLoadB16 : public DSLoadInstruction
    {
        DSLoadB16(const std::shared_ptr<RegisterContainer>& dst,
                  const std::shared_ptr<RegisterContainer>& src,
                  std::optional<DSModifiers>                ds      = std::nullopt,
                  const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_B16, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_b16");
        }

        DSLoadB16(const DSLoadB16& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadB16>(*this);
        }
    };

    struct DSLoadB32 : public DSLoadInstruction
    {
        DSLoadB32(const std::shared_ptr<RegisterContainer>& dst,
                  const std::shared_ptr<RegisterContainer>& src,
                  std::optional<DSModifiers>                ds      = std::nullopt,
                  const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_B32, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_b32");
        }

        DSLoadB32(const DSLoadB32& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadB32>(*this);
        }
    };

    struct DSLoadB64 : public DSLoadInstruction
    {
        DSLoadB64(const std::shared_ptr<RegisterContainer>& dst,
                  const std::shared_ptr<RegisterContainer>& src,
                  std::optional<DSModifiers>                ds      = std::nullopt,
                  const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_B64, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_b64");
        }

        DSLoadB64(const DSLoadB64& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadB64>(*this);
        }
    };

    struct DSLoadB96TrB6 : public DSLoadInstruction
    {
        DSLoadB96TrB6(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& src,
                      std::optional<DSModifiers>                ds      = std::nullopt,
                      const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_B96, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_tr6_b96");
        }

        DSLoadB96TrB6(const DSLoadB96TrB6& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadB96TrB6>(*this);
        }
    };

    struct DSLoadB64TrB4 : public DSLoadInstruction
    {
        DSLoadB64TrB4(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& src,
                      std::optional<DSModifiers>                ds      = std::nullopt,
                      const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_B64, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_b64_tr_b4");
        }

        DSLoadB64TrB4(const DSLoadB64TrB4& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadB64TrB4>(*this);
        }
    };

    struct DSLoadB64TrB16 : public DSLoadInstruction
    {
        DSLoadB64TrB16(const std::shared_ptr<RegisterContainer>& dst,
                       const std::shared_ptr<RegisterContainer>& src,
                       std::optional<DSModifiers>                ds      = std::nullopt,
                       const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_B64, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_b64_tr_b16");
        }

        DSLoadB64TrB16(const DSLoadB64TrB16& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadB64TrB16>(*this);
        }
    };

    struct DSLoadB128TrB16 : public DSLoadInstruction
    {
        DSLoadB128TrB16(const std::shared_ptr<RegisterContainer>& dst,
                        const std::shared_ptr<RegisterContainer>& src,
                        std::optional<DSModifiers>                ds      = std::nullopt,
                        const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_B128, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_tr16_b128");
        }

        DSLoadB128TrB16(const DSLoadB128TrB16& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadB128TrB16>(*this);
        }
    };

    struct DSLoadB64TrB8 : public DSLoadInstruction
    {
        DSLoadB64TrB8(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& src,
                      std::optional<DSModifiers>                ds      = std::nullopt,
                      const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_B64, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_tr8_b64");
        }

        DSLoadB64TrB8(const DSLoadB64TrB8& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadB64TrB8>(*this);
        }
    };

    struct DSLoadB128 : public DSLoadInstruction
    {
        DSLoadB128(const std::shared_ptr<RegisterContainer>& dst,
                   const std::shared_ptr<RegisterContainer>& src,
                   std::optional<DSModifiers>                ds      = std::nullopt,
                   const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_B128, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_b128");
        }

        DSLoadB128(const DSLoadB128& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadB128>(*this);
        }

        static int issueLatency()
        {
            return 2;
        }

        int getIssueLatency() const override
        {
            return issueLatency();
        }
    };

    struct DSLoadB192 : public DSLoadInstruction
    {
        DSLoadB192(const std::shared_ptr<RegisterContainer>& dst,
                   const std::shared_ptr<RegisterContainer>& src,
                   std::optional<DSModifiers>                ds      = std::nullopt,
                   const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_B192, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_load_b192");
        }

        DSLoadB192(const DSLoadB192& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoadB192>(*this);
        }

        static int issueLatency()
        {
            return 3;
        }

        std::string getArgStr2(bool upper = false) const
        {
            auto dstCopy = RegisterContainer(*dynamic_cast<RegisterContainer*>(dst.get()));
            int  regNum  = 4;
            if(upper)
            {
                dstCopy.advanceBy(regNum);
                dstCopy.regNum                = 2;
            }
            else
            {
                dstCopy.regNum = 4;
            }
            return dstCopy.toString() + ", " + srcs->toString();
        }

        int getIssueLatency() const override
        {
            return issueLatency();
        }

        std::string toString() const override
        {
            // Prepare first instruction
            std::string instStr = kernel().isaVersion[0] < 11 ?
                "ds_read_b128":
                "ds_load_b128";
            std::string kStr = instStr + " " + getArgStr2();
            if(ds)
                kStr += ds->toString();

            // Prepare second instruction
            instStr = kernel().isaVersion[0] < 11 ?
                "ds_read_b64":
                "ds_load_b64";
            std::string kStr2 = instStr + " " + getArgStr2(true);
            auto dsCopy = ds ? std::make_shared<DSModifiers>(*ds) : std::make_shared<DSModifiers>();
            dsCopy->offset += 16;
            kStr2 += dsCopy->toString();

            // Format both instructions
            kStr = formatWithComment(kStr);
            kStr2 = formatWithComment(kStr2);

            auto dstCopyPtr = std::make_shared<RegisterContainer>(*dynamic_cast<RegisterContainer*>(dst.get()));

            int const regNum = 4;
            dstCopyPtr->regNum = regNum;
            dstCopyPtr->setMsb();
            setMsb(kStr, {srcs}, dstCopyPtr);

            dstCopyPtr->advanceBy(regNum);
            dstCopyPtr->regNum                = 2;
            dstCopyPtr->setMsb();
            setMsb(kStr2, {srcs}, dstCopyPtr);

            return kStr + kStr2;
        }
    };

    struct DSLoad2B32 : public DSLoadInstruction
    {
        DSLoad2B32(const std::shared_ptr<RegisterContainer>& dst,
                   const std::shared_ptr<RegisterContainer>& src,
                   std::optional<DSModifiers>                ds      = std::nullopt,
                   const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_B32, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 2;
            setInst("ds_load2_b32");
        }

        DSLoad2B32(const DSLoad2B32& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoad2B32>(*this);
        }
    };

    struct DSLoad2B64 : public DSLoadInstruction
    {
        DSLoad2B64(const std::shared_ptr<RegisterContainer>& dst,
                   const std::shared_ptr<RegisterContainer>& src,
                   std::optional<DSModifiers>                ds      = std::nullopt,
                   const std::string&                        comment = "")
            : DSLoadInstruction(InstType::INST_B64, dst, src, ds, comment)
        {
            if(ds)
                ds->na = 2;
            setInst("ds_load2_b64");
        }

        DSLoad2B64(const DSLoad2B64& other)
            : DSLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSLoad2B64>(*this);
        }
    };

    struct DSStoreU16 : public DSStoreInstruction
    {
        DSStoreU16(const std::shared_ptr<RegisterContainer>& dstAddr,
                   const std::shared_ptr<RegisterContainer>& src,
                   std::optional<DSModifiers>                ds      = std::nullopt,
                   const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_U16, dstAddr, src, nullptr, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_store_u16");
        }

        DSStoreU16(const DSStoreU16& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStoreU16>(*this);
        }

        static int issueLatency()
        {
            return 2;
        }

        int getIssueLatency() const override
        {
            return issueLatency();
        }
    };

    struct DSStoreB8 : public DSStoreInstruction
    {
        DSStoreB8(const std::shared_ptr<RegisterContainer>& dstAddr,
                  const std::shared_ptr<RegisterContainer>& src,
                  std::optional<DSModifiers>                ds      = std::nullopt,
                  const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B8, dstAddr, src, nullptr, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_store_b8");
        }

        DSStoreB8(const DSStoreB8& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStoreB8>(*this);
        }
    };

    struct DSStoreB16 : public DSStoreInstruction
    {
        DSStoreB16(const std::shared_ptr<RegisterContainer>& dstAddr,
                   const std::shared_ptr<RegisterContainer>& src,
                   std::optional<DSModifiers>                ds      = std::nullopt,
                   const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B16, dstAddr, src, nullptr, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_store_b16");
        }

        DSStoreB16(const DSStoreB16& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStoreB16>(*this);
        }
    };

    struct DSStoreB8HID16 : public DSStoreInstruction
    {
        DSStoreB8HID16(const std::shared_ptr<RegisterContainer>& dstAddr,
                       const std::shared_ptr<RegisterContainer>& src,
                       std::optional<DSModifiers>                ds      = std::nullopt,
                       const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B8_HI_D16, dstAddr, src, nullptr, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_store_b8_d16_hi");
        }

        DSStoreB8HID16(const DSStoreB8HID16& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStoreB8HID16>(*this);
        }
    };

    struct DSStoreD16HIB16 : public DSStoreInstruction
    {
        DSStoreD16HIB16(const std::shared_ptr<RegisterContainer>& dstAddr,
                        const std::shared_ptr<RegisterContainer>& src,
                        std::optional<DSModifiers>                ds      = std::nullopt,
                        const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_D16_HI_B16, dstAddr, src, nullptr, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_store_b16_d16_hi");
        }

        DSStoreD16HIB16(const DSStoreD16HIB16& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStoreD16HIB16>(*this);
        }
    };

    struct DSStoreB32 : public DSStoreInstruction
    {
        DSStoreB32(const std::shared_ptr<RegisterContainer>& dstAddr,
                   const std::shared_ptr<RegisterContainer>& src,
                   std::optional<DSModifiers>                ds      = std::nullopt,
                   const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B32, dstAddr, src, nullptr, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_store_b32");
        }

        DSStoreB32(const DSStoreB32& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStoreB32>(*this);
        }

        static int issueLatency()
        {
            return 2;
        }

        int getIssueLatency() const override
        {
            return issueLatency();
        }
    };

    // The no-return atomic takes the operands of ds_store_b32 and, like it, writes LDS and counts on DScnt.
    struct DSOrB32 : public DSStoreInstruction
    {
        DSOrB32(const std::shared_ptr<RegisterContainer>& dstAddr,
                const std::shared_ptr<RegisterContainer>& src,
                std::optional<DSModifiers>                ds      = std::nullopt,
                const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B32, dstAddr, src, nullptr, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_or_b32");
        }

        DSOrB32(const DSOrB32& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSOrB32>(*this);
        }

        static int issueLatency()
        {
            return 2;
        }

        int getIssueLatency() const override
        {
            return issueLatency();
        }
    };

    struct DSStoreB64 : public DSStoreInstruction
    {
        DSStoreB64(const std::shared_ptr<RegisterContainer>& dstAddr,
                   const std::shared_ptr<RegisterContainer>& src,
                   std::optional<DSModifiers>                ds      = std::nullopt,
                   const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B64, dstAddr, src, nullptr, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_store_b64");
        }

        DSStoreB64(const DSStoreB64& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStoreB64>(*this);
        }

        static int issueLatency()
        {
            return 3;
        }

        int getIssueLatency() const override
        {
            return issueLatency();
        }
    };

    struct DSStoreB96 : public DSStoreInstruction
    {
        DSStoreB96(const std::shared_ptr<RegisterContainer>& dstAddr,
                   const std::shared_ptr<RegisterContainer>& src,
                   std::optional<DSModifiers>                ds      = std::nullopt,
                   const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B96, dstAddr, src, nullptr, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_store_b96");
        }

        DSStoreB96(const DSStoreB96& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStoreB96>(*this);
        }

        //TODO: fill with correct value
        static int issueLatency()
        {
            return 4;
        }
    };

    struct DSStoreB128 : public DSStoreInstruction
    {
        DSStoreB128(const std::shared_ptr<RegisterContainer>& dstAddr,
                    const std::shared_ptr<RegisterContainer>& src,
                    std::optional<DSModifiers>                ds      = std::nullopt,
                    const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B128, dstAddr, src, nullptr, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_store_b128");
        }

        DSStoreB128(const DSStoreB128& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStoreB128>(*this);
        }

        static int issueLatency()
        {
            return 5;
        }

        int getIssueLatency() const override
        {
            return issueLatency();
        }
    };


    struct DSStoreB192 : public DSStoreInstruction
    {
        DSStoreB192(const std::shared_ptr<RegisterContainer>& dstAddr,
                    const std::shared_ptr<RegisterContainer>& src,
                    std::optional<DSModifiers>                ds      = std::nullopt,
                    const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B192, dstAddr, src, nullptr, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_store_b192");
        }

        DSStoreB192(const DSStoreB192& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStoreB192>(*this);
        }

        static int issueLatency()
        {
            return 8;
        }

        std::string getArgStr2(bool upper = false) const
        {
            auto srcCopy = RegisterContainer(*dynamic_cast<RegisterContainer*>(src0.get()));
            int  regNum  = 4;
            if(upper)
            {
                srcCopy.advanceBy(regNum);
                srcCopy.regNum                = 2;
            }
            else
            {
                srcCopy.regNum = 4;
            }
            return dstAddr->toString() + ", " + srcCopy.toString();
        }

        int getIssueLatency() const override
        {
            return issueLatency();
        }

        std::string toString() const override
        {
            // Prepare first instruction
            std::string instStr = kernel().isaVersion[0] < 11 ?
                "ds_write_b128" :
                "ds_store_b128";
            std::string kStr = instStr + " " + getArgStr2();
            if(ds)
                kStr += ds->toString();

            // Prepare second instruction
            instStr = kernel().isaVersion[0] < 11 ?
                "ds_write_b64" :
                "ds_store_b64";
            std::string kStr2 = instStr + " " + getArgStr2(true);
            auto dsCopy = ds ? std::make_shared<DSModifiers>(*ds) : std::make_shared<DSModifiers>();
            dsCopy->offset += 16;
            kStr2 += dsCopy->toString();
            kStr  = formatWithComment(kStr);
            kStr2 = formatWithComment(kStr2);
            // compute 2 different src vgpr msb
            auto srcCopyPtr = std::make_shared<RegisterContainer>(
                *dynamic_cast<RegisterContainer*>(src0.get()));
            int regNum         = 4;
            srcCopyPtr->regNum = regNum;
            srcCopyPtr->setMsb();
            setMsb(kStr, {dstAddr, srcCopyPtr}, nullptr);
            srcCopyPtr->advanceBy(regNum);
            srcCopyPtr->regNum                = 2;
            srcCopyPtr->setMsb();
            setMsb(kStr2, {dstAddr, srcCopyPtr}, nullptr);

            return kStr + kStr2;
        }
    };

    struct DSStoreB256 : public DSStoreInstruction
    {
        DSStoreB256(const std::shared_ptr<RegisterContainer>& dstAddr,
                    const std::shared_ptr<RegisterContainer>& src,
                    std::optional<DSModifiers>                ds      = std::nullopt,
                    const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B256, dstAddr, src, nullptr, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_store_b256");
        }

        DSStoreB256(const DSStoreB256& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStoreB256>(*this);
        }

        static int issueLatency()
        {
            return 10;
        }

        int getIssueLatency() const override
        {
            return issueLatency();
        }

        std::string getArgStr2(bool upper = false) const
        {
            auto srcCopy = RegisterContainer(*dynamic_cast<RegisterContainer*>(src0.get()));
            int  regNum  = srcCopy.regNum / 2;
            if(upper)
            {
                srcCopy.advanceBy(regNum);
            }
            srcCopy.regNum = regNum;
            return dstAddr->toString() + ", " + srcCopy.toString();
        }

        std::string toString() const override
        {
            std::string instStr = "ds_store_b128";
            if(kernel().isaVersion[0] < 11)
            {
                instStr = "ds_write_b128";
            }
            std::string kStr = instStr + " " + getArgStr2();
            if(ds)
                kStr += ds->toString();
            std::string kStr2 = instStr + " " + getArgStr2(true);
            auto dsCopy = ds ? std::make_shared<DSModifiers>(*ds) : std::make_shared<DSModifiers>();
            dsCopy->offset += 16;
            kStr2 += dsCopy->toString();
            kStr  = formatWithComment(kStr);
            kStr2 = formatWithComment(kStr2);
            // A store has no destination register: the address is source 0 and the data is
            // source 1, as in DSStoreB128/DSStoreB192. Each half has its own data registers,
            // so its VGPR MSB is recomputed after advancing.
            auto srcCopyPtr = std::make_shared<RegisterContainer>(
                *dynamic_cast<RegisterContainer*>(src0.get()));
            int regNum         = srcCopyPtr->regNum / 2;
            srcCopyPtr->regNum = regNum;
            srcCopyPtr->setMsb();
            setMsb(kStr, {dstAddr, srcCopyPtr}, nullptr);
            srcCopyPtr->advanceBy(regNum);
            srcCopyPtr->setMsb();
            setMsb(kStr2, {dstAddr, srcCopyPtr}, nullptr);
            return kStr + kStr2;
        }
    };

    struct DSStore2B32 : public DSStoreInstruction
    {
        DSStore2B32(const std::shared_ptr<RegisterContainer>& dstAddr,
                    const std::shared_ptr<RegisterContainer>& src0,
                    const std::shared_ptr<RegisterContainer>& src1,
                    std::optional<DSModifiers>                ds      = std::nullopt,
                    const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B32, dstAddr, src0, src1, ds, comment)
        {
            if(ds)
                ds->na = 2;
            setInst("ds_store2_b32");
        }

        DSStore2B32(const DSStore2B32& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStore2B32>(*this);
        }

        static int issueLatency()
        {
            return 3;
        }

        int getIssueLatency() const override
        {
            return issueLatency();
        }
    };

    struct DSStore2B64 : public DSStoreInstruction
    {
        DSStore2B64(const std::shared_ptr<RegisterContainer>& dstAddr,
                    const std::shared_ptr<RegisterContainer>& src0,
                    const std::shared_ptr<RegisterContainer>& src1,
                    std::optional<DSModifiers>                ds      = std::nullopt,
                    const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B64, dstAddr, src0, src1, ds, comment)
        {
            if(ds)
                ds->na = 2;
            setInst("ds_store2_b64");
        }

        DSStore2B64(const DSStore2B64& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSStore2B64>(*this);
        }

        static int issueLatency()
        {
            return 3;
        }

        int getIssueLatency() const override
        {
            return issueLatency();
        }
    };

    struct DSBPermuteB32 : public DSStoreInstruction
    {
        DSBPermuteB32(const std::shared_ptr<RegisterContainer>& dst,
                      const std::shared_ptr<RegisterContainer>& src0,
                      const std::shared_ptr<RegisterContainer>& src1,
                      std::optional<DSModifiers>                ds      = std::nullopt,
                      const std::string&                        comment = "")
            : DSStoreInstruction(InstType::INST_B32, dst, src0, src1, ds, comment)
        {
            if(ds)
                ds->na = 1;
            setInst("ds_bpermute_b32");
        }

        DSBPermuteB32(const DSBPermuteB32& other)
            : DSStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<DSBPermuteB32>(*this);
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            // ds_bpermute_b32 vgpr_rtn (VDST) , vgpr_a (ADDR) , vgpr_d0 (DATA0)
            //
            // dstAddr is VDST (TODO: the name is confusing.)
            return {dstAddr};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {src0, src1};
        }

        const std::vector<InstructionInput> getMsbSrcParams() const override
        {
            return {src0, src1};
        }

        const std::shared_ptr<Container> getMsbDstParam() const override
        {
            return dstAddr;
        }
    };

    struct SAtomicInc : public SMemAtomicIncInstruction
    {
        SAtomicInc(const std::shared_ptr<Container>& dst,
                   const std::shared_ptr<Container>& base,
                   const InstructionInput&           soffset,
                   std::optional<SMEMModifiers>      smem    = std::nullopt,
                   const std::string&                comment = "")
            : SMemAtomicIncInstruction(InstType::INST_B32, dst, base, soffset, smem, comment)
        {
        }

        SAtomicInc(const SAtomicInc& other)
            : SMemAtomicIncInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SAtomicInc>(*this);
        }
    };

    struct SAtomicCmpswapX2 : public AtomicReadWriteInstruction
    {
        SAtomicCmpswapX2(const std::shared_ptr<Container>& dst,
                         const std::shared_ptr<Container>& base,
                         const InstructionInput&           soffset,
                         std::optional<SMEMModifiers>      smem    = std::nullopt,
                         const std::string&                comment = "")
            : AtomicReadWriteInstruction(InstType::INST_B128, dst, base, soffset, smem, comment)
        {
            instStr = "s_atomic_cmpswap_x2";
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {dst, base, soffset};
        }

        SAtomicCmpswapX2(const SAtomicCmpswapX2& other)
            : AtomicReadWriteInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SAtomicCmpswapX2>(*this);
        }
    };

    struct SAtomicDec : public SMemAtomicDecInstruction
    {
        SAtomicDec(const std::shared_ptr<Container>& dst,
                   const std::shared_ptr<Container>& base,
                   std::optional<SMEMModifiers>      smem    = std::nullopt,
                   const std::string&                comment = "")
            : SMemAtomicDecInstruction(InstType::INST_B32, dst, base, smem, comment)
        {
        }

        SAtomicDec(const SAtomicDec& other)
            : SMemAtomicDecInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SAtomicDec>(*this);
        }
    };

    struct SAtomicUmaxX2 : public AtomicReadWriteInstruction
    {
        SAtomicUmaxX2(const std::shared_ptr<Container>& dst,
                      const std::shared_ptr<Container>& base,
                      const InstructionInput&           soffset,
                      std::optional<SMEMModifiers>      smem    = std::nullopt,
                      const std::string&                comment = "")
            : AtomicReadWriteInstruction(InstType::INST_B64, dst, base, soffset, smem, comment)
        {
            instStr = "s_atomic_umax_x2";
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {dst, base, soffset};
        }

        SAtomicUmaxX2(const SAtomicUmaxX2& other)
            : AtomicReadWriteInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SAtomicUmaxX2>(*this);
        }
    };

    struct SLoadB32 : public SMemLoadInstruction
    {
        SLoadB32(const std::shared_ptr<Container>& dst,
                 const std::shared_ptr<Container>& base,
                 const InstructionInput&           soffset,
                 std::optional<SMEMModifiers>      smem    = std::nullopt,
                 const std::string&                comment = "")
            : SMemLoadInstruction(InstType::INST_B32, dst, base, soffset, smem, comment)
        {
        }

        SLoadB32(const SLoadB32& other)
            : SMemLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SLoadB32>(*this);
        }
    };

    struct SLoadB64 : public SMemLoadInstruction
    {
        SLoadB64(const std::shared_ptr<Container>& dst,
                 const std::shared_ptr<Container>& base,
                 const InstructionInput&           soffset,
                 std::optional<SMEMModifiers>      smem    = std::nullopt,
                 const std::string&                comment = "")
            : SMemLoadInstruction(InstType::INST_B64, dst, base, soffset, smem, comment)
        {
        }

        SLoadB64(const SLoadB64& other)
            : SMemLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SLoadB64>(*this);
        }
    };

    struct SLoadB128 : public SMemLoadInstruction
    {
        SLoadB128(const std::shared_ptr<Container>& dst,
                  const std::shared_ptr<Container>& base,
                  const InstructionInput&           soffset,
                  std::optional<SMEMModifiers>      smem    = std::nullopt,
                  const std::string&                comment = "")
            : SMemLoadInstruction(InstType::INST_B128, dst, base, soffset, smem, comment)
        {
        }

        SLoadB128(const SLoadB128& other)
            : SMemLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SLoadB128>(*this);
        }
    };

    struct SLoadB256 : public SMemLoadInstruction
    {
        SLoadB256(const std::shared_ptr<Container>& dst,
                  const std::shared_ptr<Container>& base,
                  const InstructionInput&           soffset,
                  std::optional<SMEMModifiers>      smem    = std::nullopt,
                  const std::string&                comment = "")
            : SMemLoadInstruction(InstType::INST_B256, dst, base, soffset, smem, comment)
        {
        }

        SLoadB256(const SLoadB256& other)
            : SMemLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SLoadB256>(*this);
        }
    };

    struct SLoadB512 : public SMemLoadInstruction
    {
        SLoadB512(const std::shared_ptr<Container>& dst,
                  const std::shared_ptr<Container>& base,
                  const InstructionInput&           soffset,
                  std::optional<SMEMModifiers>      smem    = std::nullopt,
                  const std::string&                comment = "")
            : SMemLoadInstruction(InstType::INST_B512, dst, base, soffset, smem, comment)
        {
        }

        SLoadB512(const SLoadB512& other)
            : SMemLoadInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SLoadB512>(*this);
        }
    };

    struct SStoreB32 : public SMemStoreInstruction
    {
        SStoreB32(const std::shared_ptr<Container>& src,
                  const std::shared_ptr<Container>& base,
                  const InstructionInput&           soffset,
                  std::optional<SMEMModifiers>      smem    = std::nullopt,
                  const std::string&                comment = "")
            : SMemStoreInstruction(InstType::INST_B32, src, base, soffset, smem, comment)
        {
        }

        SStoreB32(const SStoreB32& other)
            : SMemStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SStoreB32>(*this);
        }
    };

    struct SStoreB64 : public SMemStoreInstruction
    {
        SStoreB64(const std::shared_ptr<Container>& src,
                  const std::shared_ptr<Container>& base,
                  const InstructionInput&           soffset,
                  std::optional<SMEMModifiers>      smem    = std::nullopt,
                  const std::string&                comment = "")
            : SMemStoreInstruction(InstType::INST_B64, src, base, soffset, smem, comment)
        {
        }

        SStoreB64(const SStoreB64& other)
            : SMemStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SStoreB64>(*this);
        }
    };

    struct SStoreB128 : public SMemStoreInstruction
    {
        SStoreB128(const std::shared_ptr<Container>& src,
                   const std::shared_ptr<Container>& base,
                   const InstructionInput&           soffset,
                   std::optional<SMEMModifiers>      smem    = std::nullopt,
                   const std::string&                comment = "")
            : SMemStoreInstruction(InstType::INST_B128, src, base, soffset, smem, comment)
        {
        }

        SStoreB128(const SStoreB128& other)
            : SMemStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SStoreB128>(*this);
        }
    };

    struct SStoreB256 : public SMemStoreInstruction
    {
        SStoreB256(const std::shared_ptr<Container>& src,
                   const std::shared_ptr<Container>& base,
                   const InstructionInput&           soffset,
                   std::optional<SMEMModifiers>      smem    = std::nullopt,
                   const std::string&                comment = "")
            : SMemStoreInstruction(InstType::INST_B256, src, base, soffset, smem, comment)
        {
        }

        SStoreB256(const SStoreB256& other)
            : SMemStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SStoreB256>(*this);
        }
    };

    struct SStoreB512 : public SMemStoreInstruction
    {
        SStoreB512(const std::shared_ptr<Container>& src,
                   const std::shared_ptr<Container>& base,
                   const InstructionInput&           soffset,
                   std::optional<SMEMModifiers>      smem    = std::nullopt,
                   const std::string&                comment = "")
            : SMemStoreInstruction(InstType::INST_B512, src, base, soffset, smem, comment)
        {
        }

        SStoreB512(const SStoreB512& other)
            : SMemStoreInstruction(other)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<SStoreB512>(*this);
        }
    };

    struct TensorLoadToLds : public Instruction
    {
        using ContainerPtr    = std::shared_ptr<Container>;
        using RegContainerPtr = std::shared_ptr<RegisterContainer>;
        TensorLoadToLds(const RegContainerPtr&         group0,
                        const RegContainerPtr&         group1,
                        const RegContainerPtr&         group2,
                        const RegContainerPtr&         group3,
                        const std::string&             comment = std::string(),
                        std::optional<TENSORModifiers> tensor  = std::nullopt)
            : Instruction(InstType::INST_TDM, comment)
            , tensor(tensor)
            , group0(group0)
            , group1(group1)
            , group2(group2)
            , group3(group3)
        {
            using std::begin;
            using std::end;
            const auto& params = getParams();

            if(std::any_of(begin(params), end(params), [](const InstructionInput& in) {
                   return std::dynamic_pointer_cast<RegisterContainer>(std::get<ContainerPtr>(in))
                              ->regType
                          != "s";
               }))
            {
                throw std::invalid_argument("TensorLoadToLds only supports sgpr as operands only");
            }

            setInst("tensor_load_to_lds");
        }

        TensorLoadToLds(const TensorLoadToLds& other)
            : Instruction(other)
            , tensor(other.tensor)
            , group0(other.group0)
            , group1(other.group1)
            , group2(other.group2)
            , group3(other.group3)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<TensorLoadToLds>(*this);
        }

        std::vector<InstructionInput> getParams() const override
        {
            if(group2 && group3)
            {
                return {group0, group1, group2, group3};
            }

            return {group0, group1};
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            if(group2 && group3)
            {
                return {group0, group1, group2, group3};
            }

            return {group0, group1};
        }

        std::string getArgStr() const
        {
            std::stringstream ss;
            const auto&       params = getParams();
            for(size_t i = 0; i < params.size(); ++i)
            {
                ss << std::get<ContainerPtr>(params.at(i))->toString();

                if(i + 1 != params.size())
                {
                    ss << ", ";
                }
            }
            return ss.str();
        }

        std::string toString() const override
        {
            auto kStr = preStr() + " " + getArgStr();
            if(tensor)
            {
                kStr += tensor->toString();
            }
            return formatWithComment(kStr);
        }

        std::optional<TENSORModifiers> tensor;

    private:
        RegContainerPtr group0;
        RegContainerPtr group1;
        RegContainerPtr group2;
        RegContainerPtr group3;
    };

    struct TensorStoreFromLds : public Instruction
    {
        using ContainerPtr    = std::shared_ptr<Container>;
        using RegContainerPtr = std::shared_ptr<RegisterContainer>;
        TensorStoreFromLds(const RegContainerPtr&         group0,
                           const RegContainerPtr&         group1,
                           const RegContainerPtr&         group2,
                           const RegContainerPtr&         group3,
                           const std::string&             comment = std::string(),
                           std::optional<TENSORModifiers> tensor  = std::nullopt)
            : Instruction(InstType::INST_TDM, comment)
            , tensor(tensor)
            , group0(group0)
            , group1(group1)
            , group2(group2)
            , group3(group3)
        {
            // getParams() drops a lone group2 or group3, so a half-specified pair is an error.
            if(static_cast<bool>(group2) != static_cast<bool>(group3))
            {
                throw std::invalid_argument(
                    "TensorStoreFromLds requires group2 and group3 to be both set or both null");
            }
            using std::begin;
            using std::end;
            const auto& params = getParams();

            if(std::any_of(begin(params), end(params), [](const InstructionInput& in) {
                   auto reg = std::dynamic_pointer_cast<RegisterContainer>(std::get<ContainerPtr>(in));
                   return !reg || reg->regType != "s";
               }))
            {
                throw std::invalid_argument("TensorStoreFromLds only supports sgpr operands");
            }

            setInst("tensor_store_from_lds");
        }

        TensorStoreFromLds(const TensorStoreFromLds& other)
            : Instruction(other)
            , tensor(other.tensor)
            , group0(other.group0)
            , group1(other.group1)
            , group2(other.group2)
            , group3(other.group3)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<TensorStoreFromLds>(*this);
        }

        std::vector<InstructionInput> getParams() const override
        {
            if(group2 && group3)
            {
                return {group0, group1, group2, group3};
            }

            return {group0, group1};
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            if(group2 && group3)
            {
                return {group0, group1, group2, group3};
            }

            return {group0, group1};
        }

        std::string getArgStr() const
        {
            std::stringstream ss;
            const auto&       params = getParams();
            for(size_t i = 0; i < params.size(); ++i)
            {
                ss << std::get<ContainerPtr>(params.at(i))->toString();

                if(i + 1 != params.size())
                {
                    ss << ", ";
                }
            }
            return ss.str();
        }

        std::string toString() const override
        {
            auto kStr = preStr() + " " + getArgStr();
            if(tensor)
            {
                kStr += tensor->toString();
            }
            return formatWithComment(kStr);
        }

        std::optional<TENSORModifiers> tensor;

    private:
        RegContainerPtr group0;
        RegContainerPtr group1;
        RegContainerPtr group2;
        RegContainerPtr group3;
    };

    struct GlobalPrefetchB8 : public Instruction
    {
        GlobalPrefetchB8(const std::shared_ptr<Container>&    v_addr,
                         const std::shared_ptr<Container>&    s_addr,
                         const std::optional<GLOBALModifiers> gm = std::nullopt,
                         const std::string&             comment = "")
            : Instruction(InstType::INST_NOTYPE, comment)
            , v_addr(v_addr)
            , s_addr(s_addr)
            , gm(gm)
        {
            if(capOrDefault(getAsmCaps(), "HasGlobalPrefetch"))
            {
                setInst("global_prefetch_b8");
            }
            else
            {
                throw std::runtime_error("global_prefetch_b8 is not supported.");
            }
        }

        GlobalPrefetchB8(const GlobalPrefetchB8& other)
            : GlobalPrefetchB8(other.v_addr ? other.v_addr->clone() : nullptr,
                               other.s_addr ? other.s_addr->clone() : nullptr,
                               other.gm,
                               other.comment)
        {
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<GlobalPrefetchB8>(*this);
        }

        std::vector<InstructionInput> getParams() const override
        {
            return {v_addr, s_addr};
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            return {};
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return {v_addr, s_addr};
        }

        std::string toString() const override
        {
            std::string kStr = instStr;
            if(v_addr && !v_addr->toString().empty())
            {
                kStr += " " + v_addr->toString();
            }
            if(s_addr && !s_addr->toString().empty())
            {
                kStr += ", " + s_addr->toString();
            }
            else{
                kStr += ", off";
            }
            if(gm)
                kStr += gm->toString();

            kStr = formatWithComment(kStr);
            setMsb(kStr, {v_addr, s_addr}, nullptr);
            return kStr;
        }

        // Read-only access to the temporal-hint / cache-scope modifiers
        // (gfx1250 gl2-prefetch). Lets consumers (e.g. the StinkyTofu converter)
        // read them directly instead of re-parsing the emitted instruction string.
        const std::optional<GLOBALModifiers>& getModifier() const { return gm; }

    private:
        std::shared_ptr<Container> v_addr;
        std::shared_ptr<Container> s_addr;
        std::optional<GLOBALModifiers> gm;
    };
} // namespace rocisa
