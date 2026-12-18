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
#include "base.hpp"
#include "container.hpp"
#include "enum.hpp"
#include "format.hpp"
#include "helper.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using InstructionInput = std::variant<std::shared_ptr<rocisa::Container>, int, double, std::string>;

namespace rocisa
{
    inline std::string InstructionInputToString(const InstructionInput& input)
    {
        return std::visit(
            [](auto&& arg) -> std::string {
                using T = std::decay_t<decltype(arg)>;
                if constexpr(std::is_same_v<T, std::shared_ptr<rocisa::Container>>)
                {
                    return arg->toString();
                }
                else if constexpr(std::is_same_v<T, int>)
                {
                    return std::to_string(arg);
                }
                else if constexpr(std::is_same_v<T, double>)
                {
                    char buffer[32];
                    snprintf(buffer, sizeof(buffer), "%.17g", arg);
                    auto s = std::string(buffer);
                    if(s.find('.') == std::string::npos && s.find('e') == std::string::npos)
                    {
                        s += ".0";
                    }
                    return s;
                }
                else if constexpr(std::is_same_v<T, std::string>)
                {
                    return arg;
                }
            },
            input);
    }

    inline InstructionInput copyInstructionInput(const InstructionInput& src)
    {
        InstructionInput dst;
        std::visit(
            [&dst](auto&& arg) -> void {
                using T = std::decay_t<decltype(arg)>;
                if constexpr(std::is_same_v<T, std::shared_ptr<rocisa::Container>>)
                {
                    dst = arg->clone();
                }
                else
                {
                    dst = arg;
                }
            },
            src);
        return std::move(dst);
    }

    inline void splitSrcs(const std::vector<InstructionInput>& srcs,
                          std::vector<InstructionInput>&       srcs1,
                          std::vector<InstructionInput>&       srcs2)
    {
        for(const auto& s : srcs)
        {
            std::visit(
                [&srcs1, &srcs2](auto&& arg) -> void {
                    using T = std::decay_t<decltype(arg)>;
                    if constexpr(std::is_same_v<T, std::shared_ptr<rocisa::Container>>)
                    {
                        auto regContainer = std::dynamic_pointer_cast<RegisterContainer>(arg);

                        auto [r1, r2] = regContainer->splitRegContainer();
                        srcs1.push_back(r1);
                        srcs2.push_back(r2);
                    }
                    else
                    {
                        srcs1.push_back(arg);
                        srcs2.push_back(arg);
                    }
                },
                s);
        }
    }

    // Splits the sources of a 64-bit integer add into its low and high 32-bit halves. A register
    // pair splits into its two registers. An immediate splits into its low 32 bits and its high
    // 32 bits, the sign extension for a 32-bit value; copying the immediate into both halves, as
    // splitSrcs does for packed operations, would also add it times 2^32. An immediate above 2^31
    // reaches here as a double holding an integer. A symbol cannot be split and is rejected.
    // A double is exact only below 2^53 in magnitude; at or beyond that, a Python integer may
    // have been rounded on its way in, so it is rejected rather than split as another value.
    inline void splitSrcs64(const std::vector<InstructionInput>& srcs,
                            std::vector<InstructionInput>&       srcs1,
                            std::vector<InstructionInput>&       srcs2)
    {
        for(const auto& s : srcs)
        {
            std::visit(
                [&srcs1, &srcs2](auto&& arg) -> void {
                    using T = std::decay_t<decltype(arg)>;
                    if constexpr(std::is_same_v<T, std::shared_ptr<rocisa::Container>>)
                    {
                        auto regContainer = std::dynamic_pointer_cast<RegisterContainer>(arg);

                        auto [r1, r2] = regContainer->splitRegContainer();
                        srcs1.push_back(r1);
                        srcs2.push_back(r2);
                    }
                    else if constexpr(std::is_same_v<T, int>)
                    {
                        srcs1.push_back(arg);
                        srcs2.push_back(arg < 0 ? -1 : 0);
                    }
                    else if constexpr(std::is_same_v<T, double>)
                    {
                        if(arg != std::trunc(arg) || std::fabs(arg) >= 0x1p53)
                            throw std::invalid_argument(
                                "64-bit add: cannot split immediate " + std::to_string(arg)
                                + ", which is not an integer below 2^53 in magnitude, into"
                                  " 32-bit halves");
                        const uint64_t v = static_cast<uint64_t>(static_cast<int64_t>(arg));
                        srcs1.push_back(static_cast<int>(static_cast<uint32_t>(v)));
                        srcs2.push_back(static_cast<int>(static_cast<uint32_t>(v >> 32)));
                    }
                    else
                    {
                        throw std::invalid_argument("64-bit add: cannot split immediate '" + arg
                                                    + "' into 32-bit halves");
                    }
                },
                s);
        }
    }

    // What a GIR action does.  Values mirror StinkyTofu's GirActionKind; the converter casts.
    enum class GirActionKind : uint8_t
    {
        Other,
        Ds,
        Tensor,
        Wmma
    };

    // One shared-memory touch this instruction makes.  It is a fact ABOUT THE INSTRUCTION, so it
    // rides on it rather than in a side table the frame contract keys by action id.
    struct GirAccess
    {
        bool isWrite    = false;
        int  operand    = -1; // id of the (operand, region) pair this touch names
        int  ring       = 1;
        int  genId      = -1; // -1 = not bound to a generation
        int  gdelta     = 0;
        int  absolute   = -1; // -1 = relative, not pinned
        bool crossAgent = false;
    };

    struct GirActionData
    {
        uint64_t               actionId     = 0;
        uint64_t               anchorAction = 0;
        GirActionKind          kind         = GirActionKind::Other;
        std::vector<GirAccess> accesses;
    };

    struct Instruction : public Item
    {
        InstType                      instType;
        std::string                   comment;
        std::string                   instStr;
        bool                          outputInlineAsm;
        std::shared_ptr<MemTokenData> m_memToken;
        // Complete GIR semantic action record carried with every physical realization.
        std::shared_ptr<GirActionData> m_girAction;

        Instruction(InstType instType, const std::string& comment = "")
            : instType(instType)
            , comment(comment)
            , instStr("")
            , outputInlineAsm(false)
        {
        }

        Instruction(const Instruction& other)
            : Item(other)
            , instType(other.instType)
            , comment(other.comment)
            , instStr(other.instStr)
            , outputInlineAsm(other.outputInlineAsm)
            , m_memToken(other.m_memToken ? std::make_shared<MemTokenData>(*other.m_memToken)
                                          : nullptr)
            , m_girAction(other.m_girAction ? std::make_shared<GirActionData>(*other.m_girAction)
                                            : nullptr)
        {
        }

        void setMemToken(const std::shared_ptr<MemTokenData>& token)
        {
            m_memToken = token;
        }

        std::shared_ptr<MemTokenData> getMemToken() const
        {
            return m_memToken;
        }

        void setGirActionData(uint64_t                      actionId,
                              uint64_t                      anchorAction,
                              GirActionKind                 kind,
                              const std::vector<GirAccess>& accesses)
        {
            m_girAction = std::make_shared<GirActionData>(
                GirActionData{actionId, anchorAction, kind, accesses});
        }

        std::shared_ptr<GirActionData> getGirActionData() const
        {
            return m_girAction;
        }

        std::shared_ptr<Item> clone() const override
        {
            std::cout << typeid(*this).name() << std::endl;
            throw std::runtime_error("You should override clone function in derived class");
            return std::make_shared<Item>("");
        }

        void setInlineAsm(bool isTrue)
        {
            outputInlineAsm = isTrue;
        }

        std::string formatOnly(const std::string& instStr, const std::string& comment) const
        {
            return formatStr(outputInlineAsm,
                             instStr,
                             comment,
                             rocIsa::getInstance().getOutputOptions().outputNoComment);
        }

        std::string formatWithComment(const std::string& instStr) const
        {
            return formatStr(outputInlineAsm,
                             instStr,
                             comment,
                             rocIsa::getInstance().getOutputOptions().outputNoComment);
        }

        std::string formatWithExtraComment(const std::string& instStr,
                                           const std::string& extraComment) const
        {
            std::string combinedComment = comment + extraComment;
            return formatStr(outputInlineAsm,
                             instStr,
                             combinedComment,
                             rocIsa::getInstance().getOutputOptions().outputNoComment);
        }

        void setInst(const std::string& instStr)
        {
            this->instStr = instStr;
        }

        virtual std::string preStr() const
        {
            return instStr;
        }

        std::string toString() const override
        {
            throw std::runtime_error("You should override toString function in derived class");
            return "";
        }

        void setMsb(std::string&                         kStr,
                    const std::vector<InstructionInput>& srcs,
                    const std::shared_ptr<Container>&    dst) const
        {
            if(!capOrDefault(getAsmCaps(), "HasVgprMSB"))
                return;

            int  msbSrc[3] = {0, 0, 0};
            int  msbDst    = 0;
            bool hasVgpr   = false;
            assert(srcs.size() <= 3);
            for(int i = 0; i < srcs.size(); i++)
            {
                if(std::holds_alternative<std::shared_ptr<Container>>(srcs[i])
                   && std::get<std::shared_ptr<Container>>(srcs[i]) != nullptr)
                {
                    auto gpr = dynamic_cast<RegisterContainer*>(
                        std::get<std::shared_ptr<Container>>(srcs[i]).get());
                    if(gpr && gpr->regType == "v")
                    {
                        msbSrc[i] = gpr->msb;
                        hasVgpr   = true;
                    }
                }
            }
            // dst
            if(dst)
            {
                std::string s   = dst->toString();
                auto        gpr = dynamic_cast<RegisterContainer*>(dst.get());
                if(gpr && gpr->regType == "v")
                {
                    msbDst  = gpr->msb;
                    hasVgpr = true;
                }
            }
            if(!hasVgpr)
            {
                if(getVgprMsb() == -1)
                    // Base layer WA: -2 means no-vgpr inst
                    rocIsa::getInstance().setVgprMsb(-2);
                return;
            }
            int newVal = msbSrc[0] + (msbSrc[1] << 2) + (msbSrc[2] << 4) + (msbDst << 6);
            int oriVal = getVgprMsb();
            if(newVal != oriVal && !outputInlineAsm)
            {
                // Base layer WA: need to store previous msb value in [15:8] bits.
                //int setVal = oriVal < 0? newVal : newVal + (oriVal << 8);
                // only set newVal until compiler support it
                int         setVal     = newVal;
                std::string msbStr     = "s_set_vgpr_msb " + std::to_string(setVal);
                std::string msbComment = std::string(
                    "src0: " + std::to_string(msbSrc[0]) + ", src1: " + std::to_string(msbSrc[1])
                    + ", src2: " + std::to_string(msbSrc[2]) + ", dst: " + std::to_string(msbDst));
                msbStr = formatStr(false, msbStr, msbComment, false);
                // Base layer WA: add a no-vgpr inst if oriVal is non-determined and right after label
                if(oriVal == -1)
                    msbStr = "s_nop 0\n" + msbStr;
                kStr = msbStr + kStr;
                rocIsa::getInstance().setVgprMsb(newVal);
            }
        }

        virtual std::vector<InstructionInput> getParams() const = 0;

        virtual std::vector<InstructionInput> getDstParams() const = 0;
        virtual std::vector<InstructionInput> getSrcParams() const = 0;

        virtual int getIssueLatency() const
        {
            return 1; // Default issue latency is 1, should be overridden in derived classes
        }

        virtual int getIssueCycles() const
        {
            return 1; // Default issue cycles is 1, should be overridden in derived classes
        }
    };

    struct LoweredInstructions
    {
        std::shared_ptr<Instruction>              single;
        std::vector<std::shared_ptr<Instruction>> many;
        size_t                                    count = 0;

        void push(std::shared_ptr<Instruction> inst)
        {
            if(count == 0)
            {
                single = std::move(inst);
            }
            else
            {
                if(count == 1)
                {
                    many.reserve(4);
                    many.push_back(std::move(single));
                }
                many.push_back(std::move(inst));
            }
            ++count;
        }
    };

    struct CompositeInstruction : public Instruction
    {
        std::shared_ptr<Container>    dst;
        std::vector<InstructionInput> srcs;

        CompositeInstruction(InstType                          instType,
                             const std::shared_ptr<Container>& dst,
                             std::vector<InstructionInput>     srcs,
                             const std::string&                comment = "")
            : Instruction(instType, comment)
            , dst(dst)
            , srcs(std::move(srcs))
        {
        }

        CompositeInstruction(const CompositeInstruction& other)
            : Instruction(other)
            , dst(other.dst ? other.dst->clone() : nullptr)
        {
            for(auto& src : other.srcs)
            {
                srcs.push_back([](const InstructionInput& input) -> InstructionInput {
                    return std::visit(
                        [](auto&& arg) -> InstructionInput {
                            using T = std::decay_t<decltype(arg)>;
                            if constexpr(std::is_same_v<T, std::shared_ptr<rocisa::Container>>)
                            {
                                return arg->clone();
                            }
                            else
                            {
                                return arg;
                            }
                        },
                        input);
                }(src));
            }
        }

        virtual std::vector<std::shared_ptr<Instruction>> setupInstructions() const
        {
            return {};
        };

        std::vector<std::shared_ptr<Instruction>> getInstructions()
        {
            return setupInstructions();
        }

        std::vector<InstructionInput> getParams() const override
        {
            std::vector<InstructionInput> plist;
            if(dst)
            {
                plist.push_back(dst);
            }
            if(!srcs.empty())
            {
                plist.insert(plist.end(), srcs.begin(), srcs.end());
            }
            return plist;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            std::vector<InstructionInput> dsts;
            if(dst)
            {
                dsts.push_back(dst);
            }
            return dsts;
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return srcs;
        }

        std::string toString() const override
        {
            LoweredInstructions lowered;
            lowerInstructions(lowered);
            if(lowered.count == 1)
                return lowered.single->toString();

            std::string result;
            for(const auto& inst : lowered.many)
            {
                if(!result.empty())
                {
                    result += "\n";
                }
                result += inst->toString();
            }
            return result;
        }

        virtual void lowerInstructions(LoweredInstructions& out) const
        {
            for(auto& inst : setupInstructions())
                out.push(std::move(inst));
        }

    protected:
        std::vector<std::shared_ptr<Instruction>> lowerToVector() const
        {
            LoweredInstructions out;
            lowerInstructions(out);
            if(out.count >= 2)
                return std::move(out.many);

            std::vector<std::shared_ptr<Instruction>> instructions;
            if(out.count == 1)
                instructions.push_back(std::move(out.single));
            return instructions;
        }
    };

    struct CommonInstruction : public Instruction
    {
        std::shared_ptr<Container>    dst;
        std::shared_ptr<Container>    dst1; // Usually we don't need this
        std::vector<InstructionInput> srcs;
        std::optional<DPPModifiers>   dpp;
        std::optional<SDWAModifiers>  sdwa;
        std::optional<VOP3PModifiers> vop3;

        CommonInstruction(InstType                          instType,
                          const std::shared_ptr<Container>& dst,
                          std::vector<InstructionInput>     srcs,
                          std::optional<DPPModifiers>       dpp     = std::nullopt,
                          std::optional<SDWAModifiers>      sdwa    = std::nullopt,
                          std::optional<VOP3PModifiers>     vop3    = std::nullopt,
                          const std::string&                comment = "")
            : Instruction(instType, comment)
            , dst(dst)
            , dst1(nullptr)
            , srcs(std::move(srcs))
            , dpp(dpp)
            , sdwa(sdwa)
            , vop3(vop3)
        {
        }

        CommonInstruction(const CommonInstruction& other)
            : Instruction(other)
            , dst(other.dst ? other.dst->clone() : nullptr)
            , dst1(other.dst1 ? other.dst1->clone() : nullptr)
            , dpp(other.dpp)
            , sdwa(other.sdwa)
            , vop3(other.vop3)
        {
            for(auto& src : other.srcs)
            {
                srcs.push_back([](const InstructionInput& input) -> InstructionInput {
                    return std::visit(
                        [](auto&& arg) -> InstructionInput {
                            using T = std::decay_t<decltype(arg)>;
                            if constexpr(std::is_same_v<T, std::shared_ptr<rocisa::Container>>)
                            {
                                return arg->clone();
                            }
                            else
                            {
                                return arg;
                            }
                        },
                        input);
                }(src));
            }
        }

        virtual std::string getArgStr() const
        {
            std::string kStr;
            if(dst && !dst->toString().empty())
            {
                kStr += dst->toString();
            }
            if(dst1 && !dst1->toString().empty())
            {
                if(!kStr.empty())
                {
                    kStr += ", ";
                }
                kStr += dst1->toString();
            }
            if(!srcs.empty())
            {
                if(!kStr.empty())
                {
                    kStr += ", ";
                }
                kStr += InstructionInputToString(srcs[0]);
            }
            for(size_t i = 1; i < srcs.size(); ++i)
            {
                kStr += ", " + InstructionInputToString(srcs[i]);
            }
            return kStr;
        }

        size_t getParamCount() const
        {
            return srcs.size() + bool(dst) + bool(dst1);
        }

        template <typename Visitor>
        void forEachParam(Visitor&& visit) const
        {
            if(dst)
                visit(dst);
            if(dst1)
                visit(dst1);
            for(const auto& src : srcs)
                visit(src);
        }

        // The register passes use forEachParam directly. Keep their operand order
        // identical to the materialized list for every common instruction.
        std::vector<InstructionInput> getParams() const final
        {
            std::vector<InstructionInput> params;
            params.reserve(getParamCount());
            forEachParam([&](const auto& param) { params.emplace_back(param); });
            return params;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            std::vector<InstructionInput> dsts;
            if(dst)
            {
                dsts.push_back(dst);
            }
            if(dst1)
            {
                dsts.push_back(dst1);
            }
            return dsts;
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            return srcs;
        }

        std::string toString() const override
        {
            auto        newInstStr = preStr();
            std::string kStr       = newInstStr + " " + getArgStr();
            if(dpp)
            {
                kStr += dpp->toString();
            }
            if(sdwa)
            {
                kStr += sdwa->toString();
            }
            if(vop3)
            {
                kStr += vop3->toString();
            }
            kStr = formatWithComment(kStr);
            setMsb(kStr, srcs, dst);
            return kStr;
        }
    };

    struct MacroInstruction : public Instruction
    {
        std::string                   name;
        std::vector<InstructionInput> args;

        MacroInstruction(const std::string&                   name,
                         const std::vector<InstructionInput>& args,
                         const std::string&                   comment = "")
            : Instruction(InstType::INST_MACRO, comment)
            , name(name)
            , args(args)
        {
        }

        MacroInstruction(const MacroInstruction& other)
            : Instruction(other)
            , name(other.name)
        {
            for(auto& arg : other.args)
            {
                args.push_back([](const InstructionInput& input) -> InstructionInput {
                    return std::visit(
                        [](auto&& arg) -> InstructionInput {
                            using T = std::decay_t<decltype(arg)>;
                            if constexpr(std::is_same_v<T, std::shared_ptr<rocisa::Container>>)
                            {
                                return arg->clone();
                            }
                            else
                            {
                                return arg;
                            }
                        },
                        input);
                }(arg));
            }
        }

        std::shared_ptr<Item> clone() const override
        {
            return std::make_shared<MacroInstruction>(*this);
        }

        std::vector<InstructionInput> getParams() const override
        {
            return args;
        }

        std::vector<InstructionInput> getDstParams() const override
        {
            throw std::runtime_error("MacroInstruction does not have destination parameters");
            return {}; // Macro instructions do not have destination parameters
        }

        std::vector<InstructionInput> getSrcParams() const override
        {
            throw std::runtime_error("MacroInstruction does not have source parameters");
            return args; // All arguments are treated as source parameters
        }

        std::string getArgStr() const
        {
            std::string kStr;
            if(!args.empty())
            {
                kStr += " " + InstructionInputToString(args[0]);
                for(size_t i = 1; i < args.size(); ++i)
                {
                    kStr += ", " + InstructionInputToString(args[i]);
                }
            }
            return kStr;
        }

        std::string toString() const override
        {
            return formatWithComment(name + getArgStr());
        }
    };
} // namespace rocisa
