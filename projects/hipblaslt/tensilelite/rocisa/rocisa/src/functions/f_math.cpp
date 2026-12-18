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
#include "functions/f_math.hpp"
#include "stinkytofu/codegen/ScalarMath.hpp"
#include "stinkytofu/pipeline/BackendRegistry.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

namespace rocisa
{
    // template of vectorStaticDivide
    template std::shared_ptr<Module> vectorStaticDivideAndRemainder<int, int>(
        int, int, int, int, std::optional<ContinuousRegister>, bool, const std::string&);
    template std::shared_ptr<Module> vectorStaticDivideAndRemainder<int, std::string>(
        int, int, std::string, int, std::optional<ContinuousRegister>, bool, const std::string&);
    template std::shared_ptr<Module> vectorStaticDivideAndRemainder<std::string, int>(
        std::string, int, int, int, std::optional<ContinuousRegister>, bool, const std::string&);
    template std::shared_ptr<Module> vectorStaticDivide<int, int>(
        int, int, int, std::optional<ContinuousRegister>, const std::string&);
    template std::shared_ptr<Module> vectorStaticDivide<int, std::string>(
        int, std::string, int, std::optional<ContinuousRegister>, const std::string&);
    template std::shared_ptr<Module> vectorStaticDivide<std::string, std::string>(
        std::string, std::string, int, std::optional<ContinuousRegister>, const std::string&);
    // template of vectorStaticRemainder
    template std::shared_ptr<Module>
        vectorStaticRemainder<int, int>(int,
                                        int,
                                        int,
                                        int,
                                        std::optional<ContinuousRegister>,
                                        std::optional<ContinuousRegister>,
                                        const std::string&);
    template std::shared_ptr<Module>
        vectorStaticRemainder<int, std::string>(int,
                                                int,
                                                std::string,
                                                int,
                                                std::optional<ContinuousRegister>,
                                                std::optional<ContinuousRegister>,
                                                const std::string&);
    template std::shared_ptr<Module>
        vectorStaticRemainder<std::string, int>(int,
                                                std::string,
                                                int,
                                                int,
                                                std::optional<ContinuousRegister>,
                                                std::optional<ContinuousRegister>,
                                                const std::string&);
    // template of scalarStaticDivideAndRemainder
    template std::shared_ptr<Module> scalarStaticDivideAndRemainder<int, int, int>(
        int, int, int, int, std::optional<ContinuousRegister>, int);
    template std::shared_ptr<Module> scalarStaticDivideAndRemainder<int, int, std::string>(
        int, int, std::string, int, std::optional<ContinuousRegister>, int);
    template std::shared_ptr<Module> scalarStaticDivideAndRemainder<int, std::string, int>(
        int, std::string, int, int, std::optional<ContinuousRegister>, int);
    template std::shared_ptr<Module> scalarStaticDivideAndRemainder<std::string, int, std::string>(
        std::string, int, std::string, int, std::optional<ContinuousRegister>, int);
    template std::shared_ptr<Module> scalarStaticDivideAndRemainder<int, std::string, std::string>(
        int, std::string, std::string, int, std::optional<ContinuousRegister>, int);
    template std::shared_ptr<Module>
        scalarStaticDivideAndRemainder<int, int, std::shared_ptr<RegisterContainer>>(
            int,
            int,
            std::shared_ptr<RegisterContainer>,
            int,
            std::optional<ContinuousRegister>,
            int);
    // template of scalarStaticCeilDivide
    template std::shared_ptr<Module> scalarStaticCeilDivide<std::shared_ptr<RegisterContainer>,
                                                            std::shared_ptr<RegisterContainer>>(
        std::shared_ptr<RegisterContainer>,
        std::shared_ptr<RegisterContainer>,
        int,
        std::optional<ContinuousRegister>);
    // template of scalarUInt24DivideAndRemainder
    #define ExplicitInstantiation(QREG, DREG, DIVREG, RREG) \
        template std::shared_ptr<Module> scalarUInt24DivideAndRemainder<QREG, DREG, DIVREG, RREG>( \
        QREG, DREG, DIVREG, RREG, ContinuousRegister&, int, bool, bool, const std::string&);
    ExplicitInstantiation(std::string, std::string, std::string, std::string)
    ExplicitInstantiation(std::string, std::string, std::string, int)
    ExplicitInstantiation(std::string, std::string, int,         std::string)
    ExplicitInstantiation(std::string, std::string, int,         int)
    ExplicitInstantiation(std::string, int,         std::string, std::string)
    ExplicitInstantiation(std::string, int,         std::string, int)
    ExplicitInstantiation(std::string, int,         int,         std::string)
    ExplicitInstantiation(std::string, int,         int,         int)
    ExplicitInstantiation(int,         std::string, std::string, std::string)
    ExplicitInstantiation(int,         std::string, std::string, int)
    ExplicitInstantiation(int,         std::string, int,         std::string)
    ExplicitInstantiation(int,         std::string, int,         int)
    ExplicitInstantiation(int,         int,         std::string, std::string)
    ExplicitInstantiation(int,         int,         std::string, int)
    ExplicitInstantiation(int,         int,         int,         std::string)
    ExplicitInstantiation(int,         int,         int,         int)
    #undef ExplicitInstantiation
    // template of scalarStaticRemainder
    template std::shared_ptr<Module> scalarStaticRemainder<int, int, int>(
        int, int, int, int, std::optional<ContinuousRegister>, const std::string&);
    template std::shared_ptr<Module> scalarStaticRemainder<int, int, std::string>(
        int, int, std::string, int, std::optional<ContinuousRegister>, const std::string&);
    // template of scalarUInt32DivideAndRemainder
    #define ExplicitInstantiation(QREG, DREG, DIVREG, RREG) \
        template std::shared_ptr<Module> scalarUInt32DivideAndRemainder<QREG, DREG, DIVREG, RREG>( \
        QREG, DREG, DIVREG, RREG, ContinuousRegister&, int, bool, const std::string&);
    ExplicitInstantiation(std::string, std::string, std::string, std::string)
    ExplicitInstantiation(std::string, std::string, std::string, int)
    ExplicitInstantiation(std::string, std::string, int,         std::string)
    ExplicitInstantiation(std::string, std::string, int,         int)
    ExplicitInstantiation(std::string, int,         std::string, std::string)
    ExplicitInstantiation(std::string, int,         std::string, int)
    ExplicitInstantiation(std::string, int,         int,         std::string)
    ExplicitInstantiation(std::string, int,         int,         int)
    ExplicitInstantiation(int,         std::string, std::string, std::string)
    ExplicitInstantiation(int,         std::string, std::string, int)
    ExplicitInstantiation(int,         std::string, int,         std::string)
    ExplicitInstantiation(int,         std::string, int,         int)
    ExplicitInstantiation(int,         int,         std::string, std::string)
    ExplicitInstantiation(int,         int,         std::string, int)
    ExplicitInstantiation(int,         int,         int,         std::string)
    ExplicitInstantiation(int,         int,         int,         int)
    #undef ExplicitInstantiation
    // template of sMagicDiv
    template std::shared_ptr<Module> sMagicDiv<int>(int                 dest,
                                                    bool                hasSMulHi,
                                                    int                 dividend,
                                                    int                 magicNumber,
                                                    int                 magicShift,
                                                    ContinuousRegister& tmpVgpr);

    std::shared_ptr<Module>
        vectorStaticMultiply(const std::shared_ptr<RegisterContainer>& product,
                             const std::shared_ptr<RegisterContainer>& operand,
                             int                                       multiplier,
                             const std::optional<ContinuousRegister>&  tmpSgprRes,
                             const std::string&                        comment)
    {
        std::string dComment = comment.empty() ? product->toString() + " = " + operand->toString()
                                                     + " * " + std::to_string(multiplier)
                                               : comment;
        auto        module   = std::make_shared<Module>("vectorStaticMultiply");
        if(multiplier == 0)
        {
            module->addT<VMovB32>(product, multiplier, std::nullopt, dComment);
        }
        else if((multiplier & (multiplier - 1)) == 0) // pow of 2
        {
            int multiplier_log2 = static_cast<int>(std::log2(multiplier));
            if(multiplier_log2 == 0 && (*product == *operand))
            {
                module->addCommentAlign(dComment + " (multiplier is 1, do nothing)");
            }
            else
            {
                module->addT<VLShiftLeftB32>(product, multiplier_log2, operand, dComment);
            }
        }
        else
        {
            if(multiplier <= 64 && multiplier >= -16)
            {
                module->addT<VMulLOU32>(product, multiplier, operand, dComment);
            }
            else
            {
                if(!tmpSgprRes || tmpSgprRes->size < 1)
                {
                    throw std::runtime_error("Invalid tmpSgprRes, must be at least 1");
                }
                auto tmpSgpr = sgpr(tmpSgprRes->idx);
                module->addT<SMovB32>(tmpSgpr, multiplier, dComment);
                module->addT<VMulLOU32>(product, tmpSgpr, operand, dComment);
            }
        }
        return module;
    }

    std::shared_ptr<Module>
        vectorStaticMultiplyAdd(const std::shared_ptr<RegisterContainer>& product,
                                const std::shared_ptr<RegisterContainer>& operand,
                                int                                       multiplier,
                                const std::shared_ptr<RegisterContainer>& accumulator,
                                const std::optional<ContinuousRegister>&  tmpSgprRes,
                                const std::string&                        comment)
    {
        std::string dComment = comment.empty() ? product->toString() + " = " + operand->toString()
                                                     + " * " + std::to_string(multiplier)
                                               : comment;
        auto        module   = std::make_shared<Module>("vectorStaticMultiplyAdd");
        if(multiplier == 0)
        {
            module->addT<VMovB32>(product, accumulator, std::nullopt, dComment);
        }
        else if((multiplier & (multiplier - 1)) == 0) // pow of 2
        {
            int multiplier_log2 = static_cast<int>(std::log2(multiplier));
            if(multiplier_log2 == 0)
            {
                module->addT<VAddU32>(product, operand, accumulator, dComment);
            }
            else
            {
                module->addT<VLShiftLeftAddU32>(
                    product, multiplier_log2, operand, accumulator, dComment);
            }
        }
        else // not pow of 2
        {
            if(multiplier <= 64 && multiplier >= -16)
            {
                module->addT<VMadU32U24>(
                    product, multiplier, operand, accumulator, std::nullopt, dComment);
            }
            else
            {
                if(!tmpSgprRes || tmpSgprRes->size < 1)
                {
                    throw std::runtime_error("Invalid tmpSgprRes, must be at least 1");
                }
                auto tmpSgpr = sgpr(tmpSgprRes->idx);
                module->addT<SMovB32>(tmpSgpr, multiplier, dComment);
                module->addT<VMadU32U24>(
                    product, tmpSgpr, operand, accumulator, std::nullopt, dComment);
            }
        }
        return module;
    }

    std::shared_ptr<Module>
        scalarStaticMultiply64(const std::shared_ptr<RegisterContainer>& product,
                               const std::shared_ptr<RegisterContainer>& operand,
                               int                                       multiplier,
                               const std::optional<ContinuousRegister>&  tmpSgprRes,
                               const std::string&                        comment)
    {
        std::string commentStr = comment.empty() ? product->toString() + " = " + operand->toString()
                                                       + " * " + std::to_string(multiplier)
                                                 : comment;
        auto        module     = std::make_shared<Module>("scalarStaticMultiply64");
        if(multiplier == 0)
        {
            module->addT<SMovB64>(product, 0, commentStr);
            return module;
        }

        // TODO- to support non-pow2, need to use mul_32 and mul_hi_32 ?
        if((multiplier & (multiplier - 1)) != 0)
        {
            throw std::runtime_error("Multiplier must be a power of 2");
        }

        int multiplier_log2 = static_cast<int>(std::log2(multiplier));
        if(multiplier_log2 == 0 && (*product == *operand))
        {
            module->addCommentAlign(comment + " (multiplier is 1, do nothing)");
        }
        else
        {
            // notice that the src-order of s_lshl_b64 is different from v_lshlrev_b32.
            module->addT<SLShiftLeftB64>(product, multiplier_log2, operand, commentStr);
        }
        return module;
    }

    std::shared_ptr<Module>
        vectorAddMultiplyBpe(int dst,
                             int src0,
                             int src1,
                             float bpe,
                             const std::string&  comment)
    {
        auto module = std::make_shared<Module>("vectorAddMultiplyBpe");
        std::string mcomment = comment + " (multiple bpe)";
        auto dstVgpr  = vgpr(dst);
        auto src0Vgpr = vgpr(src0);
        auto src1Vgpr = vgpr(src1);
        if (bpe == 0.5) {
            module->addT<VAddU32>(dstVgpr, src0Vgpr, src1Vgpr, mcomment);
            module->addT<VLShiftRightB32>(dstVgpr, 1, dstVgpr, mcomment); // mul 4 bits and div 8 bits
        } else if (bpe == 0.75) {
            module->addT<VAddU32>(dstVgpr, src0Vgpr, src1Vgpr, mcomment);
            module->addT<VMulLOU32>(dstVgpr, 6, dstVgpr, mcomment); // mul 6 bits
            module->addT<VLShiftRightB32>(dstVgpr, 3, dstVgpr, mcomment); // div 8 bits
        } else {
            int bpe_log2 = static_cast<int>(std::log2(bpe));
            if (bpe_log2 == 0) {
                module->addT<VAddU32>(dstVgpr, src0Vgpr, src1Vgpr, mcomment);
                module->addCommentAlign(comment + " (bpe is 1, no mul)");
            } else {
                 module->addT<VAddLShiftLeftU32>(dstVgpr, bpe_log2, src0Vgpr, src1Vgpr, mcomment);
            }
        }
        return module;
    }
    template std::shared_ptr<Module>
        vectorMultiplyBpe<std::string, std::string>(std::string, std::string, float, const std::string&);
    template std::shared_ptr<Module>
        vectorMultiplyBpe<int, int>(int, int, float, const std::string&);
    template std::shared_ptr<Module>
        vectorMultiply64Bpe<int, int, int>(int, int, float, int, const std::string&);
    template std::shared_ptr<Module>
        vectorMultiply64Bpe<std::string, std::string, int>(std::string, std::string, float, int, const std::string&);
    template std::shared_ptr<Module>
        scalarMultiplyBpe<int, int>(int, int, float, const std::string&);
    template std::shared_ptr<Module>
        scalarMultiplyBpe<std::string, std::string>(std::string, std::string, float, const std::string&);
    template std::shared_ptr<Module>
        scalarMultiplyBpe<int, std::string>(int, std::string, float, const std::string&);
    template std::shared_ptr<Module>
        scalarMultiplyBpe<std::string, int>(std::string, int, float, const std::string&);
    template std::shared_ptr<Module>
        scalarMultiply64Bpe<int, int, int>(int, int, float, int, const std::string&);
    template std::shared_ptr<Module>
        scalarMultiply64Bpe<std::string, std::string, int>(std::string, std::string, float, int, const std::string&);

    bool isStinkyTofuTarget()
    {
        return stinkytofu::BackendRegistry::getArchPipeline(
                   rocIsa::getInstance().getKernel().isaVersion)
               != nullptr;
    }

    namespace
    {
        using RC      = std::shared_ptr<RegisterContainer>;
        namespace stm = stinkytofu::codegen;

        // Numbers the caller's registers for StinkyTofu: equal registers share a handle.
        struct MathRegs
        {
            std::vector<RC> regs;
            stm::MathReg    operator()(const RC& r)
            {
                for(size_t i = 0; i < regs.size(); ++i)
                    if(*regs[i] == *r)
                        return static_cast<stm::MathReg>(i);
                regs.push_back(r);
                return static_cast<stm::MathReg>(regs.size() - 1);
            }
        };

        uint32_t nonNegative(const char* fn, const char* what, int v)
        {
            if(v < 0)
                throw std::runtime_error(std::string(fn) + ": " + what + " must not be negative");
            return static_cast<uint32_t>(v);
        }

        void checkDistinct(const char* fn, const char* rule, const RC& a, const std::vector<RC>& bs)
        {
            for(const auto& b : bs)
                if(*a == *b)
                    throw std::runtime_error(std::string(fn) + ": " + rule);
        }

        stm::MathSequence checked(stinkytofu::Expected<stm::MathSequence> seq)
        {
            if(!seq)
                throw std::runtime_error(seq.getError());
            return std::move(*seq);
        }

        // The one replay: each StinkyTofu step becomes the rocisa instruction of its opcode.
        std::shared_ptr<Module>
            replay(const std::string& name, const stm::MathSequence& seq, const MathRegs& regs)
        {
            auto module = std::make_shared<Module>(name);
            for(const auto& s : seq)
            {
                auto src = [&](size_t i) -> InstructionInput {
                    const auto& o = s.srcs.at(i);
                    if(o.isImm)
                        return static_cast<int>(static_cast<int32_t>(o.imm));
                    return std::shared_ptr<Container>(regs.regs.at(o.reg));
                };
                RC dst = s.dst ? regs.regs.at(*s.dst) : nullptr;
                switch(s.opcode)
                {
                case stinkytofu::logical::SMovB32:
                    module->addT<SMovB32>(dst, src(0), s.comment);
                    break;
                case stinkytofu::logical::SAddU32:
                    module->addT<SAddU32>(dst, src(0), src(1), s.comment);
                    break;
                case stinkytofu::logical::SAddCU32:
                    module->addT<SAddCU32>(dst, src(0), src(1), s.comment);
                    break;
                case stinkytofu::logical::SSubU32:
                    module->addT<SSubU32>(dst, src(0), src(1), s.comment);
                    break;
                case stinkytofu::logical::SMulI32:
                    module->addT<SMulI32>(dst, src(0), src(1), s.comment);
                    break;
                case stinkytofu::logical::SMulHIU32:
                    module->addT<SMulHIU32>(dst, src(0), src(1), s.comment);
                    break;
                case stinkytofu::logical::SAndB32:
                    module->addT<SAndB32>(dst, src(0), src(1), s.comment);
                    break;
                case stinkytofu::logical::SMinU32:
                    module->addT<SMinU32>(dst, src(0), src(1), s.comment);
                    break;
                case stinkytofu::logical::SLShiftLeftB32: // rocisa takes the shift first
                    module->addT<SLShiftLeftB32>(dst, src(1), src(0), s.comment);
                    break;
                case stinkytofu::logical::SLShiftRightB32:
                    module->addT<SLShiftRightB32>(dst, src(1), src(0), s.comment);
                    break;
                case stinkytofu::logical::SCmpGtU32:
                    module->addT<SCmpGtU32>(src(0), src(1), s.comment);
                    break;
                case stinkytofu::logical::SCmpLtU32:
                    module->addT<SCmpLtU32>(src(0), src(1), s.comment);
                    break;
                case stinkytofu::logical::SCmpGeU32:
                    module->addT<SCmpGeU32>(src(0), src(1), s.comment);
                    break;
                case stinkytofu::logical::VAndB32:
                    module->addT<VAndB32>(dst, src(0), src(1), s.comment);
                    break;
                default:
                    throw std::runtime_error(name + ": no rocisa instruction for "
                                             + stinkytofu::logical::getOpcodeName(s.opcode));
                }
            }
            return module;
        }
    } // namespace

    namespace
    {
        void checkTmpPair(const char*               fn,
                          const ContinuousRegister& tmpSgprRes,
                          const std::vector<RC>&    regs)
        {
            if(tmpSgprRes.size < 2)
                throw std::runtime_error(std::string(fn) + ": tmpSgprRes needs 2 SGPRs");
            for(int i = 0; i < 2; ++i)
                checkDistinct(
                    fn, "tmpSgprRes must not hold q or n", sgpr(tmpSgprRes.idx + i), regs);
        }

        // Today's divides take the divisor as an int.
        int todayDivisor(const char* fn, uint32_t divisor)
        {
            if(divisor > 0x7FFFFFFFu)
                throw std::runtime_error(std::string(fn)
                                         + ": divisor must be below 2^31 without StinkyTofu");
            return static_cast<int>(divisor);
        }
    } // namespace

    std::shared_ptr<Module> scalarStaticCeilDivideUInt31(const RC&                 qReg,
                                                         const RC&                 nReg,
                                                         int                       divisor,
                                                         const ContinuousRegister& tmpSgprRes)
    {
        const char* fn = "scalarStaticCeilDivideUInt31";
        MathRegs    regs;
        auto        seq = checked(stm::scalarStaticCeilDivideUInt31(regs(qReg),
                                                             regs(nReg),
                                                             nonNegative(fn, "divisor", divisor),
                                                             regs(sgpr(tmpSgprRes.idx))));
        checkDistinct(fn, "q must not be n", qReg, {nReg});
        checkDistinct(fn, "tmpSgprRes must not be q", sgpr(tmpSgprRes.idx), {qReg});
        if((divisor & (divisor - 1)) != 0)
            checkTmpPair(fn, tmpSgprRes, {qReg, nReg});
        if(isStinkyTofuTarget())
            return replay(fn, seq, regs);
        // Today: s_lshr_b32 q, n, k ; s_and_b32 tmp, divisor-1, n ; s_addc_u32 q, q, 0, or
        // scalarStaticCeilDivide's magic divide when divisor is not a power of two.
        auto module = scalarStaticCeilDivide(qReg, nReg, divisor, tmpSgprRes);
        module->name = fn;
        return module;
    }

    std::shared_ptr<Module> scalarStaticDivideUInt32(const RC&                 qReg,
                                                     const RC&                 rReg,
                                                     const RC&                 nReg,
                                                     uint32_t                  divisor,
                                                     const ContinuousRegister& tmpSgprRes,
                                                     bool                      doRemainder)
    {
        const char* fn = "scalarStaticDivideUInt32";
        MathRegs    regs;
        auto        seq = checked(stm::scalarStaticDivideUInt32(regs(qReg),
                                                         regs(rReg),
                                                         regs(nReg),
                                                         divisor,
                                                         regs(sgpr(tmpSgprRes.idx)),
                                                         doRemainder));
        checkTmpPair(fn, tmpSgprRes, {qReg, nReg});
        if(isStinkyTofuTarget())
            return replay(fn, seq, regs);
        // Old targets keep today's sequence and its limit.
        auto module = scalarStaticDivideAndRemainder(
            qReg, rReg, nReg, todayDivisor(fn, divisor), tmpSgprRes, doRemainder ? 1 : 0);
        module->name = fn;
        return module;
    }

    std::shared_ptr<Module> scalarStaticCeilDivideUInt32(const RC&                 qReg,
                                                         const RC&                 nReg,
                                                         uint32_t                  divisor,
                                                         const RC&                 rReg,
                                                         const ContinuousRegister& tmpSgprRes)
    {
        const char* fn = "scalarStaticCeilDivideUInt32";
        MathRegs    regs;
        auto        seq = checked(stm::scalarStaticCeilDivideUInt32(
            regs(qReg), regs(nReg), divisor, regs(rReg)));
        checkDistinct(fn, "q must not be n", qReg, {nReg});
        checkDistinct(fn, "r must not be q or n", rReg, {qReg, nReg});
        checkTmpPair(fn, tmpSgprRes, {qReg, nReg});
        if(isStinkyTofuTarget())
            return replay(fn, seq, regs); // r is the scratch, tmpSgprRes stays unused
        // Today: KernelWriterAssembly.calculateWG. The divide stays a nested module and the
        // compare and add follow it, so s_delay_alu placement does not move.
        auto module = std::make_shared<Module>(fn);
        module->add(scalarStaticDivideAndRemainder(
            qReg, rReg, nReg, todayDivisor(fn, divisor), tmpSgprRes, 1));
        module->addT<SCmpGtU32>(rReg, 0, "Check if remainder > 0");
        module->addT<SAddCU32>(qReg, qReg, 0, "Increment if remainder > 0");
        return module;
    }

    namespace
    {
        std::shared_ptr<Module> edgeTile(const char*               fn,
                                         const ContinuousRegister& tmpSgprRes,
                                         const RC*                 wgTimesMtReg,
                                         const RC&                 wgReg,
                                         const RC&                 nwgReg,
                                         const RC&                 sizeReg,
                                         int                       macroTile)
        {
            uint32_t mt   = nonNegative(fn, "macroTile", macroTile);
            MathRegs regs;
            auto     tmp = regs(sgpr(tmpSgprRes.idx));
            auto     seq = checked(
                wgTimesMtReg
                        ? stm::scalarStaticIsEdgeTileFromOffsetUInt31(
                            tmp, regs(*wgTimesMtReg), regs(sizeReg), mt)
                        : stm::scalarStaticIsEdgeTileUInt31(tmp, regs(wgReg), regs(sizeReg), mt));
            bool pow2 = (mt & (mt - 1)) == 0;
            if(tmpSgprRes.size < (pow2 ? 2 : 4))
                throw std::runtime_error(std::string(fn) + ": tmpSgprRes needs "
                                         + (pow2 ? "2" : "4") + " SGPRs");
            for(int i = 0; i < tmpSgprRes.size; ++i)
                checkDistinct(fn,
                              "tmpSgprRes must not hold wg, nwg or size",
                              sgpr(tmpSgprRes.idx + i),
                              {wgReg, nwgReg, sizeReg});
            if(isStinkyTofuTarget())
                return replay(fn, seq, regs);
            // Today: the edge check of KernelWriterAssembly's global write
            // (rem = size % MT ; wg >= nwg-1 ? rem : 0 ; rem > 0).
            auto module = std::make_shared<Module>(fn);
            int  rem = tmpSgprRes.idx, last = tmpSgprRes.idx + 1;
            module->addModuleAsFlatItems(scalarStaticDivideAndRemainder(
                last, rem, sizeReg, macroTile, ContinuousRegister(tmpSgprRes.idx + 2, 2), 2));
            module->addT<SAddU32>(sgpr(last), std::string("-0x1"), nwgReg);
            module->addT<SCmpGeU32>(wgReg, sgpr(last), "wg >= nwg-1 ?");
            module->addT<SCSelectB32>(sgpr(rem), sgpr(rem), 0, "set rem");
            if(capOrDefault(rocIsa::getInstance().getAsmCaps(), "HasSCMPK"))
            {
                module->addT<SCmpKGtU32>(sgpr(rem), 0, "rem > 0");
            }
            else
            {
                module->addT<SMovB32>(sgpr(last), 0);
                module->addT<SCmpGtU32>(sgpr(rem), sgpr(last), "rem > 0");
            }
            return module;
        }
    } // namespace

    std::shared_ptr<Module> scalarStaticIsEdgeTileUInt31(const ContinuousRegister& tmpSgprRes,
                                                         const RC&                 wgReg,
                                                         const RC&                 nwgReg,
                                                         const RC&                 sizeReg,
                                                         int                       macroTile)
    {
        return edgeTile("scalarStaticIsEdgeTileUInt31",
                        tmpSgprRes,
                        nullptr,
                        wgReg,
                        nwgReg,
                        sizeReg,
                        macroTile);
    }

    std::shared_ptr<Module> scalarStaticIsEdgeTileFromOffsetUInt31(
        const ContinuousRegister& tmpSgprRes,
        const RC&                 wgTimesMtReg,
        const RC&                 wgReg,
        const RC&                 nwgReg,
        const RC&                 sizeReg,
        int                       macroTile)
    {
        return edgeTile("scalarStaticIsEdgeTileFromOffsetUInt31",
                        tmpSgprRes,
                        &wgTimesMtReg,
                        wgReg,
                        nwgReg,
                        sizeReg,
                        macroTile);
    }

    std::shared_ptr<Module>
        scalarStaticIsEdgeTileUInt32(const ContinuousRegister&      tmpSgprRes,
                                     const RC&                      wgReg,
                                     const RC&                      nwgReg,
                                     const RC&                      sizeReg,
                                     uint32_t                       macroTile,
                                     const std::string&             lastWgComment,
                                     const std::shared_ptr<Module>& remCompare)
    {
        const char* fn = "scalarStaticIsEdgeTileUInt32";
        MathRegs    regs;
        auto        tmp = regs(sgpr(tmpSgprRes.idx));
        auto        seq = checked(
            stm::scalarStaticIsEdgeTileUInt32(tmp, regs(wgReg), regs(sizeReg), macroTile));
        bool pow2 = (macroTile & (macroTile - 1)) == 0;
        if(tmpSgprRes.size < (pow2 ? 2 : 4))
            throw std::runtime_error(std::string(fn) + ": tmpSgprRes needs " + (pow2 ? "2" : "4")
                                     + " SGPRs");
        for(int i = 0; i < tmpSgprRes.size; ++i)
            checkDistinct(fn,
                          "tmpSgprRes must not hold wg, nwg or size",
                          sgpr(tmpSgprRes.idx + i),
                          {wgReg, nwgReg, sizeReg});
        if(isStinkyTofuTarget())
            return replay(fn, seq, regs);
        // Today: KernelWriterAssembly.checkIsEdge, the divide and remCompare nested as there.
        auto module = std::make_shared<Module>(fn);
        int  rem = tmpSgprRes.idx, last = tmpSgprRes.idx + 1;
        module->add(scalarStaticDivideAndRemainder(last,
                                                   rem,
                                                   sizeReg,
                                                   todayDivisor(fn, macroTile),
                                                   ContinuousRegister(tmpSgprRes.idx + 2, 2),
                                                   2));
        module->addT<SAddU32>(sgpr(last), std::string("-0x1"), nwgReg);
        module->addT<SCmpGeU32>(wgReg, sgpr(last), lastWgComment);
        module->addT<SCSelectB32>(sgpr(rem), sgpr(rem), 0, "set rem");
        module->add(remCompare);
        return module;
    }

    std::shared_ptr<Module> scalarEvenSplitStart(
        const RC& dstReg, const RC& qReg, const RC& rReg, const RC& gReg, const RC& tmpReg)
    {
        const char* fn = "scalarEvenSplitStart";
        MathRegs    regs;
        auto        seq = checked(stm::scalarEvenSplitStart(
            regs(dstReg), regs(qReg), regs(rReg), regs(gReg), regs(tmpReg)));
        checkDistinct(fn, "tmp must not be q, r or g", tmpReg, {qReg, rReg, gReg});
        if(isStinkyTofuTarget())
            return replay(fn, seq, regs);
        // Today: KernelWriterAssembly.calculateLoopNumIterOffsetGsu.
        auto module = std::make_shared<Module>(fn);
        module->addT<SMulI32>(tmpReg, qReg, gReg, "quotient*GSUSumIdx");
        module->addT<SAddU32>(dstReg, 1, qReg, "quotient+1");
        module->addT<SAddU32>(tmpReg, tmpReg, rReg, "quotient*GSUSumIdx+remainder");
        module->addT<SMulI32>(dstReg, dstReg, gReg, "(quotient+1)*GSUSumIdx");
        module->addT<SCmpLtU32>(gReg, rReg, "gsuSumIdx < numIterPerWgRemainder");
        module->addT<SCSelectB32>(dstReg, dstReg, tmpReg, "(quotient+1)*GSUSumIdx if needed");
        return module;
    }

    std::shared_ptr<Module> scalarEvenSplitCount(const RC&          dstReg,
                                                 const RC&          qReg,
                                                 const RC&          rReg,
                                                 const RC&          gReg,
                                                 const RC&          tmpReg,
                                                 const std::string& comment)
    {
        const char* fn = "scalarEvenSplitCount";
        MathRegs    regs;
        auto        seq
            = checked(stm::scalarEvenSplitCount(regs(dstReg), regs(qReg), regs(rReg), regs(gReg)));
        checkDistinct(fn, "tmp must not be q, r or g", tmpReg, {qReg, rReg, gReg});
        if(isStinkyTofuTarget())
            return replay(fn, seq, regs);
        // Today: KernelWriterAssembly.calculateLoopNumIterGsu, which counts in place (dst is q).
        auto module = std::make_shared<Module>(fn);
        module->addT<SAddU32>(tmpReg, 1, qReg, comment);
        module->addT<SCmpLtU32>(gReg, rReg, "gsuSumIdx < numIterPerWgRemainder");
        if(*dstReg == *qReg)
            module->addT<SCMovB32>(dstReg, tmpReg, "numIterMyWg++ if needed");
        else
            module->addT<SCSelectB32>(dstReg, tmpReg, qReg, "numIterMyWg++ if needed");
        return module;
    }

    std::shared_ptr<Module>
        scalarStaticPaddedOffset(const RC&                                dstReg,
                                 const RC&                                wReg,
                                 int                                      stride,
                                 int                                      padBlock,
                                 int                                      padSize,
                                 int                                      constOffset,
                                 const RC&                                tmpReg,
                                 const std::string&                       comment,
                                 const std::optional<ContinuousRegister>& divideTmpSgprRes)
    {
        const char* fn     = "scalarStaticPaddedOffset";
        const bool  pad    = padBlock != 0 && padSize != 0;
        const bool  divide = pad && (padBlock & (padBlock - 1)) != 0;
        if(divide)
        {
            if(!divideTmpSgprRes || divideTmpSgprRes->size < 2)
                throw std::runtime_error(std::string(fn)
                                         + ": a padBlock that is not a power of two needs "
                                           "divideTmpSgprRes, 2 SGPRs");
            for(int i = 0; i < 2; ++i)
                checkDistinct(fn,
                              "divideTmpSgprRes must not hold dst or tmp",
                              sgpr(divideTmpSgprRes->idx + i),
                              {dstReg, tmpReg});
        }
        MathRegs regs;
        auto     dst = regs(dstReg), w = regs(wReg), tmp = regs(tmpReg);
        auto     divideTmp
            = divide ? std::optional<stm::MathReg>(regs(sgpr(divideTmpSgprRes->idx))) : std::nullopt;
        auto seq = checked(stm::scalarStaticPaddedOffset(dst,
                                                         w,
                                                         nonNegative(fn, "stride", stride),
                                                         nonNegative(fn, "padBlock", padBlock),
                                                         nonNegative(fn, "padSize", padSize),
                                                         static_cast<uint32_t>(constOffset),
                                                         tmp,
                                                         divideTmp));
        checkDistinct(fn, "tmp must not be dst", tmpReg, {dstReg});
        if(isStinkyTofuTarget())
            return replay(fn, seq, regs);
        // Today: KernelWriterAssembly's TDM LDS address (initTDMDescriptor, tdmWaveLdsAddr).
        // The divide stays a nested module, as there.
        auto module = std::make_shared<Module>(fn);
        module->addT<SMulI32>(dstReg, wReg, stride, comment);
        if(pad)
        {
            if(divide)
                module->add(scalarStaticDivideAndRemainder(
                    tmpReg, tmpReg, dstReg, padBlock, divideTmpSgprRes, 0));
            else
                module->addT<SLShiftRightB32>(tmpReg,
                                             static_cast<int>(std::log2(padBlock)),
                                             dstReg,
                                             "numPadBlocks = woffset >> log2(ldsBlockSizePerPad="
                                                 + std::to_string(padBlock) + ")");
            module->addT<SMulI32>(tmpReg,
                                  tmpReg,
                                  padSize,
                                  "padBytes = numPadBlocks * (ldsPadSize="
                                      + std::to_string(padSize) + ")");
            module->addT<SAddU32>(dstReg, dstReg, tmpReg, "woffset += padBytes");
        }
        module->addT<SAddU32>(dstReg, dstReg, constOffset, "ldsOffset = woffset + ldsConstOffset");
        return module;
    }

    std::shared_ptr<Module> vectorStaticAlignDown(const RC&                      dstReg,
                                                  const RC&                      srcReg,
                                                  int                            divisor,
                                                  int                            multiplier,
                                                  const std::shared_ptr<Module>& today)
    {
        // The multiply undoes the divide: StinkyTofu's mask, when divisor is a power of two.
        if(multiplier == divisor && divisor > 0 && isStinkyTofuTarget())
        {
            MathRegs regs;
            if(auto seq = stm::vectorStaticAlignDown(
                   regs(dstReg), regs(srcReg), static_cast<uint32_t>(divisor)))
                return replay("vectorStaticAlignDown", *seq, regs);
        }
        return today;
    }

    namespace
    {
        // log2 of a divisor StinkyTofu has checked to be a power of two.
        int log2Of(uint32_t powerOfTwo)
        {
            int k = 0;
            while((powerOfTwo >> k) > 1)
                ++k;
            return k;
        }
    } // namespace

    std::shared_ptr<Module>
        scalarHigh16(const RC& dstReg, const RC& srcReg, const std::string& comment)
    {
        const char* fn = "scalarHigh16";
        MathRegs    regs;
        auto        seq = checked(stm::scalarHigh16(regs(dstReg), regs(srcReg)));
        if(isStinkyTofuTarget())
            return replay(fn, seq, regs);
        // Today: KernelWriterAssembly's StaggerU restore.
        auto module = std::make_shared<Module>(fn);
        module->addT<SAndB32>(dstReg, srcReg, std::string("0xffff0000"), comment);
        module->addT<SLShiftRightB32>(dstReg, std::string("0x10"), dstReg);
        return module;
    }

    std::shared_ptr<Module> scalarStaticRemainderUInt32(const RC&          dstReg,
                                                        const RC&          nReg,
                                                        uint32_t           divisor,
                                                        const std::string& comment)
    {
        const char* fn = "scalarStaticRemainderUInt32";
        MathRegs    regs;
        auto seq = checked(stm::scalarStaticRemainderUInt32(regs(dstReg), regs(nReg), divisor));
        checkDistinct(fn, "dst must not be n", dstReg, {nReg});
        if(isStinkyTofuTarget())
            return replay(fn, seq, regs);
        // Today: WorkAssignment.emitQueueIndex.
        const int k      = log2Of(divisor);
        auto      module = std::make_shared<Module>(fn);
        module->addT<SLShiftRightB32>(dstReg, k, nReg);
        module->addT<SLShiftLeftB32>(dstReg, k, dstReg);
        module->addT<SSubU32>(dstReg, nReg, dstReg, comment);
        return module;
    }

    std::shared_ptr<Module> scalarStaticEvenSplitCount(const RC&          dstReg,
                                                       const RC&          nReg,
                                                       const RC&          gReg,
                                                       uint32_t           groups,
                                                       const RC&          tmpReg,
                                                       const std::string& comment)
    {
        const char* fn = "scalarStaticEvenSplitCount";
        MathRegs    regs;
        auto        seq = checked(stm::scalarStaticEvenSplitCount(
            regs(dstReg), regs(nReg), regs(gReg), groups, regs(tmpReg)));
        checkDistinct(fn, "dst must not be n or g", dstReg, {nReg, gReg});
        checkDistinct(fn, "tmp must not be dst, n or g", tmpReg, {dstReg, nReg, gReg});
        if(isStinkyTofuTarget())
            return replay(fn, seq, regs);
        // Today: tiles and workgroups per queue in DynamicWorkQueue.fetchAndBroadcast.
        const int k      = log2Of(groups);
        auto      module = std::make_shared<Module>(fn);
        module->addT<SLShiftRightB32>(dstReg, k, nReg);
        module->addT<SLShiftLeftB32>(tmpReg, k, dstReg);
        module->addT<SSubU32>(tmpReg, nReg, tmpReg, comment);
        module->addT<SCmpLtU32>(gReg, tmpReg, "Check if queue gets an extra tile");
        module->addT<SCSelectB32>(tmpReg, 1, 0);
        module->addT<SAddU32>(dstReg, dstReg, tmpReg);
        return module;
    }

    std::tuple<std::shared_ptr<Module>, RC, std::shared_ptr<Module>>
        scalarStaticQueueSelect(const std::shared_ptr<Module>& select,
                                const RC&                      addressReg,
                                const std::shared_ptr<Module>& item,
                                const RC&                      baseReg,
                                const RC&                      boundReg,
                                const RC&                      totalReg,
                                const RC&                      gridReg,
                                uint32_t                       queues)
    {
        const char* fn = "scalarStaticQueueSelect";
        if(queues == 0 || (queues & (queues - 1)) != 0)
            throw std::runtime_error(std::string(fn) + ": queues must be a power of two, got "
                                     + std::to_string(queues));
        // StinkyTofu has a sequence for one queue only; more queues keep the caller's.
        if(isStinkyTofuTarget())
        {
            MathRegs regs;
            if(auto seq = stm::scalarStaticQueueSelect(
                   regs(boundReg), regs(totalReg), regs(gridReg), queues))
                return {replay(fn, *seq, regs), baseReg, std::make_shared<Module>(fn)};
        }
        return {select, addressReg, item};
    }
} // namespace rocisa
void math_func(nb::module_ m)
{
    m.def("vectorStaticDivideAndRemainder",
          nb::overload_cast<int,
                            int,
                            int,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            bool,
                            const std::string&>(&rocisa::vectorStaticDivideAndRemainder<int, int>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpVgprRes")  = std::nullopt,
          nb::arg("doRemainder") = true,
          nb::arg("comment")     = "");
    m.def("vectorStaticDivideAndRemainder",
          nb::overload_cast<int,
                            int,
                            std::string,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            bool,
                            const std::string&>(
              &rocisa::vectorStaticDivideAndRemainder<int, std::string>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpVgprRes")  = std::nullopt,
          nb::arg("doRemainder") = true,
          nb::arg("comment")     = "");
    m.def("vectorStaticDivideAndRemainder",
          nb::overload_cast<std::string,
                            int,
                            int,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            bool,
                            const std::string&>(
              &rocisa::vectorStaticDivideAndRemainder<std::string, int>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpVgprRes")  = std::nullopt,
          nb::arg("doRemainder") = true,
          nb::arg("comment")     = "");
    m.def("vectorStaticDivide",
          nb::overload_cast<int,
                            int,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            const std::string&>(&rocisa::vectorStaticDivide<int, int>),
          nb::arg("qReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpVgprRes") = std::nullopt,
          nb::arg("comment")    = "");
    m.def("vectorStaticDivide",
          nb::overload_cast<int,
                            std::string,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            const std::string&>(&rocisa::vectorStaticDivide<int, std::string>),
          nb::arg("qReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpVgprRes") = std::nullopt,
          nb::arg("comment")    = "");
    m.def("vectorStaticDivide",
          nb::overload_cast<std::string,
                            std::string,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            const std::string&>(
              &rocisa::vectorStaticDivide<std::string, std::string>),
          nb::arg("qReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpVgprRes") = std::nullopt,
          nb::arg("comment")    = "");
    m.def("vectorUInt32DivideAndRemainder",
          &rocisa::vectorUInt32DivideAndRemainder,
          nb::arg("qReg"),
          nb::arg("dReg"),
          nb::arg("divReg"),
          nb::arg("rReg"),
          nb::arg("doRemainder") = true,
          nb::arg("comment")     = "");
    m.def("vectorUInt32CeilDivideAndRemainder",
          &rocisa::vectorUInt32CeilDivideAndRemainder,
          nb::arg("qReg"),
          nb::arg("dReg"),
          nb::arg("divReg"),
          nb::arg("rReg"),
          nb::arg("doRemainder") = true,
          nb::arg("comment")     = "");
    m.def("vectorStaticRemainder",
          nb::overload_cast<int,
                            int,
                            int,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            std::optional<rocisa::ContinuousRegister>,
                            const std::string&>(&rocisa::vectorStaticRemainder<int, int>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpVgprRes") = std::nullopt,
          nb::arg("tmpSgprRes") = std::nullopt,
          nb::arg("comment")    = "");
    m.def("vectorStaticRemainder",
          nb::overload_cast<int,
                            int,
                            std::string,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            std::optional<rocisa::ContinuousRegister>,
                            const std::string&>(&rocisa::vectorStaticRemainder<int, std::string>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpVgprRes") = std::nullopt,
          nb::arg("tmpSgprRes") = std::nullopt,
          nb::arg("comment")    = "");
    m.def("vectorStaticRemainder",
          nb::overload_cast<int,
                            std::string,
                            int,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            std::optional<rocisa::ContinuousRegister>,
                            const std::string&>(&rocisa::vectorStaticRemainder<std::string, int>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpVgprRes") = std::nullopt,
          nb::arg("tmpSgprRes") = std::nullopt,
          nb::arg("comment")    = "");
    m.def("scalarStaticDivideAndRemainder",
          nb::overload_cast<int, int, int, int, std::optional<rocisa::ContinuousRegister>, int>(
              &rocisa::scalarStaticDivideAndRemainder<int, int, int>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpSgprRes")  = std::nullopt,
          nb::arg("doRemainder") = 1);
    m.def("scalarStaticDivideAndRemainder",
          nb::overload_cast<int,
                            int,
                            std::string,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            int>(&rocisa::scalarStaticDivideAndRemainder<int, int, std::string>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpSgprRes")  = std::nullopt,
          nb::arg("doRemainder") = 1);
    m.def("scalarStaticDivideAndRemainder",
          nb::overload_cast<int,
                            std::string,
                            int,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            int>(&rocisa::scalarStaticDivideAndRemainder<int, std::string, int>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpSgprRes")  = std::nullopt,
          nb::arg("doRemainder") = 1);
    m.def("scalarStaticDivideAndRemainder",
          nb::overload_cast<std::string,
                            int,
                            std::string,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            int>(
              &rocisa::scalarStaticDivideAndRemainder<std::string, int, std::string>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpSgprRes")  = std::nullopt,
          nb::arg("doRemainder") = 1);
    m.def("scalarStaticDivideAndRemainder",
          nb::overload_cast<int,
                            std::string,
                            std::string,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            int>(
              &rocisa::scalarStaticDivideAndRemainder<int, std::string, std::string>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpSgprRes")  = std::nullopt,
          nb::arg("doRemainder") = 1);
    m.def("scalarStaticDivideAndRemainder",
          nb::overload_cast<int,
                            int,
                            std::shared_ptr<rocisa::RegisterContainer>,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            int>(
              &rocisa::scalarStaticDivideAndRemainder<int,
                                                      int,
                                                      std::shared_ptr<rocisa::RegisterContainer>>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpSgprRes")  = std::nullopt,
          nb::arg("doRemainder") = 1);
    m.def("scalarStaticCeilDivide",
          nb::overload_cast<std::shared_ptr<rocisa::RegisterContainer>,
                            std::shared_ptr<rocisa::RegisterContainer>,
                            int,
                            std::optional<rocisa::ContinuousRegister>>(
              &rocisa::scalarStaticCeilDivide<std::shared_ptr<rocisa::RegisterContainer>,
                                              std::shared_ptr<rocisa::RegisterContainer>>),
          nb::arg("qReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpSgprRes") = std::nullopt);
    m.def("scalarStaticRemainder",
          nb::overload_cast<int,
                            int,
                            int,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            const std::string&>(&rocisa::scalarStaticRemainder<int, int, int>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpSgprRes") = std::nullopt,
          nb::arg("comment")    = "");
    m.def("scalarStaticRemainder",
          nb::overload_cast<int,
                            int,
                            std::string,
                            int,
                            std::optional<rocisa::ContinuousRegister>,
                            const std::string&>(&rocisa::scalarStaticRemainder<int, int, std::string>),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("dReg"),
          nb::arg("divisor"),
          nb::arg("tmpSgprRes") = std::nullopt,
          nb::arg("comment")    = "");
    #define ExplicitInstantiation(QREG, DREG, DIVREG, RREG) \
    m.def("scalarUInt24DivideAndRemainder", \
          nb::overload_cast<QREG, \
                            DREG, \
                            DIVREG, \
                            RREG, \
                            rocisa::ContinuousRegister&, \
                            int, \
                            bool, \
                            bool, \
                            const std::string&>( \
              &rocisa::scalarUInt24DivideAndRemainder<QREG, DREG, DIVREG, RREG>), \
          nb::arg("qReg"), \
          nb::arg("dReg"), \
          nb::arg("divReg"), \
          nb::arg("rReg"), \
          nb::arg("tmpVgprRes"), \
          nb::arg("wavewidth"), \
          nb::arg("doRemainder") = true, \
          nb::arg("doQuotient") = true, \
          nb::arg("comment")     = "");
    ExplicitInstantiation(std::string, std::string, std::string, std::string)
    ExplicitInstantiation(std::string, std::string, std::string, int)
    ExplicitInstantiation(std::string, std::string, int,         std::string)
    ExplicitInstantiation(std::string, std::string, int,         int)
    ExplicitInstantiation(std::string, int,         std::string, std::string)
    ExplicitInstantiation(std::string, int,         std::string, int)
    ExplicitInstantiation(std::string, int,         int,         std::string)
    ExplicitInstantiation(std::string, int,         int,         int)
    ExplicitInstantiation(int,         std::string, std::string, std::string)
    ExplicitInstantiation(int,         std::string, std::string, int)
    ExplicitInstantiation(int,         std::string, int,         std::string)
    ExplicitInstantiation(int,         std::string, int,         int)
    ExplicitInstantiation(int,         int,         std::string, std::string)
    ExplicitInstantiation(int,         int,         std::string, int)
    ExplicitInstantiation(int,         int,         int,         std::string)
    ExplicitInstantiation(int,         int,         int,         int)
    #undef ExplicitInstantiation
    #define ExplicitInstantiation(QREG, DREG, DIVREG, RREG) \
    m.def("scalarUInt32DivideAndRemainder", \
          nb::overload_cast<QREG, \
                            DREG, \
                            DIVREG, \
                            RREG, \
                            rocisa::ContinuousRegister&, \
                            int, \
                            bool, \
                            const std::string&>( \
              &rocisa::scalarUInt32DivideAndRemainder<QREG, DREG, DIVREG, RREG>), \
          nb::arg("qReg"), \
          nb::arg("dReg"), \
          nb::arg("divReg"), \
          nb::arg("rReg"), \
          nb::arg("tmpVgprRes"), \
          nb::arg("wavewidth"), \
          nb::arg("doRemainder") = true, \
          nb::arg("comment")     = "");
    ExplicitInstantiation(std::string, std::string, std::string, std::string)
    ExplicitInstantiation(std::string, std::string, std::string, int)
    ExplicitInstantiation(std::string, std::string, int,         std::string)
    ExplicitInstantiation(std::string, std::string, int,         int)
    ExplicitInstantiation(std::string, int,         std::string, std::string)
    ExplicitInstantiation(std::string, int,         std::string, int)
    ExplicitInstantiation(std::string, int,         int,         std::string)
    ExplicitInstantiation(std::string, int,         int,         int)
    ExplicitInstantiation(int,         std::string, std::string, std::string)
    ExplicitInstantiation(int,         std::string, std::string, int)
    ExplicitInstantiation(int,         std::string, int,         std::string)
    ExplicitInstantiation(int,         std::string, int,         int)
    ExplicitInstantiation(int,         int,         std::string, std::string)
    ExplicitInstantiation(int,         int,         std::string, int)
    ExplicitInstantiation(int,         int,         int,         std::string)
    ExplicitInstantiation(int,         int,         int,         int)
    #undef ExplicitInstantiation
    m.def("sMagicDiv",
          nb::overload_cast<int, bool, int, int, int, rocisa::ContinuousRegister&>(
              &rocisa::sMagicDiv<int>),
          nb::arg("dest"),
          nb::arg("hasSMulHi"),
          nb::arg("dividend"),
          nb::arg("magicNumber"),
          nb::arg("magicShift"),
          nb::arg("tmpVgprRes"));
    m.def("sMagicDiv2",
          &rocisa::sMagicDiv2,
          nb::arg("dst"),
          nb::arg("dst2"),
          nb::arg("dividend"),
          nb::arg("magicNumber"),
          nb::arg("magicShiftAbit"),
          nb::arg("tmpSgpr"));
    m.def("vectorStaticMultiply",
          &rocisa::vectorStaticMultiply,
          nb::arg("product"),
          nb::arg("operand"),
          nb::arg("multiplier"),
          nb::arg("tmpSgprRes") = std::nullopt,
          nb::arg("comment")    = "");
    m.def("vectorStaticMultiplyAdd",
          &rocisa::vectorStaticMultiplyAdd,
          nb::arg("product"),
          nb::arg("operand"),
          nb::arg("multiplier"),
          nb::arg("accumulator"),
          nb::arg("tmpSgprRes") = std::nullopt,
          nb::arg("comment")    = "");
    m.def("scalarStaticMultiply64",
          &rocisa::scalarStaticMultiply64,
          nb::arg("product"),
          nb::arg("operand"),
          nb::arg("multiplier"),
          nb::arg("tmpSgprRes") = std::nullopt,
          nb::arg("comment")    = "");
    m.def("vectorAddMultiplyBpe",
          &rocisa::vectorAddMultiplyBpe,
          nb::arg("dst"),
          nb::arg("src0"),
          nb::arg("src1"),
          nb::arg("bpe"),
          nb::arg("comment")    = "");
    m.def("vectorMultiplyBpe",
        nb::overload_cast<int, int, float, const std::string&>(
            &rocisa::vectorMultiplyBpe<int, int>),
        nb::arg("dst"),
        nb::arg("src"),
        nb::arg("bpe"),
        nb::arg("comment")    = "");
    m.def("vectorMultiplyBpe",
        nb::overload_cast<std::string, std::string, float, const std::string&>(
            &rocisa::vectorMultiplyBpe<std::string, std::string>),
        nb::arg("dst"),
        nb::arg("src"),
        nb::arg("bpe"),
        nb::arg("comment")    = "");
    m.def("vectorMultiply64Bpe",
          nb::overload_cast<int, int, float, int, const std::string&>(
              &rocisa::vectorMultiply64Bpe<int, int, int>),
          nb::arg("dst"),
          nb::arg("src"),
          nb::arg("bpe"),
          nb::arg("tmp"),
          nb::arg("comment")    = "");
    m.def("vectorMultiply64Bpe",
          nb::overload_cast<std::string, std::string, float, int, const std::string&>(
              &rocisa::vectorMultiply64Bpe<std::string, std::string, int>),
          nb::arg("dst"),
          nb::arg("src"),
          nb::arg("bpe"),
          nb::arg("tmp"),
          nb::arg("comment")    = "");
    m.def("scalarMultiplyBpe",
        nb::overload_cast<int, int, float, const std::string&>(
            &rocisa::scalarMultiplyBpe<int, int>),
        nb::arg("dst"),
        nb::arg("src"),
        nb::arg("bpe"),
        nb::arg("comment")    = "");
    m.def("scalarMultiplyBpe",
        nb::overload_cast<std::string, std::string, float, const std::string&>(
            &rocisa::scalarMultiplyBpe<std::string, std::string>),
        nb::arg("dst"),
        nb::arg("src"),
        nb::arg("bpe"),
        nb::arg("comment")    = "");
    m.def("scalarMultiplyBpe",
        nb::overload_cast<int, std::string, float, const std::string&>(
            &rocisa::scalarMultiplyBpe<int, std::string>),
        nb::arg("dst"),
        nb::arg("src"),
        nb::arg("bpe"),
        nb::arg("comment")    = "");
    m.def("scalarMultiplyBpe",
        nb::overload_cast<std::string, int, float, const std::string&>(
            &rocisa::scalarMultiplyBpe<std::string, int>),
        nb::arg("dst"),
        nb::arg("src"),
        nb::arg("bpe"),
        nb::arg("comment")    = "");
    m.def("scalarMultiply64Bpe",
          nb::overload_cast<int, int, float, int, const std::string&>(
              &rocisa::scalarMultiply64Bpe<int, int, int>),
          nb::arg("dst"),
          nb::arg("src"),
          nb::arg("bpe"),
          nb::arg("tmp"),
          nb::arg("comment")    = "");
    m.def("scalarMultiply64Bpe",
        nb::overload_cast<std::string, std::string, float, int, const std::string&>(
            &rocisa::scalarMultiply64Bpe<std::string, std::string, int>),
        nb::arg("dst"),
        nb::arg("src"),
        nb::arg("bpe"),
        nb::arg("tmp"),
        nb::arg("comment")    = "");
    m.def("isStinkyTofuTarget", &rocisa::isStinkyTofuTarget);
    m.def("scalarStaticCeilDivideUInt31",
          &rocisa::scalarStaticCeilDivideUInt31,
          nb::arg("qReg"),
          nb::arg("nReg"),
          nb::arg("divisor"),
          nb::arg("tmpSgprRes"));
    m.def("scalarStaticDivideUInt32",
          &rocisa::scalarStaticDivideUInt32,
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("nReg"),
          nb::arg("divisor"),
          nb::arg("tmpSgprRes"),
          nb::arg("doRemainder"));
    m.def("scalarStaticCeilDivideUInt32",
          &rocisa::scalarStaticCeilDivideUInt32,
          nb::arg("qReg"),
          nb::arg("nReg"),
          nb::arg("divisor"),
          nb::arg("rReg"),
          nb::arg("tmpSgprRes"));
    m.def("scalarStaticIsEdgeTileUInt31",
          &rocisa::scalarStaticIsEdgeTileUInt31,
          nb::arg("tmpSgprRes"),
          nb::arg("wgReg"),
          nb::arg("nwgReg"),
          nb::arg("sizeReg"),
          nb::arg("macroTile"));
    m.def("scalarStaticIsEdgeTileFromOffsetUInt31",
          &rocisa::scalarStaticIsEdgeTileFromOffsetUInt31,
          nb::arg("tmpSgprRes"),
          nb::arg("wgTimesMtReg"),
          nb::arg("wgReg"),
          nb::arg("nwgReg"),
          nb::arg("sizeReg"),
          nb::arg("macroTile"));
    m.def("scalarStaticIsEdgeTileUInt32",
          &rocisa::scalarStaticIsEdgeTileUInt32,
          nb::arg("tmpSgprRes"),
          nb::arg("wgReg"),
          nb::arg("nwgReg"),
          nb::arg("sizeReg"),
          nb::arg("macroTile"),
          nb::arg("lastWgComment"),
          nb::arg("remCompare"));
    m.def("scalarEvenSplitStart",
          &rocisa::scalarEvenSplitStart,
          nb::arg("dstReg"),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("gReg"),
          nb::arg("tmpReg"));
    m.def("scalarEvenSplitCount",
          &rocisa::scalarEvenSplitCount,
          nb::arg("dstReg"),
          nb::arg("qReg"),
          nb::arg("rReg"),
          nb::arg("gReg"),
          nb::arg("tmpReg"),
          nb::arg("comment") = "tmp<-numIterMyWg+1");
    m.def("scalarStaticPaddedOffset",
          &rocisa::scalarStaticPaddedOffset,
          nb::arg("dstReg"),
          nb::arg("wReg"),
          nb::arg("stride"),
          nb::arg("padBlock"),
          nb::arg("padSize"),
          nb::arg("constOffset"),
          nb::arg("tmpReg"),
          nb::arg("comment"),
          nb::arg("divideTmpSgprRes") = std::nullopt);
    m.def("vectorStaticAlignDown",
          &rocisa::vectorStaticAlignDown,
          nb::arg("dstReg"),
          nb::arg("srcReg"),
          nb::arg("divisor"),
          nb::arg("multiplier"),
          nb::arg("today"));
    m.def("scalarHigh16",
          &rocisa::scalarHigh16,
          nb::arg("dstReg"),
          nb::arg("srcReg"),
          nb::arg("comment") = "");
    m.def("scalarStaticRemainderUInt32",
          &rocisa::scalarStaticRemainderUInt32,
          nb::arg("dstReg"),
          nb::arg("nReg"),
          nb::arg("divisor"),
          nb::arg("comment") = "");
    m.def("scalarStaticEvenSplitCount",
          &rocisa::scalarStaticEvenSplitCount,
          nb::arg("dstReg"),
          nb::arg("nReg"),
          nb::arg("gReg"),
          nb::arg("groups"),
          nb::arg("tmpReg"),
          nb::arg("comment") = "");
    m.def("scalarStaticQueueSelect",
          &rocisa::scalarStaticQueueSelect,
          nb::arg("select"),
          nb::arg("addressReg"),
          nb::arg("item"),
          nb::arg("baseReg"),
          nb::arg("boundReg"),
          nb::arg("totalReg"),
          nb::arg("gridReg"),
          nb::arg("queues"));
}

