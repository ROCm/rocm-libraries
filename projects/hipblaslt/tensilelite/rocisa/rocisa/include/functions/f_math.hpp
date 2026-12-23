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
#include "instruction/extension.hpp"

#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>

namespace {
    template <typename T>
    inline std::string to_string_flexible(const T& value) {
        using U = std::decay_t<T>;
        if constexpr (std::is_same_v<U, std::string>) {
            return value;
        } else if constexpr (std::is_arithmetic_v<U>) {
            return std::to_string(value);
        } else {
            static_assert(std::is_arithmetic_v<U> || std::is_same_v<U, std::string>,
                          "to_string_flexible only supports arithmetic types and std::string");
            return {}; // fallback, won't be reached due to static_assert
        }
    }

    template <typename T>
    inline auto getVgpr(T vgpr, int idx) {
        using U = std::decay_t<T>;
        if constexpr (std::is_same_v<U, int>) {
            return rocisa::vgpr(vgpr + idx);
        } else if constexpr (std::is_same_v<U, std::string>) {
            return rocisa::vgpr(vgpr + "+" + std::to_string(idx));
        } else {
            return rocisa::vgpr(-1);
        }
    }

    template <typename T>
    inline auto getSgpr(T sgpr, int idx) {
        using U = std::decay_t<T>;
        if constexpr (std::is_same_v<U, int>) {
            return rocisa::sgpr(sgpr + idx);
        } else if constexpr (std::is_same_v<U, std::string>) {
            return rocisa::sgpr(sgpr + "+" + std::to_string(idx));
        } else {
            return rocisa::sgpr(-1);
        }
    }
}

namespace rocisa
{
    ///////////////////////////////////////
    // Divide & Remainder
    // quotient register, remainder register, dividend register, divisor, tmpVgprx2
    ///////////////////////////////////////

    template <typename QREG, typename DREG>
    std::shared_ptr<Module>
        vectorStaticDivideAndRemainder(QREG                              qReg,
                                       int                               rReg,
                                       DREG                              dReg,
                                       int                               divisor,
                                       std::optional<ContinuousRegister> tmpVgprRes,
                                       bool                              doRemainder = true,
                                       const std::string&                comment     = "")
    {
        auto qRegStr = to_string_flexible(qReg);
        auto dRegStr = to_string_flexible(dReg);
        std::string dComment = comment.empty()
                                   ? qRegStr + " = " + dRegStr + " / " + std::to_string(divisor)
                                   : comment;
        std::string rComment = comment.empty() ? std::to_string(rReg) + " = " + dRegStr + " % "
                                                     + std::to_string(divisor)
                                               : comment;

        auto module = std::make_shared<Module>("vectorStaticDivideAndRemainder");

        auto qRegVgpr = vgpr(qReg);
        auto rRegVgpr = vgpr(rReg);
        auto dRegVgpr = vgpr(dReg);

        if((divisor & (divisor - 1)) == 0)
        { // power of 2
            int divisor_log2 = static_cast<int>(std::log2(divisor));
            module->addT<VLShiftRightB32>(qRegVgpr, divisor_log2, dRegVgpr, dComment);
            if(doRemainder)
            {
                module->addT<VAndB32>(rRegVgpr, divisor - 1, dRegVgpr, rComment);
            }
        }
        else
        {
            if(!tmpVgprRes || tmpVgprRes->size < 2)
            {
                throw std::runtime_error("Invalid tmpVgprRes, must be at least 2");
            }
            int  tmpVgprIdx = tmpVgprRes->idx;
            auto tmpVgpr    = vgpr(tmpVgprIdx);
            auto tmpVgpr1   = vgpr(tmpVgprIdx + 1);

            int shift = 32 + 1;
            int magic = ((1ULL << shift) / divisor) + 1;
            /*
        if divisor == 30:
            shift = 32+2
        elif divisor >= 14:
            shift = 32+4
        elif divisor >= 7:
            shift = 32+3
        elif divisor >= 6:
            shift = 32+2 # this was 32+3 but divisor hex didn't fit into 32 bits
        elif divisor >= 5:
            shift = 32+2
        elif divisor >= 3:
            shift = 32+1
        */
            if(magic <= 64 && magic >= -16)
            {
                module->addT<VMulHIU32>(tmpVgpr1, dRegVgpr, magic, dComment);
                module->addT<VMulLOU32>(tmpVgpr, dRegVgpr, magic, dComment);
            }
            else
            {
                module->addT<VMovB32>(tmpVgpr, magic);
                module->addT<VMulHIU32>(tmpVgpr1, dRegVgpr, tmpVgpr, dComment);
                module->addT<VMulLOU32>(tmpVgpr, dRegVgpr, tmpVgpr, dComment);
            }

            module->addT<VLShiftRightB64>(
                vgpr(tmpVgprIdx, 2), shift, vgpr(tmpVgprIdx, 2), dComment);
            module->addT<VMovB32>(qRegVgpr, tmpVgpr, std::nullopt, dComment);

            if(doRemainder)
            {
                if(divisor <= 64 && divisor >= -16)
                {
                    module->addT<VMulLOU32>(tmpVgpr, qRegVgpr, divisor, rComment);
                }
                else
                {
                    module->addT<VMovB32>(tmpVgpr1, divisor);
                    module->addT<VMulLOU32>(tmpVgpr, qRegVgpr, tmpVgpr1, rComment);
                }
                module->addT<VSubU32>(rRegVgpr, dRegVgpr, tmpVgpr, rComment);
            }
        }

        return module;
    }

    template <typename QREG, typename DREG>
    std::shared_ptr<Module> vectorStaticDivide(QREG                              qReg,
                                               DREG                              dReg,
                                               int                               divisor,
                                               std::optional<ContinuousRegister> tmpVgprRes,
                                               const std::string&                comment = "")
    {
        int  rReg = -1; // unused
        auto module
            = vectorStaticDivideAndRemainder(qReg, rReg, dReg, divisor, tmpVgprRes, false, comment);
        module->name = "vectorStaticDivide (reg=-1)";
        return module;
    }

    inline std::shared_ptr<Module> vectorUInt32DivideAndRemainder(int  qReg,
                                                                  int  dReg,
                                                                  int  divReg,
                                                                  int  rReg,
                                                                  bool doRemainder           = true,
                                                                  const std::string& comment = "")
    {
        auto qRegVgpr   = vgpr(qReg);
        auto rRegVgpr   = vgpr(rReg);
        auto dRegVgpr   = vgpr(dReg);
        auto divRegVgpr = vgpr(divReg);

        std::string dComment = comment.empty() ? qRegVgpr->toString() + " = " + dRegVgpr->toString()
                                                     + " / " + divRegVgpr->toString()
                                               : comment;
        std::string rComment = comment.empty() ? rRegVgpr->toString() + " = " + dRegVgpr->toString()
                                                     + " % " + divRegVgpr->toString()
                                               : comment;

        auto pEXEC = MAKE(EXEC);

        auto module = std::make_shared<Module>("vectorUInt32DivideAndRemainder");
        module->addT<VCvtU32toF32>(qRegVgpr, divRegVgpr, std::nullopt, dComment);
        module->addT<VRcpIFlagF32>(qRegVgpr, qRegVgpr, dComment);
        module->addT<VCvtU32toF32>(rRegVgpr, dRegVgpr, std::nullopt, dComment);
        module->addT<VMulF32>(qRegVgpr, qRegVgpr, rRegVgpr, std::nullopt, dComment);
        module->addT<VCvtF32toU32>(qRegVgpr, qRegVgpr, std::nullopt, dComment);
        module->addT<VMulU32U24>(rRegVgpr, qRegVgpr, divRegVgpr, dComment);
        module->addT<VSubU32>(rRegVgpr, dRegVgpr, rRegVgpr, dComment);
        module->addT<VCmpXEqU32>(pEXEC, rRegVgpr, divRegVgpr, std::nullopt, dComment);
        module->addT<VAddU32>(qRegVgpr, 1, qRegVgpr, dComment);
        if(doRemainder)
        {
            module->addT<VMovB32>(rRegVgpr, 0, std::nullopt, rComment);
        }
        module->addT<SMovB64>(pEXEC, -1, dComment);
        return module;
    }

    inline std::shared_ptr<Module> vectorUInt32CeilDivideAndRemainder(int  qReg,
                                                                      int  dReg,
                                                                      int  divReg,
                                                                      int  rReg,
                                                                      bool doRemainder = true,
                                                                      const std::string& comment
                                                                      = "")
    {
        auto qRegVgpr   = vgpr(qReg);
        auto rRegVgpr   = vgpr(rReg);
        auto dRegVgpr   = vgpr(dReg);
        auto divRegVgpr = vgpr(divReg);

        std::string dComment = comment.empty()
                                   ? qRegVgpr->toString() + " = ceil(" + dRegVgpr->toString()
                                         + " / " + divRegVgpr->toString() + ")"
                                   : comment;
        std::string rComment = comment.empty() ? rRegVgpr->toString() + " = " + dRegVgpr->toString()
                                                     + " % " + divRegVgpr->toString()
                                               : comment;

        auto pVCC  = MAKE(VCC);
        auto pEXEC = MAKE(EXEC);

        auto module = std::make_shared<Module>("vectorUInt32CeilDivideAndRemainder");
        module->addT<VCvtU32toF32>(qRegVgpr, divRegVgpr, std::nullopt, dComment);
        module->addT<VRcpIFlagF32>(qRegVgpr, qRegVgpr, dComment);
        module->addT<VCvtU32toF32>(rRegVgpr, dRegVgpr, std::nullopt, dComment);
        module->addT<VMulF32>(qRegVgpr, qRegVgpr, rRegVgpr, std::nullopt, dComment);
        module->addT<VCvtF32toU32>(qRegVgpr, qRegVgpr, std::nullopt, dComment);
        module->addT<VMulU32U24>(rRegVgpr, qRegVgpr, divRegVgpr, dComment);
        module->addT<VSubU32>(rRegVgpr, dRegVgpr, rRegVgpr, dComment);
        module->addT<VCmpNeU32>(pVCC, rRegVgpr, 0, std::nullopt, dComment);
        module->addT<VAddCCOU32>(qRegVgpr, pVCC, qRegVgpr, 0, pVCC, "ceil");
        if(doRemainder)
        {
            module->addT<VCmpXEqU32>(pEXEC, rRegVgpr, divRegVgpr, std::nullopt, rComment);
            module->addT<VMovB32>(rRegVgpr, 0, std::nullopt, rComment);
            module->addT<SMovB64>(pEXEC, -1, dComment);
        }
        return module;
    }

    template <typename RREG, typename DREG>
    std::shared_ptr<Module> vectorStaticRemainder(int                               qReg,
                                                  RREG                              rReg,
                                                  DREG                              dReg,
                                                  int                               divisor,
                                                  std::optional<ContinuousRegister> tmpVgprRes,
                                                  std::optional<ContinuousRegister> tmpSgprRes,
                                                  const std::string&                comment = "")
    {
        auto qRegVgpr = vgpr(qReg);
        auto rRegVgpr = vgpr(rReg);
        auto dRegVgpr = vgpr(dReg);

        std::string dComment = comment.empty() ? rRegVgpr->toString() + " = " + dRegVgpr->toString()
                                                     + " % " + std::to_string(divisor)
                                               : comment;

        auto module = std::make_shared<Module>("vectorStaticRemainder");

        if((divisor & (divisor - 1)) == 0)
        { // power of 2
            module->addT<VAndB32>(rRegVgpr, divisor - 1, dRegVgpr, dComment);
        }
        else
        {
            if(!tmpVgprRes || tmpVgprRes->size < 2)
            {
                throw std::runtime_error("Invalid tmpVgprRes, must be at least 2");
            }
            int  tmpVgprIdx = tmpVgprRes->idx;
            auto tmpVgpr    = vgpr(tmpVgprIdx);
            auto tmpVgpr1   = vgpr(tmpVgprIdx + 1);

            if(!tmpSgprRes || tmpSgprRes->size < 1)
            {
                throw std::runtime_error("Invalid tmpSgprRes, must be at least 1");
            }
            int  tmpSgprIdx = tmpSgprRes->idx;
            auto tmoSgpr    = sgpr(tmpSgprIdx);

            int shift = 32 + 1;
            int magic = ((1ULL << shift) / divisor) + 1;

            /*
        if divisor == 30:
            shift = 32+2
        elif divisor >= 14:
            shift = 32+4
        elif divisor >= 7:
            shift = 32+3
        elif divisor >= 6:
            shift = 32+2 # this was 32+3 but divisor hex didn't fit into 32 bits
        elif divisor >= 5:
            shift = 32+2
        elif divisor >= 3:
            shift = 32+1
        */

            if(magic <= 64 && magic >= -16)
            {
                module->addT<VMulHIU32>(tmpVgpr1, dRegVgpr, magic, dComment);
                module->addT<VMulLOU32>(tmpVgpr, dRegVgpr, magic, dComment);
            }
            else
            {
                module->addT<SMovB32>(tmoSgpr, magic, dComment);
                module->addT<VMulHIU32>(tmpVgpr1, dRegVgpr, tmoSgpr, dComment);
                module->addT<VMulLOU32>(tmpVgpr, dRegVgpr, tmoSgpr, dComment);
            }

            module->addT<VLShiftRightB64>(
                vgpr(tmpVgprIdx, 2), shift, vgpr(tmpVgprIdx, 2), dComment);
            module->addT<VMovB32>(qRegVgpr, tmpVgpr, std::nullopt, dComment);

            if(divisor <= 64 && divisor >= -16)
            {
                module->addT<VMulLOU32>(tmpVgpr, qRegVgpr, divisor, dComment);
            }
            else
            {
                module->addT<SMovB32>(tmoSgpr, divisor, dComment);
                module->addT<VMulLOU32>(tmpVgpr, qRegVgpr, tmoSgpr, dComment);
            }

            module->addT<VSubU32>(rRegVgpr, dRegVgpr, tmpVgpr, dComment);
        }

        return module;
    }

    // only used for loop unroll and GlobalSplitU
    // doRemainder==0 : compute quotient only
    // doRemainder==1 : compute quotient and remainder
    // doRemainder==2 : only compute remainder (not quotient unless required for remainder)
    // dreg == dividend
    // tmpSgpr must be 2 SPGRs
    // qReg and dReg can be "sgpr[..]" or names of sgpr (will call sgpr)
    template <typename QREG, typename RREG, typename DREG>
    std::shared_ptr<Module>
        scalarStaticDivideAndRemainder(QREG                              qReg,
                                       RREG                              rReg,
                                       DREG                              dReg,
                                       int                               divisor,
                                       std::optional<ContinuousRegister> tmpSgprRes,
                                       int                               doRemainder = 1)
    {
        auto qRegSgpr = [&qReg]() {
            if constexpr(std::is_same_v<QREG, int> || std::is_same_v<QREG, std::string>)
            {
                return sgpr(qReg);
            }
            else
            {
                return qReg;
            }
        }();

        auto rRegSgpr = [&rReg]() {
            if constexpr(std::is_same_v<RREG, int> || std::is_same_v<RREG, std::string>)
            {
                return sgpr(rReg);
            }
            else
            {
                return rReg;
            }
        }();

        auto dRegSgpr = [&dReg]() {
            if constexpr(std::is_same_v<DREG, int> || std::is_same_v<DREG, std::string>)
            {
                return sgpr(dReg);
            }
            else
            {
                return dReg;
            }
        }();

        auto module = std::make_shared<Module>("scalarStaticDivideAndRemainder");

        if((divisor & (divisor - 1)) == 0)
        { // power of 2
            int divisor_log2 = static_cast<int>(std::log2(divisor));
            if(doRemainder != 2)
            {
                module->addT<SLShiftRightB32>(qRegSgpr,
                                              divisor_log2,
                                              dRegSgpr,
                                              qRegSgpr->toString() + " = " + dRegSgpr->toString()
                                                  + " / " + std::to_string(divisor));
            }
            if(doRemainder)
            {
                module->addT<SAndB32>(rRegSgpr,
                                      divisor - 1,
                                      dRegSgpr,
                                      rRegSgpr->toString() + " = " + dRegSgpr->toString() + " % "
                                          + std::to_string(divisor));
            }
        }
        else
        {
            if(!tmpSgprRes || tmpSgprRes->size < 2)
            {
                throw std::runtime_error("Invalid tmpSgprRes, must be at least 2");
            }
            int  tmpSgprIdx = tmpSgprRes->idx;
            auto tmpSgpr    = sgpr(tmpSgprIdx);
            auto tmpSgpr1   = sgpr(tmpSgprIdx + 1);
            auto tmp2Sgpr   = sgpr(tmpSgprIdx, 2);
            /*
            if divisor == 30:
                shift = 32+2
            elif divisor >= 14:
                shift = 32+4
            elif divisor >= 6:
                shift = 32+3
            elif divisor >= 5:
                shift = 32+2
            elif divisor >= 3:
                shift = 32+1
            */
            int shift = 32 + 1;
            int magic = ((1ULL << shift) / divisor) + 1;

            // Keep dividend * magic as a full 64-bit product in tmp2Sgpr; a 32-bit
            // product wraps once dividend * magic reaches 2^32.
            module->addT<SMulHIU32>(
                tmpSgpr1, dRegSgpr, magic, "STATIC_DIV: divisor=" + std::to_string(divisor));
            module->addT<SMulI32>(tmpSgpr, dRegSgpr, magic, "tmp = dividend * magic");
            module->addT<SLShiftRightB64>(
                tmp2Sgpr, shift, tmp2Sgpr, "tmp = (dividend * magic) >> shift");
            module->addT<SMovB32>(qRegSgpr, tmpSgpr, "quotient");

            if(doRemainder)
            {
                module->addT<SMulI32>(tmpSgpr, qRegSgpr, divisor, "quotient*divisor");
                module->addT<SSubU32>(
                    rRegSgpr, dRegSgpr, tmpSgpr, "rReg = dividend - quotient*divisor");
            }
        }

        return module;
    }

    template <typename QREG, typename DREG>
    std::shared_ptr<Module> scalarStaticCeilDivide(QREG                              qReg,
                                                   DREG                              dReg,
                                                   int                               divisor,
                                                   std::optional<ContinuousRegister> tmpSgprRes)
    {
        auto qRegSgpr = [&qReg]() {
            if constexpr(std::is_same_v<QREG, int> || std::is_same_v<QREG, std::string>)
            {
                return sgpr(qReg);
            }
            else
            {
                return qReg;
            }
        }();

        auto dRegSgpr = [&dReg]() {
            if constexpr(std::is_same_v<DREG, int> || std::is_same_v<DREG, std::string>)
            {
                return sgpr(dReg);
            }
            else
            {
                return dReg;
            }
        }();

        auto module = std::make_shared<Module>("scalarStaticCeilDivide");

        if((divisor & (divisor - 1)) == 0)
        { // power of 2
            int divisor_log2 = static_cast<int>(std::log2(divisor));
            module->addT<SLShiftRightB32>(qRegSgpr,
                                          divisor_log2,
                                          dRegSgpr,
                                          qRegSgpr->toString() + " = " + dRegSgpr->toString()
                                              + " / " + std::to_string(divisor));
            auto tmpSgpr = sgpr(tmpSgprRes->idx);
            module->addT<SAndB32>(tmpSgpr,
                                  divisor - 1,
                                  dRegSgpr,
                                  tmpSgpr->toString() + " = " + dRegSgpr->toString() + " % "
                                      + std::to_string(divisor));
            module->addT<SAddCU32>(qRegSgpr, qRegSgpr, 0);
        }
        else
        {
            if(!tmpSgprRes || tmpSgprRes->size < 2)
            {
                throw std::runtime_error("Invalid tmpSgprRes, must be at least 2");
            }
            int  tmpSgprIdx = tmpSgprRes->idx;
            auto tmpSgpr    = sgpr(tmpSgprIdx);
            auto tmpSgpr1   = sgpr(tmpSgprIdx + 1);
            auto tmp2Sgpr   = sgpr(tmpSgprIdx, 2);
            /*
            if divisor == 30:
                shift = 32+2
            elif divisor >= 14:
                shift = 32+4
            elif divisor >= 6:
                shift = 32+3
            elif divisor >= 5:
                shift = 32+2
            elif divisor >= 3:
                shift = 32+1
            */
            int shift = 32 + 1;
            int magic = ((1ULL << shift) / divisor) + 1;

            // Keep dividend * magic as a full 64-bit product in tmp2Sgpr; a 32-bit
            // product wraps once dividend * magic reaches 2^32.
            module->addT<SMulHIU32>(
                tmpSgpr1, dRegSgpr, magic, "STATIC_DIV: divisor=" + std::to_string(divisor));
            module->addT<SMulI32>(tmpSgpr, dRegSgpr, magic, "tmp = dividend * magic");
            module->addT<SLShiftRightB64>(tmp2Sgpr, shift, tmp2Sgpr, "tmp0 = quotient");
            module->addT<SMulI32>(tmpSgpr1, tmpSgpr, divisor, "tmp1 = quotient * divisor");
            module->addT<SCmpLgU32>(
                tmpSgpr1, dRegSgpr, "if (quotient * divisor != dividend), result+=1");
            module->addT<SAddCU32>(
                qRegSgpr, tmpSgpr, 0, "if (quotient * divisor != dividend), result+=1");
        }

        return module;
    }

    template <typename QREG, typename RREG, typename DREG>
    std::shared_ptr<Module> scalarStaticRemainder(QREG                              qReg,
                                                  RREG                              rReg,
                                                  DREG                              dReg,
                                                  int                               divisor,
                                                  std::optional<ContinuousRegister> tmpSgprRes,
                                                  const std::string&                comment = "")
    {
        auto module = std::make_shared<Module>("scalarStaticRemainder");

        auto rRegSgpr = sgpr(rReg);
        auto dRegSgpr = sgpr(dReg);

        std::string dComment = comment.empty() ? rRegSgpr->toString() + " = " + dRegSgpr->toString()
                                                     + " % " + std::to_string(divisor)
                                               : comment;

        if((divisor & (divisor - 1)) == 0)
        { // power of 2
            module->addT<SAndB32>(rRegSgpr, divisor - 1, dRegSgpr, dComment);
        }
        else
        {
            auto qRegSgpr = sgpr(qReg);

            if(!tmpSgprRes || tmpSgprRes->size < 3)
            {
                throw std::runtime_error("Invalid tmpSgprRes, must be at least 3");
            }
            int  tmpSgprIdx = tmpSgprRes->idx;
            auto tmpSgpr    = sgpr(tmpSgprIdx);
            auto tmpSgpr1   = sgpr(tmpSgprIdx + 1);
            auto tmpSgpr2   = sgpr(tmpSgprIdx + 2);
            auto tmp2Sgpr   = sgpr(tmpSgprIdx, 2);
            /*
            if divisor == 30:
                shift = 32+2
            elif divisor >= 14:
                shift = 32+4
            elif divisor >= 7:
                shift = 32+3
            elif divisor >= 6:
                shift = 32+2 # this was 32+3 but divisor hex didn't fit into 32 bits
            elif divisor >= 5:
                shift = 32+2
            elif divisor >= 3:
                shift = 32+1
            */
            int shift = 32 + 1;
            int magic = ((1ULL << shift) / divisor) + 1;

            if(magic <= 64 && magic >= -16)
            {
                module->addT<SMulHIU32>(tmpSgpr1, dRegSgpr, magic, dComment);
                module->addT<SMulI32>(tmpSgpr, dRegSgpr, magic, dComment);
            }
            else
            {
                module->addT<SMovB32>(tmpSgpr2, magic, dComment);
                module->addT<SMulHIU32>(tmpSgpr1, dRegSgpr, tmpSgpr2, dComment);
                module->addT<SMulI32>(tmpSgpr, dRegSgpr, tmpSgpr2, dComment);
            }

            module->addT<SLShiftRightB64>(tmp2Sgpr, shift, tmp2Sgpr, dComment);
            module->addT<SMovB32>(qRegSgpr, tmpSgpr, dComment);

            if(divisor <= 64 && divisor >= -16)
            {
                module->addT<SMulI32>(tmpSgpr, qRegSgpr, divisor, dComment);
            }
            else
            {
                module->addT<SMovB32>(tmpSgpr2, divisor, dComment);
                module->addT<SMulI32>(tmpSgpr, qRegSgpr, tmpSgpr2, dComment);
            }

            module->addT<SSubU32>(rRegSgpr, dRegSgpr, tmpSgpr, dComment);
        }

        return module;
    }

    // Use fp64 reciprocal instruction to compute integer division.
    // This gives accurate results for dividends up to 2^24 and divisors up to 2^16.
    template <typename QREG, typename DREG, typename DIVREG, typename RREG>
    std::shared_ptr<Module> scalarUInt24DivideAndRemainder(QREG                qReg,
                                                           DREG                dReg,
                                                           DIVREG              divReg,
                                                           RREG                rReg,
                                                           ContinuousRegister& tmpVgprRes,
                                                           int                 wavewidth,
                                                           bool                doRemainder = true,
                                                           bool                doQuotient = true,
                                                           const std::string&  comment     = "")
    {
        auto module = std::make_shared<Module>("scalarUInt24DivideAndRemainder");

        auto qRegSgpr   = sgpr(qReg);
        auto rRegSgpr   = sgpr(rReg);
        auto dRegSgpr   = sgpr(dReg);
        auto divRegSgpr = sgpr(divReg);

        std::string dComment = comment.empty() ? qRegSgpr->toString() + " = " + dRegSgpr->toString()
                                                     + " / " + divRegSgpr->toString()
                                               : comment;

        std::string rComment = "";
        if(doRemainder)
        {
            rComment = comment.empty() ? sgpr(rReg)->toString() + " = " + dRegSgpr->toString()
                                             + " % " + divRegSgpr->toString()
                                       : comment;
        }

        if(tmpVgprRes.size < 4)
        {
            throw std::runtime_error("Invalid tmpVgprRes, must be at least 4");
        }
        auto tmpVgpr  = tmpVgprRes.idx;
        auto tmpVgpr1 = tmpVgprRes.idx + 2;

        auto pEXEC = MAKE(EXEC);

        module->addT<VCvtU32toF64>(vgpr(tmpVgpr, 2), divRegSgpr, std::nullopt, dComment);
        module->addT<VRcpF64>(vgpr(tmpVgpr, 2), vgpr(tmpVgpr, 2), dComment);
        module->addT<VCvtU32toF64>(vgpr(tmpVgpr1, 2), dRegSgpr, std::nullopt, dComment);
        module->addT<VMulF64>(vgpr(tmpVgpr, 2), vgpr(tmpVgpr, 2), vgpr(tmpVgpr1, 2), std::nullopt, dComment);
        module->addT<VCvtF64toU32>(vgpr(tmpVgpr), vgpr(tmpVgpr, 2), std::nullopt, dComment);

        module->addT<VMulLOU32>(vgpr(tmpVgpr + 1), vgpr(tmpVgpr), divRegSgpr, dComment);
        module->addT<VSubU32>(vgpr(tmpVgpr1), dRegSgpr, vgpr(tmpVgpr + 1), dComment);
        module->addT<VCmpXGeU32>(pEXEC, vgpr(tmpVgpr1), divRegSgpr, std::nullopt, dComment);
        module->addT<VAddU32>(vgpr(tmpVgpr), vgpr(tmpVgpr), 1, dComment);

        auto resetExec = [module, pEXEC](int wavewidth) {
            if(wavewidth == 64)
            {
                module->addT<SMovB64>(pEXEC, -1, "Reset exec");
            }
            else
            {
                module->addT<SMovB32>(pEXEC, -1, "Reset exec");
            }
        };
        resetExec(wavewidth);

        if(doRemainder)
        {
            module->addT<VMulLOU32>(vgpr(tmpVgpr + 1), vgpr(tmpVgpr), divRegSgpr, dComment);
            module->addT<VSubU32>(vgpr(tmpVgpr1), dRegSgpr, vgpr(tmpVgpr + 1), dComment);
        }

        if(doQuotient)
        {
            module->addT<VReadfirstlaneB32>(qRegSgpr, vgpr(tmpVgpr), "quotient");
        }
        else
        {
            module->addT<SNop>(0);
        }

        if(doRemainder)
        {
            module->addT<VReadfirstlaneB32>(sgpr(rReg), vgpr(tmpVgpr1), "remainder");
        }

        return module;
    }

    template <typename QREG, typename DREG, typename DIVREG, typename RREG>
    std::shared_ptr<Module> scalarUInt32DivideAndRemainder(QREG                qReg,
                                                           DREG                dReg,
                                                           DIVREG              divReg,
                                                           RREG                rReg,
                                                           ContinuousRegister& tmpVgprRes,
                                                           int                 wavewidth,
                                                           bool                doRemainder = true,
                                                           const std::string&  comment     = "")
    {
        auto module = std::make_shared<Module>("scalarUInt32DivideAndRemainder");

        auto qRegSgpr   = sgpr(qReg);
        auto rRegSgpr   = sgpr(rReg);
        auto dRegSgpr   = sgpr(dReg);
        auto divRegSgpr = sgpr(divReg);

        std::string dComment = comment.empty() ? qRegSgpr->toString() + " = " + dRegSgpr->toString()
                                                     + " / " + divRegSgpr->toString()
                                               : comment;

        std::string rComment = "";
        if(doRemainder)
        {
            rComment = comment.empty() ? sgpr(rReg)->toString() + " = " + dRegSgpr->toString()
                                             + " % " + divRegSgpr->toString()
                                       : comment;
        }

        if(tmpVgprRes.size < 2)
        {
            throw std::runtime_error("Invalid tmpVgprRes, must be at least 2");
        }
        auto tmpVgpr  = vgpr(tmpVgprRes.idx);
        auto tmpVgpr1 = vgpr(tmpVgprRes.idx + 1);

        auto pEXEC = MAKE(EXEC);

        auto resetExec = [module, pEXEC](int wavewidth) {
            if(wavewidth == 64)
            {
                module->addT<SMovB64>(pEXEC, -1, "Reset exec");
            }
            else
            {
                module->addT<SMovB32>(pEXEC, -1, "Reset exec");
            }
        };

        // Exact for every 32-bit dividend and nonzero divisor (the LLVM AMDGPU
        // udiv32 expansion). The 0x4f7ffffe scale (2^32 - 512) keeps the
        // reciprocal estimate below 2^32 / divisor for a 1-ulp v_rcp_iflag_f32,
        // which the Newton step and the two corrections below rely on. The scale
        // move sits between v_rcp_iflag_f32 and its consumer because gfx942,
        // gfx950 and gfx1250 need one wait state there.
        module->addT<VCvtU32toF32>(tmpVgpr, divRegSgpr, std::nullopt, dComment);
        module->addT<VRcpIFlagF32>(tmpVgpr, tmpVgpr, dComment);
        module->addT<VMovB32>(tmpVgpr1, std::string("0x4f7ffffe"), std::nullopt, "2^32 - 512");
        module->addT<VMulF32>(tmpVgpr, tmpVgpr1, tmpVgpr, std::nullopt, "2^32 / divisor");
        module->addT<VCvtF32toU32>(tmpVgpr, tmpVgpr, std::nullopt, dComment);
        module->addT<VMulLOU32>(tmpVgpr1, tmpVgpr, divRegSgpr, "refine 2^32 / divisor");
        module->addT<VSubU32>(tmpVgpr1, 0, tmpVgpr1, "refine 2^32 / divisor");
        module->addT<VMulHIU32>(tmpVgpr1, tmpVgpr, tmpVgpr1, "refine 2^32 / divisor");
        module->addT<VAddU32>(tmpVgpr, tmpVgpr, tmpVgpr1, "refine 2^32 / divisor");
        module->addT<VMulHIU32>(tmpVgpr, dRegSgpr, tmpVgpr, dComment);
        module->addT<VMulLOU32>(tmpVgpr1, tmpVgpr, divRegSgpr, dComment);
        module->addT<VSubU32>(tmpVgpr1, dRegSgpr, tmpVgpr1, doRemainder ? rComment : dComment);
        for(int i = 0; i < 2; ++i)
        {
            module->addT<VCmpXGeU32>(
                pEXEC, tmpVgpr1, divRegSgpr, std::nullopt, "remainder >= divisor?");
            module->addT<VAddU32>(tmpVgpr, 1, tmpVgpr, "quotient + 1");
            module->addT<VSubU32>(tmpVgpr1, tmpVgpr1, divRegSgpr, "remainder - divisor");
            resetExec(wavewidth);
        }

        module->addT<VReadfirstlaneB32>(qRegSgpr, tmpVgpr, "quotient");

        if(doRemainder)
        {
            module->addT<VReadfirstlaneB32>(sgpr(rReg), tmpVgpr1, "remainder");
        }

        return module;
    }

    // Perform a magic division (mul by magic number and shift)
    // dest is two consec SGPR, used for intermediate temp as well as final result
    // result quotient returned in sgpr(dest,1)
    // tmpVgpr: Size 2
    template <typename DEST>
    std::shared_ptr<Module> sMagicDiv(DEST                dest,
                                      bool                hasSMulHi,
                                      int                 dividend,
                                      int                 magicNumber,
                                      int                 magicShift,
                                      ContinuousRegister& tmpVgpr)
    {
        auto module = std::make_shared<Module>("sMagicDiv");

        auto destSgpr  = sgpr(dest, 2);
        auto destSgpr0 = sgpr(dest);
        auto destSgpr1 = getSgpr(dest, 1);
        auto continuousReg = ContinuousRegister(tmpVgpr.idx, 2);

        module->addModuleAsFlatItems(SMulInt64to32(destSgpr0,
                                                   destSgpr1,
                                                   dividend,
                                                   magicNumber,
                                                   continuousReg,
                                                   hasSMulHi,
                                                   false,
                                                   "s_magic mul"));
        module->addT<SLShiftRightB64>(destSgpr, magicShift, destSgpr, "sMagicDiv");
        return module;
    }

    // Perform a sgpr version of magic division algo 2 (mul by magic number, Abit and shift)
    // dest is three consec SGPR, used for intermediate temp as well as final result
    // result quotient returned in sgpr(dest,1)
    inline std::shared_ptr<Module>
        sMagicDiv2(const std::shared_ptr<RegisterContainer>& dst,
                   const std::shared_ptr<RegisterContainer>& dst2,
                   const std::shared_ptr<RegisterContainer>& dividend,
                   const std::shared_ptr<RegisterContainer>& magicNumber,
                   const std::shared_ptr<RegisterContainer>& magicShiftAbit,
                   const std::shared_ptr<RegisterContainer>& tmpSgpr)
    {
        auto module = std::make_shared<Module>("sMagicDiv2");

        module->addT<SMulHIU32>(dst2, dividend, magicNumber, "s_magic mul, div alg 2");
        module->addT<SLShiftRightB32>(tmpSgpr, 31, magicShiftAbit, "tmpS = extract abit");
        module->addT<SMulI32>(dst, dividend, tmpSgpr, "s_magic mul, div alg 2");
        module->addT<SAddU32>(dst, dst, dst2);

        module->addT<SAndB32>(
            tmpSgpr, magicShiftAbit, 0x7fffffff, "tmpS = remove abit to final shift");
        module->addT<SLShiftRightB32>(dst, tmpSgpr, dst, "sMagicDiv Alg 2");

        return module;
    }

    // Multiply
    // product register, operand register, multiplier
    std::shared_ptr<Module> vectorStaticMultiply(const std::shared_ptr<RegisterContainer>& product,
                                                 const std::shared_ptr<RegisterContainer>& operand,
                                                 int multiplier,
                                                 const std::optional<ContinuousRegister>& tmpSgprRes
                                                 = std::nullopt,
                                                 const std::string& comment = "");

    // MultiplyAdd
    // product register, operand register, multiplier, accumulator
    std::shared_ptr<Module>
        vectorStaticMultiplyAdd(const std::shared_ptr<RegisterContainer>& product,
                                const std::shared_ptr<RegisterContainer>& operand,
                                int                                       multiplier,
                                const std::shared_ptr<RegisterContainer>& accumulator,
                                const std::optional<ContinuousRegister>&  tmpSgprRes = std::nullopt,
                                const std::string&                        comment    = "");

    // Multiply scalar for 64bit
    // product register, operand register, multiplier
    std::shared_ptr<Module>
        scalarStaticMultiply64(const std::shared_ptr<RegisterContainer>& product,
                               const std::shared_ptr<RegisterContainer>& operand,
                               int                                       multiplier,
                               const std::optional<ContinuousRegister>&  tmpSgprRes = std::nullopt,
                               const std::string&                        comment    = "");

    std::shared_ptr<Module>
        vectorAddMultiplyBpe(int dst,
                            int src0,
                            int src1,
                            float bpe,
                            const std::string&  comment = "");

    template<typename DST, typename SRC>
    std::shared_ptr<Module>
        vectorMultiplyBpe(DST dst,
                          SRC src,
                          float bpe,
                          const std::string&  comment     = "")
    {
        auto module = std::make_shared<Module>("vectorMultiplyBpe");
        std::string mcomment = comment + " (multiple bpe)";
        auto dstVgpr  = vgpr(dst);
        auto srcVgpr  = vgpr(src);
        if (bpe == 0.5) {
            module->addT<VLShiftRightB32>(dstVgpr, 1, srcVgpr, mcomment);
        } else if (bpe == 0.75) {
            module->addT<VMulLOU32>(dstVgpr, 6, srcVgpr, mcomment);
            module->addT<VLShiftRightB32>(dstVgpr, 3, dstVgpr, mcomment);
        } else {
            int bpe_log2 = static_cast<int>(std::log2(bpe));
            std::string dst_str = to_string_flexible<DST>(dst);
            std::string src_str = to_string_flexible<SRC>(src);
            if ((bpe_log2 == 0) && (dst_str == src_str)) {
                module->addCommentAlign(comment + " (bpe is 1, do nothing)");
            } else {
                module->addT<VLShiftLeftB32>(dstVgpr, bpe_log2, srcVgpr, mcomment);
            }
        }
        return module;
    }

    template<typename DST, typename SRC, typename TMP>
    std::shared_ptr<Module>
        vectorMultiply64Bpe(DST dst,
                            SRC src,
                            float bpe,
                            TMP tmp,
                            const std::string&  comment     = "")
    {
        auto module = std::make_shared<Module>("vectorMultiply64Bpe");
        std::string mcomment = comment + " (multiple bpe)";
        auto dstVgpr  = vgpr(dst, 2);
        auto srcVgpr  = vgpr(src, 2);
        auto tmpVgpr  = vgpr(tmp);
        if (bpe == 0.5) {
            module->addT<VLShiftRightB64>(dstVgpr, 1, srcVgpr, mcomment);
        } else if (bpe == 0.75) {
            auto dstVgpr0 = vgpr(dst);
            auto dstVgpr1 = getVgpr(dst,1);
            auto srcVgpr0 = vgpr(src);
            auto srcVgpr1 = getVgpr(src,1);
            module->addT<VMovB32>(tmpVgpr, srcVgpr1, std::nullopt, mcomment);
            module->addT<VMulHIU32>(dstVgpr1, 6, srcVgpr0, mcomment);
            module->addT<VMulLOU32>(dstVgpr0, 6, srcVgpr0, mcomment);
            module->addT<VMulLOU32>(tmpVgpr, 6, tmpVgpr, mcomment);
            module->addT<VAddU32>(dstVgpr1, dstVgpr1, tmpVgpr, mcomment);
            module->addT<VLShiftRightB64>(dstVgpr, 3, dstVgpr, mcomment);
        } else {
            int bpe_log2 = static_cast<int>(std::log2(bpe));
            std::string dst_str = to_string_flexible<DST>(dst);
            std::string src_str = to_string_flexible<SRC>(src);
            if ((bpe_log2 == 0) && (dst_str == src_str)) {
                module->addCommentAlign(comment + " (bpe is 1, do nothing)");
            } else {
                module->addT<VLShiftLeftB64>(dstVgpr, bpe_log2, srcVgpr, mcomment);
            }
        }
        return module;
    }

    template<typename DST, typename SRC>
    std::shared_ptr<Module>
        scalarMultiplyBpe(DST dst,
                          SRC src,
                          float bpe,
                          const std::string&  comment     = "")
    {
        auto module = std::make_shared<Module>("scalarMultiplyBpe");
        std::string mcomment = comment + " (multiple bpe)";
        auto dstSgpr = sgpr(dst);
        auto srcSgpr = sgpr(src);
        if (bpe == 0.5) {
            module->addT<SLShiftRightB32>(dstSgpr, 1, srcSgpr, mcomment);
        } else if (bpe == 0.75) {
            module->addT<SMulI32>(dstSgpr, 6, srcSgpr, mcomment);
            module->addT<SLShiftRightB32>(dstSgpr, 3, dstSgpr, mcomment);
        } else {
            int bpe_log2 = static_cast<int>(std::log2(bpe));
            std::string dst_str = to_string_flexible<DST>(dst);
            std::string src_str = to_string_flexible<SRC>(src);
            if ((bpe_log2 == 0) && (dst_str == src_str)) {
                module->addCommentAlign(comment + " (bpe is 1, do nothing)");
            } else {
                module->addT<SLShiftLeftB32>(dstSgpr, bpe_log2, srcSgpr, mcomment);
            }
        }
        return module;
    }

    template<typename DST, typename SRC, typename TMP>
    std::shared_ptr<Module>
        scalarMultiply64Bpe(DST dst,
                            SRC src,
                            float bpe,
                            TMP tmp,
                            const std::string&  comment     = "")
    {
        auto module = std::make_shared<Module>("scalarMultiply64Bpe");
        std::string mcomment = comment + " (multiple bpe)";
        auto dstSgpr = sgpr(dst, 2);
        auto srcSgpr = sgpr(src, 2);
        auto tmpSgpr = sgpr(tmp);
        if (bpe == 0.5) {
            module->addT<SLShiftRightB64>(dstSgpr, 1, srcSgpr, mcomment);
        } else if (bpe == 0.75) {
            auto dstSgpr0 = sgpr(dst);
            auto dstSgpr1 = getSgpr(dst,1);
            auto srcSgpr0 = sgpr(src);
            auto srcSgpr1 = getSgpr(src,1);
            module->addT<SMovB32>(tmpSgpr, srcSgpr1, mcomment);
            module->addT<SMulHIU32>(dstSgpr1, 6, srcSgpr0, mcomment);
            module->addT<SMulI32>(dstSgpr0, 6, srcSgpr0, mcomment);
            module->addT<SMulI32>(tmpSgpr, 6, tmpSgpr, mcomment);
            module->addT<SAddU32>(dstSgpr1, dstSgpr1, tmpSgpr, mcomment);
            module->addT<SLShiftRightB64>(dstSgpr, 3, dstSgpr, mcomment);
        } else {
            int bpe_log2 = static_cast<int>(std::log2(bpe));
            std::string dst_str = to_string_flexible<DST>(dst);
            std::string src_str = to_string_flexible<SRC>(src);
            if ((bpe_log2 == 0) && (dst_str == src_str)) {
                module->addCommentAlign(comment + " (bpe is 1, do nothing)");
            } else {
                module->addT<SLShiftLeftB64>(dstSgpr, bpe_log2, srcSgpr, mcomment);
            }
        }
        return module;
    }

    ///////////////////////////////////////
    // Prologue math, one function for every target. Where isStinkyTofuTarget() holds, the
    // short sequence comes from stinkytofu/codegen/ScalarMath.hpp; elsewhere it is the
    // sequence the kernel writers emit today. StinkyTofu checks the generation-time
    // conditions for every target; the aliasing rules below cover both sequences.
    ///////////////////////////////////////

    // True when the current kernel's ISA (rocIsa::setKernel) has a StinkyTofu pipeline.
    bool isStinkyTofuTarget();

    // q = ceil(n / divisor); UInt31: n <= 2^32 - divisor. tmpSgprRes: 1 SGPR, not q; when
    // divisor is not a power of two 2 SGPRs, neither q nor n. q must not be n. Clobbers SCC.
    std::shared_ptr<Module>
        scalarStaticCeilDivideUInt31(const std::shared_ptr<RegisterContainer>& qReg,
                                     const std::shared_ptr<RegisterContainer>& nReg,
                                     int                                       divisor,
                                     const ContinuousRegister&                 tmpSgprRes);

    // q = n / divisor and, with doRemainder, r = n % divisor; UInt32: exact for every n.
    // Old targets keep today's scalarStaticDivideAndRemainder (exact below its magic's limit,
    // divisor < 2^31). tmpSgprRes: 2 SGPRs, neither q nor n; with doRemainder q must not be n
    // and r must not be q. Clobbers SCC.
    std::shared_ptr<Module>
        scalarStaticDivideUInt32(const std::shared_ptr<RegisterContainer>& qReg,
                                 const std::shared_ptr<RegisterContainer>& rReg,
                                 const std::shared_ptr<RegisterContainer>& nReg,
                                 uint32_t                                  divisor,
                                 const ContinuousRegister&                 tmpSgprRes,
                                 bool                                      doRemainder);

    // q = ceil(n / divisor); UInt32 as scalarStaticDivideUInt32. Old targets keep today's
    // divide into q and r, then + (r > 0), nested as calculateWG has it: add with appendModule.
    // r and tmpSgprRes (2 SGPRs) must not hold q or n; q must not be n. Clobbers SCC, r and
    // tmpSgprRes.
    std::shared_ptr<Module>
        scalarStaticCeilDivideUInt32(const std::shared_ptr<RegisterContainer>& qReg,
                                     const std::shared_ptr<RegisterContainer>& nReg,
                                     uint32_t                                  divisor,
                                     const std::shared_ptr<RegisterContainer>& rReg,
                                     const ContinuousRegister&                 tmpSgprRes);

    // SCC = (wg + 1) * macroTile > size; UInt31: wg < nwg = ceil(size / macroTile) and
    // size <= 2^32 - macroTile. tmpSgprRes: 2 SGPRs, 4 when macroTile is not a power of
    // two; none of them may be wg, nwg or size. Clobbers SCC.
    std::shared_ptr<Module>
        scalarStaticIsEdgeTileUInt31(const ContinuousRegister&                 tmpSgprRes,
                                     const std::shared_ptr<RegisterContainer>& wgReg,
                                     const std::shared_ptr<RegisterContainer>& nwgReg,
                                     const std::shared_ptr<RegisterContainer>& sizeReg,
                                     int                                       macroTile);

    // As scalarStaticIsEdgeTileUInt31 with wg * macroTile already in wgTimesMtReg.
    std::shared_ptr<Module> scalarStaticIsEdgeTileFromOffsetUInt31(
        const ContinuousRegister&                 tmpSgprRes,
        const std::shared_ptr<RegisterContainer>& wgTimesMtReg,
        const std::shared_ptr<RegisterContainer>& wgReg,
        const std::shared_ptr<RegisterContainer>& nwgReg,
        const std::shared_ptr<RegisterContainer>& sizeReg,
        int                                       macroTile);

    // SCC = (wg + 1) * macroTile > size; UInt32: exact for every 32-bit size and wg <
    // ceil(size / macroTile). Old targets keep KernelWriterAssembly.checkIsEdge's test, exact
    // when nwg = ceil(size / macroTile): rem = size % macroTile ; wg >= nwg-1 ? rem : 0
    // (lastWgComment on that compare) ; remCompare, the caller's SCC = rem > 0 with rem in
    // tmpSgprRes.idx; macroTile < 2^31. tmpSgprRes: 2 SGPRs, 4 when macroTile is not a power
    // of two; none of them may be wg, nwg or size. Clobbers SCC.
    std::shared_ptr<Module>
        scalarStaticIsEdgeTileUInt32(const ContinuousRegister&                 tmpSgprRes,
                                     const std::shared_ptr<RegisterContainer>& wgReg,
                                     const std::shared_ptr<RegisterContainer>& nwgReg,
                                     const std::shared_ptr<RegisterContainer>& sizeReg,
                                     uint32_t                                  macroTile,
                                     const std::string&                        lastWgComment,
                                     const std::shared_ptr<Module>&            remCompare);

    // dst = q*g + min(g, r): first item of group g when q = N / G, r = N % G. Exact mod
    // 2^32. dst may be q, not r or g; tmp must not be q, r, g or dst. Clobbers SCC.
    std::shared_ptr<Module> scalarEvenSplitStart(const std::shared_ptr<RegisterContainer>& dstReg,
                                                 const std::shared_ptr<RegisterContainer>& qReg,
                                                 const std::shared_ptr<RegisterContainer>& rReg,
                                                 const std::shared_ptr<RegisterContainer>& gReg,
                                                 const std::shared_ptr<RegisterContainer>& tmpReg);

    // dst = q + (g < r): item count of group g. Exact mod 2^32. tmp must not be q, r or g.
    // comment: old targets' comment on tmp = q + 1. Clobbers SCC.
    std::shared_ptr<Module>
        scalarEvenSplitCount(const std::shared_ptr<RegisterContainer>& dstReg,
                             const std::shared_ptr<RegisterContainer>& qReg,
                             const std::shared_ptr<RegisterContainer>& rReg,
                             const std::shared_ptr<RegisterContainer>& gReg,
                             const std::shared_ptr<RegisterContainer>& tmpReg,
                             const std::string&                        comment = "tmp<-numIterMyWg+1");

    // dst = w*stride + ((w*stride) / padBlock)*padSize + constOffset, for w*stride < 2^32; no
    // padding when padBlock or padSize is 0. tmp must not be dst. A padBlock that is not a
    // power of two needs divideTmpSgprRes (2 SGPRs, neither dst nor tmp); old targets keep
    // today's magic divide there. comment: old targets' comment on w * stride. Clobbers SCC.
    std::shared_ptr<Module> scalarStaticPaddedOffset(
        const std::shared_ptr<RegisterContainer>& dstReg,
        const std::shared_ptr<RegisterContainer>& wReg,
        int                                       stride,
        int                                       padBlock,
        int                                       padSize,
        int                                       constOffset,
        const std::shared_ptr<RegisterContainer>& tmpReg,
        const std::string&                        comment,
        const std::optional<ContinuousRegister>&  divideTmpSgprRes = std::nullopt);

    // VGPR dst = (src / divisor) * multiplier, which `today` (the call site's own sequence)
    // computes on every target. Where StinkyTofu runs and multiplier == divisor, a power of
    // two, this is src & ~(divisor - 1), one v_and_b32; otherwise `today` is returned.
    std::shared_ptr<Module> vectorStaticAlignDown(const std::shared_ptr<RegisterContainer>& dstReg,
                                                  const std::shared_ptr<RegisterContainer>& srcReg,
                                                  int                            divisor,
                                                  int                            multiplier,
                                                  const std::shared_ptr<Module>& today);

    // dst = src >> 16, the high half of a packed pair. Old targets keep today's
    // s_and_b32 dst, src, 0xffff0000 (with comment) ; s_lshr_b32 dst, dst, 0x10. dst may be
    // src. Clobbers SCC.
    std::shared_ptr<Module> scalarHigh16(const std::shared_ptr<RegisterContainer>& dstReg,
                                         const std::shared_ptr<RegisterContainer>& srcReg,
                                         const std::string&                        comment = "");

    // dst = n % divisor, divisor a power of two; UInt32: exact for every n. Old targets keep
    // today's n - ((n >> k) << k), the comment on the subtract. dst must not be n. Clobbers
    // SCC.
    std::shared_ptr<Module>
        scalarStaticRemainderUInt32(const std::shared_ptr<RegisterContainer>& dstReg,
                                    const std::shared_ptr<RegisterContainer>& nReg,
                                    uint32_t                                  divisor,
                                    const std::string&                        comment = "");

    // dst = n / groups + (g < n % groups): items of group g when n items are dealt round
    // robin over `groups` groups, a power of two. Exact for every n and g. Old targets keep
    // the per-queue count of DynamicWorkQueue's fetch, the comment on the remainder. dst
    // must not be n or g; tmp must not be dst, n or g. Clobbers SCC and tmp.
    std::shared_ptr<Module>
        scalarStaticEvenSplitCount(const std::shared_ptr<RegisterContainer>& dstReg,
                                   const std::shared_ptr<RegisterContainer>& nReg,
                                   const std::shared_ptr<RegisterContainer>& gReg,
                                   uint32_t                                  groups,
                                   const std::shared_ptr<RegisterContainer>& tmpReg,
                                   const std::string&                        comment = "");

    // Queue select of a dynamic work-queue fetch over `queues` round-robin queues, a power of
    // two; workgroup rank fetches from queue q = rank % queues. The caller's `select` sets
    // address = base + q * stride and bound = the wrap bound of q's counter (its items + its
    // workgroups - 1), the atomic fetches a count c from the returned address into bound, and
    // the caller's `item` makes bound the item c * queues + q. Returns (select, address, item).
    // Where StinkyTofu runs with one queue, q is 0 for every rank: returns StinkyTofu's
    // bound = total + grid - 1, base and an empty item; q, address and the counts are not set.
    std::tuple<std::shared_ptr<Module>, std::shared_ptr<RegisterContainer>, std::shared_ptr<Module>>
        scalarStaticQueueSelect(const std::shared_ptr<Module>&            select,
                                const std::shared_ptr<RegisterContainer>& addressReg,
                                const std::shared_ptr<Module>&            item,
                                const std::shared_ptr<RegisterContainer>& baseReg,
                                const std::shared_ptr<RegisterContainer>& boundReg,
                                const std::shared_ptr<RegisterContainer>& totalReg,
                                const std::shared_ptr<RegisterContainer>& gridReg,
                                uint32_t                                  queues);
} // namespace rocisa
