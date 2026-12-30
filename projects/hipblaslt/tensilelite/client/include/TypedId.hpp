/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#pragma once
#include <Tensile/DataTypes.hpp>
#include <Tensile/Utils.hpp>

namespace TensileLite
{
    constexpr uint64_t GemmTypeId(rocisa::DataType aType,
                                  rocisa::DataType bType,
                                  rocisa::DataType cType,
                                  rocisa::DataType dType,
                                  rocisa::DataType alphaType,
                                  rocisa::DataType betaType,
                                  rocisa::DataType computeInputTypeA,
                                  rocisa::DataType computeInputTypeB)
    {
        static_assert(BitFieldGenerator::ElementWidth((uint32_t)rocisa::DataType::Count) * 8
                          <= BitFieldGenerator::maxBitFieldWidth,
                      "Max bitfield width exceeded");

        return BitFieldGenerator::GenerateBitField(
            BitFieldGenerator::ElementWidth((uint32_t)rocisa::DataType::Count),
            (uint32_t)aType,
            (uint32_t)bType,
            (uint32_t)cType,
            (uint32_t)dType,
            (uint32_t)alphaType,
            (uint32_t)betaType,
            (uint32_t)computeInputTypeA,
            (uint32_t)computeInputTypeB);
    }

    template <typename A             = float,
              typename B             = A,
              typename C             = A,
              typename D             = C,
              typename Alpha         = D,
              typename Beta          = D,
              typename ComputeInputA = A,
              typename ComputeInputB = ComputeInputA>
    struct TypedGemm
    {
        using AType             = A;
        using BType             = B;
        using CType             = C;
        using DType             = D;
        using AlphaType         = Alpha;
        using BetaType          = Beta;
        using ComputeInputTypeA = ComputeInputA;
        using ComputeInputTypeB = ComputeInputB;

        constexpr static uint64_t TypeId()
        {
            return GemmTypeId(TypeInfo<A>::Enum,
                              TypeInfo<B>::Enum,
                              TypeInfo<C>::Enum,
                              TypeInfo<D>::Enum,
                              TypeInfo<Alpha>::Enum,
                              TypeInfo<Beta>::Enum,
                              TypeInfo<ComputeInputA>::Enum,
                              TypeInfo<ComputeInputB>::Enum);
        }
    };

    // Commonly used type groupings
    // Naming: _[Ti_To_Tc]_:
    // S=float, D=double, C=complex<float>, Z=complex<double>,
    // H=Half, B=BF16, I8x4=Int8x4, I32=int32_t
    using TypedGemm_S_S_S = TypedGemm<float>;
    using TypedGemm_D_D_D = TypedGemm<double>;
    using TypedGemm_C_C_C = TypedGemm<std::complex<float>>;
    using TypedGemm_Z_Z_Z = TypedGemm<std::complex<double>>;
    using TypedGemm_CH_CH_C = TypedGemm<ComplexHalf, ComplexHalf, ComplexHalf,
                                               ComplexHalf, std::complex<float>,
                                               std::complex<float>, ComplexHalf, ComplexHalf>;
    using TypedGemm_CH_C_C = TypedGemm<ComplexHalf, ComplexHalf, std::complex<float>,
                                          std::complex<float>, std::complex<float>,
                                          std::complex<float>, ComplexHalf, ComplexHalf>;
    using TypedGemm_CBF_CBF_C = TypedGemm<ComplexBFloat16, ComplexBFloat16,
                                               ComplexBFloat16, ComplexBFloat16,
                                               std::complex<float>, std::complex<float>,
                                               ComplexBFloat16, ComplexBFloat16>;
    using TypedGemm_CBF_C_C = TypedGemm<ComplexBFloat16, ComplexBFloat16,
                                          std::complex<float>, std::complex<float>,
                                          std::complex<float>, std::complex<float>,
                                          ComplexBFloat16, ComplexBFloat16>;
    using TypedGemm_H_H_H = TypedGemm<Half>;
    using TypedGemm_H_H_S = TypedGemm<Half, Half, Half, Half, float, float>;
    using TypedGemm_H_S_S = TypedGemm<Half, Half, float, float>;
    // Mix precision
    using TypedGemm_HS_H_H_S = TypedGemm<Half, float, Half, Half, float, float, Half>;
    using TypedGemm_SH_H_H_S = TypedGemm<float, Half, Half, Half, float, float, Half>;
    using TypedGemm_I8x4_I32_I32 = TypedGemm<Int8x4, Int8x4, int32_t, int32_t>;
    using TypedGemm_I8_I8_I32    = TypedGemm<int8_t, int8_t, int8_t, int8_t, int32_t, int32_t>;
    using TypedGemm_I8_I32_I32   = TypedGemm<int8_t, int8_t, int32_t, int32_t>;
    using TypedGemm_I8_I32_S     = TypedGemm<int8_t, int8_t, int32_t, int32_t, float, float>;
    using TypedGemm_I8_I8_S      = TypedGemm<int8_t, int8_t, int8_t, int8_t, float, float>;
    using TypedGemm_I8_H_S       = TypedGemm<int8_t, int8_t, Half, Half, float, float>;
    using TypedGemm_I32_I32_I32  = TypedGemm<int32_t>;
    using TypedGemm_B_B_S   = TypedGemm<BFloat16, BFloat16, BFloat16, BFloat16, float, float>;
    using TypedGemm_B_S_S   = TypedGemm<BFloat16, BFloat16, float, float>;
    using TypedGemm_H_B_H_S = TypedGemm<Half, Half, Half, Half, float, float, BFloat16>;
    using TypedGemm_I8_B_S  = TypedGemm<int8_t, int8_t, BFloat16, BFloat16, float, float>;
    using TypedGemm_S_B_S   = TypedGemm<float, float, float, float, float, float, BFloat16>;
    using TypedGemm_F8_F8_S = TypedGemm<Float8, Float8, Float8, Float8, float, float>;
    using TypedGemm_F8_B8_S = TypedGemm<Float8, Float8, BFloat8, BFloat8, float, float>;
    using TypedGemm_F8_H_S  = TypedGemm<Float8, Float8, Half, Half, float, float>;
    using TypedGemm_F8_B_S  = TypedGemm<Float8, Float8, BFloat16, BFloat16, float, float>;
    using TypedGemm_F8_S_S  = TypedGemm<Float8, Float8, float, float>;
    using TypedGemm_B8_F8_S = TypedGemm<BFloat8, BFloat8, Float8, Float8, float, float>;
    using TypedGemm_B8_B8_S = TypedGemm<BFloat8, BFloat8, BFloat8, BFloat8, float, float>;
    using TypedGemm_B8_S_S  = TypedGemm<BFloat8, BFloat8, float, float>;
    using TypedGemm_B8_H_S  = TypedGemm<BFloat8, BFloat8, Half, Half, float, float>;
    using TypedGemm_B8_B_S  = TypedGemm<BFloat8, BFloat8, BFloat16, BFloat16, float, float>;
    // hybrid
    using TypedGemm_F8B8_F8_S
        = TypedGemm<Float8, BFloat8, Float8, Float8, float, float, Float8, BFloat8>;
    using TypedGemm_F8B8_H_S
        = TypedGemm<Float8, BFloat8, Half, Half, float, float, Float8, BFloat8>;
    using TypedGemm_F8B8_B_S
        = TypedGemm<Float8, BFloat8, BFloat16, BFloat16, float, float, Float8, BFloat8>;
    using TypedGemm_F8B8_S_S
        = TypedGemm<Float8, BFloat8, float, float, float, float, Float8, BFloat8>;
    using TypedGemm_B8F8_F8_S
        = TypedGemm<BFloat8, Float8, Float8, Float8, float, float, BFloat8, Float8>;
    using TypedGemm_B8F8_H_S
        = TypedGemm<BFloat8, Float8, Half, Half, float, float, BFloat8, Float8>;
    using TypedGemm_B8F8_B_S
        = TypedGemm<BFloat8, Float8, BFloat16, BFloat16, float, float, BFloat8, Float8>;
    using TypedGemm_B8F8_S_S
        = TypedGemm<BFloat8, Float8, float, float, float, float, BFloat8, Float8>;
    using TypedGemm_F8B8_B8_S
        = TypedGemm<Float8, BFloat8, BFloat8, BFloat8, float, float, Float8, BFloat8>;
    using TypedGemm_B8F8_B8_S
        = TypedGemm<BFloat8, Float8, BFloat8, BFloat8, float, float, BFloat8, Float8>;
    using TypedGemm_H_F8B8_H_S = TypedGemm<Half, Half, Half, Half, float, float, Float8, BFloat8>;
    using TypedGemm_H_B8F8_H_S = TypedGemm<Half, Half, Half, Half, float, float, BFloat8, Float8>;

    // NANOO F8
    using TypedGemm_F8N_F8N_S
        = TypedGemm<Float8_fnuz, Float8_fnuz, Float8_fnuz, Float8_fnuz, float, float>;
    using TypedGemm_F8N_B8N_S
        = TypedGemm<Float8_fnuz, Float8_fnuz, BFloat8_fnuz, BFloat8_fnuz, float, float>;
    using TypedGemm_F8N_H_S = TypedGemm<Float8_fnuz, Float8_fnuz, Half, Half, float, float>;
    using TypedGemm_F8N_B_S = TypedGemm<Float8_fnuz, Float8_fnuz, BFloat16, BFloat16, float, float>;
    using TypedGemm_F8N_S_S = TypedGemm<Float8_fnuz, Float8_fnuz, float, float>;
    using TypedGemm_B8N_F8N_S
        = TypedGemm<BFloat8_fnuz, BFloat8_fnuz, Float8_fnuz, Float8_fnuz, float, float>;
    using TypedGemm_B8N_B8N_S
        = TypedGemm<BFloat8_fnuz, BFloat8_fnuz, BFloat8_fnuz, BFloat8_fnuz, float, float>;
    using TypedGemm_B8N_S_S = TypedGemm<BFloat8_fnuz, BFloat8_fnuz, float, float>;
    using TypedGemm_B8N_H_S = TypedGemm<BFloat8_fnuz, BFloat8_fnuz, Half, Half, float, float>;
    using TypedGemm_B8N_B_S
        = TypedGemm<BFloat8_fnuz, BFloat8_fnuz, BFloat16, BFloat16, float, float>;
    // hybrid
    using TypedGemm_F8B8N_F8N_S = TypedGemm<Float8_fnuz,
                                            BFloat8_fnuz,
                                            Float8_fnuz,
                                            Float8_fnuz,
                                            float,
                                            float,
                                            Float8_fnuz,
                                            BFloat8_fnuz>;
    using TypedGemm_F8B8N_H_S
        = TypedGemm<Float8_fnuz, BFloat8_fnuz, Half, Half, float, float, Float8_fnuz, BFloat8_fnuz>;
    using TypedGemm_F8B8N_B_S   = TypedGemm<Float8_fnuz,
                                            BFloat8_fnuz,
                                            BFloat16,
                                            BFloat16,
                                            float,
                                            float,
                                            Float8_fnuz,
                                            BFloat8_fnuz>;
    using TypedGemm_F8B8N_S_S   = TypedGemm<Float8_fnuz,
                                            BFloat8_fnuz,
                                            float,
                                            float,
                                            float,
                                            float,
                                            Float8_fnuz,
                                            BFloat8_fnuz>;
    using TypedGemm_B8F8N_F8N_S = TypedGemm<BFloat8_fnuz,
                                            Float8_fnuz,
                                            Float8_fnuz,
                                            Float8_fnuz,
                                            float,
                                            float,
                                            BFloat8_fnuz,
                                            Float8_fnuz>;
    using TypedGemm_B8F8N_H_S
        = TypedGemm<BFloat8_fnuz, Float8_fnuz, Half, Half, float, float, BFloat8_fnuz, Float8_fnuz>;
    using TypedGemm_B8F8N_B_S   = TypedGemm<BFloat8_fnuz,
                                            Float8_fnuz,
                                            BFloat16,
                                            BFloat16,
                                            float,
                                            float,
                                            BFloat8_fnuz,
                                            Float8_fnuz>;
    using TypedGemm_B8F8N_S_S   = TypedGemm<BFloat8_fnuz,
                                            Float8_fnuz,
                                            float,
                                            float,
                                            float,
                                            float,
                                            BFloat8_fnuz,
                                            Float8_fnuz>;
    using TypedGemm_F8B8N_B8N_S = TypedGemm<Float8_fnuz,
                                            BFloat8_fnuz,
                                            BFloat8_fnuz,
                                            BFloat8_fnuz,
                                            float,
                                            float,
                                            Float8_fnuz,
                                            BFloat8_fnuz>;
    using TypedGemm_B8F8N_B8N_S = TypedGemm<BFloat8_fnuz,
                                            Float8_fnuz,
                                            BFloat8_fnuz,
                                            BFloat8_fnuz,
                                            float,
                                            float,
                                            BFloat8_fnuz,
                                            Float8_fnuz>;
    using TypedGemm_H_F8B8N_H_S
        = TypedGemm<Half, Half, Half, Half, float, float, Float8_fnuz, BFloat8_fnuz>;
    using TypedGemm_H_B8F8N_H_S
        = TypedGemm<Half, Half, Half, Half, float, float, BFloat8_fnuz, Float8_fnuz>;

    // Mix precision: OCPFP8
    using TypedGemm_H_F8_H_S      = TypedGemm<Half, Half, Half, Half, float, float, Float8>;
    using TypedGemm_H_B8_H_S      = TypedGemm<Half, Half, Half, Half, float, float, BFloat8>;
    using TypedGemm_HF8_H_S_S     = TypedGemm<Half, Float8, float, float, float, float, Half>;
    using TypedGemm_F8H_H_S_S     = TypedGemm<Float8, Half, float, float, float, float, Half>;
    using TypedGemm_HF8_H_H_S     = TypedGemm<Half, Float8, Half, Half, float, float, Half>;
    using TypedGemm_F8H_H_H_S     = TypedGemm<Float8, Half, Half, Half, float, float, Half>;
    using TypedGemm_HF8_H_FP8_S   = TypedGemm<Half, Float8, Float8, Float8, float, float, Half>;
    using TypedGemm_F8H_H_FP8_S   = TypedGemm<Float8, Half, Float8, Float8, float, float, Half>;
    using TypedGemm_HF8_FP8_S_S   = TypedGemm<Half, Float8, float, float, float, float, Float8>;
    using TypedGemm_F8H_FP8_S_S   = TypedGemm<Float8, Half, float, float, float, float, Float8>;
    using TypedGemm_HF8_FP8_H_S   = TypedGemm<Half, Float8, Half, Half, float, float, Float8>;
    using TypedGemm_F8H_FP8_H_S   = TypedGemm<Float8, Half, Half, Half, float, float, Float8>;
    using TypedGemm_HF8_FP8_FP8_S = TypedGemm<Half, Float8, Float8, Float8, float, float, Float8>;
    using TypedGemm_F8H_FP8_FP8_S = TypedGemm<Float8, Half, Float8, Float8, float, float, Float8>;

    // Mix precision: NANOO
    using TypedGemm_H_F8N_H_S  = TypedGemm<Half, Half, Half, Half, float, float, Float8_fnuz>;
    using TypedGemm_H_B8N_H_S  = TypedGemm<Half, Half, Half, Half, float, float, BFloat8_fnuz>;
    using TypedGemm_HF8N_H_S_S = TypedGemm<Half, Float8_fnuz, float, float, float, float, Half>;
    using TypedGemm_F8NH_H_S_S = TypedGemm<Float8_fnuz, Half, float, float, float, float, Half>;
    using TypedGemm_HF8N_H_H_S = TypedGemm<Half, Float8_fnuz, Half, Half, float, float, Half>;
    using TypedGemm_F8NH_H_H_S = TypedGemm<Float8_fnuz, Half, Half, Half, float, float, Half>;
    using TypedGemm_HF8N_H_FP8_S
        = TypedGemm<Half, Float8_fnuz, Float8_fnuz, Float8_fnuz, float, float, Half>;
    using TypedGemm_F8NH_H_FP8_S
        = TypedGemm<Float8_fnuz, Half, Float8_fnuz, Float8_fnuz, float, float, Half>;
    using TypedGemm_HF8N_FP8_S_S
        = TypedGemm<Half, Float8_fnuz, float, float, float, float, Float8_fnuz>;
    using TypedGemm_F8NH_FP8_S_S
        = TypedGemm<Float8_fnuz, Half, float, float, float, float, Float8_fnuz>;
    using TypedGemm_HF8N_FP8_H_S
        = TypedGemm<Half, Float8_fnuz, Half, Half, float, float, Float8_fnuz>;
    using TypedGemm_F8NH_FP8_H_S
        = TypedGemm<Float8_fnuz, Half, Half, Half, float, float, Float8_fnuz>;
    using TypedGemm_HF8N_FP8_FP8_S
        = TypedGemm<Half, Float8_fnuz, Float8_fnuz, Float8_fnuz, float, float, Float8_fnuz>;
    using TypedGemm_F8NH_FP8_FP8_S
        = TypedGemm<Float8_fnuz, Half, Float8_fnuz, Float8_fnuz, float, float, Float8_fnuz>;

    // Half-to-Float8 narrowing: remaining wide outputs and B8 mixed storage.
    using TypedGemm_H_F8_S_S    = TypedGemm<Half, Half, float, float, float, float, Float8>;
    using TypedGemm_H_F8_B_S    = TypedGemm<Half, Half, BFloat16, BFloat16, float, float, Float8>;
    using TypedGemm_HF8_FP8_B_S = TypedGemm<Half, Float8, BFloat16, BFloat16, float, float, Float8>;
    using TypedGemm_F8H_FP8_B_S = TypedGemm<Float8, Half, BFloat16, BFloat16, float, float, Float8>;
    using TypedGemm_H_B8_S_S    = TypedGemm<Half, Half, float, float, float, float, BFloat8>;
    using TypedGemm_H_B8_B_S    = TypedGemm<Half, Half, BFloat16, BFloat16, float, float, BFloat8>;
    using TypedGemm_HB8_FP8_H_S = TypedGemm<Half, BFloat8, Half, Half, float, float, BFloat8>;
    using TypedGemm_B8H_FP8_H_S = TypedGemm<BFloat8, Half, Half, Half, float, float, BFloat8>;
    using TypedGemm_HB8_FP8_S_S = TypedGemm<Half, BFloat8, float, float, float, float, BFloat8>;
    using TypedGemm_B8H_FP8_S_S = TypedGemm<BFloat8, Half, float, float, float, float, BFloat8>;
    using TypedGemm_HB8_FP8_B_S
        = TypedGemm<Half, BFloat8, BFloat16, BFloat16, float, float, BFloat8>;
    using TypedGemm_B8H_FP8_B_S
        = TypedGemm<BFloat8, Half, BFloat16, BFloat16, float, float, BFloat8>;
    using TypedGemm_H_F8N_S_S = TypedGemm<Half, Half, float, float, float, float, Float8_fnuz>;
    using TypedGemm_H_F8N_B_S
        = TypedGemm<Half, Half, BFloat16, BFloat16, float, float, Float8_fnuz>;
    using TypedGemm_HF8N_FP8_B_S
        = TypedGemm<Half, Float8_fnuz, BFloat16, BFloat16, float, float, Float8_fnuz>;
    using TypedGemm_F8NH_FP8_B_S
        = TypedGemm<Float8_fnuz, Half, BFloat16, BFloat16, float, float, Float8_fnuz>;
    using TypedGemm_H_B8N_S_S = TypedGemm<Half, Half, float, float, float, float, BFloat8_fnuz>;
    using TypedGemm_H_B8N_B_S
        = TypedGemm<Half, Half, BFloat16, BFloat16, float, float, BFloat8_fnuz>;
    using TypedGemm_HB8N_FP8_H_S
        = TypedGemm<Half, BFloat8_fnuz, Half, Half, float, float, BFloat8_fnuz>;
    using TypedGemm_B8NH_FP8_H_S
        = TypedGemm<BFloat8_fnuz, Half, Half, Half, float, float, BFloat8_fnuz>;
    using TypedGemm_HB8N_FP8_S_S
        = TypedGemm<Half, BFloat8_fnuz, float, float, float, float, BFloat8_fnuz>;
    using TypedGemm_B8NH_FP8_S_S
        = TypedGemm<BFloat8_fnuz, Half, float, float, float, float, BFloat8_fnuz>;
    using TypedGemm_HB8N_FP8_B_S
        = TypedGemm<Half, BFloat8_fnuz, BFloat16, BFloat16, float, float, BFloat8_fnuz>;
    using TypedGemm_B8NH_FP8_B_S
        = TypedGemm<BFloat8_fnuz, Half, BFloat16, BFloat16, float, float, BFloat8_fnuz>;

    // Mixed Float8/BFloat8 compute inputs with at least one Half storage operand.
    using TypedGemm_H_F8B8_S_S = TypedGemm<Half, Half, float, float, float, float, Float8, BFloat8>;
    using TypedGemm_H_F8B8_B_S
        = TypedGemm<Half, Half, BFloat16, BFloat16, float, float, Float8, BFloat8>;
    using TypedGemm_HB8_F8B8_H_S
        = TypedGemm<Half, BFloat8, Half, Half, float, float, Float8, BFloat8>;
    using TypedGemm_F8H_F8B8_H_S
        = TypedGemm<Float8, Half, Half, Half, float, float, Float8, BFloat8>;
    using TypedGemm_HB8_F8B8_S_S
        = TypedGemm<Half, BFloat8, float, float, float, float, Float8, BFloat8>;
    using TypedGemm_F8H_F8B8_S_S
        = TypedGemm<Float8, Half, float, float, float, float, Float8, BFloat8>;
    using TypedGemm_HB8_F8B8_B_S
        = TypedGemm<Half, BFloat8, BFloat16, BFloat16, float, float, Float8, BFloat8>;
    using TypedGemm_F8H_F8B8_B_S
        = TypedGemm<Float8, Half, BFloat16, BFloat16, float, float, Float8, BFloat8>;
    using TypedGemm_H_B8F8_S_S = TypedGemm<Half, Half, float, float, float, float, BFloat8, Float8>;
    using TypedGemm_H_B8F8_B_S
        = TypedGemm<Half, Half, BFloat16, BFloat16, float, float, BFloat8, Float8>;
    using TypedGemm_HF8_B8F8_H_S
        = TypedGemm<Half, Float8, Half, Half, float, float, BFloat8, Float8>;
    using TypedGemm_B8H_B8F8_H_S
        = TypedGemm<BFloat8, Half, Half, Half, float, float, BFloat8, Float8>;
    using TypedGemm_HF8_B8F8_S_S
        = TypedGemm<Half, Float8, float, float, float, float, BFloat8, Float8>;
    using TypedGemm_B8H_B8F8_S_S
        = TypedGemm<BFloat8, Half, float, float, float, float, BFloat8, Float8>;
    using TypedGemm_HF8_B8F8_B_S
        = TypedGemm<Half, Float8, BFloat16, BFloat16, float, float, BFloat8, Float8>;
    using TypedGemm_B8H_B8F8_B_S
        = TypedGemm<BFloat8, Half, BFloat16, BFloat16, float, float, BFloat8, Float8>;
    using TypedGemm_H_F8B8N_S_S
        = TypedGemm<Half, Half, float, float, float, float, Float8_fnuz, BFloat8_fnuz>;
    using TypedGemm_H_F8B8N_B_S
        = TypedGemm<Half, Half, BFloat16, BFloat16, float, float, Float8_fnuz, BFloat8_fnuz>;
    using TypedGemm_HB8N_F8B8N_H_S
        = TypedGemm<Half, BFloat8_fnuz, Half, Half, float, float, Float8_fnuz, BFloat8_fnuz>;
    using TypedGemm_F8NH_F8B8N_H_S
        = TypedGemm<Float8_fnuz, Half, Half, Half, float, float, Float8_fnuz, BFloat8_fnuz>;
    using TypedGemm_HB8N_F8B8N_S_S
        = TypedGemm<Half, BFloat8_fnuz, float, float, float, float, Float8_fnuz, BFloat8_fnuz>;
    using TypedGemm_F8NH_F8B8N_S_S
        = TypedGemm<Float8_fnuz, Half, float, float, float, float, Float8_fnuz, BFloat8_fnuz>;
    using TypedGemm_HB8N_F8B8N_B_S = TypedGemm<Half,
                                               BFloat8_fnuz,
                                               BFloat16,
                                               BFloat16,
                                               float,
                                               float,
                                               Float8_fnuz,
                                               BFloat8_fnuz>;
    using TypedGemm_F8NH_F8B8N_B_S
        = TypedGemm<Float8_fnuz, Half, BFloat16, BFloat16, float, float, Float8_fnuz, BFloat8_fnuz>;
    using TypedGemm_H_B8F8N_S_S
        = TypedGemm<Half, Half, float, float, float, float, BFloat8_fnuz, Float8_fnuz>;
    using TypedGemm_H_B8F8N_B_S
        = TypedGemm<Half, Half, BFloat16, BFloat16, float, float, BFloat8_fnuz, Float8_fnuz>;
    using TypedGemm_HF8N_B8F8N_H_S
        = TypedGemm<Half, Float8_fnuz, Half, Half, float, float, BFloat8_fnuz, Float8_fnuz>;
    using TypedGemm_B8NH_B8F8N_H_S
        = TypedGemm<BFloat8_fnuz, Half, Half, Half, float, float, BFloat8_fnuz, Float8_fnuz>;
    using TypedGemm_HF8N_B8F8N_S_S
        = TypedGemm<Half, Float8_fnuz, float, float, float, float, BFloat8_fnuz, Float8_fnuz>;
    using TypedGemm_B8NH_B8F8N_S_S
        = TypedGemm<BFloat8_fnuz, Half, float, float, float, float, BFloat8_fnuz, Float8_fnuz>;
    using TypedGemm_HF8N_B8F8N_B_S
        = TypedGemm<Half, Float8_fnuz, BFloat16, BFloat16, float, float, BFloat8_fnuz, Float8_fnuz>;
    using TypedGemm_B8NH_B8F8N_B_S = TypedGemm<BFloat8_fnuz,
                                               Half,
                                               BFloat16,
                                               BFloat16,
                                               float,
                                               float,
                                               BFloat8_fnuz,
                                               Float8_fnuz>;

#ifndef _WIN32
    using TypedGemm_F6_S_S = TypedGemm<Float6x32, Float6x32, float, float>;
    using TypedGemm_BF6_S_S = TypedGemm<BFloat6x32, BFloat6x32, float, float>;
    using TypedGemm_F6B6_S_S = TypedGemm<Float6x32, BFloat6x32, float, float, float, float, Float6x32, BFloat6x32>;
    using TypedGemm_B6F6_S_S = TypedGemm<BFloat6x32, Float6x32, float, float, float, float, BFloat6x32, Float6x32>;
    using TypedGemm_F4_S_S = TypedGemm<Float4x2, Float4x2, float, float>;
    // F4 data, Half dest/C, Float alpha/beta
    using TypedGemm_F4_H_S = TypedGemm<Float4x2, Float4x2, Half, Half, float, float, Float4x2, Float4x2>;
    // F4 data, BFloat16 dest/C, Float alpha/beta
    using TypedGemm_F4_B_S = TypedGemm<Float4x2, Float4x2, BFloat16, BFloat16, float, float>;
    using TypedGemm_F4F6_S_S = TypedGemm<Float4x2, Float6x32, float, float, float, float, Float4x2, Float6x32>;
    using TypedGemm_F6F4_S_S = TypedGemm<Float6x32, Float4x2, float, float, float, float, Float6x32, Float4x2>;
    using TypedGemm_F4F6_B_S = TypedGemm<Float4x2, Float6x32, BFloat16, BFloat16, float, float, Float4x2, Float6x32>;
    using TypedGemm_F6F4_B_S = TypedGemm<Float6x32, Float4x2, BFloat16, BFloat16, float, float, Float6x32, Float4x2>;
    using TypedGemm_F4B6_S_S = TypedGemm<Float4x2, BFloat6x32, float, float, float, float, Float4x2, BFloat6x32>;
    using TypedGemm_B6F4_S_S = TypedGemm<BFloat6x32, Float4x2, float, float, float, float, BFloat6x32, Float4x2>;
    using TypedGemm_F4B6_B_S = TypedGemm<Float4x2, BFloat6x32, BFloat16, BFloat16, float, float, Float4x2, BFloat6x32>;
    using TypedGemm_B6F4_B_S = TypedGemm<BFloat6x32, Float4x2, BFloat16, BFloat16, float, float, BFloat6x32, Float4x2>;
    // F4 data (both A and B), F8 dest/C, Float alpha/beta
    using TypedGemm_F4_F8_S = TypedGemm<Float4x2, Float4x2, Float8, Float8, float, float, Float4x2, Float4x2>;
    // DestDataType: S
    using TypedGemm_F8F4_S_S = TypedGemm<Float8, Float4x2, float, float, float, float, Float8, Float4x2>;
    using TypedGemm_F4F8_S_S = TypedGemm<Float4x2, Float8, float, float, float, float, Float4x2, Float8>;
    using TypedGemm_B8F4_S_S = TypedGemm<BFloat8, Float4x2, float, float, float, float, BFloat8, Float4x2>;
    using TypedGemm_F4B8_S_S = TypedGemm<Float4x2, BFloat8, float, float, float, float, Float4x2, BFloat8>;
    // DestDataType: F8
    using TypedGemm_F8F4_F8_S = TypedGemm<Float8, Float4x2, Float8, Float8, float, float, Float8, Float4x2>;
    using TypedGemm_F4F8_F8_S = TypedGemm<Float4x2, Float8, Float8, Float8, float, float, Float4x2, Float8>;
    using TypedGemm_B8F4_F8_S = TypedGemm<BFloat8, Float4x2, Float8, Float8, float, float, BFloat8, Float4x2>;
    using TypedGemm_F4B8_F8_S = TypedGemm<Float4x2, BFloat8, Float8, Float8, float, float, Float4x2, BFloat8>;
    // DestDataType: B8
    using TypedGemm_F8F4_B8_S = TypedGemm<Float8, Float4x2, BFloat8, BFloat8, float, float, Float8, Float4x2>;
    using TypedGemm_F4F8_B8_S = TypedGemm<Float4x2, Float8, BFloat8, BFloat8, float, float, Float4x2, Float8>;
    using TypedGemm_B8F4_B8_S = TypedGemm<BFloat8, Float4x2, BFloat8, BFloat8, float, float, BFloat8, Float4x2>;
    using TypedGemm_F4B8_B8_S = TypedGemm<Float4x2, BFloat8, BFloat8, BFloat8, float, float, Float4x2, BFloat8>;
    // DestDataType: H
    using TypedGemm_F8F4_H_S = TypedGemm<Float8, Float4x2, Half, Half, float, float, Float8, Float4x2>;
    using TypedGemm_F4F8_H_S = TypedGemm<Float4x2, Float8, Half, Half, float, float, Float4x2, Float8>;
    using TypedGemm_B8F4_H_S = TypedGemm<BFloat8, Float4x2, Half, Half, float, float, BFloat8, Float4x2>;
    using TypedGemm_F4B8_H_S = TypedGemm<Float4x2, BFloat8, Half, Half, float, float, Float4x2, BFloat8>;
    // DestDataType: B
    using TypedGemm_F8F4_B_S = TypedGemm<Float8, Float4x2, BFloat16, BFloat16, float, float, Float8, Float4x2>;
    using TypedGemm_F4F8_B_S = TypedGemm<Float4x2, Float8, BFloat16, BFloat16, float, float, Float4x2, Float8>;
    using TypedGemm_B8F4_B_S = TypedGemm<BFloat8, Float4x2, BFloat16, BFloat16, float, float, BFloat8, Float4x2>;
    using TypedGemm_F4B8_B_S = TypedGemm<Float4x2, BFloat8, BFloat16, BFloat16, float, float, Float4x2, BFloat8>;
    using TypedGemm_F8F6_S_S = TypedGemm<Float8, Float6x32, float, float, float, float, Float8, Float6x32>;
    using TypedGemm_F6F8_S_S = TypedGemm<Float6x32, Float8, float, float, float, float, Float6x32, Float8>;
    using TypedGemm_B8F6_S_S = TypedGemm<BFloat8, Float6x32, float, float, float, float, BFloat8, Float6x32>;
    using TypedGemm_F6B8_S_S = TypedGemm<Float6x32, BFloat8, float, float, float, float, Float6x32, BFloat8>;
    using TypedGemm_F8B6_S_S = TypedGemm<Float8, BFloat6x32, float, float, float, float, Float8, BFloat6x32>;
    using TypedGemm_B6F8_S_S = TypedGemm<BFloat6x32, Float8, float, float, float, float, BFloat6x32, Float8>;
    using TypedGemm_B8B6_S_S = TypedGemm<BFloat8, BFloat6x32, float, float, float, float, BFloat8, BFloat6x32>;
    using TypedGemm_B6B8_S_S = TypedGemm<BFloat6x32, BFloat8, float, float, float, float, BFloat6x32, BFloat8>;
    // Half/BFloat16 dest for 6-bit and 6-bit/other mixed gemms (RR custom kernels)
    using TypedGemm_F6_H_S = TypedGemm<Float6x32, Float6x32, Half, Half, float, float, Float6x32, Float6x32>;
    using TypedGemm_F6_B_S = TypedGemm<Float6x32, Float6x32, BFloat16, BFloat16, float, float, Float6x32, Float6x32>;
    using TypedGemm_BF6_H_S = TypedGemm<BFloat6x32, BFloat6x32, Half, Half, float, float, BFloat6x32, BFloat6x32>;
    using TypedGemm_BF6_B_S = TypedGemm<BFloat6x32, BFloat6x32, BFloat16, BFloat16, float, float, BFloat6x32, BFloat6x32>;
    using TypedGemm_F6B6_H_S = TypedGemm<Float6x32, BFloat6x32, Half, Half, float, float, Float6x32, BFloat6x32>;
    using TypedGemm_F6B6_B_S = TypedGemm<Float6x32, BFloat6x32, BFloat16, BFloat16, float, float, Float6x32, BFloat6x32>;
    using TypedGemm_B6F6_H_S = TypedGemm<BFloat6x32, Float6x32, Half, Half, float, float, BFloat6x32, Float6x32>;
    using TypedGemm_B6F6_B_S = TypedGemm<BFloat6x32, Float6x32, BFloat16, BFloat16, float, float, BFloat6x32, Float6x32>;
    using TypedGemm_F6F4_H_S = TypedGemm<Float6x32, Float4x2, Half, Half, float, float, Float6x32, Float4x2>;
    using TypedGemm_F4F6_H_S = TypedGemm<Float4x2, Float6x32, Half, Half, float, float, Float4x2, Float6x32>;
    using TypedGemm_F6F8_H_S = TypedGemm<Float6x32, Float8, Half, Half, float, float, Float6x32, Float8>;
    using TypedGemm_F6F8_B_S = TypedGemm<Float6x32, Float8, BFloat16, BFloat16, float, float, Float6x32, Float8>;
    using TypedGemm_F8F6_H_S = TypedGemm<Float8, Float6x32, Half, Half, float, float, Float8, Float6x32>;
    using TypedGemm_F8F6_B_S = TypedGemm<Float8, Float6x32, BFloat16, BFloat16, float, float, Float8, Float6x32>;
    using TypedGemm_F6B8_H_S = TypedGemm<Float6x32, BFloat8, Half, Half, float, float, Float6x32, BFloat8>;
    using TypedGemm_F6B8_B_S = TypedGemm<Float6x32, BFloat8, BFloat16, BFloat16, float, float, Float6x32, BFloat8>;
    using TypedGemm_B8F6_H_S = TypedGemm<BFloat8, Float6x32, Half, Half, float, float, BFloat8, Float6x32>;
    using TypedGemm_B8F6_B_S = TypedGemm<BFloat8, Float6x32, BFloat16, BFloat16, float, float, BFloat8, Float6x32>;
    using TypedGemm_B6F4_H_S = TypedGemm<BFloat6x32, Float4x2, Half, Half, float, float, BFloat6x32, Float4x2>;
    using TypedGemm_F4B6_H_S = TypedGemm<Float4x2, BFloat6x32, Half, Half, float, float, Float4x2, BFloat6x32>;
    using TypedGemm_B6F8_H_S = TypedGemm<BFloat6x32, Float8, Half, Half, float, float, BFloat6x32, Float8>;
    using TypedGemm_B6F8_B_S = TypedGemm<BFloat6x32, Float8, BFloat16, BFloat16, float, float, BFloat6x32, Float8>;
    using TypedGemm_F8B6_H_S = TypedGemm<Float8, BFloat6x32, Half, Half, float, float, Float8, BFloat6x32>;
    using TypedGemm_F8B6_B_S = TypedGemm<Float8, BFloat6x32, BFloat16, BFloat16, float, float, Float8, BFloat6x32>;
    using TypedGemm_B6B8_H_S = TypedGemm<BFloat6x32, BFloat8, Half, Half, float, float, BFloat6x32, BFloat8>;
    using TypedGemm_B6B8_B_S = TypedGemm<BFloat6x32, BFloat8, BFloat16, BFloat16, float, float, BFloat6x32, BFloat8>;
    using TypedGemm_B8B6_H_S = TypedGemm<BFloat8, BFloat6x32, Half, Half, float, float, BFloat8, BFloat6x32>;
    using TypedGemm_B8B6_B_S = TypedGemm<BFloat8, BFloat6x32, BFloat16, BFloat16, float, float, BFloat8, BFloat6x32>;
#endif // !_WIN32
} // namespace TensileLite
