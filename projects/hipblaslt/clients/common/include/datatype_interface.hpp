/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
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
#include <hipblaslt/hipblaslt.h>

#include <map>

union computeTypeInterface
{
    float         f32;
    double        f64;
    hipblasLtHalf f16;
    int32_t       i32;
    std::complex<float> cf;
    std::complex<double> cd;
};

template <typename T>
constexpr auto hipblaslt_type2datatype()
{
    if(std::is_same<T, hipblasLtHalf>{})
        return HIP_R_16F;
    if(std::is_same<T, hip_bfloat16>{})
        return HIP_R_16BF;
    if(std::is_same<T, float>{})
        return HIP_R_32F;
    if(std::is_same<T, double>{})
        return HIP_R_64F;
    if(std::is_same<T, std::complex<float>>{})
        return HIP_C_32F;
    if(std::is_same<T, std::complex<double>>{})
        return HIP_C_64F;  
    if(std::is_same<T, hipblaslt_f8_fnuz>{})
        return HIP_R_8F_E4M3_FNUZ;
    if(std::is_same<T, hipblaslt_bf8_fnuz>{})
        return HIP_R_8F_E5M2_FNUZ;
    if(std::is_same<T, hipblaslt_f8>{})
        return HIP_R_8F_E4M3;
    if(std::is_same<T, hipblaslt_bf8>{})
        return HIP_R_8F_E5M2;
    if(std::is_same<T, int32_t>{})
        return HIP_R_32I;
    if(std::is_same<T, hipblasLtInt8>{})
        return HIP_R_8I;

    return HIP_R_16F; // testing purposes we default to f32 ex
}

inline hipDataType computeTypeToRealDataType(hipblasComputeType_t ctype)
{
    static const std::map<hipblasComputeType_t, hipDataType> ctypeMap{
        {HIPBLAS_COMPUTE_16F, HIP_R_16F},
        {HIPBLAS_COMPUTE_16F_PEDANTIC, HIP_R_16F},
        {HIPBLAS_COMPUTE_32F, HIP_R_32F},
        {HIPBLAS_COMPUTE_32F_PEDANTIC, HIP_R_32F},
        {HIPBLAS_COMPUTE_32F_FAST_16F, HIP_R_32F},
        {HIPBLAS_COMPUTE_32F_FAST_16BF, HIP_R_32F},
        {HIPBLAS_COMPUTE_32F_FAST_TF32, HIP_R_32F},
        {HIPBLAS_COMPUTE_64F, HIP_R_64F},
        {HIPBLAS_COMPUTE_64F_PEDANTIC, HIP_R_64F},
        {HIPBLAS_COMPUTE_32I, HIP_R_32I},
        {HIPBLAS_COMPUTE_32I_PEDANTIC, HIP_R_32I},
#if HIPBLASLT_HAS_HIPBLAS_EMULATION_TYPES
        {HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, HIP_R_64F},
        {HIPBLAS_COMPUTE_32F_EMULATED_FIXEDPOINT, HIP_R_32F},
#endif
    };

    return ctypeMap.at(ctype);
}

inline std::size_t realDataTypeSize(hipDataType dtype)
{
    // These types were not defined in older versions of ROCm, so need to be handled specially here.
    auto const dtype_int = static_cast<int>(dtype);
    if(dtype_int == HIP_R_4F_E2M1 || dtype_int == HIP_R_6F_E2M3
       || dtype_int == HIP_R_6F_E3M2)
    {
        return 1;
    }

    static const std::map<hipDataType, std::size_t> dtypeMap{
        {HIP_R_32F, 4},
        {HIP_R_64F, 8},
        {HIP_R_16F, 2},
        {HIP_R_8I, 1},
        {HIP_R_8U, 1},
        {HIP_R_32I, 4},
        {HIP_R_32U, 4},
        {HIP_R_16BF, 2},
        {HIP_R_4I, 1},
        {HIP_R_4U, 1},
        {HIP_R_16I, 2},
        {HIP_R_16U, 2},
        {HIP_R_64I, 8},
        {HIP_R_64U, 8},
        {HIP_R_8F_E4M3_FNUZ, 1},
        {HIP_R_8F_E5M2_FNUZ, 1},
        {HIP_R_8F_E4M3, 1},
        {HIP_R_8F_E5M2, 1},
        {HIP_C_32F, 8},
        {HIP_C_64F, 16},
        {HIP_C_16F, 4},
        {HIP_C_16BF, 4}
    };

    return dtypeMap.at(dtype);
}

// Complex fp16/bf16 store two interleaved 16-bit components; host math uses complex-f32.
namespace hipblaslt_complex
{
    inline bool is_lowp(hipDataType type)
    {
        return type == HIP_C_16F || type == HIP_C_16BF;
    }

    inline std::complex<float> load(const void* ptr, hipDataType type)
    {
        if(type == HIP_C_16F)
        {
            auto c = static_cast<const hipblasLtHalf*>(ptr);
            return {float(c[0]), float(c[1])};
        }
        if(type == HIP_C_16BF)
        {
            auto c = static_cast<const hipblasLtBfloat16*>(ptr);
            return {float(c[0]), float(c[1])};
        }
        return *static_cast<const std::complex<float>*>(ptr);
    }

    inline void store(void* ptr, hipDataType type, std::complex<float> value)
    {
        if(type == HIP_C_16F)
        {
            auto c = static_cast<hipblasLtHalf*>(ptr);
            c[0]   = hipblasLtHalf(value.real());
            c[1]   = hipblasLtHalf(value.imag());
        }
        else if(type == HIP_C_16BF)
        {
            auto c = static_cast<hipblasLtBfloat16*>(ptr);
            c[0]   = hipblasLtBfloat16(value.real());
            c[1]   = hipblasLtBfloat16(value.imag());
        }
        else
            *static_cast<std::complex<float>*>(ptr) = value;
    }
}
