/* ************************************************************************
 * Copyright (C) 2018-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#include "unit.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <hip/hip_runtime_api.h>
#include <hipsparse-bfloat16.h>
#include <hipsparse-float16.h>
#include <hipsparse.h>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>

void throw_if_unit_error(const char*              call,
                         const unit_check_result& result,
                         const char*              file,
                         int                      line)
{
    if(!result)
    {
        std::ostringstream message;
        message << file << ":" << line << ": " << call << " failed: " << result.message;
        throw std::runtime_error(message.str());
    }
}

namespace
{
    // Map IEEE sign-magnitude bits to increasing integers, with both zeros at the same point.
    template <typename T>
    auto ordered_bits(T value)
    {
        using UInt = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
        static_assert(std::numeric_limits<T>::is_iec559 && sizeof(T) == sizeof(UInt));
        constexpr UInt sign = UInt{1} << (std::numeric_limits<UInt>::digits - 1);
        UInt           bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & sign) ? sign - (bits & ~sign) : sign + bits;
    }

    template <typename T>
    bool within_four_ulps(T cpu, T gpu)
    {
        const auto a = ordered_bits(cpu);
        const auto b = ordered_bits(gpu);
        return !std::isnan(cpu) && !std::isnan(gpu) && (a > b ? a - b : b - a) <= 4;
    }

    // Keep the subtraction in double precision even for single-precision inputs.
    bool within_tolerance(double cpu, double gpu, double tolerance)
    {
        const double error = std::abs(cpu - gpu);
        return std::isfinite(error) && error <= tolerance;
    }

    template <typename T, typename Tolerance>
    unit_check_result mismatch(
        int64_t i, int64_t j, T cpu, T gpu, Tolerance tolerance, const char* component = "")
    {
        std::ostringstream message;
        message << "mismatch at (" << i << ", " << j << ")" << component << ": ";
        // Unary + promotes int8_t so its value is printed as a number.
        message << std::setprecision(std::numeric_limits<double>::max_digits10) << "CPU=" << +cpu
                << ", GPU=" << +gpu << ", tolerance=" << tolerance;
        return {message.str()};
    }
}

template <>
unit_check_result
    unit_check_general(int64_t M, int64_t N, int64_t lda, const int8_t* hCPU, const int8_t* hGPU)
{
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            if(hCPU[i + j * lda] != hGPU[i + j * lda])
            {
                return mismatch(i, j, hCPU[i + j * lda], hGPU[i + j * lda], 0);
            }
        }
    }
    return {};
}

template <>
unit_check_result unit_check_general(
    int64_t M, int64_t N, int64_t lda, const hipsparseFloat16* hCPU, const hipsparseFloat16* hGPU)
{
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            if(hCPU[i + j * lda].data != hGPU[i + j * lda].data)
            {
                return mismatch(i, j, hCPU[i + j * lda].data, hGPU[i + j * lda].data, 0);
            }
        }
    }
    return {};
}

template <>
unit_check_result unit_check_general(
    int64_t M, int64_t N, int64_t lda, const hipsparseBfloat16* hCPU, const hipsparseBfloat16* hGPU)
{
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            if(hCPU[i + j * lda].data != hGPU[i + j * lda].data)
            {
                return mismatch(i, j, hCPU[i + j * lda].data, hGPU[i + j * lda].data, 0);
            }
        }
    }
    return {};
}

template <>
unit_check_result
    unit_check_general(int64_t M, int64_t N, int64_t lda, const float* hCPU, const float* hGPU)
{
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            if(!within_four_ulps(hCPU[i + j * lda], hGPU[i + j * lda]))
            {
                return mismatch(i, j, hCPU[i + j * lda], hGPU[i + j * lda], "4 ULPs");
            }
        }
    }
    return {};
}

template <>
unit_check_result
    unit_check_general(int64_t M, int64_t N, int64_t lda, const double* hCPU, const double* hGPU)
{
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            if(!within_four_ulps(hCPU[i + j * lda], hGPU[i + j * lda]))
            {
                return mismatch(i, j, hCPU[i + j * lda], hGPU[i + j * lda], "4 ULPs");
            }
        }
    }
    return {};
}

template <>
unit_check_result unit_check_general(
    int64_t M, int64_t N, int64_t lda, const hipComplex* hCPU, const hipComplex* hGPU)
{
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            if(!within_four_ulps(hCPU[i + j * lda].x, hGPU[i + j * lda].x))
            {
                return mismatch(i, j, hCPU[i + j * lda].x, hGPU[i + j * lda].x, "4 ULPs", ".real");
            }
            if(!within_four_ulps(hCPU[i + j * lda].y, hGPU[i + j * lda].y))
            {
                return mismatch(i, j, hCPU[i + j * lda].y, hGPU[i + j * lda].y, "4 ULPs", ".imag");
            }
        }
    }
    return {};
}

template <>
unit_check_result unit_check_general(
    int64_t M, int64_t N, int64_t lda, const hipDoubleComplex* hCPU, const hipDoubleComplex* hGPU)
{
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            if(!within_four_ulps(hCPU[i + j * lda].x, hGPU[i + j * lda].x))
            {
                return mismatch(i, j, hCPU[i + j * lda].x, hGPU[i + j * lda].x, "4 ULPs", ".real");
            }
            if(!within_four_ulps(hCPU[i + j * lda].y, hGPU[i + j * lda].y))
            {
                return mismatch(i, j, hCPU[i + j * lda].y, hGPU[i + j * lda].y, "4 ULPs", ".imag");
            }
        }
    }
    return {};
}

template <>
unit_check_result
    unit_check_general(int64_t M, int64_t N, int64_t lda, const int* hCPU, const int* hGPU)
{
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            if(hCPU[i + j * lda] != hGPU[i + j * lda])
            {
                return mismatch(i, j, hCPU[i + j * lda], hGPU[i + j * lda], 0);
            }
        }
    }
    return {};
}

template <>
unit_check_result
    unit_check_general(int64_t M, int64_t N, int64_t lda, const int64_t* hCPU, const int64_t* hGPU)
{
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            if(hCPU[i + j * lda] != hGPU[i + j * lda])
            {
                return mismatch(i, j, hCPU[i + j * lda], hGPU[i + j * lda], 0);
            }
        }
    }
    return {};
}

template <>
unit_check_result
    unit_check_general(int64_t M, int64_t N, int64_t lda, const size_t* hCPU, const size_t* hGPU)
{
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            if(hCPU[i + j * lda] != hGPU[i + j * lda])
            {
                return mismatch(i, j, hCPU[i + j * lda], hGPU[i + j * lda], 0);
            }
        }
    }
    return {};
}

template <>
unit_check_result unit_check_near(int64_t       M,
                                  int64_t       N,
                                  int64_t       lda,
                                  const int8_t* hCPU,
                                  const int8_t* hGPU,
                                  double        rtol,
                                  double        atol)
{
    (void)rtol;
    (void)atol;
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            if(hCPU[i + j * lda] != hGPU[i + j * lda])
            {
                return mismatch(i, j, hCPU[i + j * lda], hGPU[i + j * lda], 0);
            }
        }
    }
    return {};
}

template <>
unit_check_result unit_check_near(int64_t        M,
                                  int64_t        N,
                                  int64_t        lda,
                                  const int32_t* hCPU,
                                  const int32_t* hGPU,
                                  double         rtol,
                                  double         atol)
{
    (void)rtol;
    (void)atol;
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            if(hCPU[i + j * lda] != hGPU[i + j * lda])
            {
                return mismatch(i, j, hCPU[i + j * lda], hGPU[i + j * lda], 0);
            }
        }
    }
    return {};
}

template <>
unit_check_result unit_check_near(int64_t                 M,
                                  int64_t                 N,
                                  int64_t                 lda,
                                  const hipsparseFloat16* hCPU,
                                  const hipsparseFloat16* hGPU,
                                  double                  rtol,
                                  double                  atol)
{
    const float r = (rtol < 0.0) ? 1e-2f : static_cast<float>(rtol);
    const float a = (atol < 0.0) ? 1e-3f : static_cast<float>(atol);
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            float cpu         = static_cast<float>(hCPU[i + j * lda]);
            float gpu         = static_cast<float>(hGPU[i + j * lda]);
            float compare_val = std::max(std::abs(cpu) * r, a);
            if(!within_tolerance(cpu, gpu, compare_val))
            {
                return mismatch(i, j, cpu, gpu, compare_val);
            }
        }
    }
    return {};
}

template <>
unit_check_result unit_check_near(int64_t                  M,
                                  int64_t                  N,
                                  int64_t                  lda,
                                  const hipsparseBfloat16* hCPU,
                                  const hipsparseBfloat16* hGPU,
                                  double                   rtol,
                                  double                   atol)
{
    const float r = (rtol < 0.0) ? 1e-1f : static_cast<float>(rtol);
    const float a = (atol < 0.0) ? 1e-2f : static_cast<float>(atol);
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            float cpu         = static_cast<float>(hCPU[i + j * lda]);
            float gpu         = static_cast<float>(hGPU[i + j * lda]);
            float compare_val = std::max(std::abs(cpu) * r, a);
            if(!within_tolerance(cpu, gpu, compare_val))
            {
                return mismatch(i, j, cpu, gpu, compare_val);
            }
        }
    }
    return {};
}

template <>
unit_check_result unit_check_near(int64_t      M,
                                  int64_t      N,
                                  int64_t      lda,
                                  const float* hCPU,
                                  const float* hGPU,
                                  double       rtol,
                                  double       atol)
{
    const float r = (rtol < 0.0) ? 1e-3f : static_cast<float>(rtol);
    const float a
        = (atol < 0.0) ? 10 * std::numeric_limits<float>::epsilon() : static_cast<float>(atol);
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            float compare_val = std::max(std::abs(hCPU[i + j * lda]) * r, a);
            if(!within_tolerance(hCPU[i + j * lda], hGPU[i + j * lda], compare_val))
            {
                return mismatch(i, j, hCPU[i + j * lda], hGPU[i + j * lda], compare_val);
            }
        }
    }
    return {};
}

template <>
unit_check_result unit_check_near(int64_t       M,
                                  int64_t       N,
                                  int64_t       lda,
                                  const double* hCPU,
                                  const double* hGPU,
                                  double        rtol,
                                  double        atol)
{
    const double r = (rtol < 0.0) ? 1e-10 : rtol;
    const double a = (atol < 0.0) ? 10 * std::numeric_limits<double>::epsilon() : atol;
    for(int64_t j = 0; j < N; j++)
    {
        for(int64_t i = 0; i < M; i++)
        {
            double compare_val = std::max(std::abs(hCPU[i + j * lda]) * r, a);
            if(!within_tolerance(hCPU[i + j * lda], hGPU[i + j * lda], compare_val))
            {
                return mismatch(i, j, hCPU[i + j * lda], hGPU[i + j * lda], compare_val);
            }
        }
    }
    return {};
}

namespace
{
    template <typename T>
    unit_check_result check_complex_near(
        int64_t M, int64_t N, int64_t lda, const T* hCPU, const T* hGPU, double rtol, double atol)
    {
        for(int64_t j = 0; j < N; j++)
        {
            for(int64_t i = 0; i < M; i++)
            {
                const auto                 idx = i + j * lda;
                const std::complex<double> cpu(hCPU[idx].x, hCPU[idx].y);
                const std::complex<double> gpu(hGPU[idx].x, hGPU[idx].y);

                // Scale first: the magnitude of two finite components can exceed DBL_MAX.
                const double tolerance = std::max(std::abs(cpu * rtol), atol);
                const double error     = std::abs(cpu - gpu);
                if(!std::isfinite(error) || !(error <= tolerance))
                {
                    return mismatch(i, j, cpu, gpu, tolerance);
                }
            }
        }
        return {};
    }
}

template <>
unit_check_result unit_check_near(int64_t           M,
                                  int64_t           N,
                                  int64_t           lda,
                                  const hipComplex* hCPU,
                                  const hipComplex* hGPU,
                                  double            rtol,
                                  double            atol)
{
    const double r = (rtol < 0.0) ? 1e-3 : rtol;
    const double a = (atol < 0.0) ? 10 * std::numeric_limits<float>::epsilon() : atol;
    return check_complex_near(M, N, lda, hCPU, hGPU, r, a);
}

template <>
unit_check_result unit_check_near(int64_t                 M,
                                  int64_t                 N,
                                  int64_t                 lda,
                                  const hipDoubleComplex* hCPU,
                                  const hipDoubleComplex* hGPU,
                                  double                  rtol,
                                  double                  atol)
{
    const double r = (rtol < 0.0) ? 1e-10 : rtol;
    const double a = (atol < 0.0) ? 10 * std::numeric_limits<double>::epsilon() : atol;
    return check_complex_near(M, N, lda, hCPU, hGPU, r, a);
}
