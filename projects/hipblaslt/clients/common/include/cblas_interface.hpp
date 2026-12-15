/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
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

#include "cblas.h"
#include "datatype_interface.hpp"
#include "hipblaslt_ostream.hpp"
#include <hipblaslt/hipblaslt.h>
#include <type_traits>
#include <vector>

/*!\file
 * \brief provide template functions interfaces to CBLAS C89 interfaces, it is only used for testing
 * not part of the GPU library
 */

#ifdef HIPBLASLT_ENABLE_BLIS
void setup_blis();
#endif

// gemm
template <typename Tc>
void cblas_gemm(hipblasOperation_t       transA,
                hipblasOperation_t       transB,
                int64_t                  m,
                int64_t                  n,
                int64_t                  k,
                Tc                       alpha,
                const void*              A,
                int64_t                  lda,
                const void*              B,
                int64_t                  ldb,
                Tc                       beta,
                std::add_pointer_t<void> C,
                int64_t                  ldc,
                const void*              AlphaVec,
                const void*              scaleA,
                const void*              scaleB,
                Tc                       scaleD,
                bool                     isScaleAVec,
                bool                     isScaleBVec,
                hipDataType              tiA,
                hipDataType              tiB,
                hipDataType              to,
                hipDataType              tc,
                hipDataType              tciA,
                hipDataType              tciB,
                bool                     alt              = false,
                bool                     isScaleAMXFormat = false,
                bool                     isScaleBMXFormat = false);

inline void cblas_gemm(hipblasOperation_t       transA,
                       hipblasOperation_t       transB,
                       int64_t                  m,
                       int64_t                  n,
                       int64_t                  k,
                       computeTypeInterface     alpha,
                       const void*              A,
                       int64_t                  lda,
                       const void*              B,
                       int64_t                  ldb,
                       computeTypeInterface     beta,
                       std::add_pointer_t<void> C,
                       int64_t                  ldc,
                       const void*              AlphaVec,
                       const void*              scaleA,
                       const void*              scaleB,
                       void*                    scaleD,
                       bool                     isScaleAVec,
                       bool                     isScaleBVec,
                       hipDataType              tiA,
                       hipDataType              tiB,
                       hipDataType              to,
                       hipDataType              tc,
                       hipDataType              tciA,
                       hipDataType              tciB,
                       bool                     alt              = false,
                       bool                     isScaleAMXFormat = false,
                       bool                     isScaleBMXFormat = false)
{
#ifdef HIPBLASLT_ENABLE_BLIS
    // Runs once, lazily, on the first CPU reference call.
    [[maybe_unused]] static const bool blis_configured = [] { setup_blis(); return true; }();
#endif

    if(hipblaslt_complex::is_lowp(tiA))
    {
        // Complex fp16/bf16: decode to complex-f32, reuse the C32 reference, round once on store.
        // The C32 reference uses full ld*cols buffers; the source holds only ld*(cols-1)+rows
        // elements, so decode that extent into zero-padded full-size temporaries.
        auto decode = [](const void* ptr, hipDataType type, int64_t ld, int64_t rows,
                         int64_t cols) {
            std::vector<std::complex<float>> v(size_t(ld) * cols);
            const size_t count = rows && cols ? size_t(ld) * (cols - 1) + rows : 0;
            for(size_t i = 0; i < count; ++i)
                v[i] = hipblaslt_complex::load(
                    static_cast<const char*>(ptr) + i * realDataTypeSize(type), type);
            return v;
        };
        auto a = decode(A, tiA, lda, transA == HIPBLAS_OP_N ? m : k,
                        transA == HIPBLAS_OP_N ? k : m);
        auto b = decode(B, tiB, ldb, transB == HIPBLAS_OP_N ? k : n,
                        transB == HIPBLAS_OP_N ? n : k);
        auto c = decode(C, to, ldc, m, n);
        cblas_gemm(transA, transB, m, n, k, alpha, a.data(), lda, b.data(), ldb, beta, c.data(),
                   ldc, AlphaVec, scaleA, scaleB, scaleD, isScaleAVec, isScaleBVec, HIP_C_32F,
                   HIP_C_32F, HIP_C_32F, tc, HIP_C_32F, HIP_C_32F, alt);
        for(int64_t j = 0; j < n; ++j)
            for(int64_t i = 0; i < m; ++i)
                hipblaslt_complex::store(static_cast<char*>(C)
                                             + (i + j * ldc) * realDataTypeSize(to),
                                         to,
                                         c[i + j * ldc]);
        return;
    }

    if(tiA == HIP_C_32F || tiA == HIP_C_64F)
    {
        if(tiA == HIP_C_32F)
        {
            cblas_gemm<std::complex<float>>(transA,
                                            transB,
                                            m,
                                            n,
                                            k,
                                            alpha.cf,
                                            A,
                                            lda,
                                            B,
                                            ldb,
                                            beta.cf,
                                            C,
                                            ldc,
                                            AlphaVec,
                                            scaleA,
                                            scaleB,
                                            *(std::complex<float>*)scaleD,
                                            isScaleAVec,
                                            isScaleBVec,
                                            tiA,
                                            tiB,
                                            to,
                                            tc,
                                            tiA,
                                            tiB,
                                            alt,
                                            isScaleAMXFormat,
                                            isScaleBMXFormat);
            return;
        }
        else
        {
            cblas_gemm<std::complex<double>>(transA,
                                             transB,
                                             m,
                                             n,
                                             k,
                                             alpha.cd,
                                             A,
                                             lda,
                                             B,
                                             ldb,
                                             beta.cd,
                                             C,
                                             ldc,
                                             AlphaVec,
                                             scaleA,
                                             scaleB,
                                             *(std::complex<double>*)scaleD,
                                             isScaleAVec,
                                             isScaleBVec,
                                             tiA,
                                             tiB,
                                             to,
                                             tc,
                                             tiA,
                                             tiB,
                                             alt);
            return;
        }
    }
    else
    {
        switch(tc)
        {
        case HIP_R_16F: // setting compute_type to f16_r will fallback to f32_r
            cblas_gemm<hipblasLtHalf>(transA,
                                      transB,
                                      m,
                                      n,
                                      k,
                                      alpha.f16,
                                      A,
                                      lda,
                                      B,
                                      ldb,
                                      beta.f16,
                                      C,
                                      ldc,
                                      AlphaVec,
                                      scaleA,
                                      scaleB,
                                      *(hipblasLtHalf*)scaleD,
                                      isScaleAVec,
                                      isScaleBVec,
                                      tiA,
                                      tiB,
                                      to,
                                      tc,
                                      tciA,
                                      tciB,
                                      alt);
            return;
        case HIP_R_32F:
            cblas_gemm<float>(transA,
                              transB,
                              m,
                              n,
                              k,
                              alpha.f32,
                              A,
                              lda,
                              B,
                              ldb,
                              beta.f32,
                              C,
                              ldc,
                              AlphaVec,
                              scaleA,
                              scaleB,
                              *(float*)scaleD,
                              isScaleAVec,
                              isScaleBVec,
                              tiA,
                              tiB,
                              to,
                              tc,
                              tciA,
                              tciB,
                              alt,
                              isScaleAMXFormat,
                              isScaleBMXFormat);

            return;
        case HIP_R_64F:
            cblas_gemm<double>(transA,
                               transB,
                               m,
                               n,
                               k,
                               alpha.f64,
                               A,
                               lda,
                               B,
                               ldb,
                               beta.f64,
                               C,
                               ldc,
                               AlphaVec,
                               scaleA,
                               scaleB,
                               *(double*)scaleD,
                               isScaleAVec,
                               isScaleBVec,
                               tiA,
                               tiB,
                               to,
                               tc,
                               tciA,
                               tciB,
                               alt);
            return;
        case HIP_R_32I:
            cblas_gemm<int32_t>(transA,
                                transB,
                                m,
                                n,
                                k,
                                alpha.i32,
                                A,
                                lda,
                                B,
                                ldb,
                                beta.i32,
                                C,
                                ldc,
                                AlphaVec,
                                scaleA,
                                scaleB,
                                *(int32_t*)scaleD,
                                isScaleAVec,
                                isScaleBVec,
                                tiA,
                                tiB,
                                to,
                                tc,
                                tciA,
                                tciB,
                                alt);
            return;
        default:
            hipblaslt_cerr << "Error type in cblas_gemm()" << std::endl;
            return;
        }
    }
}
