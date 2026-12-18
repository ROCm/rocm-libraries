// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifndef MXSCALE2D_TEST_UTILS_HPP
#define MXSCALE2D_TEST_UTILS_HPP

#include <Tensile/ContractionProblem.hpp>

#include <cstdint>

// A Float8 x Float8 TN problem with E8 scales of mxBlock 32 on both operands: A has
// a 2D tile of mxBlockFreeA free elements and B is a 1D scale.
inline TensileLite::ContractionProblemGemm
    makeMX2DAProblem(int64_t          m,
                     int64_t          n,
                     int64_t          k,
                     int64_t          batch,
                     rocisa::DataType dType,
                     bool             padScaleTensorFreeDim,
                     int32_t          mxBlockFreeA)
{
    TensileLite::ContractionProblemGemm problem
        = TensileLite::ContractionProblemGemm::GEMM_Strides(true,
                                                            false,
                                                            rocisa::DataType::Float8,
                                                            rocisa::DataType::Float8,
                                                            dType,
                                                            dType,
                                                            m, n, k, batch,
                                                            k, k * m,
                                                            k, k * n,
                                                            m, m * n,
                                                            m, m * n,
                                                            0.0);
    problem.setMXScaleA(rocisa::DataType::E8, 32, {}, padScaleTensorFreeDim, mxBlockFreeA);
    problem.setMXScaleB(rocisa::DataType::E8, 32, {}, padScaleTensorFreeDim, 1);
    return problem;
}

#endif // MXSCALE2D_TEST_UTILS_HPP
