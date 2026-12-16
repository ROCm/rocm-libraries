// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// hipBLASLt supplies compact MX scales to external custom kernels, except for a
// pre-swizzled operand, while the TensileLite client allocates scales from the
// padded descriptor. Attach the descriptor and its caller-layout flag together
// so both describe the same input.

#include <Tensile/ContractionProblem.hpp>
#include <cstdlib>
#include <cstring>

namespace rocblaslt
{
    /// Attach hipBLASLt's MX block scale for A and declare its buffer layout.
    /// scalesArePacked is false only for the pre-swizzled gfx950 buffer.
    inline void setHostMXScaleA(TensileLite::ContractionProblemGemm& problem,
                                rocisa::DataType                     mxType,
                                int                                  mxBlock,
                                bool                                 padScaleTensorFreeDim,
                                bool                                 scalesArePacked = true)
    {
        // AIHPBLAS-5999-compact-scales.host: the accepted prototypes pass
        // compact, unswizzled 32x32 weight scales through the existing API.
        const char* compact = std::getenv("MXOPT_AIHPBLAS_5999_COMPACT_SCALES_HOST");
        if(compact && std::strcmp(compact, "1") == 0 && mxBlock == 32
           && mxType == rocisa::DataType::E8
           && ((problem.boundSize(0) == 1280
                && (problem.freeSizeA(0) == 4096 || problem.freeSizeA(0) == 8192))
               || (problem.boundSize(0) == 2048 && problem.freeSizeA(0) == 5120)
               || (problem.boundSize(0) == 6144 && problem.freeSizeA(0) == 25600)
               || (problem.boundSize(0) == 5120
                   && (problem.freeSizeA(0) == 1152 || problem.freeSizeA(0) == 1792))))
            problem.setMXScaleA(mxType, mxBlock, {}, false, 32);
        else
            problem.setMXScaleA(mxType, mxBlock, {}, padScaleTensorFreeDim);
        problem.setCustomKernelMXScaleAIsPacked(scalesArePacked);
    }

    /// Attach hipBLASLt's MX block scale for B and declare its buffer layout.
    /// scalesArePacked is false only for the pre-swizzled gfx950 buffer.
    inline void setHostMXScaleB(TensileLite::ContractionProblemGemm& problem,
                                rocisa::DataType                     mxType,
                                int                                  mxBlock,
                                bool                                 padScaleTensorFreeDim,
                                bool                                 scalesArePacked = true)
    {
        problem.setMXScaleB(mxType, mxBlock, {}, padScaleTensorFreeDim);
        problem.setCustomKernelMXScaleBIsPacked(scalesArePacked);
    }
}
