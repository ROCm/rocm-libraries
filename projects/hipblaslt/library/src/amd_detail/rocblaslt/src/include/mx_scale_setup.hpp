// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// hipBLASLt supplies compact MX scales to external custom kernels, except for a
// pre-swizzled operand, while the TensileLite client allocates scales from the
// padded descriptor. Attach the descriptor and its caller-layout flag together
// so both describe the same input.

#include <Tensile/ContractionProblem.hpp>

namespace rocblaslt
{
    /// Attach hipBLASLt's MX block scale for A and declare its buffer layout.
    /// scalesArePacked is false only for the pre-swizzled gfx950 buffer and the 32x32 buffer.
    /// mxBlockFree is the free-dimension (M) extent of one scale tile: 32 only for the 32x32
    /// A format, 1 (one scale per row) otherwise.
    inline void setHostMXScaleA(TensileLite::ContractionProblemGemm& problem,
                                rocisa::DataType                     mxType,
                                int                                  mxBlock,
                                bool                                 padScaleTensorFreeDim,
                                bool                                 scalesArePacked = true,
                                int                                  mxBlockFree     = 1)
    {
        problem.setMXScaleA(mxType, mxBlock, {}, padScaleTensorFreeDim, mxBlockFree);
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
