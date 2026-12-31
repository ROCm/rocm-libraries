/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
 *******************************************************************************/

// The GEMM route of the KE backend (F6): its argument block, shared by the host planner
// (ke_gemm.cpp) and the device code, and the host entry points of the device translation unit
// (ke_gemm_kernels.cpp).
//
// D = alpha opA(A) opB(B) + beta opC(C) on the matrix cores, as a GEMM over the M, N and K mode
// groups of the direct contraction planner (ke_gett.hpp). The kernel reads its operands as
// matrices: A as [M][K] and B as [N][K], each with a stride along both and per-batch offsets, in
// the operand kind's type (f16, bf16, f32 or f64). An operand that is such a matrix in that type
// with no operator is read in place; the others are packed into the workspace first by the
// elementwise kernels ([L][M][K], K fastest), which apply the operator and the rounding to a
// 16-bit compute type. The epilogue writes D = alpha acc + beta opC(C) through the mode groups
// of C and D, so they keep any layout. With split-K, the workgroups of a tile each accumulate a
// range of K into the workspace, and a final kernel sums them and applies the epilogue.

#ifndef HIPTENSOR_BACKENDS_KE_KE_GEMM_HPP
#define HIPTENSOR_BACKENDS_KE_KE_GEMM_HPP

#include <cstdint>
#include <memory>

#include <hip/hip_runtime_api.h>

#include "../common/backend.hpp"
#include "ke_gett.hpp"

#include "ke_args.hpp"

namespace hiptensor
{
    namespace ke
    {
        struct GemmVariant
        {
            GettKind kind   = GettKind::F32;
            int      config = 0; // index in kGemmTiles[kind]
            bool     idx64  = false;
        };

        // Launches the GEMM kernel on `stream`: tilesM * tilesN x batches x split workgroups.
        hipError_t launchGemm(GemmArgs const& args,
                              GemmVariant     variant,
                              uint32_t        tiles,
                              uint32_t        batches,
                              hipStream_t     stream);

        // Launches the split-K final kernel on `stream` over the nM x nN x batches outputs: grid
        // x batches workgroups.
        hipError_t launchGemmFinal(GemmArgs const& args,
                                   GemmVariant     variant,
                                   uint32_t        grid,
                                   uint32_t        batches,
                                   hipStream_t     stream);

        // The GEMM solutions of the backend: `split` serves the contractions whose tiles leave
        // CUs idle by splitting K (the partial tiles need workspace), the other every K in one
        // workgroup; with `config` (an index in kGemmTiles) one configuration without split-K,
        // a candidate for measured selection and KERNEL_RANK, else the planner's choice.
        std::unique_ptr<backend::ISolution> makeGemmSolution(bool split, int config = -1);
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_KE_GEMM_HPP
