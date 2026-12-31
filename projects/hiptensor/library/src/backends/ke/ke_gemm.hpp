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

namespace hiptensor
{
    namespace ke
    {
        // Threads per workgroup of the GEMM kernel and of the split-K final kernel.
        inline constexpr int kGemmBlock = 256;

        // A configuration of the GEMM kernel: the workgroup tile (M x N), the K step and the LDS
        // buffers of the K steps (2: the next step is stored while the current one is
        // multiplied; 1: one buffer, a smaller footprint for more workgroups per CU).
        struct GemmTile
        {
            int m;
            int n;
            int k;
            int buffers;
        };

        // The configurations per operand kind (index GettKind). The planner takes kGemmLarge, or
        // kGemmSmall when the large tiles would not give every CU a workgroup; the others are
        // candidates for tuning (HIPTENSOR_KE_GEMM_CONFIG, a development knob, names one).
        inline constexpr int      kGemmConfigs                = 4;
        inline constexpr GemmTile kGemmTiles[4][kGemmConfigs] = {
            // f16
            {{128, 128, 32, 1}, {128, 128, 16, 2}, {128, 64, 32, 1}, {256, 128, 16, 1}},
            // bf16
            {{128, 128, 32, 1}, {128, 128, 16, 2}, {128, 64, 32, 1}, {256, 128, 16, 1}},
            // f32
            {{128, 128, 16, 1}, {256, 128, 16, 1}, {128, 128, 8, 2}, {128, 64, 16, 1}},
            // f64
            {{128, 64, 16, 1}, {64, 64, 16, 1}, {128, 128, 8, 1}, {64, 128, 16, 1}},
        };

        inline constexpr int kGemmLarge[4] = {0, 0, 0, 2};
        inline constexpr int kGemmSmall[4] = {2, 2, 3, 1};

        constexpr GemmTile gemmTile(GettKind kind, int config)
        {
            return kGemmTiles[static_cast<int>(kind)][config];
        }

        struct GemmArgs
        {
            // D, C, the scales, the M and N groups with C's and D's strides, the batch modes
            // (lStride[2], [3]: C, D; [0], [1]: A, B when read in place), nM, nN, nK and the
            // operator of C, as the direct kernel takes them
            GettArgs out;
            // the operand matrices (A, B or their packs in the workspace): element (m, k) of A at
            // m * aStrideM + k * aStrideK, (n, k) of B at n * bStrideN + k * bStrideK
            void const* a        = nullptr;
            void const* b        = nullptr;
            int64_t     aStrideM = 0, aStrideK = 0;
            int64_t     bStrideN = 0, bStrideK = 0;
            // a packed operand's batch stride (its batch offset is l * stride); -1: read in place
            // (out.lStride[0] or [1])
            int64_t aBatch = -1, bBatch = -1;
            // operands read with 16-byte loads (contiguous along M or K, aligned)
            int32_t aVector = 0, bVector = 0;
            int64_t tilesM = 0;
            // split-K: the workgroups along z each take kChunk of K (a multiple of the K step)
            // and add their partial tile to `partial` ([split][L][M][N], the accumulation type)
            int32_t split   = 1;
            int64_t kChunk  = 0;
            void*   partial = nullptr;
        };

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
        // workgroup.
        std::unique_ptr<backend::ISolution> makeGemmSolution(bool split);
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_KE_GEMM_HPP
