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

// The direct contraction kernel of the KE backend (GETT): its argument block, shared by the host
// planner (ke_gett.cpp) and the device code, and the host entry points of the device translation
// unit (ke_gett_kernels.cpp).
//
// D = alpha opA(A) opB(B) + beta opC(C) in one launch, with no workspace, for every data type,
// operator and layout: every tensor is read and written through its own strides. The modes form
// four groups: M (in A and D), N (in B and D), K (in A and B, contracted) and L (in A, B and D,
// batched). Each workgroup computes a kGettBM x kGettBN tile of D at one L index: it stages
// kGettBK slices of A and B in LDS, each operand transformed (opA, opB) and, with a 16-bit compute
// type, rounded once to it, and accumulates their products in f32 (f64 for f64 data or an f64
// compute type; complex products as four real ones). C's operator result is rounded to C's type
// on 16-bit data, as the operand operators' results are. A and B are not read when alpha is zero,
// nor C when beta is zero.

#ifndef HIPTENSOR_BACKENDS_KE_KE_GETT_HPP
#define HIPTENSOR_BACKENDS_KE_KE_GETT_HPP

#include <cstdint>
#include <memory>
#include <string>

#include <hip/hip_runtime_api.h>

#include "../common/backend.hpp"

namespace hiptensor
{
    namespace ke
    {
        // Dimensions of each mode group after merging contiguous modes (L: batch).
        inline constexpr int kGettMaxDims  = 8;
        inline constexpr int kGettMaxBatch = 4;
        // Tile of D per workgroup, K slice per step, threads per workgroup.
        inline constexpr int kGettBM    = 64;
        inline constexpr int kGettBN    = 64;
        inline constexpr int kGettBK    = 16;
        inline constexpr int kGettBlock = 256;

        // How operands are rounded before their products: not at all, or once to f16 or bf16
        // (a 16-bit compute type).
        enum class GettRound : int32_t
        {
            None = 0,
            F16  = 1,
            BF16 = 2,
        };

        // One mode group: extents (fastest first) and their magic divisors (32-bit indexing).
        struct GettGroup
        {
            int32_t  rank                 = 0;
            int64_t  extent[kGettMaxDims] = {};
            uint32_t magic[kGettMaxDims]  = {};
            uint32_t shift[kGettMaxDims]  = {};
        };

        struct GettArgs
        {
            void const* A = nullptr;
            void const* B = nullptr;
            void const* C = nullptr;
            void*       D = nullptr;
            // the scales (real, imaginary), as the host read them; set at execution
            double alpha[2] = {};
            double beta[2]  = {};
            // hiptensorDataType_t of the tensors (one type), the operand rounding
            int32_t type  = 0;
            int32_t round = 0;
            // unary operators (real data) or conjugation flags (complex data)
            int32_t   opA = 0, opB = 0, opC = 0;
            int32_t   conjA = 0, conjB = 0, conjC = 0;
            GettGroup m, n, k;
            // strides: M of A, C, D; N of B, C, D; K of A, B
            int64_t mStrideA[kGettMaxDims] = {}, mStrideC[kGettMaxDims] = {},
                    mStrideD[kGettMaxDims] = {};
            int64_t nStrideB[kGettMaxDims] = {}, nStrideC[kGettMaxDims] = {},
                    nStrideD[kGettMaxDims] = {};
            int64_t kStrideA[kGettMaxDims] = {}, kStrideB[kGettMaxDims] = {};
            // batch modes: extents and the strides of A, B, C and D
            int32_t lRank                     = 0;
            int64_t lExtent[kGettMaxBatch]    = {};
            int64_t lStride[4][kGettMaxBatch] = {};
            int64_t nM = 0, nN = 0, nK = 0;
            int64_t tilesN
                = 0; // tiles of D along N (the workgroup index is tileM * tilesN + tileN)
            // A is read with consecutive threads along M (its fastest mode is an M mode), else
            // along K; B along N, else along K
            int32_t aAlongM = 0, bAlongN = 0;
        };

        // The operand kinds of real contractions (device/ke_mma.hpp): the matrix-core atom of
        // the target for that kind, or FMAs where it has none.
        enum class GettKind : int32_t
        {
            F16  = 0, // f16 operands (f16 data, or f32 data with a 16F compute type)
            BF16 = 1, // bf16 operands (bf16 data, or f32 data with a 16BF compute type)
            F32  = 2, // f32 operands (f32 data with a 32F compute type; 16-bit data with a 32F
            // compute type and an operator on A or B)
            F64 = 3, // f64 operands (f64 data)
        };

        // The variants of the kernel: accumulating in f64, complex data, 64-bit indexing, and
        // for real data the operand kind.
        struct GettVariant
        {
            bool     f64     = false;
            bool     complex = false;
            bool     idx64   = false;
            GettKind kind    = GettKind::F32;
        };

        // A planned direct contraction: the kernel's argument block (buffers and scales unset),
        // its variant and grid.
        struct GettPlan
        {
            GettArgs            args;
            GettVariant         variant;
            uint32_t            tiles      = 0;
            uint32_t            batches    = 0;
            bool                hasC       = false;
            hiptensorDataType_t scalarType = HIPTENSOR_R_32F;
            std::string         arch; // the device's base name
        };

        // Plans a contraction (OpKind::Contraction) for the direct kernel: the mode groups after
        // merging, the strides and the variant. False with `reason` set when it can't.
        bool planGett(backend::Problem const& p, GettPlan& plan, std::string& reason);

        // A host scalar of type `type` (real or complex) as (real, imaginary).
        void readGettScalar(void const* value, hiptensorDataType_t type, double (&out)[2]);

        // The matrix-core family of a target (base name) for an operand kind: "mfma", "wmma",
        // or "fma" where the kernels have no atom (they then use FMAs). Matches the atoms of
        // device/ke_mma.hpp.
        char const* gettAtomFamily(std::string const& arch, GettKind kind);

        // Launches the kernel on `stream`: tilesM * tilesN x nL workgroups.
        hipError_t launchGett(GettArgs const& args,
                              GettVariant     variant,
                              uint32_t        tiles,
                              uint32_t        batches,
                              hipStream_t     stream);

        // The direct contraction solution of the backend.
        std::unique_ptr<backend::ISolution> makeGettSolution();

        // The trinary contraction solution of the backend: two direct contractions through an
        // intermediate T = opA(A) * opB(B) in the workspace.
        std::unique_ptr<backend::ISolution> makeTrinarySolution();
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_KE_GETT_HPP
