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

// The kernel argument blocks of the KE backend and the constants they depend on: plain data shared
// by the host planners and the device code, AOT (ke_*_kernels.cpp) and JIT-compiled (ke_jit.hpp).
// It includes nothing the hipRTC compiler lacks.

#ifndef HIPTENSOR_BACKENDS_KE_KE_ARGS_HPP
#define HIPTENSOR_BACKENDS_KE_KE_ARGS_HPP

#if defined(__HIPCC_RTC__)
// hipRTC declares the fixed-width integer types in its own namespace
using __hip_internal::int16_t;
using __hip_internal::int32_t;
using __hip_internal::int64_t;
using __hip_internal::int8_t;
using __hip_internal::uint16_t;
using __hip_internal::uint32_t;
using __hip_internal::uint64_t;
using __hip_internal::uint8_t;
#else
#include <cstdint>
#endif

namespace hiptensor
{
    namespace ke
    {
        // -------------------------------------------------------------------- elementwise
        // Dimensions one launch addresses (after merging contiguous modes), inputs per launch.
        inline constexpr int kEwMaxDims   = 8;
        inline constexpr int kEwMaxInputs = 3;
        // Threads per workgroup.
        inline constexpr int kEwBlock = 256;
        // Tile edge of the tiled kernel, in elements, by compute type.
        inline constexpr int kEwTileF32 = 64;
        inline constexpr int kEwTileF64 = 32;

        // The kernel argument: one block passed by value. Dimension 0 is the output's fastest.
        struct EwArgs
        {
            void const* in[kEwMaxInputs] = {};
            void*       out              = nullptr;
            // The scales of the inputs (alpha, beta, gamma in the operation's slots), as the
            // host read them; set at execution.
            double  scale[kEwMaxInputs] = {};
            int64_t n                   = 0; // output elements
            int64_t extent[kEwMaxDims]  = {};
            // stride[i][d]: input i (0 .. nin - 1), then the output at index kEwMaxInputs
            int64_t stride[kEwMaxInputs + 1][kEwMaxDims] = {};
            // floor(x / extent[d]) == umulhi(x, magic[d]) >> shift[d] for x < 2^31 (32-bit
            // indexing only; magic 0 for an extent of 1)
            uint32_t magic[kEwMaxDims] = {};
            uint32_t shift[kEwMaxDims] = {};
            int32_t  rank              = 0;
            int32_t  nin               = 0;
            // hiptensorDataType_t of each input and of the output
            int32_t inType[kEwMaxInputs] = {};
            int32_t outType              = 0;
            // hiptensorOperator_t: the unary operator of each input, the binary operators
            int32_t unaryOp[kEwMaxInputs] = {};
            int32_t opAB                  = 0;
            int32_t opABC                 = 0;

            // The tiled kernel only: the tile's dimensions (A: the output's fastest, B: the
            // staged inputs' fastest), the inputs read through LDS (bit i: input i, contiguous
            // along B), the tiles along A and B, and the other dimensions, which index the
            // workgroups past the tiles of one plane.
            int32_t dimA                 = 0;
            int32_t dimB                 = 0;
            int32_t stagedMask           = 0;
            int32_t nbatch               = 0;
            int32_t batchDim[kEwMaxDims] = {};
            int64_t tilesA               = 0;
            int64_t tilesB               = 0;
        };

        // ----------------------------------------------------------------------- reduction
        // Kept and reduced dimensions one launch addresses (after merging contiguous modes).
        inline constexpr int kRedMaxDims = 8;
        // Threads per workgroup.
        inline constexpr int kRedBlock = 256;

        struct ReduceArgs
        {
            void const* A    = nullptr;
            void const* C    = nullptr;
            void*       D    = nullptr;
            void*       work = nullptr; // split > 1: split * nOut partial results
            // the scales, as the host read them; set at execution
            double  alpha = 0;
            double  beta  = 0;
            int64_t nOut  = 0; // D's elements
            int64_t nRed  = 0; // reduced elements per output
            // kept dimensions (D's fastest first): extents and the strides of A, C and D
            int64_t keptExtent[kRedMaxDims]  = {};
            int64_t keptStrideA[kRedMaxDims] = {};
            int64_t keptStrideC[kRedMaxDims] = {};
            int64_t keptStrideD[kRedMaxDims] = {};
            // reduced dimensions (A's fastest first): extents and A's strides
            int64_t redExtent[kRedMaxDims]  = {};
            int64_t redStrideA[kRedMaxDims] = {};
            // floor(x / extent) == umulhi(x, magic) >> shift for x < 2^31 (32-bit indexing
            // only; magic 0 for an extent of 1)
            uint32_t keptMagic[kRedMaxDims] = {};
            uint32_t keptShift[kRedMaxDims] = {};
            uint32_t redMagic[kRedMaxDims]  = {};
            uint32_t redShift[kRedMaxDims]  = {};
            int32_t  keptRank               = 0;
            int32_t  redRank                = 0;
            // hiptensorDataType_t of A, C and D; hiptensorOperator_t of opA, opC, opReduce
            int32_t typeA    = 0;
            int32_t typeC    = 0;
            int32_t typeD    = 0;
            int32_t opA      = 0;
            int32_t opC      = 0;
            int32_t opReduce = 0;
            // threads per output (1 to 32, a power of two), outputs per workgroup
            int32_t group          = 1;
            int32_t groupsPerBlock = kRedBlock;
            // slices of the reduced elements, and the elements per slice
            int32_t split    = 1;
            int64_t sliceLen = 0;
        };

        // ------------------------------------------------------------ direct contraction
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

        // ------------------------------------------------------------------------ GEMM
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

    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_KE_ARGS_HPP
