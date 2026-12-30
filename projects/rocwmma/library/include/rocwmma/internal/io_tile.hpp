/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2021-2025 Advanced Micro Devices, Inc. All rights reserved.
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
#ifndef ROCWMMA_IO_TILE_HPP
#define ROCWMMA_IO_TILE_HPP

#include "constants.hpp"
#include "utility/algorithm.hpp"
#include "utility/math.hpp"

namespace rocwmma
{
    //! @struct IOTile
    //! @brief Definition of fragment tiling quantization.
    //! @tparam FragM Fragment M dimension
    //! @tparam FragN Fragment N dimension
    //! @tparam FragK Fragment K dimension
    //! @tparam DataT data type
    template <uint32_t FragM, uint32_t FragN, uint32_t FragK, typename DataT>
    struct IOTile
    {
    private:
        // Note: ALL of the mma implementations have support for minimum 1 packed register for each input A and B.
        // The goal here is to pad out fragments to sizes that are conducive to mma.
        // BlockM and BlockN are multiples of the base block size (hardware defined), and BlockK fills
        // at least one packed register per thread. All three are powers of 2, so that the register
        // count of every fragment is a power of 2. Dimensions that already meet these rules are kept.
        static constexpr uint32_t MinBlockDim          = 16u;
        static constexpr uint32_t MinElementsPerThread = ceil_div(sizeof(float), sizeof(DataT));
        static constexpr uint32_t MinElementsPerFrag
            = Constants::AMDGCN_WAVE_SIZE * MinElementsPerThread;

        // Interleaved layouts decompose fragments into mma blocks of MinBlockDim in M and N
        // (see MmaDimSelector), so FragK must also fill one packed register per thread
        // at MinBlockDim. E.g., 32x32x4 f16 in wave64 decomposes into 16x16x4 blocks, which
        // need padding to 16x16x8.
        // Exception: WaveSize x WaveSize is the register file geometry (see ApplyRegisterFile),
        // which reinterprets the registers of other fragments and must keep its size.
        static constexpr bool IsRegisterFileDim
            = (FragM == Constants::AMDGCN_WAVE_SIZE) && (FragN == Constants::AMDGCN_WAVE_SIZE);
        static constexpr uint32_t MinKDimBlock
            = IsRegisterFileDim ? MinElementsPerThread : MinElementsPerFrag / MinBlockDim;

        // M and N are padded the same way for every DataT, so that matrix_a, matrix_b
        // and the accumulator of one mma agree on the padded geometry.
        // E.g., 12 pads to 16, 24 to 32 and 48 to 64.
        static constexpr uint32_t PadBlockM = next_pow2(next_multiple(FragM, MinBlockDim));
        static constexpr uint32_t PadBlockN = next_pow2(next_multiple(FragN, MinBlockDim));

        static constexpr uint32_t MinKDimM
            = max(MinElementsPerThread, MinElementsPerFrag / PadBlockM);
        static constexpr uint32_t MinKDimN
            = max(MinElementsPerThread, MinElementsPerFrag / PadBlockN);
        static constexpr uint32_t MinKDim = max(max(MinKDimM, MinKDimN), MinKDimBlock);

        // E.g., f16 in wave64 has MinKDim 8 at 16 x 16, so K 4 pads to 8 and K 12 to 16.
        static constexpr uint32_t PadBlockK = next_pow2(next_multiple(FragK, MinKDim));

    public:
        static constexpr uint32_t BlockM = PadBlockM;
        static constexpr uint32_t BlockN = PadBlockN;
        static constexpr uint32_t BlockK = PadBlockK;
    };

} // namespace rocwmma

#endif // ROCWMMA_IO_TILE_HPP
