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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

// Regression test for ROCM-36470
//
// Bug: fragment_scheduler::single<TBlockX, TBlockY, WaveIdx> numbered the waves
//      as y * WavesY + x instead of y * WavesX + x, where (x, y) is the wave
//      coordinate. Only grids with WavesX == WavesY or WavesY == 1 were numbered
//      correctly. Otherwise no wave was selected for some WaveIdx, e.g.,
//      single<64, 2, 1> in wave64, and two waves were selected for others,
//      e.g., single<256, 2, 2> selected waves 2 and 4.
// Fix: single<> numbers the waves in hardware order, the flat thread id divided
//      by the wave size: threadIdx.x / WaveSize + threadIdx.y * TBlockX / WaveSize.
//
// Each wave loads the tile with single<> and stores it to its own output tile,
// so exactly the tile of wave WaveIdx must be written.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <cstdint>
#include <cstring>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "hip_device.hpp"

namespace
{
    using namespace rocwmma;

    constexpr uint32_t TileSize = 16u * 16u;

    template <uint32_t WavesX, uint32_t WavesY, uint32_t WaveIdx>
    __global__ void singleWaveIdx(float16_t const* in, float16_t* out)
    {
#if ROCWMMA_BLOCK_DIM_16_SUPPORTED
        constexpr uint32_t TBlockX  = WavesX * Constants::AMDGCN_WAVE_SIZE;
        using Scheduler             = fragment_scheduler::single<TBlockX, WavesY, WaveIdx>;
        constexpr uint32_t WaveSize = Constants::AMDGCN_WAVE_SIZE;

        // Hardware wave id: the flat thread id divided by the wave size
        uint32_t waveId = (threadIdx.y * TBlockX + threadIdx.x) / WaveSize;

        fragment<matrix_a, 16, 16, 16, float16_t, row_major, Scheduler> frag;
        fill_fragment(frag, float16_t(0));
        load_matrix_sync(frag, in, 16u);
        store_matrix_sync(out + waveId * TileSize, frag, 16u);
#endif
    }

    struct SingleCase
    {
        uint32_t wavesX;
        uint32_t wavesY;
        uint32_t waveIdx;
        void (*kernel)(float16_t const*, float16_t*);
    };

    std::string caseName(SingleCase const& c)
    {
        return "Waves" + std::to_string(c.wavesX) + "x" + std::to_string(c.wavesY) + "_WaveIdx"
               + std::to_string(c.waveIdx);
    }

    void PrintTo(SingleCase const& c, std::ostream* os)
    {
        *os << caseName(c);
    }

    template <uint32_t WavesX, uint32_t WavesY, uint32_t... WaveIdx>
    void addGrid(std::vector<SingleCase>& cases, std::integer_sequence<uint32_t, WaveIdx...>)
    {
        (cases.push_back({WavesX, WavesY, WaveIdx, singleWaveIdx<WavesX, WavesY, WaveIdx>}), ...);
    }

    template <uint32_t WavesX, uint32_t WavesY>
    void addGrid(std::vector<SingleCase>& cases)
    {
        addGrid<WavesX, WavesY>(cases, std::make_integer_sequence<uint32_t, WavesX * WavesY>{});
    }

    std::vector<SingleCase> singleCases()
    {
        // Every WaveIdx of each wave grid (WavesX x WavesY). The reported cases are
        // single<32, 2, 1> and single<128, 2, 2> in wave32, i.e. 1x2 and 4x2 waves,
        // which are single<64, 2, 1> and single<256, 2, 2> in wave64.
        std::vector<SingleCase> cases;
        addGrid<1u, 2u>(cases);
        addGrid<2u, 1u>(cases);
        addGrid<2u, 2u>(cases);
        addGrid<1u, 4u>(cases);
        addGrid<4u, 2u>(cases);
        addGrid<2u, 4u>(cases);
        return cases;
    }

    class SingleScheduler : public ::testing::TestWithParam<SingleCase>
    {
    };

    TEST_P(SingleScheduler, OnlyWaveIdxParticipates)
    {
        auto& c      = GetParam();
        auto& device = HipDevice::instance();
        if(device->getGcnArch() == HipDevice::UNSUPPORTED_ARCH)
        {
            GTEST_SKIP() << "unsupported host device";
        }

        uint32_t const waveCount = c.wavesX * c.wavesY;

        std::vector<float16_t> input(TileSize);
        for(uint32_t i = 0; i < TileSize; ++i)
        {
            input[i] = float16_t(float(i + 1u));
        }

        float16_t* in  = nullptr;
        float16_t* out = nullptr;
        ASSERT_EQ(hipMalloc(&in, TileSize * sizeof(float16_t)), hipSuccess);
        ASSERT_EQ(hipMalloc(&out, waveCount * TileSize * sizeof(float16_t)), hipSuccess);
        ASSERT_EQ(hipMemcpy(in, input.data(), TileSize * sizeof(float16_t), hipMemcpyHostToDevice),
                  hipSuccess);
        // 0xFFFF is a NaN, which the input does not contain
        ASSERT_EQ(hipMemset(out, 0xFF, waveCount * TileSize * sizeof(float16_t)), hipSuccess);

        hipLaunchKernelGGL(
            c.kernel, dim3(1), dim3(c.wavesX * device->warpSize(), c.wavesY), 0, 0, in, out);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<uint16_t> output(waveCount * TileSize);
        ASSERT_EQ(hipMemcpy(output.data(),
                            out,
                            waveCount * TileSize * sizeof(float16_t),
                            hipMemcpyDeviceToHost),
                  hipSuccess);

        std::vector<uint16_t> expected(TileSize);
        std::memcpy(expected.data(), input.data(), TileSize * sizeof(float16_t));

        std::vector<uint32_t> writers;
        for(uint32_t wave = 0; wave < waveCount; ++wave)
        {
            bool     written = false;
            uint32_t errors  = 0u;
            for(uint32_t i = 0; i < TileSize; ++i)
            {
                uint16_t got = output[wave * TileSize + i];
                written |= got != 0xFFFFu;
                errors += got != expected[i];
            }
            if(written)
            {
                writers.push_back(wave);
            }
            if(wave == c.waveIdx)
            {
                EXPECT_EQ(errors, 0u) << "wave " << wave << " stored a wrong tile";
            }
        }
        EXPECT_EQ(writers, std::vector<uint32_t>{c.waveIdx})
            << "waves that stored their tile, expected only wave " << c.waveIdx;

        EXPECT_EQ(hipFree(in), hipSuccess);
        EXPECT_EQ(hipFree(out), hipSuccess);
    }

    INSTANTIATE_TEST_SUITE_P(Rocm36470,
                             SingleScheduler,
                             ::testing::ValuesIn(singleCases()),
                             [](auto const& info) { return caseName(info.param); });

} // namespace
