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

// Regression test for ROCM-37668
//
// Bug: fill_fragment did not compile for cooperative fragments, e.g.,
//      fragment<matrix_a, 64, 64, 16, float16_t, row_major, coop_row_major_2d<256, 1>>
//      on gfx942: "Broadcast input and fragment access types do not match". The
//      broadcast vector held the elements of the whole block, but a cooperative
//      fragment holds only the share of one wave (the elements of the block divided by
//      the wave count of the scheduler).
// Fix: IOConfig divides the size of the broadcast vector by the wave count of the
//      scheduler, like the fragment does. Fragments that are not cooperative have a wave
//      count of 1, so they are unchanged.
//
// Each case fills a cooperative fragment, then:
// - compares it with the fragment cooperatively loaded from a matrix of the fill value.
//   The padding of matrix_a and matrix_b is 0 after a load, so it must be 0 after a fill
//   too (ROCM-37586), e.g., for 128x128x6 f16, which pads K to 8.
// - stores it. Each element of the tile must hold the value. The memory around the tile,
//   a gap after each row or column and a tail after the tile, must keep a sentinel.
//
// The waves of the thread block cooperate in one group (coop_row_major_2d), or in two
// groups (coop_row_slice_2d and coop_col_slice_2d) which fill their own fragment. Each
// group stores to its own tile, so that the groups do not write to the same memory.
// The thread block size is a multiple of the wave size of the device; the schedulers use
// the wave size of the device pass.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace
{
    using namespace rocwmma;

    constexpr uint32_t WaveSize = Constants::AMDGCN_WAVE_SIZE;

    enum class Schedule
    {
        Row2d, // All waves in one group
        RowSlice, // Two groups of waves, side by side in x
        ColSlice, // Two groups of waves, one above the other in y
    };

    template <Schedule S, uint32_t Waves>
    struct CoopSchedule;

    // 1 x Waves waves (x, y): one group.
    template <uint32_t Waves>
    struct CoopSchedule<Schedule::Row2d, Waves>
    {
        using Scheduler = fragment_scheduler::coop_row_major_2d<WaveSize, Waves>;

        static constexpr uint32_t Groups = 1u;
        static char const*        name()
        {
            return "coop_row_major_2d";
        }
        static dim3 block(uint32_t warpSize)
        {
            return dim3(warpSize, Waves);
        }
        __device__ static uint32_t group()
        {
            return 0u;
        }
    };

    // 2 x Waves waves (x, y): the waves with the same x cooperate.
    template <uint32_t Waves>
    struct CoopSchedule<Schedule::RowSlice, Waves>
    {
        using Scheduler = fragment_scheduler::coop_row_slice_2d<2u * WaveSize, Waves>;

        static constexpr uint32_t Groups = 2u;
        static char const*        name()
        {
            return "coop_row_slice_2d";
        }
        static dim3 block(uint32_t warpSize)
        {
            return dim3(2u * warpSize, Waves);
        }
        __device__ static uint32_t group()
        {
            return threadIdx.x / WaveSize;
        }
    };

    // Waves x 2 waves (x, y): the waves with the same y cooperate.
    template <uint32_t Waves>
    struct CoopSchedule<Schedule::ColSlice, Waves>
    {
        using Scheduler = fragment_scheduler::coop_col_slice_2d<Waves * WaveSize, 2u>;

        static constexpr uint32_t Groups = 2u;
        static char const*        name()
        {
            return "coop_col_slice_2d";
        }
        static dim3 block(uint32_t warpSize)
        {
            return dim3(Waves * warpSize, 2u);
        }
        __device__ static uint32_t group()
        {
            return threadIdx.y;
        }
    };

    // Rows and columns of the matrix_a (M x K), matrix_b (K x N) or accumulator (M x N) data.
    template <typename MatrixT, uint32_t M, uint32_t N, uint32_t K>
    constexpr uint32_t rows()
    {
        return is_same_v<MatrixT, matrix_b> ? K : M;
    }

    template <typename MatrixT, uint32_t M, uint32_t N, uint32_t K>
    constexpr uint32_t cols()
    {
        return is_same_v<MatrixT, matrix_a> ? K : N;
    }

    // Memory layout of the data. Fragments without a data layout (void) are loaded and stored
    // in the layout of the fragment fill_fragment fills them through: row_major for
    // matrix_a and the accumulator, col_major for matrix_b.
    template <typename MatrixT, typename LayoutT>
    constexpr layout_t memLayout()
    {
        if constexpr(is_same_v<LayoutT, void>)
        {
            return is_same_v<MatrixT, matrix_b> ? mem_col_major : mem_row_major;
        }
        else
        {
            return is_same_v<LayoutT, row_major> ? mem_row_major : mem_col_major;
        }
    }

    enum Status : uint32_t
    {
        NotSupported = 0u, // The device pass of the current target has no code for the case
        Ran          = 1u,
    };

    struct Result
    {
        uint32_t status;
        uint32_t mismatches;
        uint32_t zeros;
    };

    // Fills a cooperative fragment and loads the same fragment from a matrix of the value.
    // Counts the elements that differ, including the padding, and the zeros of the loaded
    // fragment, which are its padding. Then stores the filled fragment to the tile of the
    // group of the wave.
    template <typename MatrixT,
              typename DataT,
              uint32_t M,
              uint32_t N,
              uint32_t K,
              typename LayoutT,
              Schedule S,
              uint32_t Waves>
    __global__ void coopFillKernel(
        DataT value, DataT const* in, DataT* out, uint32_t ld, uint32_t tileSize, Result* result)
    {
        if constexpr((bool)ROCWMMA_DEVICE_COMPILE)
        {
            using Sched = CoopSchedule<S, Waves>;
            using FragT = fragment<MatrixT, M, N, K, DataT, LayoutT, typename Sched::Scheduler>;

            FragT filled;
            FragT loaded;
            fill_fragment(filled, value);
            if constexpr(is_same_v<LayoutT, void>)
            {
                load_matrix_sync(loaded, in, ld, memLayout<MatrixT, LayoutT>());
            }
            else
            {
                load_matrix_sync(loaded, in, ld);
            }

            uint32_t mismatches = 0u;
            uint32_t zeros      = 0u;
            for(uint32_t i = 0u; i < filled.num_elements; ++i)
            {
                mismatches += filled.x[i] != loaded.x[i] ? 1u : 0u;
                zeros += loaded.x[i] == static_cast<DataT>(0) ? 1u : 0u;
            }
            atomicAdd(&result->mismatches, mismatches);
            atomicAdd(&result->zeros, zeros);

            DataT* tile = out + Sched::group() * tileSize;
            if constexpr(is_same_v<LayoutT, void>)
            {
                store_matrix_sync(tile, filled, ld, memLayout<MatrixT, LayoutT>());
            }
            else
            {
                store_matrix_sync(tile, filled, ld);
            }

            if(threadIdx.x == 0u && threadIdx.y == 0u)
            {
                result->status = Ran;
            }
        }
    }

    template <typename T>
    struct DeviceBuffer
    {
        explicit DeviceBuffer(std::vector<T> const& host)
            : size(host.size())
        {
            if(hipMalloc(&ptr, size * sizeof(T)) != hipSuccess
               || hipMemcpy(ptr, host.data(), size * sizeof(T), hipMemcpyHostToDevice)
                      != hipSuccess)
            {
                ADD_FAILURE() << "device allocation or copy failed";
            }
        }
        ~DeviceBuffer()
        {
            EXPECT_EQ(hipFree(ptr), hipSuccess);
        }
        std::vector<T> read() const
        {
            std::vector<T> host(size);
            EXPECT_EQ(hipMemcpy(host.data(), ptr, size * sizeof(T), hipMemcpyDeviceToHost),
                      hipSuccess);
            return host;
        }

        T*     ptr = nullptr;
        size_t size;
    };

    template <typename MatrixT>
    char const* matrixName()
    {
        return is_same_v<MatrixT, matrix_a>   ? "matrix_a"
               : is_same_v<MatrixT, matrix_b> ? "matrix_b"
                                              : "accumulator";
    }

    template <typename LayoutT>
    char const* layoutName()
    {
        return is_same_v<LayoutT, row_major>   ? "row_major"
               : is_same_v<LayoutT, col_major> ? "col_major"
                                               : "void";
    }

    class Rocm37668CoopFill : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            int count = 0;
            if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
                GTEST_SKIP() << "no ROCm-capable device";
            ASSERT_EQ(hipDeviceGetAttribute(&mWarpSize, hipDeviceAttributeWarpSize, 0), hipSuccess);
        }

        // Skip the test if the device supports none of its cases.
        void skipIfNoneRan()
        {
            if(mCasesRan == 0u)
            {
                GTEST_SKIP() << "no case of this test is supported on this device";
            }
        }

        template <typename MatrixT,
                  typename DataT,
                  uint32_t M,
                  uint32_t N,
                  uint32_t K,
                  typename LayoutT,
                  Schedule S,
                  uint32_t Waves>
        void runCase(float value, bool padded)
        {
            using Sched = CoopSchedule<S, Waves>;

            constexpr uint32_t Rows   = rows<MatrixT, M, N, K>();
            constexpr uint32_t Cols   = cols<MatrixT, M, N, K>();
            constexpr bool     RowMem = memLayout<MatrixT, LayoutT>() == mem_row_major;

            // Each row (row major) or column (col major) has a gap of at least MinGap
            // elements after it, and the data a tail after the last tile. The loads and
            // stores access up to 16 bytes at a time and need that alignment, so the
            // leading dimension is a multiple of 16 bytes.
            constexpr uint32_t MinGap = 3u;
            constexpr uint32_t Tail   = 64u;
            constexpr uint32_t Align  = 16u / sizeof(DataT);
            constexpr uint32_t Ld = ((RowMem ? Cols : Rows) + MinGap + Align - 1u) / Align * Align;
            constexpr uint32_t TileSize = (RowMem ? Rows : Cols) * Ld;

            auto const index = [](uint32_t row, uint32_t col) {
                return RowMem ? row * Ld + col : col * Ld + row;
            };

            DataT const garbage  = static_cast<DataT>(37.0f);
            DataT const sentinel = static_cast<DataT>(-77.0f);

            // The load must read the value and not the garbage around it.
            std::vector<DataT> in(TileSize + Tail, garbage);
            for(uint32_t i = 0; i < Rows; ++i)
                for(uint32_t j = 0; j < Cols; ++j)
                    in[index(i, j)] = static_cast<DataT>(value);

            DeviceBuffer<DataT> devIn(in);
            DeviceBuffer<DataT> devOut(
                std::vector<DataT>(Sched::Groups * TileSize + Tail, sentinel));
            DeviceBuffer<Result> devResult(std::vector<Result>{{NotSupported, 0u, 0u}});

            hipLaunchKernelGGL((coopFillKernel<MatrixT, DataT, M, N, K, LayoutT, S, Waves>),
                               dim3(1),
                               Sched::block(mWarpSize),
                               0,
                               0,
                               static_cast<DataT>(value),
                               static_cast<DataT const*>(devIn.ptr),
                               devOut.ptr,
                               Ld,
                               TileSize,
                               devResult.ptr);
            ASSERT_EQ(hipGetLastError(), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

            std::string const name = std::string(matrixName<MatrixT>()) + " " + std::to_string(M)
                                     + "x" + std::to_string(N) + "x" + std::to_string(K) + " "
                                     + layoutName<LayoutT>() + " " + Sched::name() + " "
                                     + std::to_string(Waves) + " waves";

            Result const result = devResult.read()[0];
            if(result.status != Ran)
            {
                // Skip only this case: the other cases of the test still run and count.
                std::cout << name << " is not supported on this device\n";
                return;
            }
            ++mCasesRan;

            EXPECT_EQ(result.mismatches, 0u)
                << name << ": elements of the filled fragment differ from the loaded fragment";
            // The loaded zeros are the padding. Check that the padded sizes are still padded,
            // so the test checks the padding.
            if(padded)
            {
                EXPECT_GT(result.zeros, 0u) << name << " is not padded";
            }
            else
            {
                EXPECT_EQ(result.zeros, 0u) << name << " is padded";
            }

            std::vector<DataT> const stored = devOut.read();
            std::vector<bool>        inTile(stored.size(), false);
            uint32_t                 errors = 0u;
            for(uint32_t group = 0; group < Sched::Groups; ++group)
                for(uint32_t i = 0; i < Rows; ++i)
                    for(uint32_t j = 0; j < Cols; ++j)
                    {
                        size_t const idx = group * TileSize + index(i, j);
                        inTile[idx]      = true;
                        if(double(stored[idx]) != double(value) && errors++ < 8u)
                        {
                            ADD_FAILURE()
                                << name << " group " << group << ": row=" << i << ", col=" << j
                                << ": " << double(stored[idx]) << " != " << value;
                        }
                    }
            for(size_t idx = 0; idx < stored.size(); ++idx)
                if(!inTile[idx] && double(stored[idx]) != double(sentinel) && errors++ < 8u)
                {
                    ADD_FAILURE() << name << " wrote outside the tiles at offset " << idx;
                }
            EXPECT_EQ(errors, 0u) << name;
        }

        // Runs the case with each scheduler and wave count.
        template <typename MatrixT,
                  typename DataT,
                  uint32_t M,
                  uint32_t N,
                  uint32_t K,
                  typename LayoutT,
                  uint32_t... Waves>
        void runSchedules(float value, bool padded)
        {
            (runCase<MatrixT, DataT, M, N, K, LayoutT, Schedule::Row2d, Waves>(value, padded), ...);
            (runCase<MatrixT, DataT, M, N, K, LayoutT, Schedule::RowSlice, Waves>(value, padded),
             ...);
            (runCase<MatrixT, DataT, M, N, K, LayoutT, Schedule::ColSlice, Waves>(value, padded),
             ...);
        }

        // Runs the cases of matrix_a or matrix_b.
        template <typename MatrixT>
        void runOperand(float value)
        {
            // Not padded
            runSchedules<MatrixT, float16_t, 64, 64, 16, row_major, 2, 4>(value, false);
            runCase<MatrixT, float16_t, 64, 64, 16, col_major, Schedule::Row2d, 4>(value, false);
            runCase<MatrixT, float16_t, 64, 64, 16, void, Schedule::Row2d, 4>(value, false);
            // K padded to 8. The waves split K, and in wave64 a K of 8 is too small to split
            // among 4 waves (KPerThread is 0), so the padded sizes use 2 waves. Smaller M and N
            // have too few registers for 2 waves in wave32, and 64x64 is not padded in wave64.
            runSchedules<MatrixT, float16_t, 128, 128, 6, row_major, 2>(value, true);
            runSchedules<MatrixT, float16_t, 128, 128, 6, col_major, 2>(value, true);
            runCase<MatrixT, float16_t, 128, 128, 6, void, Schedule::Row2d, 2>(value, true);
        }

    private:
        int      mWarpSize = 0;
        uint32_t mCasesRan = 0u;
    };
}

TEST_F(Rocm37668CoopFill, MatrixA)
{
    runOperand<matrix_a>(2.0f);
    skipIfNoneRan();
}

TEST_F(Rocm37668CoopFill, MatrixB)
{
    runOperand<matrix_b>(3.0f);
    skipIfNoneRan();
}

TEST_F(Rocm37668CoopFill, Accumulator)
{
    runSchedules<accumulator, float16_t, 64, 64, 16, row_major, 2, 4>(2.0f, false);
    runCase<accumulator, float16_t, 64, 64, 16, col_major, Schedule::Row2d, 4>(2.0f, false);
    runCase<accumulator, float16_t, 64, 64, 16, void, Schedule::Row2d, 4>(2.0f, false);
    runCase<accumulator, float32_t, 64, 64, 16, row_major, Schedule::Row2d, 4>(1.5f, false);
    skipIfNoneRan();
}
