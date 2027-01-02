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

// Regression test for ROCM-36483
//
// Bug: The docs say that fragments smaller than the supported block sizes are padded, but many
//      sizes failed to compile, e.g., 12x16x16, 8x16x16, 16x16x12 and 48x16x16 f16 on gfx12.
//      IOTile only padded when a register count check failed, kept sizes that are not powers
//      of 2 (48, K 12), and could pad matrix_a, matrix_b and the accumulator differently when
//      their data types differ.
// Fix: IOTile pads M and N to a power of 2 multiple of 16 for every data type, and K to a power
//      of 2 that fills at least one register per thread. Sizes that are already valid keep
//      their size. The mapping of a fragment (GetMappingUtil_t) uses the requested fragment
//      size, not the padded size, so a matrix tiled with padded fragments has no gaps.
//
// The compile-time checks on IOTile and the mapping run in every pass. The device tests compare
// load_matrix_sync, mma_sync and store_matrix_sync against a CPU reference, and copy a matrix
// tiled with padded fragments through their mapping. The memory around each fragment or matrix
// holds values that must not be read or written.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace
{
    using namespace rocwmma;

    // Padding rules: M and N pad to a power of 2 multiple of 16, the same for every data type,
    // and K pads to a power of 2. Valid sizes are kept.
    template <uint32_t M, uint32_t N, uint32_t K, typename DataT>
    constexpr bool checkTile()
    {
        using Tile = IOTile<M, N, K, DataT>;
        using Acc  = IOTile<M, N, K, float32_t>;

        constexpr auto validDim = [](uint32_t x) { return x % 16u == 0u && is_pow2(x); };

        return is_pow2(Tile::BlockM) && Tile::BlockM % 16u == 0u && Tile::BlockM >= M
               && (!validDim(M) || Tile::BlockM == M) && is_pow2(Tile::BlockN)
               && Tile::BlockN % 16u == 0u && Tile::BlockN >= N
               && (!validDim(N) || Tile::BlockN == N) && is_pow2(Tile::BlockK) && Tile::BlockK >= K
               && Tile::BlockM == Acc::BlockM && Tile::BlockN == Acc::BlockN;
    }

    template <typename DataT, uint32_t M, uint32_t N, uint32_t... Ks>
    constexpr bool checkTilesK()
    {
        return (... && checkTile<M, N, Ks, DataT>());
    }

    template <typename DataT, uint32_t M, uint32_t... Ns>
    constexpr bool checkTilesN()
    {
        return (... && checkTilesK<DataT, M, Ns, 1u, 3u, 4u, 7u, 12u, 16u, 24u, 32u, 48u>());
    }

    template <typename DataT, uint32_t... Ms>
    constexpr bool checkTilesM()
    {
        return (... && checkTilesN<DataT, Ms, 1u, 3u, 8u, 12u, 16u, 24u, 48u, 64u, 96u>());
    }

    template <typename DataT>
    constexpr bool checkTiles()
    {
        return checkTilesM<DataT, 1u, 2u, 5u, 8u, 12u, 16u, 24u, 32u, 48u, 64u, 128u>();
    }

    static_assert(checkTiles<float16_t>());
    static_assert(checkTiles<float32_t>());
    static_assert(checkTiles<int8_t>());
    static_assert(checkTiles<float64_t>());

    template <uint32_t M, uint32_t N, uint32_t K, typename DataT>
    constexpr bool tileIs(uint32_t blockM, uint32_t blockN, uint32_t blockK)
    {
        using Tile = IOTile<M, N, K, DataT>;
        return Tile::BlockM == blockM && Tile::BlockN == blockN && Tile::BlockK == blockK;
    }

    // Sizes from the report, which failed to compile before the fix
    static_assert(tileIs<12u, 16u, 16u, float16_t>(16u, 16u, 16u));
    static_assert(tileIs<8u, 16u, 16u, float16_t>(16u, 16u, 16u));
    static_assert(tileIs<16u, 16u, 12u, float16_t>(16u, 16u, 16u));
    static_assert(tileIs<16u, 16u, 24u, float16_t>(16u, 16u, 32u));
    static_assert(tileIs<48u, 16u, 16u, float16_t>(64u, 16u, 16u));
    static_assert(tileIs<3u, 5u, 7u, float16_t>(16u, 16u, 8u));
    // Unchanged by the fix
    static_assert(tileIs<16u, 16u, 16u, float16_t>(16u, 16u, 16u));
    static_assert(tileIs<32u, 64u, 32u, float16_t>(32u, 64u, 32u));
    static_assert(tileIs<16u, 16u, 12u, float32_t>(16u, 16u, 16u));

    // Rows and columns of a fragment in memory: matrix_a is M x K, matrix_b is K x N and the
    // accumulator is M x N.
    template <typename MatrixT, uint32_t M, uint32_t N, uint32_t K>
    constexpr uint32_t fragRows()
    {
        return is_same_v<MatrixT, matrix_b> ? K : M;
    }

    template <typename MatrixT, uint32_t M, uint32_t N, uint32_t K>
    constexpr uint32_t fragCols()
    {
        return is_same_v<MatrixT, matrix_a> ? K : N;
    }

    // The mapping of a fragment advances by the requested fragment size, also when it is padded.
    template <typename MatrixT,
              uint32_t M,
              uint32_t N,
              uint32_t K,
              typename DataT,
              typename LayoutT>
    constexpr bool mapsFragmentSize()
    {
        using Frag = fragment<MatrixT, M, N, K, DataT, LayoutT>;
        return is_same_v<GetMappingUtil_t<Frag>,
                         MappingUtil<fragRows<MatrixT, M, N, K>(),
                                     fragCols<MatrixT, M, N, K>(),
                                     DataT,
                                     LayoutT>>;
    }

    static_assert(mapsFragmentSize<accumulator, 32u, 8u, 32u, float32_t, row_major>());
    static_assert(mapsFragmentSize<accumulator, 12u, 24u, 16u, float32_t, col_major>());
    static_assert(mapsFragmentSize<matrix_a, 24u, 16u, 12u, float16_t, row_major>());
    static_assert(mapsFragmentSize<matrix_b, 16u, 8u, 24u, float16_t, col_major>());
    static_assert(mapsFragmentSize<matrix_a, 16u, 16u, 16u, float16_t, row_major>());

    // Whether the device pass of the current target has the operand type.
    template <typename InputT>
    constexpr bool isTypeVisible()
    {
        if constexpr(is_same_v<InputT, float8_t> || is_same_v<InputT, bfloat8_t>)
        {
            return (bool)ROCWMMA_FP8;
        }
        else if constexpr(is_same_v<InputT, float8_fnuz_t> || is_same_v<InputT, bfloat8_fnuz_t>)
        {
            return (bool)ROCWMMA_FP8_FNUZ;
        }
        else
        {
            return true;
        }
    }

    // Whether the current target implements the operand types, tested with a fragment that
    // needs no padding. Every size of a supported type must then compile.
    template <typename InputT, typename ComputeT>
    constexpr bool isTypeSupported()
    {
        if constexpr(ROCWMMA_DEVICE_COMPILE && isTypeVisible<InputT>())
        {
            using FragA = fragment<matrix_a, 16u, 16u, 64u, InputT, row_major>;
            using FragB = fragment<matrix_b, 16u, 16u, 64u, InputT, col_major>;
            using FragC = fragment<accumulator, 16u, 16u, 64u, ComputeT>;
            using Mma   = typename MmaConfig<FragA, FragB, FragC, FragC>::Mma;
            return MmaTraits<typename Mma::SelectedOp>::is_supported;
        }
        else
        {
            return false;
        }
    }

    // A leading dimension with a gap of at least 3 elements after the given size, rounded up to
    // a multiple of 16 bytes: the widest loads and stores access 16 bytes and need that alignment.
    template <typename DataT>
    constexpr uint32_t leadingDim(uint32_t size)
    {
        constexpr uint32_t MinGap = 3u;
        constexpr uint32_t Align  = 16u / sizeof(DataT);
        return (size + MinGap + Align - 1u) / Align * Align;
    }

    template <typename LayoutT>
    constexpr uint32_t index(uint32_t row, uint32_t col, uint32_t ld)
    {
        return is_same_v<LayoutT, row_major> ? row * ld + col : col * ld + row;
    }

    // D = A x B + C, in place in C. A is M x K, B is K x N, C and D are M x N.
    // One lane sets ran if the current target supports the operand types.
    template <typename InputT,
              typename ComputeT,
              uint32_t M,
              uint32_t N,
              uint32_t K,
              typename LayoutA,
              typename LayoutB>
    __global__ void mmaKernel(InputT const* a,
                              uint32_t      lda,
                              InputT const* b,
                              uint32_t      ldb,
                              ComputeT*     c,
                              uint32_t      ldc,
                              layout_t      layoutC,
                              uint32_t*     ran)
    {
        if constexpr(isTypeSupported<InputT, ComputeT>())
        {
            fragment<matrix_a, M, N, K, InputT, LayoutA> fragA;
            fragment<matrix_b, M, N, K, InputT, LayoutB> fragB;
            fragment<accumulator, M, N, K, ComputeT>     fragC;
            load_matrix_sync(fragA, a, lda);
            load_matrix_sync(fragB, b, ldb);
            load_matrix_sync(fragC, c, ldc, layoutC);
            mma_sync(fragC, fragA, fragB, fragC);
            store_matrix_sync(c, fragC, ldc, layoutC);
            if(threadIdx.x == 0u)
            {
                *ran = 1u;
            }
        }
    }

    // Each wave copies the tile of its block, addressed with the mapping of the fragment.
    template <typename MatrixT,
              uint32_t M,
              uint32_t N,
              uint32_t K,
              typename DataT,
              typename LayoutT>
    __global__ void tileCopyKernel(DataT const* in, DataT* out, uint32_t ld, uint32_t* ran)
    {
        if constexpr((bool)ROCWMMA_DEVICE_COMPILE)
        {
            using Frag    = fragment<MatrixT, M, N, K, DataT, LayoutT>;
            using Mapping = GetMappingUtil_t<Frag>;

            Frag frag;
            load_matrix_sync(frag, Mapping::dataCoord(in, ld), ld);
            store_matrix_sync(Mapping::dataCoord(out, ld), frag, ld);
            if(threadIdx.x == 0u && threadIdx.y == 0u)
            {
                *ran = 1u;
            }
        }
    }

    class Rocm36483PartialFragments : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            int count = 0;
            if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
                GTEST_SKIP() << "no ROCm-capable device";
        }

        // Skip the test if the device supports none of its cases.
        void skipIfNoneRan()
        {
            if(mCasesRan == 0u)
            {
                GTEST_SKIP() << "no case of this test is supported on this device";
            }
        }

        // Runs the case with a row major and a col major accumulator.
        template <typename InputT,
                  typename ComputeT,
                  uint32_t M,
                  uint32_t N,
                  uint32_t K,
                  typename LayoutA = row_major,
                  typename LayoutB = col_major>
        void runMma()
        {
            runMma<InputT, ComputeT, M, N, K, LayoutA, LayoutB>(mem_row_major);
            runMma<InputT, ComputeT, M, N, K, LayoutA, LayoutB>(mem_col_major);
        }

        template <typename InputT,
                  typename ComputeT,
                  uint32_t M,
                  uint32_t N,
                  uint32_t K,
                  typename LayoutA,
                  typename LayoutB>
        void runMma(layout_t layoutC)
        {
            bool const rowMajorC = layoutC == mem_row_major;

            // Each leading dimension has a gap, and each buffer a tail, around the fragment.
            // Inputs hold Garbage there, so reading them changes the result. The accumulator
            // holds Sentinel there, which must not be overwritten. The leading dimensions are
            // multiples of 16 bytes, the alignment of the widest loads and stores.
            constexpr uint32_t Tail = 64u;
            uint32_t const     lda  = leadingDim<InputT>(is_same_v<LayoutA, row_major> ? K : M);
            uint32_t const     ldb  = leadingDim<InputT>(is_same_v<LayoutB, row_major> ? N : K);
            uint32_t const     ldc  = leadingDim<ComputeT>(rowMajorC ? N : M);

            InputT const   garbage  = static_cast<InputT>(37.0f);
            ComputeT const sentinel = static_cast<ComputeT>(-77.0f);

            std::vector<InputT>   a((is_same_v<LayoutA, row_major> ? M : K) * lda + Tail, garbage);
            std::vector<InputT>   b((is_same_v<LayoutB, row_major> ? K : N) * ldb + Tail, garbage);
            std::vector<ComputeT> c((rowMajorC ? M : N) * ldc + Tail, sentinel);
            std::vector<bool>     inC(c.size(), false);

            // Small integers are exact in all of the input types, including bfloat8_t.
            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t k = 0; k < K; ++k)
                    a[index<LayoutA>(i, k, lda)]
                        = static_cast<InputT>(float((i + 2u * k) % 5u) - 2.0f);
            for(uint32_t k = 0; k < K; ++k)
                for(uint32_t j = 0; j < N; ++j)
                    b[index<LayoutB>(k, j, ldb)]
                        = static_cast<InputT>(float((2u * j + k) % 5u) - 2.0f);
            auto const indexC = [&](uint32_t i, uint32_t j) {
                return rowMajorC ? index<row_major>(i, j, ldc) : index<col_major>(i, j, ldc);
            };
            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t j = 0; j < N; ++j)
                {
                    c[indexC(i, j)]   = static_cast<ComputeT>(float((i + j) % 7u));
                    inC[indexC(i, j)] = true;
                }

            InputT*   devA = nullptr;
            InputT*   devB = nullptr;
            ComputeT* devC = nullptr;
            uint32_t* ran  = nullptr;
            ASSERT_EQ(hipMalloc(&devA, a.size() * sizeof(InputT)), hipSuccess);
            ASSERT_EQ(hipMalloc(&devB, b.size() * sizeof(InputT)), hipSuccess);
            ASSERT_EQ(hipMalloc(&devC, c.size() * sizeof(ComputeT)), hipSuccess);
            ASSERT_EQ(hipMallocManaged(&ran, sizeof(uint32_t)), hipSuccess);
            *ran = 0u;
            ASSERT_EQ(hipMemcpy(devA, a.data(), a.size() * sizeof(InputT), hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(devB, b.data(), b.size() * sizeof(InputT), hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(devC, c.data(), c.size() * sizeof(ComputeT), hipMemcpyHostToDevice),
                      hipSuccess);

            int warpSize = 0;
            ASSERT_EQ(hipDeviceGetAttribute(&warpSize, hipDeviceAttributeWarpSize, 0), hipSuccess);
            hipLaunchKernelGGL((mmaKernel<InputT, ComputeT, M, N, K, LayoutA, LayoutB>),
                               dim3(1),
                               dim3(warpSize),
                               0,
                               0,
                               devA,
                               lda,
                               devB,
                               ldb,
                               devC,
                               ldc,
                               layoutC,
                               ran);
            ASSERT_EQ(hipGetLastError(), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

            std::vector<ComputeT> d(c.size());
            ASSERT_EQ(hipMemcpy(d.data(), devC, d.size() * sizeof(ComputeT), hipMemcpyDeviceToHost),
                      hipSuccess);
            bool const supported = *ran != 0u;
            EXPECT_EQ(hipFree(devA), hipSuccess);
            EXPECT_EQ(hipFree(devB), hipSuccess);
            EXPECT_EQ(hipFree(devC), hipSuccess);
            EXPECT_EQ(hipFree(ran), hipSuccess);
            if(!supported)
            {
                // Skip only this case: the other cases of the test still run and count.
                std::cout << M << "x" << N << "x" << K << " is not supported on this device\n";
                return;
            }
            ++mCasesRan;

            auto const name = [&]() {
                return std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K)
                       + (is_same_v<LayoutA, row_major> ? " A=row" : " A=col")
                       + (is_same_v<LayoutB, row_major> ? " B=row" : " B=col")
                       + (rowMajorC ? " C=row" : " C=col");
            };

            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t j = 0; j < N; ++j)
                {
                    double expected = double(c[indexC(i, j)]);
                    for(uint32_t k = 0; k < K; ++k)
                        expected += double(a[index<LayoutA>(i, k, lda)])
                                    * double(b[index<LayoutB>(k, j, ldb)]);
                    // gfx11 f16 and bf16 WMMA results can differ from the exact sum by about one
                    // f32 ulp when products have mixed signs, e.g., 2.9999998 instead of 3.
                    // Reading Garbage changes the result by at least 37.
                    double const tolerance = 1e-5 * std::max(1.0, std::abs(expected));
                    ASSERT_NEAR(double(d[indexC(i, j)]), expected, tolerance)
                        << name() << " row=" << i << ", col=" << j;
                }

            for(size_t idx = 0; idx < d.size(); ++idx)
                if(!inC[idx])
                    ASSERT_EQ(double(d[idx]), double(sentinel))
                        << name() << " wrote outside the fragment at offset " << idx;
        }

        // Copies a matrix of 2 x 2 fragment tiles. Each wave loads and stores the tile at the
        // matrix coordinate of the fragment's mapping, so with a mapping that advances by the
        // padded size the tiles would leave gaps and reach past the matrix.
        template <typename MatrixT,
                  uint32_t M,
                  uint32_t N,
                  uint32_t K,
                  typename DataT,
                  typename LayoutT>
        void runTileCopy()
        {
            constexpr uint32_t Tiles    = 2u;
            constexpr uint32_t Rows     = Tiles * fragRows<MatrixT, M, N, K>();
            constexpr uint32_t Cols     = Tiles * fragCols<MatrixT, M, N, K>();
            constexpr bool     RowMajor = is_same_v<LayoutT, row_major>;
            constexpr uint32_t Tail     = 64u;
            uint32_t const     ld       = leadingDim<DataT>(RowMajor ? Cols : Rows);
            size_t const       size     = (RowMajor ? Rows : Cols) * ld + Tail;

            DataT const garbage  = static_cast<DataT>(37.0f);
            DataT const sentinel = static_cast<DataT>(-77.0f);

            std::vector<DataT> in(size, garbage);
            std::vector<bool>  inMatrix(size, false);
            for(uint32_t i = 0; i < Rows; ++i)
                for(uint32_t j = 0; j < Cols; ++j)
                {
                    // Small integers are exact in all of the data types.
                    in[index<LayoutT>(i, j, ld)] = static_cast<DataT>(float((i * 7u + j) % 31u));
                    inMatrix[index<LayoutT>(i, j, ld)] = true;
                }

            DataT*    devIn  = nullptr;
            DataT*    devOut = nullptr;
            uint32_t* ran    = nullptr;
            ASSERT_EQ(hipMalloc(&devIn, size * sizeof(DataT)), hipSuccess);
            ASSERT_EQ(hipMalloc(&devOut, size * sizeof(DataT)), hipSuccess);
            ASSERT_EQ(hipMallocManaged(&ran, sizeof(uint32_t)), hipSuccess);
            *ran = 0u;
            std::vector<DataT> out(size, sentinel);
            ASSERT_EQ(hipMemcpy(devIn, in.data(), size * sizeof(DataT), hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(devOut, out.data(), size * sizeof(DataT), hipMemcpyHostToDevice),
                      hipSuccess);

            // The block row of a wave is its X wave index, the block column its Y index.
            int warpSize = 0;
            ASSERT_EQ(hipDeviceGetAttribute(&warpSize, hipDeviceAttributeWarpSize, 0), hipSuccess);
            hipLaunchKernelGGL((tileCopyKernel<MatrixT, M, N, K, DataT, LayoutT>),
                               dim3(1),
                               dim3(Tiles * warpSize, Tiles),
                               0,
                               0,
                               devIn,
                               devOut,
                               ld,
                               ran);
            ASSERT_EQ(hipGetLastError(), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            ASSERT_EQ(hipMemcpy(out.data(), devOut, size * sizeof(DataT), hipMemcpyDeviceToHost),
                      hipSuccess);
            ASSERT_NE(*ran, 0u);
            EXPECT_EQ(hipFree(devIn), hipSuccess);
            EXPECT_EQ(hipFree(devOut), hipSuccess);
            EXPECT_EQ(hipFree(ran), hipSuccess);
            ++mCasesRan;

            std::string const name = std::to_string(M) + "x" + std::to_string(N) + "x"
                                     + std::to_string(K) + (RowMajor ? " row" : " col");
            for(size_t idx = 0; idx < size; ++idx)
            {
                double const expected = inMatrix[idx] ? double(in[idx]) : double(sentinel);
                ASSERT_EQ(double(out[idx]), expected)
                    << name
                    << (inMatrix[idx] ? ": wrong element at offset "
                                      : ": wrote outside the matrix at offset ")
                    << idx;
            }
        }

    private:
        uint32_t mCasesRan = 0u;
    };
}

TEST_F(Rocm36483PartialFragments, Float16)
{
    // M, N or K below 16
    runMma<float16_t, float32_t, 1, 1, 1>();
    runMma<float16_t, float32_t, 3, 5, 7>();
    runMma<float16_t, float32_t, 8, 8, 8>();
    runMma<float16_t, float32_t, 12, 12, 12>();
    // Sizes from the report
    runMma<float16_t, float32_t, 12, 16, 16>();
    runMma<float16_t, float32_t, 16, 12, 16>();
    runMma<float16_t, float32_t, 8, 16, 16>();
    runMma<float16_t, float32_t, 16, 8, 16>();
    runMma<float16_t, float32_t, 4, 16, 16>();
    runMma<float16_t, float32_t, 16, 16, 12>();
    runMma<float16_t, float32_t, 16, 16, 24>();
    // M, N or K above 16 that is not a power of 2
    runMma<float16_t, float32_t, 24, 16, 16>();
    runMma<float16_t, float32_t, 48, 16, 16>();
    runMma<float16_t, float32_t, 16, 48, 8>();
    runMma<float16_t, float32_t, 24, 24, 24>();
    runMma<float16_t, float32_t, 48, 32, 12>();
    // Padded or unpadded before the fix
    runMma<float16_t, float32_t, 16, 16, 16>();
    runMma<float16_t, float32_t, 32, 32, 8>();
    runMma<float16_t, float32_t, 16, 16, 4>();
    skipIfNoneRan();
}

TEST_F(Rocm36483PartialFragments, Float16Layouts)
{
    runMma<float16_t, float32_t, 3, 5, 7, col_major, row_major>();
    runMma<float16_t, float32_t, 3, 5, 7, row_major, row_major>();
    runMma<float16_t, float32_t, 3, 5, 7, col_major, col_major>();
    runMma<float16_t, float32_t, 12, 16, 16, col_major, row_major>();
    runMma<float16_t, float32_t, 12, 16, 16, row_major, row_major>();
    runMma<float16_t, float32_t, 12, 16, 16, col_major, col_major>();
    runMma<float16_t, float32_t, 16, 16, 12, col_major, row_major>();
    runMma<float16_t, float32_t, 16, 16, 12, row_major, row_major>();
    runMma<float16_t, float32_t, 16, 16, 12, col_major, col_major>();
    runMma<float16_t, float32_t, 48, 16, 16, col_major, row_major>();
    runMma<float16_t, float32_t, 48, 16, 16, row_major, row_major>();
    runMma<float16_t, float32_t, 48, 16, 16, col_major, col_major>();
    skipIfNoneRan();
}

TEST_F(Rocm36483PartialFragments, Float16Accumulator)
{
    runMma<float16_t, float16_t, 3, 5, 7>();
    runMma<float16_t, float16_t, 12, 16, 16>();
    runMma<float16_t, float16_t, 16, 16, 12>();
    skipIfNoneRan();
}

TEST_F(Rocm36483PartialFragments, BFloat16)
{
    runMma<bfloat16_t, float32_t, 3, 5, 7>();
    runMma<bfloat16_t, float32_t, 12, 16, 16>();
    runMma<bfloat16_t, float32_t, 16, 16, 24>();
    runMma<bfloat16_t, float32_t, 48, 16, 16>();
    skipIfNoneRan();
}

TEST_F(Rocm36483PartialFragments, Int8)
{
    runMma<int8_t, int32_t, 3, 5, 7>();
    runMma<int8_t, int32_t, 12, 16, 16>();
    runMma<int8_t, int32_t, 16, 16, 12>();
    runMma<int8_t, int32_t, 24, 16, 48>();
    skipIfNoneRan();
}

TEST_F(Rocm36483PartialFragments, Float8)
{
    runMma<float8_t, float32_t, 3, 5, 7>();
    runMma<float8_t, float32_t, 12, 16, 16>();
    runMma<bfloat8_t, float32_t, 16, 16, 24>();
    skipIfNoneRan();
}

TEST_F(Rocm36483PartialFragments, Float8Fnuz)
{
    runMma<float8_fnuz_t, float32_t, 3, 5, 7>();
    runMma<float8_fnuz_t, float32_t, 12, 16, 16>();
    runMma<bfloat8_fnuz_t, float32_t, 16, 16, 24>();
    skipIfNoneRan();
}

TEST_F(Rocm36483PartialFragments, Float32)
{
    runMma<float32_t, float32_t, 3, 5, 3>();
    runMma<float32_t, float32_t, 12, 16, 4>();
    runMma<float32_t, float32_t, 24, 16, 6>();
    skipIfNoneRan();
}

TEST_F(Rocm36483PartialFragments, Float64)
{
    runMma<float64_t, float64_t, 3, 5, 3>();
    runMma<float64_t, float64_t, 12, 16, 4>();
    runMma<float64_t, float64_t, 24, 16, 6>();
    skipIfNoneRan();
}

TEST_F(Rocm36483PartialFragments, MappingTilesFragmentSize)
{
    // The tiles start at multiples of 16 bytes in the contiguous dimension, as the loads and
    // stores need. Padded in N, and not padded before the fix: 32x8 is the map_util_test size.
    runTileCopy<accumulator, 32, 8, 32, float32_t, row_major>();
    runTileCopy<accumulator, 32, 8, 32, float16_t, col_major>();
    // Padded in M, N or K
    runTileCopy<accumulator, 12, 24, 16, float32_t, row_major>();
    runTileCopy<matrix_a, 24, 16, 24, float16_t, row_major>();
    runTileCopy<matrix_a, 24, 16, 12, float16_t, col_major>();
    runTileCopy<matrix_b, 16, 8, 24, float16_t, row_major>();
    runTileCopy<matrix_b, 16, 8, 16, int8_t, col_major>();
    // Not padded
    runTileCopy<accumulator, 16, 32, 16, float32_t, row_major>();
    skipIfNoneRan();
}
