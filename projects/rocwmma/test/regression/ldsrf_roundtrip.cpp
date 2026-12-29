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
#include "../gemm/gemm_config.hpp"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <cstring>
#include <string>
#include <vector>

namespace
{
    using namespace rocwmma;

    constexpr int Slices = 3;

    template <typename Layout>
    constexpr int index(int row, int col, int rows, int cols)
    {
        return is_same_v<Layout, col_major> ? col * rows + row : row * cols + col;
    }

    template <typename T>
    struct DeviceBuffer
    {
        T* ptr = nullptr;
        ~DeviceBuffer()
        {
            if(ptr)
                (void)hipFree(ptr);
        }
    };

    // Exercise the GEMM helper's complete global -> LDS -> fragment path without
    // MMA. This directly covers packed inputs whose 32x32 GEMM cases are skipped
    // by arithmetic-backend predicates.
    // Rectangular cases select A or B explicitly: the other operand's 16-wide
    // legacy RF geometry is outside this regression's geometry-preserving path.
    template <typename T,
              int M,
              int N,
              int K,
              typename Layout,
              typename LdsLayout,
              int  Tx,
              int  Ty,
              bool CheckA,
              bool CheckB>
    __global__ void roundtrip(T const* a, T const* b, T* outputA, T* outputB)
    {
#if ROCWMMA_ARCH_GFX12
        using Compute           = conditional_t<is_same_v<T, int8_t>, int32_t, float32_t>;
        using Config            = CooperativeGemm::BlockLevel::LdsRF;
        using Global            = typename Config::template GlobalMapping<M,
                                                                          N,
                                                                          K,
                                                                          T,
                                                                          Compute,
                                                                          Compute,
                                                                          Layout,
                                                                          Layout,
                                                                          col_major,
                                                                          col_major,
                                                                          1,
                                                                          1,
                                                                          Tx,
                                                                          Ty>;
        using Local             = typename Config::template LdsMapping<Global, LdsLayout>;
        using Driver            = typename Config::template GemmDriver<Global, Local>;
        using Lds               = typename Local::DataLayout;
        using FragA             = typename Global::MfmaFragA;
        using FragB             = typename Global::MfmaFragB;
        constexpr int WaveX     = Tx / 32;
        constexpr int Waves     = WaveX * Ty;
        constexpr int MatrixM   = M * WaveX;
        constexpr int MatrixN   = N * Ty;
        constexpr int Lda       = is_same_v<Layout, col_major> ? MatrixM : K;
        constexpr int Ldb       = is_same_v<Layout, col_major> ? K : MatrixN;
        constexpr int OutputLda = is_same_v<Layout, col_major> ? M : K;
        constexpr int OutputLdb = is_same_v<Layout, col_major> ? K : N;
        __shared__ T  lds[(MatrixM + MatrixN) * K];
        auto const    ld      = Local::ldLds();
        auto const    writeA  = Lds::fromMatrixCoord(Local::writeCoordA(), ld);
        auto const    writeB  = Lds::fromMatrixCoord(Local::writeCoordB(), ld);
        auto const    readA   = Lds::fromMatrixCoord(Local::readCoordA(), ld);
        auto const    readB   = Lds::fromMatrixCoord(Local::readCoordB(), ld);
        auto const    offsetA = GetDataLayout_t<FragA>::fromMatrixCoord(Global::readCoordA(), Lda);
        auto const    offsetB = GetDataLayout_t<FragB>::fromMatrixCoord(Global::readCoordB(), Ldb);
        int const     wave    = threadIdx.y * WaveX + threadIdx.x / 32;

        // Fail to compile if a checked operand falls back to the legacy RF path.
        static_assert(!CheckA || Local::PreservesRFGeometryA,
                      "Operand A must use the geometry-preserving RF path");
        static_assert(!CheckB || Local::PreservesRFGeometryB,
                      "Operand B must use the geometry-preserving RF path");

        for(int slice = 0; slice < Slices; ++slice)
        {
            if constexpr(CheckA)
            {
                typename Global::GRFragA gr;
                Driver::globalReadCoopA(gr, a + slice * MatrixM * K + offsetA, Lda);
                Driver::localWriteCoopA(lds + writeA, gr, ld);
            }
            if constexpr(CheckB)
            {
                typename Global::GRFragB gr;
                Driver::globalReadCoopB(gr, b + slice * MatrixN * K + offsetB, Ldb);
                Driver::localWriteCoopB(lds + writeB, gr, ld);
            }
            __syncthreads();
            if constexpr(CheckA)
            {
                FragA frag;
                Driver::localReadA(frag, lds + readA, ld);
                store_matrix_sync(outputA + (slice * Waves + wave) * M * K, frag, OutputLda);
            }
            if constexpr(CheckB)
            {
                FragB frag;
                Driver::localReadB(frag, lds + readB, ld);
                store_matrix_sync(outputB + (slice * Waves + wave) * N * K, frag, OutputLdb);
            }
            __syncthreads();
        }
#endif
    }

    template <typename T,
              int M,
              int N,
              int K,
              typename Layout,
              typename LdsLayout,
              int  Tx,
              int  Ty,
              bool CheckA = true,
              bool CheckB = true>
    void checkRoundtrip()
    {
        SCOPED_TRACE((::testing::Message()
                      << M << 'x' << N << 'x' << K << " threads=" << Tx << 'x' << Ty
                      << " input=" << (is_same_v<Layout, col_major> ? "NN" : "TT")
                      << " LDS=" << (is_same_v<LdsLayout, col_major> ? "column" : "row")));
        constexpr int WaveX   = Tx / 32;
        constexpr int Waves   = WaveX * Ty;
        constexpr int MatrixM = M * WaveX;
        constexpr int MatrixN = N * Ty;
        // Three base-31 digits uniquely identify each element while keeping all
        // values exactly representable in int8, bfloat16, half and float. Using
        // large linear tags would hide permutations behind bfloat16 rounding.
        static_assert(MatrixM * K < 31 * 31 * 31 && MatrixN * K < 31 * 31 * 31);
        std::vector<T> a(Slices * MatrixM * K), b(Slices * MatrixN * K);
        std::vector<T> resultA(Slices * Waves * M * K), resultB(Slices * Waves * N * K);
        for(int slice = 0, divisor = 1; slice < Slices; ++slice, divisor *= 31)
        {
            for(int row = 0; row < MatrixM; ++row)
                for(int col = 0; col < K; ++col)
                    a[slice * MatrixM * K + index<Layout>(row, col, MatrixM, K)]
                        = T(((row * K + col) / divisor) % 31 - 15);
            for(int row = 0; row < K; ++row)
                for(int col = 0; col < MatrixN; ++col)
                    b[slice * MatrixN * K + index<Layout>(row, col, K, MatrixN)]
                        = T(((row * MatrixN + col) / divisor) % 31 + 32);
        }
        DeviceBuffer<T> da, db, doutA, doutB;
        ASSERT_EQ(hipMalloc(&da.ptr, a.size() * sizeof(T)), hipSuccess);
        ASSERT_EQ(hipMalloc(&db.ptr, b.size() * sizeof(T)), hipSuccess);
        ASSERT_EQ(hipMalloc(&doutA.ptr, resultA.size() * sizeof(T)), hipSuccess);
        ASSERT_EQ(hipMalloc(&doutB.ptr, resultB.size() * sizeof(T)), hipSuccess);
        ASSERT_EQ(hipMemcpy(da.ptr, a.data(), a.size() * sizeof(T), hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(db.ptr, b.data(), b.size() * sizeof(T), hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemset(doutA.ptr, 0xff, resultA.size() * sizeof(T)), hipSuccess);
        ASSERT_EQ(hipMemset(doutB.ptr, 0xff, resultB.size() * sizeof(T)), hipSuccess);
        hipLaunchKernelGGL((roundtrip<T, M, N, K, Layout, LdsLayout, Tx, Ty, CheckA, CheckB>),
                           dim3(1),
                           dim3(Tx, Ty),
                           0,
                           0,
                           da.ptr,
                           db.ptr,
                           doutA.ptr,
                           doutB.ptr);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(
            hipMemcpy(resultA.data(), doutA.ptr, resultA.size() * sizeof(T), hipMemcpyDeviceToHost),
            hipSuccess);
        ASSERT_EQ(
            hipMemcpy(resultB.data(), doutB.ptr, resultB.size() * sizeof(T), hipMemcpyDeviceToHost),
            hipSuccess);
        for(int slice = 0; slice < Slices; ++slice)
            for(int wave = 0; wave < Waves; ++wave)
            {
                if constexpr(CheckA)
                    for(int row = 0; row < M; ++row)
                        for(int col = 0; col < K; ++col)
                        {
                            auto const& expected
                                = a[slice * MatrixM * K
                                    + index<Layout>(row + (wave % WaveX) * M, col, MatrixM, K)];
                            auto const& actual = resultA[(slice * Waves + wave) * M * K
                                                         + index<Layout>(row, col, M, K)];
                            ASSERT_EQ(std::memcmp(&actual, &expected, sizeof(T)), 0)
                                << "operand=A slice=" << slice << " wave=" << wave << " row=" << row
                                << " col=" << col;
                        }
                if constexpr(CheckB)
                    for(int row = 0; row < K; ++row)
                        for(int col = 0; col < N; ++col)
                        {
                            auto const& expected
                                = b[slice * MatrixN * K
                                    + index<Layout>(row, col + (wave / WaveX) * N, K, MatrixN)];
                            auto const& actual = resultB[(slice * Waves + wave) * N * K
                                                         + index<Layout>(row, col, K, N)];
                            ASSERT_EQ(std::memcmp(&actual, &expected, sizeof(T)), 0)
                                << "operand=B slice=" << slice << " wave=" << wave << " row=" << row
                                << " col=" << col;
                        }
            }
    }

    template <typename T,
              int  M,
              int  N,
              int  K,
              int  Tx,
              int  Ty,
              bool CheckA = true,
              bool CheckB = true>
    void checkLayouts()
    {
        checkRoundtrip<T, M, N, K, col_major, col_major, Tx, Ty, CheckA, CheckB>();
        checkRoundtrip<T, M, N, K, col_major, row_major, Tx, Ty, CheckA, CheckB>();
        checkRoundtrip<T, M, N, K, row_major, col_major, Tx, Ty, CheckA, CheckB>();
        checkRoundtrip<T, M, N, K, row_major, row_major, Tx, Ty, CheckA, CheckB>();
    }

    template <typename T, int M, int N, int K, bool CheckA = true, bool CheckB = true>
    void checkWaves()
    {
        checkLayouts<T, M, N, K, 32, 1, CheckA, CheckB>();
        checkLayouts<T, M, N, K, 32, 2, CheckA, CheckB>();
        checkLayouts<T, M, N, K, 64, 2, CheckA, CheckB>();
    }

    template <typename T>
    class LdsRFRoundtrip : public ::testing::Test
    {
        void SetUp() override
        {
            int        count  = 0;
            auto const status = hipGetDeviceCount(&count);
            if(status == hipErrorNoDevice || (status == hipSuccess && count == 0))
                GTEST_SKIP() << "no ROCm-capable device";
            ASSERT_EQ(status, hipSuccess);
            int             device = 0;
            hipDeviceProp_t properties{};
            ASSERT_EQ(hipGetDevice(&device), hipSuccess);
            ASSERT_EQ(hipGetDeviceProperties(&properties, device), hipSuccess);
            std::string const name(properties.gcnArchName);
            if(name.rfind("gfx12", 0) != 0 && name.rfind("gfx117", 0) != 0)
                GTEST_SKIP() << "requires RDNA4 interleaved fragment layouts";
            ASSERT_EQ(properties.warpSize, 32);
        }
    };

#if defined(__powerpc64__) || defined(__PPC64__)
    // The _Float16 ABI for ppc64le is not yet finalized: amd-clang has added
    // support for the type, but GCC has not, so the GCC-built libstdc++ runtime
    // provides no RTTI (typeinfo) for _Float16. gtest names typed suites via
    // typeid(T).name(), so including it here fails to link. Drop FP16 on ppc64le.
    // Tracked by ROCm/TheRock#11015: re-enable once the ABI is finalized
    // and libstdc++ ships the typeinfo. amd-clang has provisional support
    // (ROCm/llvm-project#3810).
    using InputTypes = ::testing::Types<float32_t, bfloat16_t, int8_t>;
#else
    using InputTypes = ::testing::Types<float32_t, float16_t, bfloat16_t, int8_t>;
#endif
    TYPED_TEST_SUITE(LdsRFRoundtrip, InputTypes);

    TYPED_TEST(LdsRFRoundtrip, SquareK16)
    {
        checkWaves<TypeParam, 32, 32, 16>();
    }

    TYPED_TEST(LdsRFRoundtrip, SquareK32)
    {
        checkWaves<TypeParam, 32, 32, 32>();
    }

    TYPED_TEST(LdsRFRoundtrip, RectangularOperandA)
    {
        checkWaves<TypeParam, 32, 16, 16, true, false>();
        checkWaves<TypeParam, 32, 16, 32, true, false>();
    }

    TYPED_TEST(LdsRFRoundtrip, RectangularOperandB)
    {
        checkWaves<TypeParam, 16, 32, 16, false, true>();
        checkWaves<TypeParam, 16, 32, 32, false, true>();
    }
}
