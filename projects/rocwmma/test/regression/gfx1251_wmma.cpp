// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
#include "gemm/gemm_predicates_base.hpp"
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
    using namespace rocwmma;

    template <typename Layout>
    constexpr int index(int row, int col, int ld)
    {
        return std::is_same_v<Layout, row_major> ? row * ld + col : col * ld + row;
    }

    template <typename A, typename B, typename C, int K, typename LA, typename LB, typename LC>
    __global__ void multiply(A const* a, B const* b, C const* c, C* d, int lda, int ldb, int ldc)
    {
#if ROCWMMA_ARCH_GFX1251
        fragment<matrix_a, 16, 16, K, A, LA> fa;
        fragment<matrix_b, 16, 16, K, B, LB> fb;
        fragment<accumulator, 16, 16, K, C>  fc, fd;
        load_matrix_sync(fa, a, lda);
        load_matrix_sync(fb, b, ldb);
        load_matrix_sync(fc, c, ldc, std::is_same_v<LC, row_major> ? mem_row_major : mem_col_major);
        mma_sync(fd, fa, fb, fc);
        // Exercise both a distinct destination and in-place accumulation.
        mma_sync(fd, fa, fb, fd);
        store_matrix_sync(
            d, fd, ldc, std::is_same_v<LC, row_major> ? mem_row_major : mem_col_major);
#endif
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

    class WmmaGfx1251 : public ::testing::Test
    {
        void SetUp() override
        {
            int count = 0;
            if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
                GTEST_SKIP() << "no ROCm-capable device";
            hipDeviceProp_t prop{};
            ASSERT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess);
            if(std::string(prop.gcnArchName).find("gfx1251") != 0)
                GTEST_SKIP() << "requires gfx1251";
            ASSERT_EQ(hipSetDevice(0), hipSuccess);
            ASSERT_EQ(prop.warpSize, 32);
        }
    };

    template <typename A,
              typename B,
              typename C,
              int K,
              typename LA = row_major,
              typename LB = col_major,
              typename LC = row_major>
    void check(bool cancellation = false)
    {
        constexpr int  lda = (std::is_same_v<LA, row_major> ? K : 16) + 8;
        constexpr int  ldb = (std::is_same_v<LB, row_major> ? 16 : K) + 8;
        constexpr int  ldc = 24;
        std::vector<A> a(lda * (std::is_same_v<LA, row_major> ? 16 : K));
        std::vector<B> b(ldb * (std::is_same_v<LB, row_major> ? K : 16));
        std::vector<C> c(ldc * 16, C(0)), d(ldc * 16, C(-7));
        for(int i = 0; i < 16; ++i)
            for(int k = 0; k < K; ++k)
            {
                // Unsigned inputs intentionally include values above 127 to check sign controls.
                double av = std::is_same_v<A, uint8_t> ? 128 + (i + k) % 7 : (i * 3 + k) % 7 - 3;
                double bv = std::is_same_v<B, uint8_t> ? 128 + (i + k) % 5 : (i + k * 3) % 5 - 2;
                a[index<LA>(i, k, lda)] = A(cancellation ? 1.0 + 0x1p-30 : av);
                b[index<LB>(k, i, ldb)] = B(cancellation ? 1.0 : bv);
            }
        for(int i = 0; i < 16; ++i)
            for(int j = 0; j < 16; ++j)
                c[index<LC>(i, j, ldc)] = C(cancellation ? -2.0 * K : (i - j) % 5);

        DeviceBuffer<A> da;
        DeviceBuffer<B> db;
        DeviceBuffer<C> dc, dd;
        ASSERT_EQ(hipMalloc(&da.ptr, a.size() * sizeof(A)), hipSuccess);
        ASSERT_EQ(hipMalloc(&db.ptr, b.size() * sizeof(B)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dc.ptr, c.size() * sizeof(C)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dd.ptr, d.size() * sizeof(C)), hipSuccess);
        ASSERT_EQ(hipMemcpy(da.ptr, a.data(), a.size() * sizeof(A), hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(db.ptr, b.data(), b.size() * sizeof(B), hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(dc.ptr, c.data(), c.size() * sizeof(C), hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(dd.ptr, d.data(), d.size() * sizeof(C), hipMemcpyHostToDevice),
                  hipSuccess);
        hipLaunchKernelGGL((multiply<A, B, C, K, LA, LB, LC>),
                           dim3(1),
                           dim3(32),
                           0,
                           0,
                           da.ptr,
                           db.ptr,
                           dc.ptr,
                           dd.ptr,
                           lda,
                           ldb,
                           ldc);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(hipMemcpy(d.data(), dd.ptr, d.size() * sizeof(C), hipMemcpyDeviceToHost),
                  hipSuccess);
        for(int i = 0; i < 16; ++i)
            for(int j = 0; j < 16; ++j)
            {
                double expected = double(c[index<LC>(i, j, ldc)]);
                for(int repeat = 0; repeat < 2; ++repeat)
                    for(int k = 0; k < K; ++k)
                        expected = std::fma(double(a[index<LA>(i, k, lda)]),
                                            double(b[index<LB>(k, j, ldb)]),
                                            expected);
                ASSERT_DOUBLE_EQ(double(d[index<LC>(i, j, ldc)]), expected)
                    << "K=" << K << " row=" << i << " col=" << j;
            }
        for(int i = 0; i < 16; ++i)
            for(int pad = 16; pad < ldc; ++pad)
                ASSERT_EQ(double(d[i * ldc + pad]), -7.0) << "overwrote output padding";
    }

    template <int K>
    void checkF64Layouts()
    {
#define CHECK_LAYOUTS(LA, LB, LC)                   \
    check<double, double, double, K, LA, LB, LC>(); \
    check<double, double, double, K, LA, LB, LC>(true)
        CHECK_LAYOUTS(row_major, row_major, row_major);
        CHECK_LAYOUTS(row_major, col_major, row_major);
        CHECK_LAYOUTS(col_major, row_major, row_major);
        CHECK_LAYOUTS(col_major, col_major, row_major);
        CHECK_LAYOUTS(row_major, row_major, col_major);
        CHECK_LAYOUTS(row_major, col_major, col_major);
        CHECK_LAYOUTS(col_major, row_major, col_major);
        CHECK_LAYOUTS(col_major, col_major, col_major);
#undef CHECK_LAYOUTS
    }

    template <int M, int K, int Wave, uint32_t Arch>
    using F64Predicates
        = GemmPredicatesBase<M, M, K, double, double, double, 1, 1, Wave, 1, Wave, Arch>;

    template <int M, int K, int Wave, uint32_t Arch>
    using F32Predicates
        = GemmPredicatesBase<M, M, K, float, float, float, 1, 1, Wave, 1, Wave, Arch>;

    // Check host-side dispatch policy at compile time, including builds without a GPU.
    constexpr auto gfx1250 = Constants::AMDGCN_ARCH_ID_GFX1250;
    constexpr auto gfx1251 = Constants::AMDGCN_ARCH_ID_GFX1251;
    static_assert(F64Predicates<16, 4, 32, gfx1251>::enableRun());
    static_assert(F64Predicates<16, 8, 32, gfx1251>::enableRun());
    // The GEMM harness requires full instruction tiles even though the
    // fragment API supports partial K via zero padding.
    static_assert(!F64Predicates<16, 1, 32, gfx1251>::enableRun());
    static_assert(!F64Predicates<16, 2, 32, gfx1251>::enableRun());
    static_assert(!F64Predicates<16, 6, 32, gfx1251>::enableRun());
    static_assert(!F64Predicates<32, 4, 32, gfx1251>::enableRun());
    static_assert(!F64Predicates<16, 4, 64, gfx1251>::enableRun());
    static_assert(!F64Predicates<16, 4, 32, gfx1250>::enableRun());
    static_assert(!F64Predicates<16, 4, 32, Constants::AMDGCN_ARCH_ID_GFX1200>::enableRun());
    static_assert(!F64Predicates<16, 4, 32, Constants::AMDGCN_ARCH_ID_GFX1201>::enableRun());

    static_assert(F32Predicates<16, 2, 32, gfx1250>::enableRun());
    static_assert(F32Predicates<16, 4, 32, gfx1250>::enableRun());
    static_assert(F32Predicates<16, 2, 32, gfx1251>::enableRun());
    static_assert(F32Predicates<16, 4, 32, gfx1251>::enableRun());
    static_assert(!F32Predicates<16, 1, 32, gfx1251>::enableRun());
    static_assert(!F32Predicates<16, 3, 32, gfx1251>::enableRun());
    static_assert(!F32Predicates<32, 4, 32, gfx1251>::enableRun());
    static_assert(!F32Predicates<16, 4, 64, gfx1251>::enableRun());
    static_assert(!F32Predicates<16, 4, 32, Constants::AMDGCN_ARCH_ID_GFX1200>::enableRun());
    static_assert(!F32Predicates<16, 4, 32, Constants::AMDGCN_ARCH_ID_GFX1201>::enableRun());

    TEST_F(WmmaGfx1251, F64K1)
    {
        checkF64Layouts<1>();
    }
    TEST_F(WmmaGfx1251, F64K2)
    {
        checkF64Layouts<2>();
    }
    TEST_F(WmmaGfx1251, F64K4)
    {
        checkF64Layouts<4>();
    }
    TEST_F(WmmaGfx1251, F64K8)
    {
        checkF64Layouts<8>();
    }
    TEST_F(WmmaGfx1251, F64K16)
    {
        checkF64Layouts<16>();
    }

    TEST_F(WmmaGfx1251, DenseInstructions)
    {
        check<float, float, float, 2>();
        check<float, float, float, 4>();
        check<float16_t, float16_t, float, 16>();
        check<float16_t, float16_t, float, 32>();
        check<float16_t, float16_t, float16_t, 32>();
        check<bfloat16_t, bfloat16_t, float, 32>();
        check<bfloat16_t, bfloat16_t, bfloat16_t, 32>();
        check<int8_t, int8_t, int32_t, 64>();
        check<uint8_t, uint8_t, int32_t, 64>();
#if ROCWMMA_FP8
#define CHECK_FP8(A, B)           \
    check<A, B, float, 64>();     \
    check<A, B, float, 128>();    \
    check<A, B, float16_t, 64>(); \
    check<A, B, float16_t, 128>()
        CHECK_FP8(float8_t, float8_t);
        CHECK_FP8(float8_t, bfloat8_t);
        CHECK_FP8(bfloat8_t, float8_t);
        CHECK_FP8(bfloat8_t, bfloat8_t);
#undef CHECK_FP8
#endif
    }
}
