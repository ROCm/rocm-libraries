/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2025 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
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
#include <gtest/gtest.h>

#include <miopen/miopen.h>
#include <miopen/errors.hpp>
#include <miopen/float_equal.hpp>
#include <miopen/gemm_v2.hpp>
#include <miopen/solver/static_ck_common.hpp>

#include "gtest_common.hpp"
#include "unit_conv_solver.hpp"

using Tol = miopen::unit_tests::Tolerances;

namespace {
std::vector<Gpu> gpus{Gpu::gfx900,
                      Gpu::gfx906,
                      Gpu::gfx908,
                      Gpu::gfx90A,
                      Gpu::gfx94X,
                      Gpu::gfx950,
                      Gpu::gfx103X,
                      Gpu::gfx110X,
                      Gpu::gfx115X,
                      Gpu::gfx120X};

std::vector<miopenDataType_t> types{miopenHalf,
                                    miopenFloat,
                                    miopenInt32,
                                    miopenInt8,
                                    miopenBFloat16,
                                    miopenDouble,
                                    miopenFloat8_fnuz,
                                    miopenBFloat8_fnuz,
                                    miopenInt64};

float GetValue(Gpu gpu, miopenDataType_t type)
{
    Tol def;
    float val = 0.5 / static_cast<float>(gpu) + static_cast<float>(type);
    EXPECT_NE(val, def.Get(Gpu::gfx900, miopenFloat));
    return val;
}
} // namespace

using CPU_UnitConvSolverToleranceTests_NONE = testing::TestWithParam<int>;

TEST_P(CPU_UnitConvSolverToleranceTests_NONE, testThrows)
{
    Tol tol;

    EXPECT_NO_THROW(tol.Get(Gpu::gfx90A, miopenHalf));
    EXPECT_ANY_THROW(tol.Get(Gpu::gfx908 | Gpu::gfx90A, miopenHalf));
    EXPECT_ANY_THROW(tol.Get(static_cast<Gpu>(static_cast<int>(Gpu::gfxLast) << 1), miopenHalf));
}

TEST_P(CPU_UnitConvSolverToleranceTests_NONE, testSetAllUnique)
{
    Tol tol;

    for(auto g : gpus)
    {
        for(auto t : types)
        {
            auto val = GetValue(g, t);
            EXPECT_NE(val, tol.Get(g, t));
            tol.Set(g, t, val);
        }
    }

    for(auto g : gpus)
    {
        for(auto t : types)
        {
            std::vector<std::pair<Gpu, miopenDataType_t>> matches;
            auto val = GetValue(g, t);

            for(auto gg : gpus)
            {
                for(auto tt : types)
                {
                    if(miopen::float_equal(val, tol.Get(gg, tt)))
                    {
                        matches.push_back({gg, tt});
                    }
                }
            }

            EXPECT_EQ(1, matches.size());
        }
    }
}

TEST_P(CPU_UnitConvSolverToleranceTests_NONE, testSetMulti)
{
    Tol tol;

    float test_val = tol.Get(Gpu::gfx94X, miopenHalf);

    const float gfx103X_miopenFloat = (test_val += 1.0);
    tol.Set(Gpu::gfx103X, miopenFloat, gfx103X_miopenFloat);
    EXPECT_EQ(gfx103X_miopenFloat, tol.Get(Gpu::gfx103X, miopenFloat));

    const float gfx103X_gfx120X_miopenFloat = (test_val += 1.0);
    tol.Set(Gpu::gfx103X | Gpu::gfx120X, miopenFloat, gfx103X_gfx120X_miopenFloat);
    EXPECT_EQ(gfx103X_gfx120X_miopenFloat, tol.Get(Gpu::gfx103X, miopenFloat));
    EXPECT_EQ(gfx103X_gfx120X_miopenFloat, tol.Get(Gpu::gfx120X, miopenFloat));

    const float gfx103X_gfx120X_miopenHalf = (test_val += 1.0);
    tol.Set(Gpu::gfx103X | Gpu::gfx120X, miopenHalf, gfx103X_gfx120X_miopenHalf);
    EXPECT_EQ(gfx103X_gfx120X_miopenHalf, tol.Get(Gpu::gfx103X, miopenHalf));
    EXPECT_EQ(gfx103X_gfx120X_miopenHalf, tol.Get(Gpu::gfx120X, miopenHalf));
    EXPECT_EQ(gfx103X_gfx120X_miopenFloat, tol.Get(Gpu::gfx103X, miopenFloat));
    EXPECT_EQ(gfx103X_gfx120X_miopenFloat, tol.Get(Gpu::gfx120X, miopenFloat));

    const float gfxX4_miopenHalf = (test_val += 1.0);
    tol.Set(Gpu::gfx900 | Gpu::gfx908 | Gpu::gfx94X | Gpu::gfx120X, miopenHalf, gfxX4_miopenHalf);
    EXPECT_EQ(gfxX4_miopenHalf, tol.Get(Gpu::gfx900, miopenHalf));
    EXPECT_EQ(gfxX4_miopenHalf, tol.Get(Gpu::gfx908, miopenHalf));
    EXPECT_EQ(gfxX4_miopenHalf, tol.Get(Gpu::gfx94X, miopenHalf));
    EXPECT_EQ(gfx103X_gfx120X_miopenHalf, tol.Get(Gpu::gfx103X, miopenHalf));
    EXPECT_EQ(gfxX4_miopenHalf, tol.Get(Gpu::gfx120X, miopenHalf));
    EXPECT_EQ(gfx103X_gfx120X_miopenFloat, tol.Get(Gpu::gfx103X, miopenFloat));
    EXPECT_EQ(gfx103X_gfx120X_miopenFloat, tol.Get(Gpu::gfx120X, miopenFloat));

    const float all = (test_val += 1.0);
    tol.Set(Gpu::All, miopenFloat, all);
    EXPECT_EQ(gfxX4_miopenHalf, tol.Get(Gpu::gfx900, miopenHalf));
    EXPECT_EQ(gfxX4_miopenHalf, tol.Get(Gpu::gfx908, miopenHalf));
    EXPECT_EQ(gfxX4_miopenHalf, tol.Get(Gpu::gfx94X, miopenHalf));
    EXPECT_EQ(gfx103X_gfx120X_miopenHalf, tol.Get(Gpu::gfx103X, miopenHalf));
    EXPECT_EQ(gfxX4_miopenHalf, tol.Get(Gpu::gfx120X, miopenHalf));
    EXPECT_EQ(all, tol.Get(Gpu::gfx900, miopenFloat));
    EXPECT_EQ(all, tol.Get(Gpu::gfx906, miopenFloat));
    EXPECT_EQ(all, tol.Get(Gpu::gfx908, miopenFloat));
    EXPECT_EQ(all, tol.Get(Gpu::gfx90A, miopenFloat));
    EXPECT_EQ(all, tol.Get(Gpu::gfx94X, miopenFloat));
    EXPECT_EQ(all, tol.Get(Gpu::gfx950, miopenFloat));
    EXPECT_EQ(all, tol.Get(Gpu::gfx103X, miopenFloat));
    EXPECT_EQ(all, tol.Get(Gpu::gfx110X, miopenFloat));
    EXPECT_EQ(all, tol.Get(Gpu::gfx115X, miopenFloat));
    EXPECT_EQ(all, tol.Get(Gpu::gfx120X, miopenFloat));
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_UnitConvSolverToleranceTests_NONE, testing::Values(0));

// =============================================================================
// Architecture guard unit tests
// =============================================================================

using CPU_UnitArchGuardTests_NONE = testing::TestWithParam<int>;

// gfx12 (RDNA4) lacks v_mac_f32 — GfxHasMissingFp32Intrinsics must return true
TEST_P(CPU_UnitArchGuardTests_NONE, GfxHasMissingFp32Intrinsics)
{
    auto& GfxHasMissingFp32Intrinsics = miopen::solver::static_ck::GfxHasMissingFp32Intrinsics;

    // GPUs that lack v_mac_f32
    EXPECT_TRUE(GfxHasMissingFp32Intrinsics("gfx942"));
    EXPECT_TRUE(GfxHasMissingFp32Intrinsics("gfx950"));
    EXPECT_TRUE(GfxHasMissingFp32Intrinsics("gfx1200"));
    EXPECT_TRUE(GfxHasMissingFp32Intrinsics("gfx1201"));

    // GPUs that have v_mac_f32
    EXPECT_FALSE(GfxHasMissingFp32Intrinsics("gfx900"));
    EXPECT_FALSE(GfxHasMissingFp32Intrinsics("gfx906"));
    EXPECT_FALSE(GfxHasMissingFp32Intrinsics("gfx908"));
    EXPECT_FALSE(GfxHasMissingFp32Intrinsics("gfx90a"));
    EXPECT_FALSE(GfxHasMissingFp32Intrinsics("gfx1030"));
}

// gfx12 supports FP8 (OCP E4M3FN) — IsFP8Supported must return true
// Only meaningful when USE_ROCBLAS_GEMM_EX3 is defined; otherwise always false.
TEST_P(CPU_UnitArchGuardTests_NONE, IsFP8Supported)
{
#if defined(USE_ROCBLAS_GEMM_EX3) && USE_ROCBLAS_GEMM_EX3
    // GPUs with FP8 support
    EXPECT_TRUE(miopen::IsFP8Supported("gfx942"));
    EXPECT_TRUE(miopen::IsFP8Supported("gfx950"));
    EXPECT_TRUE(miopen::IsFP8Supported("gfx1200"));
    EXPECT_TRUE(miopen::IsFP8Supported("gfx1201"));
#endif

    // GPUs without FP8 support (unconditional — always false regardless of backend)
    EXPECT_FALSE(miopen::IsFP8Supported("gfx900"));
    EXPECT_FALSE(miopen::IsFP8Supported("gfx906"));
    EXPECT_FALSE(miopen::IsFP8Supported("gfx908"));
    EXPECT_FALSE(miopen::IsFP8Supported("gfx90a"));
    EXPECT_FALSE(miopen::IsFP8Supported("gfx1030"));
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_UnitArchGuardTests_NONE, testing::Values(0));
