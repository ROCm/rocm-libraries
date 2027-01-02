/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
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
#include "../../../library/src/amd_detail/rocblaslt/src/include/gemm_scheduling_for_test.hpp"
#include "../../../library/src/amd_detail/rocblaslt/src/include/solution_lookup_miss_for_test.hpp"
#include "hipBuffer.hpp"
#include "hipblaslt/hipblaslt-ext.hpp"
#include "hipblaslt_arguments.hpp"
#include "hipblaslt_data.hpp"
#include "hipblaslt_datatype2string.hpp"
#include "hipblaslt_init.hpp"
#include "hipblaslt_scaling_format.hpp"
#include "hipblaslt_test.hpp"
#include "scoped_env.hpp"
#include "testing_matmul.hpp"
#include "testing_matmul_batch_offset.hpp"
#include "utility.hpp"
#include <Tensile/Debug.hpp>
#include <Tensile/StreamK.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest-spi.h>

namespace
{
    TEST(MatmulInitialization, pre_checkin_mixed_infinities_reject_integer_storage)
    {
        HipDeviceBuffer input(HIP_R_8I, 1);
        for(bool is_nan : {false, true})
            EXPECT_THROW(hipblaslt_init_device(ABC_dims::A,
                                               hipblaslt_initialization::inf_neg_inf,
                                               is_nan,
                                               input.buf(),
                                               1,
                                               1,
                                               1,
                                               HIP_R_8I,
                                               1,
                                               1),
                         std::invalid_argument)
                << "is_nan = " << is_nan;
    }

    void expect_preswizzled_layout_error(const Arguments& arg, const char* expected)
    {
        try
        {
            testing_matmul_with_bias(arg,
                                     HIP_R_8F_E4M3,
                                     HIP_R_8F_E4M3,
                                     HIP_R_32F,
                                     HIP_R_32F,
                                     HIP_R_8F_E4M3,
                                     HIP_R_8F_E4M3,
                                     HIP_R_32F,
                                     HIP_R_32F);
            FAIL() << "Expected " << expected;
        }
        catch(const std::invalid_argument& error)
        {
            EXPECT_STREQ(error.what(), expected);
        }
    }

    // Captures hipblaslt_cerr for the life of the object, then restores it.
    struct CaptureErrorStream
    {
        hipblaslt_internal_ostream saved = std::move(hipblaslt_cerr);
        CaptureErrorStream()
        {
            hipblaslt_cerr = hipblaslt_internal_ostream{};
        }
        ~CaptureErrorStream()
        {
            hipblaslt_cerr = std::move(saved);
        }
    };

    // Runs the hipblaslt-bench -v checks of D (norm and allclose) through check() on host
    // buffers of T (f32 or f16), M x N per batch, and counts the checks that failed. With
    // auxiliary, D matches and E is checked against result instead.
    template <typename T = float>
    struct BenchVerifyD
    {
        static constexpr hipDataType type = std::is_same_v<T, float> ? HIP_R_32F : HIP_R_16F;

        int64_t                    m, n, batches;
        hipblasLtBatchMode_t       mode;
        std::vector<HipHostBuffer> gold, result;
        double                     norm_error = 0, atol = 1, rtol = 1;
        int64_t                    extra_failures = 0; // failed checks of E in the last run

        BenchVerifyD(int64_t m, int64_t n, int64_t batches, hipblasLtBatchMode_t mode)
            : m(m)
            , n(n)
            , batches(batches)
            , mode(mode)
        {
            const bool   strided = mode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
            const size_t count   = strided ? 1 : batches;
            for(size_t i = 0; i < count; i++)
            {
                gold.emplace_back(type, m * n * (strided ? batches : 1));
                result.emplace_back(type, m * n * (strided ? batches : 1));
            }
            for(int64_t b = 0; b < batches; b++)
                for(int64_t i = 0; i < m * n; i++)
                    at(gold, b, i) = at(result, b, i) = T(1 + (i + b) % 3);
        }

        T& at(std::vector<HipHostBuffer>& buffers, int64_t batch, int64_t i)
        {
            if(mode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
                return static_cast<T*>(buffers[batch].buf())[i];
            return static_cast<T*>(buffers[0].buf())[batch * m * n + i];
        }

        // output_type overrides the type of the output under test, D or E.
        int64_t run(hipDataType input_type  = type,
                    hipDataType output_type = type,
                    bool        allclose    = true,
                    bool        norm_assert = false,
                    bool        auxiliary   = false)
        {
            Arguments arg{};
            arg.init();
            arg.unit_check        = 0;
            arg.norm_check        = 1;
            arg.allclose_check    = allclose;
            arg.norm_check_assert = norm_assert;
            arg.use_e             = auxiliary;
            arg.compute_type      = HIPBLAS_COMPUTE_32F;
            arg.a_type = arg.b_type = input_type;

            const uint32_t               gemm_count = 1;
            std::vector<HipHostBuffer> no_host_gold, no_host;
            std::vector<double>        tol{0};
            double                     max_ulp = 0, avg_ulp = 0;
            const int64_t              before = hipblaslt_bench_options::verification_failures();
            const int64_t extra_before          = hipblaslt_bench_options::extra_check_failures();
            check(arg,
                  gemm_count,
                  {m},
                  {n},
                  {m},
                  {m},
                  {m * n},
                  {m * n},
                  {int(batches)},
                  {0},
                  gold,
                  auxiliary ? gold : result,
                  no_host_gold,
                  no_host,
                  auxiliary ? gold : no_host_gold,
                  auxiliary ? result : no_host,
                  no_host_gold,
                  no_host,
                  tol,
                  norm_error,
                  atol,
                  rtol,
                  max_ulp,
                  avg_ulp,
                  auxiliary ? type : output_type,
                  HIP_R_32F,
                  output_type,
                  HIP_R_32F,
                  mode);
            extra_failures = hipblaslt_bench_options::extra_check_failures() - extra_before;
            return hipblaslt_bench_options::verification_failures() - before;
        }
    };

    TEST(BenchVerify, smoke_BiasGradientNormLength)
    {
        struct Case
        {
            hipblaslt_bias_source source;
            int64_t               m, n;
            size_t                length;
        };
        for(const auto& test : {Case{hipblaslt_bias_source::b, 2, 5, 5},
                                Case{hipblaslt_bias_source::b, 5, 2, 2},
                                Case{hipblaslt_bias_source::a, 2, 5, 2},
                                Case{hipblaslt_bias_source::d, 2, 5, 2}})
        {
            SCOPED_TRACE(::testing::Message()
                         << "source=" << int(test.source) << " M=" << test.m << " N=" << test.n);
            BenchVerifyD d(test.m, test.n, 1, HIPBLASLT_BATCH_MODE_STRIDED);
            Arguments    arg{};
            arg.init();
            arg.unit_check        = 0;
            arg.norm_check        = 1;
            arg.allclose_check    = 0;
            arg.norm_check_assert = true;
            arg.gradient          = true;
            arg.bias_vector       = true;
            arg.bias_source       = test.source;
            arg.a_type = arg.b_type = HIP_R_32F;
            arg.compute_type        = HIPBLAS_COMPUTE_32F;

            // M > N must fail deterministically if the check reads M values. Reserve that
            // space explicitly and put mismatched sentinels beyond the logical bias vector.
            const size_t                 capacity = std::max(test.m, test.n);
            std::vector<HipHostBuffer>   gold, result, unused;
            gold.emplace_back(HIP_R_32F, capacity);
            result.emplace_back(HIP_R_32F, capacity);
            for(size_t i = 0; i < capacity; ++i)
            {
                gold[0].as<float>()[i]   = 1.0f;
                result[0].as<float>()[i] = i < test.length ? 1.0f : 1000.0f;
            }

            for(bool corrupt : {false, true})
            {
                SCOPED_TRACE(corrupt);
                // For M < N, the last value is beyond the prefix that an M-value check sees.
                result[0].as<float>()[test.length - 1] = corrupt ? 2.0f : 1.0f;
                std::vector<double> tol{0};
                double              norm_error = 0, atol = 0, rtol = 0, max_ulp = 0, avg_ulp = 0;
                CaptureErrorStream  capture;
                const int64_t       d_before     = hipblaslt_bench_options::verification_failures();
                const int64_t       extra_before = hipblaslt_bench_options::extra_check_failures();
                ::testing::TestPartResultArray failures;
                {
                    ::testing::ScopedFakeTestPartResultReporter reporter(
                        ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                        &failures);
                    check(arg,
                          1,
                          {test.m},
                          {test.n},
                          {test.m},
                          {test.m},
                          {test.m * test.n},
                          {test.m * test.n},
                          {1},
                          {test.length},
                          d.gold,
                          d.result,
                          unused,
                          unused,
                          unused,
                          unused,
                          gold,
                          result,
                          tol,
                          norm_error,
                          atol,
                          rtol,
                          max_ulp,
                          avg_ulp,
                          HIP_R_32F,
                          HIP_R_32F,
                          HIP_R_32F,
                          HIP_R_32F);
                }
                EXPECT_EQ(hipblaslt_bench_options::verification_failures(), d_before);
                EXPECT_EQ(hipblaslt_bench_options::extra_check_failures() - extra_before,
                          corrupt ? 1 : 0);
                EXPECT_EQ(failures.size(), corrupt ? 1 : 0);
                if(corrupt)
                {
                    if(failures.size() == 1)
                        EXPECT_TRUE(failures.GetTestPartResult(0).fatally_failed());
                    EXPECT_GT(norm_error, 0.1);
                    EXPECT_NE(hipblaslt_cerr.str().find("norm check failed for the bias gradient"),
                              std::string::npos);
                }
                else
                    EXPECT_EQ(norm_error, 0);
            }
        }
    }

    TEST(BenchVerify, smoke_AmaxChecksOneValuePerGemm)
    {
        BenchVerifyD               d(2, 2, 3, HIPBLASLT_BATCH_MODE_STRIDED);
        std::vector<HipHostBuffer> gold, result, unused;
        gold.emplace_back(HIP_R_32F, 3);
        result.emplace_back(HIP_R_32F, 3);
        // Only element 0 is an output. Mismatched sentinels make a per-batch read fail.
        for(int i = 0; i < 3; ++i)
        {
            gold[0].as<float>()[i]   = 1.0f;
            result[0].as<float>()[i] = 1000.0f;
        }
        for(int check_kind : {0, 1, 2}) // norm, unit, near
        {
            for(bool corrupt : {false, true})
            {
                SCOPED_TRACE(::testing::Message()
                             << "check=" << check_kind << " corrupt=" << corrupt);
                Arguments arg{};
                arg.init();
                arg.unit_check        = check_kind != 0;
                arg.norm_check        = check_kind == 0;
                arg.allclose_check    = 0;
                arg.norm_check_assert = true;
                arg.amaxD             = true;
                arg.a_type = arg.b_type  = HIP_R_32F;
                arg.compute_type         = HIPBLAS_COMPUTE_32F;
                result[0].as<float>()[0] = corrupt ? 2.0f : 1.0f;
                std::vector<double> tol{check_kind == 2 ? 0.01 : 0.0};
                double              norm_error = 0, atol = 0, rtol = 0, max_ulp = 0, avg_ulp = 0;
                const int64_t       d_before     = hipblaslt_bench_options::verification_failures();
                const int64_t       extra_before = hipblaslt_bench_options::extra_check_failures();
                CaptureErrorStream  capture;
                ::testing::TestPartResultArray assertions;
                {
                    ::testing::ScopedFakeTestPartResultReporter reporter(
                        ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                        &assertions);
                    check(arg,
                          1,
                          {2},
                          {2},
                          {2},
                          {2},
                          {4},
                          {4},
                          {3},
                          {0},
                          d.gold,
                          d.result,
                          gold,
                          result,
                          unused,
                          unused,
                          unused,
                          unused,
                          tol,
                          norm_error,
                          atol,
                          rtol,
                          max_ulp,
                          avg_ulp,
                          HIP_R_32F,
                          HIP_R_32F,
                          HIP_R_32F,
                          HIP_R_32F);
                }
                EXPECT_EQ(assertions.size(), corrupt ? 1 : 0);
                EXPECT_EQ(hipblaslt_bench_options::verification_failures(), d_before);
                EXPECT_EQ(hipblaslt_bench_options::extra_check_failures() - extra_before,
                          corrupt && check_kind == 0 ? 1 : 0);
                EXPECT_EQ(norm_error, corrupt && check_kind == 0 ? 1.0 : 0.0);
                if(corrupt && check_kind == 0)
                    EXPECT_NE(
                        hipblaslt_cerr.str().find("norm check failed for amaxD of gemm 0: batch 0"),
                        std::string::npos);
            }
        }
    }

    TEST(BenchVerify, smoke_BiasGradientRejectsMultipleBatches)
    {
        for(int check_kind : {0, 1, 2}) // norm, unit, allclose
        {
            SCOPED_TRACE(check_kind);
            Arguments arg{};
            arg.init();
            arg.norm_check     = check_kind == 0;
            arg.unit_check     = check_kind == 1;
            arg.allclose_check = check_kind == 2;
            arg.gradient       = true;
            arg.bias_vector    = true;
            arg.batch_count    = 3;
            // The shared client must reject this before allocating or computing the reference.
            try
            {
                testing_matmul_with_bias(arg,
                                         HIP_R_32F,
                                         HIP_R_32F,
                                         HIP_R_32F,
                                         HIP_R_32F,
                                         HIP_R_32F,
                                         HIP_R_32F,
                                         HIP_R_32F,
                                         HIP_R_32F);
                FAIL() << "Expected the unsupported bias-gradient batch count to be rejected";
            }
            catch(const std::invalid_argument& error)
            {
                EXPECT_STREQ(error.what(), "bias-gradient verification supports only one batch");
            }
        }
    }

    // ROCM-32137: one wrong element in the last batch fails both checks.
    TEST(BenchVerify, smoke_WrongLaterBatchCountsBothChecks)
    {
        BenchVerifyD d(8, 4, 3, HIPBLASLT_BATCH_MODE_STRIDED);
        d.at(d.result, 2, 5) = 7;
        EXPECT_EQ(d.run(), 2);
        EXPECT_EQ(d.atol, 1);
        EXPECT_GT(d.norm_error, 0.1);
    }

    TEST(BenchVerify, smoke_MatchingResultCountsNothing)
    {
        BenchVerifyD d(8, 4, 3, HIPBLASLT_BATCH_MODE_POINTER_ARRAY);
        EXPECT_EQ(d.run(), 0);
        EXPECT_EQ(d.norm_error, 0);
        EXPECT_EQ(d.atol, 1e-6);
    }

    // Every batch is off by about 4e-6 relative, under the f32 limit of 1e-5. The reported
    // norm_error sums the 8 batches past the limit, but each batch passes on its own.
    TEST(BenchVerify, smoke_AccurateBatchesDoNotAddUpToFailure)
    {
        for(bool auxiliary : {false, true})
        {
            SCOPED_TRACE(auxiliary ? "E" : "D");
            BenchVerifyD d(8, 4, 8, HIPBLASLT_BATCH_MODE_STRIDED);
            for(int64_t b = 0; b < 8; b++)
                for(int64_t i = 0; i < 32; i++)
                    d.at(d.result, b, i) *= 1.000004f;
            EXPECT_EQ(d.run(HIP_R_32F, HIP_R_32F, true, true, auxiliary), 0);
            EXPECT_EQ(d.extra_failures, 0);
            EXPECT_GT(d.norm_error, 1e-5);
        }
    }

    // A wrong E is reported by name but counted apart from D, so --verify_strict ignores it.
    TEST(BenchVerify, smoke_WrongAuxiliaryIsReportedButNotCountedForD)
    {
        BenchVerifyD d(8, 4, 3, HIPBLASLT_BATCH_MODE_STRIDED);
        d.at(d.result, 2, 5) = 7;
        CaptureErrorStream capture;
        EXPECT_EQ(d.run(HIP_R_32F, HIP_R_32F, false, false, true), 0);
        EXPECT_EQ(d.extra_failures, 1);
        EXPECT_NE(hipblaslt_cerr.str().find("norm check failed for E of gemm 0: batch 2 has"),
                  std::string::npos)
            << hipblaslt_cerr.str();
    }

    TEST(BenchVerify, smoke_NormAssertRejectsOneBadBatch)
    {
        for(bool auxiliary : {false, true})
        {
            SCOPED_TRACE(auxiliary ? "E" : "D");
            BenchVerifyD d(1, 1, 8, HIPBLASLT_BATCH_MODE_STRIDED);
            d.at(d.gold, 7, 0)   = 1.0f;
            d.at(d.result, 7, 0) = 1.00004f;
            CaptureErrorStream             capture;
            ::testing::TestPartResultArray failures;
            {
                ::testing::ScopedFakeTestPartResultReporter reporter(
                    ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                    &failures);
                d.run(HIP_R_32F, HIP_R_32F, false, true, auxiliary);
            }
            ASSERT_EQ(failures.size(), 1);
            EXPECT_TRUE(failures.GetTestPartResult(0).fatally_failed());
            // The failure is printed before the assertion stops the run.
            const std::string line = std::string("norm check failed for ") + (auxiliary ? "E" : "D")
                                     + " of gemm 0: batch 7 has";
            EXPECT_NE(hipblaslt_cerr.str().find(line), std::string::npos) << hipblaslt_cerr.str();
            EXPECT_GT(d.norm_error, 1e-5);
            EXPECT_LT(d.norm_error / d.batches, 1e-5);
        }
    }

    // Issue #15746: with norm_check_assert set, an allclose failure fails the test even when the
    // norm check passes. One of 4096 f16 elements is off by 1, which keeps norm_error under the
    // f16 limit of 0.01 and puts the element outside every allclose pair.
    TEST(BenchVerify, smoke_NormAssertRejectsAllcloseFailure)
    {
        for(bool norm_assert : {false, true})
        {
            SCOPED_TRACE(norm_assert);
            BenchVerifyD<hipblasLtHalf> d(64, 64, 1, HIPBLASLT_BATCH_MODE_STRIDED);
            d.at(d.result, 0, 100) = hipblasLtHalf(3.0f);
            ::testing::TestPartResultArray failures;
            int64_t                        counted;
            {
                ::testing::ScopedFakeTestPartResultReporter reporter(
                    ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                    &failures);
                counted = d.run(HIP_R_16F, HIP_R_16F, true, norm_assert);
            }
            EXPECT_EQ(counted, 1);
            EXPECT_LT(d.norm_error, 0.01);
            EXPECT_EQ(d.atol, 1);
            ASSERT_EQ(failures.size(), norm_assert ? 1 : 0);
            if(norm_assert)
                EXPECT_TRUE(failures.GetTestPartResult(0).fatally_failed());
        }
    }

    // Pointer-array mode used to add the last batch's norm_error twice.
    TEST(BenchVerify, smoke_PointerArrayNormCountsEachBatchOnce)
    {
        BenchVerifyD d(8, 4, 3, HIPBLASLT_BATCH_MODE_POINTER_ARRAY);
        d.at(d.result, 2, 5) += 0.5f;
        const double last
            = norm_check_general('F', 8, 4, 8, 0, d.gold[2].buf(), d.result[2].buf(), 1, HIP_R_32F);
        d.run();
        EXPECT_GT(last, 0);
        EXPECT_DOUBLE_EQ(d.norm_error, last);
    }

    TEST(BenchVerify, smoke_MixedPrecisionNormUsesGemmTolerance)
    {
        BenchVerifyD d(8, 4, 1, HIPBLASLT_BATCH_MODE_STRIDED);
        for(int64_t i = 0; i < 32; i++)
            d.at(d.result, 0, i) *= 1.001f;
        EXPECT_EQ(d.run(HIP_R_16F), 0);
        EXPECT_GT(d.norm_error, norm_tolerance(HIP_R_32F));
        EXPECT_DOUBLE_EQ(norm_tolerance(HIP_R_32F, HIPBLAS_COMPUTE_32F, HIP_R_16F, HIP_R_16F),
                         0.01);
        EXPECT_DOUBLE_EQ(norm_tolerance(HIP_R_16F, HIPBLAS_COMPUTE_32F, HIP_R_16BF, HIP_R_16BF),
                         0.1);
        EXPECT_DOUBLE_EQ(
            norm_tolerance(HIP_R_32F, HIPBLAS_COMPUTE_32F_FAST_16BF, HIP_R_32F, HIP_R_32F),
            0.5);
    }

    // f16 output uses the f16 limit of 0.01: a 0.4% error passes, which the f32 limit would
    // fail, and a 2% error fails, which the bf16 limit would pass. Allclose passes both.
    TEST(BenchVerify, smoke_HalfOutputNormUsesHalfTolerance)
    {
        BenchVerifyD<hipblasLtHalf> within_limit(8, 4, 2, HIPBLASLT_BATCH_MODE_STRIDED);
        BenchVerifyD<hipblasLtHalf> beyond_limit(8, 4, 2, HIPBLASLT_BATCH_MODE_STRIDED);
        for(int64_t b = 0; b < 2; b++)
            for(int64_t i = 0; i < 32; i++)
            {
                within_limit.at(within_limit.result, b, i) *= hipblasLtHalf(1.004f);
                beyond_limit.at(beyond_limit.result, b, i) *= hipblasLtHalf(1.02f);
            }
        EXPECT_EQ(within_limit.run(), 0);
        EXPECT_GT(within_limit.norm_error, norm_tolerance(HIP_R_32F));
        EXPECT_EQ(beyond_limit.run(), 1);
    }

    // A type the norm check cannot compare must be reported and rejected even with an
    // assertion enabled: its uncomputed error of zero is not evidence of a correct result.
    TEST(BenchVerify, smoke_UncomparableOutputTypeCountsAsFailure)
    {
        ASSERT_GT(norm_tolerance(HIP_R_4F_E2M1), 0);
        ASSERT_FALSE(norm_check_general_supports(HIP_R_4F_E2M1));
        for(bool auxiliary : {false, true})
        {
            for(bool norm_assert : {false, true})
            {
                SCOPED_TRACE(::testing::Message()
                             << "auxiliary=" << auxiliary << " norm_assert=" << norm_assert);
                BenchVerifyD                   d(8, 4, 3, HIPBLASLT_BATCH_MODE_STRIDED);
                CaptureErrorStream             capture;
                ::testing::TestPartResultArray assertions;
                int64_t                        d_failures = 0;
                {
                    ::testing::ScopedFakeTestPartResultReporter reporter(
                        ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                        &assertions);
                    d_failures = d.run(HIP_R_32F, HIP_R_4F_E2M1, false, norm_assert, auxiliary);
                }
                EXPECT_EQ(d_failures, auxiliary ? 0 : 1);
                EXPECT_EQ(d.extra_failures, auxiliary ? 1 : 0);
                ASSERT_EQ(assertions.size(), norm_assert ? 1 : 0);
                if(norm_assert)
                    EXPECT_TRUE(assertions.GetTestPartResult(0).fatally_failed());
                const auto diagnostic = hipblaslt_cerr.str();
                EXPECT_EQ(diagnostic.find("Error type in norm_check_general"), std::string::npos);
                EXPECT_NE(
                    diagnostic.find(auxiliary ? "so E was not verified" : "so D was not verified"),
                    std::string::npos)
                    << diagnostic;
            }
        }
    }

    TEST(BenchVerify, smoke_UnknownOutputTypeCountsAsFailure)
    {
        BenchVerifyD d(8, 4, 3, HIPBLASLT_BATCH_MODE_STRIDED);
        EXPECT_EQ(d.run(HIP_R_32F, static_cast<hipDataType>(-1), false), 1);
    }

    // Runs a 64 x 64 x 64 f32 GEMM through the hipblaslt-bench timing path with
    // --post_bench_verify_iters 3 and C stored in D, and counts the checks that failed.
    int64_t bench_relaunch_failures(double beta)
    {
        Arguments arg{};
        arg.init();
        snprintf(arg.function, sizeof(arg.function), "%s", "matmul");
        arg.a_type = arg.b_type = arg.c_type = arg.d_type = arg.aux_type = HIP_R_32F;
        arg.compute_type                                                 = HIPBLAS_COMPUTE_32F;
        arg.transA = arg.transB = 'N';
        arg.M[0] = arg.N[0] = arg.K[0] = 64;
        arg.lda[0] = arg.ldb[0] = arg.ldc[0] = arg.ldd[0] = arg.lde[0] = 64;
        arg.stride_a[0] = arg.stride_b[0] = arg.stride_c[0] = arg.stride_d[0] = arg.stride_e[0]
            = 64 * 64;
        arg.alpha             = 1;
        arg.beta              = beta;
        arg.c_equal_d         = true;
        arg.timing            = 1;
        arg.iters             = 3;
        arg.cold_iters        = 1;
        arg.unit_check        = 0;
        arg.norm_check        = 1;
        arg.allclose_check    = 1;
        arg.norm_check_assert = false;
        arg.fast_check        = 0;

        const int32_t saved = hipblaslt_bench_options::post_bench_verify_iters();
        hipblaslt_bench_options::post_bench_verify_iters() = 3;
        const int64_t before = hipblaslt_bench_options::verification_failures();
        testing_matmul(arg);
        hipblaslt_bench_options::post_bench_verify_iters() = saved;
        return hipblaslt_bench_options::verification_failures() - before;
    }

    // With beta 1, every launch adds A * B to the D the previous launch left, so each relaunch
    // gives a different D from the first launch. The bench refuses this setup from the command
    // line; here it stands in for a solution that writes a wrong result on some launches.
    TEST(BenchVerify, smoke_RelaunchThatChangesDIsCaught)
    {
        EXPECT_EQ(bench_relaunch_failures(1), 1);
    }

    TEST(BenchVerify, smoke_RepeatableRelaunchesPass)
    {
        EXPECT_EQ(bench_relaunch_failures(0), 0);
    }

    // The whole uniform_check path on real kernels: with uniform summation order off, some
    // gfx950 solution for bf16 1000 x 1000 x 7777 sums rows, or columns, in different orders, so
    // the check in direction must fail at least one solution, and with the order off no failure
    // counts as a failed check.
    void expectUsoOffFailsSomeSolution(hipblaslt_uniform_check direction)
    {
        int             device = 0;
        hipDeviceProp_t props;
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
        if(strncmp(props.gcnArchName, "gfx950", 6))
            GTEST_SKIP() << "which solutions fail depends on the gfx950 library";

        Arguments arg{};
        arg.init();
        snprintf(arg.function, sizeof(arg.function), "%s", "matmul");
        arg.a_type = arg.b_type = arg.c_type = arg.d_type = HIP_R_16BF;
        arg.compute_type                                  = HIPBLAS_COMPUTE_32F;
        arg.transA = arg.transB = 'N';
        arg.M[0] = arg.N[0] = arg.lda[0] = arg.ldc[0] = arg.ldd[0] = arg.lde[0] = 1000;
        arg.K[0] = arg.ldb[0] = 7777;
        arg.stride_a[0]       = 1000 * 7777;
        arg.stride_b[0]       = 7777 * 1000;
        arg.stride_c[0] = arg.stride_d[0] = arg.stride_e[0] = 1000 * 1000;
        arg.alpha                                           = 1;
        arg.beta                                            = 0;
        arg.initialization                                  = hipblaslt_initialization::hpl;
        arg.uniform_summation_order                         = 0;
        arg.uniform_check                                   = direction;
        arg.algo_method                                     = 1;
        arg.requested_solution_num                          = -1;
        arg.unit_check                                      = 0;

        const int64_t                  before = hipblaslt_bench_options::verification_failures();
        ::testing::TestPartResultArray results;
        {
            ::testing::ScopedFakeTestPartResultReporter reporter(
                ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                &results);
            testing_matmul(arg);
        }
        const char* expected = direction == hipblaslt_uniform_check::column
                                   ? "uniform_check column failed"
                                   : "uniform_check row failed";

        int uniformFailures = 0;
        for(int i = 0; i < results.size(); i++)
        {
            const auto& r = results.GetTestPartResult(i);
            if(r.failed() && std::string(r.message()).find(expected) != std::string::npos)
                uniformFailures++;
            else
                ADD_FAILURE() << r.message();
        }
        EXPECT_GT(uniformFailures, 0);
        EXPECT_EQ(hipblaslt_bench_options::verification_failures(), before);
    }

    TEST(UniformCheckBench, pre_checkin_UsoOffFailsSomeSolution)
    {
        expectUsoOffFailsSomeSolution(hipblaslt_uniform_check::row);
    }

    TEST(UniformCheckBench, pre_checkin_UsoOffFailsSomeSolutionColumn)
    {
        expectUsoOffFailsSomeSolution(hipblaslt_uniform_check::column);
    }

    // Runs an f32 m x n x 64 uniform_check case whose D has a single line in direction, so nothing
    // is compared, and expects the case to skip with reason rather than pass.
    void expectSingleLineSkips(hipblaslt_uniform_check direction,
                               int64_t                 m,
                               int64_t                 n,
                               const char*             reason)
    {
        Arguments arg{};
        arg.init();
        snprintf(arg.function, sizeof(arg.function), "%s", "matmul");
        arg.a_type = arg.b_type = arg.c_type = arg.d_type = HIP_R_32F;
        arg.compute_type                                  = HIPBLAS_COMPUTE_32F;
        arg.transA = arg.transB = 'N';
        arg.M[0] = arg.lda[0] = arg.ldc[0] = arg.ldd[0] = arg.lde[0] = m;
        arg.N[0]                                                     = n;
        arg.K[0] = arg.ldb[0] = 64;
        arg.stride_a[0]       = m * 64;
        arg.stride_b[0]       = 64 * n;
        arg.stride_c[0] = arg.stride_d[0] = arg.stride_e[0] = m * n;
        arg.alpha                                           = 1;
        arg.beta                                            = 0;
        arg.initialization                                  = hipblaslt_initialization::hpl;
        arg.uniform_summation_order                         = 0;
        arg.uniform_check                                   = direction;
        arg.unit_check                                      = 0;

        const int64_t                  before = hipblaslt_bench_options::verification_failures();
        ::testing::TestPartResultArray results;
        {
            ::testing::ScopedFakeTestPartResultReporter reporter(
                ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                &results);
            testing_matmul(arg);
        }
        ASSERT_EQ(results.size(), 1);
        const auto&       r        = results.GetTestPartResult(0);
        const std::string expected = std::string("uniform_check checked no solution: ") + reason;
        EXPECT_TRUE(r.skipped()) << r.message();
        EXPECT_NE(std::string(r.message()).find(expected), std::string::npos) << r.message();
        EXPECT_EQ(hipblaslt_bench_options::verification_failures(), before);
    }

    TEST(UniformCheckBench, pre_checkin_OneRowSkipsRowCheck)
    {
        expectSingleLineSkips(hipblaslt_uniform_check::row, 1, 64, "M is 1");
    }

    TEST(UniformCheckBench, pre_checkin_OneColumnSkipsColumnCheck)
    {
        expectSingleLineSkips(hipblaslt_uniform_check::column, 64, 1, "N is 1");
    }

    // Runs a 64 x 64 x 64 f32 GEMM with uniform_check in the given direction and one bit of D
    // flipped for the check, expects the check to report exactly that failure, and returns how
    // many checks of D it counted toward --verify_strict.
    int64_t uniform_check_inject_failures(hipblaslt_uniform_check direction, int32_t uso)
    {
        Arguments arg{};
        arg.init();
        snprintf(arg.function, sizeof(arg.function), "%s", "matmul");
        arg.a_type = arg.b_type = arg.c_type = arg.d_type = arg.aux_type = HIP_R_32F;
        arg.compute_type                                                 = HIPBLAS_COMPUTE_32F;
        arg.transA = arg.transB = 'N';
        arg.M[0] = arg.N[0] = arg.K[0] = 64;
        arg.lda[0] = arg.ldb[0] = arg.ldc[0] = arg.ldd[0] = arg.lde[0] = 64;
        arg.stride_a[0] = arg.stride_b[0] = arg.stride_c[0] = arg.stride_d[0] = arg.stride_e[0]
            = 64 * 64;
        arg.alpha                   = 1;
        arg.beta                    = 0;
        arg.unit_check              = 0;
        arg.fast_check              = 0;
        arg.uniform_summation_order = uso;
        arg.uniform_check           = direction;
        arg.uniform_check_inject    = 1;

        const int64_t                  before = hipblaslt_bench_options::verification_failures();
        ::testing::TestPartResultArray failures;
        {
            ::testing::ScopedFakeTestPartResultReporter reporter(
                ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                &failures);
            testing_matmul(arg);
        }
        const char* expected = direction == hipblaslt_uniform_check::column
                                   ? "uniform_check column failed"
                                   : "uniform_check row failed";
        EXPECT_EQ(failures.size(), 1);
        for(int i = 0; i < failures.size(); i++)
            EXPECT_NE(std::string(failures.GetTestPartResult(i).message()).find(expected),
                      std::string::npos)
                << failures.GetTestPartResult(i).message();
        return hipblaslt_bench_options::verification_failures() - before;
    }

    // A uniform_check failure counts toward --verify_strict only with uniform summation order
    // on, which promises that every row, or column, of D is identical.
    TEST(BenchVerify, smoke_UniformCheckColumnFailureCountsWithUniformOrder)
    {
        EXPECT_EQ(uniform_check_inject_failures(hipblaslt_uniform_check::column, 1), 1);
    }

    TEST(BenchVerify, smoke_UniformCheckColumnFailureDoesNotCountWithoutUniformOrder)
    {
        EXPECT_EQ(uniform_check_inject_failures(hipblaslt_uniform_check::column, 0), 0);
    }

    TEST(BenchVerify, smoke_UniformCheckRowFailureCountsWithUniformOrder)
    {
        EXPECT_EQ(uniform_check_inject_failures(hipblaslt_uniform_check::row, 1), 1);
    }

    TEST(BenchVerify, smoke_UniformCheckRowFailureDoesNotCountWithoutUniformOrder)
    {
        EXPECT_EQ(uniform_check_inject_failures(hipblaslt_uniform_check::row, 0), 0);
    }

    TEST(PreswizzledScaleLayout, smoke_rejects_nontransposed_A)
    {
        Arguments arg{};
        arg.init();
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;
        arg.transA              = 'N';
        arg.transB              = 'N';
        arg.M[0]                = 288;
        arg.N[0]                = 32;
        arg.K[0]                = 32;
        arg.lda[0]              = 288;
        arg.ldb[0]              = 32;
        arg.ldc[0] = arg.ldd[0] = 288;
        arg.fast_check          = 0;
        // This NN case used to allocate 512 scale bytes for A and write 2304.
        // Call the shared client entry so removing or moving its guard is observable.
        expect_preswizzled_layout_error(arg, "scaleA=1001 requires transA=T");
    }

    TEST(PreswizzledScaleLayout, smoke_rejects_transposed_B)
    {
        Arguments arg{};
        arg.init();
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;
        arg.transA              = 'T';
        arg.transB              = 'T';
        arg.M[0]                = 32;
        arg.N[0]                = 288;
        arg.K[0]                = 32;
        arg.lda[0]              = 32;
        arg.ldb[0]              = 288;
        arg.ldc[0] = arg.ldd[0] = 32;
        arg.fast_check          = 0;
        // A has its supported orientation, so it cannot mask a missing B check.
        expect_preswizzled_layout_error(arg, "scaleB=1001 requires transB=N");
    }

    TEST(PreswizzledScaleLayout, smoke_rejects_padded_lda)
    {
        Arguments arg{};
        arg.init();
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;
        // TN, so the orientation guards pass and only the leading dimension is at fault.
        arg.transA = 'T';
        arg.transB = 'N';
        arg.M[0]   = 32;
        arg.N[0]   = 32;
        arg.K[0]   = 64;
        arg.lda[0] = 128; // A_row is K = 64
        arg.ldb[0] = 64;
        arg.ldc[0] = arg.ldd[0] = 32;
        arg.fast_check          = 0;
        // The generator sizes its scales from the stride it is handed, so a padded lda
        // writes past the buffer allocated from the logical extent.
        expect_preswizzled_layout_error(arg, "MX scales require lda equal to the rows stored");
    }

    TEST(PreswizzledScaleLayout, smoke_rejects_padded_ldb)
    {
        Arguments arg{};
        arg.init();
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;
        arg.transA              = 'T';
        arg.transB              = 'N';
        arg.M[0]                = 32;
        arg.N[0]                = 32;
        arg.K[0]                = 64;
        arg.lda[0]              = 64; // correct, so it cannot mask a missing B check
        arg.ldb[0]              = 128; // B_row is K = 64
        arg.ldc[0] = arg.ldd[0] = 32;
        arg.fast_check          = 0;
        expect_preswizzled_layout_error(arg, "MX scales require ldb equal to the rows stored");
    }

    TEST(FastCheckMx_pre_checkin, unsupported_transpose_layouts_are_refused)
    {
        Arguments arg{};
        arg.init();
        arg.initialization = hipblaslt_initialization::integer_exact;
        arg.fast_check     = 1;
        arg.batch_count    = 1;
        arg.M[0] = arg.N[0] = 64;
        arg.K[0]            = 256;
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Block_32_UE8M0;
        for(char a : {'N', 'T', 'C'})
            for(char b : {'N', 'T', 'C'})
            {
                arg.transA = a;
                arg.transB = b;
                auto why   = fast_check_unsupported_reason(arg,
                                                         HIPBLASLT_BATCH_MODE_STRIDED,
                                                         false,
                                                         HIP_R_8F_E4M3,
                                                         HIP_R_8F_E5M2,
                                                         HIP_R_32F,
                                                         HIP_R_32F);
                if(a == 'T' && b == 'N')
                    EXPECT_TRUE(why.empty()) << why;
                else
                    EXPECT_NE(why.find("transA=T and transB=N"), std::string::npos)
                        << a << b << ": " << why;
            }
    }

    // ----------------------------------------------------------------------------
    // Memory preflight (AIHPBLAS-5352)
    // ----------------------------------------------------------------------------

    using test_env::ScopedEnv;

    // An M x N x K NN GEMM, in and out of the same type, that the CPU reference checks with
    // unit_check.
    Arguments unit_check_case(int64_t m, int64_t n, int64_t k, hipDataType type)
    {
        Arguments arg{};
        arg.init();
        arg.a_type = arg.b_type = arg.c_type = arg.d_type = type;
        arg.initialization                                = hipblaslt_initialization::rand_int;
        arg.unit_check                                    = 1;
        arg.fast_check                                    = 0;
        arg.transA = arg.transB = 'N';
        arg.M[0]                = m;
        arg.N[0]                = n;
        arg.K[0]                = k;
        arg.lda[0]              = m;
        arg.ldb[0]              = k;
        arg.ldc[0] = arg.ldd[0] = m;
        return arg;
    }

    void run_short_unit_check_case()
    {
        static const Arguments arg = unit_check_case(4096, 4096, 16, HIP_R_32F);
        testing_matmul(arg);
    }

    TEST(MatmulMemory_pre_checkin, preflight_stops_a_unit_check_case_that_does_not_fit)
    {
        // The case needs about 384 MiB of host memory. Under a 64 MiB budget the preflight must
        // stop it before any allocation, and under HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP it fails.
        ScopedEnv limit("HIPBLASLT_CLIENT_HOST_MEMORY_LIMIT", "64M");
        ScopedEnv fail("HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP", "1");
        EXPECT_FATAL_FAILURE(run_short_unit_check_case(), MEMORY_SHORTAGE_STRING "this case needs");
    }

    // A pinned host allocation far beyond any host, checked as a test checks its buffers after the
    // memory preflight let its case run.
    void check_impossible_host_allocation()
    {
        HipHostBuffer impossible(HIP_R_8I, size_t(1) << 60);
        CHECK_HOST_ALLOCATION(host_allocation_failure(impossible));
    }

    TEST(MatmulMemory_pre_checkin, failed_allocation_fails_a_pre_checkin_test_by_default)
    {
        ScopedEnv unset("HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP", nullptr);
        EXPECT_FATAL_FAILURE(check_impossible_host_allocation(),
                             MEMORY_SHORTAGE_STRING "could not allocate");
    }

    // A pointer-array f16 GEMM whose batches start at the given element offsets, as in the
    // matmul_batch_offset cases.
    Arguments batch_offset_case(int64_t offset_a, int64_t offset_b, int64_t offset_c)
    {
        Arguments arg = unit_check_case(1024, 1024, 256, HIP_R_16F);
        strcpy(arg.function, "matmul_batch_offset");
        arg.batch_mode     = 1;
        arg.batch_count    = 2;
        arg.batch_offset_a = offset_a;
        arg.batch_offset_b = offset_b;
        arg.batch_offset_c = offset_c;
        arg.batch_offset_d = 4097;
        return arg;
    }

    void run_short_batch_offset_case()
    {
        static const Arguments arg = batch_offset_case(4096, 4097, 4098);
        testing_matmul_batch_offset(arg);
    }

    TEST(MatmulMemory_pre_checkin, preflight_stops_a_batch_offset_case_that_does_not_fit)
    {
        // matmul_batch_offset cases have their own test function; it needs the same preflight.
        // This one needs about 14 MiB of host memory.
        ScopedEnv limit("HIPBLASLT_CLIENT_HOST_MEMORY_LIMIT", "1M");
        ScopedEnv fail("HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP", "1");
        EXPECT_FATAL_FAILURE(run_short_batch_offset_case(),
                             MEMORY_SHORTAGE_STRING "this case needs");
    }

    // A strided grouped GEMM of two problems that the CPU reference checks with unit_check.
    Arguments grouped_unit_check_case()
    {
        Arguments arg    = unit_check_case(256, 144, 32, HIP_R_16F);
        arg.grouped_gemm = 2;
        for(int i = 0; i < arg.grouped_gemm; ++i)
        {
            arg.M[i]   = 256 >> i;
            arg.N[i]   = 144;
            arg.K[i]   = 32;
            arg.lda[i] = arg.ldc[i] = arg.ldd[i] = arg.M[i];
            arg.ldb[i]                           = arg.K[i];
            arg.stride_a[i]                      = arg.M[i] * arg.K[i];
            arg.stride_b[i]                      = arg.K[i] * arg.N[i];
            arg.stride_c[i] = arg.stride_d[i] = arg.M[i] * arg.N[i];
        }
        arg.use_ext = arg.use_ext_setproblem = true;
        arg.algo_method                      = 2;
        return arg;
    }

    TEST(MatmulMemory_pre_checkin, grouped_case_is_not_stopped_by_a_released_host_buffer)
    {
        // hC is released once it has seeded hD_gold. A check that took the released buffer for a
        // failed allocation would stop the case for memory, which fails here rather than skips.
        const int arch = hipblaslt_get_arch();
        if(arch / 100 == 11 || arch / 10 == 120)
            GTEST_SKIP() << "the grouped GEMM cases do not run on this architecture";
        ScopedEnv fail("HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP", "1");
        testing_matmul(grouped_unit_check_case());
        EXPECT_FALSE(IsSkipped());
    }

    TEST(MatmulMemory_pre_checkin, grouped_unit_check_case_runs_without_a_memory_stop)
    {
        // A grouped case allocates and checks its host buffers once per gemm, so a check that
        // misreads an earlier gemm's buffer stops the case for memory. The case needs well under
        // 1 MiB, so any memory stop is a bug, and HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP fails it.
        const int arch = hipblaslt_get_arch();
        if(arch / 100 == 11 || (arch / 100 == 12 && arch / 10 % 10 != 5))
            GTEST_SKIP() << "no grouped GEMM kernels for gfx" << arch;
        Arguments arg    = unit_check_case(127, 129, 127, HIP_R_16F);
        arg.grouped_gemm = 2;
        arg.M[1]         = 129;
        arg.N[1]         = 127;
        arg.K[1]         = 129;
        arg.lda[1]       = arg.M[1];
        arg.ldb[1]       = arg.K[1];
        arg.ldc[1] = arg.ldd[1] = arg.M[1];
        arg.beta                = 2;
        ScopedEnv fail("HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP", "1");
        testing_matmul(arg);
        EXPECT_FALSE(IsSkipped());
    }

    // Runs one case with the estimate check on and returns what it measured.
    MemoryEstimateMeasurement measure_estimate(const Arguments& arg)
    {
        ScopedEnv check("HIPBLASLT_TEST_CHECK_MEMORY_ESTIMATE", "1");
        last_memory_estimate_measurement() = {};
        testing_matmul(arg);
        return last_memory_estimate_measurement();
    }

    TEST(MatmulMemory_pre_checkin, host_estimate_matches_what_a_unit_check_case_uses)
    {
#ifndef __linux__
        GTEST_SKIP() << "the estimate check reads the peak resident memory from /proc";
#endif
        // In the f32 case two 256 MiB host buffers make up the estimate, each with the pool's 20%
        // extra: hD_gold, and hC, whose memory hD_1 then takes. In the f16 case the CPU
        // reference's 1 GiB float copy of A is most of it. The bound on the overestimate keeps
        // the preflight from skipping cases that would fit.
        struct Shape
        {
            const char* name;
            int64_t     m, n, k;
            hipDataType type;
        };
        const Shape shapes[] = {{"f32, 8192 x 8192 x 16", 8192, 8192, 16, HIP_R_32F},
                                {"f16, 16384 x 16 x 16384", 16384, 16, 16384, HIP_R_16F}};
        // TensileLite loads a problem type's kernel library on the first case of that type, and
        // the f16 one raised the peak by about 2 GiB on 96-CU gfx1250. A small case of each type
        // runs first so the measured cases leave that out. It also covers the check skipping
        // the first case in the process.
        for(const Shape& s : shapes)
            testing_matmul(unit_check_case(64, 64, 16, s.type));
        for(const Shape& s : shapes)
        {
            SCOPED_TRACE(s.name);
            auto m = measure_estimate(unit_check_case(s.m, s.n, s.k, s.type));
            if(HasFatalFailure() || IsSkipped())
                return;
            ASSERT_TRUE(m.measured) << "the peak resident memory could not be reset";
            EXPECT_LE(m.used, MemoryEstimateCheck::allowed(m.estimate));
            EXPECT_LE(m.estimate, m.used + m.used / 5 + (size_t(256) << 20))
                << "estimate " << m.estimate << ", used " << m.used;
        }
    }

    TEST(MatmulMemory_pre_checkin, peak_resident_memory_survives_the_estimate_check)
    {
#ifndef __linux__
        GTEST_SKIP() << "the peak resident memory is read from /proc";
#endif
        // The check resets the kernel's peak, which GNU time and getrusage report too. The peak
        // printed at the end of the run still includes memory touched before the reset.
        const size_t   pinned = size_t(1) << 30;
        ScopedEnv      no_limit("HIPBLASLT_CLIENT_HOST_MEMORY_LIMIT", nullptr);
        {
            HipHostBuffer touched(HIP_R_8I, pinned);
            ASSERT_EQ(touched.memcheck(), hipSuccess);
        }
        auto before = peak_resident_bytes();
        ASSERT_GE(before.value_or(0), pinned);
        ScopedEnv check("HIPBLASLT_TEST_CHECK_MEMORY_ESTIMATE", "1");
        for(int i = 0; i < 2; i++) // the first check in a process measures nothing
            MemoryEstimateCheck{MemoryEstimateCheck::kMinBytes};
        ASSERT_TRUE(last_memory_estimate_measurement().measured)
            << "the peak resident memory could not be reset";
        // The kernel's resident counts drift by a few MiB, so compare with half the pinned size.
        size_t hwm = 0;
        ASSERT_TRUE(read_self_status("VmHWM:", hwm));
        EXPECT_LT(hwm, *before - pinned / 2);
        EXPECT_GE(peak_resident_bytes().value_or(0), *before - pinned / 2);
    }

    // ----------------------------------------------------------------------------
    // matmul
    // ----------------------------------------------------------------------------

    struct matmul_testing : hipblaslt_test_valid
    {
        void operator()(const Arguments& arg)
        {
            if(!strcmp(arg.function, "matmul"))
                testing_matmul(arg);
            else if(!strcmp(arg.function, "matmul_bad_arg"))
                testing_matmul_bad_arg(arg);
            else if(!strcmp(arg.function, "matmul_batch_offset"))
                testing_matmul_batch_offset(arg);
            else
                FAIL() << "Internal error: Test called with unknown function: " << arg.function;
        }
    };

    struct matmul_test : RocBlasLt_Test<matmul_test, matmul_testing>
    {
        // Filter for which types apply to this suite
        static bool type_filter(const Arguments& arg)
        {
            return type_filter_functor{}(arg);
        }

        // Filter for which functions apply to this suite
        static bool function_filter(const Arguments& arg)
        {
            return !strcmp(arg.function, "matmul") || !strcmp(arg.function, "matmul_bad_arg")
                   || !strcmp(arg.function, "matmul_batch_offset");
        }

        // Google Test name suffix based on parameters
        static std::string name_suffix(const Arguments& arg)
        {
            RocBlasLt_TestName<matmul_test> name(arg.name);

            if(strstr(arg.function, "_bad_arg") != nullptr)
            {
                name << "bad_arg";
            }
            else
            {
                name << hip_datatype_to_string(arg.a_type) << hip_datatype_to_string(arg.b_type)
                     << hip_datatype_to_string(arg.c_type) << hip_datatype_to_string(arg.d_type)
                     << hipblas_computetype_to_string(arg.compute_type);

                if(arg.activation_type != hipblaslt_activation_type::none)
                {
                    name << '_' << hipblaslt_activation_type_to_string(arg.activation_type);
                }

                if(arg.bias_vector)
                {
                    name << "_BIAS" << hipblaslt_bias_source_to_string(arg.bias_source);
                    name << "_" << hip_datatype_to_string(arg.bias_type);
                }

                if(arg.gradient)
                {
                    if(arg.use_e)
                    {
                        name << "_GRAD";
                    }
                }
                else
                {
                    if(arg.use_e)
                    {
                        name << "_AUX";
                        if(arg.aux_type != HIPBLASLT_DATATYPE_INVALID)
                            name << "_" << hip_datatype_to_string(arg.aux_type);
                    }
                }

                name << '_' << (char)std::toupper(arg.transA) << (char)std::toupper(arg.transB);

                name << '_' << arg.M[0] << '_' << arg.N[0] << '_' << arg.K[0] << '_' << arg.alpha
                     << '_' << arg.lda[0] << '_' << arg.ldb[0] << '_' << arg.beta << '_'
                     << arg.ldc[0] << '_' << arg.ldd[0];

                if(arg.use_e)
                {
                    name << '_' << arg.lde[0];
                }

                name << '_' << arg.batch_count;

                if(arg.scaleA == hipblaslt_scaling_format::Scalar)
                    name << "_SA";
                else if(arg.scaleA == hipblaslt_scaling_format::Vector)
                    name << "_SAV";
                else if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT)
                    name << "_SAMX_32_UE8M0_32_8";
                else if(isBlockScaling(arg.scaleA))
                    name << "_SAMX_" << blockSize(arg.scaleA) << "_" << mxScaleFormatName(arg.scaleA);
                else if(isW4A16Scaling(arg.scaleA))
                    name << "_SAG" << w4a16GroupSize(arg.scaleA)
                         << (isW4A16ZeroPoint(arg.scaleA) ? "_ZP" : "")
                         << (arg.int4_encoding ? "_U4" : "_S4");

                if(arg.scaleB == hipblaslt_scaling_format::Scalar)
                    name << "_SB";
                else if(arg.scaleB == hipblaslt_scaling_format::Vector)
                    name << "_SBV";
                else if(arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT)
                    name << "_SBMX_32_UE8M0_32_8";
                else if(isBlockScaling(arg.scaleB))
                    name << "_SBMX_" << blockSize(arg.scaleB) << "_" << mxScaleFormatName(arg.scaleB);

                if(arg.scaleC)
                    name << "_SC";

                if(arg.scaleD)
                    name << "_SD";

                if(arg.scaleE)
                    name << "_SAux";

                if(arg.scaleAlpha_vector)
                    name << "_SAV";

                if(arg.device_scalar_alpha)
                    name << "_DSA";

                if(arg.amaxScaleA)
                    name << "_ASA";

                if(arg.amaxScaleB)
                    name << "_ASB";

                if(arg.amaxD)
                    name << "_AMaxD";

                if(arg.grouped_gemm > 0)
                    name << "_GG" << arg.grouped_gemm;

                if(arg.c_equal_d)
                    name << "_C_EQUAL_D";
                if(arg.timing)
                    name << "_TIMING";
                if(arg.placement[0])
                    name << "_PLACE_" << arg.placement;
                if(arg.integer_exact_pattern[0])
                    name << "_IE_" << arg.integer_exact_pattern;
                if(arg.api_method == kApiMethodGroupedC)
                    name << "_APIGroupedC";
                else if(arg.use_ext || arg.grouped_gemm > 0)
                    name << "_APIExt";
                if(arg.use_ext_setproblem)
                    name << "_APIExtSet";
                if(arg.algo_method == 2)
                    name << "_APIAlgoIndex";
                else if(arg.algo_method == 3)
                    name << "_APIAlgoUid";
                else if(arg.algo_method == 1)
                    name << "_APIFindAllAlgo";
                if(arg.use_user_args)
                    name << "_UserArgs";
                if(arg.gsu_vector[0])
                    name << "_GSU" << (int)arg.gsu_vector[0];
                if(arg.wgm_vector[0])
                    name << "_WGM" << (int)arg.wgm_vector[0];
            }

            return std::move(name);
        }
    };

    TEST(ClientUniformSummationOrderGrouped, smoke_GroupedSizesAndStridesAdmitCustomKernel)
    {
        if(hipblaslt_get_arch() != 942)
            GTEST_SKIP() << "The mixed FP8/FP16 custom kernel is specific to gfx942";

        Arguments arg{};
        arg.init();
        arg.grouped_gemm = 2;
        for(int i = 0; i < arg.grouped_gemm; ++i)
        {
            arg.M[i]   = 256;
            arg.N[i]   = 144;
            arg.K[i]   = 32;
            arg.lda[i] = arg.ldc[i] = arg.ldd[i] = arg.M[i];
            arg.ldb[i]                           = arg.K[i];
            arg.stride_a[i]                      = arg.M[i] * arg.K[i];
            arg.stride_b[i]                      = arg.K[i] * arg.N[i];
            arg.stride_c[i] = arg.stride_d[i] = arg.M[i] * arg.N[i];
        }
        arg.transA = arg.transB = 'N';
        arg.a_type              = HIP_R_8F_E4M3_FNUZ;
        arg.compute_type        = HIPBLAS_COMPUTE_32F_FAST_16F;
        arg.compute_input_typeA = arg.compute_input_typeB = HIP_R_16F;
        arg.alpha                                         = 2;
        arg.beta                                          = 1;
        arg.bias_vector                                   = true;
        arg.bias_type                                     = HIP_R_32F;
        arg.scaleA = arg.scaleB = hipblaslt_scaling_format::Scalar;
        arg.initialization      = hipblaslt_initialization::rand_int;
        arg.use_ext = arg.use_ext_setproblem = true;
        arg.algo_method                      = 2;
        arg.uniform_summation_order          = 0;
        arg.unit_check                       = 1;
        arg.iters = arg.cold_iters = 0;

        // A handwritten kernel is refused when uniform order is on. Resolve its
        // index by name because library regeneration can renumber the solutions.
        hipblaslt_local_handle                        lookup;
        std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
        ASSERT_EQ(hipblaslt_ext::getAllAlgos(lookup,
                                             hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM,
                                             HIPBLAS_OP_N,
                                             HIPBLAS_OP_N,
                                             arg.a_type,
                                             arg.b_type,
                                             arg.c_type,
                                             arg.d_type,
                                             arg.compute_type,
                                             candidates),
                  HIPBLAS_STATUS_SUCCESS);
        const std::string kernel
            = "Custom_Cijk_Ailk_Bljk_F8NH_HHS_BH_Bias_GG_AS_SAB_SAV_UserArgs_shortname0_gfx942";
        for(auto& candidate : candidates)
        {
            if(hipblaslt_ext::getSolutionNameFromAlgo(lookup, candidate.algo) == kernel)
            {
                arg.solution_index = hipblaslt_ext::getIndexFromAlgo(candidate.algo);
                break;
            }
        }
        ASSERT_GE(arg.solution_index, 0) << "Required custom kernel is missing: " << kernel;
        testing_matmul(arg);
    }

    // ----------------------------------------------------------------------------
    // Selection by SolutionUID (algo_method 3)
    // ----------------------------------------------------------------------------

    /**
     * Find a SolutionUID that selects a solution supporting the problem of arg.
     *
     * Args:
     *     arg: An NN GEMM, in and out of the same type, with a TensileLite solution.
     *
     * Returns:
     *     The UID of the last algo that getAllAlgos lists with a UID and that supports
     *     the problem, or 0 when there is none. The last one, so that a search that
     *     stops at the first supported algo would not pass the test by chance.
     *
     * Raises:
     *     None. A failed API call fails the test and returns 0.
     */
    uint64_t last_supported_uid(const Arguments& arg)
    {
        hipblaslt_local_handle                        handle;
        std::vector<hipblasLtMatmulHeuristicResult_t> algos;
        EXPECT_EQ(hipblaslt_ext::getAllAlgos(handle,
                                             hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                             HIPBLAS_OP_N,
                                             HIPBLAS_OP_N,
                                             arg.a_type,
                                             arg.b_type,
                                             arg.c_type,
                                             arg.d_type,
                                             arg.compute_type,
                                             algos),
                  HIPBLAS_STATUS_SUCCESS);

        // isAlgoSupported reads the problem, not the buffers, so one byte stands in for each.
        char                        buffer = 0;
        float                       alpha  = 1.0f;
        float                       beta   = 0.0f;
        hipblaslt_ext::GemmInputs   inputs;
        hipblaslt_ext::GemmEpilogue epilogue;
        inputs.setA(&buffer);
        inputs.setB(&buffer);
        inputs.setC(&buffer);
        inputs.setD(&buffer);
        inputs.setAlpha(&alpha);
        inputs.setBeta(&beta);
        hipblaslt_ext::Gemm gemm(handle,
                                 HIPBLAS_OP_N,
                                 HIPBLAS_OP_N,
                                 arg.a_type,
                                 arg.b_type,
                                 arg.c_type,
                                 arg.d_type,
                                 arg.compute_type);
        EXPECT_EQ(gemm.setProblem(arg.M[0], arg.N[0], arg.K[0], 1, epilogue, inputs),
                  HIPBLAS_STATUS_SUCCESS);

        uint64_t lastUid = 0;
        for(auto& candidate : algos)
        {
            const uint64_t uid           = hipblaslt_ext::getUidFromAlgo(handle, candidate.algo);
            size_t         workspaceSize = 0;
            if(uid != 0
               && gemm.isAlgoSupported(candidate.algo, workspaceSize) == HIPBLAS_STATUS_SUCCESS)
                lastUid = uid;
        }
        return lastUid;
    }

    /**
     * Look up one SolutionUID with getAlgosFromUid.
     *
     * Args:
     *     uid: The UID to look up.
     *
     * Returns:
     *     HIPBLAS_STATUS_SUCCESS when the UID names a solution,
     *     HIPBLAS_STATUS_INVALID_VALUE when the library rejects it, and
     *     HIPBLAS_STATUS_NOT_SUPPORTED when no SolutionUID map is loaded.
     *
     * Raises:
     *     None.
     */
    hipblasStatus_t uid_lookup_status(uint64_t uid)
    {
        hipblaslt_local_handle                        handle;
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        return hipblaslt_ext::getAlgosFromUid(handle, {uid}, results);
    }

    // --algo_method uid with a UID runs the solution the UID names, through both the C API
    // and the extension API, and the CPU reference checks the result.
    TEST(MatmulSolutionUid_pre_checkin, an_explicit_uid_runs_the_solution_it_names)
    {
        Arguments arg    = unit_check_case(128, 128, 64, HIP_R_16F);
        arg.algo_method  = 3;
        arg.solution_uid = last_supported_uid(arg);
        ASSERT_NE(arg.solution_uid, 0u) << "No TensileLite solution supports the problem";
#ifdef HIPBLASLT_TEST_NO_UID_MAP
        // A solution keeps its UID without a map, but only the map can look one up.
        EXPECT_EQ(uid_lookup_status(arg.solution_uid), HIPBLAS_STATUS_NOT_SUPPORTED);
        return;
#endif
        ASSERT_EQ(uid_lookup_status(arg.solution_uid), HIPBLAS_STATUS_SUCCESS)
            << "this build ships a SolutionUID map, but getAlgosFromUid cannot look up a UID";

        struct Restore
        {
            ~Restore()
            {
                hipblaslt_bench::algo_selection_observer_for_test = {};
            }
        } restore;
        hipblaslt_local_handle handle;
        size_t                 selections                 = 0;
        hipblaslt_bench::algo_selection_observer_for_test = [&](const auto& selected) {
            ++selections;
            ASSERT_FALSE(selected.empty());
            for(const auto& result : selected)
                EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(handle, result.algo), arg.solution_uid);
        };

        for(bool useExt : {false, true})
        {
            arg.use_ext = useExt;
            SCOPED_TRACE(useExt ? "extension API" : "C API");
            testing_matmul(arg);
        }
        EXPECT_EQ(selections, 2u);
    }

    // A UID the library does not have selects nothing, which is a failure rather than a
    // silent fallback to another solution.
    void run_unknown_uid_case()
    {
        Arguments arg    = unit_check_case(128, 128, 64, HIP_R_16F);
        arg.algo_method  = 3;
        arg.solution_uid = std::numeric_limits<uint64_t>::max();
        testing_matmul(arg);
    }

    // A missing map fails with "NO SolutionUID map" instead, so it does not pass this test.
    TEST(MatmulSolutionUid_pre_checkin, an_unknown_uid_finds_no_solution)
    {
#ifdef HIPBLASLT_TEST_NO_UID_MAP
        EXPECT_EQ(uid_lookup_status(std::numeric_limits<uint64_t>::max()),
                  HIPBLAS_STATUS_NOT_SUPPORTED);
#else
        EXPECT_EQ(uid_lookup_status(std::numeric_limits<uint64_t>::max()),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_FATAL_FAILURE(run_unknown_uid_case(), "NO solution found!");
#endif
    }

    // A UID the library has, but whose solution is for another data type, is not
    // replaced by a solution that supports the problem.
    void run_unsupported_uid_case()
    {
        const uint64_t f32Uid = last_supported_uid(unit_check_case(128, 128, 64, HIP_R_32F));
        ASSERT_NE(f32Uid, 0u) << "No TensileLite f32 solution has a UID";
        Arguments arg    = unit_check_case(128, 128, 64, HIP_R_16F);
        arg.algo_method  = 3;
        arg.solution_uid = f32Uid;
        testing_matmul(arg);
    }

    TEST(MatmulSolutionUid_pre_checkin,
         a_uid_whose_solution_does_not_support_the_problem_finds_none)
    {
#ifdef HIPBLASLT_TEST_NO_UID_MAP
        const uint64_t f32Uid = last_supported_uid(unit_check_case(128, 128, 64, HIP_R_32F));
        ASSERT_NE(f32Uid, 0u) << "No TensileLite f32 solution has a UID";
        EXPECT_EQ(uid_lookup_status(f32Uid), HIPBLAS_STATUS_NOT_SUPPORTED);
#else
        EXPECT_FATAL_FAILURE(run_unsupported_uid_case(), "NO solution found!");
#endif
    }

#ifndef HIPBLASLT_TEST_NO_UID_MAP
    // The same selection in a case that expects no solution passes, as it does for
    // the other algo methods.
    TEST(MatmulSolutionUid_pre_checkin, a_case_expecting_no_solution_accepts_an_unsupported_uid)
    {
        const uint64_t f32Uid = last_supported_uid(unit_check_case(128, 128, 64, HIP_R_32F));
        ASSERT_NE(f32Uid, 0u) << "No TensileLite f32 solution has a UID";
        Arguments arg          = unit_check_case(128, 128, 64, HIP_R_16F);
        arg.algo_method        = 3;
        arg.solution_uid       = f32Uid;
        arg.expect_no_solution = 1;
        testing_matmul(arg);
    }

    /// Clears the UID selection hooks of the bench when a case ends.
    struct RestoreUidSelectionHooks
    {
        ~RestoreUidSelectionHooks()
        {
            hipblaslt_bench::search_keys_for_test             = {};
            hipblaslt_bench::uid_lookup_for_test              = {};
            hipblaslt_bench::algo_selection_observer_for_test = {};
        }
    };

    // A UID search goes on past a batch whose UIDs all miss, and tries the
    // candidates of a batch in which getAlgosFromUid rejects a UID, as it does
    // for a UID whose map entry names another solution.
    TEST(MatmulSolutionUid_pre_checkin, a_uid_search_tries_past_uids_that_do_not_resolve)
    {
        Arguments arg    = unit_check_case(128, 128, 64, HIP_R_16F);
        arg.algo_method  = 3;
        arg.solution_uid = 0;
        const uint64_t valid = last_supported_uid(arg);
        ASSERT_NE(valid, 0u) << "No TensileLite solution supports the problem";

        RestoreUidSelectionHooks restore;
        // Zero is the only value that is never a stored SolutionUID.
        constexpr uint64_t       dead         = 0;
        size_t                   discovered   = 0;
        hipblaslt_bench::search_keys_for_test = [&](std::vector<uint64_t>& keys) {
            discovered = keys.size();
            // The search asks for 100 UIDs at a time, so the first batch is all
            // misses and the second, the last, holds the only UID that resolves
            // between two that do not.
            keys.assign(100, dead);
            keys.insert(keys.end(), {dead, valid, dead});
        };
        hipblaslt_local_handle handle;
        size_t                 selections                 = 0;
        hipblaslt_bench::algo_selection_observer_for_test = [&](const auto& selected) {
            ++selections;
            ASSERT_FALSE(selected.empty());
            for(const auto& result : selected)
                EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(handle, result.algo), valid);
        };
        testing_matmul(arg);
        EXPECT_GT(discovered, 0u) << "the search discovered no UIDs";
        EXPECT_EQ(selections, 1u);
    }

    // Selects by `uid`, or searches with 0.
    void run_uid_selection(uint64_t uid)
    {
        Arguments arg    = unit_check_case(128, 128, 64, HIP_R_16F);
        arg.algo_method  = 3;
        arg.solution_uid = uid;
        testing_matmul(arg);
    }

    // A map for another architecture than the device's is reported as such, not
    // as a UID the library does not have.
    TEST(MatmulSolutionUid_pre_checkin, a_map_for_another_architecture_is_reported_as_such)
    {
        RestoreUidSelectionHooks restore;
        hipblaslt_bench::uid_lookup_for_test
            = [](const auto&, auto&) { return HIPBLAS_STATUS_ARCH_MISMATCH; };
        EXPECT_FATAL_FAILURE(run_uid_selection(std::numeric_limits<uint64_t>::max()),
                             "SolutionUID map for another architecture");
        EXPECT_FATAL_FAILURE(run_uid_selection(0), "SolutionUID map for another architecture");
    }

    // A search with no UID to try still asks the map, with an empty lookup, so a
    // missing map or one for another architecture is not reported as a catalog
    // whose solutions have no UIDs.
    TEST(MatmulSolutionUid_pre_checkin, a_search_with_no_uids_still_reports_the_map)
    {
        RestoreUidSelectionHooks restore;
        size_t                   emptyLookups = 0;
        hipblasStatus_t          lookupStatus = HIPBLAS_STATUS_ARCH_MISMATCH;
        hipblaslt_bench::search_keys_for_test = [](std::vector<uint64_t>& keys) { keys.clear(); };
        hipblaslt_bench::uid_lookup_for_test  = [&](const auto& keys, auto&) {
            emptyLookups += keys.empty();
            return lookupStatus;
        };
        EXPECT_FATAL_FAILURE(run_uid_selection(0), "SolutionUID map for another architecture");
        lookupStatus = HIPBLAS_STATUS_NOT_SUPPORTED;
        EXPECT_FATAL_FAILURE(run_uid_selection(0), "NO SolutionUID map");
        EXPECT_EQ(emptyLookups, 2u);
    }
#endif

    TEST_P(matmul_test, matmul)
    {
        SKIP_UNLESS_SELECTED_BY_FILTER();
        run_test_on_devices(GetParam(), matmul_testing{});
    }
    INSTANTIATE_TEST_CATEGORIES(matmul_test);

    // ----------------------------------------------------------------------------
    // MX scale layout on the TensileLite path
    // ----------------------------------------------------------------------------

    // HIPBLASLT_USE_ROCROLLER=0 keeps block-scaled problems on TensileLite, where
    // packed scales used to run a HostPreSwizzle kernel and fail the norm check.
    struct tensile_mx_layout_testing : hipblaslt_test_valid
    {
        void operator()(const Arguments& arg)
        {
            test_env::ScopedEnv rocRoller("HIPBLASLT_USE_ROCROLLER", "0");
            testing_matmul(arg);
        }
    };

    struct tensile_mx_layout_test
        : RocBlasLt_Test<tensile_mx_layout_test, tensile_mx_layout_testing>
    {
        static bool type_filter(const Arguments& arg)
        {
            return type_filter_functor{}(arg);
        }

        static bool function_filter(const Arguments& arg)
        {
            return !strcmp(arg.function, "tensile_mx_layout");
        }

        static std::string name_suffix(const Arguments& arg)
        {
            return matmul_test::name_suffix(arg);
        }
    };

    TEST_P(tensile_mx_layout_test, matmul)
    {
        if(GetParam().scaleA == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT)
        {
            tensile_mx_layout_testing{}(GetParam());
            return;
        }

        // Packed scales either find a kernel that reads them, and then must match
        // the reference, or find none. Today every gfx950 kernel for these FP8 and
        // FP4 types is HostPreSwizzle, so they find none.
        ::testing::TestPartResultArray results;
        {
            ::testing::ScopedFakeTestPartResultReporter reporter(
                ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD,
                &results);
            tensile_mx_layout_testing{}(GetParam());
        }
        const bool noKernel
            = results.size() == 1 && results.GetTestPartResult(0).fatally_failed()
              && std::strstr(results.GetTestPartResult(0).message(), "NO solution found!")
                     != nullptr;
        if(noKernel)
            return;
        for(int i = 0; i < results.size(); i++)
        {
            const auto& r = results.GetTestPartResult(i);
            if(r.failed())
                ADD_FAILURE_AT(r.file_name() ? r.file_name() : "", r.line_number()) << r.message();
        }
    }
    // The MX layout data is gfx950-only. An empty suite is expected on other GPUs,
    // including on Windows, where INSTANTIATE_TEST_CATEGORIES does not allow it.
    GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(tensile_mx_layout_test);
    INSTANTIATE_TEST_CATEGORY(tensile_mx_layout_test, _);

    TEST(HostUnitTensileMxLayout, smoke_allows_empty_parameterized_suite)
    {
        // Inspect registration because CI's tier filters do not run GoogleTestVerification.
        const auto* tests = ::testing::UnitTest::GetInstance();
        for(int i = 0; i < tests->total_test_suite_count(); ++i)
        {
            const auto* suite = tests->GetTestSuite(i);
            if(std::strcmp(suite->name(), "GoogleTestVerification") != 0)
                continue;
            for(int j = 0; j < suite->total_test_count(); ++j)
                EXPECT_STRNE("UninstantiatedParameterizedTestSuite<tensile_mx_layout_test>",
                             suite->GetTestInfo(j)->name());
        }
    }

#ifdef HIPBLASLT_USE_ROCROLLER
    // ----------------------------------------------------------------------------
    // rocRoller
    // ----------------------------------------------------------------------------

    struct rocroller_predicate_testing : hipblaslt_test_valid
    {
        void operator()(const Arguments& arg)
        {
            testing_matmul(arg);
        }
    };

    struct rocroller_predicate_test
        : RocBlasLt_Test<rocroller_predicate_test, rocroller_predicate_testing>
    {
        static bool type_filter(const Arguments& arg)
        {
            return type_filter_functor{}(arg);
        }

        static bool function_filter(const Arguments& arg)
        {
            return !strcmp(arg.function, "rocroller_predicate");
        }

        static std::string name_suffix(const Arguments& arg)
        {
            return matmul_test::name_suffix(arg);
        }
    };

    TEST_P(rocroller_predicate_test, unrollXYK)
    {
        // rocRoller has predicates that check the dimensions (M/N/K) must be
        // multiples of the work group sizes. This test set the K dimension
        // to not be a multiple, and thus we shall see failure.
        EXPECT_FATAL_FAILURE(rocroller_predicate_testing{}(GetParam()), "NO solution found!");
    }
    INSTANTIATE_TEST_CATEGORIES(rocroller_predicate_test);
#else
    // ----------------------------------------------------------------------------
    // rocRoller-routed GEMMs on a build without rocRoller, served only by the
    // checked-in rocRoller kernels
    // ----------------------------------------------------------------------------

    struct rocroller_off_testing : hipblaslt_test_valid
    {
        void operator()(const Arguments& arg)
        {
            testing_matmul(arg);
        }
    };

    struct rocroller_off_test : RocBlasLt_Test<rocroller_off_test, rocroller_off_testing>
    {
        static bool type_filter(const Arguments& arg)
        {
            return type_filter_functor{}(arg);
        }

        static bool function_filter(const Arguments& arg)
        {
            return !strcmp(arg.function, "rocroller_off_matmul");
        }

        static std::string name_suffix(const Arguments& arg)
        {
            return matmul_test::name_suffix(arg);
        }
    };

    TEST_P(rocroller_off_test, matmul)
    {
        run_test_on_devices(GetParam(), rocroller_off_testing{});
    }
    INSTANTIATE_TEST_CATEGORIES(rocroller_off_test);
#endif

    // Complex fp16/bf16 (gfx1251): round-to-nearest-even packing, which the YAML integer cases
    // cannot observe. D = alpha*A*B + beta*C with constant A, B and C.
    std::vector<std::complex<float>> run_complex_lowp(hipDataType         type,
                                                      hipDataType         to,
                                                      int64_t             m,
                                                      int64_t             n,
                                                      int64_t             k,
                                                      std::complex<float> a,
                                                      std::complex<float> b,
                                                      std::complex<float> c,
                                                      std::complex<float> alpha,
                                                      std::complex<float> beta)
    {
        auto upload = [](HipDeviceBuffer& dev, hipDataType t, size_t count, std::complex<float> v) {
            std::vector<char> host(count * realDataTypeSize(t));
            for(size_t i = 0; i < count; ++i)
                hipblaslt_complex::store(host.data() + i * realDataTypeSize(t), t, v);
            EXPECT_EQ(hipMemcpy(dev.buf(), host.data(), host.size(), hipMemcpyHostToDevice),
                      hipSuccess);
        };
        HipDeviceBuffer da(type, m * k), db(type, k * n), dc(to, m * n), dd(to, m * n);
        upload(da, type, m * k, a);
        upload(db, type, k * n, b);
        upload(dc, to, m * n, c);
        hipblaslt_local_handle        handle;
        hipblaslt_local_matrix_layout la(m, k, m, type), lb(k, n, k, type), lc(m, n, m, to),
            ld(m, n, m, to);
        hipblaslt_local_matmul_descr desc(
            HIPBLAS_OP_N, HIPBLAS_OP_N, HIPBLAS_COMPUTE_32F, HIP_C_32F);
        hipblaslt_local_preference       pref;
        hipblasLtMatmulHeuristicResult_t heuristic{};
        int                              count = 0;
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                      handle, desc, la, lb, lc, ld, pref, 1, &heuristic, &count),
                  HIPBLAS_STATUS_SUCCESS);
        if(count != 1)
        {
            ADD_FAILURE() << "no complex fp16/bf16 solution found";
            return {};
        }
        EXPECT_EQ(hipblasLtMatmul(handle, desc, &alpha, da.buf(), la, db.buf(), lb, &beta,
                                  dc.buf(), lc, dd.buf(), ld, &heuristic.algo, nullptr, 0, nullptr),
                  HIPBLAS_STATUS_SUCCESS);
        std::vector<char> host(m * n * realDataTypeSize(to));
        EXPECT_EQ(hipMemcpy(host.data(), dd.buf(), host.size(), hipMemcpyDeviceToHost), hipSuccess);
        std::vector<std::complex<float>> result(m * n);
        for(size_t i = 0; i < result.size(); ++i)
            result[i] = hipblaslt_complex::load(host.data() + i * realDataTypeSize(to), to);
        return result;
    }

    // alpha*(1+si*i)*1 + beta*(c+si*c*i) with alpha = sa, beta = sa/2 gives sa*(1+c/2)*(1+si*i):
    //   c = ulp:         tie 1+ulp/2   -> 1        (even is below; rejects ties away from zero)
    //   c = 3*ulp:       tie 1+3ulp/2  -> 1+2*ulp  (even is above; rejects ties toward zero)
    //   c = 2-ulp:       tie 2-ulp/2   -> 2        (rounding carries into the exponent)
    //   c = ulp*(1+ulp): just above a tie -> 1+ulp (rejects truncation)
    // Signs (sa, si) cover positive, negative and mixed-sign components.
    TEST(smoke_matmul_complex_lowp, RoundToNearestEvenOnStore)
    {
        if(hipblaslt_get_arch() != 1251)
            GTEST_SKIP() << "complex fp16/bf16 kernels are gfx1251 only";
        for(auto type : {HIP_C_16F, HIP_C_16BF})
        {
            const float                   ulp     = std::ldexp(1.f, type == HIP_C_16F ? -10 : -7);
            const std::pair<float, float> cases[] = {{ulp, 1.f},
                                                     {3.f * ulp, 1.f + 2.f * ulp},
                                                     {2.f - ulp, 2.f},
                                                     {ulp * (1.f + ulp), 1.f + ulp}};
            const std::pair<float, float> signs[] = {{1.f, 1.f}, {-1.f, 1.f}, {1.f, -1.f}};
            for(auto [c, expected] : cases)
                for(auto [sa, si] : signs)
                    for(auto value : run_complex_lowp(type,
                                                      type,
                                                      16,
                                                      16,
                                                      1,
                                                      {1, si},
                                                      {1, 0},
                                                      {c, si * c},
                                                      {sa, 0},
                                                      {0.5f * sa, 0}))
                    {
                        EXPECT_FLOAT_EQ(value.real(), sa * expected);
                        EXPECT_FLOAT_EQ(value.imag(), sa * si * expected);
                    }
        }
    }

} // namespace

namespace
{
    // A pointer to the protected base member can also inspect the client's base reference.
    struct GemmDataAccess : hipblaslt_ext::GemmInstance
    {
        static const std::shared_ptr<void>& data(hipblaslt_ext::GemmInstance& gemm)
        {
            return gemm.*(&GemmDataAccess::m_data);
        }
    };

    void expectScheduling(hipblaslt_ext::GemmInstance& gemm, int32_t sm, int32_t mode)
    {
        const bool grouped = gemm.getGemmType() == hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM;
        ASSERT_EQ(gemm.getGemmCount(), grouped ? 2u : 1u);
        for(size_t i = 0; i < gemm.getGemmCount(); ++i)
        {
            SCOPED_TRACE(i);
            int32_t actualSm = -42, actualMode = -42;
            ASSERT_TRUE(hipblaslt_gemm_scheduling_for_test(
                GemmDataAccess::data(gemm), grouped, i, &actualSm, &actualMode));
            EXPECT_EQ(actualSm, sm);
            EXPECT_EQ(actualMode, mode);
        }
    }

    struct SchedulingProblem
    {
        hipblaslt_local_handle       handle;
        hipblaslt_local_matmul_descr desc{
            HIPBLAS_OP_T, HIPBLAS_OP_N, HIPBLAS_COMPUTE_32F, HIP_R_32F};
        hipblaslt_local_matrix_layout layout{64, 64, 64, HIP_R_16F};
        device_vector<unsigned char>  storage{4 * 64 * 64 * 2};
        float                         alpha = 1, beta = 0;

        std::unique_ptr<hipblaslt_ext::GemmInstance> make(bool grouped, bool sizes = true)
        {
            std::unique_ptr<hipblaslt_ext::GemmInstance> gemm;
            if(grouped)
                gemm = std::make_unique<hipblaslt_ext::GroupedGemm>(handle,
                                                                    HIPBLAS_OP_T,
                                                                    HIPBLAS_OP_N,
                                                                    HIP_R_16F,
                                                                    HIP_R_16F,
                                                                    HIP_R_16F,
                                                                    HIP_R_16F,
                                                                    HIPBLAS_COMPUTE_32F);
            else
                gemm = std::make_unique<hipblaslt_ext::Gemm>(handle,
                                                             HIPBLAS_OP_T,
                                                             HIPBLAS_OP_N,
                                                             HIP_R_16F,
                                                             HIP_R_16F,
                                                             HIP_R_16F,
                                                             HIP_R_16F,
                                                             HIPBLAS_COMPUTE_32F);
            set(*gemm, sizes);
            return gemm;
        }

        void set(hipblaslt_ext::GemmInstance& gemm, bool sizes)
        {
            ASSERT_EQ(storage.memcheck(), hipSuccess);
            const bool grouped
                = gemm.getGemmType() == hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM;
            auto* bytes = static_cast<unsigned char*>(storage);
            void* a     = bytes;
            void* b     = bytes + 64 * 64 * 2;
            void* c     = bytes + 2 * 64 * 64 * 2;
            void* d     = bytes + 3 * 64 * 64 * 2;
            if(sizes)
            {
                hipblaslt_ext::GemmInputs inputs;
                inputs.setA(a);
                inputs.setB(b);
                inputs.setC(c);
                inputs.setD(d);
                inputs.setAlpha(&alpha);
                inputs.setBeta(&beta);
                hipblaslt_ext::GemmEpilogue epilogue;
                epilogue.setScalingAType(HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F);
                epilogue.setScalingBType(HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F);
                if(grouped)
                {
                    std::vector<int64_t>                     dimensions(2, 64), batches(2, 1);
                    std::vector<hipblaslt_ext::GemmInputs>   in(2, inputs);
                    std::vector<hipblaslt_ext::GemmEpilogue> ep(2, epilogue);
                    ASSERT_EQ(static_cast<hipblaslt_ext::GroupedGemm&>(gemm).setProblem(
                                  dimensions, dimensions, dimensions, batches, ep, in),
                              HIPBLAS_STATUS_SUCCESS);
                }
                else
                    ASSERT_EQ(static_cast<hipblaslt_ext::Gemm&>(gemm).setProblem(
                                  64, 64, 64, 1, epilogue, inputs),
                              HIPBLAS_STATUS_SUCCESS);
            }
            else if(grouped)
            {
                std::vector<hipblasLtMatmulDesc_t>   descriptors(2, desc);
                std::vector<hipblasLtMatrixLayout_t> layouts(2, layout);
                std::vector<void*>                   alphas(2, &alpha), betas(2, &beta);
                std::vector<void*>                   as(2, a), bs(2, b), cs(2, c), ds(2, d);
                ASSERT_EQ(static_cast<hipblaslt_ext::GroupedGemm&>(gemm).setProblem(descriptors,
                                                                                    alphas,
                                                                                    as,
                                                                                    layouts,
                                                                                    bs,
                                                                                    layouts,
                                                                                    betas,
                                                                                    cs,
                                                                                    layouts,
                                                                                    ds,
                                                                                    layouts),
                          HIPBLAS_STATUS_SUCCESS);
            }
            else
                ASSERT_EQ(static_cast<hipblaslt_ext::Gemm&>(gemm).setProblem(
                              desc, &alpha, a, layout, b, layout, &beta, c, layout, d, layout),
                          HIPBLAS_STATUS_SUCCESS);
        }
    };

    class ClientScheduling : public ::testing::TestWithParam<bool>
    {
    };

    TEST_P(ClientScheduling, smoke_SetterPersistsAndRejectsInvalidModes)
    {
        SchedulingProblem problem;
        ASSERT_EQ(hipblasLtSetSmCountTarget(problem.handle, 7), HIPBLAS_STATUS_SUCCESS);
        auto                      gemm = problem.make(GetParam());
        hipblasLtMatmulAlgo_t     algo{};
        size_t                    workspace = 0;
        hipblaslt_ext::GemmTuning tuning;
        for(auto mode : {HIPBLASLT_STREAMK_TILE_SCHEDULING_ON,
                         HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO,
                         HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF})
        {
            SCOPED_TRACE(mode);
            gemm->setStreamKTileSchedulingMode(mode);
            problem.set(*gemm, true);
            // Support applies the request even when this candidate is refused.
            static_cast<void>(gemm->isAlgoSupported(algo, workspace));
            expectScheduling(*gemm, 7, mode);
            // 3 is representable by the enum but is not a supported mode.
            EXPECT_THROW(gemm->setStreamKTileSchedulingMode(
                             static_cast<hipblasLtStreamKTileSchedulingMode_t>(3)),
                         std::invalid_argument);
            static_cast<void>(gemm->isAlgoSupported(algo, tuning, workspace));
            expectScheduling(*gemm, 7, mode);
        }
    }

    TEST_P(ClientScheduling, smoke_DescriptorModeSurvivesSupportChecks)
    {
        SchedulingProblem problem;
        int32_t           mode = HIPBLASLT_STREAMK_TILE_SCHEDULING_ON;
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(problem.desc,
                                                  HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                                                  &mode,
                                                  sizeof(mode)),
                  HIPBLAS_STATUS_SUCCESS);
        auto                  gemm = problem.make(GetParam(), false);
        hipblasLtMatmulAlgo_t algo{};
        size_t                workspace = 0;
        static_cast<void>(gemm->isAlgoSupported(algo, workspace));
        expectScheduling(*gemm, 0, mode);
        hipblaslt_ext::GemmTuning tuning;
        static_cast<void>(gemm->isAlgoSupported(algo, tuning, workspace));
        expectScheduling(*gemm, 0, mode);
        gemm->setStreamKTileSchedulingMode(HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF);
        static_cast<void>(gemm->isAlgoSupported(algo, workspace));
        expectScheduling(*gemm, 0, HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF);
    }

    TEST_P(ClientScheduling, smoke_HeuristicPreferenceReplacesInstanceMode)
    {
        SchedulingProblem problem;
        auto              gemm = problem.make(GetParam());
        gemm->setStreamKTileSchedulingMode(HIPBLASLT_STREAMK_TILE_SCHEDULING_ON);
        hipblaslt_ext::GemmPreference pref;
        pref.setMaxWorkspaceBytes(32 * 1024 * 1024);
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        ASSERT_EQ(gemm->algoGetHeuristic(1, pref, results), HIPBLAS_STATUS_SUCCESS);
        expectScheduling(*gemm, 0, HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF);

        pref.setStreamKTileSchedulingMode(HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO);
        ASSERT_EQ(gemm->algoGetHeuristic(1, pref, results), HIPBLAS_STATUS_SUCCESS);
        expectScheduling(*gemm, 0, HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO);
    }

    // The summation order of a descriptor wins over the handle's, and a preference of -1 goes back
    // to it after an override. This reads the order from the problem, because on many devices it
    // changes no algorithm.
    TEST_P(ClientScheduling, smoke_DescriptorOrderReturnsAfterAPreference)
    {
        const bool       grouped   = GetParam();
        constexpr int    count     = 20;
        constexpr size_t workspace = 32 * 1024 * 1024;
        for(int32_t order : {0, 1})
        {
            SCOPED_TRACE("descriptor order " + std::to_string(order));
            SchedulingProblem problem;
            ASSERT_EQ(hipblasLtSetUniformSummationOrder(problem.handle, 1 - order),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(
                hipblasLtMatmulDescSetAttribute(problem.desc,
                                                HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT,
                                                &order,
                                                sizeof(order)),
                HIPBLAS_STATUS_SUCCESS);
            auto       gemm        = problem.make(grouped, false);
            const auto expectOrder = [&](int32_t expected) {
                for(size_t i = 0; i < gemm->getGemmCount(); ++i)
                {
                    int32_t actual = -42;
                    ASSERT_TRUE(hipblaslt_gemm_uniform_summation_order_for_test(
                        GemmDataAccess::data(*gemm), grouped, i, &actual));
                    EXPECT_EQ(actual, expected) << "gemm " << i;
                }
            };
            const auto indexes = [](std::vector<hipblasLtMatmulHeuristicResult_t>& results) {
                std::vector<int> out;
                for(auto& result : results)
                    out.push_back(hipblaslt_ext::getIndexFromAlgo(result.algo));
                return out;
            };

            // No setProblem between the queries: each has to undo the one before it.
            hipblaslt_ext::GemmPreference pref;
            pref.setMaxWorkspaceBytes(workspace);
            std::vector<hipblasLtMatmulHeuristicResult_t> results;
            for(int32_t preferred : {-1, 1 - order, -1})
            {
                SCOPED_TRACE("preference " + std::to_string(preferred));
                pref.setUniformSummationOrder(preferred);
                ASSERT_EQ(gemm->algoGetHeuristic(count, pref, results), HIPBLAS_STATUS_SUCCESS);
                expectOrder(preferred == -1 ? order : preferred);
                if(grouped || preferred != -1)
                    continue;

                // The C interface has to offer the same algorithms for this descriptor.
                hipblaslt_local_preference limit;
                ASSERT_EQ(
                    hipblasLtMatmulPreferenceSetAttribute(limit,
                                                          HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                          &workspace,
                                                          sizeof(workspace)),
                    HIPBLAS_STATUS_SUCCESS);
                std::vector<hipblasLtMatmulHeuristicResult_t> viaC(count);
                int                                           returned = 0;
                ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(problem.handle,
                                                          problem.desc,
                                                          problem.layout,
                                                          problem.layout,
                                                          problem.layout,
                                                          problem.layout,
                                                          limit,
                                                          count,
                                                          viaC.data(),
                                                          &returned),
                          HIPBLAS_STATUS_SUCCESS);
                viaC.resize(returned);
                EXPECT_EQ(indexes(results), indexes(viaC));
            }
        }
    }

    TEST_P(ClientScheduling, smoke_InitializeAppliesModeBeforeRejectingAnUnknownIndex)
    {
        SchedulingProblem     problem;
        auto                  gemm = problem.make(GetParam());
        hipblasLtMatmulAlgo_t algo{};
        constexpr int         unknownIndex = std::numeric_limits<int>::max();
        std::memcpy(algo.data, &unknownIndex, sizeof(unknownIndex));
        hipblaslt_ext::GemmTuning tuning;
        for(bool tuned : {false, true})
        {
            SCOPED_TRACE(tuned ? "tuned initialize" : "initialize");
            const auto mode = tuned ? HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO
                                    : HIPBLASLT_STREAMK_TILE_SCHEDULING_ON;
            gemm->setStreamKTileSchedulingMode(mode);
            problem.set(*gemm, true);
            EXPECT_EQ(tuned ? gemm->initialize(algo, tuning, nullptr, false)
                            : gemm->initialize(algo, nullptr, false),
                      HIPBLAS_STATUS_INVALID_VALUE);
            expectScheduling(*gemm, 0, mode);
        }
    }

    INSTANTIATE_TEST_SUITE_P(SingleAndGrouped, ClientScheduling, ::testing::Bool());

    void checkHybridHeuristicBackfill(hipblasLtHandle_t       handle,
                                      hipblasLtMatmulDesc_t   desc,
                                      hipblasLtMatrixLayout_t a,
                                      hipblasLtMatrixLayout_t b,
                                      hipblasLtMatrixLayout_t cd,
                                      uint64_t                workspaceBytes,
                                      int                     requested)
    {
        hipblasLtMatmulPreference_t pref = nullptr;
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        const auto destroy = std::unique_ptr<std::remove_pointer_t<hipblasLtMatmulPreference_t>,
                                             decltype(&hipblasLtMatmulPreferenceDestroy)>(
            pref, hipblasLtMatmulPreferenceDestroy);
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref,
                                                        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &workspaceBytes,
                                                        sizeof(workspaceBytes)),
                  HIPBLAS_STATUS_SUCCESS);

        // Force only the ranked lookup to miss. The real size-independent
        // catalog and the production top-up path still handle every result.
        struct RankedMiss
        {
            RankedMiss()
            {
                rocblaslt_testing_set_solution_lookup_miss_for_test(
                    rocblaslt_testing_solution_lookup_miss_ranked);
            }
            ~RankedMiss()
            {
                rocblaslt_testing_set_solution_lookup_miss_for_test(
                    rocblaslt_testing_solution_lookup_miss_none);
            }
        } rankedMiss;
        const float alpha = 1, beta = 0;
        for(const int32_t mode :
            {HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF, HIPBLASLT_STREAMK_TILE_SCHEDULING_ON})
        {
            SCOPED_TRACE(mode);
            ASSERT_EQ(
                hipblasLtMatmulDescSetAttribute(
                    desc, HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT, &mode, sizeof(mode)),
                HIPBLAS_STATUS_SUCCESS);
            std::vector<hipblasLtMatmulHeuristicResult_t> results(requested);
            int                                           count = 0;
            ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                          handle, desc, a, b, cd, cd, pref, requested, results.data(), &count),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_GT(count, 0) << "backfill must still return a supported algorithm";
            ASSERT_LT(count, requested) << "check the entire size-independent result list";
            bool        foundHybrid = false;
            bool        foundStatic = false;
            std::string firstUnexpected;
            for(int i = 0; i < count; ++i)
            {
                auto&      algo = results[i].algo;
                const auto name = hipblaslt_ext::getKernelNameFromAlgo(handle, algo);
                const bool hybrid = name.find("_WAH_") != std::string::npos;
                foundHybrid |= hybrid;
                if(mode == HIPBLASLT_STREAMK_TILE_SCHEDULING_ON)
                {
                    size_t workspace = 0;
                    const bool supported
                        = hipblaslt_ext::matmulIsAlgoSupported(
                              handle, desc, &alpha, a, b, &beta, cd, cd, algo, workspace)
                          == HIPBLAS_STATUS_SUCCESS;
                    if(firstUnexpected.empty()
                       && (hybrid || name.find("_WADWQ_") != std::string::npos || !supported))
                        firstUnexpected = name;
                    foundStatic |= supported && name.find("_WASG_") != std::string::npos;
                }
            }
            if(mode == HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF)
                EXPECT_TRUE(foundHybrid) << "backfill must see a Hybrid candidate in static mode";
            else
            {
                EXPECT_TRUE(foundStatic)
                    << "backfill must keep a supported static StreamK candidate";
                EXPECT_TRUE(firstUnexpected.empty())
                    << "backfill returned an unsupported candidate: " << firstUnexpected;
            }
        }
    }

    void checkHybridScheduling(hipDeviceProp_t const& properties,
                               int                    device,
                               bool                   mockMismatch,
                               bool                   autoMode = false)
    {
        const auto hardware = TensileLite::hip::GetDevice(properties, device);
        ASSERT_NE(hardware, nullptr);
        const bool queueUnsupported = TensileLite::StreamK::Dynamic::queueUnsupported(*hardware);
        ::testing::Test::RecordProperty("work_stealing_available", !queueUnsupported);
        if(mockMismatch)
            ASSERT_TRUE(queueUnsupported);

        // Reload after the environment guards restore their saved values.
        struct ReloadDebugOnExit
        {
            ~ReloadDebugOnExit()
            {
                TensileLite::Debug::Instance().reloadDebugBitsForTest();
            }
        } reloadDebug;
        test_env::ScopedEnv debugBits("TENSILE_DB", "64");
        test_env::ScopedEnv forceMode("TENSILE_PERSISTENT_HYBRID_FORCE_MODE", "-1");
        TensileLite::Debug::Instance().reloadDebugBitsForTest();

        hipblaslt_local_handle handle;
        ASSERT_EQ(hipblasLtSetUniformSummationOrder(handle, 0), HIPBLAS_STATUS_SUCCESS);
        hipblaslt_ext::Gemm gemm(handle,
                                 HIPBLAS_OP_T,
                                 HIPBLAS_OP_N,
                                 HIP_R_16BF,
                                 HIP_R_16BF,
                                 HIP_R_16BF,
                                 HIP_R_16BF,
                                 HIPBLAS_COMPUTE_32F);
        // The small TN problem admits the shipped Hybrid kernels. The AUTO
        // problem has at least 400 tiles for macrotiles up to 256x256.
        const int64_t           m = autoMode ? 5120 : 32;
        const int64_t           n = autoMode ? 5120 : 128;
        constexpr int64_t       k = 256;
        device_vector<uint16_t> storage(m * k + n * k + 2 * m * n);
        ASSERT_EQ(storage.memcheck(), hipSuccess);
        auto*                     data  = static_cast<uint16_t*>(storage);
        float                     alpha = 1, beta = 0;
        hipblaslt_ext::GemmInputs inputs;
        inputs.setA(data);
        inputs.setB(data + m * k);
        inputs.setC(data + m * k + n * k);
        inputs.setD(data + m * k + n * k + m * n);
        inputs.setAlpha(&alpha);
        inputs.setBeta(&beta);
        hipblaslt_ext::GemmEpilogue epilogue;
        epilogue.setScalingAType(HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F);
        epilogue.setScalingBType(HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F);
        ASSERT_EQ(gemm.setProblem(m, n, k, 1, epilogue, inputs), HIPBLAS_STATUS_SUCCESS);
        constexpr size_t workspaceBytes = 32 * 1024 * 1024;
        gemm.setMaxWorkspaceBytes(workspaceBytes);
        std::vector<hipblasLtMatmulHeuristicResult_t> algorithms;
        ASSERT_EQ(hipblaslt_ext::getAllAlgos(handle,
                                             gemm.getGemmType(),
                                             HIPBLAS_OP_T,
                                             HIPBLAS_OP_N,
                                             HIP_R_16BF,
                                             HIP_R_16BF,
                                             HIP_R_16BF,
                                             HIP_R_16BF,
                                             HIPBLAS_COMPUTE_32F,
                                             algorithms),
                  HIPBLAS_STATUS_SUCCESS);
        auto candidate = std::find_if(algorithms.begin(), algorithms.end(), [&](auto& result) {
            const auto name = hipblaslt_ext::getKernelNameFromAlgo(handle, result.algo);
            if(name.find("_TPSSK_") == std::string::npos || name.find("_WAH_") == std::string::npos)
                return false;
            // Use a runnable static candidate even when the work-stealing path
            // is unavailable. Check the ON rejection below, outside selection.
            for(auto mode :
                {HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF, HIPBLASLT_STREAMK_TILE_SCHEDULING_ON})
            {
                if(queueUnsupported && mode == HIPBLASLT_STREAMK_TILE_SCHEDULING_ON)
                    continue;
                gemm.setStreamKTileSchedulingMode(mode);
                size_t required = 0;
                if(gemm.isAlgoSupported(result.algo, required) != HIPBLAS_STATUS_SUCCESS
                   || required > workspaceBytes)
                    return false;
            }
            return true;
        });
        ASSERT_NE(candidate, algorithms.end()) << "no runnable BF16 Hybrid kernel";
        ::testing::Test::RecordProperty(
            "kernel_name", hipblaslt_ext::getKernelNameFromAlgo(handle, candidate->algo));
        SCOPED_TRACE(hipblaslt_ext::getKernelNameFromAlgo(handle, candidate->algo));
        device_vector<unsigned char> workspace(workspaceBytes);
        ASSERT_EQ(workspace.memcheck(), hipSuccess);
        if(queueUnsupported && !autoMode)
        {
            hipblaslt_local_matmul_descr desc{
                HIPBLAS_OP_T, HIPBLAS_OP_N, HIPBLAS_COMPUTE_32F, HIP_R_32F};
            hipblaslt_local_matrix_layout a{256, 32, 256, HIP_R_16BF};
            hipblaslt_local_matrix_layout b{256, 128, 256, HIP_R_16BF};
            hipblaslt_local_matrix_layout cd{32, 128, 32, HIP_R_16BF};
            const int32_t                 mode = HIPBLASLT_STREAMK_TILE_SCHEDULING_ON;
            ASSERT_EQ(
                hipblasLtMatmulDescSetAttribute(
                    desc, HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT, &mode, sizeof(mode)),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatmul(handle,
                                      desc,
                                      &alpha,
                                      data,
                                      a,
                                      data + 32 * 256,
                                      b,
                                      &beta,
                                      data + 32 * 256 + 128 * 256,
                                      cd,
                                      data + 32 * 256 + 128 * 256 + 32 * 128,
                                      cd,
                                      &candidate->algo,
                                      workspace,
                                      workspaceBytes,
                                      nullptr),
                      HIPBLAS_STATUS_INVALID_VALUE);
            // The skinny launch fixture can have only Hybrid solutions in
            // backfill. Use a square problem to cover static candidates too.
            hipblaslt_local_matrix_layout abBackfill{256, 1024, 256, HIP_R_16BF};
            hipblaslt_local_matrix_layout cdBackfill{1024, 1024, 1024, HIP_R_16BF};
            checkHybridHeuristicBackfill(handle,
                                         desc,
                                         abBackfill,
                                         abBackfill,
                                         cdBackfill,
                                         workspaceBytes,
                                         static_cast<int>(algorithms.size()) + 1);
        }
        if(autoMode)
        {
            // A CU budget makes AUTO use the work-stealing heuristic without
            // relying on other jobs contending for the GPU.
            ASSERT_EQ(hipblasLtSetSmCountTarget(handle, 16), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(gemm.setProblem(m, n, k, 1, epilogue, inputs), HIPBLAS_STATUS_SUCCESS);
        }
        const auto modes = autoMode ? std::vector{HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO}
                                    : std::vector{HIPBLASLT_STREAMK_TILE_SCHEDULING_ON,
                                                  HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF};
        hipblaslt_ext::GemmTuning tuning;
        for(bool tuned : {false, true})
        {
            SCOPED_TRACE(tuned ? "tuned initialize" : "initialize");
            for(auto mode : modes)
            {
                SCOPED_TRACE(mode);
                gemm.setStreamKTileSchedulingMode(mode);
                const bool dynamic = mode != HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF;
                const bool reject  = queueUnsupported && dynamic;
                const auto expected
                    = reject ? HIPBLAS_STATUS_INVALID_VALUE : HIPBLAS_STATUS_SUCCESS;
                size_t required = 0;
                EXPECT_EQ(tuned ? gemm.isAlgoSupported(candidate->algo, tuning, required)
                                : gemm.isAlgoSupported(candidate->algo, required),
                          expected);
                ASSERT_EQ(tuned ? gemm.initialize(candidate->algo, tuning, workspace, false)
                                : gemm.initialize(candidate->algo, workspace, false),
                          expected);
                if(reject)
                    continue;

                uint32_t   packed = 0;
                const auto name   = dynamic ? "SKTiles|ModeBit" : "MagicShiftItersPerTile";
                ASSERT_TRUE(
                    hipblaslt_gemm_argument_for_test(GemmDataAccess::data(gemm), name, &packed));
                // Hybrid kernels read bit 30 of their third scheduling word to choose the queue.
                EXPECT_EQ((packed >> 30) & 1u, dynamic ? 1u : 0u);
            }
        }
    }

    TEST(ClientSchedulingHybrid, smoke_InitializePacksRequestedMode)
    {
        int             device = 0;
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        ASSERT_EQ(hipGetDeviceProperties(&properties, device), hipSuccess);
        if(std::string(properties.gcnArchName).find("gfx950") != 0)
            GTEST_SKIP() << "requires the gfx950 BF16 Hybrid kernels";
        checkHybridScheduling(properties, device, false);
        if(!HasFatalFailure())
            checkHybridScheduling(properties, device, false, true);
    }

    TEST(ClientSchedulingHybrid, smoke_RejectsWorkStealingWithFourXcds)
    {
        int             device = 0;
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        ASSERT_EQ(hipGetDeviceProperties(&properties, device), hipSuccess);
        if(std::string(properties.gcnArchName).find("gfx950") != 0)
            GTEST_SKIP() << "requires the gfx950 BF16 Hybrid kernels";

        constexpr char mockFourXcds[] = "HIPBLASLT_TEST_MOCK_FOUR_XCDS";
        {
            test_env::ScopedEnv xcdOverride(mockFourXcds, "1");
            int                 xcds = 0;
            // Probe the executable's HIP lookup, not the library's. If the
            // override is available but the library misses it, the child fails.
            if(hipDeviceGetAttribute(&xcds, hipDeviceAttributeNumberOfXccs, device) != hipSuccess
               || xcds != 4)
                GTEST_SKIP() << "this build cannot report four XCDs to hipBLASLt";
        }

        // Start a fresh process so the mocked topology does not affect a cached
        // device or any other test. The regression never launches a kernel.
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        ASSERT_EXIT(
            {
                test_env::ScopedEnv xcdOverride(mockFourXcds, "1");
                checkHybridScheduling(properties, device, true);
                if(!HasFatalFailure())
                    checkHybridScheduling(properties, device, true, true);
                const auto* result
                    = ::testing::UnitTest::GetInstance()->current_test_info()->result();
                for(int i = 0; i < result->total_part_count(); ++i)
                    if(result->GetTestPartResult(i).failed())
                        hipblaslt_cerr << result->GetTestPartResult(i).message() << std::endl;
                std::_Exit(result->Failed() ? EXIT_FAILURE : EXIT_SUCCESS);
            },
            ::testing::ExitedWithCode(EXIT_SUCCESS),
            "");
    }
    using BenchCase = std::tuple<bool, bool, int, hipblasLtStreamKTileSchedulingMode_t>;
    class BenchScheduling : public ::testing::TestWithParam<BenchCase>
    {
    };

    TEST_P(BenchScheduling, smoke_OptionsReachAlgorithmSelection)
    {
        const auto [grouped, sizes, method, mode] = GetParam();
#ifdef HIPBLASLT_TEST_NO_UID_MAP
        if(method == 3)
            GTEST_SKIP() << "this build ships no SolutionUID map, so a UID selects nothing";
#endif
        struct Restore
        {
            int32_t sm   = hipblaslt_bench_options::sm_count_target();
            int32_t mode = hipblaslt_bench_options::streamk_tile_scheduling_mode();
            ~Restore()
            {
                hipblaslt_bench_options::sm_count_target()              = sm;
                hipblaslt_bench_options::streamk_tile_scheduling_mode() = mode;
                hipblaslt_bench::gemm_selection_observer_for_test       = {};
            }
        } restore;
        hipblaslt_bench_options::sm_count_target()              = 7;
        hipblaslt_bench_options::streamk_tile_scheduling_mode() = mode;

        Arguments arg{};
        arg.init();
        arg.a_type = arg.b_type = arg.c_type = arg.d_type = arg.aux_type = HIP_R_16F;
        arg.compute_type                                                 = HIPBLAS_COMPUTE_32F;
        arg.transA                                                       = 'T';
        arg.transB                                                       = 'N';
        arg.grouped_gemm                                                 = grouped ? 2 : 0;
        for(int i = 0; i < (grouped ? 2 : 1); ++i)
        {
            arg.M[i] = arg.N[i] = arg.K[i] = 64;
            arg.lda[i] = arg.ldb[i] = arg.ldc[i] = arg.ldd[i] = arg.lde[i] = 64;
            arg.stride_a[i] = arg.stride_b[i] = arg.stride_c[i] = arg.stride_d[i] = arg.stride_e[i]
                = 64 * 64;
        }
        arg.alpha                    = 1;
        arg.beta                     = 0;
        arg.use_ext                  = true;
        arg.use_ext_setproblem       = sizes;
        arg.algo_method              = method;
        arg.requested_solution_num   = 1;
        arg.user_allocated_workspace = 32 * 1024 * 1024;
        arg.unit_check               = 0;
        arg.fast_check               = 0;
        arg.timing                   = 0;
        // One MiB fits more than two of these small GEMMs; the iteration cap selects two blocks.
        arg.rotating   = 1;
        arg.cold_iters = 0;
        arg.iters      = 2;
        if(method == 2 || method == 3)
        {
            // A regular GEMM index or UID reaches the support check even on
            // devices whose catalog has no grouped candidate for this problem type.
            hipblaslt_local_handle                        handle;
            std::vector<hipblasLtMatmulHeuristicResult_t> algorithms;
            ASSERT_EQ(hipblaslt_ext::getAllAlgos(handle,
                                                 hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                                 HIPBLAS_OP_T,
                                                 HIPBLAS_OP_N,
                                                 arg.a_type,
                                                 arg.b_type,
                                                 arg.c_type,
                                                 arg.d_type,
                                                 arg.compute_type,
                                                 algorithms),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_FALSE(algorithms.empty());
            arg.solution_index = hipblaslt_ext::getIndexFromAlgo(algorithms.front().algo);
            if(method == 3)
            {
                for(auto& candidate : algorithms)
                {
                    arg.solution_uid = hipblaslt_ext::getUidFromAlgo(handle, candidate.algo);
                    if(arg.solution_uid != 0)
                        break;
                }
                ASSERT_NE(arg.solution_uid, 0u) << "No algorithm has a SolutionUID";
            }
        }

        int                          observed = 0;
        hipblaslt_ext::GemmInstance* first    = nullptr;
        struct SelectionObserved
        {
        };
        hipblaslt_bench::gemm_selection_observer_for_test = [&](auto& gemm) {
            ++observed;
            SCOPED_TRACE(observed);
            if(observed == 1)
                first = &gemm;
            else
                EXPECT_NE(&gemm, first);

            // Selection queries only the first instance, and the all-algorithm
            // path can have an empty candidate list.
            if(method == 1 || observed == 2)
            {
                hipblasLtMatmulAlgo_t     algo{};
                hipblaslt_ext::GemmTuning tuning;
                size_t                    workspace = 0;
                static_cast<void>(gemm.isAlgoSupported(algo, tuning, workspace));
            }
            expectScheduling(gemm, 7, mode);
            // Check forwarding even without a matching grouped kernel, before
            // launch or the no-solution diagnostic.
            if(observed == 2)
                throw SelectionObserved{};
        };
        EXPECT_THROW(testing_matmul(arg), SelectionObserved);
        EXPECT_EQ(observed, 2);
    }

    INSTANTIATE_TEST_SUITE_P(
        SelectionPaths,
        BenchScheduling,
        ::testing::Combine(::testing::Bool(),
                           ::testing::Bool(),
                           ::testing::Values(0, 1, 2, 3),
                           ::testing::Values(HIPBLASLT_STREAMK_TILE_SCHEDULING_ON,
                                             HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO)));
}
