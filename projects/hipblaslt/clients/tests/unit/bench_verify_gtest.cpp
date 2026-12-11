// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only unit tests for benchmark verification options and exit codes.
// See README.md in this directory for the HostUnit/smoke_ naming.

#include "hipblaslt_arguments.hpp"
#include "hipblaslt_bench_options.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

namespace
{
    class HostUnitBenchVerify : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            saved_strict   = hipblaslt_bench_options::verify_strict();
            saved_failures = hipblaslt_bench_options::verification_failures();
            saved_extra    = hipblaslt_bench_options::extra_check_failures();
            saved_relaunches = hipblaslt_bench_options::post_bench_verify_iters();
            hipblaslt_bench_options::verify_strict()           = false;
            hipblaslt_bench_options::post_bench_verify_iters() = 0;
        }

        void TearDown() override
        {
            hipblaslt_bench_options::verify_strict()         = saved_strict;
            hipblaslt_bench_options::verification_failures() = saved_failures;
            hipblaslt_bench_options::extra_check_failures()  = saved_extra;
            hipblaslt_bench_options::post_bench_verify_iters() = saved_relaunches;
        }

        static int exit_code(bool strict, int64_t failures, int ret)
        {
            hipblaslt_bench_options::verify_strict()         = strict;
            hipblaslt_bench_options::verification_failures() = failures;
            return hipblaslt_bench_options::verification_exit_code(ret);
        }

        bool    saved_strict   = false;
        int64_t saved_failures = 0;
        int64_t saved_extra    = 0;
        int32_t saved_relaunches = 0;
    };

    TEST_F(HostUnitBenchVerify, smoke_StrictWithFailureExitsTwo)
    {
        EXPECT_EQ(exit_code(true, 1, 0), 2);
        EXPECT_EQ(exit_code(true, 7, 0), 2);
    }

    TEST_F(HostUnitBenchVerify, smoke_DefaultKeepsExitZeroOnFailure)
    {
        EXPECT_EQ(exit_code(false, 3, 0), 0);
    }

    TEST_F(HostUnitBenchVerify, smoke_StrictWithoutFailureExitsZero)
    {
        EXPECT_EQ(exit_code(true, 0, 0), 0);
    }

    // Failed checks of E, the bias gradient or amaxD do not change the --verify_strict exit code.
    TEST_F(HostUnitBenchVerify, smoke_StrictIgnoresFailedChecksOfOtherOutputs)
    {
        hipblaslt_bench_options::extra_check_failures() = 4;
        EXPECT_EQ(exit_code(true, 0, 0), 0);
        EXPECT_EQ(exit_code(true, 1, 0), 2);
    }

    // A run that already failed for another reason keeps its own exit code.
    TEST_F(HostUnitBenchVerify, smoke_EarlierErrorKeepsItsCode)
    {
        EXPECT_EQ(exit_code(true, 2, 1), 1);
        EXPECT_EQ(exit_code(true, 0, -1), -1);
        EXPECT_EQ(exit_code(false, 0, 1), 1);
    }

    TEST_F(HostUnitBenchVerify, smoke_StrictEnablesChecksForDatafileArguments)
    {
        Arguments arg{};
        arg.init();
        arg.norm_check                           = 0;
        arg.allclose_check                       = 0;
        hipblaslt_bench_options::verify_strict() = true;

        hipblaslt_bench_options::apply_to(arg);

        EXPECT_EQ(arg.norm_check, 1);
        EXPECT_EQ(arg.allclose_check, 1);
        EXPECT_FALSE(arg.norm_check_assert);
    }

    TEST_F(HostUnitBenchVerify, smoke_StrictCollectsFailuresInsteadOfAsserting)
    {
        Arguments arg{};
        arg.init();
        arg.norm_check                           = 1;
        arg.norm_check_assert                    = true;
        hipblaslt_bench_options::verify_strict() = true;

        hipblaslt_bench_options::apply_to(arg);

        EXPECT_EQ(arg.norm_check, 1);
        EXPECT_EQ(arg.allclose_check, 1);
        EXPECT_FALSE(arg.norm_check_assert);
    }

    TEST_F(HostUnitBenchVerify, smoke_DefaultPreservesDatafileVerificationOptions)
    {
        Arguments arg{};
        arg.init();
        arg.norm_check                           = 1;
        arg.allclose_check                       = 0;
        arg.norm_check_assert                    = true;
        hipblaslt_bench_options::verify_strict() = false;

        hipblaslt_bench_options::apply_to(arg);

        EXPECT_EQ(arg.norm_check, 1);
        EXPECT_EQ(arg.allclose_check, 0);
        EXPECT_TRUE(arg.norm_check_assert);
    }

    TEST_F(HostUnitBenchVerify, smoke_RelaunchesEnableCpuChecksForUncheckedRecords)
    {
        Arguments arg{};
        arg.init();
        arg.unit_check = arg.norm_check = arg.allclose_check = 0;
        hipblaslt_bench_options::post_bench_verify_iters()   = 2;

        hipblaslt_bench_options::apply_to(arg);

        EXPECT_EQ(arg.norm_check, 1);
        EXPECT_EQ(arg.allclose_check, 1);
        EXPECT_EQ(arg.unit_check, 0);
        EXPECT_TRUE(arg.norm_check_assert);
    }

    TEST_F(HostUnitBenchVerify, smoke_RelaunchesRejectAliasedNonzeroBeta)
    {
        Arguments arg{};
        arg.init();
        arg.beta      = 1;
        arg.c_equal_d = true;
        EXPECT_NO_THROW(hipblaslt_bench_options::validate_post_bench_verify(arg));

        hipblaslt_bench_options::post_bench_verify_iters() = 2;
        EXPECT_THROW(hipblaslt_bench_options::validate_post_bench_verify(arg),
                     std::invalid_argument);

        arg.c_equal_d = false;
        EXPECT_NO_THROW(hipblaslt_bench_options::validate_post_bench_verify(arg));
    }

    TEST_F(HostUnitBenchVerify, smoke_RelaunchAliasUsesConvertedCoefficient)
    {
        Arguments arg{};
        arg.init();
        arg.c_equal_d                                      = true;
        arg.beta                                           = -0.0;
        arg.betai                                          = 1;
        hipblaslt_bench_options::post_bench_verify_iters() = 2;
        // A real GEMM ignores betai. A complex GEMM uses both components.
        EXPECT_NO_THROW(hipblaslt_bench_options::validate_post_bench_verify(arg));
        arg.a_type = HIP_C_32F;
        EXPECT_THROW(hipblaslt_bench_options::validate_post_bench_verify(arg),
                     std::invalid_argument);

        // Either NaN component requests a zero coefficient for a complex GEMM.
        arg.beta = std::numeric_limits<double>::quiet_NaN();
        EXPECT_NO_THROW(hipblaslt_bench_options::validate_post_bench_verify(arg));
        arg.beta  = 1;
        arg.betai = std::numeric_limits<double>::quiet_NaN();
        EXPECT_NO_THROW(hipblaslt_bench_options::validate_post_bench_verify(arg));

        arg.a_type = HIP_R_32F;
        EXPECT_THROW(hipblaslt_bench_options::validate_post_bench_verify(arg),
                     std::invalid_argument);
    }
}
