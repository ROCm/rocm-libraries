// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "benchmark_json.hpp"
#include "hipblaslt_arguments.hpp"
#include <algorithm>
#include <cstring>
#include <gtest/gtest.h>
#include <initializer_list>
#include <limits>
#include <optional>
#include <sstream>
#include <string>

namespace
{
    class HostUnitBenchmarkJson : public testing::Test
    {
    protected:
        void SetUp() override
        {
            arg.init();
            arg.M[0]                = 512;
            arg.N[0]                = 64;
            arg.K[0]                = 1024;
            arg.batch_count         = 2;
            arg.use_gpu_timer       = true;
            arg.norm_check          = 1;
            arg.gsu_vector[0]       = 2;
            arg.gsu_vector[1]       = 4;
            timing.median_us        = 8;
            timing.hot_iters        = 5;
            gpu.multiProcessorCount = 64;
            std::strcpy(gpu.name, "Test GPU");
            std::strcpy(gpu.gcnArchName, "gfx1201");
        }

        Arguments                     arg{};
        hipDeviceProp_t               gpu{};
        hipblaslt_bench::TimingResult timing{};
        std::ostringstream            stream;
        hipblaslt_bench::JsonOutput   output{stream};
    };

    TEST_F(HostUnitBenchmarkJson, smoke_MeasurementIncludesTypedProblemAndLaunchSequence)
    {
        arg.wgm_vector[0] = 8;
        output.begin(arg, gpu);
        output.measured(arg,
                        {7, 62, "name \"x\"", "main", "main; reduce", 4, 8, timing, 3, 0.5, 0.25},
                        {100, 0.125, 0, 0, 0, 0, {}, 0, true});
        output.finish();
        const auto text = stream.str();
        EXPECT_EQ(std::count(text.begin(), text.end(), '\n'), 1);
        for(auto field : {R"("status":"ok")",
                          R"("m":512)",
                          R"("CUs":64)",
                          R"("name":"Test GPU","gcnArchName":"gfx1201")",
                          R"("index":7,"uid":"0u10","name":"name \"x\"")",
                          R"("kernel_names":["main","reduce"])",
                          R"("requested":{"splitk":[2,4],"wgm":[8]})",
                          R"("applied":{"splitk":4,"wgm":8})",
                          R"("us":8,"iters":5,"cold_iters":3,"use_gpu_timer":1)",
                          R"("gflops":125000)",
                          R"("gbps":31250)",
                          R"("norm_error":0.125)",
                          R"("relaunches_match":1)"})
            EXPECT_NE(text.find(field), std::string::npos) << field;
    }

    TEST_F(HostUnitBenchmarkJson, smoke_OnlyReportRejectionWhenNothingWasMeasured)
    {
        output.begin(arg, gpu);
        output.rejectedTuning(arg, "unsupported\ntuning", HIPBLAS_STATUS_NOT_SUPPORTED);
        output.finish();
        const auto first = stream.str();
        EXPECT_NE(first.find(R"("status":"rejected")"), std::string::npos);
        EXPECT_NE(first.find(R"("message":"unsupported\u000atuning")"), std::string::npos);
        EXPECT_NE(first.find(R"("hipblas_status":"HIPBLAS_STATUS_NOT_SUPPORTED")"),
                  std::string::npos);
        output.begin(arg, gpu);
        output.rejectedTuning(arg, "unused", HIPBLAS_STATUS_NOT_SUPPORTED);
        output.measured(arg, {3, 0, "test", "main", "main", 2, 0, timing, 1, 1, 1}, {});
        output.finish();
        const auto text = stream.str();
        EXPECT_EQ(std::count(text.begin(), text.end(), '\n'), 2);
        EXPECT_EQ(text.find("unused"), std::string::npos);
        EXPECT_NE(text.find(R"("status":"ok")", first.size()), std::string::npos);
    }

    TEST_F(HostUnitBenchmarkJson, smoke_OnlySupportRefusalsAreRejections)
    {
        output.begin(arg, gpu);
        output.error("unknown index", HIPBLAS_STATUS_INVALID_VALUE);
        output.finish();
        output.begin(arg, gpu);
        output.rejectedTuning(arg, "allocation failed", HIPBLAS_STATUS_ALLOC_FAILED);
        output.finish();
        output.begin(arg, gpu);
        output.rejectedTuning(arg, "too little workspace");
        output.finish();
        const auto errors = stream.str();
        EXPECT_EQ(std::count(errors.begin(), errors.end(), '\n'), 3);
        EXPECT_EQ(errors.find(R"("status":"rejected")"), std::string::npos);
        EXPECT_NE(errors.find(R"("status":"error")"), std::string::npos);

        output.begin(arg, gpu);
        output.rejectedTuning(arg, "unsupported tuning", HIPBLAS_STATUS_INVALID_VALUE);
        output.finish();
        const auto last = stream.str().substr(errors.size());
        EXPECT_NE(last.find(R"("status":"rejected")"), std::string::npos);
        EXPECT_NE(last.find(R"("hipblas_status":"HIPBLAS_STATUS_INVALID_VALUE")"),
                  std::string::npos);
    }

    TEST_F(HostUnitBenchmarkJson, smoke_FailureClassDoesNotDependOnCandidateOrder)
    {
        struct Drop
        {
            const char*                    message;
            std::optional<hipblasStatus_t> status;
        };
        const Drop refusedTuning{"unsupported tuning", HIPBLAS_STATUS_NOT_SUPPORTED};
        const Drop refusedSolution{"unsupported solution", HIPBLAS_STATUS_INVALID_VALUE};
        const Drop workspace{"too little workspace", {}};
        const Drop allocation{"allocation failed", HIPBLAS_STATUS_ALLOC_FAILED};

        // The record of one search that drops these candidates and measures none.
        const auto search = [&](std::initializer_list<Drop> drops) {
            const auto before = stream.str().size();
            output.begin(arg, gpu);
            for(const auto& drop : drops)
                output.rejectedTuning(arg, drop.message, drop.status);
            output.finish();
            return stream.str().substr(before);
        };

        for(const auto& failure : {workspace, allocation})
        {
            SCOPED_TRACE(failure.message);
            const auto first = search({failure, refusedTuning, refusedSolution});
            EXPECT_EQ(std::count(first.begin(), first.end(), '\n'), 1);
            EXPECT_NE(first.find(R"("status":"error")"), std::string::npos);
            EXPECT_NE(first.find(failure.message), std::string::npos);
            EXPECT_EQ(search({refusedTuning, failure, refusedSolution}), first);
            EXPECT_EQ(search({refusedTuning, refusedSolution, failure}), first);
        }

        const auto tuningFirst   = search({refusedTuning, refusedSolution});
        const auto solutionFirst = search({refusedSolution, refusedTuning});
        for(const auto& text : {tuningFirst, solutionFirst})
        {
            EXPECT_EQ(std::count(text.begin(), text.end(), '\n'), 1);
            EXPECT_NE(text.find(R"("status":"rejected")"), std::string::npos);
            // The Kintsugi runner takes a rejection only from a record without these.
            for(auto field :
                {R"("solution":)", R"("applied":)", R"("timing":)", R"("validation":)"})
                EXPECT_EQ(text.find(field), std::string::npos) << field;
        }
    }

    TEST_F(HostUnitBenchmarkJson, smoke_OnlyReportDroppedCandidatesWhenNothingWasMeasured)
    {
        output.begin(arg, gpu);
        output.rejectedTuning(arg, "too little workspace");
        output.rejectedTuning(arg, "unsupported tuning", HIPBLAS_STATUS_NOT_SUPPORTED);
        output.measured(arg, {3, 0, "test", "main", "main", 2, 0, timing, 1, 1, 1}, {});
        output.finish();
        const auto text = stream.str();
        EXPECT_EQ(std::count(text.begin(), text.end(), '\n'), 1);
        EXPECT_NE(text.find(R"("status":"ok")"), std::string::npos);
        EXPECT_EQ(text.find("too little workspace"), std::string::npos);
        EXPECT_EQ(text.find("unsupported tuning"), std::string::npos);
    }

    TEST_F(HostUnitBenchmarkJson, smoke_RejectionEchoesSameProblemAsMeasurement)
    {
        auto resolved      = arg;
        resolved.bias_type = derive_unset_bias_type(arg);
        resolved.aux_type  = arg.d_type;
        output.begin(arg, gpu);
        output.measured(resolved, {3, 0, "test", "main", "main", 2, 0, timing, 1, 1, 1}, {});
        output.finish();
        output.begin(arg, gpu);
        output.rejectedTuning(resolved, "unsupported tuning", HIPBLAS_STATUS_INVALID_VALUE);
        output.finish();

        const auto text = stream.str();
        const auto from = text.find(R"("problem":)");
        const auto to   = text.find(R"(,"device":)", from);
        ASSERT_NE(from, std::string::npos);
        ASSERT_NE(to, std::string::npos);
        EXPECT_NE(text.find(text.substr(from, to - from), to), std::string::npos);
    }

    TEST_F(HostUnitBenchmarkJson, smoke_ProblemNamesEveryInputThatChangesTheGemm)
    {
        // A pointer-array batch, an aux output, a gradient, a bias taken from B and an
        // alpha read from device memory each change the operation that the bench measures.
        arg.batch_mode          = 1;
        arg.use_e               = true;
        arg.gradient            = true;
        arg.bias_vector         = true;
        arg.bias_source         = hipblaslt_bias_source::b;
        arg.device_scalar_alpha = true;
        output.begin(arg, gpu);
        output.measured(arg, {3, 0, "test", "main", "main", 2, 0, timing, 1, 1, 1}, {});
        output.finish();
        output.begin(arg, gpu);
        output.rejectedTuning(arg, "unsupported tuning", HIPBLAS_STATUS_INVALID_VALUE);
        output.finish();
        const auto text = stream.str();
        EXPECT_EQ(std::count(text.begin(), text.end(), '\n'), 2);
        for(auto field : {R"("batch_mode":1)",
                          R"("scaleAlpha_vector":0,"device_scalar_alpha":1)",
                          R"("bias_source":"b")",
                          R"("use_e":1,"gradient":1)"})
        {
            const auto first = text.find(field);
            EXPECT_NE(first, std::string::npos) << field;
            EXPECT_NE(text.find(field, first + 1), std::string::npos) << field;
        }
    }

    TEST_F(HostUnitBenchmarkJson, smoke_FailedWriteIsNotSuccess)
    {
        output.begin(arg, gpu);
        stream.setstate(std::ios::badbit);
        EXPECT_THROW(output.finish(), std::runtime_error);
    }

    TEST_F(HostUnitBenchmarkJson, smoke_GroupedDimensionsAndFailedChecks)
    {
        arg.grouped_gemm = 2;
        arg.M[1]         = 1024;
        hipblaslt_bench::Validation checks{};
        checks.norm            = std::numeric_limits<double>::infinity();
        checks.failures        = 1;
        checks.relaunchesMatch = false;
        output.begin(arg, gpu);
        output.measured(arg, {4, 0, "test", "main", "main", 0, 0, timing, 1, 1, 1}, checks);
        output.finish();
        const auto text = stream.str();
        EXPECT_NE(text.find(R"("status":"error")"), std::string::npos);
        EXPECT_NE(text.find(R"("m":[512,1024])"), std::string::npos);
        EXPECT_NE(text.find(R"("norm_error":null)"), std::string::npos);
        EXPECT_NE(text.find(R"("relaunches_match":0)"), std::string::npos);
    }
}
