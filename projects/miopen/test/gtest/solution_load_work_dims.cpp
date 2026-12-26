// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Regression test for the serialized-solution work-dimensions boundary check.
//
// Work-dimension vectors (std::vector<size_t>) deserialized from a serialized
// Solution blob via miopenLoadSolution are copied into a fixed
// std::array<size_t, 3> in the kernel constructors; unbounded input there is
// an out-of-bounds write.
//
// The trust-boundary fix rejects out-of-range work-dimension vectors during
// deserialization (SerializedSolutionKernelInfo::from_json) before any kernel
// object is constructed. That validation is factored into the exported helper
// miopen::ValidateSerializedWorkDims, which this test exercises directly. This
// keeps the test CPU-only (no GPU, no find, no full Solution round-trip).

#include <miopen/errors.hpp>
#include <miopen/solution.hpp>
#include <miopen/miopen.h>
#include <nlohmann/json.hpp>

#include <gtest/gtest.h>

#include <vector>

using CPU_SolutionLoadWorkDims_NONE = testing::TestWithParam<int>;

TEST_P(CPU_SolutionLoadWorkDims_NONE, RejectsTooManyWorkDims)
{
    // A vector with more than 3 entries is the exact malicious payload that
    // would overrun the std::array<size_t, 3> destination; it must be rejected.
    const std::vector<size_t> too_many{1, 1, 1, 1};

    EXPECT_THROW(miopen::ValidateSerializedWorkDims(too_many, "local"), miopen::Exception);
    EXPECT_THROW(miopen::ValidateSerializedWorkDims(too_many, "global"), miopen::Exception);

    // The rejection must carry the load-time "invalid value" status.
    try
    {
        miopen::ValidateSerializedWorkDims(too_many, "local");
        FAIL() << "Expected miopen::Exception for oversized work dimensions.";
    }
    catch(const miopen::Exception& e)
    {
        EXPECT_EQ(e.status, miopenStatusInvalidValue);
    }
}

TEST_P(CPU_SolutionLoadWorkDims_NONE, RejectsEmptyWorkDims)
{
    // An empty vector violates the pre-existing non-empty invariant.
    const std::vector<size_t> empty{};

    EXPECT_THROW(miopen::ValidateSerializedWorkDims(empty, "local"), miopen::Exception);
    EXPECT_THROW(miopen::ValidateSerializedWorkDims(empty, "global"), miopen::Exception);
}

TEST_P(CPU_SolutionLoadWorkDims_NONE, AcceptsValidWorkDims)
{
    // 1..3 entries fit the destination array and must be accepted.
    EXPECT_NO_THROW(miopen::ValidateSerializedWorkDims(std::vector<size_t>{256}, "local"));
    EXPECT_NO_THROW(miopen::ValidateSerializedWorkDims(std::vector<size_t>{256, 1}, "local"));
    EXPECT_NO_THROW(miopen::ValidateSerializedWorkDims(std::vector<size_t>{256, 1, 1}, "global"));
}

TEST_P(CPU_SolutionLoadWorkDims_NONE, RejectsOutOfRangeProgramIndex)
{
    for(const int bad_program_idx : {0, -1})
    {
        const nlohmann::json j = {
            {"header",
             nlohmann::json{
                 {"validation",
                  miopen::Solution::SerializationMetadata::Current().validation_number},
                 {"version", miopen::Solution::SerializationMetadata::Current().version},
             }},
            {"time", 0.0f},
            {"workspace", 0},
            {"solver", "ConvDirectNaiveConvFwd"},
            {"problem",
             nlohmann::json{
                 {"problem_type", 0},
                 {"value",
                  {
                      {"direction", miopenProblemDirectionForward},
                      {"tensors", nlohmann::json::array()},
                      {"primitive", 2},
                      {"operator", nlohmann::json::object()},
                  }},
             }},
            {"binaries", nlohmann::json::array()},
            {"kernels",
             nlohmann::json::array({{
                 {"program", bad_program_idx},
                 {"local_work_dims", {1, 1, 1}},
                 {"global_work_dims", {1, 1, 1}},
                 {"name", "k"},
                 {"file", "p"},
             }})},
        };
        const auto msgpack   = nlohmann::json::to_msgpack(j);
        miopenSolution_t sol = nullptr;
        EXPECT_EQ(
            miopenLoadSolution(&sol, reinterpret_cast<const char*>(msgpack.data()), msgpack.size()),
            miopenStatusInvalidValue);
        EXPECT_EQ(sol, nullptr);
    }
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_SolutionLoadWorkDims_NONE, testing::Values(0));
