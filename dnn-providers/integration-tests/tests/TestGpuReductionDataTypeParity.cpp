// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/ReductionRules.hpp>

#include "ReferenceDataTypeTestUtils.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::test_utils::reference_types;
using hipdnn_test_sdk::utilities::createReductionGraph;
using hipdnn_test_sdk::utilities::ReductionGraphSpec;
using hipdnn_test_sdk::utilities::reference_rules::acceptsReduction;

namespace
{

// x {2, 3, 4, 5} reduced over H and W into y {2, 3, 1, 1}: 20 elements per output.
flatbuffers::FlatBufferBuilder reductionGraph(DataType xType,
                                              DataType yType,
                                              DataType computeType,
                                              ReductionMode mode = ReductionMode::ADD)
{
    auto spec = ReductionGraphSpec::packed(mode, {2, 3, 4, 5}, {2, 3, 1, 1}, xType);
    spec.yDataType = yType;
    spec.computeDataType = computeType;
    return createReductionGraph(spec);
}

} // namespace

// Both executors accept a reduction graph exactly when the shared rule accepts its data types, so
// neither can drift from the other or from the rule. A combination is (x, y, compute).
TEST(TestGpuReductionDataTypeParity, BothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {commonProbedTypes(), commonProbedTypes(), commonProbedTypes()},
        [](const TypeCombo& combo) { return reductionGraph(combo[0], combo[1], combo[2]); },
        [](const TypeCombo& combo) { return acceptsReduction({combo[0], combo[1], combo[2]}); });

    // The probe reaches the accepted set, not only declines: five storage types in each of two
    // roles (FLOAT, HALF, BFLOAT16 and two fp8 types) and four compute types.
    EXPECT_EQ(accepted, 5U * 5U * 4U);
}

namespace
{

// |cpu - gpu| <= atol + rtol * |cpu|. The arithmetic matches (same compute type, the CPU
// sequential and the GPU in a tree), so the only difference is rounding order: loose for 16-bit
// compute, wider still when y is an fp8 type.
void expectReductionsAgree(DataType xType,
                           DataType yType,
                           DataType computeType,
                           ReductionMode mode,
                           double atol,
                           double rtol)
{
    AgreementOptions options;
    options.atol = atol;
    options.rtol = rtol;
    expectExecutorsAgree(
        reductionGraph(xType, yType, computeType, mode), {ReductionGraphSpec::Y_UID}, options);
}

// One reduction to compare on both executors: (x, y, compute) types, the mode and the tolerance.
struct ReductionAgreementCase
{
    const char* name;
    DataType xType;
    DataType yType;
    DataType computeType;
    ReductionMode mode;
    double atol;
    double rtol;
};

// The comparisons sample the type families; the modes that pick or combine values without
// rounding (AMAX, MAX_OP, MIN_OP) run at a tight tolerance, because both executors choose the
// same element. Each combination compiles its own HipRTC kernels, so the standard tier keeps the
// fewest that still cover every data type (FLOAT, DOUBLE, HALF, BFLOAT16, FP8_E4M3, FP8_E5M2 and
// FP8_E5M2_FNUZ, as storage or compute); the comprehensive tier runs the rest.
const std::vector<ReductionAgreementCase> STANDARD_AGREEMENT_CASES = {
    {"BrainFloatDoubleCompute",
     DataType::BFLOAT16,
     DataType::BFLOAT16,
     DataType::DOUBLE,
     ReductionMode::AVG,
     1e-2,
     1e-2},
    {"EightBitInputAndOutputAmax",
     DataType::FP8_E4M3,
     DataType::FP8_E5M2,
     DataType::FLOAT,
     ReductionMode::AMAX,
     1e-6,
     1e-6},
    {"EightBitInputHalfOutput",
     DataType::FP8_E5M2_FNUZ,
     DataType::HALF,
     DataType::FLOAT,
     ReductionMode::ADD,
     2e-3,
     2e-3},
};

const std::vector<ReductionAgreementCase> COMPREHENSIVE_AGREEMENT_CASES = {
    {"HalfInputFloatCompute",
     DataType::HALF,
     DataType::FLOAT,
     DataType::FLOAT,
     ReductionMode::ADD,
     1e-3,
     1e-3},
    {"FloatInputHalfOutputDoubleCompute",
     DataType::FLOAT,
     DataType::HALF,
     DataType::DOUBLE,
     ReductionMode::NORM2,
     2e-3,
     2e-3},
    {"HalfComputeMax",
     DataType::HALF,
     DataType::HALF,
     DataType::HALF,
     ReductionMode::MAX_OP,
     1e-6,
     1e-6},
    {"BrainFloatComputeMin",
     DataType::BFLOAT16,
     DataType::FLOAT,
     DataType::BFLOAT16,
     ReductionMode::MIN_OP,
     1e-6,
     1e-6},
    // Sums in 16-bit compute round after every addition, in a different order on each executor.
    {"HalfComputeAdd",
     DataType::HALF,
     DataType::HALF,
     DataType::HALF,
     ReductionMode::ADD,
     3e-2,
     2e-2},
};

std::string agreementCaseName(const testing::TestParamInfo<ReductionAgreementCase>& info)
{
    return info.param.name;
}

} // namespace

class TestGpuReductionDataTypeAgreementDevice
    : public testing::TestWithParam<ReductionAgreementCase>
{
};

TEST_P(TestGpuReductionDataTypeAgreementDevice, ExecutorsAgree)
{
    const auto& param = GetParam();
    expectReductionsAgree(
        param.xType, param.yType, param.computeType, param.mode, param.atol, param.rtol);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuReductionDataTypeAgreementDevice,
                         testing::ValuesIn(STANDARD_AGREEMENT_CASES),
                         agreementCaseName);
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuReductionDataTypeAgreementDevice,
                         testing::ValuesIn(COMPREHENSIVE_AGREEMENT_CASES),
                         agreementCaseName);
