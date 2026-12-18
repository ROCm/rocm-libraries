// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <set>
#include <string>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/ReferenceDataTypeRules.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "ConvolutionBackwardTypedGraphTestUtils.hpp"
#include "ReferenceDataTypeTestUtils.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_integration_tests::test_utils::reference_types;
using hipdnn_test_sdk::utilities::reference_rules::acceptsConvolutionWrw;

// Both executors accept a convolution backward weights graph exactly when the shared rule
// accepts its data types, so neither can drift from the other or from the rule. A combination is
// (x, dy, dw, compute).
TEST(TestGpuConvolutionWrwDataTypeParity, BothExecutorsFollowRule)
{
    auto probed = commonProbedTypes();
    probed.push_back(DataType::UINT8);
    probed.push_back(DataType::INT32);

    const auto accepted = expectExecutorsFollowRule(
        {probed, probed, probed, probed},
        [](const TypeCombo& combo) {
            return createTypedConvWrwGraph(combo[0], combo[1], combo[2], combo[3]);
        },
        [](const TypeCombo& combo) {
            return acceptsConvolutionWrw({combo[0], combo[1], combo[2], combo[3]});
        });

    // Float branch: six float storage types (FLOAT, DOUBLE, HALF, BFLOAT16 and two fp8 types)
    // across three roles and four float compute types -> 6^3 * 4 = 864.
    // Quantized branch: two int input types (INT8, UINT8) across two roles and three output
    // types (INT32, INT8, FLOAT) with INT32 compute -> 2 * 2 * 3 = 12.
    EXPECT_EQ(accepted, (6U * 6U * 6U * 4U) + (2U * 2U * 3U));
}

namespace
{

// One graph on both executors from the same random operands; dw must agree within the tolerance
// for its type and compute type. A combination is (x, dy, dw, compute).
void expectWrwExecutorsAgree(DataType x, DataType dy, DataType dw, DataType compute)
{
    SCOPED_TRACE(describe({x, dy, dw, compute}));
    const auto graph = createTypedConvWrwGraph(x, dy, dw, compute);
    AgreementOptions options;
    if(compute == DataType::INT32)
    {
        options.atol = 0.0;
        options.rtol = 0.0;
        if(x == DataType::UINT8)
        {
            options.inputRanges[ConvWrwTypedUids::X] = {0.0, 5.0};
        }
        else
        {
            options.inputRanges[ConvWrwTypedUids::X] = {-3.0, 3.0};
        }
        if(dy == DataType::UINT8)
        {
            options.inputRanges[ConvWrwTypedUids::DY] = {0.0, 5.0};
        }
        else
        {
            options.inputRanges[ConvWrwTypedUids::DY] = {-3.0, 3.0};
        }
    }
    else
    {
        const auto tolerance = convAgreementTolerance(dw, compute);
        options.atol = tolerance.atol;
        options.rtol = tolerance.rtol;
    }
    expectExecutorsAgree(graph, {ConvWrwTypedUids::DW}, options);
}

// One combination to compare on both executors, named by its types (x, dy, dw, compute).
struct WrwAgreementCase
{
    const char* name;
    DataType x;
    DataType dy;
    DataType dw;
    DataType compute;
};

// A sample of the combinations the rule accepts, one HipRTC compile each: the CPU and GPU
// references compute the same dw. The standard tier keeps the fewest that still cover every data
// type (FLOAT, DOUBLE, HALF, BFLOAT16 and the four fp8 types, as storage or compute); the
// comprehensive tier runs the rest.
const std::vector<WrwAgreementCase> STANDARD_AGREEMENT_CASES = {
    {"Float_Float_Float_Double",
     DataType::FLOAT,
     DataType::FLOAT,
     DataType::FLOAT,
     DataType::DOUBLE},
    // HALF and BFLOAT16 compute accumulate in that type on both sides, as the node asks. The CPU
    // used to accumulate these in FLOAT whatever the node said.
    {"E5M2_E4M3Fnuz_BFloat16_BFloat16",
     DataType::FP8_E5M2,
     DataType::FP8_E4M3_FNUZ,
     DataType::BFLOAT16,
     DataType::BFLOAT16},
    {"E4M3_E5M2_Half_Float",
     DataType::FP8_E4M3,
     DataType::FP8_E5M2,
     DataType::HALF,
     DataType::FLOAT},
    {"Half_Half_E5M2Fnuz_Float",
     DataType::HALF,
     DataType::HALF,
     DataType::FP8_E5M2_FNUZ,
     DataType::FLOAT},
    {"Double_Double_Double_Double",
     DataType::DOUBLE,
     DataType::DOUBLE,
     DataType::DOUBLE,
     DataType::DOUBLE},
    {"Int8_Uint8_Int32_Int32", DataType::INT8, DataType::UINT8, DataType::INT32, DataType::INT32},
    {"Int8_Uint8_Int8_Int32", DataType::INT8, DataType::UINT8, DataType::INT8, DataType::INT32},
    {"Uint8_Int8_Float_Int32", DataType::UINT8, DataType::INT8, DataType::FLOAT, DataType::INT32},
};

const std::vector<WrwAgreementCase> COMPREHENSIVE_AGREEMENT_CASES = {
    {"Float_Float_Float_Float", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT},
    {"Half_Half_Half_Float", DataType::HALF, DataType::HALF, DataType::HALF, DataType::FLOAT},
    {"BFloat16_BFloat16_BFloat16_Float",
     DataType::BFLOAT16,
     DataType::BFLOAT16,
     DataType::BFLOAT16,
     DataType::FLOAT},
    {"Half_BFloat16_Float_Float",
     DataType::HALF,
     DataType::BFLOAT16,
     DataType::FLOAT,
     DataType::FLOAT},
    {"Half_Half_Half_Half", DataType::HALF, DataType::HALF, DataType::HALF, DataType::HALF},
    {"BFloat16_BFloat16_BFloat16_BFloat16",
     DataType::BFLOAT16,
     DataType::BFLOAT16,
     DataType::BFLOAT16,
     DataType::BFLOAT16},
    {"E4M3Fnuz_E5M2Fnuz_Float_Float",
     DataType::FP8_E4M3_FNUZ,
     DataType::FP8_E5M2_FNUZ,
     DataType::FLOAT,
     DataType::FLOAT},
    {"Float_Float_E4M3_Float",
     DataType::FLOAT,
     DataType::FLOAT,
     DataType::FP8_E4M3,
     DataType::FLOAT},
};

std::string agreementCaseName(const testing::TestParamInfo<WrwAgreementCase>& info)
{
    return info.param.name;
}

} // namespace

class TestGpuConvolutionWrwDataTypeAgreementDevice : public testing::TestWithParam<WrwAgreementCase>
{
};

TEST_P(TestGpuConvolutionWrwDataTypeAgreementDevice, ExecutorsAgree)
{
    SKIP_IF_NO_DEVICES();

    const auto& param = GetParam();
    expectWrwExecutorsAgree(param.x, param.dy, param.dw, param.compute);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvolutionWrwDataTypeAgreementDevice,
                         testing::ValuesIn(STANDARD_AGREEMENT_CASES),
                         agreementCaseName);
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvolutionWrwDataTypeAgreementDevice,
                         testing::ValuesIn(COMPREHENSIVE_AGREEMENT_CASES),
                         agreementCaseName);
