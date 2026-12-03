// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <set>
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

namespace
{

// A sample of the storage and compute types a graph can name that a reference could plausibly
// be asked about: the float types, an integer type, two fp8 types (OCP and FNUZ), BOOLEAN and
// UNSET. The rule test covers every enumerator.
const std::vector<DataType>& probedTypes()
{
    static const std::vector<DataType> s_types = {DataType::UNSET,
                                                  DataType::FLOAT,
                                                  DataType::HALF,
                                                  DataType::BFLOAT16,
                                                  DataType::DOUBLE,
                                                  DataType::INT8,
                                                  DataType::FP8_E4M3,
                                                  DataType::FP8_E5M2_FNUZ,
                                                  DataType::BOOLEAN};
    return s_types;
}

} // namespace

// Both executors accept a convolution backward weights graph exactly when the shared rule
// accepts its data types, so neither can drift from the other or from the rule. A combination is
// (x, dy, dw, compute).
TEST(TestGpuConvolutionWrwDataTypeParity, BothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {probedTypes(), probedTypes(), probedTypes(), probedTypes()},
        [](const TypeCombo& combo) {
            return createTypedConvWrwGraph(combo[0], combo[1], combo[2], combo[3]);
        },
        [](const TypeCombo& combo) {
            return acceptsConvolutionWrw({combo[0], combo[1], combo[2], combo[3]});
        });

    // The probe reaches the accepted set, not only declines: five storage types in each of
    // three roles (FLOAT, HALF, BFLOAT16 and two fp8 types) and four compute types.
    EXPECT_EQ(accepted, 5U * 5U * 5U * 4U);
}

namespace
{

// One graph on both executors from the same random operands; dw must agree within the tolerance
// for its type and compute type. A combination is (x, dy, dw, compute).
void expectWrwExecutorsAgree(DataType x, DataType dy, DataType dw, DataType compute)
{
    SCOPED_TRACE(describe({x, dy, dw, compute}));
    const auto graph = createTypedConvWrwGraph(x, dy, dw, compute);
    const auto tolerance = convAgreementTolerance(dw, compute);
    AgreementOptions options;
    options.atol = tolerance.atol;
    options.rtol = tolerance.rtol;
    expectExecutorsAgree(graph, {ConvWrwTypedUids::DW}, options);
}

} // namespace

// A sample of the combinations the rule accepts, one HipRTC compile each: the CPU and GPU
// references compute the same dw.
TEST(TestGpuConvolutionWrwDataTypeAgreementDevice, WideComputeType)
{
    SKIP_IF_NO_DEVICES();

    expectWrwExecutorsAgree(DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT);
    expectWrwExecutorsAgree(DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::DOUBLE);
    expectWrwExecutorsAgree(DataType::HALF, DataType::HALF, DataType::HALF, DataType::FLOAT);
    expectWrwExecutorsAgree(
        DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT);
    expectWrwExecutorsAgree(DataType::HALF, DataType::BFLOAT16, DataType::FLOAT, DataType::FLOAT);
}

// HALF and BFLOAT16 compute accumulate in that type on both sides, as the node asks. The CPU
// used to accumulate these in FLOAT whatever the node said.
TEST(TestGpuConvolutionWrwDataTypeAgreementDevice, NarrowComputeType)
{
    SKIP_IF_NO_DEVICES();

    expectWrwExecutorsAgree(DataType::HALF, DataType::HALF, DataType::HALF, DataType::HALF);
    expectWrwExecutorsAgree(
        DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
    expectWrwExecutorsAgree(
        DataType::FP8_E5M2, DataType::FP8_E4M3_FNUZ, DataType::BFLOAT16, DataType::BFLOAT16);
}

TEST(TestGpuConvolutionWrwDataTypeAgreementDevice, QuantizedOperands)
{
    SKIP_IF_NO_DEVICES();

    expectWrwExecutorsAgree(
        DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::HALF, DataType::FLOAT);
    expectWrwExecutorsAgree(
        DataType::FP8_E4M3_FNUZ, DataType::FP8_E5M2_FNUZ, DataType::FLOAT, DataType::FLOAT);
    expectWrwExecutorsAgree(DataType::FLOAT, DataType::FLOAT, DataType::FP8_E4M3, DataType::FLOAT);
    expectWrwExecutorsAgree(
        DataType::HALF, DataType::HALF, DataType::FP8_E5M2_FNUZ, DataType::FLOAT);
}
