// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceNotApplicableError.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanBuilderRegistry.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanRegistrySignatureKey.hpp>

using namespace hipdnn_test_sdk::detail;
using hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;

TEST(TestPlanRegistrySignatureKey, KeysCompareByOperationAndVariant)
{
    const PlanRegistrySignatureKey conv
        = OperationSignatureKey{NodeAttributes::ConvolutionFwdAttributes};
    const PlanRegistrySignatureKey convAgain
        = OperationSignatureKey{NodeAttributes::ConvolutionFwdAttributes};
    const PlanRegistrySignatureKey matmul = OperationSignatureKey{NodeAttributes::MatmulAttributes};
    const PlanRegistrySignatureKey dense = OperationSignatureKey{NodeAttributes::SdpaAttributes};
    const PlanRegistrySignatureKey ragged
        = OperationSignatureKey{NodeAttributes::SdpaAttributes, PlanVariant::RAGGED};

    const PlanRegistrySignatureKeyHash hasher;
    const PlanRegistrySignatureKeyEqual eq;

    EXPECT_TRUE(eq(conv, convAgain));
    EXPECT_EQ(hasher(conv), hasher(convAgain));
    EXPECT_FALSE(eq(conv, matmul));
    EXPECT_FALSE(eq(dense, ragged));
    EXPECT_NE(hasher(dense), hasher(ragged));
}

// Every operation the CPU reference implements has exactly one builder, and an operation it does
// not implement is a capability miss.
TEST(TestPlanRegistrySignatureKey, RegistryHasABuilderForEveryReferenceOperation)
{
    const PlanBuilderRegistry registry;
    for(const auto nodeType : {NodeAttributes::BatchnormInferenceAttributes,
                               NodeAttributes::BatchnormInferenceAttributesVarianceExt,
                               NodeAttributes::BatchnormAttributes,
                               NodeAttributes::BatchnormBackwardAttributes,
                               NodeAttributes::BlockScaleQuantizeAttributes,
                               NodeAttributes::BlockScaleDequantizeAttributes,
                               NodeAttributes::ConvolutionFwdAttributes,
                               NodeAttributes::ConvolutionBwdAttributes,
                               NodeAttributes::ConvolutionWrwAttributes,
                               NodeAttributes::LayernormAttributes,
                               NodeAttributes::LayernormBackwardAttributes,
                               NodeAttributes::MatmulAttributes,
                               NodeAttributes::MoeGroupedMatmulAttributes,
                               NodeAttributes::MoeGroupedMatmulBwdAttributes,
                               NodeAttributes::PointwiseAttributes,
                               NodeAttributes::ReductionAttributes,
                               NodeAttributes::ResampleFwdAttributes,
                               NodeAttributes::ResampleBwdAttributes,
                               NodeAttributes::RMSNormAttributes,
                               NodeAttributes::RMSNormBackwardAttributes,
                               NodeAttributes::SdpaAttributes,
                               NodeAttributes::SdpaBackwardAttributes})
    {
        EXPECT_NO_THROW(registry.getPlanBuilder(OperationSignatureKey{nodeType}))
            << hipdnn_flatbuffers_sdk::data_objects::EnumNameNodeAttributes(nodeType);
    }
    EXPECT_NO_THROW(registry.getPlanBuilder(
        OperationSignatureKey{NodeAttributes::SdpaAttributes, PlanVariant::RAGGED}));
    EXPECT_THROW(registry.getPlanBuilder(OperationSignatureKey{NodeAttributes::CustomOpAttributes}),
                 hipdnn_test_sdk::utilities::CpuReferenceNotApplicableError);
}
