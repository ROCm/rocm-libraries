// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>

#include "harness/ReferenceCapabilityError.hpp"
#include "harness/gpu-graph-executor/detail/GpuPlanBuilderRegistry.hpp"
#include "harness/gpu-graph-executor/detail/GpuPlanRegistrySignatureKey.hpp"

using hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;

TEST(TestGpuPlanRegistrySignatureKey, KeysCompareByOperationAndVariant)
{
    const GpuPlanRegistrySignatureKey conv
        = GpuOperationSignatureKey{NodeAttributes::ConvolutionFwdAttributes};
    const GpuPlanRegistrySignatureKey convAgain
        = GpuOperationSignatureKey{NodeAttributes::ConvolutionFwdAttributes};
    const GpuPlanRegistrySignatureKey matmul
        = GpuOperationSignatureKey{NodeAttributes::MatmulAttributes};
    const GpuPlanRegistrySignatureKey dense
        = GpuOperationSignatureKey{NodeAttributes::SdpaAttributes};
    const GpuPlanRegistrySignatureKey ragged
        = GpuOperationSignatureKey{NodeAttributes::SdpaAttributes, GpuPlanVariant::RAGGED};

    const GpuPlanRegistrySignatureKeyHash hasher;
    const GpuPlanRegistrySignatureKeyEqual eq;

    EXPECT_TRUE(eq(conv, convAgain));
    EXPECT_EQ(hasher(conv), hasher(convAgain));
    EXPECT_FALSE(eq(conv, matmul));
    EXPECT_FALSE(eq(dense, ragged));
    EXPECT_NE(hasher(dense), hasher(ragged));
}

// Every operation the GPU reference implements has one builder; one it does not implement (e.g.
// GDN, a custom op) is a capability miss, so the bundle harness falls through to the CPU
// reference.
TEST(TestGpuPlanRegistrySignatureKey, RegistryHasABuilderForEveryReferenceOperation)
{
    const GpuPlanBuilderRegistry registry;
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
        EXPECT_NO_THROW(registry.getPlanBuilder(GpuOperationSignatureKey{nodeType}))
            << hipdnn_flatbuffers_sdk::data_objects::EnumNameNodeAttributes(nodeType);
    }
    EXPECT_NO_THROW(registry.getPlanBuilder(
        GpuOperationSignatureKey{NodeAttributes::SdpaAttributes, GpuPlanVariant::RAGGED}));
    EXPECT_THROW(registry.getPlanBuilder(GpuOperationSignatureKey{NodeAttributes::GdnAttributes}),
                 hipdnn_integration_tests::ReferenceCapabilityError);
    EXPECT_THROW(
        registry.getPlanBuilder(GpuOperationSignatureKey{NodeAttributes::CustomOpAttributes}),
        hipdnn_integration_tests::ReferenceCapabilityError);
}
