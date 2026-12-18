// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <memory>
#include <ostream>
#include <unordered_map>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>

#include "GpuBatchnormBwdPlan.hpp"
#include "GpuBatchnormFwdInfPlan.hpp"
#include "GpuBatchnormFwdInfVariancePlan.hpp"
#include "GpuBatchnormFwdTrainPlan.hpp"
#include "GpuBlockScalePlan.hpp"
#include "GpuConvolutionBwdPlan.hpp"
#include "GpuConvolutionFwdPlan.hpp"
#include "GpuConvolutionWrwPlan.hpp"
#include "GpuLayernormBwdPlan.hpp"
#include "GpuLayernormFwdPlan.hpp"
#include "GpuMatmulPlan.hpp"
#include "GpuMoeGroupedMatmulPlan.hpp"
#include "GpuPointwisePlan.hpp"
#include "GpuRMSNormPlan.hpp"
#include "GpuReductionPlan.hpp"
#include "GpuResamplePlan.hpp"
#include "GpuSdpaBwdPlan.hpp"
#include "GpuSdpaFwdPlan.hpp"
#include "GpuSdpaRaggedFwdPlan.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

// Key of every GPU reference plan. Plans pass their tensor data types to HipRTC at run time, so
// the operation alone selects the builder; the builder asks the operation's shared data-type rule
// (hipdnn_test_sdk::utilities::reference_rules) whether it accepts the node. A new operation adds
// one line to getPlanBuilders(). `variant` tells apart plans of one operation that the executor
// picks by graph structure, not by data type (ragged SDPA).
enum class GpuPlanVariant : uint8_t
{
    DEFAULT = 0,
    RAGGED = 1,
};

struct GpuOperationSignatureKey
{
    hipdnn_flatbuffers_sdk::data_objects::NodeAttributes nodeType{
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::NONE};
    GpuPlanVariant variant{GpuPlanVariant::DEFAULT};

    std::size_t operator()(const GpuOperationSignatureKey& k) const noexcept
    {
        return k.hashSelf();
    }

    constexpr std::size_t hashSelf() const
    {
        return static_cast<std::size_t>(static_cast<int>(nodeType))
               ^ (static_cast<std::size_t>(variant) << 8);
    }

    bool operator==(const GpuOperationSignatureKey& other) const noexcept
    {
        return nodeType == other.nodeType && variant == other.variant;
    }

    static std::unordered_map<GpuOperationSignatureKey,
                              std::unique_ptr<IGpuGraphNodePlanBuilder>,
                              GpuOperationSignatureKey>
        getPlanBuilders()
    {
        using hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;

        std::unordered_map<GpuOperationSignatureKey,
                           std::unique_ptr<IGpuGraphNodePlanBuilder>,
                           GpuOperationSignatureKey>
            map;
        const auto add = [&map](NodeAttributes nodeType,
                                std::unique_ptr<IGpuGraphNodePlanBuilder> builder,
                                GpuPlanVariant variant = GpuPlanVariant::DEFAULT) {
            map[GpuOperationSignatureKey{nodeType, variant}] = std::move(builder);
        };
        add(NodeAttributes::BatchnormInferenceAttributes,
            std::make_unique<GpuBatchnormFwdInfPlanBuilder>());
        add(NodeAttributes::BatchnormInferenceAttributesVarianceExt,
            std::make_unique<GpuBatchnormFwdInfVariancePlanBuilder>());
        add(NodeAttributes::BatchnormAttributes,
            std::make_unique<GpuBatchnormFwdTrainPlanBuilder>());
        add(NodeAttributes::BatchnormBackwardAttributes,
            std::make_unique<GpuBatchnormBwdPlanBuilder>());
        add(NodeAttributes::BlockScaleQuantizeAttributes,
            std::make_unique<GpuBlockScaleQuantizePlanBuilder>());
        add(NodeAttributes::BlockScaleDequantizeAttributes,
            std::make_unique<GpuBlockScaleDequantizePlanBuilder>());
        add(NodeAttributes::ConvolutionFwdAttributes,
            std::make_unique<GpuConvolutionFwdPlanBuilder>());
        add(NodeAttributes::ConvolutionBwdAttributes,
            std::make_unique<GpuConvolutionBwdPlanBuilder>());
        add(NodeAttributes::ConvolutionWrwAttributes,
            std::make_unique<GpuConvolutionWrwPlanBuilder>());
        add(NodeAttributes::LayernormAttributes, std::make_unique<GpuLayernormFwdPlanBuilder>());
        add(NodeAttributes::LayernormBackwardAttributes,
            std::make_unique<GpuLayernormBwdPlanBuilder>());
        add(NodeAttributes::MatmulAttributes, std::make_unique<GpuMatmulPlanBuilder>());
        add(NodeAttributes::MoeGroupedMatmulAttributes,
            std::make_unique<GpuMoeGroupedMatmulPlanBuilder>());
        add(NodeAttributes::MoeGroupedMatmulBwdAttributes,
            std::make_unique<GpuMoeGroupedMatmulBwdPlanBuilder>());
        add(NodeAttributes::PointwiseAttributes, std::make_unique<GpuPointwisePlanBuilder>());
        add(NodeAttributes::ReductionAttributes, std::make_unique<GpuReductionPlanBuilder>());
        add(NodeAttributes::ResampleFwdAttributes, std::make_unique<GpuResampleFwdPlanBuilder>());
        add(NodeAttributes::ResampleBwdAttributes, std::make_unique<GpuResampleBwdPlanBuilder>());
        add(NodeAttributes::RMSNormAttributes, std::make_unique<GpuRMSNormFwdPlanBuilder>());
        add(NodeAttributes::RMSNormBackwardAttributes,
            std::make_unique<GpuRMSNormBwdPlanBuilder>());
        add(NodeAttributes::SdpaAttributes, std::make_unique<GpuSdpaFwdPlanBuilder>());
        add(NodeAttributes::SdpaAttributes,
            std::make_unique<GpuSdpaRaggedFwdPlanBuilder>(),
            GpuPlanVariant::RAGGED);
        add(NodeAttributes::SdpaBackwardAttributes, std::make_unique<GpuSdpaBwdPlanBuilder>());
        return map;
    }
};

inline std::ostream& operator<<(std::ostream& os, const GpuOperationSignatureKey& key)
{
    os << "GpuOperation("
       << hipdnn_flatbuffers_sdk::data_objects::EnumNameNodeAttributes(key.nodeType)
       << (key.variant == GpuPlanVariant::RAGGED ? ", ragged" : "") << ")";
    return os;
}

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
