// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <memory>
#include <ostream>
#include <unordered_map>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BatchnormBwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BatchnormFwdInferencePlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BatchnormFwdInferenceWithVariancePlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BatchnormTrainPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BlockScaleDequantizePlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BlockScaleQuantizePlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ConvolutionBwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ConvolutionFwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ConvolutionWrwPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/LayernormBpropPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/LayernormFpropPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/MatmulPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/MoeGroupedMatmulBwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/MoeGroupedMatmulPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PointwisePlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/RMSNormBwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/RMSNormFwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ReductionPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ResampleBwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ResampleFwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/SdpaBwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/SdpaFwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/SdpaRaggedFwdPlan.hpp>

namespace hipdnn_test_sdk::detail
{

// Key of every CPU reference plan. Plans read their tensor data types at run time, so the
// operation alone selects the builder; the builder asks the operation's shared data-type rule
// (utilities::reference_rules) whether it accepts the node. A new operation adds one line to
// getPlanBuilders(). `variant` tells apart plans of one operation that the executor picks by graph
// structure, not by data type (ragged SDPA).
enum class PlanVariant : uint8_t
{
    DEFAULT = 0,
    RAGGED = 1,
};

struct OperationSignatureKey
{
    hipdnn_flatbuffers_sdk::data_objects::NodeAttributes nodeType{
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::NONE};
    PlanVariant variant{PlanVariant::DEFAULT};

    std::size_t operator()(const OperationSignatureKey& k) const noexcept
    {
        return k.hashSelf();
    }

    constexpr std::size_t hashSelf() const
    {
        return static_cast<std::size_t>(static_cast<int>(nodeType))
               ^ (static_cast<std::size_t>(variant) << 8);
    }

    bool operator==(const OperationSignatureKey& other) const noexcept
    {
        return nodeType == other.nodeType && variant == other.variant;
    }

    static std::unordered_map<OperationSignatureKey,
                              std::unique_ptr<IGraphNodePlanBuilder>,
                              OperationSignatureKey>
        getPlanBuilders()
    {
        using hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;

        std::unordered_map<OperationSignatureKey,
                           std::unique_ptr<IGraphNodePlanBuilder>,
                           OperationSignatureKey>
            map;
        const auto add = [&map](NodeAttributes nodeType,
                                std::unique_ptr<IGraphNodePlanBuilder> builder,
                                PlanVariant variant = PlanVariant::DEFAULT) {
            map[OperationSignatureKey{nodeType, variant}] = std::move(builder);
        };
        add(NodeAttributes::BatchnormInferenceAttributes,
            std::make_unique<BatchnormFwdInferencePlanBuilder>());
        add(NodeAttributes::BatchnormInferenceAttributesVarianceExt,
            std::make_unique<BatchnormFwdInferenceWithVariancePlanBuilder>());
        add(NodeAttributes::BatchnormAttributes, std::make_unique<BatchnormTrainPlanBuilder>());
        add(NodeAttributes::BatchnormBackwardAttributes,
            std::make_unique<BatchnormBwdPlanBuilder>());
        add(NodeAttributes::BlockScaleQuantizeAttributes,
            std::make_unique<BlockScaleQuantizePlanBuilder>());
        add(NodeAttributes::BlockScaleDequantizeAttributes,
            std::make_unique<BlockScaleDequantizePlanBuilder>());
        add(NodeAttributes::ConvolutionFwdAttributes,
            std::make_unique<ConvolutionFwdPlanBuilder>());
        add(NodeAttributes::ConvolutionBwdAttributes,
            std::make_unique<ConvolutionBwdPlanBuilder>());
        add(NodeAttributes::ConvolutionWrwAttributes,
            std::make_unique<ConvolutionWrwPlanBuilder>());
        add(NodeAttributes::LayernormAttributes, std::make_unique<LayernormFpropPlanBuilder>());
        add(NodeAttributes::LayernormBackwardAttributes,
            std::make_unique<LayernormBpropPlanBuilder>());
        add(NodeAttributes::MatmulAttributes, std::make_unique<MatmulPlanBuilder>());
        add(NodeAttributes::MoeGroupedMatmulAttributes,
            std::make_unique<MoeGroupedMatmulPlanBuilder>());
        add(NodeAttributes::MoeGroupedMatmulBwdAttributes,
            std::make_unique<MoeGroupedMatmulBwdPlanBuilder>());
        add(NodeAttributes::PointwiseAttributes, std::make_unique<PointwisePlanBuilder>());
        add(NodeAttributes::ReductionAttributes, std::make_unique<ReductionPlanBuilder>());
        add(NodeAttributes::ResampleFwdAttributes, std::make_unique<ResampleFwdPlanBuilder>());
        add(NodeAttributes::ResampleBwdAttributes, std::make_unique<ResampleBwdPlanBuilder>());
        add(NodeAttributes::RMSNormAttributes, std::make_unique<RMSNormFwdPlanBuilder>());
        add(NodeAttributes::RMSNormBackwardAttributes, std::make_unique<RMSNormBwdPlanBuilder>());
        add(NodeAttributes::SdpaAttributes, std::make_unique<SdpaFwdPlanBuilder>());
        add(NodeAttributes::SdpaAttributes,
            std::make_unique<SdpaRaggedFwdPlanBuilder>(),
            PlanVariant::RAGGED);
        add(NodeAttributes::SdpaBackwardAttributes, std::make_unique<SdpaBwdPlanBuilder>());
        return map;
    }
};

inline std::ostream& operator<<(std::ostream& os, const OperationSignatureKey& key)
{
    os << "Operation(" << hipdnn_flatbuffers_sdk::data_objects::EnumNameNodeAttributes(key.nodeType)
       << (key.variant == PlanVariant::RAGGED ? ", ragged" : "") << ")";
    return os;
}

} // namespace hipdnn_test_sdk::detail
