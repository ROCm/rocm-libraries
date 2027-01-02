// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#pragma once

#include "Node.hpp"
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_frontend/Error.hpp>
#include <hipdnn_frontend/attributes/BatchnormAttributes.hpp>
#include <hipdnn_frontend/attributes/GraphAttributes.hpp>
#include <hipdnn_frontend/detail/BatchnormPacker.hpp>
#include <hipdnn_frontend/detail/BatchnormUnpacker.hpp>
#include <hipdnn_frontend/node/detail/Utilities.hpp>

namespace hipdnn_frontend::graph
{
class BatchnormNode : public BaseNode<BatchnormNode, NodeType::BATCHNORM>
{
public:
    BatchnormAttributes attributes;

    BatchnormNode(BatchnormAttributes&& batchnormAttrs, const GraphAttributes& graphAttrs)
        : BaseNode(graphAttrs)
        , attributes(std::move(batchnormAttrs))
    {
    }

    Error unpack_from_descriptor(
        hipdnnBackendDescriptor_t opDesc,
        std::unordered_map<int64_t, std::shared_ptr<TensorAttributes>>& tensorMap) override
    {
        BatchnormAttributes attrs;
        HIPDNN_CHECK_ERROR(detail::unpackBatchnormOperation(opDesc, tensorMap, attrs));
        attributes = std::move(attrs);
        return {};
    }

    Error pre_validate_node() const override
    {
        HIPDNN_RETURN_IF_FALSE(attributes.get_x(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormNode missing x for pre-validation");

        HIPDNN_RETURN_IF_FALSE(attributes.get_y(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormNode missing y for pre-validation");

        HIPDNN_RETURN_IF_FALSE(attributes.get_scale(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormNode missing scale for pre-validation");

        HIPDNN_RETURN_IF_FALSE(attributes.get_bias(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormNode missing bias for pre-validation");

        HIPDNN_RETURN_IF_FALSE(attributes.get_epsilon(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormNode missing epsilon for pre-validation");

        const auto x = attributes.get_x();
        const auto y = attributes.get_y();
        const auto scale = attributes.get_scale();
        const auto bias = attributes.get_bias();
        const auto epsilon = attributes.get_epsilon();

        HIPDNN_CHECK_ERROR(detail::validateMinimumTensorDimensions(x, 2, "Input tensor (x)"));
        HIPDNN_CHECK_ERROR(detail::validateMinimumTensorDimensions(scale, 1, "Scale tensor"));
        HIPDNN_CHECK_ERROR(detail::validateMinimumTensorDimensions(bias, 1, "Bias tensor"));

        HIPDNN_CHECK_ERROR(detail::validateScalarParameter(epsilon, "Epsilon"));

        HIPDNN_CHECK_ERROR(
            detail::validateTensorShapesMatchIfSet(x, y, "Input tensor (x)", "Output tensor (y)"));

        auto& xDims = x->get_dim();
        const int64_t channels = xDims[1];

        HIPDNN_CHECK_ERROR(
            detail::validateTensorShapesMatchIfSet(scale, bias, "Scale tensor", "Bias tensor"));
        const auto& scaleDims = scale->get_dim();
        const size_t scaleChannelIndex = (scaleDims.size() > 1 && scaleDims[0] == 1) ? 1 : 0;
        HIPDNN_RETURN_IF_NE(scaleDims[scaleChannelIndex],
                            channels,
                            ErrorCode::INVALID_VALUE,
                            detail::getTensorNameForError(scale, "Scale tensor")
                                + " channel dimension (index " + std::to_string(scaleChannelIndex)
                                + ") must be " + std::to_string(channels) + ", got "
                                + std::to_string(scaleDims[scaleChannelIndex]));
        HIPDNN_CHECK_ERROR(
            detail::validateChannelOnlyShapeIfSet(attributes.get_mean(), channels, "Mean tensor"));
        HIPDNN_CHECK_ERROR(detail::validateChannelOnlyShapeIfSet(
            attributes.get_inv_variance(), channels, "Inverse variance tensor"));

        const auto prevRunningMean = attributes.get_prev_running_mean();
        const auto prevRunningVar = attributes.get_prev_running_variance();
        const auto nextRunningMean = attributes.get_next_running_mean();
        const auto nextRunningVar = attributes.get_next_running_variance();

        const bool hasPrevRunningMean = prevRunningMean != nullptr;
        const bool hasPrevRunningVar = prevRunningVar != nullptr;
        const bool hasNextRunningMean = nextRunningMean != nullptr;
        const bool hasNextRunningVar = nextRunningVar != nullptr;

        if(hasPrevRunningMean || hasPrevRunningVar || hasNextRunningMean || hasNextRunningVar)
        {
            HIPDNN_RETURN_IF_FALSE(
                hasPrevRunningMean && hasPrevRunningVar && hasNextRunningMean && hasNextRunningVar,
                ErrorCode::INVALID_VALUE,
                "BatchnormNode: If any running statistics are provided, all running "
                "statistics "
                "(prev_running_mean, prev_running_variance, next_running_mean, "
                "next_running_variance) must be provided");

            HIPDNN_CHECK_ERROR(detail::validateChannelOnlyShapeIfSet(
                prevRunningMean, channels, "Previous running mean tensor"));
            HIPDNN_CHECK_ERROR(detail::validateChannelOnlyShapeIfSet(
                prevRunningVar, channels, "Previous running variance tensor"));
            HIPDNN_CHECK_ERROR(detail::validateChannelOnlyShapeIfSet(
                nextRunningMean, channels, "Next running mean tensor"));
            HIPDNN_CHECK_ERROR(detail::validateChannelOnlyShapeIfSet(
                nextRunningVar, channels, "Next running variance tensor"));
        }

        HIPDNN_CHECK_ERROR(detail::validateBatchNormTrainingSpatialDimensions(
            x, scale, "Batch normalization training"));

        return {ErrorCode::OK, ""};
    }

    Error infer_properties_node() override
    {
        auto x = attributes.get_x();
        const auto y = attributes.get_y();

        if(!x)
        {
            return {ErrorCode::ATTRIBUTE_NOT_SET, "BatchnormNode missing x for setting properties"};
        }

        if(!y)
        {
            return {ErrorCode::ATTRIBUTE_NOT_SET, "BatchnormNode missing y for setting properties"};
        }

        HIPDNN_CHECK_ERROR(attributes.fill_from_context(graph_attributes));

        if(y->get_dim().empty())
        {
            y->set_dim(x->get_dim());
        }

        if(y->get_stride().empty())
        {
            y->set_stride(x->get_stride());
        }

        const auto inferCTensor = [&](std::shared_ptr<TensorAttributes>& tensorToInfer) {
            if(tensorToInfer->get_dim().empty())
            {
                std::vector<int64_t> tensorDims(x->get_dim().size(), 1);
                tensorDims[1] = x->get_dim()[1];
                tensorToInfer->set_dim(tensorDims);
            }

            if(tensorToInfer->get_stride().empty())
            {
                const auto strideOrder
                    = hipdnn_data_sdk::utilities::extractStrideOrder(x->get_stride());
                tensorToInfer->set_stride(hipdnn_data_sdk::utilities::generateStrides(
                    tensorToInfer->get_dim(), strideOrder));
            }
        };

        auto mean = attributes.get_mean();
        auto invVar = attributes.get_inv_variance();

        if(mean)
        {
            inferCTensor(mean);
        }

        if(invVar)
        {
            inferCTensor(invVar);
        }

        const auto prevRunningMean = attributes.get_prev_running_mean();
        const auto prevRunningVar = attributes.get_prev_running_variance();

        auto nextRunningMean = attributes.get_next_running_mean();
        auto nextRunningVar = attributes.get_next_running_variance();

        if(prevRunningMean && prevRunningVar && nextRunningMean && nextRunningVar)
        {
            inferCTensor(nextRunningMean);
            inferCTensor(nextRunningVar);
        }

        return {};
    }

    void gather_hipdnn_tensors(detail::OrderedTensorSet& allTensors) const override
    {
        BaseNode<BatchnormNode, NodeType::BATCHNORM>::gather_hipdnn_tensors(allTensors);

        for(const auto& tensor : attributes.peer_stats)
        {
            detail::insertTensorWithAux(allTensors, tensor);
        }
    }

    Error create_operation(
        std::unordered_map<int64_t, detail::ScopedHipdnnBackendDescriptor>& tensorDescs,
        std::vector<detail::ScopedHipdnnBackendDescriptor>& operations) const override
    {
        return detail::createBatchnormOperation(attributes, tensorDescs, operations);
    }
};

typedef BatchnormNode BatchNormNode;
}
