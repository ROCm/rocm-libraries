// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#pragma once

#include "Node.hpp"
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_frontend/Error.hpp>
#include <hipdnn_frontend/attributes/BatchnormBackwardAttributes.hpp>
#include <hipdnn_frontend/attributes/GraphAttributes.hpp>
#include <hipdnn_frontend/detail/BatchnormBackwardPacker.hpp>
#include <hipdnn_frontend/detail/BatchnormBackwardUnpacker.hpp>
#include <hipdnn_frontend/node/detail/Utilities.hpp>

namespace hipdnn_frontend::graph
{

class BatchnormBackwardNode : public BaseNode<BatchnormBackwardNode, NodeType::BATCHNORM_BACKWARD>
{
public:
    BatchnormBackwardAttributes attributes;

    BatchnormBackwardNode(BatchnormBackwardAttributes&& batchnormAttrs,
                          const GraphAttributes& graphAttrs)
        : BaseNode(graphAttrs)
        , attributes(std::move(batchnormAttrs))
    {
    }

    Error unpack_from_descriptor(
        hipdnnBackendDescriptor_t opDesc,
        std::unordered_map<int64_t, std::shared_ptr<TensorAttributes>>& tensorMap) override
    {
        BatchnormBackwardAttributes attrs;
        HIPDNN_CHECK_ERROR(detail::unpackBatchnormBackwardOperation(opDesc, tensorMap, attrs));
        attributes = std::move(attrs);
        return {};
    }

    Error pre_validate_node() const override
    {
        HIPDNN_RETURN_IF_FALSE(attributes.get_dy(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormBackwardNode missing dy for pre-validation");

        HIPDNN_RETURN_IF_FALSE(attributes.get_x(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormBackwardNode missing x for pre-validation");

        HIPDNN_RETURN_IF_FALSE(attributes.get_scale(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormBackwardNode missing scale for pre-validation");

        HIPDNN_RETURN_IF_FALSE(attributes.get_dx(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormBackwardNode missing dx for pre-validation");

        HIPDNN_RETURN_IF_FALSE(attributes.get_dscale(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormBackwardNode missing dscale for pre-validation");

        HIPDNN_RETURN_IF_FALSE(attributes.get_dbias(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormBackwardNode missing dbias for pre-validation");

        const auto dy = attributes.get_dy();
        const auto x = attributes.get_x();
        const auto dx = attributes.get_dx();
        const auto scale = attributes.get_scale();
        const auto dscale = attributes.get_dscale();
        const auto dbias = attributes.get_dbias();

        HIPDNN_CHECK_ERROR(detail::validateMinimumTensorDimensions(x, 2, "Input tensor (x)"));
        HIPDNN_CHECK_ERROR(
            detail::validateMinimumTensorDimensions(dy, 2, "Gradient input tensor (dy)"));
        HIPDNN_CHECK_ERROR(detail::validateMinimumTensorDimensions(scale, 2, "Scale tensor"));

        HIPDNN_CHECK_ERROR(detail::validateTensorShapesMatch(
            x, dy, "Input tensor (x)", "Gradient input tensor (dy)"));

        HIPDNN_CHECK_ERROR(detail::validateTensorShapesMatchIfSet(
            x, dx, "Input tensor (x)", "Gradient output tensor (dx)"));

        const auto mean = attributes.get_mean();
        const auto invVar = attributes.get_inv_variance();

        auto& xDims = x->get_dim();
        const int64_t channels = xDims[1];

        HIPDNN_CHECK_ERROR(detail::validateChannelOnlyTensorShape(scale, channels, "Scale tensor"));

        HIPDNN_CHECK_ERROR(detail::validateChannelOnlyShapeIfSet(
            dscale, channels, "Scale gradient tensor (dscale)"));
        HIPDNN_CHECK_ERROR(
            detail::validateChannelOnlyShapeIfSet(dbias, channels, "Bias gradient tensor (dbias)"));

        HIPDNN_CHECK_ERROR(detail::validateChannelOnlyShapeIfSet(mean, channels, "Mean tensor"));
        HIPDNN_CHECK_ERROR(
            detail::validateChannelOnlyShapeIfSet(invVar, channels, "Inverse variance tensor"));

        const bool hasMean = (mean != nullptr);
        const bool hasInvVariance = (invVar != nullptr);
        if(hasMean != hasInvVariance)
        {
            return {ErrorCode::INVALID_VALUE,
                    "BatchnormBackwardNode requires both mean and inv_variance to be set, or "
                    "neither"};
        }

        HIPDNN_CHECK_ERROR(detail::validateBatchNormTrainingSpatialDimensions(
            x, scale, "Batch normalization backward"));

        return {ErrorCode::OK, ""};
    }

    Error infer_properties_node() override
    {
        auto x = attributes.get_x();
        const auto dx = attributes.get_dx();
        auto dscale = attributes.get_dscale();
        auto dbias = attributes.get_dbias();

        if(!x)
        {
            return {ErrorCode::ATTRIBUTE_NOT_SET,
                    "BatchnormBackwardNode missing x for setting properties"};
        }
        if(!dx)
        {
            return {ErrorCode::ATTRIBUTE_NOT_SET,
                    "BatchnormBackwardNode missing dx for setting properties"};
        }
        if(!dscale)
        {
            return {ErrorCode::ATTRIBUTE_NOT_SET,
                    "BatchnormBackwardNode missing dscale for setting properties"};
        }
        if(!dbias)
        {
            return {ErrorCode::ATTRIBUTE_NOT_SET,
                    "BatchnormBackwardNode missing dbias for setting properties"};
        }

        HIPDNN_CHECK_ERROR(attributes.fill_from_context(graph_attributes));

        if(dx->get_dim().empty())
        {
            dx->set_dim(x->get_dim());
        }

        if(dx->get_stride().empty())
        {
            dx->set_stride(x->get_stride());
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

        inferCTensor(dscale);
        inferCTensor(dbias);

        return {};
    }

    void gather_hipdnn_tensors(detail::OrderedTensorSet& allTensors) const override
    {
        BaseNode<BatchnormBackwardNode, NodeType::BATCHNORM_BACKWARD>::gather_hipdnn_tensors(
            allTensors);

        for(const auto& tensor : attributes.peer_stats)
        {
            detail::insertTensorWithAux(allTensors, tensor);
        }
    }

    Error create_operation(
        std::unordered_map<int64_t, detail::ScopedHipdnnBackendDescriptor>& tensorDescs,
        std::vector<detail::ScopedHipdnnBackendDescriptor>& operations) const override
    {
        return detail::createBatchnormBackwardOperation(attributes, tensorDescs, operations);
    }
};

typedef BatchnormBackwardNode DBNNode;
}
