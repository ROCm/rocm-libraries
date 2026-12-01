// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#pragma once

#include "Node.hpp"
#include <hipdnn_frontend/Error.hpp>
#include <hipdnn_frontend/attributes/BatchnormInferenceAttributesVarianceExt.hpp>
#include <hipdnn_frontend/attributes/GraphAttributes.hpp>
#include <hipdnn_frontend/detail/BatchnormInferenceNodeVarianceExtUnpacker.hpp>
#include <hipdnn_frontend/detail/BatchnormInferenceVarianceExtPacker.hpp>
#include <hipdnn_frontend/node/detail/Utilities.hpp>

namespace hipdnn_frontend::graph
{
class BatchnormInferenceNodeVarianceExt
    : public BaseNode<BatchnormInferenceNodeVarianceExt, NodeType::BATCHNORM_INFERENCE_VARIANCE_EXT>
{
public:
    BatchnormInferenceAttributesVarianceExt attributes;

    BatchnormInferenceNodeVarianceExt(BatchnormInferenceAttributesVarianceExt&& batchnormAttrs,
                                      const GraphAttributes& graphAttrs)
        : BaseNode(graphAttrs)
        , attributes(std::move(batchnormAttrs))
    {
    }

    Error pre_validate_node() const override
    {
        HIPDNN_RETURN_IF_FALSE(attributes.get_x(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormInferenceNodeVarianceExt missing x for pre-validation");

        HIPDNN_RETURN_IF_FALSE(
            attributes.get_scale(),
            ErrorCode::ATTRIBUTE_NOT_SET,
            "BatchnormInferenceNodeVarianceExt missing scale for pre-validation");

        HIPDNN_RETURN_IF_FALSE(attributes.get_bias(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormInferenceNodeVarianceExt missing bias for pre-validation");

        HIPDNN_RETURN_IF_FALSE(attributes.get_y(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormInferenceNodeVarianceExt missing y for pre-validation");

        HIPDNN_RETURN_IF_FALSE(attributes.get_mean(),
                               ErrorCode::ATTRIBUTE_NOT_SET,
                               "BatchnormInferenceNodeVarianceExt missing mean for pre-validation");

        HIPDNN_RETURN_IF_FALSE(
            attributes.get_variance(),
            ErrorCode::ATTRIBUTE_NOT_SET,
            "BatchnormInferenceNodeVarianceExt missing variance for pre-validation");

        HIPDNN_RETURN_IF_FALSE(
            attributes.get_epsilon(),
            ErrorCode::ATTRIBUTE_NOT_SET,
            "BatchnormInferenceNodeVarianceExt missing epsilon for pre-validation");

        HIPDNN_CHECK_ERROR(detail::validateScalarParameter(attributes.get_epsilon(), "Epsilon"));

        const auto x = attributes.get_x();
        const auto y = attributes.get_y();
        const auto scale = attributes.get_scale();
        const auto bias = attributes.get_bias();
        const auto mean = attributes.get_mean();
        const auto variance = attributes.get_variance();

        HIPDNN_CHECK_ERROR(detail::validateMinimumTensorDimensions(x, 2, "Input tensor (x)"));
        HIPDNN_CHECK_ERROR(detail::validateMinimumTensorDimensions(scale, 2, "Scale tensor"));
        HIPDNN_CHECK_ERROR(detail::validateMinimumTensorDimensions(bias, 2, "Bias tensor"));
        HIPDNN_CHECK_ERROR(detail::validateMinimumTensorDimensions(mean, 2, "Mean tensor"));
        HIPDNN_CHECK_ERROR(detail::validateMinimumTensorDimensions(variance, 2, "Variance tensor"));

        HIPDNN_CHECK_ERROR(
            detail::validateTensorShapesMatchIfSet(x, y, "Input tensor (x)", "Output tensor (y)"));

        auto& xDims = x->get_dim();
        const int64_t channels = xDims[1];

        HIPDNN_CHECK_ERROR(detail::validateChannelOnlyTensorShape(scale, channels, "Scale tensor"));

        HIPDNN_CHECK_ERROR(detail::validateChannelOnlyTensorShape(bias, channels, "Bias tensor"));

        HIPDNN_CHECK_ERROR(detail::validateChannelOnlyTensorShape(mean, channels, "Mean tensor"));

        HIPDNN_CHECK_ERROR(
            detail::validateChannelOnlyTensorShape(variance, channels, "Variance tensor"));

        // NOTE: Unlike training, inference does NOT require m > 1 (where m = N*H*W for 4D
        // or m = N*D*H*W for 5D) since it uses pre-computed statistics rather than
        // computing batch statistics.

        return {ErrorCode::OK, ""};
    }

    Error infer_properties_node() override
    {
        const auto x = attributes.get_x();
        const auto y = attributes.get_y();

        if(!x)
        {
            return {ErrorCode::ATTRIBUTE_NOT_SET,
                    "BatchnormInferenceNodeVarianceExt missing x for setting properties"};
        }

        if(!y)
        {
            return {ErrorCode::ATTRIBUTE_NOT_SET,
                    "BatchnormInferenceNodeVarianceExt missing y for setting properties"};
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

        return {};
    }

    Error create_operation(
        std::unordered_map<int64_t, detail::ScopedHipdnnBackendDescriptor>& tensorDescs,
        std::vector<detail::ScopedHipdnnBackendDescriptor>& operations) const override
    {
        return detail::createBatchnormInferenceVarianceExtOperation(
            attributes, tensorDescs, operations);
    }

    Error unpack_from_descriptor(
        hipdnnBackendDescriptor_t opDesc,
        std::unordered_map<int64_t, std::shared_ptr<TensorAttributes>>& tensorMap) override
    {
        BatchnormInferenceAttributesVarianceExt attrs;
        HIPDNN_CHECK_ERROR(
            detail::unpackBatchnormInferenceVarianceExtOperation(opDesc, tensorMap, attrs));
        attributes = std::move(attrs);
        return {};
    }
};
}
