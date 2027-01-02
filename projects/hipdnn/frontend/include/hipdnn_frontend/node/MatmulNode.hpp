// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#pragma once

#include "Node.hpp"
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_frontend/Error.hpp>
#include <hipdnn_frontend/attributes/GraphAttributes.hpp>
#include <hipdnn_frontend/attributes/MatmulAttributes.hpp>
#include <hipdnn_frontend/detail/MatmulPacker.hpp>
#include <hipdnn_frontend/detail/MatmulUnpacker.hpp>
#include <hipdnn_frontend/node/detail/Utilities.hpp>

namespace hipdnn_frontend::graph
{
class MatmulNode : public BaseNode<MatmulNode, NodeType::MATMUL>
{

public:
    MatmulAttributes attributes;

    MatmulNode(MatmulAttributes&& matmulAttributes, const GraphAttributes& graphAttrs)
        : BaseNode(graphAttrs)
        , attributes(std::move(matmulAttributes))
    {
    }

    Error unpack_from_descriptor(
        hipdnnBackendDescriptor_t opDesc,
        std::unordered_map<int64_t, std::shared_ptr<TensorAttributes>>& tensorMap) override
    {
        MatmulAttributes attrs;
        HIPDNN_CHECK_ERROR(detail::unpackMatmulOperation(opDesc, tensorMap, attrs));
        attributes = std::move(attrs);
        return {};
    }

    Error pre_validate_node() const override
    {
        const auto a = attributes.get_a();
        const auto b = attributes.get_b();
        const auto c = attributes.get_c();
        const auto minRank = 2;

        HIPDNN_CHECK_ERROR(validateTensors(a, b, c));
        HIPDNN_CHECK_ERROR(detail::validateMinimumTensorDimensions(a, minRank, "Input tensor A"));
        HIPDNN_CHECK_ERROR(detail::validateMinimumTensorDimensions(b, minRank, "Input tensor B"));

        const auto& aDims = a->get_dim();
        const auto& bDims = b->get_dim();

        const auto aRank = aDims.size();
        const auto bRank = bDims.size();
        HIPDNN_RETURN_IF_NE(aRank,
                            bRank,
                            ErrorCode::INVALID_VALUE,
                            "Matmul input tensors A and B must have the same rank: A has rank="
                                + std::to_string(aRank) + ", B has rank=" + std::to_string(bRank));

        const auto aK = aDims[aDims.size() - 1];
        const auto bK = bDims[bDims.size() - 2];
        HIPDNN_RETURN_IF_NE(
            aK,
            bK,
            ErrorCode::INVALID_VALUE,
            "MatmulNode: Inner dimensions must match (a[...,K] vs b[...,K,...]). Got "
                + std::to_string(aK) + " vs " + std::to_string(bK));

        const auto batchDims = aRank - minRank;
        HIPDNN_CHECK_ERROR(validateBroadcastableBatchDims(aDims, bDims, batchDims));

        if(detail::areTensorDimensionsSet(c))
        {
            HIPDNN_CHECK_ERROR(validateOutputDims(aDims, bDims, c->get_dim(), batchDims));
        }

        return {};
    }

    Error infer_properties_node() override
    {
        const auto a = attributes.get_a();
        const auto b = attributes.get_b();
        const auto c = attributes.get_c();

        HIPDNN_CHECK_ERROR(validateTensors(a, b, c));
        HIPDNN_CHECK_ERROR(attributes.fill_from_context(graph_attributes));

        if(c->get_dim().empty())
        {
            const auto& aDims = a->get_dim();
            const auto& bDims = b->get_dim();

            const auto minRank = 2;
            const auto batchDims = aDims.size() - minRank;
            HIPDNN_CHECK_ERROR(validateBroadcastableBatchDims(aDims, bDims, batchDims));

            std::vector<int64_t> cDims;
            cDims.reserve(aDims.size());
            for(size_t i = 0; i < batchDims; ++i)
            {
                cDims.push_back(std::max(aDims[i], bDims[i]));
            }
            cDims.push_back(aDims[aDims.size() - 2]);
            cDims.push_back(bDims[bDims.size() - 1]);

            c->set_dim(cDims);
        }

        if(c->get_stride().empty())
        {
            const auto cStrides = hipdnn_data_sdk::utilities::generateStrides(c->get_dim());
            c->set_stride(cStrides);
        }

        return {};
    }

    Error create_operation(
        std::unordered_map<int64_t, detail::ScopedHipdnnBackendDescriptor>& tensorDescs,
        std::vector<detail::ScopedHipdnnBackendDescriptor>& operations) const override
    {
        return detail::createMatmulOperation(attributes, tensorDescs, operations);
    }

private:
    static Error validateTensors(const std::shared_ptr<TensorAttributes>& a,
                                 const std::shared_ptr<TensorAttributes>& b,
                                 const std::shared_ptr<TensorAttributes>& c)
    {
        HIPDNN_RETURN_IF_FALSE(
            a, ErrorCode::ATTRIBUTE_NOT_SET, std::string("MatmulNode missing A input"));
        HIPDNN_RETURN_IF_FALSE(
            b, ErrorCode::ATTRIBUTE_NOT_SET, std::string("MatmulNode missing B input"));
        HIPDNN_RETURN_IF_FALSE(
            c, ErrorCode::ATTRIBUTE_NOT_SET, std::string("MatmulNode missing C output"));

        return {};
    }

    static Error validateBroadcastableBatchDims(const std::vector<int64_t>& aDims,
                                                const std::vector<int64_t>& bDims,
                                                size_t batchDims)
    {
        for(size_t i = 0; i < batchDims; ++i)
        {
            const auto aDimVal = aDims[i];
            const auto bDimVal = bDims[i];
            HIPDNN_RETURN_IF_TRUE(aDimVal % bDimVal != 0 && bDimVal % aDimVal != 0,
                                  ErrorCode::INVALID_VALUE,
                                  std::string("Matmul input tensors A and B have incompatible ")
                                      + "batch dimensions for broadcasting at index "
                                      + std::to_string(i) + ": A has dim=" + std::to_string(aDimVal)
                                      + ", B has dim=" + std::to_string(bDimVal));
        }

        return {};
    }

    static Error validateOutputDims(const std::vector<int64_t>& aDims,
                                    const std::vector<int64_t>& bDims,
                                    const std::vector<int64_t>& cDims,
                                    size_t batchDims)
    {
        HIPDNN_RETURN_IF_NE(cDims.size(),
                            aDims.size(),
                            ErrorCode::INVALID_VALUE,
                            std::string("MatmulNode: Output tensor C must have the same rank as ")
                                + "A and B: C has rank=" + std::to_string(cDims.size())
                                + ", A has rank=" + std::to_string(aDims.size()));

        for(size_t i = 0; i < batchDims; ++i)
        {
            const auto expected = std::max(aDims[i], bDims[i]);
            HIPDNN_RETURN_IF_NE(cDims[i],
                                expected,
                                ErrorCode::INVALID_VALUE,
                                "MatmulNode: Output tensor C batch dimension at index "
                                    + std::to_string(i) + " must be " + std::to_string(expected)
                                    + " (max of A and B), got " + std::to_string(cDims[i]));
        }

        const auto aM = aDims[batchDims];
        const auto cM = cDims[batchDims];
        HIPDNN_RETURN_IF_NE(cM,
                            aM,
                            ErrorCode::INVALID_VALUE,
                            "MatmulNode: Output rows must match (c[...,M,N] vs a[...,M,K]). Got "
                                + std::to_string(cM) + " vs " + std::to_string(aM));

        const auto bN = bDims[batchDims + 1];
        const auto cN = cDims[batchDims + 1];
        HIPDNN_RETURN_IF_NE(cN,
                            bN,
                            ErrorCode::INVALID_VALUE,
                            "MatmulNode: Output columns must match (c[...,M,N] vs b[...,K,N]). Got "
                                + std::to_string(cN) + " vs " + std::to_string(bN));

        return {};
    }
};
}
