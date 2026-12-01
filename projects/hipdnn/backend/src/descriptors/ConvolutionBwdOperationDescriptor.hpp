// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "BackendDescriptor.hpp"
#include "IGraphOperation.hpp"
#include "TensorDescriptor.hpp"
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_bwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <unordered_map>

namespace hipdnn_backend
{

class ConvolutionBwdOperationDescriptor
    : public HipdnnBackendDescriptorImpl<ConvolutionBwdOperationDescriptor>,
      public IGraphOperation
{
public:
    void finalize() override;

    void getAttribute(hipdnnBackendAttributeName_t attributeName,
                      hipdnnBackendAttributeType_t attributeType,
                      int64_t requestedElementCount,
                      int64_t* elementCount,
                      void* arrayOfElements) const override;

    void setAttribute(hipdnnBackendAttributeName_t attributeName,
                      hipdnnBackendAttributeType_t attributeType,
                      int64_t elementCount,
                      const void* arrayOfElements) override;

    const hipdnn_flatbuffers_sdk::data_objects::ConvolutionBwdAttributesT& getData() const
    {
        return _data;
    }

    std::shared_ptr<TensorDescriptor> getDyDesc() const
    {
        return _dyDesc;
    }
    std::shared_ptr<TensorDescriptor> getWDesc() const
    {
        return _wDesc;
    }
    std::shared_ptr<TensorDescriptor> getDxDesc() const
    {
        return _dxDesc;
    }

    hipdnn_flatbuffers_sdk::data_objects::DataType getComputeDataType() const
    {
        return _computeDataType;
    }

    std::vector<std::shared_ptr<TensorDescriptor>> getTensorDescriptors() const override;
    std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::NodeT> buildNode() const override;

    // Creates a finalized ConvolutionBwdOperationDescriptor directly from a FlatBuffer NodeT.
    // Casts nodeT.attributes to ConvolutionBwdAttributesT internally, then directly assigns
    // the data struct, looks up tensor descriptors from the tensor map, and calls finalize().
    static std::shared_ptr<ConvolutionBwdOperationDescriptor>
        fromNode(const hipdnn_flatbuffers_sdk::data_objects::NodeT& nodeT,
                 const std::unordered_map<int64_t, std::shared_ptr<TensorDescriptor>>& tensorMap);

    static hipdnnBackendDescriptorType_t getStaticType();

    std::string toString() const override;

private:
    hipdnn_flatbuffers_sdk::data_objects::ConvolutionBwdAttributesT _data;

    std::shared_ptr<TensorDescriptor> _dyDesc;
    std::shared_ptr<TensorDescriptor> _wDesc;
    std::shared_ptr<TensorDescriptor> _dxDesc;

    hipdnn_flatbuffers_sdk::data_objects::DataType _computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET;

    std::string _name;
};

} // namespace hipdnn_backend
