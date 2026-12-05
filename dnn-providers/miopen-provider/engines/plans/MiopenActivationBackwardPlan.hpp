// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>

#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "MiopenActivationDescriptor.hpp"
#include "MiopenTensor.hpp"

namespace miopen_plugin
{

// Parameters of standalone activation backward (RELU_BWD, SIGMOID_BWD, TANH_BWD) for MIOpen's
// miopenActivationBackward. Every tensor is described as one flat packed array. The plan builder
// constructs them only for graphs that its applicability checks accept, so they trust the graph.
class MiopenActivationBackwardParams
{
    using PointwiseAttributes = hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes;
    using TensorAttributes = hipdnn_flatbuffers_sdk::data_objects::TensorAttributes;
    using TensorMap = std::unordered_map<int64_t, const TensorAttributes*>;

public:
    MiopenActivationBackwardParams(const PointwiseAttributes& attributes,
                                   const TensorMap& tensorMap);

    MiopenActivationBackwardParams(const MiopenActivationBackwardParams&) = delete;
    MiopenActivationBackwardParams& operator=(const MiopenActivationBackwardParams&) = delete;

    MiopenActivationBackwardParams(MiopenActivationBackwardParams&&) = default;
    MiopenActivationBackwardParams& operator=(MiopenActivationBackwardParams&&) = default;

    const MiopenTensor& dy() const;
    const MiopenTensor& x() const;
    const MiopenTensor& dx() const;
    const MiopenActivationDescriptor& activation() const;

    // Bytes of scratch for the recomputed forward result: none for ReLU, otherwise the size that
    // MIOpen reports for one flat IO tensor (sigmoid and tanh).
    size_t workspaceSize() const;

private:
    MiopenActivationBackwardParams(const PointwiseAttributes& attributes,
                                   const TensorMap& tensorMap,
                                   const TensorAttributes& x);

    MiopenTensor _dy;
    MiopenTensor _x;
    MiopenTensor _dx;
    MiopenActivationDescriptor _activation;
    size_t _workspaceSize;
};

class MiopenActivationBackwardPlan : public hipdnn_plugin_sdk::IPlan<HipdnnMiopenHandle>
{
public:
    explicit MiopenActivationBackwardPlan(MiopenActivationBackwardParams&& params);

    MiopenActivationBackwardPlan(const MiopenActivationBackwardPlan&) = delete;
    MiopenActivationBackwardPlan& operator=(const MiopenActivationBackwardPlan&) = delete;

    MiopenActivationBackwardPlan(MiopenActivationBackwardPlan&&) = default;
    MiopenActivationBackwardPlan& operator=(MiopenActivationBackwardPlan&&) = default;

    size_t getWorkspaceSize(const HipdnnMiopenHandle& handle) const override;
    void execute(const HipdnnMiopenHandle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers,
                 void* workspace = nullptr) const override;

private:
    MiopenActivationBackwardParams _params;
};

} // namespace miopen_plugin
