// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>

#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "MiopenActivationDescriptor.hpp"
#include "MiopenTensor.hpp"

namespace miopen_plugin
{

// Shared execution plan for all unary pointwise activations (ReLU family, Sigmoid, Tanh, ...).
// The activation itself lives in MiopenActivationDescriptor / mapPointwiseModeToMiopenActivation.
// With a flat element count the plan describes both tensors as one {1, 1, 1, N} view, which
// unary_activation_applicability has proved pairs the same elements as the graph's layout.
class MiopenUnaryActivationPlan : public hipdnn_plugin_sdk::IPlan<HipdnnMiopenHandle>
{
public:
    MiopenUnaryActivationPlan(
        const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes& attributes,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap,
        std::optional<int32_t> flatElementCount = std::nullopt);

    MiopenUnaryActivationPlan(const MiopenUnaryActivationPlan&) = delete;
    MiopenUnaryActivationPlan& operator=(const MiopenUnaryActivationPlan&) = delete;

    MiopenUnaryActivationPlan(MiopenUnaryActivationPlan&&) = delete;
    MiopenUnaryActivationPlan& operator=(MiopenUnaryActivationPlan&&) = delete;

    ~MiopenUnaryActivationPlan() override = default;

    size_t getWorkspaceSize(const HipdnnMiopenHandle& handle) const override;

    void execute(const HipdnnMiopenHandle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers,
                 void* workspace = nullptr) const override;

private:
    MiopenTensor _input;
    MiopenTensor _output;
    MiopenActivationDescriptor _activation;
    std::optional<size_t> _flatSpanBytes;
};

} // namespace miopen_plugin
