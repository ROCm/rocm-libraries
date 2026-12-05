// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>

#include <hipdnn_flatbuffers_sdk/data_objects/layernorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "HipdnnMiopenSettings.hpp"
#include "MiopenTensor.hpp"

namespace miopen_plugin
{

// MIOpen sees x and y as [outer, inner]: the leading dims are the rows and the normalized suffix is
// flattened into one axis. The graph must already be accepted by layernorm_fwd_applicability.
class LayernormFwdParams
{
public:
    LayernormFwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::LayernormAttributes& attributes,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap);

    LayernormFwdParams(const LayernormFwdParams&) = delete;
    LayernormFwdParams& operator=(const LayernormFwdParams&) = delete;

    LayernormFwdParams(LayernormFwdParams&&) = default;
    LayernormFwdParams& operator=(LayernormFwdParams&&) = default;

    const MiopenTensor& x() const;
    const MiopenTensor& y() const;
    const MiopenTensor& scale() const;
    const MiopenTensor& bias() const;

    // MIOpen needs valid statistics descriptors even when it is given no buffer for them.
    const MiopenTensor& mean() const;
    const MiopenTensor& invVariance() const;

    // Set only for a stored (non-virtual) statistic, which is the one the graph binds.
    const std::optional<int64_t>& meanUid() const;
    const std::optional<int64_t>& invVarianceUid() const;

    const hipdnn_plugin_sdk::ScalarOperand& epsilon() const;

private:
    struct Layout
    {
        hipdnn_flatbuffers_sdk::data_objects::DataType dataType;
        int64_t outer;
        int64_t inner;
    };

    static Layout layoutOf(
        const hipdnn_flatbuffers_sdk::data_objects::LayernormAttributes& attributes,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap);

    LayernormFwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::LayernormAttributes& attributes,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap,
        const Layout& layout);

    MiopenTensor _x;
    MiopenTensor _y;
    MiopenTensor _scale;
    MiopenTensor _bias;
    MiopenTensor _mean;
    MiopenTensor _invVariance;
    std::optional<int64_t> _meanUid;
    std::optional<int64_t> _invVarianceUid;
    hipdnn_plugin_sdk::ScalarOperand _epsilon;
};

// Execution plan for a single LayerNorm forward node. In-place execution is not supported: the
// buffers bound to y, mean and inv_variance must not overlap any other tensor of the node.
// The caller guarantees this; execute() does not check it.
class MiopenLayernormFwdPlan : public hipdnn_plugin_sdk::IPlan<HipdnnMiopenHandle>
{
public:
    MiopenLayernormFwdPlan(LayernormFwdParams&& params,
                           const HipdnnMiopenSettings& executionSettings);

    MiopenLayernormFwdPlan(const MiopenLayernormFwdPlan&) = delete;
    MiopenLayernormFwdPlan& operator=(const MiopenLayernormFwdPlan&) = delete;

    MiopenLayernormFwdPlan(MiopenLayernormFwdPlan&&) = delete;
    MiopenLayernormFwdPlan& operator=(MiopenLayernormFwdPlan&&) = delete;

    ~MiopenLayernormFwdPlan() override = default;

    size_t getWorkspaceSize(const HipdnnMiopenHandle& handle) const override;

    void execute(const HipdnnMiopenHandle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers,
                 void* workspace = nullptr) const override;

private:
    LayernormFwdParams _params;
    HipdnnMiopenSettings _executionSettings;
};

} // namespace miopen_plugin
