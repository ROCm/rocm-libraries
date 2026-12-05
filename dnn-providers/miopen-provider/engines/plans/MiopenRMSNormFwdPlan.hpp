// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>

#include <hipdnn_flatbuffers_sdk/data_objects/rmsnorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "MiopenTensor.hpp"

namespace miopen_plugin
{

// Parameters of standalone RMSNorm forward for MIOpen's T5LayerNorm, which sees x as
// {outer, inner} rows. The plan builder constructs them only for graphs that its applicability
// checks accept.
class MiopenRMSNormFwdParams
{
public:
    MiopenRMSNormFwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes& attributes,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap);

    MiopenRMSNormFwdParams(const MiopenRMSNormFwdParams&) = delete;
    MiopenRMSNormFwdParams& operator=(const MiopenRMSNormFwdParams&) = delete;

    MiopenRMSNormFwdParams(MiopenRMSNormFwdParams&&) = default;
    MiopenRMSNormFwdParams& operator=(MiopenRMSNormFwdParams&&) = default;

    const MiopenTensor& x() const;
    const MiopenTensor& y() const;
    const MiopenTensor& scale() const;

    // The descriptor of inv_rms, which carries y's uid when inv_rms is not a device tensor.
    const MiopenTensor& rstd() const;

    // The uid of inv_rms, set only when it is a device tensor.
    const std::optional<int64_t>& invRmsUid() const;

    double epsilonValue(const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                        uint32_t numDeviceBuffers) const;

private:
    MiopenRMSNormFwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes& attributes,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap,
        hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
        int64_t outer,
        int64_t inner);

    MiopenTensor _x;
    MiopenTensor _y;
    MiopenTensor _scale;
    std::optional<int64_t> _invRmsUid;
    MiopenTensor _rstd;
    hipdnn_plugin_sdk::ScalarOperand _epsilon;
};

class MiopenRMSNormFwdPlan : public hipdnn_plugin_sdk::IPlan<HipdnnMiopenHandle>
{
public:
    explicit MiopenRMSNormFwdPlan(MiopenRMSNormFwdParams&& params);

    MiopenRMSNormFwdPlan(const MiopenRMSNormFwdPlan&) = delete;
    MiopenRMSNormFwdPlan& operator=(const MiopenRMSNormFwdPlan&) = delete;

    MiopenRMSNormFwdPlan(MiopenRMSNormFwdPlan&&) = default;
    MiopenRMSNormFwdPlan& operator=(MiopenRMSNormFwdPlan&&) = default;

    size_t getWorkspaceSize(const HipdnnMiopenHandle& handle) const override;

    void execute(const HipdnnMiopenHandle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers,
                 void* workspace = nullptr) const override;

private:
    MiopenRMSNormFwdParams _params;
};

} // namespace miopen_plugin
