// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>

#include "MiopenUtils.hpp"
#include "engines/plans/MiopenRMSNormFwdPlan.hpp"

namespace miopen_plugin
{

namespace
{

int64_t elementCount(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tensor)
{
    int64_t count = 1;
    for(const auto dim : *tensor.dims())
    {
        count *= dim;
    }
    return count;
}

// Scale is 1 on the leading dims and equals x on the normalized trailing dims, so its element
// count is the row length and the rest of x is the row count.
int64_t rowLength(
    const hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes& attributes,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap)
{
    return elementCount(
        miopen_utils::findTensorAttributes(tensorMap, attributes.scale_tensor_uid()));
}

int64_t rowCount(
    const hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes& attributes,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap)
{
    return elementCount(miopen_utils::findTensorAttributes(tensorMap, attributes.x_tensor_uid()))
           / rowLength(attributes, tensorMap);
}

// The uid of inv_rms when it is a device tensor; a virtual inv_rms is not written.
std::optional<int64_t> deviceInvRmsUid(
    const hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes& attributes,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap)
{
    std::optional<int64_t> uid = attributes.inv_rms_tensor_uid();
    if(uid.has_value() && miopen_utils::findTensorAttributes(tensorMap, *uid).virtual_())
    {
        uid.reset();
    }
    return uid;
}

} // namespace

MiopenRMSNormFwdParams::MiopenRMSNormFwdParams(
    const hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes& attributes,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap)
    : MiopenRMSNormFwdParams(
          attributes,
          tensorMap,
          miopen_utils::findTensorAttributes(tensorMap, attributes.x_tensor_uid()).data_type(),
          rowCount(attributes, tensorMap),
          rowLength(attributes, tensorMap))
{
}

MiopenRMSNormFwdParams::MiopenRMSNormFwdParams(
    const hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes& attributes,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap,
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
    int64_t outer,
    int64_t inner)
    : _x(attributes.x_tensor_uid(), dataType, {outer, inner}, {inner, 1})
    , _y(attributes.y_tensor_uid(), dataType, {outer, inner}, {inner, 1})
    , _scale(attributes.scale_tensor_uid(), dataType, {inner}, {1})
    , _invRmsUid(deviceInvRmsUid(attributes, tensorMap))
    , _rstd(_invRmsUid.value_or(attributes.y_tensor_uid()), dataType, {outer}, {1})
    , _epsilon(hipdnn_plugin_sdk::makeScalarOperand(
          tensorMap, attributes.epsilon_tensor_uid(), "Epsilon"))
{
}

const MiopenTensor& MiopenRMSNormFwdParams::x() const
{
    return _x;
}

const MiopenTensor& MiopenRMSNormFwdParams::y() const
{
    return _y;
}

const MiopenTensor& MiopenRMSNormFwdParams::scale() const
{
    return _scale;
}

const MiopenTensor& MiopenRMSNormFwdParams::rstd() const
{
    return _rstd;
}

const std::optional<int64_t>& MiopenRMSNormFwdParams::invRmsUid() const
{
    return _invRmsUid;
}

double MiopenRMSNormFwdParams::epsilonValue(const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                            uint32_t numDeviceBuffers) const
{
    return hipdnn_plugin_sdk::toDouble(
        hipdnn_plugin_sdk::resolveScalarOperand(_epsilon, deviceBuffers, numDeviceBuffers));
}

MiopenRMSNormFwdPlan::MiopenRMSNormFwdPlan(MiopenRMSNormFwdParams&& params)
    : _params(std::move(params))
{
}

size_t
    MiopenRMSNormFwdPlan::getWorkspaceSize([[maybe_unused]] const HipdnnMiopenHandle& handle) const
{
    return 0;
}

void MiopenRMSNormFwdPlan::execute(const HipdnnMiopenHandle& handle,
                                   const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                   uint32_t numDeviceBuffers,
                                   [[maybe_unused]] void* workspace) const
{
    const auto xBuf
        = hipdnn_plugin_sdk::findDeviceBuffer(_params.x().uid(), deviceBuffers, numDeviceBuffers);
    const auto scaleBuf = hipdnn_plugin_sdk::findDeviceBuffer(
        _params.scale().uid(), deviceBuffers, numDeviceBuffers);
    const auto yBuf
        = hipdnn_plugin_sdk::findDeviceBuffer(_params.y().uid(), deviceBuffers, numDeviceBuffers);
    if(xBuf.ptr == nullptr || scaleBuf.ptr == nullptr || yBuf.ptr == nullptr)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "RMSNorm forward: x, scale and y require non-null device buffers");
    }

    // A device inv_rms is written; for an absent or virtual one MIOpen gets a null pointer and
    // skips the statistic.
    void* rstdPtr = nullptr;
    if(_params.invRmsUid().has_value())
    {
        rstdPtr = hipdnn_plugin_sdk::findDeviceBuffer(
                      *_params.invRmsUid(), deviceBuffers, numDeviceBuffers)
                      .ptr;
        if(rstdPtr == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, "RMSNorm forward: inv_rms device buffer is null");
        }
    }

    const double e = _params.epsilonValue(deviceBuffers, numDeviceBuffers);
    if(std::isfinite(e) && std::fabs(e) > static_cast<double>(std::numeric_limits<float>::max()))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM, "RMSNorm forward: epsilon is outside float range");
    }
    const auto eps = static_cast<float>(e);

    THROW_ON_MIOPEN_FAILURE(miopenT5LayerNormForward(handle.miopenHandle,
                                                     MIOPEN_WEIGHT_BIAS_T5,
                                                     _params.x().tensorDescriptor(),
                                                     xBuf.ptr,
                                                     _params.scale().tensorDescriptor(),
                                                     scaleBuf.ptr,
                                                     eps,
                                                     _params.y().tensorDescriptor(),
                                                     yBuf.ptr,
                                                     _params.rstd().tensorDescriptor(),
                                                     rstdPtr));
}

} // namespace miopen_plugin
