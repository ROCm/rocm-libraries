// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>

#include "MiopenUtils.hpp"
#include "engines/plans/MiopenLayernormFwdPlan.hpp"

namespace miopen_plugin
{

namespace
{
using hipdnn_flatbuffers_sdk::data_objects::TensorAttributes;

bool isStored(const flatbuffers::Optional<int64_t>& uid,
              const std::unordered_map<int64_t, const TensorAttributes*>& tensorMap)
{
    return uid.has_value() && !tensorMap.at(*uid)->virtual_();
}
} // namespace

LayernormFwdParams::Layout LayernormFwdParams::layoutOf(
    const hipdnn_flatbuffers_sdk::data_objects::LayernormAttributes& attributes,
    const std::unordered_map<int64_t, const TensorAttributes*>& tensorMap)
{
    const auto& x = *tensorMap.at(attributes.x_tensor_uid());
    const auto& dims = *x.dims();
    const auto leading
        = dims.size() - static_cast<flatbuffers::uoffset_t>(attributes.normalized_dim_count());
    int64_t outer = 1;
    int64_t inner = 1;
    for(flatbuffers::uoffset_t i = 0; i < dims.size(); ++i)
    {
        (i < leading ? outer : inner) *= dims[i];
    }
    return {x.data_type(), outer, inner};
}

LayernormFwdParams::LayernormFwdParams(
    const hipdnn_flatbuffers_sdk::data_objects::LayernormAttributes& attributes,
    const std::unordered_map<int64_t, const TensorAttributes*>& tensorMap)
    : LayernormFwdParams(attributes, tensorMap, layoutOf(attributes, tensorMap))
{
}

LayernormFwdParams::LayernormFwdParams(
    const hipdnn_flatbuffers_sdk::data_objects::LayernormAttributes& attributes,
    const std::unordered_map<int64_t, const TensorAttributes*>& tensorMap,
    const Layout& layout)
    : _x(attributes.x_tensor_uid(),
         layout.dataType,
         std::vector<int64_t>{layout.outer, layout.inner},
         std::vector<int64_t>{layout.inner, 1})
    , _y(attributes.y_tensor_uid(),
         layout.dataType,
         std::vector<int64_t>{layout.outer, layout.inner},
         std::vector<int64_t>{layout.inner, 1})
    , _scale(attributes.scale_tensor_uid(),
             layout.dataType,
             std::vector<int64_t>{layout.inner},
             std::vector<int64_t>{1})
    , _bias(attributes.bias_tensor_uid(),
            layout.dataType,
            std::vector<int64_t>{layout.inner},
            std::vector<int64_t>{1})
    // Absent statistics keep a valid descriptor; their UID is never read.
    , _mean(attributes.mean_tensor_uid().value_or(attributes.y_tensor_uid()),
            layout.dataType,
            std::vector<int64_t>{layout.outer},
            std::vector<int64_t>{1})
    , _invVariance(attributes.inv_variance_tensor_uid().value_or(attributes.y_tensor_uid()),
                   layout.dataType,
                   std::vector<int64_t>{layout.outer},
                   std::vector<int64_t>{1})
    , _epsilon(hipdnn_plugin_sdk::makeScalarOperand(
          tensorMap, attributes.epsilon_tensor_uid(), "Epsilon"))
{
    if(isStored(attributes.mean_tensor_uid(), tensorMap))
    {
        _meanUid = attributes.mean_tensor_uid();
    }
    if(isStored(attributes.inv_variance_tensor_uid(), tensorMap))
    {
        _invVarianceUid = attributes.inv_variance_tensor_uid();
    }
}

const MiopenTensor& LayernormFwdParams::x() const
{
    return _x;
}

const MiopenTensor& LayernormFwdParams::y() const
{
    return _y;
}

const MiopenTensor& LayernormFwdParams::scale() const
{
    return _scale;
}

const MiopenTensor& LayernormFwdParams::bias() const
{
    return _bias;
}

const MiopenTensor& LayernormFwdParams::mean() const
{
    return _mean;
}

const MiopenTensor& LayernormFwdParams::invVariance() const
{
    return _invVariance;
}

const std::optional<int64_t>& LayernormFwdParams::meanUid() const
{
    return _meanUid;
}

const std::optional<int64_t>& LayernormFwdParams::invVarianceUid() const
{
    return _invVarianceUid;
}

const hipdnn_plugin_sdk::ScalarOperand& LayernormFwdParams::epsilon() const
{
    return _epsilon;
}

MiopenLayernormFwdPlan::MiopenLayernormFwdPlan(LayernormFwdParams&& params,
                                               const HipdnnMiopenSettings& executionSettings)
    : _params(std::move(params))
    , _executionSettings(executionSettings)
{
}

size_t MiopenLayernormFwdPlan::getWorkspaceSize(
    [[maybe_unused]] const HipdnnMiopenHandle& handle) const
{
    return 0;
}

void MiopenLayernormFwdPlan::execute(const HipdnnMiopenHandle& handle,
                                     const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                     uint32_t numDeviceBuffers,
                                     [[maybe_unused]] void* workspace) const
{
    const auto bindRequired = [&](int64_t uid) {
        auto* const ptr
            = hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr;
        if(ptr == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                                           "Null device buffer for tensor UID "
                                                               + std::to_string(uid));
        }
        return ptr;
    };
    const auto* const x = bindRequired(_params.x().uid());
    const auto* const scale = bindRequired(_params.scale().uid());
    const auto* const bias = bindRequired(_params.bias().uid());
    auto* const y = bindRequired(_params.y().uid());
    const auto& meanUid = _params.meanUid();
    const auto& invVarianceUid = _params.invVarianceUid();
    auto* const meanPtr = meanUid ? bindRequired(*meanUid) : nullptr;
    auto* const rstdPtr = invVarianceUid ? bindRequired(*invVarianceUid) : nullptr;

    const double e = hipdnn_plugin_sdk::toDouble(hipdnn_plugin_sdk::resolveScalarOperand(
        _params.epsilon(), deviceBuffers, numDeviceBuffers));
    if(std::isfinite(e) && std::fabs(e) > static_cast<double>(std::numeric_limits<float>::max()))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM, "LayerNorm forward: epsilon is outside float range");
    }
    const auto eps = static_cast<float>(e);

    const ScopedTuningPolicy tuningGuard(handle.miopenHandle,
                                         _executionSettings.benchmarkingEnabled());

    // The normalized suffix is flattened into axis 1, and the statistics have one value per row.
    THROW_ON_MIOPEN_FAILURE(miopenLayerNormForward(handle.miopenHandle,
                                                   MIOPEN_WEIGHT_BIAS,
                                                   _params.x().tensorDescriptor(),
                                                   x,
                                                   _params.scale().tensorDescriptor(),
                                                   scale,
                                                   _params.bias().tensorDescriptor(),
                                                   bias,
                                                   eps,
                                                   1,
                                                   _params.y().tensorDescriptor(),
                                                   y,
                                                   _params.mean().tensorDescriptor(),
                                                   meanPtr,
                                                   _params.invVariance().tensorDescriptor(),
                                                   rstdPtr));
}

} // namespace miopen_plugin
