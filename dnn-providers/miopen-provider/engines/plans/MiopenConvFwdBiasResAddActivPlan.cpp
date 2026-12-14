// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "MiopenUtils.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivPlan.hpp"

namespace miopen_plugin
{

namespace
{
constexpr size_t SPATIAL_DIM_COUNT_3D = 3U;
} // namespace

MiopenConvFwdBiasResAddActivPlan::MiopenConvFwdBiasResAddActivPlan(
    const conv_fwd_bias_res_add_activ_applicability::ConvFwdBiasResAddActivConfig& config,
    const HipdnnMiopenSettings& executionSettings)
    : _x(MiopenTensor::createWithLayout(
          config.xUid, config.dataType, miopenTensorNDHWC, config.xDims))
    , _w(MiopenTensor::createWithLayout(
          config.wUid, config.dataType, miopenTensorNDHWC, config.wDims))
    , _z(MiopenTensor::createWithLayout(
          config.zUid, config.dataType, miopenTensorNDHWC, config.zDims))
    , _bias(MiopenTensor::createWithLayout(
          config.biasUid, config.dataType, miopenTensorNDHWC, {1, config.outputChannels, 1, 1, 1}))
    , _y(MiopenTensor::createWithLayout(
          config.yUid, config.dataType, miopenTensorNDHWC, config.yDims))
    , _conv(SPATIAL_DIM_COUNT_3D, *config.convAttr, config.groupCount, false)
    , _activ(*config.activAttr)
    , _alpha2(config.alpha2)
    , _executionSettings(executionSettings)
{
}
const MiopenTensor& MiopenConvFwdBiasResAddActivPlan::x() const
{
    return _x;
}

const MiopenTensor& MiopenConvFwdBiasResAddActivPlan::w() const
{
    return _w;
}

const MiopenTensor& MiopenConvFwdBiasResAddActivPlan::z() const
{
    return _z;
}

const MiopenTensor& MiopenConvFwdBiasResAddActivPlan::bias() const
{
    return _bias;
}

const MiopenTensor& MiopenConvFwdBiasResAddActivPlan::y() const
{
    return _y;
}

const MiopenConvDescriptor& MiopenConvFwdBiasResAddActivPlan::conv() const
{
    return _conv;
}

const MiopenActivationDescriptor& MiopenConvFwdBiasResAddActivPlan::activ() const
{
    return _activ;
}

float MiopenConvFwdBiasResAddActivPlan::alpha2() const
{
    return _alpha2;
}
size_t MiopenConvFwdBiasResAddActivPlan::getWorkspaceSize(
    [[maybe_unused]] const HipdnnMiopenHandle& handle) const
{
    return 0;
}

void MiopenConvFwdBiasResAddActivPlan::execute(const HipdnnMiopenHandle& handle,
                                               const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                               uint32_t numDeviceBuffers,
                                               [[maybe_unused]] void* workspace) const
{
    const auto xBuffer
        = hipdnn_plugin_sdk::findDeviceBuffer(_x.uid(), deviceBuffers, numDeviceBuffers);
    const auto wBuffer
        = hipdnn_plugin_sdk::findDeviceBuffer(_w.uid(), deviceBuffers, numDeviceBuffers);
    const auto zBuffer
        = hipdnn_plugin_sdk::findDeviceBuffer(_z.uid(), deviceBuffers, numDeviceBuffers);
    const auto biasBuffer
        = hipdnn_plugin_sdk::findDeviceBuffer(_bias.uid(), deviceBuffers, numDeviceBuffers);
    const auto yBuffer
        = hipdnn_plugin_sdk::findDeviceBuffer(_y.uid(), deviceBuffers, numDeviceBuffers);

    const ScopedTuningPolicy tuningGuard(handle.miopenHandle,
                                         _executionSettings.benchmarkingEnabled());

    const float alpha1 = 1.0f;
    const float alpha2 = _alpha2;

    THROW_ON_MIOPEN_FAILURE(
        miopenConvolutionBiasActivationForward(handle.miopenHandle,
                                               &alpha1,
                                               _x.tensorDescriptor(),
                                               xBuffer.ptr,
                                               _w.tensorDescriptor(),
                                               wBuffer.ptr,
                                               _conv.convDescriptor(),
                                               miopenConvolutionFwdAlgoImplicitGEMM,
                                               nullptr,
                                               0,
                                               &alpha2,
                                               _z.tensorDescriptor(),
                                               zBuffer.ptr,
                                               _bias.tensorDescriptor(),
                                               biasBuffer.ptr,
                                               _activ.activationDescriptor(),
                                               _y.tensorDescriptor(),
                                               yBuffer.ptr));
}

} // namespace miopen_plugin
