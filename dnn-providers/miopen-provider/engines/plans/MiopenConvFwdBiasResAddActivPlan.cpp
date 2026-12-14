// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <vector>

#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "MiopenUtils.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivPlan.hpp"

namespace miopen_plugin
{

namespace
{
constexpr size_t NHWC_RANK = 4U;

miopenTensorLayout_t channelsLastLayout(size_t rank)
{
    return (rank == NHWC_RANK) ? miopenTensorNHWC : miopenTensorNDHWC;
}

std::vector<int64_t> normalizedBiasDims(size_t rank, int64_t outputChannels)
{
    if(rank == NHWC_RANK)
    {
        return {1, outputChannels, 1, 1};
    }
    return {1, outputChannels, 1, 1, 1};
}
} // namespace

MiopenConvFwdBiasResAddActivPlan::MiopenConvFwdBiasResAddActivPlan(
    const conv_fwd_bias_res_add_activ_applicability::ConvFwdBiasResAddActivConfig& config,
    const HipdnnMiopenSettings& executionSettings)
    : _x(MiopenTensor::createWithLayout(
          config.xUid, config.dataType, channelsLastLayout(config.xDims.size()), config.xDims))
    , _w(MiopenTensor::createWithLayout(
          config.wUid, config.dataType, channelsLastLayout(config.wDims.size()), config.wDims))
    , _z(MiopenTensor::createWithLayout(
          config.zUid, config.dataType, channelsLastLayout(config.zDims.size()), config.zDims))
    , _bias(MiopenTensor::createWithLayout(
          config.biasUid,
          config.dataType,
          channelsLastLayout(config.xDims.size()),
          normalizedBiasDims(config.xDims.size(), config.outputChannels)))
    , _y(MiopenTensor::createWithLayout(
          config.yUid, config.dataType, channelsLastLayout(config.yDims.size()), config.yDims))
    , _conv(config.xDims.size() - 2U, *config.convAttr, config.groupCount, false)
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
