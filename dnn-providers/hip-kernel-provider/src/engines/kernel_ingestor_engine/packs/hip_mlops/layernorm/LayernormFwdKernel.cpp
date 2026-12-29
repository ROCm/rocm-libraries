// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "LayernormFwdKernel.hpp"
#include "compilation/KernelCompileOptions.hpp"
#include "engines/kernel_ingestor_engine/packs/hip_mlops/PlanUtils.hpp"

#include "core/Utils.hpp"
#include "engines/kernel_ingestor_engine/packs/hip_mlops/layernorm/LayernormUtilities.hpp"

#include <hipdnn_data_sdk/logging/Logger.hpp>
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>

using namespace hip_kernel_provider::core::utils;

namespace hip_kernel_provider::layernorm
{

LayernormFwdParams::LayernormFwdParams(
    const hipdnn_flatbuffers_sdk::data_objects::LayernormAttributes& attributes,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap)
    : _x(tensorMap.at(attributes.x_tensor_uid()))
    , _y(tensorMap.at(attributes.y_tensor_uid()))
    , _scale(tensorMap.at(attributes.scale_tensor_uid()))
    , _mean(attributes.mean_tensor_uid().has_value()
                ? tensorMap.at(attributes.mean_tensor_uid().value())
                : nullptr)
{
}

const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* LayernormFwdParams::x() const
{
    return _x;
}

const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* LayernormFwdParams::y() const
{
    return _y;
}

const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* LayernormFwdParams::scale() const
{
    return _scale;
}

const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* LayernormFwdParams::mean() const
{
    return _mean;
}

std::vector<KernelLaunchShape> layernormFwdLaunchShapes(int64_t outerSize,
                                                        int64_t innerSize,
                                                        int64_t stride,
                                                        int64_t localSize)
{
    const auto block = rowBlockShape(innerSize, stride, localSize);
    return {{"LayernormFwd", outerSize * stride / block.y, block.x * block.y}};
}

namespace
{

ProblemDescription fwdProblem(const LayernormFwdParams& params)
{
    const auto statAttr
        = params.mean() == nullptr ? std::nullopt : std::make_optional(params.mean());
    return {params.x(), params.scale(), statAttr, Direction::FORWARD};
}

} // namespace

LayernormFwdConfig defaultLayernormFwdConfig(const LayernormFwdParams& params)
{
    const auto problem = fwdProblem(params);
    return {defaultFwdLocalSize(problem.innerSize(), problem.stride(), problem.elementBytes())};
}

std::vector<KernelLaunchShape> layernormFwdLaunchShapes(const LayernormFwdParams& params,
                                                        const LayernormFwdConfig& config)
{
    const auto problem = fwdProblem(params);
    return layernormFwdLaunchShapes(
        problem.outerSize(), problem.innerSize(), problem.stride(), config.localSize);
}

LayernormKernelBuild buildLayernormFwdKernel(const LayernormFwdParams& params,
                                             const std::string& gcnArchName,
                                             const LayernormFwdConfig& config)
{
    // Extract dimensions from x tensor
    const auto* xDims = params.x()->dims();
    // Ensure that the input tensor is either 4D or 5D
    if(xDims->size() != 4 && xDims->size() != 5)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       "Unsupported tensor dimension: "
                                                           + std::to_string(xDims->size()));
    }

    const auto problem = fwdProblem(params);
    const int64_t outerSize = problem.outerSize();
    const int64_t innerSize = problem.innerSize();
    const int64_t stride = problem.stride();

    const auto shapes = layernormFwdLaunchShapes(outerSize, innerSize, stride, config.localSize);
    for(const auto& shape : shapes)
    {
        checkLaunchFitsThreadLimit(shape);
    }

    const auto block = rowBlockShape(innerSize, stride, config.localSize);
    const int64_t xgridsize = shapes[0].blocks;

    // Determine input/output data type configuration
    const auto inputDataType = params.x()->data_type();
    const auto outputDataType = params.y()->data_type();
    const auto scaleBiasDataType = params.scale()->data_type();
    const auto meanInvVarianceDataType
        = (params.mean() == nullptr) ? inputDataType : params.mean()->data_type();
    const std::string inputTypeString = getKernelParamTypeString(inputDataType);
    const std::string outputTypeString = getKernelParamTypeString(outputDataType);
    const std::string scaleBiasTypeString = getKernelParamTypeString(scaleBiasDataType);
    const std::string meanInvVarianceTypeString = getKernelParamTypeString(meanInvVarianceDataType);

    // Prepare compilation options
    KernelCompileOptions options(params.x(), gcnArchName);
    options.add("HIP_PLUGIN_LAYERNORM_OUTER_SIZE", outerSize);
    options.add("HIP_PLUGIN_LAYERNORM_INNER_SIZE", innerSize);
    options.add("HIP_PLUGIN_LAYERNORM_STRIDE", stride);
    options.add("HIP_PLUGIN_LAYERNORM_LOCAL_SIZE", block.x);
    options.add("HIP_PLUGIN_LAYERNORM_BLOCK_Y", block.y);
    options.add("HIP_PLUGIN_LAYERNORM_VEC_SIZE",
                rowVectorSize(innerSize, stride, problem.elementBytes()));
    options.add("HIP_PLUGIN_LAYERNORM_INPUT_TYPE", inputTypeString);
    options.add("HIP_PLUGIN_LAYERNORM_OUTPUT_TYPE", outputTypeString);
    options.add("HIP_PLUGIN_LAYERNORM_SCALE_BIAS_TYPE", scaleBiasTypeString);
    options.add("HIP_PLUGIN_LAYERNORM_MEAN_INV_VARIANCE_TYPE", meanInvVarianceTypeString);

    return {std::move(options),
            {{"LayernormFwd",
              static_cast<unsigned int>(block.x),
              static_cast<unsigned int>(xgridsize),
              static_cast<unsigned int>(block.y)}}};
}

} // namespace hip_kernel_provider::layernorm
