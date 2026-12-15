// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/ShallowGpuTensor.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace hipdnn_gpu_ref
{

namespace detail
{

inline bool hasValidRMSNormDimsAndStrides(const std::vector<int64_t>* dims,
                                          const std::vector<int64_t>* strides)
{
    if(dims == nullptr || strides == nullptr || dims->empty() || dims->size() != strides->size())
    {
        return false;
    }
    return std::all_of(dims->begin(), dims->end(), [](int64_t d) { return d > 0; });
}

inline size_t computeRMSNormReductionStart(const std::vector<int64_t>& inputDims,
                                           const std::vector<int64_t>& scaleDims)
{
    const size_t rank = inputDims.size();
    const auto [scaleMismatch, _]
        = std::mismatch(scaleDims.rbegin(), scaleDims.rend(), inputDims.rbegin(), inputDims.rend());
    const auto matchCount = static_cast<size_t>(std::distance(scaleDims.rbegin(), scaleMismatch));
    return (matchCount >= rank) ? 1 : rank - matchCount;
}

inline bool isValidRMSNormAffineAndInvRmsDims(const std::vector<int64_t>& inputDims,
                                              const std::vector<int64_t>& scaleDims,
                                              const std::vector<int64_t>* invRmsDims)
{
    const size_t rank = inputDims.size();
    if(rank < 2 || scaleDims.size() != rank)
    {
        return false;
    }
    const size_t reductionStart = computeRMSNormReductionStart(inputDims, scaleDims);
    if(reductionStart >= rank)
    {
        return false;
    }
    if(!std::all_of(scaleDims.begin(),
                    scaleDims.begin() + static_cast<std::ptrdiff_t>(reductionStart),
                    [](int64_t d) { return d == 1; }))
    {
        return false;
    }
    if(invRmsDims != nullptr)
    {
        if(invRmsDims->size() != rank)
        {
            return false;
        }
        std::vector<int64_t> expectedInvRmsDims = inputDims;
        std::fill(expectedInvRmsDims.begin() + static_cast<std::ptrdiff_t>(reductionStart),
                  expectedInvRmsDims.end(),
                  1);
        if(*invRmsDims != expectedInvRmsDims)
        {
            return false;
        }
    }
    return true;
}

// The kernel defines from graph data types. The kernels read and write the inverse RMS as
// INV_RMS_TYPE, which defaults to the compute type, so the define is only added when the two
// differ (the same-type kernels stay the ones the typed path compiles).
inline std::vector<std::string>
    buildRMSNormFwdDefines(hipdnn_flatbuffers_sdk::data_objects::DataType inputType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType scaleType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType invRmsType,
                           unsigned int localSize,
                           bool hasBias)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("INPUT_TYPE", inputType));
    defines.emplace_back(typeDefine("SCALE_TYPE", scaleType));
    defines.emplace_back(typeDefine("OUTPUT_TYPE", outputType));
    defines.emplace_back(typeDefine("COMPUTE_TYPE", computeType));
    if(invRmsType != computeType)
    {
        defines.emplace_back(typeDefine("INV_RMS_TYPE", invRmsType));
    }
    defines.emplace_back(std::string("-DLOCAL_SIZE=") + std::to_string(localSize));
    defines.emplace_back(std::string("-DHAS_BIAS=") + std::to_string(hasBias ? 1 : 0));
    return defines;
}

inline std::vector<std::string>
    buildRMSNormBwdDefines(hipdnn_flatbuffers_sdk::data_objects::DataType gradOutputType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType inputType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType scaleType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType gradInputType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType invRmsType,
                           unsigned int localSize)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("GRAD_OUTPUT_TYPE", gradOutputType));
    defines.emplace_back(typeDefine("INPUT_TYPE", inputType));
    defines.emplace_back(typeDefine("SCALE_TYPE", scaleType));
    defines.emplace_back(typeDefine("GRAD_INPUT_TYPE", gradInputType));
    defines.emplace_back(typeDefine("COMPUTE_TYPE", computeType));
    if(invRmsType != computeType)
    {
        defines.emplace_back(typeDefine("INV_RMS_TYPE", invRmsType));
    }
    defines.emplace_back(std::string("-DLOCAL_SIZE=") + std::to_string(localSize));
    return defines;
}

// The typed path's inverse RMS has the compute type, so no INV_RMS_TYPE define is emitted.
template <typename InputDataType,
          typename ScaleDataType,
          typename OutputDataType,
          typename ComputeDataType,
          unsigned int localSize>
inline std::vector<std::string> buildRMSNormFwdDefines(bool hasBias)
{
    return buildRMSNormFwdDefines(nativeTypeToDataType<InputDataType>(),
                                  nativeTypeToDataType<ScaleDataType>(),
                                  nativeTypeToDataType<OutputDataType>(),
                                  nativeTypeToDataType<ComputeDataType>(),
                                  nativeTypeToDataType<ComputeDataType>(),
                                  localSize,
                                  hasBias);
}

template <typename GradOutputDataType,
          typename InputDataType,
          typename ScaleDataType,
          typename GradInputDataType,
          typename ComputeDataType,
          unsigned int localSize>
inline std::vector<std::string> buildRMSNormBwdDefines()
{
    return buildRMSNormBwdDefines(nativeTypeToDataType<GradOutputDataType>(),
                                  nativeTypeToDataType<InputDataType>(),
                                  nativeTypeToDataType<ScaleDataType>(),
                                  nativeTypeToDataType<GradInputDataType>(),
                                  nativeTypeToDataType<ComputeDataType>(),
                                  nativeTypeToDataType<ComputeDataType>(),
                                  localSize);
}

} // namespace detail

class GpuFpReferenceRMSNorm
{
private:
    struct TensorProps
    {
        std::string name;
        const std::vector<int64_t>* dims;
        const std::vector<int64_t>* strides;

        TensorProps(std::string n, const std::vector<int64_t>* d, const std::vector<int64_t>* s)
            : name(std::move(n))
            , dims(d)
            , strides(s)
        {
        }
    };

    // The kernels take one type for a group of tensors (scale/bias/gradients) and the compute
    // type for the inverse RMS, so a launch whose operands disagree would read them wrongly.
    template <typename T>
    static void requireType(const char* name,
                            const T* operand,
                            const hipdnn_flatbuffers_sdk::data_objects::DataType type)
    {
        if(operand != nullptr && operand->type != type)
        {
            throw std::invalid_argument(
                std::string("RMSNorm requires ") + name + " to have the data type "
                + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(type) + ".");
        }
    }

public:
    static constexpr unsigned int BLOCK_SIZE = 256;

    // --- Forward RMSNorm ---

    template <class InputDataType,
              class ScaleDataType = InputDataType,
              class OutputDataType = InputDataType,
              class ComputeDataType = double>
    static void fprop(hipdnn_data_sdk::utilities::TensorBase<InputDataType>& input,
                      hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>& scale,
                      hipdnn_data_sdk::utilities::TensorBase<OutputDataType>& output,
                      double epsilon = 1e-5,
                      hipdnn_data_sdk::utilities::TensorBase<ComputeDataType>* invRms = nullptr,
                      hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>* bias = nullptr)
    {
        validateFwdInput(input, scale, output, invRms, bias);

        const auto defines = detail::buildRMSNormFwdDefines<InputDataType,
                                                            ScaleDataType,
                                                            OutputDataType,
                                                            ComputeDataType,
                                                            BLOCK_SIZE>(bias != nullptr);

        static const std::vector<int64_t> s_emptyStrides;
        launchFprop(input.memory().deviceData(),
                    input.dims(),
                    input.strides(),
                    scale.memory().deviceData(),
                    scale.dims(),
                    scale.strides(),
                    output.memory().deviceData(),
                    output.strides(),
                    defines,
                    invRms != nullptr ? invRms->memory().deviceData() : nullptr,
                    invRms != nullptr ? invRms->strides() : s_emptyStrides,
                    bias != nullptr ? bias->memory().deviceData() : nullptr,
                    bias != nullptr ? bias->strides() : s_emptyStrides,
                    epsilon);

        output.memory().markDeviceModified();

        if(invRms != nullptr)
        {
            invRms->memory().markDeviceModified();
        }
    }

    // --- Backward RMSNorm ---

    template <class GradOutputDataType,
              class InputDataType = GradOutputDataType,
              class ScaleDataType = GradOutputDataType,
              class GradInputDataType = GradOutputDataType,
              class ComputeDataType = double>
    static void bprop(hipdnn_data_sdk::utilities::TensorBase<GradOutputDataType>& gradOutput,
                      hipdnn_data_sdk::utilities::TensorBase<InputDataType>& input,
                      hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>& scale,
                      hipdnn_data_sdk::utilities::TensorBase<ComputeDataType>& invRms,
                      hipdnn_data_sdk::utilities::TensorBase<GradInputDataType>& gradInput,
                      hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>& gradScale,
                      hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>* gradBias = nullptr)
    {
        validateBwdInput(gradOutput, input, scale, invRms, gradInput, gradScale, gradBias);

        const auto defines = detail::buildRMSNormBwdDefines<GradOutputDataType,
                                                            InputDataType,
                                                            ScaleDataType,
                                                            GradInputDataType,
                                                            ComputeDataType,
                                                            BLOCK_SIZE>();

        // Launch backward data kernel
        launchDgrad(gradOutput.memory().deviceData(),
                    gradOutput.strides(),
                    input.memory().deviceData(),
                    input.dims(),
                    input.strides(),
                    scale.memory().deviceData(),
                    scale.dims(),
                    scale.strides(),
                    invRms.memory().deviceData(),
                    invRms.strides(),
                    gradInput.memory().deviceData(),
                    gradInput.strides(),
                    defines);

        gradInput.memory().markDeviceModified();

        // Launch backward weight/bias kernel
        static const std::vector<int64_t> s_emptyStrides;
        launchWgrad(gradOutput.memory().deviceData(),
                    gradOutput.strides(),
                    input.memory().deviceData(),
                    input.dims(),
                    input.strides(),
                    scale.dims(),
                    invRms.memory().deviceData(),
                    invRms.strides(),
                    gradScale.memory().deviceData(),
                    gradScale.strides(),
                    defines,
                    gradBias != nullptr ? gradBias->memory().deviceData() : nullptr,
                    gradBias != nullptr ? gradBias->strides() : s_emptyStrides);

        gradScale.memory().markDeviceModified();
        if(gradBias != nullptr)
        {
            gradBias->memory().markDeviceModified();
        }
    }

    /// One tensor of a launch with run-time data types: its data type, device pointer and layout.
    struct Operand
    {
        hipdnn_flatbuffers_sdk::data_objects::DataType type;
        void* data;
        const std::vector<int64_t>* dims;
        const std::vector<int64_t>* strides;
    };

    /// RMSNorm forward propagation with the data types read at run time. The kernel is compiled
    /// by HipRTC for this type combination the first time it is launched and cached after that;
    /// a compile failure throws. The kernel shares one type for scale and bias; the inverse RMS
    /// may have its own type, converted from the compute type when written.
    static void fprop(const Operand& input,
                      const Operand& scale,
                      const Operand& output,
                      const Operand* invRms,
                      const Operand* bias,
                      const hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                      const double epsilon)
    {
        requireType("bias", bias, scale.type);

        std::vector<TensorProps> ioTensorProps;
        ioTensorProps.emplace_back("input", input.dims, input.strides);
        ioTensorProps.emplace_back("output", output.dims, output.strides);
        std::vector<TensorProps> affineTensorProps;
        affineTensorProps.emplace_back("scale", scale.dims, scale.strides);
        if(bias != nullptr)
        {
            affineTensorProps.emplace_back("bias", bias->dims, bias->strides);
        }
        const TensorProps invRmsProp("invRms",
                                     invRms != nullptr ? invRms->dims : nullptr,
                                     invRms != nullptr ? invRms->strides : nullptr);
        validateConsistentDimensions(ioTensorProps, affineTensorProps, invRmsProp);

        const auto defines
            = detail::buildRMSNormFwdDefines(input.type,
                                             scale.type,
                                             output.type,
                                             computeType,
                                             invRms != nullptr ? invRms->type : computeType,
                                             BLOCK_SIZE,
                                             bias != nullptr);

        static const std::vector<int64_t> s_emptyStrides;
        launchFprop(input.data,
                    *input.dims,
                    *input.strides,
                    scale.data,
                    *scale.dims,
                    *scale.strides,
                    output.data,
                    *output.strides,
                    defines,
                    invRms != nullptr ? invRms->data : nullptr,
                    invRms != nullptr ? *invRms->strides : s_emptyStrides,
                    bias != nullptr ? bias->data : nullptr,
                    bias != nullptr ? *bias->strides : s_emptyStrides,
                    epsilon);
    }

    /// RMSNorm backward propagation with the data types read at run time; see fprop above.
    /// gradScale and gradBias share the scale's type; invRms is read and converted to the compute
    /// type.
    static void bprop(const Operand& gradOutput,
                      const Operand& input,
                      const Operand& scale,
                      const Operand& invRms,
                      const Operand& gradInput,
                      const Operand& gradScale,
                      const Operand* gradBias,
                      const hipdnn_flatbuffers_sdk::data_objects::DataType computeType)
    {
        requireType("gradScale", &gradScale, scale.type);
        requireType("gradBias", gradBias, scale.type);

        std::vector<TensorProps> ioTensorProps;
        ioTensorProps.emplace_back("input", input.dims, input.strides);
        ioTensorProps.emplace_back("gradOutput", gradOutput.dims, gradOutput.strides);
        ioTensorProps.emplace_back("gradInput", gradInput.dims, gradInput.strides);
        std::vector<TensorProps> affineTensorProps;
        affineTensorProps.emplace_back("scale", scale.dims, scale.strides);
        affineTensorProps.emplace_back("gradScale", gradScale.dims, gradScale.strides);
        if(gradBias != nullptr)
        {
            affineTensorProps.emplace_back("gradBias", gradBias->dims, gradBias->strides);
        }
        const TensorProps invRmsProp("invRms", invRms.dims, invRms.strides);
        validateConsistentDimensions(ioTensorProps, affineTensorProps, invRmsProp);

        const auto defines = detail::buildRMSNormBwdDefines(gradOutput.type,
                                                            input.type,
                                                            scale.type,
                                                            gradInput.type,
                                                            computeType,
                                                            invRms.type,
                                                            BLOCK_SIZE);

        // Launch backward data kernel
        launchDgrad(gradOutput.data,
                    *gradOutput.strides,
                    input.data,
                    *input.dims,
                    *input.strides,
                    scale.data,
                    *scale.dims,
                    *scale.strides,
                    invRms.data,
                    *invRms.strides,
                    gradInput.data,
                    *gradInput.strides,
                    defines);

        // Launch backward weight/bias kernel
        static const std::vector<int64_t> s_emptyStrides;
        launchWgrad(gradOutput.data,
                    *gradOutput.strides,
                    input.data,
                    *input.dims,
                    *input.strides,
                    *scale.dims,
                    invRms.data,
                    *invRms.strides,
                    gradScale.data,
                    *gradScale.strides,
                    defines,
                    gradBias != nullptr ? gradBias->data : nullptr,
                    gradBias != nullptr ? *gradBias->strides : s_emptyStrides);
    }

private:
    // --- Validators ---

    template <class T>
    static constexpr bool IS_SUPPORTED_DATA_TYPE
        = std::is_same_v<T, double> || std::is_same_v<T, float>
          || std::is_same_v<T, hipdnn_data_sdk::types::half>
          || std::is_same_v<T, hipdnn_data_sdk::types::bfloat16>;

    static void validateConsistentDimensions(const std::vector<TensorProps>& ioTensorProps,
                                             const std::vector<TensorProps>& affineTensorProps,
                                             const TensorProps& invRmsProp)
    {
        const TensorProps& inputProp = ioTensorProps.front();
        if(!detail::hasValidRMSNormDimsAndStrides(inputProp.dims, inputProp.strides))
        {
            throw std::invalid_argument(
                "RMSNorm requires input tensor to have positive dimensions and matching strides.");
        }

        const auto& inputDims = *inputProp.dims;
        const auto nDims = inputDims.size();

        if(nDims < 2)
        {
            throw std::invalid_argument("RMSNorm requires input tensor rank to be at least 2.");
        }

        for(size_t i = 1; i < ioTensorProps.size(); ++i)
        {
            const auto& [name, dims, strides] = ioTensorProps[i];
            if(dims == nullptr)
            {
                continue;
            }
            if(!detail::hasValidRMSNormDimsAndStrides(dims, strides))
            {
                throw std::invalid_argument("RMSNorm requires " + name
                                            + " tensor to have positive dimensions and valid "
                                              "strides.");
            }
            if(dims->size() != nDims)
            {
                throw std::invalid_argument("RMSNorm requires " + name
                                            + " tensor rank to be equal to the input tensor rank.");
            }
            if(*dims != inputDims)
            {
                throw std::invalid_argument("RMSNorm requires " + name
                                            + " and input tensors to have the same shape.");
            }
        }

        const TensorProps* refAffineTensorProp = nullptr;
        for(const auto& prop : affineTensorProps)
        {
            if(prop.dims != nullptr)
            {
                if(!detail::hasValidRMSNormDimsAndStrides(prop.dims, prop.strides))
                {
                    throw std::invalid_argument("RMSNorm requires " + prop.name
                                                + " tensor to have positive dimensions and valid "
                                                  "strides.");
                }
                if(prop.dims->size() != nDims)
                {
                    throw std::invalid_argument(
                        "RMSNorm requires " + prop.name
                        + " tensor rank to be equal to the input tensor rank.");
                }
                if(refAffineTensorProp == nullptr)
                {
                    refAffineTensorProp = &prop;
                }
            }
        }

        if(refAffineTensorProp != nullptr)
        {
            for(const auto& [name, dims, strides] : affineTensorProps)
            {
                if(dims == nullptr || dims == refAffineTensorProp->dims)
                {
                    continue;
                }
                if(*dims != *refAffineTensorProp->dims)
                {
                    throw std::invalid_argument("RMSNorm requires " + name + " and "
                                                + refAffineTensorProp->name
                                                + " tensors to have the same shape.");
                }
            }

            const auto& affineDims = *refAffineTensorProp->dims;
            const auto normalizeDim = detail::computeRMSNormReductionStart(inputDims, affineDims);
            if(normalizeDim >= nDims)
            {
                throw std::invalid_argument(
                    "RMSNorm requires scale to have at least one trailing dim matching input.");
            }
            if(!std::all_of(affineDims.begin(),
                            affineDims.begin()
                                + static_cast<std::vector<int64_t>::difference_type>(normalizeDim),
                            [](int64_t d) { return d == 1; }))
            {
                throw std::invalid_argument("RMSNorm requires affine tensor dimensions to have 1s "
                                            "in the leading dimensions.");
            }

            if(invRmsProp.dims != nullptr)
            {
                if(!detail::hasValidRMSNormDimsAndStrides(invRmsProp.dims, invRmsProp.strides))
                {
                    throw std::invalid_argument(
                        "RMSNorm requires invRms tensor to have positive dimensions and valid "
                        "strides.");
                }
                if(invRmsProp.dims->size() != nDims)
                {
                    throw std::invalid_argument("RMSNorm requires invRms tensor rank to be equal "
                                                "to the input tensor rank.");
                }
                std::vector<int64_t> expectedInvRmsDims = inputDims;
                std::fill(expectedInvRmsDims.begin()
                              + static_cast<std::vector<int64_t>::difference_type>(normalizeDim),
                          expectedInvRmsDims.end(),
                          1);
                if(*invRmsProp.dims != expectedInvRmsDims)
                {
                    throw std::invalid_argument("RMSNorm requires invRms tensor dimensions to be "
                                                "derived from the input and "
                                                "affine tensor dimensions.");
                }
            }
        }
    }

    template <class InputDataType,
              class ScaleDataType = InputDataType,
              class OutputDataType = InputDataType,
              class ComputeDataType = double>
    static void
        validateFwdInput(const hipdnn_data_sdk::utilities::TensorBase<InputDataType>& input,
                         const hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>& scale,
                         const hipdnn_data_sdk::utilities::TensorBase<OutputDataType>& output,
                         const hipdnn_data_sdk::utilities::TensorBase<ComputeDataType>* invRms,
                         const hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>* bias)
    {
        const auto& inputDims = input.dims();
        const auto& scaleDims = scale.dims();
        const auto& outputDims = output.dims();
        const auto* invRmsDims = invRms != nullptr ? &invRms->dims() : nullptr;
        const auto* biasDims = bias != nullptr ? &bias->dims() : nullptr;

        std::vector<TensorProps> ioTensorProps;
        ioTensorProps.emplace_back("input", &inputDims, &input.strides());
        ioTensorProps.emplace_back("output", &outputDims, &output.strides());

        std::vector<TensorProps> affineTensorProps;
        affineTensorProps.emplace_back("scale", &scaleDims, &scale.strides());
        if(biasDims != nullptr)
        {
            affineTensorProps.emplace_back("bias", biasDims, &bias->strides());
        }

        const TensorProps invRmsProp(
            "invRms", invRmsDims, invRms != nullptr ? &invRms->strides() : nullptr);
        validateConsistentDimensions(ioTensorProps, affineTensorProps, invRmsProp);

        // Validate data types
        static_assert(
            IS_SUPPORTED_DATA_TYPE<InputDataType>,
            "RMSNorm forward supports only double, float, half, and bfloat16 input data types.");
        static_assert(
            IS_SUPPORTED_DATA_TYPE<OutputDataType>,
            "RMSNorm forward supports only double, float, half, and bfloat16 output data types.");
        static_assert(
            IS_SUPPORTED_DATA_TYPE<ScaleDataType>,
            "RMSNorm forward supports only double, float, half, and bfloat16 scale data types.");
        static_assert(
            IS_SUPPORTED_DATA_TYPE<ComputeDataType>,
            "RMSNorm forward supports only double, float, half, and bfloat16 compute data types.");
    }

    template <class GradOutputDataType,
              class InputDataType = GradOutputDataType,
              class ScaleDataType = GradOutputDataType,
              class GradInputDataType = GradOutputDataType,
              class ComputeDataType = double>
    static void validateBwdInput(
        const hipdnn_data_sdk::utilities::TensorBase<GradOutputDataType>& gradOutput,
        const hipdnn_data_sdk::utilities::TensorBase<InputDataType>& input,
        const hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>& scale,
        const hipdnn_data_sdk::utilities::TensorBase<ComputeDataType>& invRms,
        const hipdnn_data_sdk::utilities::TensorBase<GradInputDataType>& gradInput,
        const hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>& gradScale,
        const hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>* gradBias)
    {
        const auto& inputDims = input.dims();
        const auto& scaleDims = scale.dims();
        const auto& invRmsDims = invRms.dims();
        const auto& gradOutputDims = gradOutput.dims();
        const auto& gradInputDims = gradInput.dims();
        const auto& gradScaleDims = gradScale.dims();
        const auto* gradBiasDims = gradBias != nullptr ? &gradBias->dims() : nullptr;

        std::vector<TensorProps> ioTensorProps;
        ioTensorProps.emplace_back("input", &inputDims, &input.strides());
        ioTensorProps.emplace_back("gradOutput", &gradOutputDims, &gradOutput.strides());
        ioTensorProps.emplace_back("gradInput", &gradInputDims, &gradInput.strides());

        std::vector<TensorProps> affineTensorProps;
        affineTensorProps.emplace_back("scale", &scaleDims, &scale.strides());
        affineTensorProps.emplace_back("gradScale", &gradScaleDims, &gradScale.strides());
        if(gradBiasDims != nullptr)
        {
            affineTensorProps.emplace_back("gradBias", gradBiasDims, &gradBias->strides());
        }

        const TensorProps invRmsProp("invRms", &invRmsDims, &invRms.strides());
        validateConsistentDimensions(ioTensorProps, affineTensorProps, invRmsProp);

        // Validate data types
        static_assert(IS_SUPPORTED_DATA_TYPE<GradOutputDataType>,
                      "RMSNorm backward supports only double, float, half, and bfloat16 gradOutput "
                      "data types.");
        static_assert(
            IS_SUPPORTED_DATA_TYPE<InputDataType>,
            "RMSNorm backward supports only double, float, half, and bfloat16 input data types.");
        static_assert(
            IS_SUPPORTED_DATA_TYPE<ScaleDataType>,
            "RMSNorm backward supports only double, float, half, and bfloat16 scale data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<GradInputDataType>,
                      "RMSNorm backward supports only double, float, half, and bfloat16 gradInput "
                      "data types.");
        static_assert(
            IS_SUPPORTED_DATA_TYPE<ComputeDataType>,
            "RMSNorm backward supports only double, float, half, and bfloat16 compute data types.");
    }

    // --- Kernel launchers (defined in GpuFpReferenceRMSNorm.cpp) ---

    static void launchFprop(const void* inputPtr,
                            const std::vector<int64_t>& inputDims,
                            const std::vector<int64_t>& inputStrides,
                            const void* scalePtr,
                            const std::vector<int64_t>& scaleDims,
                            const std::vector<int64_t>& scaleStrides,
                            void* outputPtr,
                            const std::vector<int64_t>& outputStrides,
                            const std::vector<std::string>& defines,
                            void* invRmsPtr,
                            const std::vector<int64_t>& invRmsStrides,
                            const void* biasPtr,
                            const std::vector<int64_t>& biasStrides,
                            double epsilon = 1e-5);

    static void launchDgrad(const void* gradOutputPtr,
                            const std::vector<int64_t>& gradOutputStrides,
                            const void* inputPtr,
                            const std::vector<int64_t>& inputDims,
                            const std::vector<int64_t>& inputStrides,
                            const void* scalePtr,
                            const std::vector<int64_t>& scaleDims,
                            const std::vector<int64_t>& scaleStrides,
                            const void* invRmsPtr,
                            const std::vector<int64_t>& invRmsStrides,
                            void* gradInputPtr,
                            const std::vector<int64_t>& gradInputStrides,
                            const std::vector<std::string>& defines);

    static void launchWgrad(const void* gradOutputPtr,
                            const std::vector<int64_t>& gradOutputStrides,
                            const void* inputPtr,
                            const std::vector<int64_t>& inputDims,
                            const std::vector<int64_t>& inputStrides,
                            const std::vector<int64_t>& scaleDims,
                            const void* invRmsPtr,
                            const std::vector<int64_t>& invRmsStrides,
                            void* gradScalePtr,
                            const std::vector<int64_t>& gradScaleStrides,
                            const std::vector<std::string>& defines,
                            void* gradBiasPtr,
                            const std::vector<int64_t>& gradBiasStrides);
};

} // namespace hipdnn_gpu_ref
