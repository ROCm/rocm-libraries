// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <hipdnn-gpu-ref/ShallowGpuTensor.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hipdnn_gpu_ref
{

namespace detail
{

// The kernel defines from graph data types.
inline std::vector<std::string>
    buildBatchnormFwdDefines(hipdnn_flatbuffers_sdk::data_objects::DataType xType,
                             hipdnn_flatbuffers_sdk::data_objects::DataType scaleBiasType,
                             hipdnn_flatbuffers_sdk::data_objects::DataType meanVarianceType,
                             hipdnn_flatbuffers_sdk::data_objects::DataType yType,
                             hipdnn_flatbuffers_sdk::data_objects::DataType computeType)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("INPUT_TYPE", xType));
    defines.emplace_back(typeDefine("SCALE_BIAS_TYPE", scaleBiasType));
    defines.emplace_back(typeDefine("MEAN_VAR_TYPE", meanVarianceType));
    defines.emplace_back(typeDefine("OUTPUT_TYPE", yType));
    defines.emplace_back(typeDefine("COMPUTE_TYPE", computeType));
    return defines;
}

inline std::vector<std::string>
    buildBatchnormBwdDefines(hipdnn_flatbuffers_sdk::data_objects::DataType dyType,
                             hipdnn_flatbuffers_sdk::data_objects::DataType xType,
                             hipdnn_flatbuffers_sdk::data_objects::DataType scaleBiasType,
                             hipdnn_flatbuffers_sdk::data_objects::DataType meanVarianceType,
                             hipdnn_flatbuffers_sdk::data_objects::DataType dxType,
                             hipdnn_flatbuffers_sdk::data_objects::DataType computeType)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("GRAD_OUTPUT_TYPE", dyType));
    defines.emplace_back(typeDefine("INPUT_TYPE", xType));
    defines.emplace_back(typeDefine("SCALE_BIAS_TYPE", scaleBiasType));
    defines.emplace_back(typeDefine("MEAN_VAR_TYPE", meanVarianceType));
    defines.emplace_back(typeDefine("GRAD_INPUT_TYPE", dxType));
    defines.emplace_back(typeDefine("COMPUTE_TYPE", computeType));
    return defines;
}

template <typename XDataType,
          typename ScaleBiasDataType,
          typename MeanVarianceDataType,
          typename YDataType,
          typename ComputeDataType>
inline std::vector<std::string> buildBatchnormFwdDefines()
{
    return buildBatchnormFwdDefines(nativeTypeToDataType<XDataType>(),
                                    nativeTypeToDataType<ScaleBiasDataType>(),
                                    nativeTypeToDataType<MeanVarianceDataType>(),
                                    nativeTypeToDataType<YDataType>(),
                                    nativeTypeToDataType<ComputeDataType>());
}

template <typename DyDataType,
          typename XDataType,
          typename ScaleBiasDataType,
          typename MeanVarianceDataType,
          typename DxDataType,
          typename ComputeDataType>
inline std::vector<std::string> buildBatchnormBwdDefines()
{
    return buildBatchnormBwdDefines(nativeTypeToDataType<DyDataType>(),
                                    nativeTypeToDataType<XDataType>(),
                                    nativeTypeToDataType<ScaleBiasDataType>(),
                                    nativeTypeToDataType<MeanVarianceDataType>(),
                                    nativeTypeToDataType<DxDataType>(),
                                    nativeTypeToDataType<ComputeDataType>());
}

} // namespace detail

/// A device tensor addressed by a raw pointer, for the entry points that take run-time data types.
/// The dims and strides are borrowed: they must outlive the call.
struct BatchnormDeviceTensor
{
    void* data;
    const std::vector<int64_t>& dims;
    const std::vector<int64_t>& strides;
};

class GpuFpReferenceBatchnorm
{
private:
    struct TensorProps
    {
        std::string name;
        const std::vector<int64_t>& dims;
        const std::vector<int64_t>& strides;

        TensorProps(std::string n, const std::vector<int64_t>& d, const std::vector<int64_t>& s)
            : name(std::move(n))
            , dims(d)
            , strides(s)
        {
        }
    };

public:
    using DataType = hipdnn_flatbuffers_sdk::data_objects::DataType;

    // --- Run-time typed entry points ---
    //
    // The tensors are raw device pointers and the data types are graph data types. The kernel is
    // compiled by HipRTC for the type combination the first time it is launched and cached after
    // that; a compile failure throws. The type roles are those of the kernel's defines: one
    // scale/bias type for scale, bias, dscale and dbias, and one mean/variance type for the
    // saved, estimated and running statistics.

    static void fwdInference(DataType xType,
                             DataType scaleBiasType,
                             DataType meanVarianceType,
                             DataType yType,
                             DataType computeType,
                             const BatchnormDeviceTensor& x,
                             const BatchnormDeviceTensor& scale,
                             const BatchnormDeviceTensor& bias,
                             const BatchnormDeviceTensor& estimatedMean,
                             const BatchnormDeviceTensor& invVariance,
                             const BatchnormDeviceTensor& y)
    {
        validateFwdInfShapes(x, scale, bias, estimatedMean, invVariance, y);
        fwdInferenceImpl(detail::buildBatchnormFwdDefines(
                             xType, scaleBiasType, meanVarianceType, yType, computeType),
                         x,
                         scale,
                         bias,
                         estimatedMean,
                         invVariance,
                         y);
    }

    /// Whether fwdInference and fwdInferenceWithVariance accept these shapes: rank 3 to 5, no
    /// zero dimension, packed channel-first or channel-last strides, y in the stride order of x
    /// unless at most one of y's dimensions is above 1, and channel-only statistics. The data
    /// pointers are not read. `statistic` is the inverse variance or the variance.
    static bool supportsFwdInfShapes(const BatchnormDeviceTensor& x,
                                     const BatchnormDeviceTensor& scale,
                                     const BatchnormDeviceTensor& bias,
                                     const BatchnormDeviceTensor& estimatedMean,
                                     const BatchnormDeviceTensor& statistic,
                                     const BatchnormDeviceTensor& y)
    {
        try
        {
            validateFwdInfShapes(x, scale, bias, estimatedMean, statistic, y);
        }
        catch(const std::invalid_argument&)
        {
            return false;
        }
        return true;
    }

    static void fwdInferenceWithVariance(DataType xType,
                                         DataType scaleBiasType,
                                         DataType meanVarianceType,
                                         DataType yType,
                                         DataType computeType,
                                         const BatchnormDeviceTensor& x,
                                         const BatchnormDeviceTensor& scale,
                                         const BatchnormDeviceTensor& bias,
                                         const BatchnormDeviceTensor& estimatedMean,
                                         const BatchnormDeviceTensor& variance,
                                         const BatchnormDeviceTensor& y,
                                         double epsilon
                                         = hipdnn_data_sdk::utilities::BATCHNORM_DEFAULT_EPSILON)
    {
        validateFwdInfShapes(x, scale, bias, estimatedMean, variance, y);
        fwdInferenceWithVarianceImpl(
            detail::buildBatchnormFwdDefines(
                xType, scaleBiasType, meanVarianceType, yType, computeType),
            x,
            scale,
            bias,
            estimatedMean,
            variance,
            y,
            epsilon);
    }

    // The statistics tensors are optional: a null pointer means the node does not carry it.
    static void fwdTraining(DataType xType,
                            DataType scaleBiasType,
                            DataType meanVarianceType,
                            DataType yType,
                            DataType computeType,
                            const BatchnormDeviceTensor& input,
                            const BatchnormDeviceTensor& scale,
                            const BatchnormDeviceTensor& bias,
                            const BatchnormDeviceTensor& output,
                            double epsilon,
                            double momentum,
                            const BatchnormDeviceTensor* mean = nullptr,
                            const BatchnormDeviceTensor* invVariance = nullptr,
                            const BatchnormDeviceTensor* prevRunningMean = nullptr,
                            const BatchnormDeviceTensor* prevRunningVariance = nullptr,
                            const BatchnormDeviceTensor* nextRunningMean = nullptr,
                            const BatchnormDeviceTensor* nextRunningVariance = nullptr)
    {
        validateFwdTrainingShapes(input,
                                  scale,
                                  bias,
                                  output,
                                  mean,
                                  invVariance,
                                  prevRunningMean,
                                  prevRunningVariance,
                                  nextRunningMean,
                                  nextRunningVariance);
        fwdTrainingImpl(detail::buildBatchnormFwdDefines(
                            xType, scaleBiasType, meanVarianceType, yType, computeType),
                        input,
                        scale,
                        bias,
                        output,
                        epsilon,
                        momentum,
                        mean,
                        invVariance,
                        prevRunningMean,
                        prevRunningVariance,
                        nextRunningMean,
                        nextRunningVariance);
    }

    // The saved statistics are optional, and come as a pair.
    static void backward(DataType dyType,
                         DataType xType,
                         DataType scaleBiasType,
                         DataType meanVarianceType,
                         DataType dxType,
                         DataType computeType,
                         const BatchnormDeviceTensor& dy,
                         const BatchnormDeviceTensor& x,
                         const BatchnormDeviceTensor& scale,
                         const BatchnormDeviceTensor& dx,
                         const BatchnormDeviceTensor& dscale,
                         const BatchnormDeviceTensor& dbias,
                         const BatchnormDeviceTensor* mean = nullptr,
                         const BatchnormDeviceTensor* invVariance = nullptr,
                         double epsilon = hipdnn_data_sdk::utilities::BATCHNORM_DEFAULT_EPSILON)
    {
        validateBwdShapes(dy, x, scale, dx, dscale, dbias, mean, invVariance);
        backwardImpl(detail::buildBatchnormBwdDefines(
                         dyType, xType, scaleBiasType, meanVarianceType, dxType, computeType),
                     dy,
                     x,
                     scale,
                     dx,
                     dscale,
                     dbias,
                     mean,
                     invVariance,
                     epsilon);
    }

    // --- Compile-time typed entry points: thin paths onto the same implementation ---

    template <class XDataType,
              class ScaleBiasDataType,
              class MeanVarianceDataType,
              class YDataType,
              class ComputeDataType = MeanVarianceDataType>
    static void
        fwdInference(hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
                     hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& scale,
                     hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& bias,
                     hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>& estimatedMean,
                     hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>& invVariance,
                     hipdnn_data_sdk::utilities::TensorBase<YDataType>& y)
    {
        assertFwdInfTypes<XDataType,
                          ScaleBiasDataType,
                          MeanVarianceDataType,
                          YDataType,
                          ComputeDataType>();

        // Shapes are checked before deviceData(), which may allocate or copy.
        validateFwdInfShapes(shapeOf(x),
                             shapeOf(scale),
                             shapeOf(bias),
                             shapeOf(estimatedMean),
                             shapeOf(invVariance),
                             shapeOf(y));
        fwdInferenceImpl(detail::buildBatchnormFwdDefines<XDataType,
                                                          ScaleBiasDataType,
                                                          MeanVarianceDataType,
                                                          YDataType,
                                                          ComputeDataType>(),
                         deviceTensor(x),
                         deviceTensor(scale),
                         deviceTensor(bias),
                         deviceTensor(estimatedMean),
                         deviceTensor(invVariance),
                         deviceTensor(y));

        y.memory().markDeviceModified();
    }

    template <class XDataType,
              class ScaleBiasDataType,
              class MeanVarianceDataType,
              class YDataType,
              class ComputeDataType = MeanVarianceDataType>
    static void fwdInferenceWithVariance(
        hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
        hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& scale,
        hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& bias,
        hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>& estimatedMean,
        hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>& variance,
        hipdnn_data_sdk::utilities::TensorBase<YDataType>& y,
        double epsilon = hipdnn_data_sdk::utilities::BATCHNORM_DEFAULT_EPSILON)
    {
        assertFwdInfTypes<XDataType,
                          ScaleBiasDataType,
                          MeanVarianceDataType,
                          YDataType,
                          ComputeDataType>();

        validateFwdInfShapes(shapeOf(x),
                             shapeOf(scale),
                             shapeOf(bias),
                             shapeOf(estimatedMean),
                             shapeOf(variance),
                             shapeOf(y));
        fwdInferenceWithVarianceImpl(detail::buildBatchnormFwdDefines<XDataType,
                                                                      ScaleBiasDataType,
                                                                      MeanVarianceDataType,
                                                                      YDataType,
                                                                      ComputeDataType>(),
                                     deviceTensor(x),
                                     deviceTensor(scale),
                                     deviceTensor(bias),
                                     deviceTensor(estimatedMean),
                                     deviceTensor(variance),
                                     deviceTensor(y),
                                     epsilon);

        y.memory().markDeviceModified();
    }

    template <class InputDataType,
              class ScaleBiasDataType,
              class MeanVarianceDataType = ScaleBiasDataType,
              class OutputDataType,
              class ComputeDataType = MeanVarianceDataType>
    static void fwdTraining(
        hipdnn_data_sdk::utilities::TensorBase<InputDataType>& input,
        hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& scale,
        hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& bias,
        hipdnn_data_sdk::utilities::TensorBase<OutputDataType>& output,
        double epsilon,
        double momentum,
        hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* mean = nullptr,
        hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* invVariance = nullptr,
        hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* prevRunningMean = nullptr,
        hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* prevRunningVariance = nullptr,
        hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* nextRunningMean = nullptr,
        hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* nextRunningVariance = nullptr)
    {
        assertFwdTrainingTypes<InputDataType,
                               ScaleBiasDataType,
                               MeanVarianceDataType,
                               OutputDataType,
                               ComputeDataType>();

        validateFwdTrainingShapes(shapeOf(input),
                                  shapeOf(scale),
                                  shapeOf(bias),
                                  shapeOf(output),
                                  pointerTo(optionalShapeOf(mean)),
                                  pointerTo(optionalShapeOf(invVariance)),
                                  pointerTo(optionalShapeOf(prevRunningMean)),
                                  pointerTo(optionalShapeOf(prevRunningVariance)),
                                  pointerTo(optionalShapeOf(nextRunningMean)),
                                  pointerTo(optionalShapeOf(nextRunningVariance)));

        const auto meanTensor = optionalDeviceTensor(mean);
        const auto invVarianceTensor = optionalDeviceTensor(invVariance);
        const auto prevRunningMeanTensor = optionalDeviceTensor(prevRunningMean);
        const auto prevRunningVarianceTensor = optionalDeviceTensor(prevRunningVariance);
        const auto nextRunningMeanTensor = optionalDeviceTensor(nextRunningMean);
        const auto nextRunningVarianceTensor = optionalDeviceTensor(nextRunningVariance);

        fwdTrainingImpl(detail::buildBatchnormFwdDefines<InputDataType,
                                                         ScaleBiasDataType,
                                                         MeanVarianceDataType,
                                                         OutputDataType,
                                                         ComputeDataType>(),
                        deviceTensor(input),
                        deviceTensor(scale),
                        deviceTensor(bias),
                        deviceTensor(output),
                        epsilon,
                        momentum,
                        pointerTo(meanTensor),
                        pointerTo(invVarianceTensor),
                        pointerTo(prevRunningMeanTensor),
                        pointerTo(prevRunningVarianceTensor),
                        pointerTo(nextRunningMeanTensor),
                        pointerTo(nextRunningVarianceTensor));

        output.memory().markDeviceModified();
        if(mean != nullptr)
        {
            mean->memory().markDeviceModified();
        }
        if(invVariance != nullptr)
        {
            invVariance->memory().markDeviceModified();
        }
        if(nextRunningMean != nullptr)
        {
            nextRunningMean->memory().markDeviceModified();
        }
        if(nextRunningVariance != nullptr)
        {
            nextRunningVariance->memory().markDeviceModified();
        }
    }

    template <class DyDataType,
              class XDataType,
              class ScaleBiasDataType,
              class MeanVarianceDataType = ScaleBiasDataType,
              class DxDataType = XDataType,
              class ComputeDataType = MeanVarianceDataType>
    static void backward(hipdnn_data_sdk::utilities::TensorBase<DyDataType>& dy,
                         hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
                         hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& scale,
                         hipdnn_data_sdk::utilities::TensorBase<DxDataType>& dx,
                         hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& dscale,
                         hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& dbias,
                         hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* mean
                         = nullptr,
                         hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* invVariance
                         = nullptr,
                         double epsilon = hipdnn_data_sdk::utilities::BATCHNORM_DEFAULT_EPSILON)
    {
        assertBwdTypes<DyDataType,
                       XDataType,
                       ScaleBiasDataType,
                       MeanVarianceDataType,
                       DxDataType,
                       ComputeDataType>();

        validateBwdShapes(shapeOf(dy),
                          shapeOf(x),
                          shapeOf(scale),
                          shapeOf(dx),
                          shapeOf(dscale),
                          shapeOf(dbias),
                          pointerTo(optionalShapeOf(mean)),
                          pointerTo(optionalShapeOf(invVariance)));

        const auto meanTensor = optionalDeviceTensor(mean);
        const auto invVarianceTensor = optionalDeviceTensor(invVariance);

        backwardImpl(detail::buildBatchnormBwdDefines<DyDataType,
                                                      XDataType,
                                                      ScaleBiasDataType,
                                                      MeanVarianceDataType,
                                                      DxDataType,
                                                      ComputeDataType>(),
                     deviceTensor(dy),
                     deviceTensor(x),
                     deviceTensor(scale),
                     deviceTensor(dx),
                     deviceTensor(dscale),
                     deviceTensor(dbias),
                     pointerTo(meanTensor),
                     pointerTo(invVarianceTensor),
                     epsilon);

        dx.memory().markDeviceModified();
        dscale.memory().markDeviceModified();
        dbias.memory().markDeviceModified();
    }

private:
    // --- Validators ---

    template <class T>
    static constexpr bool IS_SUPPORTED_DATA_TYPE
        = std::is_same_v<T, double> || std::is_same_v<T, float>
          || std::is_same_v<T, hipdnn_data_sdk::types::half>
          || std::is_same_v<T, hipdnn_data_sdk::types::bfloat16>;

    static void validateConsistentDimensions(const TensorProps& inputTensorProps,
                                             const TensorProps& outputTensorProps,
                                             const std::vector<TensorProps>& affineTensorProps)
    {
        const auto inputDims = inputTensorProps.dims;
        if(inputDims.size() < 3 || inputDims.size() > 5)
        {
            throw std::invalid_argument("Batchnorm requires input tensor rank to be 3, 4, or 5.");
        }

        if(std::find(inputDims.begin(), inputDims.end(), int64_t(0)) != inputDims.end())
        {
            throw std::invalid_argument("Batchnorm requires tensors to not have a zero dimension.");
        }

        const auto outputDims = outputTensorProps.dims;
        if(outputDims.size() != inputDims.size())
        {
            throw std::invalid_argument(
                "Batchnorm requires output tensor rank to be equal to the input tensor rank.");
        }
        if(outputDims != inputDims)
        {
            throw std::invalid_argument(
                "Batchnorm requires output and input tensors to have the same shape.");
        }

        // Checks if the affine tensor shape is valid for broadcasting to the IO tensor shape as per
        //  with the constraint that the channel dimension must match.
        const auto isValidAffineShapeForIo = [&](const std::vector<int64_t>& affineDims) {
            if(affineDims.size() < 2)
            {
                return false;
            }

            if(affineDims[0] != 1)
            {
                return false; // batch must be 1
            }

            const int64_t numChannels = inputDims[1];
            if(numChannels != affineDims[1])
            {
                return false; // channel dim must match
            }

            // Check all spatial dimensions are 1
            for(size_t i = 2; i < affineDims.size(); ++i)
            {
                if(affineDims[i] != 1)
                {
                    return false;
                }
            }

            return true;
        };

        // Validate all affine tensors are channel only
        for(const auto& [name, dims, strides] : affineTensorProps)
        {
            if(!isValidAffineShapeForIo(dims))
            {
                throw std::invalid_argument(
                    "Batchnorm requires " + name
                    + " tensor to be channel-only broadcastable to input tensor.");
            }
        }
    }

    static void validateConsistentLayouts(const TensorProps& inputTensorProps,
                                          const std::vector<TensorProps>& otherTensorProps)
    {
        using hipdnn_data_sdk::utilities::TensorLayout;

        const auto inputDims = inputTensorProps.dims;
        const auto inputStrides = inputTensorProps.strides;
        const auto nDims = inputDims.size();
        const auto inputStrideOrder = hipdnn_data_sdk::utilities::extractStrideOrder(inputStrides);

        const bool packed = hipdnn_data_sdk::utilities::isTensorPacked(inputDims, inputStrides);
        if(!packed)
        {
            throw std::invalid_argument("Batchnorm requires input tensor strides to be packed");
        }

        // Validate reference tensor layout
        static const std::unordered_map<size_t, std::pair<TensorLayout, TensorLayout>>
            s_validLayouts = {{3, {TensorLayout::NCL, TensorLayout::NLC}},
                              {4, {TensorLayout::NCHW, TensorLayout::NHWC}},
                              {5, {TensorLayout::NCDHW, TensorLayout::NDHWC}}};

        const auto it = s_validLayouts.find(nDims);
        if(it == s_validLayouts.end())
        {
            throw std::invalid_argument("Batchnorm requires input tensor rank to be 3, 4, or 5.");
        }

        const auto& [channelFirst, channelLast] = it->second;
        if(inputStrideOrder != channelFirst.strideOrder
           && inputStrideOrder != channelLast.strideOrder)
        {
            throw std::invalid_argument("Batchnorm requires " + std::to_string(nDims)
                                        + "D input tensor to be in " + channelFirst.name + " or "
                                        + channelLast.name + " layout.");
        }

        // Validate all other tensor layouts are consistent with the reference tensor layout
        for(const auto& [name, dims, strides] : otherTensorProps)
        {
            if(!hipdnn_data_sdk::utilities::isTensorPacked(dims, strides))
            {
                throw std::invalid_argument("Batchnorm requires " + name
                                            + " tensor strides to be packed");
            }

            if(!hipdnn_data_sdk::utilities::isLayoutAgnostic(dims)
               && hipdnn_data_sdk::utilities::extractStrideOrder(strides) != inputStrideOrder)
            {
                throw std::invalid_argument(
                    "Batchnorm requires " + name
                    + " tensor layout to be consistent with input tensor layout.");
            }
        }
    }

    // The dims and strides of a tensor without touching its memory, for validation.
    template <class T>
    static BatchnormDeviceTensor shapeOf(const hipdnn_data_sdk::utilities::TensorBase<T>& tensor)
    {
        return {nullptr, tensor.dims(), tensor.strides()};
    }

    template <class T>
    static std::optional<BatchnormDeviceTensor>
        optionalShapeOf(const hipdnn_data_sdk::utilities::TensorBase<T>* tensor)
    {
        if(tensor == nullptr)
        {
            return std::nullopt;
        }
        return shapeOf(*tensor);
    }

    // Takes non-const references because deviceData() may trigger host->device synchronization.
    template <class T>
    static BatchnormDeviceTensor deviceTensor(hipdnn_data_sdk::utilities::TensorBase<T>& tensor)
    {
        return {tensor.memory().deviceData(), tensor.dims(), tensor.strides()};
    }

    template <class T>
    static std::optional<BatchnormDeviceTensor>
        optionalDeviceTensor(hipdnn_data_sdk::utilities::TensorBase<T>* tensor)
    {
        if(tensor == nullptr)
        {
            return std::nullopt;
        }
        return deviceTensor(*tensor);
    }

    static const BatchnormDeviceTensor*
        pointerTo(const std::optional<BatchnormDeviceTensor>& tensor)
    {
        return tensor.has_value() ? &tensor.value() : nullptr;
    }

    // --- Implementations shared by the run-time and compile-time typed entry points ---

    static void fwdInferenceImpl(std::vector<std::string> defines,
                                 const BatchnormDeviceTensor& x,
                                 const BatchnormDeviceTensor& scale,
                                 const BatchnormDeviceTensor& bias,
                                 const BatchnormDeviceTensor& estimatedMean,
                                 const BatchnormDeviceTensor& invVariance,
                                 const BatchnormDeviceTensor& y)
    {
        launchFwdInf(x.data,
                     x.dims,
                     x.strides,
                     scale.data,
                     bias.data,
                     estimatedMean.data,
                     invVariance.data,
                     y.data,
                     defines);
    }

    static void fwdInferenceWithVarianceImpl(std::vector<std::string> defines,
                                             const BatchnormDeviceTensor& x,
                                             const BatchnormDeviceTensor& scale,
                                             const BatchnormDeviceTensor& bias,
                                             const BatchnormDeviceTensor& estimatedMean,
                                             const BatchnormDeviceTensor& variance,
                                             const BatchnormDeviceTensor& y,
                                             double epsilon)
    {
        launchFwdInfWithVar(x.data,
                            x.dims,
                            x.strides,
                            scale.data,
                            bias.data,
                            estimatedMean.data,
                            variance.data,
                            y.data,
                            epsilon,
                            defines);
    }

    static void fwdTrainingImpl(std::vector<std::string> defines,
                                const BatchnormDeviceTensor& input,
                                const BatchnormDeviceTensor& scale,
                                const BatchnormDeviceTensor& bias,
                                const BatchnormDeviceTensor& output,
                                double epsilon,
                                double momentum,
                                const BatchnormDeviceTensor* mean,
                                const BatchnormDeviceTensor* invVariance,
                                const BatchnormDeviceTensor* prevRunningMean,
                                const BatchnormDeviceTensor* prevRunningVariance,
                                const BatchnormDeviceTensor* nextRunningMean,
                                const BatchnormDeviceTensor* nextRunningVariance)
    {
        launchFwdTrain(input.data,
                       input.dims,
                       input.strides,
                       scale.data,
                       bias.data,
                       output.data,
                       epsilon,
                       momentum,
                       mean != nullptr ? mean->data : nullptr,
                       invVariance != nullptr ? invVariance->data : nullptr,
                       prevRunningMean != nullptr ? prevRunningMean->data : nullptr,
                       prevRunningVariance != nullptr ? prevRunningVariance->data : nullptr,
                       nextRunningMean != nullptr ? nextRunningMean->data : nullptr,
                       nextRunningVariance != nullptr ? nextRunningVariance->data : nullptr,
                       defines);
    }

    static void backwardImpl(std::vector<std::string> defines,
                             const BatchnormDeviceTensor& dy,
                             const BatchnormDeviceTensor& x,
                             const BatchnormDeviceTensor& scale,
                             const BatchnormDeviceTensor& dx,
                             const BatchnormDeviceTensor& dscale,
                             const BatchnormDeviceTensor& dbias,
                             const BatchnormDeviceTensor* mean,
                             const BatchnormDeviceTensor* invVariance,
                             double epsilon)
    {
        launchBackward(dy.data,
                       x.data,
                       x.dims,
                       x.strides,
                       scale.data,
                       dx.data,
                       dscale.data,
                       dbias.data,
                       mean != nullptr ? mean->data : nullptr,
                       invVariance != nullptr ? invVariance->data : nullptr,
                       epsilon,
                       defines);
    }

    static void validateFwdInfShapes(const BatchnormDeviceTensor& input,
                                     const BatchnormDeviceTensor& scale,
                                     const BatchnormDeviceTensor& bias,
                                     const BatchnormDeviceTensor& estMean,
                                     const BatchnormDeviceTensor& invVar,
                                     const BatchnormDeviceTensor& output)
    {
        const TensorProps inputTensorProps("input", input.dims, input.strides);
        TensorProps outputTensorProps("output", output.dims, output.strides);
        std::vector<TensorProps> affineTensorProps;
        affineTensorProps.emplace_back("scale", scale.dims, scale.strides);
        affineTensorProps.emplace_back("bias", bias.dims, bias.strides);
        affineTensorProps.emplace_back("estimatedMean", estMean.dims, estMean.strides);
        affineTensorProps.emplace_back("invVariance", invVar.dims, invVar.strides);

        validateConsistentDimensions(inputTensorProps, outputTensorProps, affineTensorProps);
        affineTensorProps.push_back(std::move(outputTensorProps));
        validateConsistentLayouts(inputTensorProps, affineTensorProps);
    }

    static void validateFwdTrainingShapes(const BatchnormDeviceTensor& input,
                                          const BatchnormDeviceTensor& scale,
                                          const BatchnormDeviceTensor& bias,
                                          const BatchnormDeviceTensor& output,
                                          const BatchnormDeviceTensor* mean,
                                          const BatchnormDeviceTensor* invVariance,
                                          const BatchnormDeviceTensor* prevRunningMean,
                                          const BatchnormDeviceTensor* prevRunningVariance,
                                          const BatchnormDeviceTensor* nextRunningMean,
                                          const BatchnormDeviceTensor* nextRunningVariance)
    {
        // Check that either all or none of the optional mean/invVariance and running stats are provided
        const auto requireAllOrNone = [](std::initializer_list<const void*> ptrs,
                                         const std::string& names) {
            const auto anyNull
                = std::any_of(ptrs.begin(), ptrs.end(), [](const void* p) { return p == nullptr; });
            const auto anySet
                = std::any_of(ptrs.begin(), ptrs.end(), [](const void* p) { return p != nullptr; });
            if(anyNull && anySet)
            {
                throw std::invalid_argument(std::string("Batchnorm forward training requires ")
                                            + names + " to be provided together.");
            }
        };
        requireAllOrNone({mean, invVariance}, "mean and invVariance");
        requireAllOrNone(
            {prevRunningMean, prevRunningVariance, nextRunningMean, nextRunningVariance},
            "prevRunningMean, prevRunningVariance, nextRunningMean, and nextRunningVariance");

        // Validate dimensions and layouts
        const TensorProps inputTensorProps("input", input.dims, input.strides);
        TensorProps outputTensorProps("output", output.dims, output.strides);
        std::vector<TensorProps> affineTensorProps;
        affineTensorProps.emplace_back("scale", scale.dims, scale.strides);
        affineTensorProps.emplace_back("bias", bias.dims, bias.strides);

        if(mean != nullptr)
        {
            affineTensorProps.emplace_back("mean", mean->dims, mean->strides);
        }
        if(invVariance != nullptr)
        {
            affineTensorProps.emplace_back("invVariance", invVariance->dims, invVariance->strides);
        }
        if(prevRunningMean != nullptr)
        {
            affineTensorProps.emplace_back(
                "prevRunningMean", prevRunningMean->dims, prevRunningMean->strides);
        }
        if(prevRunningVariance != nullptr)
        {
            affineTensorProps.emplace_back(
                "prevRunningVariance", prevRunningVariance->dims, prevRunningVariance->strides);
        }
        if(nextRunningMean != nullptr)
        {
            affineTensorProps.emplace_back(
                "nextRunningMean", nextRunningMean->dims, nextRunningMean->strides);
        }
        if(nextRunningVariance != nullptr)
        {
            affineTensorProps.emplace_back(
                "nextRunningVariance", nextRunningVariance->dims, nextRunningVariance->strides);
        }

        validateConsistentDimensions(inputTensorProps, outputTensorProps, affineTensorProps);
        affineTensorProps.push_back(std::move(outputTensorProps));
        validateConsistentLayouts(inputTensorProps, affineTensorProps);
    }

    static void validateBwdShapes(const BatchnormDeviceTensor& dy,
                                  const BatchnormDeviceTensor& x,
                                  const BatchnormDeviceTensor& scale,
                                  const BatchnormDeviceTensor& dx,
                                  const BatchnormDeviceTensor& dscale,
                                  const BatchnormDeviceTensor& dbias,
                                  const BatchnormDeviceTensor* mean,
                                  const BatchnormDeviceTensor* invVariance)
    {
        if((mean == nullptr) != (invVariance == nullptr))
        {
            throw std::invalid_argument(
                "Batchnorm backward requires mean and invVariance to be provided together.");
        }

        const TensorProps inputTensorProps("input", x.dims, x.strides);
        TensorProps outputTensorProps("dx", dx.dims, dx.strides);
        std::vector<TensorProps> affineTensorProps;
        affineTensorProps.emplace_back("scale", scale.dims, scale.strides);
        affineTensorProps.emplace_back("dscale", dscale.dims, dscale.strides);
        affineTensorProps.emplace_back("dbias", dbias.dims, dbias.strides);
        if(mean != nullptr)
        {
            affineTensorProps.emplace_back("mean", mean->dims, mean->strides);
            affineTensorProps.emplace_back("invVariance", invVariance->dims, invVariance->strides);
        }

        validateConsistentDimensions(inputTensorProps, outputTensorProps, affineTensorProps);
        if(dy.dims != x.dims)
        {
            throw std::invalid_argument(
                "Batchnorm backward requires dy and input tensors to have the same shape.");
        }

        affineTensorProps.emplace_back("dy", dy.dims, dy.strides);
        affineTensorProps.push_back(std::move(outputTensorProps));
        validateConsistentLayouts(inputTensorProps, affineTensorProps);
    }

    template <typename InputDataType,
              typename ScaleBiasDataType,
              typename MeanVarianceDataType,
              typename OutputDataType,
              typename ComputeDataType>
    static constexpr void assertFwdInfTypes()
    {
        static_assert(
            IS_SUPPORTED_DATA_TYPE<InputDataType>,
            "Batchnorm forward supports only double, float, half, and bfloat16 input data types.");
        static_assert(
            IS_SUPPORTED_DATA_TYPE<OutputDataType>,
            "Batchnorm forward supports only double, float, half, and bfloat16 output data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<ScaleBiasDataType>,
                      "Batchnorm forward supports only double, float, half, and bfloat16 "
                      "scale/bias data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<MeanVarianceDataType>,
                      "Batchnorm forward supports only double, float, half, and bfloat16 "
                      "estMean/invVar data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<ComputeDataType>,
                      "Batchnorm forward supports only double, float, half, and bfloat16 compute "
                      "data types.");
    }

    template <typename InputDataType,
              typename ScaleBiasDataType,
              typename MeanVarianceDataType,
              typename OutputDataType,
              typename ComputeDataType>
    static constexpr void assertFwdTrainingTypes()
    {
        static_assert(IS_SUPPORTED_DATA_TYPE<InputDataType>,
                      "Batchnorm forward training supports only double, float, half, and bfloat16 "
                      "input data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<OutputDataType>,
                      "Batchnorm forward training supports only double, float, half, and bfloat16 "
                      "output data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<ScaleBiasDataType>,
                      "Batchnorm forward training supports only double, float, half, and bfloat16 "
                      "scale/bias data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<MeanVarianceDataType>,
                      "Batchnorm forward training supports only double, float, half, and bfloat16 "
                      "mean/invVariance data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<ComputeDataType>,
                      "Batchnorm forward training supports only double, float, half, and bfloat16 "
                      "compute data types.");
    }

    template <typename DyDataType,
              typename XDataType,
              typename ScaleBiasDataType,
              typename MeanVarianceDataType,
              typename DxDataType,
              typename ComputeDataType>
    static constexpr void assertBwdTypes()
    {
        static_assert(IS_SUPPORTED_DATA_TYPE<DyDataType>,
                      "Batchnorm backward supports only double, float, half, and bfloat16 dy data "
                      "types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<XDataType>,
                      "Batchnorm backward supports only double, float, half, and bfloat16 input "
                      "data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<ScaleBiasDataType>,
                      "Batchnorm backward supports only double, float, half, and bfloat16 "
                      "scale/bias data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<MeanVarianceDataType>,
                      "Batchnorm backward supports only double, float, half, and bfloat16 "
                      "mean/invVariance data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<DxDataType>,
                      "Batchnorm backward supports only double, float, half, and bfloat16 dx data "
                      "types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<ComputeDataType>,
                      "Batchnorm backward supports only double, float, half, and bfloat16 compute "
                      "data types.");
    }

    // --- Kernel launchers (defined in GpuFpReferenceBatchnorm.cpp) ---
    static void launchFwdInf(const void* inputPtr,
                             const std::vector<int64_t>& inputDims,
                             const std::vector<int64_t>& inputStrides,
                             const void* scalePtr,
                             const void* biasPtr,
                             const void* estMeanPtr,
                             const void* invVarPtr,
                             void* outputPtr,
                             std::vector<std::string>& defines);

    static void launchFwdInfWithVar(const void* inputPtr,
                                    const std::vector<int64_t>& inputDims,
                                    const std::vector<int64_t>& inputStrides,
                                    const void* scalePtr,
                                    const void* biasPtr,
                                    const void* estMeanPtr,
                                    const void* estVarPtr,
                                    void* outputPtr,
                                    double epsilon,
                                    std::vector<std::string>& defines);

    static void launchFwdTrain(const void* inputPtr,
                               const std::vector<int64_t>& inputDims,
                               const std::vector<int64_t>& inputStrides,
                               const void* scalePtr,
                               const void* biasPtr,
                               void* outputPtr,
                               double epsilon,
                               double momentum,
                               void* meanPtr,
                               void* invVariancePtr,
                               const void* prevRunningMeanPtr,
                               const void* prevRunningVariancePtr,
                               void* nextRunningMeanPtr,
                               void* nextRunningVariancePtr,
                               std::vector<std::string>& defines);

    static void launchBackward(const void* dyPtr,
                               const void* inputPtr,
                               const std::vector<int64_t>& inputDims,
                               const std::vector<int64_t>& inputStrides,
                               const void* scalePtr,
                               void* dxPtr,
                               void* dscalePtr,
                               void* dbiasPtr,
                               const void* meanPtr,
                               const void* invVariancePtr,
                               double epsilon,
                               std::vector<std::string>& defines);
};

} // namespace hipdnn_gpu_ref
