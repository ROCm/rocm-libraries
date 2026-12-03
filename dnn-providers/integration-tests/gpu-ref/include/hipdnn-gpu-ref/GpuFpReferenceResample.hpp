// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/ShallowGpuTensor.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_fwd_attributes_generated.h>

#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace hipdnn_gpu_ref
{

namespace detail
{

template <typename XDataType, typename YDataType, typename ComputeDataType, typename IndexDataType>
inline std::vector<std::string> buildResampleFwdDefines(bool hasIndex)
{
    std::vector<std::string> defines;
    defines.emplace_back(std::string("-DX_TYPE=") + HipRtcTypeName<XDataType>::VALUE);
    defines.emplace_back(std::string("-DY_TYPE=") + HipRtcTypeName<YDataType>::VALUE);
    defines.emplace_back(std::string("-DCOMPUTE_TYPE=") + HipRtcTypeName<ComputeDataType>::VALUE);
    defines.emplace_back(std::string("-DINDEX_TYPE=") + HipRtcTypeName<IndexDataType>::VALUE);
    defines.emplace_back(std::string("-DHAS_INDEX=") + std::to_string(hasIndex ? 1 : 0));
    return defines;
}

template <typename DyDataType,
          typename DxDataType,
          typename ComputeDataType,
          typename IndexDataType>
inline std::vector<std::string> buildResampleBwdDefines()
{
    std::vector<std::string> defines;
    defines.emplace_back(std::string("-DDY_TYPE=") + HipRtcTypeName<DyDataType>::VALUE);
    defines.emplace_back(std::string("-DDX_TYPE=") + HipRtcTypeName<DxDataType>::VALUE);
    defines.emplace_back(std::string("-DCOMPUTE_TYPE=") + HipRtcTypeName<ComputeDataType>::VALUE);
    defines.emplace_back(std::string("-DINDEX_TYPE=") + HipRtcTypeName<IndexDataType>::VALUE);
    return defines;
}

// Run-time typed forms of the above: same define strings, from graph data types. The index
// tensor is always INT32 (a node without one gets the same kernel define).
inline std::vector<std::string>
    buildResampleFwdDefines(hipdnn_flatbuffers_sdk::data_objects::DataType xType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType yType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                            bool hasIndex)
{
    std::vector<std::string> defines;
    defines.emplace_back(std::string("-DX_TYPE=") + hipRtcTypeName(xType));
    defines.emplace_back(std::string("-DY_TYPE=") + hipRtcTypeName(yType));
    defines.emplace_back(std::string("-DCOMPUTE_TYPE=") + hipRtcTypeName(computeType));
    defines.emplace_back(std::string("-DINDEX_TYPE=")
                         + hipRtcTypeName(hipdnn_flatbuffers_sdk::data_objects::DataType::INT32));
    defines.emplace_back(std::string("-DHAS_INDEX=") + std::to_string(hasIndex ? 1 : 0));
    return defines;
}

inline std::vector<std::string>
    buildResampleBwdDefines(hipdnn_flatbuffers_sdk::data_objects::DataType dyType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType dxType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType computeType)
{
    std::vector<std::string> defines;
    defines.emplace_back(std::string("-DDY_TYPE=") + hipRtcTypeName(dyType));
    defines.emplace_back(std::string("-DDX_TYPE=") + hipRtcTypeName(dxType));
    defines.emplace_back(std::string("-DCOMPUTE_TYPE=") + hipRtcTypeName(computeType));
    defines.emplace_back(std::string("-DINDEX_TYPE=")
                         + hipRtcTypeName(hipdnn_flatbuffers_sdk::data_objects::DataType::INT32));
    return defines;
}

} // namespace detail

class GpuFpReferenceResample
{
private:
    struct ResampleSpatialParams
    {
        std::vector<int64_t> prePadding;
        std::vector<int64_t> postPadding;
        std::vector<int64_t> stride;
        std::vector<int64_t> window;
    };

    struct ResampleModeParams
    {
        hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode;
        hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode;
    };

public:
    static constexpr unsigned int BLOCK_SIZE = 256;

    /// An INT32 index tensor given by device pointer, dims and strides, for the run-time typed
    /// overloads: forward writes it, backward reads it.
    struct IndexOperand
    {
        void* data;
        const std::vector<int64_t>& dims;
        const std::vector<int64_t>& strides;
    };

    // --- Forward resample ---

    template <class XDataType,
              class YDataType = XDataType,
              class ComputeDataType = float,
              class IndexDataType = int32_t>
    static void forward(hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
                        hipdnn_data_sdk::utilities::TensorBase<YDataType>& y,
                        const std::vector<int64_t>& prePadding,
                        const std::vector<int64_t>& postPadding,
                        const std::vector<int64_t>& stride,
                        const std::vector<int64_t>& window,
                        hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                        hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                        hipdnn_data_sdk::utilities::TensorBase<IndexDataType>* index = nullptr)
    {
        validateForward(x.dims(),
                        x.strides(),
                        y.dims(),
                        y.strides(),
                        {prePadding, postPadding, stride, window},
                        resampleMode,
                        paddingMode,
                        index != nullptr ? &index->dims() : nullptr,
                        index != nullptr ? &index->strides() : nullptr);

        // Validate data types
        static_assert(
            IS_SUPPORTED_DATA_TYPE<XDataType, YDataType, ComputeDataType, IndexDataType>,
            "Resample forward supports only double, float, half, and bfloat16 data types for X, "
            "Y, and compute types, and int32_t for index type.");

        auto defines
            = detail::buildResampleFwdDefines<XDataType, YDataType, ComputeDataType, IndexDataType>(
                index != nullptr);

        launchForward(x.memory().deviceData(),
                      {x.dims().begin() + 2, x.dims().end()},
                      x.strides(),
                      y.memory().deviceData(),
                      {y.dims().begin() + 2, y.dims().end()},
                      y.strides(),
                      {x.dims()[0], x.dims()[1]},
                      {prePadding, postPadding, stride, window},
                      {resampleMode, paddingMode},
                      defines,
                      index ? index->memory().deviceData() : nullptr);

        y.memory().markDeviceModified();
        if(index != nullptr)
        {
            index->memory().markDeviceModified();
        }
    }

    // -- Backward resample ---

    template <class DyDataType,
              class DxDataType = DyDataType,
              class ComputeDataType = float,
              class IndexDataType = int32_t>
    static void backward(hipdnn_data_sdk::utilities::TensorBase<DyDataType>& dy,
                         hipdnn_data_sdk::utilities::TensorBase<DxDataType>& dx,
                         const std::vector<int64_t>& prePadding,
                         const std::vector<int64_t>& postPadding,
                         const std::vector<int64_t>& stride,
                         const std::vector<int64_t>& window,
                         hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                         hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                         hipdnn_data_sdk::utilities::TensorBase<IndexDataType>* index = nullptr)
    {
        validateBackward(dy.dims(),
                         dy.strides(),
                         dx.dims(),
                         dx.strides(),
                         {prePadding, postPadding, stride, window},
                         resampleMode,
                         paddingMode,
                         index != nullptr ? &index->dims() : nullptr,
                         index != nullptr ? &index->strides() : nullptr);

        // Validate data types
        static_assert(
            IS_SUPPORTED_DATA_TYPE<DyDataType, DxDataType, ComputeDataType, IndexDataType>,
            "Resample backward supports only double, float, half, and bfloat16 data types for Dy, "
            "Dx, and compute types, and int32_t for index type.");

        auto defines = detail::
            buildResampleBwdDefines<DyDataType, DxDataType, ComputeDataType, IndexDataType>();

        launchBackward(dy.memory().deviceData(),
                       {dy.dims().begin() + 2, dy.dims().end()},
                       dy.strides(),
                       dx.memory().deviceData(),
                       {dx.dims().begin() + 2, dx.dims().end()},
                       dx.strides(),
                       {dx.dims()[0], dx.dims()[1]},
                       {prePadding, postPadding, stride, window},
                       {resampleMode, paddingMode},
                       defines,
                       index ? index->memory().deviceData() : nullptr);

        dx.memory().markDeviceModified();
    }

    // Raw device pointers with run-time data types. The kernel is compiled by HipRTC for this
    // type combination the first time it is launched and cached after that; a compile failure
    // throws. The index tensor is INT32.
    static void forward(hipdnn_flatbuffers_sdk::data_objects::DataType xType,
                        hipdnn_flatbuffers_sdk::data_objects::DataType yType,
                        hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                        const void* xPtr,
                        const std::vector<int64_t>& xDims,
                        const std::vector<int64_t>& xStrides,
                        void* yPtr,
                        const std::vector<int64_t>& yDims,
                        const std::vector<int64_t>& yStrides,
                        const std::vector<int64_t>& prePadding,
                        const std::vector<int64_t>& postPadding,
                        const std::vector<int64_t>& stride,
                        const std::vector<int64_t>& window,
                        hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                        hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                        const IndexOperand* index = nullptr)
    {
        validateForward(xDims,
                        xStrides,
                        yDims,
                        yStrides,
                        {prePadding, postPadding, stride, window},
                        resampleMode,
                        paddingMode,
                        index != nullptr ? &index->dims : nullptr,
                        index != nullptr ? &index->strides : nullptr);

        auto defines = detail::buildResampleFwdDefines(xType, yType, computeType, index != nullptr);

        launchForward(xPtr,
                      {xDims.begin() + 2, xDims.end()},
                      xStrides,
                      yPtr,
                      {yDims.begin() + 2, yDims.end()},
                      yStrides,
                      {xDims[0], xDims[1]},
                      {prePadding, postPadding, stride, window},
                      {resampleMode, paddingMode},
                      defines,
                      index != nullptr ? index->data : nullptr);
    }

    static void backward(hipdnn_flatbuffers_sdk::data_objects::DataType dyType,
                         hipdnn_flatbuffers_sdk::data_objects::DataType dxType,
                         hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                         const void* dyPtr,
                         const std::vector<int64_t>& dyDims,
                         const std::vector<int64_t>& dyStrides,
                         void* dxPtr,
                         const std::vector<int64_t>& dxDims,
                         const std::vector<int64_t>& dxStrides,
                         const std::vector<int64_t>& prePadding,
                         const std::vector<int64_t>& postPadding,
                         const std::vector<int64_t>& stride,
                         const std::vector<int64_t>& window,
                         hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                         hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                         const IndexOperand* index = nullptr)
    {
        validateBackward(dyDims,
                         dyStrides,
                         dxDims,
                         dxStrides,
                         {prePadding, postPadding, stride, window},
                         resampleMode,
                         paddingMode,
                         index != nullptr ? &index->dims : nullptr,
                         index != nullptr ? &index->strides : nullptr);

        auto defines = detail::buildResampleBwdDefines(dyType, dxType, computeType);

        launchBackward(dyPtr,
                       {dyDims.begin() + 2, dyDims.end()},
                       dyStrides,
                       dxPtr,
                       {dxDims.begin() + 2, dxDims.end()},
                       dxStrides,
                       {dxDims[0], dxDims[1]},
                       {prePadding, postPadding, stride, window},
                       {resampleMode, paddingMode},
                       defines,
                       index != nullptr ? index->data : nullptr);
    }

private:
    // --- Validators ---

    template <typename T>
    static constexpr bool IS_SUPPORTED_FP_TYPE_V
        = std::disjunction_v<std::is_same<T, double>,
                             std::is_same<T, float>,
                             std::is_same<T, hipdnn_data_sdk::types::half>,
                             std::is_same<T, hipdnn_data_sdk::types::bfloat16>>;

    template <typename InputDataType,
              typename OutputDataType,
              typename ComputeDataType,
              typename IndexDataType>
    static constexpr bool IS_SUPPORTED_DATA_TYPE
        = IS_SUPPORTED_FP_TYPE_V<InputDataType> && IS_SUPPORTED_FP_TYPE_V<OutputDataType>
          && IS_SUPPORTED_FP_TYPE_V<ComputeDataType> && std::is_same_v<IndexDataType, int32_t>;

    // Forward: x -> y; backward: dy -> dx. The IO checks are the same for both.
    static void validateInput(const std::vector<int64_t>& inputDims,
                              const std::vector<int64_t>& inputStrides,
                              const std::vector<int64_t>& outputDims,
                              const std::vector<int64_t>& outputStrides,
                              const ResampleSpatialParams& spatialParams,
                              hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                              hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode)
    {
        // Validate IO tensor dimensions
        if(inputDims.size() < 4 || inputDims.size() > 5 || inputDims.size() != outputDims.size())
        {
            throw std::runtime_error("Resample supports matching 4D or 5D IO tensors.");
        }

        if(inputDims[0] != outputDims[0] || inputDims[1] != outputDims[1])
        {
            throw std::runtime_error(
                "Resample requires matching N and C dimensions for IO tensors.");
        }

        // Validate IO tensor layouts
        using hipdnn_data_sdk::utilities::TensorLayout;
        const std::array ioTensors{
            std::pair<const std::vector<int64_t>&, const std::vector<int64_t>&>{inputDims,
                                                                                inputStrides},
            std::pair<const std::vector<int64_t>&, const std::vector<int64_t>&>{outputDims,
                                                                                outputStrides}};
        for(const auto& [dims, strides] : ioTensors)
        {
            const auto nDims = dims.size();
            if(!hipdnn_data_sdk::utilities::isLayoutAgnostic(dims))
            {
                const auto [channelFirst, channelLast]
                    = (nDims == 4) ? std::make_pair(TensorLayout::NCHW, TensorLayout::NHWC)
                                   : std::make_pair(TensorLayout::NCDHW, TensorLayout::NDHWC);

                const auto strideOrder = hipdnn_data_sdk::utilities::extractStrideOrder(strides);
                if(strideOrder != channelFirst.strideOrder
                   && strideOrder != channelLast.strideOrder)
                {
                    throw std::invalid_argument("Resample requires IO tensors to be in "
                                                + channelFirst.name + " or " + channelLast.name
                                                + " layout.");
                }
            }
        }

        if(!hipdnn_data_sdk::utilities::isLayoutAgnostic(inputDims)
           && !hipdnn_data_sdk::utilities::isLayoutAgnostic(outputDims))
        {
            const auto inputStrideOrder
                = hipdnn_data_sdk::utilities::extractStrideOrder(inputStrides);
            const auto outputStrideOrder
                = hipdnn_data_sdk::utilities::extractStrideOrder(outputStrides);
            if(inputStrideOrder != outputStrideOrder)
            {
                throw std::invalid_argument(
                    "Resample requires IO tensors to have consistent layouts.");
            }
        }

        // Validate spatial dimensions
        const auto spatialDims = inputDims.size() - 2;
        const auto validateSpatialParameter = [&spatialDims](const std::vector<int64_t>& param,
                                                             bool allowZero,
                                                             std::string_view name) {
            if(param.size() != spatialDims)
            {
                throw std::runtime_error("Resample spatial parameter " + std::string(name)
                                         + " must have rank equal to the tensor spatial rank.");
            }

            const bool invalid
                = allowZero
                      ? std::any_of(param.begin(), param.end(), [](int64_t v) { return v < 0; })
                      : std::any_of(param.begin(), param.end(), [](int64_t v) { return v <= 0; });

            if(invalid)
            {
                throw std::runtime_error("Resample spatial parameter " + std::string(name)
                                         + " must have " + (allowZero ? "non-negative" : "positive")
                                         + " values.");
            }
        };

        validateSpatialParameter(spatialParams.prePadding, true, "prePadding");
        validateSpatialParameter(spatialParams.postPadding, true, "postPadding");
        validateSpatialParameter(spatialParams.stride, false, "stride");
        validateSpatialParameter(spatialParams.window, false, "window");

        // Validate resample and padding modes
        if(resampleMode != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL
           && resampleMode
                  != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::AVGPOOL_EXCLUDE_PADDING
           && resampleMode
                  != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::AVGPOOL_INCLUDE_PADDING)
        {
            throw std::invalid_argument("Resample received an unsupported resample mode.");
        }

        if(paddingMode != hipdnn_flatbuffers_sdk::data_objects::PaddingMode::ZERO_PAD
           && paddingMode != hipdnn_flatbuffers_sdk::data_objects::PaddingMode::NEG_INF_PAD)
        {
            throw std::invalid_argument("Resample received an unsupported padding mode.");
        }
    }

    static void validateForward(const std::vector<int64_t>& xDims,
                                const std::vector<int64_t>& xStrides,
                                const std::vector<int64_t>& yDims,
                                const std::vector<int64_t>& yStrides,
                                const ResampleSpatialParams& spatialParams,
                                hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                                hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                                const std::vector<int64_t>* indexDims,
                                const std::vector<int64_t>* indexStrides)
    {
        // Validate IO tensors, spatial parameters, and modes
        validateInput(xDims, xStrides, yDims, yStrides, spatialParams, resampleMode, paddingMode);

        // Validate consistency of spatial parameters with IO tensor dimensions
        const auto& prePadding = spatialParams.prePadding;
        const auto& postPadding = spatialParams.postPadding;
        const auto& stride = spatialParams.stride;
        const auto& window = spatialParams.window;
        const auto spatialDims = xDims.size() - 2;
        for(size_t i = 0; i < spatialDims; ++i)
        {
            if((prePadding[i] >= window[i]) || (postPadding[i] >= window[i]))
            {
                throw std::runtime_error("Resample forward requires padding size to be less than "
                                         "the window size for each spatial dimension.");
            }

            const auto paddedXSize = xDims[i + 2] + prePadding[i] + postPadding[i];
            if(window[i] > paddedXSize)
            {
                throw std::runtime_error(
                    "Resample forward window size: " + std::to_string(window[i])
                    + " exceeds padded input size: "
                    + std::to_string(xDims[i + 2] + prePadding[i] + postPadding[i])
                    + " at spatial dim: " + std::to_string(i));
            }

            const auto expectedYDim = (paddedXSize - window[i]) / stride[i] + 1;
            if(expectedYDim <= 0 || yDims[i + 2] != expectedYDim)
            {
                throw std::runtime_error(
                    "Resample forward output shape mismatch for spatial dimension "
                    + std::to_string(i) + ". Expected: " + std::to_string(expectedYDim)
                    + ", Actual: " + std::to_string(yDims[i + 2]));
            }
        }

        // Validate index tensor
        if(indexDims != nullptr)
        {
            if(resampleMode != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL)
            {
                throw std::invalid_argument("Resample forward supports index tensor output only "
                                            "for MAXPOOL resample mode.");
            }

            if(*indexDims != yDims || *indexStrides != yStrides)
            {
                throw std::invalid_argument(
                    "Resample forward requires the index tensor dims and strides to match the "
                    "output tensor.");
            }
        }
    }

    static void validateBackward(const std::vector<int64_t>& dyDims,
                                 const std::vector<int64_t>& dyStrides,
                                 const std::vector<int64_t>& dxDims,
                                 const std::vector<int64_t>& dxStrides,
                                 const ResampleSpatialParams& spatialParams,
                                 hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                                 hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                                 const std::vector<int64_t>* indexDims,
                                 const std::vector<int64_t>* indexStrides)
    {
        // Validate IO tensors, spatial parameters, and modes
        validateInput(
            dyDims, dyStrides, dxDims, dxStrides, spatialParams, resampleMode, paddingMode);

        // Validate consistency of spatial parameters with IO tensor dimensions
        const auto& prePadding = spatialParams.prePadding;
        const auto& postPadding = spatialParams.postPadding;
        const auto& stride = spatialParams.stride;
        const auto& window = spatialParams.window;
        const auto spatialDims = dyDims.size() - 2;
        for(size_t i = 0; i < spatialDims; ++i)
        {
            const auto paddedDxSize = dxDims[i + 2] + prePadding[i] + postPadding[i];
            if(window[i] > paddedDxSize)
            {
                throw std::runtime_error(
                    "Resample backward window size: " + std::to_string(window[i])
                    + " exceeds padded dx size: "
                    + std::to_string(dxDims[i + 2] + prePadding[i] + postPadding[i])
                    + " at spatial dim: " + std::to_string(i));
            }

            const auto expectedDyDim = (paddedDxSize - window[i]) / stride[i] + 1;
            if(expectedDyDim <= 0 || dyDims[i + 2] != expectedDyDim)
            {
                throw std::runtime_error("Resample backward shape mismatch for spatial dimension "
                                         + std::to_string(i)
                                         + ". Expected Dy dim: " + std::to_string(expectedDyDim)
                                         + ", Actual Dy dim: " + std::to_string(dyDims[i + 2]));
            }
        }

        // Validate index tensor
        if(resampleMode == hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL)
        {
            if(indexDims == nullptr)
            {
                throw std::invalid_argument(
                    "Resample backward max pooling requires an index tensor input.");
            }

            if(*indexDims != dyDims || *indexStrides != dyStrides)
            {
                throw std::invalid_argument(
                    "Resample backward requires the index tensor dims and strides to match the "
                    "dy tensor.");
            }
        }
        else
        {
            if(indexDims != nullptr)
            {
                throw std::invalid_argument("Resample backward supports index tensor input only "
                                            "for MAXPOOL resample mode.");
            }
        }
    }

    // --- Kernel launchers (defined in GpuFpReferenceResample.cpp) ---

    static void launchForward(const void* xPtr,
                              const std::vector<int64_t>& xSpatialDims,
                              const std::vector<int64_t>& xStrides,
                              void* yPtr,
                              const std::vector<int64_t>& ySpatialDims,
                              const std::vector<int64_t>& yStrides,
                              const std::array<int64_t, 2>& batchChannelDims,
                              const ResampleSpatialParams& spatialParams,
                              const ResampleModeParams& modeParams,
                              std::vector<std::string>& defines,
                              void* indexPtr = nullptr);

    static void launchBackward(const void* dyPtr,
                               const std::vector<int64_t>& dySpatialDims,
                               const std::vector<int64_t>& dyStrides,
                               void* dxPtr,
                               const std::vector<int64_t>& dxSpatialDims,
                               const std::vector<int64_t>& dxStrides,
                               const std::array<int64_t, 2>& batchChannelDims,
                               const ResampleSpatialParams& spatialParams,
                               const ResampleModeParams& modeParams,
                               std::vector<std::string>& defines,
                               const void* indexPtr = nullptr);
};

} // namespace hipdnn_gpu_ref
