// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/ShallowGpuTensor.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_fwd_attributes_generated.h>
#include <hipdnn_test_sdk/utilities/ResampleValidation.hpp>

#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace hipdnn_gpu_ref
{

namespace detail
{

// The kernel defines from graph data types.
inline std::vector<std::string>
    buildResampleFwdDefines(hipdnn_flatbuffers_sdk::data_objects::DataType xType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType yType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType indexType,
                            bool hasIndex)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("X_TYPE", xType));
    defines.emplace_back(typeDefine("Y_TYPE", yType));
    defines.emplace_back(typeDefine("COMPUTE_TYPE", computeType));
    defines.emplace_back(typeDefine("INDEX_TYPE", indexType));
    defines.emplace_back(std::string("-DHAS_INDEX=") + std::to_string(hasIndex ? 1 : 0));
    return defines;
}

inline std::vector<std::string>
    buildResampleBwdDefines(hipdnn_flatbuffers_sdk::data_objects::DataType dyType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType dxType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType indexType)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("DY_TYPE", dyType));
    defines.emplace_back(typeDefine("DX_TYPE", dxType));
    defines.emplace_back(typeDefine("COMPUTE_TYPE", computeType));
    defines.emplace_back(typeDefine("INDEX_TYPE", indexType));
    return defines;
}

template <typename XDataType, typename YDataType, typename ComputeDataType, typename IndexDataType>
inline std::vector<std::string> buildResampleFwdDefines(bool hasIndex)
{
    return buildResampleFwdDefines(nativeTypeToDataType<XDataType>(),
                                   nativeTypeToDataType<YDataType>(),
                                   nativeTypeToDataType<ComputeDataType>(),
                                   nativeTypeToDataType<IndexDataType>(),
                                   hasIndex);
}

template <typename DyDataType,
          typename DxDataType,
          typename ComputeDataType,
          typename IndexDataType>
inline std::vector<std::string> buildResampleBwdDefines()
{
    return buildResampleBwdDefines(nativeTypeToDataType<DyDataType>(),
                                   nativeTypeToDataType<DxDataType>(),
                                   nativeTypeToDataType<ComputeDataType>(),
                                   nativeTypeToDataType<IndexDataType>());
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
                      index != nullptr ? index->memory().deviceData() : nullptr,
                      index != nullptr ? &index->strides() : nullptr);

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
                       index != nullptr ? index->memory().deviceData() : nullptr,
                       index != nullptr ? &index->strides() : nullptr);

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

        // The index tensor is always INT32 (a node without one gets the same kernel define).
        auto defines
            = detail::buildResampleFwdDefines(xType,
                                              yType,
                                              computeType,
                                              hipdnn_flatbuffers_sdk::data_objects::DataType::INT32,
                                              index != nullptr);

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
                      index != nullptr ? index->data : nullptr,
                      index != nullptr ? &index->strides : nullptr);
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

        auto defines = detail::buildResampleBwdDefines(
            dyType, dxType, computeType, hipdnn_flatbuffers_sdk::data_objects::DataType::INT32);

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
                       index != nullptr ? index->data : nullptr,
                       index != nullptr ? &index->strides : nullptr);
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
        hipdnn_test_sdk::utilities::validateResampleFwdParams(xDims,
                                                              xStrides,
                                                              yDims,
                                                              yStrides,
                                                              spatialParams.prePadding,
                                                              spatialParams.postPadding,
                                                              spatialParams.stride,
                                                              spatialParams.window,
                                                              resampleMode,
                                                              paddingMode,
                                                              indexDims,
                                                              indexStrides);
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
        hipdnn_test_sdk::utilities::validateResampleBwdParams(dyDims,
                                                              dyStrides,
                                                              dxDims,
                                                              dxStrides,
                                                              spatialParams.prePadding,
                                                              spatialParams.postPadding,
                                                              spatialParams.stride,
                                                              spatialParams.window,
                                                              resampleMode,
                                                              paddingMode,
                                                              indexDims,
                                                              indexStrides);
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
                              void* indexPtr = nullptr,
                              const std::vector<int64_t>* indexStrides = nullptr);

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
                               const void* indexPtr = nullptr,
                               const std::vector<int64_t>* indexStrides = nullptr);
};

} // namespace hipdnn_gpu_ref
