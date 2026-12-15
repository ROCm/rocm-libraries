// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn-gpu-ref/ShallowGpuTensor.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_common_generated.h>
#include <hipdnn_test_sdk/utilities/ConvolutionValidation.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace hipdnn_gpu_ref
{

namespace detail
{

inline std::vector<std::string>
    buildConvDefines(hipdnn_flatbuffers_sdk::data_objects::DataType xType,
                     hipdnn_flatbuffers_sdk::data_objects::DataType wType,
                     hipdnn_flatbuffers_sdk::data_objects::DataType yType,
                     hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                     bool useTf32 = false)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("X_TYPE", xType));
    defines.emplace_back(typeDefine("W_TYPE", wType));
    defines.emplace_back(typeDefine("Y_TYPE", yType));
    defines.emplace_back(typeDefine("COMPUTE_TYPE", computeType));
    if(useTf32)
    {
        defines.emplace_back("-DUSE_TF32");
    }
    return defines;
}

template <typename XDataType, typename WDataType, typename YDataType, typename ComputeDataType>
inline std::vector<std::string> buildConvDefines(bool useTf32 = false)
{
    return buildConvDefines(nativeTypeToDataType<XDataType>(),
                            nativeTypeToDataType<WDataType>(),
                            nativeTypeToDataType<YDataType>(),
                            nativeTypeToDataType<ComputeDataType>(),
                            useTf32);
}
} // namespace detail

class GpuFpReferenceConvolution
{
public:
    // --- Forward convolution (fprop) ---

    // TensorBase overload — symmetric padding convenience wrapper.
    template <class XDataType,
              class WDataType = XDataType,
              class YDataType = XDataType,
              class ComputeDataType = double>
    static void fprop(hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
                      hipdnn_data_sdk::utilities::TensorBase<WDataType>& w,
                      hipdnn_data_sdk::utilities::TensorBase<YDataType>& y,
                      const std::vector<int64_t>& convStrides,
                      const std::vector<int64_t>& dilations,
                      const std::vector<int64_t>& padding,
                      double alpha = 1.0,
                      double beta = 0.0,
                      bool useTf32 = false,
                      hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode
                      = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION)
    {
        fprop<XDataType, WDataType, YDataType, ComputeDataType>(
            x, w, y, convStrides, dilations, padding, padding, alpha, beta, useTf32, convMode);
    }

    // TensorBase overload — asymmetric padding.
    // Takes non-const references because deviceData() may trigger host→device sync.
    template <class XDataType,
              class WDataType = XDataType,
              class YDataType = XDataType,
              class ComputeDataType = double>
    static void fprop(hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
                      hipdnn_data_sdk::utilities::TensorBase<WDataType>& w,
                      hipdnn_data_sdk::utilities::TensorBase<YDataType>& y,
                      const std::vector<int64_t>& convStrides,
                      const std::vector<int64_t>& dilations,
                      const std::vector<int64_t>& prePadding,
                      const std::vector<int64_t>& postPadding,
                      double alpha = 1.0,
                      double beta = 0.0,
                      bool useTf32 = false,
                      hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode
                      = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION)
    {
        fprop<XDataType, WDataType, YDataType, ComputeDataType>(x.memory().deviceData(),
                                                                w.memory().deviceData(),
                                                                y.memory().deviceData(),
                                                                x.dims(),
                                                                w.dims(),
                                                                y.dims(),
                                                                x.strides(),
                                                                w.strides(),
                                                                y.strides(),
                                                                convStrides,
                                                                dilations,
                                                                prePadding,
                                                                postPadding,
                                                                alpha,
                                                                beta,
                                                                useTf32,
                                                                convMode);
        y.memory().markDeviceModified();
    }

    // Raw device pointers with run-time data types. The kernel is compiled by HipRTC for this
    // type combination the first time it is launched and cached after that; a compile failure
    // throws.
    static void fprop(hipdnn_flatbuffers_sdk::data_objects::DataType xType,
                      hipdnn_flatbuffers_sdk::data_objects::DataType wType,
                      hipdnn_flatbuffers_sdk::data_objects::DataType yType,
                      hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                      const void* xPtr,
                      const void* wPtr,
                      void* yPtr,
                      const std::vector<int64_t>& xDims,
                      const std::vector<int64_t>& wDims,
                      const std::vector<int64_t>& yDims,
                      const std::vector<int64_t>& xStrides,
                      const std::vector<int64_t>& wStrides,
                      const std::vector<int64_t>& yStrides,
                      const std::vector<int64_t>& convStrides,
                      const std::vector<int64_t>& dilations,
                      const std::vector<int64_t>& prePadding,
                      const std::vector<int64_t>& postPadding,
                      double alpha = 1.0,
                      double beta = 0.0,
                      bool useTf32 = false,
                      hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode
                      = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION)
    {
        fpropWithDefines(detail::buildConvDefines(xType, wType, yType, computeType, useTf32),
                         xPtr,
                         wPtr,
                         yPtr,
                         xDims,
                         wDims,
                         yDims,
                         xStrides,
                         wStrides,
                         yStrides,
                         convStrides,
                         dilations,
                         prePadding,
                         postPadding,
                         alpha,
                         beta,
                         convMode);
    }

    // --- Backward data gradient (dgrad) ---
    // gradX and w are non-const because MigratableMemory::deviceData() triggers
    // lazy host-to-device synchronization, which mutates internal state.

    // Overload for uniform padding
    template <class DxDataType,
              class WDataType = DxDataType,
              class DyDataType = DxDataType,
              class ComputeDataType = double>
    static void dgrad(hipdnn_data_sdk::utilities::TensorBase<DxDataType>& gradX,
                      hipdnn_data_sdk::utilities::TensorBase<WDataType>& w,
                      hipdnn_data_sdk::utilities::TensorBase<DyDataType>& gradY,
                      const std::vector<int64_t>& convStrides,
                      const std::vector<int64_t>& dilations,
                      const std::vector<int64_t>& padding,
                      double alpha = 1.0,
                      double beta = 0.0,
                      hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode
                      = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION)
    {
        dgrad<DxDataType, WDataType, DyDataType, ComputeDataType>(
            gradX, w, gradY, convStrides, dilations, padding, padding, alpha, beta, convMode);
    }

    template <class DxDataType,
              class WDataType = DxDataType,
              class DyDataType = DxDataType,
              class ComputeDataType = double>
    static void dgrad(hipdnn_data_sdk::utilities::TensorBase<DxDataType>& gradX,
                      hipdnn_data_sdk::utilities::TensorBase<WDataType>& w,
                      hipdnn_data_sdk::utilities::TensorBase<DyDataType>& gradY,
                      const std::vector<int64_t>& convStrides,
                      const std::vector<int64_t>& dilations,
                      const std::vector<int64_t>& prePadding,
                      const std::vector<int64_t>& postPadding,
                      double alpha = 1.0,
                      double beta = 0.0,
                      hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode
                      = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION)
    {
        dgradWithDefines(
            detail::buildConvDefines<DxDataType, WDataType, DyDataType, ComputeDataType>(),
            gradX.memory().deviceData(),
            w.memory().deviceData(),
            gradY.memory().deviceData(),
            gradX.dims(),
            w.dims(),
            gradY.dims(),
            gradX.strides(),
            w.strides(),
            gradY.strides(),
            convStrides,
            dilations,
            prePadding,
            postPadding,
            alpha,
            beta,
            convMode);

        gradX.memory().markDeviceModified();
    }

    // Raw device pointers with run-time data types: dx has type dxType, dy has type dyType. The
    // kernel is compiled by HipRTC for this type combination the first time it is launched and
    // cached after that; a compile failure throws.
    static void dgrad(hipdnn_flatbuffers_sdk::data_objects::DataType dxType,
                      hipdnn_flatbuffers_sdk::data_objects::DataType wType,
                      hipdnn_flatbuffers_sdk::data_objects::DataType dyType,
                      hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                      void* dxPtr,
                      const void* wPtr,
                      const void* dyPtr,
                      const std::vector<int64_t>& dxDims,
                      const std::vector<int64_t>& wDims,
                      const std::vector<int64_t>& dyDims,
                      const std::vector<int64_t>& dxStrides,
                      const std::vector<int64_t>& wStrides,
                      const std::vector<int64_t>& dyStrides,
                      const std::vector<int64_t>& convStrides,
                      const std::vector<int64_t>& dilations,
                      const std::vector<int64_t>& prePadding,
                      const std::vector<int64_t>& postPadding,
                      double alpha = 1.0,
                      double beta = 0.0,
                      hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode
                      = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION)
    {
        dgradWithDefines(detail::buildConvDefines(dxType, wType, dyType, computeType),
                         dxPtr,
                         wPtr,
                         dyPtr,
                         dxDims,
                         wDims,
                         dyDims,
                         dxStrides,
                         wStrides,
                         dyStrides,
                         convStrides,
                         dilations,
                         prePadding,
                         postPadding,
                         alpha,
                         beta,
                         convMode);
    }

    // --- Backward weight gradient (wgrad) ---
    // x and gradY are non-const because MigratableMemory::deviceData() triggers
    // lazy host-to-device synchronization, which mutates internal state.

    // Overload for uniform padding
    template <class XDataType,
              class DwDataType = XDataType,
              class DyDataType = XDataType,
              class ComputeDataType = double>
    static void wgrad(hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
                      hipdnn_data_sdk::utilities::TensorBase<DwDataType>& gradW,
                      hipdnn_data_sdk::utilities::TensorBase<DyDataType>& gradY,
                      const std::vector<int64_t>& convStrides,
                      const std::vector<int64_t>& dilations,
                      const std::vector<int64_t>& padding,
                      double alpha = 1.0,
                      double beta = 0.0,
                      hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode
                      = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION)
    {
        wgrad<XDataType, DwDataType, DyDataType, ComputeDataType>(
            x, gradW, gradY, convStrides, dilations, padding, padding, alpha, beta, convMode);
    }

    template <class XDataType,
              class DwDataType = XDataType,
              class DyDataType = XDataType,
              class ComputeDataType = double>
    static void wgrad(hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
                      hipdnn_data_sdk::utilities::TensorBase<DwDataType>& gradW,
                      hipdnn_data_sdk::utilities::TensorBase<DyDataType>& gradY,
                      const std::vector<int64_t>& convStrides,
                      const std::vector<int64_t>& dilations,
                      const std::vector<int64_t>& prePadding,
                      const std::vector<int64_t>& postPadding,
                      double alpha = 1.0,
                      double beta = 0.0,
                      hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode
                      = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION)
    {
        wgradWithDefines(
            detail::buildConvDefines<XDataType, DwDataType, DyDataType, ComputeDataType>(),
            x.memory().deviceData(),
            gradW.memory().deviceData(),
            gradY.memory().deviceData(),
            x.dims(),
            gradW.dims(),
            gradY.dims(),
            x.strides(),
            gradW.strides(),
            gradY.strides(),
            convStrides,
            dilations,
            prePadding,
            postPadding,
            alpha,
            beta,
            convMode);

        gradW.memory().markDeviceModified();
    }

    // Raw device pointers with run-time data types: dw has type dwType, dy has type dyType. The
    // kernel is compiled by HipRTC for this type combination the first time it is launched and
    // cached after that; a compile failure throws.
    static void wgrad(hipdnn_flatbuffers_sdk::data_objects::DataType xType,
                      hipdnn_flatbuffers_sdk::data_objects::DataType dwType,
                      hipdnn_flatbuffers_sdk::data_objects::DataType dyType,
                      hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                      const void* xPtr,
                      void* dwPtr,
                      const void* dyPtr,
                      const std::vector<int64_t>& xDims,
                      const std::vector<int64_t>& dwDims,
                      const std::vector<int64_t>& dyDims,
                      const std::vector<int64_t>& xStrides,
                      const std::vector<int64_t>& dwStrides,
                      const std::vector<int64_t>& dyStrides,
                      const std::vector<int64_t>& convStrides,
                      const std::vector<int64_t>& dilations,
                      const std::vector<int64_t>& prePadding,
                      const std::vector<int64_t>& postPadding,
                      double alpha = 1.0,
                      double beta = 0.0,
                      hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode
                      = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION)
    {
        wgradWithDefines(detail::buildConvDefines(xType, dwType, dyType, computeType),
                         xPtr,
                         dwPtr,
                         dyPtr,
                         xDims,
                         dwDims,
                         dyDims,
                         xStrides,
                         dwStrides,
                         dyStrides,
                         convStrides,
                         dilations,
                         prePadding,
                         postPadding,
                         alpha,
                         beta,
                         convMode);
    }

private:
    // --- Raw device-pointer fprop (implementation detail) ---

    template <class XDataType,
              class WDataType = XDataType,
              class YDataType = XDataType,
              class ComputeDataType = double>
    static void fprop(const void* xPtr,
                      const void* wPtr,
                      void* yPtr,
                      const std::vector<int64_t>& xDims,
                      const std::vector<int64_t>& wDims,
                      const std::vector<int64_t>& yDims,
                      const std::vector<int64_t>& xStrides,
                      const std::vector<int64_t>& wStrides,
                      const std::vector<int64_t>& yStrides,
                      const std::vector<int64_t>& convStrides,
                      const std::vector<int64_t>& dilations,
                      const std::vector<int64_t>& prePadding,
                      const std::vector<int64_t>& postPadding,
                      double alpha = 1.0,
                      double beta = 0.0,
                      bool useTf32 = false,
                      hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode
                      = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION)
    {
        fpropWithDefines(
            detail::buildConvDefines<XDataType, WDataType, YDataType, ComputeDataType>(useTf32),
            xPtr,
            wPtr,
            yPtr,
            xDims,
            wDims,
            yDims,
            xStrides,
            wStrides,
            yStrides,
            convStrides,
            dilations,
            prePadding,
            postPadding,
            alpha,
            beta,
            convMode);
    }

    static void fpropWithDefines(const std::vector<std::string>& defines,
                                 const void* xPtr,
                                 const void* wPtr,
                                 void* yPtr,
                                 const std::vector<int64_t>& xDims,
                                 const std::vector<int64_t>& wDims,
                                 const std::vector<int64_t>& yDims,
                                 const std::vector<int64_t>& xStrides,
                                 const std::vector<int64_t>& wStrides,
                                 const std::vector<int64_t>& yStrides,
                                 const std::vector<int64_t>& convStrides,
                                 const std::vector<int64_t>& dilations,
                                 const std::vector<int64_t>& prePadding,
                                 const std::vector<int64_t>& postPadding,
                                 double alpha,
                                 double beta,
                                 hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode)
    {
        validateInput(
            xDims, wDims, yDims, convStrides, dilations, prePadding, postPadding, convMode);

        const bool flipFilter
            = (convMode == hipdnn_flatbuffers_sdk::data_objects::ConvMode::CONVOLUTION);
        const auto nDims = xDims.size();

        // Only prePadding is passed to the kernel. Post-padding is implicitly
        // handled by the output tensor dimensions and the kernel's bounds checks.
        if(nDims == 3)
        {
            launchFprop1d(xPtr,
                          wPtr,
                          yPtr,
                          xDims,
                          wDims,
                          yDims,
                          xStrides,
                          wStrides,
                          yStrides,
                          convStrides,
                          dilations,
                          prePadding,
                          defines,
                          alpha,
                          beta,
                          flipFilter);
        }
        else if(nDims == 4)
        {
            launchFprop2d(xPtr,
                          wPtr,
                          yPtr,
                          xDims,
                          wDims,
                          yDims,
                          xStrides,
                          wStrides,
                          yStrides,
                          convStrides,
                          dilations,
                          prePadding,
                          defines,
                          alpha,
                          beta,
                          flipFilter);
        }
        else if(nDims == 5)
        {
            launchFprop3d(xPtr,
                          wPtr,
                          yPtr,
                          xDims,
                          wDims,
                          yDims,
                          xStrides,
                          wStrides,
                          yStrides,
                          convStrides,
                          dilations,
                          prePadding,
                          defines,
                          alpha,
                          beta,
                          flipFilter);
        }
        else
        {
            launchFpropNd(xPtr,
                          wPtr,
                          yPtr,
                          xDims,
                          wDims,
                          yDims,
                          xStrides,
                          wStrides,
                          yStrides,
                          convStrides,
                          dilations,
                          prePadding,
                          defines,
                          alpha,
                          beta,
                          flipFilter);
        }
    }

    // --- Dgrad / wgrad with a prepared define list (implementation detail) ---

    static void dgradWithDefines(const std::vector<std::string>& defines,
                                 void* dxPtr,
                                 const void* wPtr,
                                 const void* dyPtr,
                                 const std::vector<int64_t>& dxDims,
                                 const std::vector<int64_t>& wDims,
                                 const std::vector<int64_t>& dyDims,
                                 const std::vector<int64_t>& dxStrides,
                                 const std::vector<int64_t>& wStrides,
                                 const std::vector<int64_t>& dyStrides,
                                 const std::vector<int64_t>& convStrides,
                                 const std::vector<int64_t>& dilations,
                                 const std::vector<int64_t>& prePadding,
                                 const std::vector<int64_t>& postPadding,
                                 double alpha,
                                 double beta,
                                 hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode)
    {
        validateInput(
            dxDims, wDims, dyDims, convStrides, dilations, prePadding, postPadding, convMode);

        const bool flipFilter
            = (convMode == hipdnn_flatbuffers_sdk::data_objects::ConvMode::CONVOLUTION);
        const auto nDims = dxDims.size();

        // Only prePadding is passed to the kernel. Post-padding is implicitly
        // handled by the output tensor dimensions and the kernel's bounds checks.
        if(nDims == 3)
        {
            launchDgrad1d(dxPtr,
                          wPtr,
                          dyPtr,
                          dxDims,
                          wDims,
                          dyDims,
                          dxStrides,
                          wStrides,
                          dyStrides,
                          convStrides,
                          dilations,
                          prePadding,
                          defines,
                          alpha,
                          beta,
                          flipFilter);
        }
        else if(nDims == 4)
        {
            launchDgrad2d(dxPtr,
                          wPtr,
                          dyPtr,
                          dxDims,
                          wDims,
                          dyDims,
                          dxStrides,
                          wStrides,
                          dyStrides,
                          convStrides,
                          dilations,
                          prePadding,
                          defines,
                          alpha,
                          beta,
                          flipFilter);
        }
        else if(nDims == 5)
        {
            launchDgrad3d(dxPtr,
                          wPtr,
                          dyPtr,
                          dxDims,
                          wDims,
                          dyDims,
                          dxStrides,
                          wStrides,
                          dyStrides,
                          convStrides,
                          dilations,
                          prePadding,
                          defines,
                          alpha,
                          beta,
                          flipFilter);
        }
        else
        {
            launchDgradNd(dxPtr,
                          wPtr,
                          dyPtr,
                          dxDims,
                          wDims,
                          dyDims,
                          dxStrides,
                          wStrides,
                          dyStrides,
                          convStrides,
                          dilations,
                          prePadding,
                          defines,
                          alpha,
                          beta,
                          flipFilter);
        }
    }

    static void wgradWithDefines(const std::vector<std::string>& defines,
                                 const void* xPtr,
                                 void* dwPtr,
                                 const void* dyPtr,
                                 const std::vector<int64_t>& xDims,
                                 const std::vector<int64_t>& dwDims,
                                 const std::vector<int64_t>& dyDims,
                                 const std::vector<int64_t>& xStrides,
                                 const std::vector<int64_t>& dwStrides,
                                 const std::vector<int64_t>& dyStrides,
                                 const std::vector<int64_t>& convStrides,
                                 const std::vector<int64_t>& dilations,
                                 const std::vector<int64_t>& prePadding,
                                 const std::vector<int64_t>& postPadding,
                                 double alpha,
                                 double beta,
                                 hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode)
    {
        validateInput(
            xDims, dwDims, dyDims, convStrides, dilations, prePadding, postPadding, convMode);

        const bool flipFilter
            = (convMode == hipdnn_flatbuffers_sdk::data_objects::ConvMode::CONVOLUTION);
        const auto nDims = xDims.size();

        // Only prePadding is passed to the kernel. Post-padding is implicitly
        // handled by the output tensor dimensions and the kernel's bounds checks.
        if(nDims == 3)
        {
            launchWgrad1d(xPtr,
                          dwPtr,
                          dyPtr,
                          xDims,
                          dwDims,
                          dyDims,
                          xStrides,
                          dwStrides,
                          dyStrides,
                          convStrides,
                          dilations,
                          prePadding,
                          defines,
                          alpha,
                          beta,
                          flipFilter);
        }
        else if(nDims == 4)
        {
            launchWgrad2d(xPtr,
                          dwPtr,
                          dyPtr,
                          xDims,
                          dwDims,
                          dyDims,
                          xStrides,
                          dwStrides,
                          dyStrides,
                          convStrides,
                          dilations,
                          prePadding,
                          defines,
                          alpha,
                          beta,
                          flipFilter);
        }
        else if(nDims == 5)
        {
            launchWgrad3d(xPtr,
                          dwPtr,
                          dyPtr,
                          xDims,
                          dwDims,
                          dyDims,
                          xStrides,
                          dwStrides,
                          dyStrides,
                          convStrides,
                          dilations,
                          prePadding,
                          defines,
                          alpha,
                          beta,
                          flipFilter);
        }
        else
        {
            launchWgradNd(xPtr,
                          dwPtr,
                          dyPtr,
                          xDims,
                          dwDims,
                          dyDims,
                          xStrides,
                          dwStrides,
                          dyStrides,
                          convStrides,
                          dilations,
                          prePadding,
                          defines,
                          alpha,
                          beta,
                          flipFilter);
        }
    }

    // --- Validation ---

    static void validateInput(const std::vector<int64_t>& xDims,
                              const std::vector<int64_t>& wDims,
                              const std::vector<int64_t>& yDims,
                              const std::vector<int64_t>& strides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& prePadding,
                              const std::vector<int64_t>& postPadding,
                              hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode)
    {
        if(!hipdnn_test_sdk::utilities::isSupportedConvMode(convMode))
        {
            throw std::invalid_argument(
                "Unsupported convolution mode (expected CROSS_CORRELATION or CONVOLUTION)");
        }

        hipdnn_test_sdk::utilities::validateConvolutionParams(
            xDims, wDims, yDims, strides, dilations, prePadding, postPadding);
    }

    // --- Kernel launchers (defined in GpuFpReferenceConvolution.cpp) ---

    static void launchFprop1d(const void* xPtr,
                              const void* wPtr,
                              void* yPtr,
                              const std::vector<int64_t>& xDims,
                              const std::vector<int64_t>& wDims,
                              const std::vector<int64_t>& yDims,
                              const std::vector<int64_t>& xTensorStrides,
                              const std::vector<int64_t>& wTensorStrides,
                              const std::vector<int64_t>& yTensorStrides,
                              const std::vector<int64_t>& convStrides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& padding,
                              const std::vector<std::string>& defines,
                              double alpha,
                              double beta,
                              bool flipFilter);

    static void launchFprop2d(const void* xPtr,
                              const void* wPtr,
                              void* yPtr,
                              const std::vector<int64_t>& xDims,
                              const std::vector<int64_t>& wDims,
                              const std::vector<int64_t>& yDims,
                              const std::vector<int64_t>& xTensorStrides,
                              const std::vector<int64_t>& wTensorStrides,
                              const std::vector<int64_t>& yTensorStrides,
                              const std::vector<int64_t>& convStrides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& padding,
                              const std::vector<std::string>& defines,
                              double alpha,
                              double beta,
                              bool flipFilter);

    static void launchFprop3d(const void* xPtr,
                              const void* wPtr,
                              void* yPtr,
                              const std::vector<int64_t>& xDims,
                              const std::vector<int64_t>& wDims,
                              const std::vector<int64_t>& yDims,
                              const std::vector<int64_t>& xTensorStrides,
                              const std::vector<int64_t>& wTensorStrides,
                              const std::vector<int64_t>& yTensorStrides,
                              const std::vector<int64_t>& convStrides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& padding,
                              const std::vector<std::string>& defines,
                              double alpha,
                              double beta,
                              bool flipFilter);

    static void launchFpropNd(const void* xPtr,
                              const void* wPtr,
                              void* yPtr,
                              const std::vector<int64_t>& xDims,
                              const std::vector<int64_t>& wDims,
                              const std::vector<int64_t>& yDims,
                              const std::vector<int64_t>& xTensorStrides,
                              const std::vector<int64_t>& wTensorStrides,
                              const std::vector<int64_t>& yTensorStrides,
                              const std::vector<int64_t>& convStrides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& padding,
                              const std::vector<std::string>& defines,
                              double alpha,
                              double beta,
                              bool flipFilter);

    // --- Dgrad kernel launchers (defined in GpuFpReferenceConvolution.cpp) ---

    static void launchDgrad1d(void* dxPtr,
                              const void* wPtr,
                              const void* dyPtr,
                              const std::vector<int64_t>& dxDims,
                              const std::vector<int64_t>& wDims,
                              const std::vector<int64_t>& dyDims,
                              const std::vector<int64_t>& dxTensorStrides,
                              const std::vector<int64_t>& wTensorStrides,
                              const std::vector<int64_t>& dyTensorStrides,
                              const std::vector<int64_t>& convStrides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& padding,
                              const std::vector<std::string>& defines,
                              double alpha,
                              double beta,
                              bool flipFilter);

    static void launchDgrad2d(void* dxPtr,
                              const void* wPtr,
                              const void* dyPtr,
                              const std::vector<int64_t>& dxDims,
                              const std::vector<int64_t>& wDims,
                              const std::vector<int64_t>& dyDims,
                              const std::vector<int64_t>& dxTensorStrides,
                              const std::vector<int64_t>& wTensorStrides,
                              const std::vector<int64_t>& dyTensorStrides,
                              const std::vector<int64_t>& convStrides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& padding,
                              const std::vector<std::string>& defines,
                              double alpha,
                              double beta,
                              bool flipFilter);

    static void launchDgrad3d(void* dxPtr,
                              const void* wPtr,
                              const void* dyPtr,
                              const std::vector<int64_t>& dxDims,
                              const std::vector<int64_t>& wDims,
                              const std::vector<int64_t>& dyDims,
                              const std::vector<int64_t>& dxTensorStrides,
                              const std::vector<int64_t>& wTensorStrides,
                              const std::vector<int64_t>& dyTensorStrides,
                              const std::vector<int64_t>& convStrides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& padding,
                              const std::vector<std::string>& defines,
                              double alpha,
                              double beta,
                              bool flipFilter);

    static void launchDgradNd(void* dxPtr,
                              const void* wPtr,
                              const void* dyPtr,
                              const std::vector<int64_t>& dxDims,
                              const std::vector<int64_t>& wDims,
                              const std::vector<int64_t>& dyDims,
                              const std::vector<int64_t>& dxTensorStrides,
                              const std::vector<int64_t>& wTensorStrides,
                              const std::vector<int64_t>& dyTensorStrides,
                              const std::vector<int64_t>& convStrides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& padding,
                              const std::vector<std::string>& defines,
                              double alpha,
                              double beta,
                              bool flipFilter);

    // --- Wgrad kernel launchers (defined in GpuFpReferenceConvolution.cpp) ---

    static void launchWgrad1d(const void* xPtr,
                              void* dwPtr,
                              const void* dyPtr,
                              const std::vector<int64_t>& xDims,
                              const std::vector<int64_t>& dwDims,
                              const std::vector<int64_t>& dyDims,
                              const std::vector<int64_t>& xTensorStrides,
                              const std::vector<int64_t>& dwTensorStrides,
                              const std::vector<int64_t>& dyTensorStrides,
                              const std::vector<int64_t>& convStrides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& padding,
                              const std::vector<std::string>& defines,
                              double alpha,
                              double beta,
                              bool flipFilter);

    static void launchWgrad2d(const void* xPtr,
                              void* dwPtr,
                              const void* dyPtr,
                              const std::vector<int64_t>& xDims,
                              const std::vector<int64_t>& dwDims,
                              const std::vector<int64_t>& dyDims,
                              const std::vector<int64_t>& xTensorStrides,
                              const std::vector<int64_t>& dwTensorStrides,
                              const std::vector<int64_t>& dyTensorStrides,
                              const std::vector<int64_t>& convStrides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& padding,
                              const std::vector<std::string>& defines,
                              double alpha,
                              double beta,
                              bool flipFilter);

    static void launchWgrad3d(const void* xPtr,
                              void* dwPtr,
                              const void* dyPtr,
                              const std::vector<int64_t>& xDims,
                              const std::vector<int64_t>& dwDims,
                              const std::vector<int64_t>& dyDims,
                              const std::vector<int64_t>& xTensorStrides,
                              const std::vector<int64_t>& dwTensorStrides,
                              const std::vector<int64_t>& dyTensorStrides,
                              const std::vector<int64_t>& convStrides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& padding,
                              const std::vector<std::string>& defines,
                              double alpha,
                              double beta,
                              bool flipFilter);

    static void launchWgradNd(const void* xPtr,
                              void* dwPtr,
                              const void* dyPtr,
                              const std::vector<int64_t>& xDims,
                              const std::vector<int64_t>& dwDims,
                              const std::vector<int64_t>& dyDims,
                              const std::vector<int64_t>& xTensorStrides,
                              const std::vector<int64_t>& dwTensorStrides,
                              const std::vector<int64_t>& dyTensorStrides,
                              const std::vector<int64_t>& convStrides,
                              const std::vector<int64_t>& dilations,
                              const std::vector<int64_t>& padding,
                              const std::vector<std::string>& defines,
                              double alpha,
                              double beta,
                              bool flipFilter);
};

} // namespace hipdnn_gpu_ref
