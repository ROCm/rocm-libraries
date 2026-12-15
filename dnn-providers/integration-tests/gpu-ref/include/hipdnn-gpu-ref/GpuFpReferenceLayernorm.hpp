// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "hipdnn-gpu-ref/detail/HipRtcTypeName.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace hipdnn_gpu_ref
{

using namespace hipdnn_data_sdk::utilities;

namespace detail
{

inline bool hasValidLayernormDimsAndStrides(const std::vector<int64_t>* dims,
                                            const std::vector<int64_t>* strides)
{
    if(dims == nullptr || strides == nullptr || dims->empty() || dims->size() != strides->size())
    {
        return false;
    }
    return std::all_of(dims->begin(), dims->end(), [](int64_t d) { return d > 0; });
}

inline bool isValidLayernormAffineDims(const std::vector<int64_t>& xDims,
                                       const std::vector<int64_t>& affineDims,
                                       int64_t normalizedDimCount)
{
    const auto normCount = static_cast<std::ptrdiff_t>(normalizedDimCount);
    if(static_cast<std::ptrdiff_t>(affineDims.size()) < normCount)
    {
        return false;
    }
    if(!std::equal(affineDims.end() - normCount, affineDims.end(), xDims.end() - normCount))
    {
        return false;
    }
    return std::all_of(
        affineDims.begin(), affineDims.end() - normCount, [](int64_t d) { return d == 1; });
}

inline bool isValidLayernormStatDims(const std::vector<int64_t>& xDims,
                                     const std::vector<int64_t>& statDims,
                                     int64_t normalizedDimCount)
{
    const auto batchCount = static_cast<std::ptrdiff_t>(xDims.size())
                            - static_cast<std::ptrdiff_t>(normalizedDimCount);
    if(statDims.empty() || static_cast<std::ptrdiff_t>(statDims.size()) < batchCount)
    {
        return false;
    }
    if(!std::equal(xDims.begin(), xDims.begin() + batchCount, statDims.begin()))
    {
        return false;
    }
    return std::all_of(
        statDims.begin() + batchCount, statDims.end(), [](int64_t d) { return d == 1; });
}

/// The bytes of one accumulation-type element, for the backward workspace.
inline size_t layernormComputeTypeBytes(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(type)
    {
    case DataType::DOUBLE:
    case DataType::FLOAT:
        return sizeof(double);
    case DataType::HALF:
    case DataType::BFLOAT16:
        return sizeof(uint16_t);
    default:
        throw std::invalid_argument(std::string("Layernorm cannot compute in data type ")
                                    + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(type));
    }
}

/// The kernel defines from HipRTC type names. dxType is the backward kernel's dx type; null for
/// the forward kernel, which has no dx.
inline std::vector<std::string> layernormDefines(const char* xType,
                                                 const char* yType,
                                                 const char* scaleBiasType,
                                                 const char* meanRstdType,
                                                 const char* computeType,
                                                 const char* dxType,
                                                 unsigned int localSize)
{
    std::vector<std::string> defines;
    defines.emplace_back(std::string("-DX_TYPE=") + xType);
    defines.emplace_back(std::string("-DY_TYPE=") + yType);
    if(dxType != nullptr)
    {
        defines.emplace_back(std::string("-DDX_TYPE=") + dxType);
    }
    defines.emplace_back(std::string("-DSCALE_BIAS_TYPE=") + scaleBiasType);
    defines.emplace_back(std::string("-DMEAN_RSTD_TYPE=") + meanRstdType);
    defines.emplace_back(std::string("-DCOMPUTE_TYPE=") + computeType);
    defines.emplace_back(std::string("-DLOCAL_SIZE=") + std::to_string(localSize));
    return defines;
}

template <typename XDataType,
          typename YDataType,
          typename ScaleBiasDataType,
          typename MeanRstdDataType,
          typename ComputeDataType,
          unsigned int LocalSize>
inline std::vector<std::string> buildLayernormDefines()
{
    return layernormDefines(HipRtcTypeName<XDataType>::VALUE,
                            HipRtcTypeName<YDataType>::VALUE,
                            HipRtcTypeName<ScaleBiasDataType>::VALUE,
                            HipRtcTypeName<MeanRstdDataType>::VALUE,
                            HipRtcTypeName<ComputeDataType>::VALUE,
                            nullptr,
                            LocalSize);
}

// The backward kernel's defines; dx has the type of x.
template <typename XDataType,
          typename YDataType,
          typename ScaleBiasDataType,
          typename MeanRstdDataType,
          typename ComputeDataType,
          unsigned int LocalSize>
inline std::vector<std::string> buildLayernormBwdDefines()
{
    return layernormDefines(HipRtcTypeName<XDataType>::VALUE,
                            HipRtcTypeName<YDataType>::VALUE,
                            HipRtcTypeName<ScaleBiasDataType>::VALUE,
                            HipRtcTypeName<MeanRstdDataType>::VALUE,
                            HipRtcTypeName<ComputeDataType>::VALUE,
                            HipRtcTypeName<XDataType>::VALUE,
                            LocalSize);
}

} // namespace detail

class GpuFpReferenceLayernorm
{
public:
    static constexpr unsigned int LOCAL_SIZE = 1024;

    // Layernorm forward propagation
    template <typename XDataType,
              typename ScaleBiasDataType,
              typename YDataType = XDataType,
              typename MeanRstdDataType = ScaleBiasDataType,
              typename ComputeDataType = float>
    static void fprop(TensorBase<XDataType>& x,
                      TensorBase<ScaleBiasDataType>* scale,
                      TensorBase<ScaleBiasDataType>* bias,
                      TensorBase<YDataType>& y,
                      const double epsilon,
                      const int64_t normalizedDimCount,
                      TensorBase<MeanRstdDataType>* mean = nullptr,
                      TensorBase<MeanRstdDataType>* rstd = nullptr)
    {
        validateFwd(x, scale, bias, y, normalizedDimCount, mean, rstd);

        const auto defines = detail::buildLayernormDefines<XDataType,
                                                           YDataType,
                                                           ScaleBiasDataType,
                                                           MeanRstdDataType,
                                                           ComputeDataType,
                                                           LOCAL_SIZE>();

        static const std::vector<int64_t> s_emptyStrides;
        launchFprop(x.rawDeviceData(),
                    x.dims(),
                    x.strides(),
                    scale == nullptr ? nullptr : scale->rawDeviceData(),
                    scale == nullptr ? s_emptyStrides : scale->strides(),
                    bias == nullptr ? nullptr : bias->rawDeviceData(),
                    bias == nullptr ? s_emptyStrides : bias->strides(),
                    y.rawDeviceData(),
                    y.strides(),
                    mean == nullptr ? nullptr : mean->rawDeviceData(),
                    mean == nullptr ? s_emptyStrides : mean->strides(),
                    rstd == nullptr ? nullptr : rstd->rawDeviceData(),
                    rstd == nullptr ? s_emptyStrides : rstd->strides(),
                    normalizedDimCount,
                    defines,
                    LOCAL_SIZE,
                    epsilon);

        y.markDeviceModified();
        if(mean != nullptr)
        {
            mean->markDeviceModified();
        }
        if(rstd != nullptr)
        {
            rstd->markDeviceModified();
        }
    }

    // Layernorm backward propagation
    template <typename YDataType,
              typename ScaleBiasDataType,
              typename XDataType = YDataType,
              typename MeanRstdDataType = ScaleBiasDataType,
              typename ComputeDataType = float>
    static void bprop(TensorBase<YDataType>& dy,
                      TensorBase<XDataType>& x,
                      TensorBase<ScaleBiasDataType>& scale,
                      TensorBase<XDataType>& dx,
                      TensorBase<ScaleBiasDataType>& dscale,
                      TensorBase<ScaleBiasDataType>& dbias,
                      const double epsilon,
                      TensorBase<MeanRstdDataType>* mean,
                      TensorBase<MeanRstdDataType>* rstd,
                      const int64_t normalizedDimCount)
    {
        validateBwd(dy, x, scale, dx, dscale, dbias, mean, rstd, normalizedDimCount);

        const auto defines = detail::buildLayernormBwdDefines<XDataType,
                                                              YDataType,
                                                              ScaleBiasDataType,
                                                              MeanRstdDataType,
                                                              ComputeDataType,
                                                              LOCAL_SIZE>();

        using WorkspaceElemType = std::conditional_t<std::is_same_v<ComputeDataType, float>
                                                         || std::is_same_v<ComputeDataType, double>,
                                                     double,
                                                     ComputeDataType>;

        std::shared_ptr<Workspace<>> workspace;
        if(mean == nullptr || rstd == nullptr)
        {
            const int64_t batchCount = computeBatchCount(dy.dims(), normalizedDimCount);
            const int64_t workspaceSize = 2 * batchCount;
            workspace = std::make_shared<Workspace<>>(sizeof(WorkspaceElemType)
                                                      * static_cast<size_t>(workspaceSize));
        }

        static const std::vector<int64_t> s_emptyStrides;
        launchBprop(dy.rawDeviceData(),
                    dy.dims(),
                    dy.strides(),
                    x.rawDeviceData(),
                    x.strides(),
                    scale.rawDeviceData(),
                    scale.strides(),
                    dx.rawDeviceData(),
                    dx.strides(),
                    dscale.rawDeviceData(),
                    dscale.strides(),
                    dbias.rawDeviceData(),
                    dbias.strides(),
                    mean == nullptr ? nullptr : mean->rawDeviceData(),
                    mean == nullptr ? s_emptyStrides : mean->strides(),
                    rstd == nullptr ? nullptr : rstd->rawDeviceData(),
                    rstd == nullptr ? s_emptyStrides : rstd->strides(),
                    mean == nullptr || rstd == nullptr ? workspace->get() : nullptr,
                    normalizedDimCount,
                    defines,
                    LOCAL_SIZE,
                    epsilon);

        dx.markDeviceModified();
        dscale.markDeviceModified();
        dbias.markDeviceModified();
    }

    /// One tensor of a launch with run-time data types: its data type, device pointer and layout.
    struct Operand
    {
        hipdnn_flatbuffers_sdk::data_objects::DataType type;
        void* data;
        const std::vector<int64_t>* dims;
        const std::vector<int64_t>* strides;
    };

    /// Layernorm forward propagation with the data types read at run time. The kernel is
    /// compiled by HipRTC for this type combination the first time it is launched and cached
    /// after that; a compile failure throws. scale and bias share one type, and mean and rstd,
    /// when given, are of meanRstdType (the kernel needs the type even when they are absent).
    static void fprop(const Operand& x,
                      const Operand& scale,
                      const Operand& bias,
                      const Operand& y,
                      const Operand* mean,
                      const Operand* rstd,
                      const hipdnn_flatbuffers_sdk::data_objects::DataType meanRstdType,
                      const hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                      const double epsilon,
                      const int64_t normalizedDimCount)
    {
        requireSameType("bias", bias, scale.type);
        requireType("mean", mean, meanRstdType);
        requireType("rstd", rstd, meanRstdType);

        std::vector<TensorProps> ioTensorProps;
        ioTensorProps.emplace_back("x", x.dims, x.strides);
        ioTensorProps.emplace_back("y", y.dims, y.strides);
        std::vector<TensorProps> affineTensorProps;
        affineTensorProps.emplace_back("scale", scale.dims, scale.strides);
        affineTensorProps.emplace_back("bias", bias.dims, bias.strides);
        std::vector<TensorProps> statTensorProps;
        if(mean != nullptr)
        {
            statTensorProps.emplace_back("mean", mean->dims, mean->strides);
        }
        if(rstd != nullptr)
        {
            statTensorProps.emplace_back("rstd", rstd->dims, rstd->strides);
        }
        validateConsistentDimensions(
            ioTensorProps, affineTensorProps, statTensorProps, normalizedDimCount);

        const auto defines = detail::layernormDefines(detail::hipRtcTypeName(x.type),
                                                      detail::hipRtcTypeName(y.type),
                                                      detail::hipRtcTypeName(scale.type),
                                                      detail::hipRtcTypeName(meanRstdType),
                                                      detail::hipRtcTypeName(computeType),
                                                      nullptr,
                                                      LOCAL_SIZE);

        static const std::vector<int64_t> s_emptyStrides;
        launchFprop(x.data,
                    *x.dims,
                    *x.strides,
                    scale.data,
                    *scale.strides,
                    bias.data,
                    *bias.strides,
                    y.data,
                    *y.strides,
                    mean == nullptr ? nullptr : mean->data,
                    mean == nullptr ? s_emptyStrides : *mean->strides,
                    rstd == nullptr ? nullptr : rstd->data,
                    rstd == nullptr ? s_emptyStrides : *rstd->strides,
                    normalizedDimCount,
                    defines,
                    LOCAL_SIZE,
                    epsilon);
    }

    /// Layernorm backward propagation with the data types read at run time; see fprop above.
    /// dy, x and dx are of independent types; scale, dscale and dbias share one type.
    static void bprop(const Operand& dy,
                      const Operand& x,
                      const Operand& scale,
                      const Operand& dx,
                      const Operand& dscale,
                      const Operand& dbias,
                      const Operand* mean,
                      const Operand* rstd,
                      const hipdnn_flatbuffers_sdk::data_objects::DataType meanRstdType,
                      const hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                      const double epsilon,
                      const int64_t normalizedDimCount)
    {
        requireSameType("dscale", dscale, scale.type);
        requireSameType("dbias", dbias, scale.type);
        requireType("mean", mean, meanRstdType);
        requireType("rstd", rstd, meanRstdType);

        std::vector<TensorProps> ioTensorProps;
        ioTensorProps.emplace_back("dy", dy.dims, dy.strides);
        ioTensorProps.emplace_back("x", x.dims, x.strides);
        ioTensorProps.emplace_back("dx", dx.dims, dx.strides);
        std::vector<TensorProps> affineTensorProps;
        affineTensorProps.emplace_back("scale", scale.dims, scale.strides);
        affineTensorProps.emplace_back("dscale", dscale.dims, dscale.strides);
        affineTensorProps.emplace_back("dbias", dbias.dims, dbias.strides);
        std::vector<TensorProps> statTensorProps;
        if(mean != nullptr)
        {
            statTensorProps.emplace_back("mean", mean->dims, mean->strides);
        }
        if(rstd != nullptr)
        {
            statTensorProps.emplace_back("rstd", rstd->dims, rstd->strides);
        }
        validateConsistentDimensions(
            ioTensorProps, affineTensorProps, statTensorProps, normalizedDimCount);

        const auto defines = detail::layernormDefines(detail::hipRtcTypeName(x.type),
                                                      detail::hipRtcTypeName(dy.type),
                                                      detail::hipRtcTypeName(scale.type),
                                                      detail::hipRtcTypeName(meanRstdType),
                                                      detail::hipRtcTypeName(computeType),
                                                      detail::hipRtcTypeName(dx.type),
                                                      LOCAL_SIZE);

        std::shared_ptr<Workspace<>> workspace;
        if(mean == nullptr || rstd == nullptr)
        {
            const int64_t batchCount = computeBatchCount(*dy.dims, normalizedDimCount);
            const int64_t workspaceSize = 2 * batchCount;
            workspace = std::make_shared<Workspace<>>(detail::layernormComputeTypeBytes(computeType)
                                                      * static_cast<size_t>(workspaceSize));
        }

        static const std::vector<int64_t> s_emptyStrides;
        launchBprop(dy.data,
                    *dy.dims,
                    *dy.strides,
                    x.data,
                    *x.strides,
                    scale.data,
                    *scale.strides,
                    dx.data,
                    *dx.strides,
                    dscale.data,
                    *dscale.strides,
                    dbias.data,
                    *dbias.strides,
                    mean == nullptr ? nullptr : mean->data,
                    mean == nullptr ? s_emptyStrides : *mean->strides,
                    rstd == nullptr ? nullptr : rstd->data,
                    rstd == nullptr ? s_emptyStrides : *rstd->strides,
                    mean == nullptr || rstd == nullptr ? workspace->get() : nullptr,
                    normalizedDimCount,
                    defines,
                    LOCAL_SIZE,
                    epsilon);
    }

private:
    // --- Validators ---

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

    static int64_t computeBatchCount(const std::vector<int64_t>& dims, int64_t normalizedDimCount)
    {
        const size_t batchDimCount = dims.size() - static_cast<size_t>(normalizedDimCount);
        int64_t batchCount = 1;
        for(size_t i = 0; i < batchDimCount; ++i)
        {
            batchCount *= dims[i];
        }
        return batchCount;
    }

    // The kernels take one type for a group of tensors (scale/bias, mean/rstd), so a launch whose
    // operands disagree would read them wrongly.
    static void requireSameType(const char* name,
                                const Operand& operand,
                                const hipdnn_flatbuffers_sdk::data_objects::DataType type)
    {
        if(operand.type != type)
        {
            throw std::invalid_argument(
                std::string("Layernorm requires ") + name + " to have the data type "
                + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(type) + ".");
        }
    }

    static void requireType(const char* name,
                            const Operand* operand,
                            const hipdnn_flatbuffers_sdk::data_objects::DataType type)
    {
        if(operand != nullptr)
        {
            requireSameType(name, *operand, type);
        }
    }

    template <class T>
    static constexpr bool IS_SUPPORTED_DATA_TYPE
        = std::is_same_v<T, float> || std::is_same_v<T, hipdnn_data_sdk::types::half>
          || std::is_same_v<T, hipdnn_data_sdk::types::bfloat16>;

    template <class T>
    static constexpr bool IS_SUPPORTED_COMPUTE_DATA_TYPE
        = std::is_same_v<T, double> || std::is_same_v<T, float>
          || std::is_same_v<T, hipdnn_data_sdk::types::half>
          || std::is_same_v<T, hipdnn_data_sdk::types::bfloat16>;

    static void validateConsistentDimensions(const std::vector<TensorProps>& ioTensorProps,
                                             const std::vector<TensorProps>& affineTensorProps,
                                             const std::vector<TensorProps>& statTensorProps,
                                             const int64_t normalizedDimCount)
    {
        const TensorProps* refTensorProps = nullptr;
        for(const auto& props : ioTensorProps)
        {
            if(props.dims != nullptr)
            {
                refTensorProps = &props;
                break;
            }
        }
        if(refTensorProps == nullptr)
        {
            throw std::runtime_error("At least one input tensor is needed for validation.");
        }

        if(!detail::hasValidLayernormDimsAndStrides(refTensorProps->dims, refTensorProps->strides))
        {
            throw std::invalid_argument(
                "Layernorm requires " + refTensorProps->name
                + " tensor to have rank >= 1, positive dimensions, and matching strides.");
        }

        const auto nDims = refTensorProps->dims->size();
        if(normalizedDimCount < 1 || normalizedDimCount > static_cast<int64_t>(nDims))
        {
            throw std::invalid_argument(
                "Layernorm requires normalizedDimCount to be between 1 and tensor rank.");
        }

        // Validate all I/O tensors have matching dims and valid strides
        for(const auto& [name, dims, strides] : ioTensorProps)
        {
            if(dims == nullptr)
            {
                continue;
            }
            if(!detail::hasValidLayernormDimsAndStrides(dims, strides))
            {
                throw std::invalid_argument("Layernorm requires " + name
                                            + " tensor to have positive dimensions and valid "
                                              "strides.");
            }
            if(dims->size() != nDims)
            {
                throw std::invalid_argument("Layernorm requires " + name
                                            + " tensor rank to be equal to " + refTensorProps->name
                                            + " tensor rank.");
            }
            if(*dims != *refTensorProps->dims)
            {
                throw std::invalid_argument("Layernorm requires " + name + " and "
                                            + refTensorProps->name
                                            + " tensors to have the same shape.");
            }
        }

        // Find the first available affine tensor to use as the shape reference for the rest
        const TensorProps* refAffineTensorProps = nullptr;
        for(const auto& props : affineTensorProps)
        {
            if(props.dims != nullptr)
            {
                if(!detail::hasValidLayernormDimsAndStrides(props.dims, props.strides))
                {
                    throw std::invalid_argument("Layernorm requires " + props.name
                                                + " tensor to have positive dimensions and valid "
                                                  "strides.");
                }
                if(refAffineTensorProps == nullptr)
                {
                    refAffineTensorProps = &props;
                }
            }
        }

        if(refAffineTensorProps != nullptr)
        {
            for(const auto& [name, dims, strides] : affineTensorProps)
            {
                if(dims == nullptr || dims == refAffineTensorProps->dims)
                {
                    continue;
                }
                if(*dims != *refAffineTensorProps->dims)
                {
                    throw std::invalid_argument("Layernorm requires " + name + " and "
                                                + refAffineTensorProps->name
                                                + " tensors to have the same shape.");
                }
            }

            if(!detail::isValidLayernormAffineDims(
                   *refTensorProps->dims, *refAffineTensorProps->dims, normalizedDimCount))
            {
                throw std::invalid_argument(
                    "Layernorm requires affine tensors to have the trailing normalizedDimCount "
                    "dims of "
                    + refTensorProps->name + ", optionally preceded by 1s.");
            }
        }

        // Find the first available stat tensor to use as the shape reference for the rest
        const TensorProps* refStatTensorProps = nullptr;
        for(const auto& props : statTensorProps)
        {
            if(props.dims != nullptr)
            {
                if(!detail::hasValidLayernormDimsAndStrides(props.dims, props.strides))
                {
                    throw std::invalid_argument("Layernorm requires " + props.name
                                                + " tensor to have positive dimensions and valid "
                                                  "strides.");
                }
                if(refStatTensorProps == nullptr)
                {
                    refStatTensorProps = &props;
                }
            }
        }

        if(refStatTensorProps != nullptr)
        {
            for(const auto& [name, dims, strides] : statTensorProps)
            {
                if(dims == nullptr || dims == refStatTensorProps->dims)
                {
                    continue;
                }
                if(*dims != *refStatTensorProps->dims)
                {
                    throw std::invalid_argument("Layernorm requires " + name + " and "
                                                + refStatTensorProps->name
                                                + " tensors to have the same shape.");
                }
            }

            if(!detail::isValidLayernormStatDims(
                   *refTensorProps->dims, *refStatTensorProps->dims, normalizedDimCount))
            {
                throw std::invalid_argument(
                    "Layernorm requires stat tensors to have the leading batch dims of "
                    + refTensorProps->name + ", optionally followed by 1s.");
            }
        }
    }

    template <typename XDataType,
              typename YDataType,
              typename ScaleBiasDataType,
              typename MeanRstdDataType>
    static void validateFwd(const TensorBase<XDataType>& x,
                            const TensorBase<ScaleBiasDataType>* scale,
                            const TensorBase<ScaleBiasDataType>* bias,
                            TensorBase<YDataType>& y,
                            const int64_t normalizedDimCount,
                            TensorBase<MeanRstdDataType>* mean,
                            TensorBase<MeanRstdDataType>* rstd)
    {
        const auto& xDims = x.dims();
        const auto* scaleDims = scale != nullptr ? &scale->dims() : nullptr;
        const auto* biasDims = bias != nullptr ? &bias->dims() : nullptr;
        const auto& yDims = y.dims();
        const auto* meanDims = mean != nullptr ? &mean->dims() : nullptr;
        const auto* rstdDims = rstd != nullptr ? &rstd->dims() : nullptr;

        // Validate tensor dimensions
        std::vector<TensorProps> ioTensorProps;
        ioTensorProps.emplace_back("x", &xDims, &x.strides());
        ioTensorProps.emplace_back("y", &yDims, &y.strides());

        std::vector<TensorProps> affineTensorProps;
        if(scaleDims != nullptr)
        {
            affineTensorProps.emplace_back("scale", scaleDims, &scale->strides());
        }
        if(biasDims != nullptr)
        {
            affineTensorProps.emplace_back("bias", biasDims, &bias->strides());
        }

        std::vector<TensorProps> statTensorProps;
        if(meanDims != nullptr)
        {
            statTensorProps.emplace_back("mean", meanDims, &mean->strides());
        }
        if(rstdDims != nullptr)
        {
            statTensorProps.emplace_back("rstd", rstdDims, &rstd->strides());
        }

        validateConsistentDimensions(
            ioTensorProps, affineTensorProps, statTensorProps, normalizedDimCount);

        // Validate data types
        static_assert(IS_SUPPORTED_DATA_TYPE<XDataType>,
                      "Layernorm forward supports only float, half, and bfloat16 x data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<YDataType>,
                      "Layernorm forward supports only float, half, and bfloat16 y data types.");
        static_assert(
            IS_SUPPORTED_DATA_TYPE<ScaleBiasDataType>,
            "Layernorm forward supports only float, half, and bfloat16 scale/bias data types.");
        static_assert(IS_SUPPORTED_COMPUTE_DATA_TYPE<MeanRstdDataType>,
                      "Layernorm forward supports only double, float, half, and bfloat16 mean/rstd "
                      "data types.");
    }

    template <typename XDataType,
              typename YDataType,
              typename ScaleBiasDataType,
              typename MeanRstdDataType>
    static void validateBwd(const TensorBase<YDataType>& dy,
                            const TensorBase<XDataType>& x,
                            const TensorBase<ScaleBiasDataType>& scale,
                            TensorBase<XDataType>& dx,
                            TensorBase<ScaleBiasDataType>& dscale,
                            TensorBase<ScaleBiasDataType>& dbias,
                            TensorBase<MeanRstdDataType>* mean,
                            TensorBase<MeanRstdDataType>* rstd,
                            const int64_t normalizedDimCount)
    {
        const auto& dyDims = dy.dims();
        const auto& xDims = x.dims();
        const auto& scaleDims = scale.dims();
        const auto& dxDims = dx.dims();
        const auto& dscaleDims = dscale.dims();
        const auto& dbiasDims = dbias.dims();
        const auto* meanDims = mean != nullptr ? &mean->dims() : nullptr;
        const auto* rstdDims = rstd != nullptr ? &rstd->dims() : nullptr;

        // Validate tensor dimensions
        std::vector<TensorProps> ioTensorProps;
        ioTensorProps.emplace_back("dy", &dyDims, &dy.strides());
        ioTensorProps.emplace_back("x", &xDims, &x.strides());
        ioTensorProps.emplace_back("dx", &dxDims, &dx.strides());

        std::vector<TensorProps> affineTensorProps;
        affineTensorProps.emplace_back("scale", &scaleDims, &scale.strides());
        affineTensorProps.emplace_back("dscale", &dscaleDims, &dscale.strides());
        affineTensorProps.emplace_back("dbias", &dbiasDims, &dbias.strides());

        std::vector<TensorProps> statTensorProps;
        if(meanDims != nullptr)
        {
            statTensorProps.emplace_back("mean", meanDims, &mean->strides());
        }
        if(rstdDims != nullptr)
        {
            statTensorProps.emplace_back("rstd", rstdDims, &rstd->strides());
        }

        validateConsistentDimensions(
            ioTensorProps, affineTensorProps, statTensorProps, normalizedDimCount);

        // Validate data types
        static_assert(IS_SUPPORTED_DATA_TYPE<XDataType>,
                      "Layernorm backward supports only float, half, and bfloat16 x data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<YDataType>,
                      "Layernorm backward supports only float, half, and bfloat16 y data types.");
        static_assert(
            IS_SUPPORTED_DATA_TYPE<ScaleBiasDataType>,
            "Layernorm backward supports only float, half, and bfloat16 scale/bias data types.");
        static_assert(
            IS_SUPPORTED_COMPUTE_DATA_TYPE<MeanRstdDataType>,
            "Layernorm backward supports only double, float, half, and bfloat16 mean/rstd "
            "data types.");
    }

    // --- Kernel launchers (defined in GpuFpReferenceLayernorm.cpp) ---

    static void launchFprop(const void* xPtr,
                            const std::vector<int64_t>& xDims,
                            const std::vector<int64_t>& xStrides,
                            const void* scalePtr,
                            const std::vector<int64_t>& scaleStrides,
                            const void* biasPtr,
                            const std::vector<int64_t>& biasStrides,
                            void* yPtr,
                            const std::vector<int64_t>& yStrides,
                            void* meanPtr,
                            const std::vector<int64_t>& meanStrides,
                            void* rstdPtr,
                            const std::vector<int64_t>& rstdStrides,
                            int64_t normalizedDimCount,
                            const std::vector<std::string>& defines,
                            int64_t localSize,
                            double epsilon = 1e-5);

    static void launchBprop(const void* dyPtr,
                            const std::vector<int64_t>& dyDims,
                            const std::vector<int64_t>& dyStrides,
                            const void* xPtr,
                            const std::vector<int64_t>& xStrides,
                            const void* scalePtr,
                            const std::vector<int64_t>& scaleStrides,
                            void* dxPtr,
                            const std::vector<int64_t>& dxStrides,
                            void* dscalePtr,
                            const std::vector<int64_t>& dscaleStrides,
                            void* dbiasPtr,
                            const std::vector<int64_t>& dbiasStrides,
                            const void* meanPtr,
                            const std::vector<int64_t>& meanStrides,
                            const void* rstdPtr,
                            const std::vector<int64_t>& rstdStrides,
                            void* workspace,
                            int64_t normalizedDimCount,
                            const std::vector<std::string>& defines,
                            int64_t localSize,
                            double epsilon = 1e-5);
};

} // namespace hipdnn_gpu_ref
