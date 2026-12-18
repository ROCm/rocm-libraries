// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "hipdnn-gpu-ref/detail/HipRtcTypeName.hpp"

#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/moe_grouped_matmul_attributes_generated.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace hipdnn_gpu_ref
{

using namespace hipdnn_data_sdk::utilities;

namespace detail
{

inline std::vector<std::string>
    buildMoeGroupedMatmulFwdDefines(hipdnn_flatbuffers_sdk::data_objects::DataType tokenType,
                                    hipdnn_flatbuffers_sdk::data_objects::DataType weightType,
                                    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                                    hipdnn_flatbuffers_sdk::data_objects::DataType computeType)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("TOKEN_TYPE", tokenType));
    defines.emplace_back(typeDefine("WEIGHT_TYPE", weightType));
    defines.emplace_back(typeDefine("OUTPUT_TYPE", outputType));
    defines.emplace_back(typeDefine("COMPUTE_TYPE", computeType));
    return defines;
}

template <typename TokenDataType,
          typename WeightDataType,
          typename OutputDataType,
          typename ComputeDataType>
inline std::vector<std::string> buildMoeGroupedMatmulFwdDefines()
{
    return buildMoeGroupedMatmulFwdDefines(nativeTypeToDataType<TokenDataType>(),
                                           nativeTypeToDataType<WeightDataType>(),
                                           nativeTypeToDataType<OutputDataType>(),
                                           nativeTypeToDataType<ComputeDataType>());
}

inline std::vector<std::string>
    buildMoeGroupedMatmulBwdDefines(hipdnn_flatbuffers_sdk::data_objects::DataType doutputType,
                                    hipdnn_flatbuffers_sdk::data_objects::DataType tokenType,
                                    hipdnn_flatbuffers_sdk::data_objects::DataType dweightType,
                                    hipdnn_flatbuffers_sdk::data_objects::DataType computeType)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("DOUTPUT_TYPE", doutputType));
    defines.emplace_back(typeDefine("TOKEN_TYPE", tokenType));
    defines.emplace_back(typeDefine("DWEIGHT_TYPE", dweightType));
    defines.emplace_back(typeDefine("COMPUTE_TYPE", computeType));
    return defines;
}

template <typename DoutputDataType,
          typename TokenDataType,
          typename DweightDataType,
          typename ComputeDataType>
inline std::vector<std::string> buildMoeGroupedMatmulBwdDefines()
{
    return buildMoeGroupedMatmulBwdDefines(nativeTypeToDataType<DoutputDataType>(),
                                           nativeTypeToDataType<TokenDataType>(),
                                           nativeTypeToDataType<DweightDataType>(),
                                           nativeTypeToDataType<ComputeDataType>());
}

} // namespace detail

class GpuFpReferenceMoeGroupedMatmul
{
public:
    template <class TokenDataType,
              class WeightDataType,
              class OutputDataType,
              class ComputeDataType = float>
    static void forward(TensorBase<TokenDataType>& token,
                        TensorBase<WeightDataType>& weight,
                        TensorBase<int32_t>& firstTokenOffset,
                        TensorBase<OutputDataType>& output,
                        hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode mode,
                        int32_t topK,
                        TensorBase<int32_t>* tokenIndex = nullptr,
                        TensorBase<int32_t>* tokenKs = nullptr)
    {
        static_assert(
            IS_SUPPORTED_DATA_TYPE<TokenDataType>,
            "MoE grouped matmul supports only float, half, bfloat16 and fp8 token types.");
        static_assert(
            IS_SUPPORTED_DATA_TYPE<WeightDataType>,
            "MoE grouped matmul supports only float, half, bfloat16 and fp8 weight types.");
        static_assert(
            IS_SUPPORTED_DATA_TYPE<OutputDataType>,
            "MoE grouped matmul supports only float, half, bfloat16 and fp8 output types.");
        static_assert(
            IS_SUPPORTED_COMPUTE_DATA_TYPE<ComputeDataType>,
            "MoE grouped matmul supports only double, float, half and bfloat16 compute types.");

        validateNoRaggedTensor(token, "token");
        validateNoRaggedTensor(weight, "weight");
        validateNoRaggedTensor(firstTokenOffset, "first_token_offset");
        validateNoRaggedTensor(output, "output");
        if(tokenIndex != nullptr)
        {
            validateNoRaggedTensor(*tokenIndex, "token-index");
        }
        if(tokenKs != nullptr)
        {
            validateNoRaggedTensor(*tokenKs, "token-ks");
        }

        const auto defines = detail::buildMoeGroupedMatmulFwdDefines<TokenDataType,
                                                                     WeightDataType,
                                                                     OutputDataType,
                                                                     ComputeDataType>();

        forwardWithDefines(defines,
                           token.rawDeviceData(),
                           token.dims(),
                           token.strides(),
                           weight.rawDeviceData(),
                           weight.dims(),
                           weight.strides(),
                           firstTokenOffset.rawDeviceData(),
                           firstTokenOffset.dims(),
                           firstTokenOffset.strides(),
                           output.rawDeviceData(),
                           output.dims(),
                           output.strides(),
                           mode,
                           topK,
                           tokenIndex != nullptr ? tokenIndex->rawDeviceData() : nullptr,
                           tokenIndex != nullptr ? tokenIndex->dims() : std::vector<int64_t>{},
                           tokenIndex != nullptr ? tokenIndex->strides() : std::vector<int64_t>{},
                           tokenKs != nullptr ? tokenKs->rawDeviceData() : nullptr,
                           tokenKs != nullptr ? tokenKs->dims() : std::vector<int64_t>{},
                           tokenKs != nullptr ? tokenKs->strides() : std::vector<int64_t>{});

        output.markDeviceModified();
    }

    static void forward(hipdnn_flatbuffers_sdk::data_objects::DataType tokenType,
                        hipdnn_flatbuffers_sdk::data_objects::DataType weightType,
                        hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                        hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                        const void* tokenPtr,
                        const std::vector<int64_t>& tokenDims,
                        const std::vector<int64_t>& tokenStrides,
                        const void* weightPtr,
                        const std::vector<int64_t>& weightDims,
                        const std::vector<int64_t>& weightStrides,
                        const void* firstTokenOffsetPtr,
                        const std::vector<int64_t>& firstTokenOffsetDims,
                        const std::vector<int64_t>& firstTokenOffsetStrides,
                        void* outputPtr,
                        const std::vector<int64_t>& outputDims,
                        const std::vector<int64_t>& outputStrides,
                        hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode mode,
                        int32_t topK,
                        const void* tokenIndexPtr = nullptr,
                        const std::vector<int64_t>& tokenIndexDims = {},
                        const std::vector<int64_t>& tokenIndexStrides = {},
                        const void* tokenKsPtr = nullptr,
                        const std::vector<int64_t>& tokenKsDims = {},
                        const std::vector<int64_t>& tokenKsStrides = {})
    {
        forwardWithDefines(
            detail::buildMoeGroupedMatmulFwdDefines(tokenType, weightType, outputType, computeType),
            tokenPtr,
            tokenDims,
            tokenStrides,
            weightPtr,
            weightDims,
            weightStrides,
            firstTokenOffsetPtr,
            firstTokenOffsetDims,
            firstTokenOffsetStrides,
            outputPtr,
            outputDims,
            outputStrides,
            mode,
            topK,
            tokenIndexPtr,
            tokenIndexDims,
            tokenIndexStrides,
            tokenKsPtr,
            tokenKsDims,
            tokenKsStrides);
    }

    template <class DoutputDataType,
              class TokenDataType,
              class DweightDataType,
              class ComputeDataType = float>
    static void backward(TensorBase<DoutputDataType>& doutput,
                         TensorBase<TokenDataType>& token,
                         TensorBase<int32_t>& firstTokenOffset,
                         TensorBase<DweightDataType>& dweight)
    {
        static_assert(IS_SUPPORTED_DATA_TYPE<DoutputDataType>,
                      "MoE grouped matmul backward supports only float, half, bfloat16 and fp8 "
                      "doutput types.");
        static_assert(
            IS_SUPPORTED_DATA_TYPE<TokenDataType>,
            "MoE grouped matmul backward supports only float, half, bfloat16 and fp8 token types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<DweightDataType>,
                      "MoE grouped matmul backward supports only float, half, bfloat16 and fp8 "
                      "dweight types.");
        static_assert(IS_SUPPORTED_COMPUTE_DATA_TYPE<ComputeDataType>,
                      "MoE grouped matmul backward supports only double, float, half and bfloat16 "
                      "compute types.");

        validateNoRaggedTensor(doutput, "doutput");
        validateNoRaggedTensor(token, "token");
        validateNoRaggedTensor(firstTokenOffset, "first_token_offset");
        validateNoRaggedTensor(dweight, "dweight");

        const auto defines = detail::buildMoeGroupedMatmulBwdDefines<DoutputDataType,
                                                                     TokenDataType,
                                                                     DweightDataType,
                                                                     ComputeDataType>();

        backwardWithDefines(defines,
                            doutput.rawDeviceData(),
                            doutput.dims(),
                            doutput.strides(),
                            token.rawDeviceData(),
                            token.dims(),
                            token.strides(),
                            firstTokenOffset.rawDeviceData(),
                            firstTokenOffset.dims(),
                            firstTokenOffset.strides(),
                            dweight.rawDeviceData(),
                            dweight.dims(),
                            dweight.strides());

        dweight.markDeviceModified();
    }

    static void backward(hipdnn_flatbuffers_sdk::data_objects::DataType doutputType,
                         hipdnn_flatbuffers_sdk::data_objects::DataType tokenType,
                         hipdnn_flatbuffers_sdk::data_objects::DataType dweightType,
                         hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                         const void* doutputPtr,
                         const std::vector<int64_t>& doutputDims,
                         const std::vector<int64_t>& doutputStrides,
                         const void* tokenPtr,
                         const std::vector<int64_t>& tokenDims,
                         const std::vector<int64_t>& tokenStrides,
                         const void* firstTokenOffsetPtr,
                         const std::vector<int64_t>& firstTokenOffsetDims,
                         const std::vector<int64_t>& firstTokenOffsetStrides,
                         void* dweightPtr,
                         const std::vector<int64_t>& dweightDims,
                         const std::vector<int64_t>& dweightStrides)
    {
        backwardWithDefines(detail::buildMoeGroupedMatmulBwdDefines(
                                doutputType, tokenType, dweightType, computeType),
                            doutputPtr,
                            doutputDims,
                            doutputStrides,
                            tokenPtr,
                            tokenDims,
                            tokenStrides,
                            firstTokenOffsetPtr,
                            firstTokenOffsetDims,
                            firstTokenOffsetStrides,
                            dweightPtr,
                            dweightDims,
                            dweightStrides);
    }

private:
    template <class T>
    static constexpr bool IS_SUPPORTED_DATA_TYPE
        = std::is_same_v<T, float> || std::is_same_v<T, hipdnn_data_sdk::types::half>
          || std::is_same_v<T, hipdnn_data_sdk::types::bfloat16>
          || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e4m3>
          || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e5m2>
          || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e4m3_fnuz>
          || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e5m2_fnuz>;

    template <class T>
    static constexpr bool IS_SUPPORTED_COMPUTE_DATA_TYPE
        = std::is_same_v<T, double> || std::is_same_v<T, float>
          || std::is_same_v<T, hipdnn_data_sdk::types::half>
          || std::is_same_v<T, hipdnn_data_sdk::types::bfloat16>;

    static void validateNoRaggedTensor(const ITensor& tensor, const char* name)
    {
        if(tensor.raggedIterationInfo().has_value())
        {
            throw std::runtime_error(std::string("GpuFpReferenceMoeGroupedMatmul: ragged ") + name
                                     + " tensor is not supported");
        }
    }

    static void forwardWithDefines(const std::vector<std::string>& defines,
                                   const void* tokenPtr,
                                   const std::vector<int64_t>& tokenDims,
                                   const std::vector<int64_t>& tokenStrides,
                                   const void* weightPtr,
                                   const std::vector<int64_t>& weightDims,
                                   const std::vector<int64_t>& weightStrides,
                                   const void* firstTokenOffsetPtr,
                                   const std::vector<int64_t>& firstTokenOffsetDims,
                                   const std::vector<int64_t>& firstTokenOffsetStrides,
                                   void* outputPtr,
                                   const std::vector<int64_t>& outputDims,
                                   const std::vector<int64_t>& outputStrides,
                                   hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode mode,
                                   int32_t topK,
                                   const void* tokenIndexPtr,
                                   const std::vector<int64_t>& tokenIndexDims,
                                   const std::vector<int64_t>& tokenIndexStrides,
                                   const void* tokenKsPtr,
                                   const std::vector<int64_t>& tokenKsDims,
                                   const std::vector<int64_t>& tokenKsStrides);

    static void backwardWithDefines(const std::vector<std::string>& defines,
                                    const void* doutputPtr,
                                    const std::vector<int64_t>& doutputDims,
                                    const std::vector<int64_t>& doutputStrides,
                                    const void* tokenPtr,
                                    const std::vector<int64_t>& tokenDims,
                                    const std::vector<int64_t>& tokenStrides,
                                    const void* firstTokenOffsetPtr,
                                    const std::vector<int64_t>& firstTokenOffsetDims,
                                    const std::vector<int64_t>& firstTokenOffsetStrides,
                                    void* dweightPtr,
                                    const std::vector<int64_t>& dweightDims,
                                    const std::vector<int64_t>& dweightStrides);
};

} // namespace hipdnn_gpu_ref
