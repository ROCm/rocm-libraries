// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn-gpu-ref/GpuFpReferenceMoeGroupedMatmul.hpp>
#include <hipdnn_data_sdk/utilities/MigratableMemory.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/MoeGroupedMatmulValidation.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>

#include "hipdnn-gpu-ref/detail/GpuRefHipError.hpp"
#include "hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp"
#include <hipdnn-gpu-ref/detail/GpuRefLaunch.hpp>

namespace
{

// Shared argument structs — single definition used by both host and device (HipRTC).
#include <GpuRefMoeGroupedMatmulArgs.h> // NOLINT(misc-include-cleaner)

static_assert(sizeof(int) == sizeof(int32_t),
              "GPU reference MoE routing args require int and int32_t to have equal size");

void checkAllPositiveDims(const std::vector<int64_t>& dims,
                          const std::string& prefix,
                          const char* name)
{
    for(const int64_t dim : dims)
    {
        if(dim <= 0)
        {
            throw std::runtime_error(prefix + name + " dimensions must be positive");
        }
    }
}

} // namespace

namespace hipdnn_gpu_ref
{

void GpuFpReferenceMoeGroupedMatmul::forwardWithDefines(
    const std::vector<std::string>& defines,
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
    const std::vector<int64_t>& tokenKsStrides)
{
    using Mode = hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode;
    const std::string prefix = "GpuFpReferenceMoeGroupedMatmul: ";

    if(tokenPtr == nullptr || weightPtr == nullptr || firstTokenOffsetPtr == nullptr
       || outputPtr == nullptr)
    {
        throw std::runtime_error(prefix + "required tensor device pointer must not be null");
    }

    if(tokenDims.size() != 3 || tokenStrides.size() != 3 || weightDims.size() != 3
       || weightStrides.size() != 3 || firstTokenOffsetDims.size() != 3
       || firstTokenOffsetStrides.size() != 3 || outputDims.size() != 3
       || outputStrides.size() != 3)
    {
        throw std::runtime_error(
            prefix
            + "token, weight, first_token_offset and output must all have rank 3 dims and strides");
    }

    checkAllPositiveDims(tokenDims, prefix, "token");
    checkAllPositiveDims(weightDims, prefix, "weight");
    checkAllPositiveDims(firstTokenOffsetDims, prefix, "first_token_offset");
    checkAllPositiveDims(outputDims, prefix, "output");

    if(tokenDims[0] != 1)
    {
        throw std::runtime_error(prefix + "token must have a singleton leading dimension");
    }
    if(outputDims[0] != 1)
    {
        throw std::runtime_error(prefix + "output must have a singleton leading dimension");
    }
    if(firstTokenOffsetDims[1] != 1 || firstTokenOffsetDims[2] != 1)
    {
        throw std::runtime_error(prefix + "first_token_offset must have shape [G, 1, 1]");
    }
    if(firstTokenOffsetStrides[0] < 0)
    {
        throw std::runtime_error(prefix + "first_token_offset stride[0] must be non-negative");
    }
    if(tokenDims[2] != weightDims[1])
    {
        throw std::runtime_error(prefix + "token hidden size (dims[2]) must equal weight.dims[1]");
    }
    if(outputDims[2] != weightDims[2])
    {
        throw std::runtime_error(prefix + "output width (dims[2]) must equal weight.dims[2]");
    }

    const int64_t expertCount = weightDims[0];
    if(firstTokenOffsetDims[0] % expertCount != 0)
    {
        throw std::runtime_error(
            prefix + "first_token_offset row count must be a multiple of the expert count");
    }

    const bool hasTokenIndex = tokenIndexPtr != nullptr;
    const bool hasTokenKs = tokenKsPtr != nullptr;

    namespace fb_utilities = hipdnn_flatbuffers_sdk::utilities;
    using FbDataType = hipdnn_flatbuffers_sdk::data_objects::DataType;
    const fb_utilities::MoeGroupedMatmulRouting routing{mode,
                                                        hasTokenIndex,
                                                        hasTokenKs,
                                                        FbDataType::INT32,
                                                        FbDataType::INT32,
                                                        FbDataType::INT32,
                                                        topK,
                                                        expertCount};
    if(const char* reason = fb_utilities::checkMoeGroupedMatmulRouting(routing))
    {
        throw std::runtime_error(prefix + reason);
    }

    const auto validateRoutingTensorShape = [&prefix](const void* ptr,
                                                      const std::vector<int64_t>& dims,
                                                      const std::vector<int64_t>& strides,
                                                      const char* name) {
        if(ptr == nullptr)
        {
            return;
        }
        if(dims.size() != 3 || strides.size() != 3 || dims[0] != 1 || dims[2] != 1)
        {
            throw std::runtime_error(prefix + name + " must have shape [1, rows, 1]");
        }
        checkAllPositiveDims(dims, prefix, name);
        if(strides[1] < 0)
        {
            throw std::runtime_error(prefix + name + " stride[1] must be non-negative");
        }
    };
    validateRoutingTensorShape(
        tokenIndexPtr, tokenIndexDims, tokenIndexStrides, "token-index tensor");
    validateRoutingTensorShape(tokenKsPtr, tokenKsDims, tokenKsStrides, "token-ks tensor");

    const int64_t tokenRows = tokenDims[1];
    const int64_t outputRows = outputDims[1];
    const int64_t hiddenK = weightDims[1];
    const int64_t outputN = weightDims[2];
    const int64_t groupCount = firstTokenOffsetDims[0];
    const int64_t routedRows = (mode == Mode::NONE) ? 0 : tokenIndexDims[1];
    const int64_t rowsTotal = (mode == Mode::GATHER) ? routedRows : tokenRows;

    if(mode == Mode::SCATTER)
    {
        if(tokenIndexDims[1] != tokenKsDims[1])
        {
            throw std::runtime_error(prefix
                                     + "token-index and token-ks tensors must have equal length");
        }
        if(tokenIndexDims[1] != tokenRows)
        {
            throw std::runtime_error(
                prefix + "SCATTER mode requires the routed row count to equal the token row count");
        }
    }

    if(mode == Mode::GATHER)
    {
        if(outputRows != tokenIndexDims[1])
        {
            throw std::runtime_error(
                prefix + "GATHER mode requires output row count to equal the routed row count");
        }
    }
    else if(outputRows != tokenRows)
    {
        throw std::runtime_error(prefix + "output row count must equal the token row count");
    }

    if(tokenRows > std::numeric_limits<int32_t>::max()
       || expertCount > std::numeric_limits<int32_t>::max()
       || outputRows > std::numeric_limits<int32_t>::max())
    {
        throw std::runtime_error(prefix + "row or expert count exceeds int32_t range");
    }
    if(outputRows > std::numeric_limits<int64_t>::max() / outputN)
    {
        throw std::runtime_error(prefix + "output element count exceeds int64_t range");
    }

    // D2H copy of routing tensors, reading logical elements via their strides.
    const size_t ftoSpace
        = hipdnn_test_sdk::detail::elementSpace(firstTokenOffsetDims, firstTokenOffsetStrides);
    std::vector<int32_t> ftoHost(ftoSpace);
    if(ftoSpace > 0)
    {
        detail::throwOnHipError(
            hipMemcpy(ftoHost.data(),
                      firstTokenOffsetPtr,
                      ftoSpace * sizeof(int32_t),
                      hipMemcpyDeviceToHost),
            "GpuFpReferenceMoeGroupedMatmul: hipMemcpy first_token_offset D2H failed");
    }

    std::vector<int32_t> tiHost;
    if(hasTokenIndex)
    {
        const size_t tiSpace
            = hipdnn_test_sdk::detail::elementSpace(tokenIndexDims, tokenIndexStrides);
        tiHost.resize(tiSpace);
        if(tiSpace > 0)
        {
            detail::throwOnHipError(
                hipMemcpy(
                    tiHost.data(), tokenIndexPtr, tiSpace * sizeof(int32_t), hipMemcpyDeviceToHost),
                "GpuFpReferenceMoeGroupedMatmul: hipMemcpy token_index D2H failed");
        }
    }

    std::vector<int32_t> tkHost;
    if(hasTokenKs)
    {
        const size_t tkSpace = hipdnn_test_sdk::detail::elementSpace(tokenKsDims, tokenKsStrides);
        tkHost.resize(tkSpace);
        if(tkSpace > 0)
        {
            detail::throwOnHipError(
                hipMemcpy(
                    tkHost.data(), tokenKsPtr, tkSpace * sizeof(int32_t), hipMemcpyDeviceToHost),
                "GpuFpReferenceMoeGroupedMatmul: hipMemcpy token_ks D2H failed");
        }
    }

    const int64_t ftoStride0 = firstTokenOffsetStrides[0];
    const int64_t tiStride1 = hasTokenIndex ? tokenIndexStrides[1] : 0;
    const int64_t tkStride1 = hasTokenKs ? tokenKsStrides[1] : 0;

    const auto getOffset = [&](int64_t g) -> int64_t {
        return static_cast<int64_t>(ftoHost[static_cast<size_t>(g * ftoStride0)]);
    };
    const auto getTokenIndex = [&](int64_t r) -> int64_t {
        return static_cast<int64_t>(tiHost[static_cast<size_t>(r * tiStride1)]);
    };
    const auto getTokenKs = [&](int64_t r) -> int64_t {
        return static_cast<int64_t>(tkHost[static_cast<size_t>(r * tkStride1)]);
    };

    int64_t previousOffset = 0;
    for(int64_t group = 0; group < groupCount; ++group)
    {
        const int64_t offset = getOffset(group);
        if(offset < 0 || offset > rowsTotal)
        {
            throw std::runtime_error(prefix + "FirstTokenOffset[" + std::to_string(group)
                                     + "] = " + std::to_string(offset) + " is out of range [0, "
                                     + std::to_string(rowsTotal) + "]");
        }
        if(group > 0 && offset < previousOffset)
        {
            throw std::runtime_error(prefix
                                     + "FirstTokenOffset must be non-decreasing (violated at group "
                                     + std::to_string(group) + ")");
        }
        previousOffset = offset;
    }

    hipdnn_data_sdk::utilities::MigratableMemory<int32_t> sourceRowMem(
        static_cast<size_t>(outputRows));
    hipdnn_data_sdk::utilities::MigratableMemory<int32_t> expertOfRowMem(
        static_cast<size_t>(outputRows));
    int32_t* sourceRow = sourceRowMem.hostData();
    int32_t* expertOfRow = expertOfRowMem.hostData();
    std::fill_n(sourceRow, static_cast<size_t>(outputRows), -1);
    std::fill_n(expertOfRow, static_cast<size_t>(outputRows), -1);

    for(int64_t group = 0; group < groupCount; ++group)
    {
        const int64_t start = getOffset(group);
        const int64_t end = (group + 1 < groupCount) ? getOffset(group + 1) : rowsTotal;
        const int64_t expert = group % expertCount;

        for(int64_t r = start; r < end; ++r)
        {
            int64_t src = 0;
            int64_t dst = 0;
            switch(mode)
            {
            case Mode::NONE:
                src = r;
                dst = r;
                break;
            case Mode::GATHER:
                src = getTokenIndex(r);
                dst = r;
                break;
            case Mode::SCATTER:
            {
                const int64_t tokenKsValue = getTokenKs(r);
                if(tokenKsValue < 0 || tokenKsValue >= topK)
                {
                    throw std::runtime_error(prefix + "TokenKs[" + std::to_string(r)
                                             + "] = " + std::to_string(tokenKsValue)
                                             + " is out of range [0, " + std::to_string(topK)
                                             + ")");
                }
                const int64_t tokenIndexValue = getTokenIndex(r);
                src = r;
                dst = tokenIndexValue * topK + tokenKsValue;
                break;
            }
            default:
                throw std::runtime_error(prefix + "unknown routing mode");
            }

            if(src < 0 || src >= tokenRows)
            {
                throw std::runtime_error(prefix + "routed source row " + std::to_string(src)
                                         + " is out of range [0, " + std::to_string(tokenRows)
                                         + ")");
            }
            if(dst < 0 || dst >= outputRows)
            {
                throw std::runtime_error(prefix + "routed destination row " + std::to_string(dst)
                                         + " is out of range [0, " + std::to_string(outputRows)
                                         + ")");
            }
            if(expertOfRow[static_cast<size_t>(dst)] >= 0)
            {
                throw std::runtime_error(prefix + "duplicate SCATTER destination row "
                                         + std::to_string(dst));
            }

            sourceRow[static_cast<size_t>(dst)] = static_cast<int32_t>(src);
            expertOfRow[static_cast<size_t>(dst)] = static_cast<int32_t>(expert);
        }
    }

    auto& compiler = detail::GpuRefKernelCompiler::instance();
    const auto& kernel
        = compiler.getOrCompile("GpuRefMoeGroupedMatmulFwd.cpp", defines, "MoeGroupedMatmulFwdRef");

    MoeGroupedMatmulFwdArgs args{};
    args.token = tokenPtr;
    args.weight = weightPtr;
    args.output = outputPtr;
    args.sourceRow = static_cast<const int*>(sourceRowMem.deviceData());
    args.expertOfRow = static_cast<const int*>(expertOfRowMem.deviceData());
    args.outputRows = static_cast<long long>(outputRows);
    args.k = static_cast<long long>(hiddenK);
    args.outputN = static_cast<long long>(outputN);
    args.tokenStride1 = static_cast<long long>(tokenStrides[1]);
    args.tokenStride2 = static_cast<long long>(tokenStrides[2]);
    args.weightStride0 = static_cast<long long>(weightStrides[0]);
    args.weightStride1 = static_cast<long long>(weightStrides[1]);
    args.weightStride2 = static_cast<long long>(weightStrides[2]);
    args.outputStride1 = static_cast<long long>(outputStrides[1]);
    args.outputStride2 = static_cast<long long>(outputStrides[2]);

    const int64_t totalOutputs = outputRows * outputN;
    detail::launchGridStride1d(kernel.function(), totalOutputs, &args, sizeof(args));
}

void GpuFpReferenceMoeGroupedMatmul::backwardWithDefines(
    const std::vector<std::string>& defines,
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
    const std::string prefix = "GpuFpReferenceMoeGroupedMatmulBwd: ";

    if(doutputPtr == nullptr || tokenPtr == nullptr || firstTokenOffsetPtr == nullptr
       || dweightPtr == nullptr)
    {
        throw std::runtime_error(prefix + "required tensor device pointer must not be null");
    }

    if(doutputDims.size() != 3 || doutputStrides.size() != 3 || tokenDims.size() != 3
       || tokenStrides.size() != 3 || firstTokenOffsetDims.size() != 3
       || firstTokenOffsetStrides.size() != 3 || dweightDims.size() != 3
       || dweightStrides.size() != 3)
    {
        throw std::runtime_error(prefix
                                 + "doutput, token, first_token_offset and dweight must all have "
                                   "rank 3 dims and strides");
    }

    checkAllPositiveDims(doutputDims, prefix, "doutput");
    checkAllPositiveDims(tokenDims, prefix, "token");
    checkAllPositiveDims(firstTokenOffsetDims, prefix, "first_token_offset");
    checkAllPositiveDims(dweightDims, prefix, "dweight");

    if(doutputDims[0] != 1)
    {
        throw std::runtime_error(prefix + "doutput must have a singleton leading dimension");
    }
    if(tokenDims[0] != 1)
    {
        throw std::runtime_error(prefix + "token must have a singleton leading dimension");
    }
    if(firstTokenOffsetDims[1] != 1 || firstTokenOffsetDims[2] != 1)
    {
        throw std::runtime_error(prefix + "first_token_offset must have shape [E, 1, 1]");
    }
    if(firstTokenOffsetStrides[0] < 0)
    {
        throw std::runtime_error(prefix + "first_token_offset stride[0] must be non-negative");
    }

    const int64_t expertCount = dweightDims[0];
    if(firstTokenOffsetDims[0] != expertCount)
    {
        throw std::runtime_error(prefix
                                 + "first_token_offset row count must equal the expert count");
    }
    if(tokenDims[2] != dweightDims[1])
    {
        throw std::runtime_error(prefix + "token hidden size (dims[2]) must equal dweight.dims[1]");
    }
    if(doutputDims[2] != dweightDims[2])
    {
        throw std::runtime_error(prefix + "doutput width (dims[2]) must equal dweight.dims[2]");
    }
    if(doutputDims[1] != tokenDims[1])
    {
        throw std::runtime_error(
            prefix + "doutput row count (dims[1]) must equal token row count (dims[1])");
    }

    const int64_t hiddenK = dweightDims[1];
    const int64_t outputN = dweightDims[2];
    const int64_t tokenRows = tokenDims[1];
    if(tokenRows > std::numeric_limits<int32_t>::max()
       || expertCount > std::numeric_limits<int32_t>::max())
    {
        throw std::runtime_error(prefix + "token row or expert count exceeds int32_t range");
    }
    if(hiddenK > std::numeric_limits<int64_t>::max() / outputN
       || expertCount > std::numeric_limits<int64_t>::max() / (hiddenK * outputN))
    {
        throw std::runtime_error(prefix + "dweight element count exceeds int64_t range");
    }

    const size_t ftoSpace
        = hipdnn_test_sdk::detail::elementSpace(firstTokenOffsetDims, firstTokenOffsetStrides);
    std::vector<int32_t> ftoHost(ftoSpace);
    if(ftoSpace > 0)
    {
        detail::throwOnHipError(
            hipMemcpy(ftoHost.data(),
                      firstTokenOffsetPtr,
                      ftoSpace * sizeof(int32_t),
                      hipMemcpyDeviceToHost),
            "GpuFpReferenceMoeGroupedMatmulBwd: hipMemcpy first_token_offset D2H failed");
    }

    hipdnn_data_sdk::utilities::MigratableMemory<int32_t> offsetsMem(
        static_cast<size_t>(expertCount) + 1);
    int32_t* offsets = offsetsMem.hostData();
    const int64_t ftoStride0 = firstTokenOffsetStrides[0];
    int64_t previousOffset = 0;
    for(int64_t expert = 0; expert < expertCount; ++expert)
    {
        const auto offset = static_cast<int64_t>(ftoHost[static_cast<size_t>(expert * ftoStride0)]);
        if(offset < 0 || offset > tokenRows)
        {
            throw std::runtime_error(prefix + "FirstTokenOffset[" + std::to_string(expert)
                                     + "] = " + std::to_string(offset) + " is out of range [0, "
                                     + std::to_string(tokenRows) + "]");
        }
        if(expert > 0 && offset < previousOffset)
        {
            throw std::runtime_error(
                prefix + "FirstTokenOffset must be non-decreasing (violated at expert "
                + std::to_string(expert) + ")");
        }
        if(expert == 0 && offset != 0)
        {
            throw std::runtime_error(
                prefix + "FirstTokenOffset[0] must be 0, got " + std::to_string(offset)
                + " (rows before the first expert's range would be silently excluded)");
        }
        offsets[static_cast<size_t>(expert)] = static_cast<int32_t>(offset);
        previousOffset = offset;
    }
    offsets[static_cast<size_t>(expertCount)] = static_cast<int32_t>(tokenRows);

    auto& compiler = detail::GpuRefKernelCompiler::instance();
    const auto& kernel
        = compiler.getOrCompile("GpuRefMoeGroupedMatmulBwd.cpp", defines, "MoeGroupedMatmulBwdRef");

    MoeGroupedMatmulBwdArgs args{};
    args.doutput = doutputPtr;
    args.token = tokenPtr;
    args.dweight = dweightPtr;
    args.expertOffsets = static_cast<const int*>(offsetsMem.deviceData());
    args.experts = static_cast<long long>(expertCount);
    args.k = static_cast<long long>(hiddenK);
    args.outputN = static_cast<long long>(outputN);
    args.doutputStride1 = static_cast<long long>(doutputStrides[1]);
    args.doutputStride2 = static_cast<long long>(doutputStrides[2]);
    args.tokenStride1 = static_cast<long long>(tokenStrides[1]);
    args.tokenStride2 = static_cast<long long>(tokenStrides[2]);
    args.dweightStride0 = static_cast<long long>(dweightStrides[0]);
    args.dweightStride1 = static_cast<long long>(dweightStrides[1]);
    args.dweightStride2 = static_cast<long long>(dweightStrides[2]);

    const int64_t totalElements = expertCount * hiddenK * outputN;
    detail::launchGridStride1d(kernel.function(), totalElements, &args, sizeof(args));
}

} // namespace hipdnn_gpu_ref
