// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <hip/hip_runtime_api.h>

#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

/// @file ConvAotNativeCommon.hpp
/// Host helpers the conv AOT engines' native packs (ConvFwdAotNative.cpp,
/// ConvDgradAotNative.cpp, ConvWgradAotNative.cpp) share verbatim: tensor lookup, the dtype
/// spelling, a kernel's kpack archive path, the kernarg signature and HIP error checking.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
{

/// The graph's tensor @p uid, or nullptr when the graph has none.
inline const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*
    findTensor(const hipdnn_plugin_sdk::ingestor::MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto it = tensors.find(uid);
    return it == tensors.end() ? nullptr : it->second;
}

/// The catalog's dtype spelling of a 16-bit tensor type (the only two the packs serve).
inline const char* dtypeName(hipdnn_flatbuffers_sdk::data_objects::DataType dtype)
{
    return dtype == hipdnn_flatbuffers_sdk::data_objects::DataType::HALF ? "fp16" : "bf16";
}

/// The archive @p kernel's code object is read from, as buildIngestorKernelCode resolves
/// it; empty for a definition built outside a descriptor tree.
inline std::string archiveOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    if(kernel.source.library.empty())
    {
        return {};
    }
    std::error_code ignored;
    const auto origin = std::filesystem::weakly_canonical(kernel.originDirectory, ignored);
    return std::filesystem::weakly_canonical(origin / kernel.source.library, ignored)
        .generic_string();
}

/// One argument of a kernel signature: its kind, size and recorded name.
struct ArgumentSpec
{
    std::string_view name;
    bool pointer;
};

/// The ABI buildIngestorKernelCode verifies the loaded symbol against, laid out as the
/// kernarg segment is: each argument at the next offset aligned to its own size. NAMES ARE
/// LOAD-BEARING: every problem argument is a by_value i32, so kind and size alone cannot tell
/// p_Hi from p_Wi, and requireSignatureMatch compares the names hkp_pack recorded.
inline std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>
    kernelSignature(const std::vector<ArgumentSpec>& arguments)
{
    std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument> signature;
    uint32_t offset = 0;
    for(const auto& argument : arguments)
    {
        const uint32_t size = argument.pointer ? sizeof(void*) : sizeof(int32_t);
        offset = (offset + size - 1) / size * size;
        signature.push_back({argument.pointer ? "global_buffer" : "by_value",
                             size,
                             offset,
                             std::string(argument.name)});
        offset += size;
    }
    return signature;
}

/// Throws an internal-error plugin exception naming @p engine (e.g. "wgrad AOT") and @p what
/// when @p status is not hipSuccess.
inline void checkHip(hipError_t status, std::string_view engine, const char* what)
{
    if(status != hipSuccess)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            std::string(engine) + " " + what + " failed: " + hipGetErrorString(status));
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_aot
