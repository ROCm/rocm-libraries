// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_common_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGraphPredicates.hpp"
#include "engines/kernel_ingestor_engine/packs/HelperRegistry.hpp"

/// @file ConvAotNativeCommon.hpp
/// Host helpers the conv AOT engines' native packs (ConvFwdAotNative.cpp,
/// ConvDgradAotNative.cpp, ConvWgradAotNative.cpp, Gfx942ConvWgradNative.cpp) share
/// verbatim: tensor lookup, the dtype spelling, a kernel's kpack archive path, the kernarg
/// signature, HIP error checking, the metadata view parseAotInstance reads and a plan
/// step's kernel load (the graph predicates: ConvAotGraphPredicates.hpp; the helper
/// registry: HelperRegistry.hpp).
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

/// The node of the one-node graph contract both backward packs (dgrad, wgrad) serve: a
/// valid graph without shape overrides, on @p arch (prefix match) at @p waveSize, whose one
/// node is @p Type (attributes @p Attributes) with FLOAT accumulation, cross-correlation and
/// a 2-D stride, dilation and symmetric padding (singleConvNode, then
/// isSymmetric2dCrossCorrelation). nullptr when the graph is anything else.
template <typename Attributes, auto Type>
const Attributes* matchBackwardConvNode(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                        std::string_view arch,
                                        int64_t waveSize)
{
    const auto* attributes = singleConvNode<Attributes>(context, arch, waveSize, Type);
    if(attributes == nullptr || !isSymmetric2dCrossCorrelation(*attributes))
    {
        return nullptr;
    }
    return attributes;
}

/// The graph's tensors @p uids, when they are three distinct device tensors of one dtype
/// (the backward packs' operands; each pack checks their layouts); nullopt otherwise.
inline std::optional<std::array<const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*, 3>>
    deviceTensorTriple(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                       const std::array<int64_t, 3>& uids)
{
    if(!distinctUids(uids[0], uids[1], uids[2]))
    {
        return std::nullopt;
    }
    std::array<const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*, 3> tensors{};
    for(size_t i = 0; i < tensors.size(); ++i)
    {
        tensors[i] = findTensor(context, uids[i]);
        if(!isDeviceTensor(tensors[i]) || tensors[i]->data_type() != tensors[0]->data_type())
        {
            return std::nullopt;
        }
    }
    return tensors;
}

/// deviceTensorTriple(context, uids) when all three are also packed NHWC.
inline std::optional<std::array<const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*, 3>>
    packedTensorTriple(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                       const std::array<int64_t, 3>& uids)
{
    auto tensors = deviceTensorTriple(context, uids);
    if(tensors)
    {
        for(const auto* tensor : *tensors)
        {
            if(!hasPackedNhwcStrides(tensor))
            {
                return std::nullopt;
            }
        }
    }
    return tensors;
}

/// The catalog's dtype spelling of a 16-bit tensor type (the only two the packs serve).
inline const char* dtypeName(hipdnn_flatbuffers_sdk::data_objects::DataType dtype)
{
    return dtype == hipdnn_flatbuffers_sdk::data_objects::DataType::HALF ? "fp16" : "bf16";
}

/// The archive @p kernel's code object is read from, as buildIngestorKernelCode resolves
/// it (for a multi-launch kernel, its first launch's); empty for a definition built
/// outside a descriptor tree.
inline std::string archiveOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    const auto& library = kernel.source.library.empty() && !kernel.sources.empty()
                              ? kernel.sources.begin()->second.library
                              : kernel.source.library;
    if(library.empty())
    {
        return {};
    }
    std::error_code ignored;
    const auto origin = std::filesystem::weakly_canonical(kernel.originDirectory, ignored);
    return std::filesystem::weakly_canonical(origin / library, ignored).generic_string();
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

/// (A*, B*, D*, A_bytes, B_bytes, D_bytes) under @p leading's names, then @p names as i32.
template <size_t Count>
std::vector<ArgumentSpec> directArguments(const std::array<std::string_view, 6>& leading,
                                          const std::array<std::string_view, Count>& names)
{
    std::vector<ArgumentSpec> arguments;
    arguments.reserve(leading.size() + names.size());
    for(size_t i = 0; i < leading.size(); ++i)
    {
        arguments.push_back({leading[i], i < 3});
    }
    for(const auto name : names)
    {
        arguments.push_back({name, false});
    }
    return arguments;
}

/// A kernel's metadata as the packs' parseAotInstance reads it.
struct KernelMetadata
{
    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel;

    std::optional<int64_t> intField(std::string_view field) const
    {
        const auto it = kernel.metadata.find(std::string(field));
        const auto* value
            = it == kernel.metadata.end() ? nullptr : std::get_if<int64_t>(&it->second);
        return value == nullptr ? std::nullopt : std::optional<int64_t>(*value);
    }

    const std::string* stringField(std::string_view field) const
    {
        const auto it = kernel.metadata.find(std::string(field));
        return it == kernel.metadata.end() ? nullptr : std::get_if<std::string>(&it->second);
    }
};

/// The rocKE label prefixes of the label-carried implicit-GEMM instances of each direction.
inline constexpr std::string_view FWD_LABEL_PREFIX = "fwd-implicit_gemm-";
inline constexpr std::string_view DGRAD_LABEL_PREFIX = "dgrad-implicit_gemm-";

/// Whether @p kernel is a label-carried implicit-GEMM instance (a rocKE label-carried
/// catalog entry) of the direction whose labels start with @p prefix: its fields are the
/// engine's spec of a base identity whose other fields select code only, its instance_id
/// the rocKE label, and block_q a catalog ordinal (>= 1) that keeps its enrolled knob
/// tuple apart from the base's. It launches exactly as that base (labelCarriedBase).
inline bool isLabelCarried(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                           std::string_view prefix)
{
    const auto* id = KernelMetadata{kernel}.stringField("instance_id");
    return id != nullptr && id->rfind(prefix, 0) == 0;
}

/// The base a label-carried @p kernel launches as: block_q read as 0 and instance_id no
/// longer its label; nullopt when it carries no catalog ordinal. The caller still checks
/// that the base decodes as an implicit-GEMM instance.
inline std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition>
    labelCarriedBase(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    const auto ordinal = KernelMetadata{kernel}.intField("block_q");
    if(!ordinal || *ordinal < 1)
    {
        return std::nullopt;
    }
    auto base = kernel;
    base.metadata["block_q"] = int64_t{0};
    base.metadata["instance_id"] = std::string("label-carried");
    return base;
}

/// The loaded code of one plan step: @p kernel verified against @p signature, launched at
/// the step's block (x only) and grid. Every kernel of the conv AOT packs uses statically
/// allocated LDS only.
template <typename Step>
IngestorKernelCode
    loadStepKernel(const compilation::KpackKernelLoader& loader,
                   const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                   const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                   const Step& step,
                   const std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>& signature)
{
    auto code = buildIngestorKernelCode(loader, context, kernel, signature);
    code.setBlockSize(static_cast<unsigned int>(step.block), 1, 1);
    code.setGridSize(static_cast<unsigned int>(step.grid[0]),
                     static_cast<unsigned int>(step.grid[1]),
                     static_cast<unsigned int>(step.grid[2]));
    code.setSharedMemBytes(0);
    return code;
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
