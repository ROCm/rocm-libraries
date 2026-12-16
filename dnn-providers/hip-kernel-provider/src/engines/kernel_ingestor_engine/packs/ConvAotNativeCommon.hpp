// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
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

/// @file ConvAotNativeCommon.hpp
/// Host helpers the conv AOT engines' native packs (ConvFwdAotNative.cpp,
/// ConvDgradAotNative.cpp, ConvWgradAotNative.cpp) share verbatim: tensor lookup, the dtype
/// spelling, a kernel's kpack archive path, the kernarg signature, HIP error checking, the
/// metadata view parseAotInstance reads, the helper registry and a plan step's kernel load.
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
/// a 2-D stride, dilation and symmetric padding. nullptr when the graph is anything else.
template <typename Attributes, auto Type>
const Attributes* matchBackwardConvNode(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                        std::string_view arch,
                                        int64_t waveSize)
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    if(!context.graph.isValid() || context.graph.getGraph().is_override_shape_enabled()
       || !hipdnn_plugin_sdk::archMatches(context.deviceProperties.gcnArchName,
                                          std::string(arch),
                                          hipdnn_plugin_sdk::ArchMatchMode::PREFIX)
       || context.deviceProperties.warpSize != waveSize || context.graph.nodeCount() != 1)
    {
        return nullptr;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != Type || node.attributes() == nullptr
       || node.computeDataType() != data_objects::DataType::FLOAT)
    {
        return nullptr;
    }
    const auto& attributes = node.template attributesAs<Attributes>();
    if(attributes.conv_mode() != data_objects::ConvMode::CROSS_CORRELATION
       || !hasSpatialRankTwo(attributes.pre_padding())
       || !hasSpatialRankTwo(attributes.post_padding()) || !hasSpatialRankTwo(attributes.stride())
       || !hasSpatialRankTwo(attributes.dilation()))
    {
        return nullptr;
    }
    for(flatbuffers::uoffset_t axis = 0; axis < 2; ++axis)
    {
        if(attributes.pre_padding()->Get(axis) != attributes.post_padding()->Get(axis))
        {
            return nullptr;
        }
    }
    return &attributes;
}

/// The graph's tensors @p uids, when they are three distinct device tensors in packed NHWC
/// of one dtype (the backward packs' operands); nullopt otherwise.
inline std::optional<std::array<const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*, 3>>
    packedTensorTriple(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                       const std::array<int64_t, 3>& uids)
{
    if(uids[0] == uids[1] || uids[0] == uids[2] || uids[1] == uids[2])
    {
        return std::nullopt;
    }
    std::array<const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*, 3> tensors{};
    for(size_t i = 0; i < tensors.size(); ++i)
    {
        tensors[i] = findTensor(context, uids[i]);
        if(!isDeviceTensor(tensors[i]) || !hasPackedNhwcStrides(tensors[i])
           || tensors[i]->data_type() != tensors[0]->data_type())
        {
            return std::nullopt;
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

/// Every helper kernel an engine has loaded, filed by @p Key (the pack, archive, dtype and
/// identity fields that pin it down). The kernel prepare hook files each one when the
/// engine's shared state is built, which precedes any match and any dispatch; the matcher
/// and the dispatch look their helpers up here, since no native hook sees the catalog. A
/// key holding two different kernels is ambiguous and serves nothing.
template <typename Key>
class HelperRegistry
{
public:
    void add(Key key, const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        auto& entries = _helpers[std::move(key)];
        for(auto& entry : entries)
        {
            if(entry.kernelId == kernel.kernelId)
            {
                entry = stripped(kernel);
                return;
            }
        }
        entries.push_back(stripped(kernel));
    }

    std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition> find(const Key& key) const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto it = _helpers.find(key);
        if(it == _helpers.end() || it->second.size() != 1)
        {
            return std::nullopt;
        }
        return it->second.front();
    }

private:
    static hipdnn_plugin_sdk::ingestor::KernelDefinition
        stripped(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
    {
        auto copy = kernel;
        copy.prepared = nullptr;
        copy.preparedBy = nullptr;
        return copy;
    }

    mutable std::mutex _mutex;
    std::map<Key, std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition>> _helpers;
};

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
