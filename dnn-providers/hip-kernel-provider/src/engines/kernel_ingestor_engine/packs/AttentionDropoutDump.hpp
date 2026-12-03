// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "compilation/LaunchLimits.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/AttentionDropout.hpp"
#include "engines/kernel_ingestor_engine/packs/SdpaGraphMatch.hpp"

/**
 * @file AttentionDropoutDump.hpp
 * @brief The dropout dump (`rng_dump`) of rocKE's dense and unified 2D attention engines: the
 *        keep mask of a Philox dropout, written for hipDNN's references to check and apply.
 *
 * The dump is FLOAT `[B, Hq, Sq, Skv]`, packed row-major, 1 where a key is kept and 0 where it
 * is dropped. hipDNN checks every element, also those the attention kernels never visit
 * (skipped causal or window tiles, rows and keys past ragged lengths), so a kernel of its own,
 * `kernels/common/attention_dropout_dump.py`, writes the whole plane with the attention kernels'
 * Philox helpers. It ships as the op `attention_dropout_dump` beside the attention ops, built
 * per arch shard with that arch's Philox instruction forms; a native finds its pack from its
 * own kernel's directory (dropoutDumpPackPath()) and launches it on the attention launch's
 * stream, after it. These rules restate rocKE's Python check (`check_dropout_dump`), except that
 * a dump sharing memory with another tensor is refused by uid only: the match sees no device
 * addresses.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::attention_dropout
{

/// The KMD field the dump kernel's workgroup size is read from.
inline constexpr std::string_view DROPOUT_DUMP_THREADS_FIELD = "block_threads";

/// The workgroup size the shipped dump kernels are built with; the graph match checks the grid
/// against it, prepare() against the one the pack declares.
inline constexpr int64_t DROPOUT_DUMP_SHIPPED_THREADS = 256;

/// The dump op: its directory beside the attention ops and its pack's stem.
inline constexpr std::string_view DROPOUT_DUMP_OP = "attention_dropout_dump";

/**
 * @brief Where the dump op's pack sits for the attention kernel @p attention:
 *        `<family>/attention_dropout_dump/attention_dropout_dump.kdp.json`.
 *
 * `<family>` is the folder of the attention bundle, which holds the KDP itself or in its
 * `artifacts/` folder (a home bundle or a satellite); the packer mirrors that layout into
 * each shard.
 */
inline std::filesystem::path
    dropoutDumpPackPath(const hipdnn_plugin_sdk::ingestor::KernelDefinition& attention)
{
    auto bundle = attention.originDirectory.lexically_normal();
    if(bundle.filename().empty())
    {
        bundle = bundle.parent_path();
    }
    if(bundle.filename() == "artifacts")
    {
        bundle = bundle.parent_path();
    }
    const std::string op(DROPOUT_DUMP_OP);
    return bundle.parent_path() / op / (op + ".kdp.json");
}

/// Whether @p attention's shard ships the dump op, so a graph's dump can be written: a kernel
/// matcher reads this for a graph that names a dump.
inline bool hasDropoutDumpPack(const hipdnn_plugin_sdk::ingestor::KernelDefinition& attention)
{
    std::error_code ignored;
    return !attention.originDirectory.empty()
           && std::filesystem::is_regular_file(dropoutDumpPackPath(attention), ignored);
}

/// Whether @p kernel serves the dropout bound under @p names: its form is the graph's, and a
/// graph with an rng_dump also needs the dump op in the kernel's shard. A missing token or a
/// candidate of no form (candidateDropoutForm) serves nothing.
inline bool candidateServesDropout(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                                   const DropoutTokenNames& names,
                                   const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    const auto graphForm = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, names.form);
    const auto candidateForm = candidateDropoutForm(kernel);
    if(!graphForm.has_value() || !candidateForm.has_value()
       || static_cast<int64_t>(*candidateForm) != *graphForm)
    {
        return false;
    }
    const auto dump = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, names.dump);
    return dump.has_value() && (*dump == NO_DROPOUT_DUMP || hasDropoutDumpPack(kernel));
}

/// Workgroups of the dump launch: one per row (b, h, i).
inline std::optional<int64_t> dropoutDumpRows(int64_t batch, int64_t heads, int64_t seqLenQ)
{
    return sdpa_graph::checkedProduct({batch, heads, seqLenQ});
}

/**
 * @brief Why the graph's dump cannot be written, or an empty string when it can (also when
 *        the graph names none).
 *
 * The dump needs Philox dropout (admitDropout() has served the graph's dropout fields; a mask
 * form declines a dump there), and is FLOAT `[B, Hq, Sq, Skv]` with the extents the attention
 * kernel draws over, packed row-major (an axis of one element may state any stride), a plain
 * device tensor at a 4-byte-aligned base, distinct from every other tensor the node names (it
 * is written after the attention launch, so a shared uid would be overwritten), with few
 * enough rows for the launch grid.
 */
inline std::string
    dropoutDumpProblem(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                       const hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes& attributes,
                       const AttentionDropout& dropout,
                       int64_t batch,
                       int64_t heads,
                       int64_t seqLenQ,
                       int64_t seqLenKv)
{
    if(!attributes.rng_dump_tensor_uid().has_value())
    {
        return {};
    }
    if(dropout.form != DropoutForm::PHILOX)
    {
        return "an rng_dump without a dropout probability names no mask to write";
    }
    const int64_t uid = *attributes.rng_dump_tensor_uid();
    const auto* dump = sdpa_graph::findTensor(context, uid);
    if(dump == nullptr || dump->dims() == nullptr || dump->strides() == nullptr
       || dump->dims()->size() != sdpa_graph::SDPA_RANK
       || dump->strides()->size() != sdpa_graph::SDPA_RANK)
    {
        return "the rng_dump is not a rank-4 tensor of the graph";
    }
    if(dump->data_type() != hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
    {
        return "the rng_dump must be FLOAT";
    }
    if(dump->virtual_() || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(dump)
       || dump->ragged_offset_tensor_uid().has_value()
       || !sdpa_graph::declaresAlignment(*dump, static_cast<int64_t>(sizeof(float))))
    {
        return "the rng_dump must be a plain device tensor at a 4-byte-aligned base";
    }
    const auto plane = sdpa_graph::checkedProduct({seqLenQ, seqLenKv});
    const auto batchStride = sdpa_graph::checkedProduct({heads, seqLenQ, seqLenKv});
    if(!plane.has_value() || !batchStride.has_value())
    {
        return "the rng_dump's element count overflows";
    }
    const std::array<int64_t, sdpa_graph::SDPA_RANK> extents{batch, heads, seqLenQ, seqLenKv};
    const std::array<int64_t, sdpa_graph::SDPA_RANK> packed{*batchStride, *plane, seqLenKv, 1};
    for(uint32_t axis = 0; axis < sdpa_graph::SDPA_RANK; ++axis)
    {
        if(dump->dims()->Get(axis) != extents.at(axis)
           || (extents.at(axis) > 1 && dump->strides()->Get(axis) != packed.at(axis)))
        {
            return "the rng_dump must be the packed [B, Hq, Sq, Skv] tensor of the graph's extents";
        }
    }
    const auto rows = dropoutDumpRows(batch, heads, seqLenQ);
    if(!rows.has_value() || !compilation::launchAxisFits(*rows, DROPOUT_DUMP_SHIPPED_THREADS))
    {
        return "the rng_dump has more rows (B * Hq * Sq) than the dump launch grid holds";
    }

    std::vector<int64_t> others{attributes.q_tensor_uid(),
                                attributes.k_tensor_uid(),
                                attributes.v_tensor_uid(),
                                attributes.o_tensor_uid()};
    for(const auto& optional :
        {attributes.attn_mask_tensor_uid(),    attributes.scale_tensor_uid(),
         attributes.seq_len_q_tensor_uid(),    attributes.seq_len_kv_tensor_uid(),
         attributes.seed_tensor_uid(),         attributes.offset_tensor_uid(),
         attributes.dropout_mask_tensor_uid(), attributes.dropout_scale_tensor_uid(),
         attributes.page_table_k_tensor_uid(), attributes.page_table_v_tensor_uid(),
         attributes.block_mask_tensor_uid(),   attributes.sink_token_tensor_uid(),
         attributes.descale_q_tensor_uid(),    attributes.descale_k_tensor_uid(),
         attributes.descale_v_tensor_uid(),    attributes.descale_s_tensor_uid(),
         attributes.scale_s_tensor_uid(),      attributes.scale_o_tensor_uid(),
         attributes.stats_tensor_uid(),        attributes.max_tensor_uid(),
         attributes.sum_exp_tensor_uid(),      attributes.amax_s_tensor_uid(),
         attributes.amax_o_tensor_uid()})
    {
        if(optional.has_value())
        {
            others.push_back(*optional);
        }
    }
    for(const int64_t operand : {attributes.q_tensor_uid(),
                                 attributes.k_tensor_uid(),
                                 attributes.v_tensor_uid(),
                                 attributes.o_tensor_uid()})
    {
        const auto* tensor = sdpa_graph::findTensor(context, operand);
        if(tensor != nullptr && tensor->ragged_offset_tensor_uid().has_value())
        {
            others.push_back(*tensor->ragged_offset_tensor_uid());
        }
    }
    if(std::find(others.begin(), others.end(), uid) != others.end())
    {
        return "the rng_dump is also another tensor of the node, which the dump would overwrite";
    }
    return {};
}

/// The dump kernel's arguments, as `attention_dropout_dump_signature` builds them: the dump,
/// the attention kernels' Philox block (`DROPOUT_PARAMS`), then Skv.
inline const std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>& dropoutDumpSignature()
{
    using hipdnn_plugin_sdk::ingestor::KernelArgument;
    static const std::vector<KernelArgument> s_signature{
        KernelArgument{"global_buffer", 8, 0, "rng_dump"},
        KernelArgument{"global_buffer", 8, 8, "dropout_seed_ptr"},
        KernelArgument{"global_buffer", 8, 16, "dropout_offset_ptr"},
        KernelArgument{"by_value", 8, 24, "dropout_seed"},
        KernelArgument{"by_value", 8, 32, "dropout_offset"},
        KernelArgument{"by_value", 4, 40, "dropout_threshold"},
        KernelArgument{"by_value", 4, 44, "dropout_scale"},
        KernelArgument{"by_value", 4, 48, "seqlen_kv"}};
    return s_signature;
}

/**
 * @brief The dump kernel for a device of @p deviceArch, read from the pack beside @p attention's
 *        (dropoutDumpPackPath()) as the packer wrote it: its kpack source, name, id and
 *        workgroup size.
 *
 * @throws HipdnnPluginException when the pack is absent, unreadable or names no kernel for
 *         @p deviceArch; the kernel matchers decline a graph that needs it on a shard without it
 *         first.
 */
inline hipdnn_plugin_sdk::ingestor::KernelDefinition
    dropoutDumpKernel(const hipdnn_plugin_sdk::ingestor::KernelDefinition& attention,
                      const std::string& deviceArch,
                      std::string_view errorPrefix)
{
    const auto path = dropoutDumpPackPath(attention);
    const auto fail = [&path, errorPrefix](const std::string& why) {
        return hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            std::string(errorPrefix) + "the dropout dump pack " + path.string() + ": " + why);
    };
    std::ifstream in(path);
    if(!in)
    {
        throw fail("cannot be read");
    }
    const auto document = nlohmann::json::parse(in, nullptr, false);
    if(document.is_discarded() || !document.is_object() || !document.contains("kernelDescriptors"))
    {
        throw fail("is not a kernel descriptor pack");
    }
    const auto archesOf
        = [&fail](const nlohmann::json& object, const std::vector<std::string>& fallback) {
              try
              {
                  return object.value("arch", fallback);
              }
              catch(const nlohmann::json::exception& error)
              {
                  throw fail(std::string("its arch list is malformed: ") + error.what());
              }
          };
    const auto packArch = archesOf(document, {});
    for(const auto& entry : document.at("kernelDescriptors"))
    {
        if(!entry.is_object() || !entry.contains("kernel_source"))
        {
            continue;
        }
        const auto arches = archesOf(entry, packArch);
        if(std::find(arches.begin(), arches.end(), deviceArch) == arches.end())
        {
            continue;
        }
        try
        {
            hipdnn_plugin_sdk::ingestor::KernelDefinition dump;
            dump.kernelId
                = hipdnn_flatbuffers_sdk::utilities::parseUuid(entry.value("id", std::string()));
            dump.source = hipdnn_plugin_sdk::ingestor::detail::parseKernelSource(
                entry.at("kernel_source"), path.string());
            dump.name = entry.value("name", std::string());
            dump.arch = arches;
            dump.originDirectory = path.parent_path();
            dump.treeRoot = attention.treeRoot;
            dump.metadata[std::string(DROPOUT_DUMP_THREADS_FIELD)]
                = entry.at("metadata").at(std::string(DROPOUT_DUMP_THREADS_FIELD)).get<int64_t>();
            return dump;
        }
        catch(const std::exception& error)
        {
            throw fail("its kernel for " + deviceArch + " is malformed: " + error.what());
        }
    }
    throw fail("names no kernel for " + deviceArch);
}

/// The dump launch of one plan: its code and the extents it writes, resolved at prepare;
/// launch() reads only the dump's buffer and the attention launch's dropout arguments.
class DropoutDumpLaunch
{
public:
    DropoutDumpLaunch(IngestorKernelCode code, int64_t dump, int64_t seqLenKv)
        : _code(std::move(code))
        , _dump(dump)
        , _seqLenKv(static_cast<int32_t>(seqLenKv))
    {
    }

    /// Writes the mask the attention launch on @p stream drew with @p dropout. On the same
    /// stream, so it runs after it.
    void launch(hipStream_t stream,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                const DropoutArguments& dropout) const
    {
        void* dump
            = hipdnn_plugin_sdk::findDeviceBuffer(_dump, deviceBuffers, numDeviceBuffers).ptr;
        auto arguments = dropout;
        auto seqLenKv = _seqLenKv;
        // In dropoutDumpSignature()'s order.
        std::array<void*, 8> params{static_cast<void*>(&dump),
                                    static_cast<void*>(&arguments.seedPointer),
                                    static_cast<void*>(&arguments.offsetPointer),
                                    static_cast<void*>(&arguments.seed),
                                    static_cast<void*>(&arguments.offset),
                                    static_cast<void*>(&arguments.threshold),
                                    static_cast<void*>(&arguments.scale),
                                    static_cast<void*>(&seqLenKv)};
        _code.kernelForStream(stream).launchWithParams(stream, params.data());
    }

private:
    IngestorKernelCode _code;
    int64_t _dump;
    int32_t _seqLenKv;
};

/**
 * @brief The dump launch for a graph whose dump @p dump the match bound, or nullopt for a
 *        graph without one: the dump kernel beside @p attention, loaded through
 *        @p kpackLoader, one workgroup per row.
 */
inline std::optional<DropoutDumpLaunch>
    prepareDropoutDump(const compilation::KpackKernelLoader& kpackLoader,
                       const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                       const hipdnn_plugin_sdk::ingestor::KernelDefinition& attention,
                       int64_t dump,
                       int64_t batch,
                       int64_t heads,
                       int64_t seqLenQ,
                       int64_t seqLenKv,
                       std::string_view errorPrefix)
{
    if(dump == NO_DROPOUT_DUMP)
    {
        return std::nullopt;
    }
    const auto kernel = dropoutDumpKernel(
        attention,
        std::string(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName)),
        errorPrefix);
    const int64_t threads = kernel.getIntMetadata(std::string(DROPOUT_DUMP_THREADS_FIELD));
    const auto rows = dropoutDumpRows(batch, heads, seqLenQ);
    if(threads <= 0 || !rows.has_value() || *rows > sdpa_graph::INT32_LIMIT
       || !compilation::launchAxisFits(*rows, threads))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            std::string(errorPrefix) + "the dropout dump launch overflows its grid");
    }
    auto code = buildIngestorKernelCode(kpackLoader, context, kernel, dropoutDumpSignature());
    code.setBlockSize(static_cast<unsigned int>(threads), 1, 1);
    code.setGridSize(static_cast<unsigned int>(*rows), 1, 1);
    return DropoutDumpLaunch(std::move(code), dump, seqLenKv);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::attention_dropout

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
