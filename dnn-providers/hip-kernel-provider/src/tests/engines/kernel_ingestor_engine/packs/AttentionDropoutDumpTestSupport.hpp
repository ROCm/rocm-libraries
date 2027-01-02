// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "engines/kernel_ingestor_engine/packs/AttentionDropoutDump.hpp"

/**
 * @file AttentionDropoutDumpTestSupport.hpp
 * @brief Dropout candidates for the attention kernel matchers: the catalog fields of a
 *        dropout form, and shards that ship the dropout dump op beside an attention bundle
 *        (AttentionDropoutDump.hpp). The packs name an archive that is not there: nothing
 *        here loads a kernel.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{

/// One kernel of the dump op's pack as the packer writes it into a shard: a KPACK source
/// with the dump's argument list and its workgroup size, for @p arches when not empty (else
/// the pack's own `arch` applies).
inline nlohmann::json dropoutDumpPackEntry(int64_t blockThreads = 256,
                                           const std::vector<std::string>& arches = {})
{
    auto signature = nlohmann::json::array();
    for(const auto& argument : attention_dropout::dropoutDumpSignature())
    {
        signature.push_back({{"kind", argument.kind},
                             {"size", argument.size},
                             {"offset", argument.offset},
                             {"name", argument.name}});
    }
    nlohmann::json entry{{"id", "00000000-0000-4000-8000-00000000d0d0"},
                         {"name", "rocke_attention_dropout_dump"},
                         {"kernel_source",
                          {{"kind", "kpack"},
                           {"library", "there-is-no-archive-here.kpack"},
                           {"toc_key", "toc#0"},
                           {"symbol", "rocke_attention_dropout_dump"},
                           {"sha256", std::string(64, '0')},
                           {"signature", signature}}},
                         {"metadata", {{"block_threads", blockThreads}}}};
    if(!arches.empty())
    {
        entry["arch"] = arches;
    }
    return entry;
}

/// The dump op's pack: @p entries under the pack arches @p arches.
inline nlohmann::json dropoutDumpPack(const std::vector<std::string>& arches,
                                      const std::vector<nlohmann::json>& entries)
{
    return {{"version", "1.0"}, {"arch", arches}, {"kernelDescriptors", entries}};
}

/// Writes @p packText as the dump op's pack under @p tree and returns the attention bundle
/// beside it, `<tree>/attention`, the originDirectory of a kernel whose shard ships the dump.
inline std::filesystem::path writeDropoutDumpShard(const std::filesystem::path& tree,
                                                   const std::string& packText)
{
    const std::string op(attention_dropout::DROPOUT_DUMP_OP);
    std::filesystem::create_directories(tree / "attention");
    std::filesystem::create_directories(tree / op);
    std::ofstream(tree / op / (op + ".kdp.json")) << packText;
    return tree / "attention";
}

/// A shard of this process, removed when it exits, that ships the dump op for gfx942 and
/// gfx950; its attention bundle.
inline const std::filesystem::path& shardWithDropoutDump()
{
    static const hipdnn_test_sdk::utilities::ScopedDirectory s_tree
        = hipdnn_test_sdk::utilities::claimScratchDirectory("dropoutdumpshard");
    static const std::filesystem::path s_bundle = writeDropoutDumpShard(
        s_tree.path(), dropoutDumpPack({"gfx942", "gfx950"}, {dropoutDumpPackEntry()}).dump(2));
    return s_bundle;
}

/// @p kernel as a dropout catalog records it: `dropout: 1` for PHILOX, `dropout_mask: 1` for
/// MASK. A plain catalog records neither, which reads as 0.
inline hipdnn_plugin_sdk::ingestor::KernelDefinition
    withDropoutForm(hipdnn_plugin_sdk::ingestor::KernelDefinition kernel,
                    attention_dropout::DropoutForm form)
{
    if(form == attention_dropout::DropoutForm::PHILOX)
    {
        kernel.metadata[std::string(attention_dropout::DROPOUT_FIELD)] = int64_t{1};
    }
    else if(form == attention_dropout::DropoutForm::MASK)
    {
        kernel.metadata[std::string(attention_dropout::DROPOUT_MASK_FIELD)] = int64_t{1};
    }
    return kernel;
}

/// @p kernel in shardWithDropoutDump(): a candidate whose shard can write a graph's dump.
inline hipdnn_plugin_sdk::ingestor::KernelDefinition
    withDropoutDumpPack(hipdnn_plugin_sdk::ingestor::KernelDefinition kernel)
{
    kernel.originDirectory = shardWithDropoutDump();
    kernel.treeRoot = shardWithDropoutDump().parent_path();
    return kernel;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
