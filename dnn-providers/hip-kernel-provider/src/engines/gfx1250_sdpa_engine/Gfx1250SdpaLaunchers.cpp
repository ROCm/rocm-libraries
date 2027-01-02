// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "Fp32BackwardLaunch.hpp"
#include "Fp32PrefixLaunch.hpp"
#include "ShortMhaBackwardLaunch.hpp"
#include "SingleVisibleBackwardLaunch.hpp"
#include "SplitKvLaunch.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdPitchCopy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace
{

struct PackedModuleSpec
{
    std::string library;
    std::string tocKey;
    std::string sha256;
    std::string label;
};

std::optional<std::filesystem::path>
    verifyContainedRegularFileWithoutLinks(const std::filesystem::path& path,
                                           const std::filesystem::path& treeRoot)
{
    const auto result = hip_kernel_provider::kernel_ingestor_engine::verifyPathWithinTree(
        treeRoot, path, {}, /*allowNotFound=*/false);
    if(!result.ok())
    {
        return std::nullopt;
    }
    return result.resolved;
}

std::optional<PackedModuleSpec> parseBwdPitchCopyKdp(const std::filesystem::path& kdpPath,
                                                     const std::filesystem::path& treeRoot)
{
    std::ifstream in(kdpPath);
    if(!in)
    {
        return std::nullopt;
    }
    const auto document = nlohmann::json::parse(in, nullptr, false);
    if(document.is_discarded() || !document.is_object() || !document.contains("kernelDescriptors")
       || !document.at("kernelDescriptors").is_array())
    {
        return std::nullopt;
    }
    for(const auto& entry : document.at("kernelDescriptors"))
    {
        try
        {
            if(!entry.is_object() || !entry.contains("kernel_source")
               || !entry.contains("metadata"))
            {
                continue;
            }
            const auto& metadata = entry.at("metadata");
            const auto& source = entry.at("kernel_source");
            if(!metadata.is_object() || !source.is_object()
               || metadata.value("module", std::string{}) != "FlydslSdpaBwdPitchCopy"
               || source.value("kind", std::string{}) != "kpack")
            {
                continue;
            }
            const auto library = source.value("library", std::string{});
            const auto tocKey = source.value("toc_key", std::string{});
            const auto sha256 = source.value("sha256", std::string{});
            if(library.empty() || tocKey.empty() || sha256.empty())
            {
                continue;
            }
            if(!hip_kernel_provider::kernel_ingestor_engine::verifyPathWithinTree(
                    treeRoot, kdpPath.parent_path(), library, /*allowNotFound=*/false)
                    .ok())
            {
                continue;
            }
            PackedModuleSpec spec;
            spec.library = library;
            spec.tocKey = tocKey;
            spec.sha256 = sha256;
            spec.label = entry.value("name", std::string("FlydslSdpaBwdPitchCopy"));
            return spec;
        }
        catch(const std::exception&)
        {
            continue;
        }
    }
    return std::nullopt;
}

hipError_t resolveSymbol(hipModule_t module, const char* symbolName)
{
    if(module == nullptr || symbolName == nullptr)
    {
        return hipErrorInvalidValue;
    }
    hipFunction_t func = nullptr;
    return hipModuleGetFunction(&func, module, symbolName);
}

hipError_t launchKernel(hipModule_t module,
                        const char* symbolName,
                        unsigned int gridX,
                        unsigned int gridY,
                        unsigned int gridZ,
                        unsigned int blockX,
                        unsigned int blockY,
                        unsigned int blockZ,
                        hipStream_t stream,
                        void** params)
{
    if(module == nullptr || symbolName == nullptr)
    {
        return hipErrorInvalidValue;
    }
    hipFunction_t func = nullptr;
    if(const auto status = hipModuleGetFunction(&func, module, symbolName); status != hipSuccess)
    {
        return status;
    }
    return hipModuleLaunchKernel(
        func, gridX, gridY, gridZ, blockX, blockY, blockZ, 0, stream, params, nullptr);
}
} // namespace

namespace hip_kernel_provider::kernel_ingestor_engine
{

const char* bwdPitchCopySymbol(int width, bool pack)
{
    switch(width)
    {
    case 59:
        return pack ? "hkp_bwd_pitch_pack_59" : "hkp_bwd_pitch_unpack_59";
    case 111:
        return pack ? "hkp_bwd_pitch_pack_111" : "hkp_bwd_pitch_unpack_111";
    case 203:
        return pack ? "hkp_bwd_pitch_pack_203" : "hkp_bwd_pitch_unpack_203";
    case 406:
        return pack ? "hkp_bwd_pitch_pack_406" : "hkp_bwd_pitch_unpack_406";
    default:
        return nullptr;
    }
}

int bwdPitchCopyPaddedWidth(int width)
{
    switch(width)
    {
    case 59:
        return 64;
    case 111:
        return 112;
    case 203:
        return 208;
    case 406:
        return 416;
    default:
        return 0;
    }
}

std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition> bwdPitchCopyKernelDefinition(
    int width, bool pack, const hipdnn_plugin_sdk::ingestor::KernelDefinition& attention)
{
    const char* symbol = bwdPitchCopySymbol(width, pack);
    if(symbol == nullptr)
    {
        return std::nullopt;
    }
    static constexpr const char* REL_PATH
        = "HipGfx1250Sdpa/bwd_pitch_copy/gfx1250_bwd_pitch_copy.kdp.json";
    struct Candidate
    {
        std::filesystem::path kdpPath;
        std::filesystem::path treeRoot;
    };
    std::vector<Candidate> candidates;
    if(!attention.treeRoot.empty())
    {
        candidates.push_back({attention.treeRoot / REL_PATH, attention.treeRoot});
        candidates.push_back({attention.treeRoot / "gfx1250" / REL_PATH, attention.treeRoot});
    }
    if(!attention.originDirectory.empty())
    {
        const auto attentionRoot
            = attention.treeRoot.empty() ? attention.originDirectory : attention.treeRoot;
        candidates.push_back(
            {attention.originDirectory / "bwd_pitch_copy" / "gfx1250_bwd_pitch_copy.kdp.json",
             attentionRoot});
        if(!attention.treeRoot.empty())
        {
            candidates.push_back(
                {attention.originDirectory.parent_path() / REL_PATH, attentionRoot});
        }
    }
    if(attention.treeRoot.empty())
    {
        for(const auto& root :
            hip_kernel_provider::kernel_ingestor_engine::descriptorSearchDirectories())
        {
            candidates.push_back({root / "gfx1250" / REL_PATH, root});
            candidates.push_back({root / REL_PATH, root});
        }
    }
    std::optional<PackedModuleSpec> spec;
    std::filesystem::path matchedKdpPath;
    std::filesystem::path matchedTreeRoot;
    for(const auto& candidate : candidates)
    {
        const auto verifiedKdp
            = verifyContainedRegularFileWithoutLinks(candidate.kdpPath, candidate.treeRoot);
        if(verifiedKdp.has_value())
        {
            spec = parseBwdPitchCopyKdp(*verifiedKdp, candidate.treeRoot);
            if(spec.has_value())
            {
                matchedKdpPath = *verifiedKdp;
                matchedTreeRoot = candidate.treeRoot;
                break;
            }
        }
    }
    if(!spec.has_value())
    {
        return std::nullopt;
    }
    hipdnn_plugin_sdk::ingestor::KernelDefinition def;
    def.name = spec->label.empty() ? std::string(symbol) : spec->label;
    def.originDirectory = matchedKdpPath.parent_path();
    def.treeRoot = matchedTreeRoot;
    def.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK;
    def.source.library = spec->library;
    def.source.tocKey = spec->tocKey;
    def.source.symbol = symbol;
    def.source.sha256 = spec->sha256;
    return def;
}
} // namespace hip_kernel_provider::kernel_ingestor_engine

namespace hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward
{
namespace
{
constexpr unsigned int THREADS = 256;
constexpr unsigned int PADDED_THREADS = 128;
constexpr int KEYS_PER_TILE = 16;
} // namespace

hipError_t resolveKernels(hipModule_t module, const Geometry& g)
{
    if(g.paddedMha)
    {
        return resolveSymbol(module, "hkp_single_visible_padded_mha");
    }
    if(const auto status = resolveSymbol(module, "hkp_single_visible_key"); status != hipSuccess)
    {
        return status;
    }
    return resolveSymbol(module, "hkp_single_visible_invisible_keys");
}

hipError_t launch(hipModule_t module, hipStream_t stream, const Geometry& g, Buffers buffers)
{
    Geometry gCopy = g;
    Buffers bCopy = buffers;
    if(g.paddedMha)
    {
        const auto tiles = static_cast<unsigned int>((g.keys + KEYS_PER_TILE - 1) / KEYS_PER_TILE);
        std::array<void*, 2> params = {&gCopy, &bCopy};
        return launchKernel(module,
                            "hkp_single_visible_padded_mha",
                            tiles,
                            static_cast<unsigned int>(g.heads),
                            static_cast<unsigned int>(g.batch),
                            PADDED_THREADS,
                            1,
                            1,
                            stream,
                            params.data());
    }
    if(g.keys > 1)
    {
        const auto elements = (g.keys - int64_t{1}) * DQK;
        constexpr int64_t CHUNK = static_cast<int64_t>(THREADS) * 8;
        constexpr int64_t MAX_BLOCKS_PER_BATCH = 512;
        const auto blocks = (elements + CHUNK - 1) / CHUNK;
        const auto gridX = static_cast<unsigned int>(
            blocks < MAX_BLOCKS_PER_BATCH ? blocks : MAX_BLOCKS_PER_BATCH);
        int keys = g.keys;
        auto* dk = static_cast<uint16_t*>(buffers.data[DK]);
        auto* dv = static_cast<uint16_t*>(buffers.data[DV]);
        std::array<void*, 3> params = {&keys, static_cast<void*>(&dk), static_cast<void*>(&dv)};
        if(const auto status = launchKernel(module,
                                            "hkp_single_visible_invisible_keys",
                                            gridX,
                                            static_cast<unsigned int>(g.batch),
                                            2,
                                            THREADS,
                                            1,
                                            1,
                                            stream,
                                            params.data());
           status != hipSuccess)
        {
            return status;
        }
    }
    std::array<void*, 2> params = {&gCopy, &bCopy};
    return launchKernel(module,
                        "hkp_single_visible_key",
                        static_cast<unsigned int>(g.batch),
                        1,
                        1,
                        THREADS,
                        1,
                        1,
                        stream,
                        params.data());
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward

namespace hip_kernel_provider::gfx1250_sdpa_engine::short_mha_backward
{
namespace
{
constexpr int DELTA_WAVES = 4;

const char* shortMhaSymbol(int heads)
{
    switch(heads)
    {
    case 4:
        return "hkp_short_mha_bwd_4";
    case 8:
        return "hkp_short_mha_bwd_8";
    case 16:
        return "hkp_short_mha_bwd_16";
    case 32:
        return "hkp_short_mha_bwd_32";
    default:
        return nullptr;
    }
}
} // namespace

hipError_t resolveKernels(hipModule_t module, int heads)
{
    const char* sym = shortMhaSymbol(heads);
    return sym != nullptr ? resolveSymbol(module, sym) : hipErrorInvalidValue;
}

hipError_t launch(hipModule_t module, hipStream_t stream, int heads, float scale, Buffers buffers)
{
    const char* sym = shortMhaSymbol(heads);
    if(sym == nullptr)
    {
        return hipErrorInvalidValue;
    }
    Buffers bCopy = buffers;
    float sCopy = scale;
    std::array<void*, 2> params = {&bCopy, &sCopy};
    return launchKernel(
        module, sym, 1, static_cast<unsigned int>(heads), 2, THREADS, 1, 1, stream, params.data());
}

hipError_t resolveKvOwnedKernels(hipModule_t module)
{
    for(const char* sym :
        {"hkp_short_mha_prepare_delta", "hkp_short_mha_kv_owned", "hkp_short_mha_reduce_dq"})
    {
        if(const auto status = resolveSymbol(module, sym); status != hipSuccess)
        {
            return status;
        }
    }
    return hipSuccess;
}

hipError_t launchKvOwned(hipModule_t module,
                         hipStream_t stream,
                         int seq,
                         int heads,
                         float scale,
                         Buffers buffers,
                         float* partials,
                         float* delta)
{
    Buffers bCopy = buffers;
    int seqCopy = seq;
    int headsCopy = heads;
    float scaleCopy = scale;
    float* deltaCopy = delta;
    float* partialsCopy = partials;

    std::array<void*, 4> p1 = {&bCopy, &seqCopy, &headsCopy, static_cast<void*>(&deltaCopy)};
    if(const auto status = launchKernel(module,
                                        "hkp_short_mha_prepare_delta",
                                        static_cast<unsigned int>(seq),
                                        static_cast<unsigned int>(heads / DELTA_WAVES),
                                        1,
                                        static_cast<unsigned int>(DELTA_WAVES * THREADS),
                                        1,
                                        1,
                                        stream,
                                        p1.data());
       status != hipSuccess)
    {
        return status;
    }

    const float* constDelta = delta;
    std::array<void*, 6> p2 = {&bCopy,
                               &seqCopy,
                               &headsCopy,
                               &scaleCopy,
                               static_cast<void*>(&constDelta),
                               static_cast<void*>(&partialsCopy)};
    if(const auto status = launchKernel(module,
                                        "hkp_short_mha_kv_owned",
                                        static_cast<unsigned int>(seq / SEQUENCE),
                                        static_cast<unsigned int>(heads),
                                        2,
                                        THREADS,
                                        1,
                                        1,
                                        stream,
                                        p2.data());
       status != hipSuccess)
    {
        return status;
    }

    const float* constPartials = partials;
    std::array<void*, 5> p3
        = {&bCopy, &seqCopy, &headsCopy, &scaleCopy, static_cast<void*>(&constPartials)};
    return launchKernel(module,
                        "hkp_short_mha_reduce_dq",
                        static_cast<unsigned int>(seq * HEAD_DIM / 128),
                        static_cast<unsigned int>(heads),
                        1,
                        128,
                        1,
                        1,
                        stream,
                        p3.data());
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::short_mha_backward

namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_backward
{
namespace
{
constexpr unsigned int THREADS = 128;
constexpr uint64_t WAVES = 4;
constexpr unsigned int MAX_BLOCKS = 65535;

unsigned int blocks(uint64_t count, uint64_t perBlock)
{
    const uint64_t n = count / perBlock + (count % perBlock != 0 ? 1ULL : 0ULL);
    return n > MAX_BLOCKS ? MAX_BLOCKS : static_cast<unsigned int>(n);
}
} // namespace

hipError_t resolveKernels(hipModule_t module)
{
    for(const char* sym : {"hkp_fp32_bwd_query_partial0",
                           "hkp_fp32_bwd_query_partial1",
                           "hkp_fp32_bwd_key",
                           "hkp_fp32_bwd_reduce_bias",
                           "hkp_fp32_bwd_reduce_scalar_bias"})
    {
        if(const auto status = resolveSymbol(module, sym); status != hipSuccess)
        {
            return status;
        }
    }
    return hipSuccess;
}

hipError_t
    launch(hipModule_t module, const Problem& problem, const Buffers& buffers, hipStream_t stream)
{
    const Problem& p = problem;
    const Buffers& t = buffers;
    const bool storeBias = t.data[DBIAS] != nullptr && p.dbiasBatch == p.batch
                           && p.dbiasHeads == p.heads && p.dbiasQueries == p.sq
                           && p.dbiasKeys == p.sk;
    uint64_t queries = static_cast<uint64_t>(p.batch) * static_cast<uint64_t>(p.heads)
                       * static_cast<uint64_t>(p.sq);
    uint64_t keyRows = static_cast<uint64_t>(p.batch) * static_cast<uint64_t>(p.keyHeads)
                       * static_cast<uint64_t>(p.sk);
    uint64_t rows = p.keyHeads == p.valueHeads
                        ? keyRows
                        : keyRows
                              + static_cast<uint64_t>(p.batch) * static_cast<uint64_t>(p.valueHeads)
                                    * static_cast<uint64_t>(p.sk);

    Problem pCopy = p;
    Buffers tCopy = t;
    bool storeBiasCopy = t.biasPartials != nullptr ? false : storeBias;
    std::array<void*, 4> qParams = {&pCopy, &tCopy, &queries, &storeBiasCopy};
    if(const auto status = launchKernel(module,
                                        t.biasPartials != nullptr ? "hkp_fp32_bwd_query_partial1"
                                                                  : "hkp_fp32_bwd_query_partial0",
                                        blocks(queries, WAVES),
                                        1,
                                        1,
                                        THREADS,
                                        1,
                                        1,
                                        stream,
                                        qParams.data());
       status != hipSuccess)
    {
        return status;
    }

    std::array<void*, 4> kParams = {&pCopy, &tCopy, &keyRows, &rows};
    if(const auto status = launchKernel(module,
                                        "hkp_fp32_bwd_key",
                                        blocks(rows, WAVES),
                                        1,
                                        1,
                                        THREADS,
                                        1,
                                        1,
                                        stream,
                                        kParams.data());
       status != hipSuccess)
    {
        return status;
    }

    if(t.biasPartials != nullptr)
    {
        std::array<void*, 2> sParams = {&tCopy, &queries};
        return launchKernel(module,
                            "hkp_fp32_bwd_reduce_scalar_bias",
                            1,
                            1,
                            1,
                            THREADS,
                            1,
                            1,
                            stream,
                            sParams.data());
    }
    if(t.data[DBIAS] != nullptr && !storeBias)
    {
        uint64_t count = static_cast<uint64_t>(p.dbiasBatch) * static_cast<uint64_t>(p.dbiasHeads)
                         * static_cast<uint64_t>(p.dbiasQueries)
                         * static_cast<uint64_t>(p.dbiasKeys);
        std::array<void*, 3> bParams = {&pCopy, &tCopy, &count};
        return launchKernel(module,
                            "hkp_fp32_bwd_reduce_bias",
                            blocks(count, 1),
                            1,
                            1,
                            THREADS,
                            1,
                            1,
                            stream,
                            bParams.data());
    }
    return hipSuccess;
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_backward

namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_prefix
{
namespace
{
constexpr int D = 128;
constexpr int CHUNK = 64;
constexpr int TILE_Q = 8;
constexpr int MAX_H = 16;
constexpr int MAX_Q = 640;
constexpr int MAX_KV = 1024;
constexpr uint64_t MAX_BYTES = 8ULL * 1024ULL * 1024ULL;
constexpr int ONLINE_H = 8;
constexpr int ONLINE_HK = 2;
constexpr int ONLINE_SQ = 384;
constexpr int ONLINE_SK = 768;
constexpr int ONLINE_Q = 16;

int splits(const Shape& p, int q)
{
    const int n = q + 1 < p.sk ? q + 1 : p.sk;
    return (n + CHUNK - 1) / CHUNK;
}

uint64_t multiRows(const Shape& p)
{
    return p.sq > CHUNK ? static_cast<uint64_t>(p.sq - CHUNK) : 0;
}

uint64_t tailStates(const Shape& p)
{
    uint64_t total = 0;
    for(int q = CHUNK; q < p.sq; ++q)
    {
        const int rowSplits = splits(p, q);
        if(rowSplits > 1)
        {
            total += static_cast<uint64_t>(rowSplits - 1);
        }
    }
    return total;
}

bool packedBshd(Stride stride, int heads, int channels)
{
    return stride.h == channels && stride.s == static_cast<int64_t>(heads) * channels;
}

bool onlineShape(const Shape& p)
{
    return p.h == ONLINE_H && p.hk == ONLINE_HK && p.sq == ONLINE_SQ && p.sk == ONLINE_SK
           && packedBshd(p.q, ONLINE_H, D) && packedBshd(p.k, ONLINE_HK, D)
           && packedBshd(p.v, ONLINE_HK, D) && packedBshd(p.o, ONLINE_H, D)
           && packedBshd(p.lse, ONLINE_H, 1) && std::isfinite(p.scale);
}

uint64_t workspace(const Shape& p)
{
    if(p.h < 1 || p.h > MAX_H || p.sq < 1 || p.sq > MAX_Q || p.sk < 1 || p.sk > MAX_KV)
    {
        return UINT64_MAX;
    }
    const uint64_t bytes
        = static_cast<uint64_t>(p.h) * (tailStates(p) * (D + 2) + 2 * multiRows(p)) * sizeof(float);
    return bytes <= MAX_BYTES ? bytes : UINT64_MAX;
}
} // namespace

hipError_t resolveKernels(hipModule_t module, bool onlineSchedule)
{
    if(onlineSchedule)
    {
        return resolveSymbol(module, "hkp_fp32_prefix_online");
    }
    if(const auto status = resolveSymbol(module, "hkp_fp32_prefix_slice"); status != hipSuccess)
    {
        return status;
    }
    return resolveSymbol(module, "hkp_fp32_prefix_merge");
}

uint64_t workspaceBytes(const Shape& shape)
{
    return workspace(shape);
}

hipError_t launch(hipModule_t module,
                  const Shape& shape,
                  const Buffers& buffers,
                  uint64_t bytes,
                  hipStream_t stream)
{
    const Shape& p = shape;
    const Buffers& t = buffers;
    const uint64_t needed = workspace(p);
    if(needed == UINT64_MAX || bytes < needed || (needed != 0 && t.ws == nullptr))
    {
        return hipErrorInvalidValue;
    }
    Shape pCopy = p;
    Buffers tCopy = t;
    const int n = splits(p, p.sq - 1);
    std::array<void*, 2> params = {&pCopy, &tCopy};
    if(const auto status = launchKernel(module,
                                        "hkp_fp32_prefix_slice",
                                        static_cast<unsigned int>((p.sq + TILE_Q - 1) / TILE_Q),
                                        static_cast<unsigned int>(p.h),
                                        static_cast<unsigned int>(n),
                                        D,
                                        1,
                                        1,
                                        stream,
                                        params.data());
       status != hipSuccess || n == 1)
    {
        return status;
    }
    return launchKernel(module,
                        "hkp_fp32_prefix_merge",
                        static_cast<unsigned int>(p.sq - CHUNK),
                        static_cast<unsigned int>(p.h),
                        1,
                        D,
                        1,
                        1,
                        stream,
                        params.data());
}

uint64_t onlineWorkspaceBytes(const Shape& shape)
{
    return onlineShape(shape) ? 0 : UINT64_MAX;
}

hipError_t launchOnline(hipModule_t module,
                        const Shape& shape,
                        const Buffers& buffers,
                        uint64_t bytes,
                        hipStream_t stream)
{
    static_cast<void>(bytes);
    const Shape& p = shape;
    const Buffers& t = buffers;
    if(!onlineShape(p) || t.q == nullptr || t.k == nullptr || t.v == nullptr || t.o == nullptr
       || t.lse == nullptr
       || (reinterpret_cast<uintptr_t>(t.q) | reinterpret_cast<uintptr_t>(t.k)
           | reinterpret_cast<uintptr_t>(t.v))
                  % 8
              != 0)
    {
        return hipErrorInvalidValue;
    }
    float scaleCopy = p.scale;
    Buffers tCopy = t;
    std::array<void*, 2> params = {&scaleCopy, &tCopy};
    return launchKernel(module,
                        "hkp_fp32_prefix_online",
                        static_cast<unsigned int>(ONLINE_SQ / ONLINE_Q),
                        static_cast<unsigned int>(ONLINE_H),
                        1,
                        D,
                        1,
                        1,
                        stream,
                        params.data());
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_prefix

namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv
{
namespace
{
constexpr int R = QUERY_TILE;
constexpr int N = 32;

size_t dimIndex(int dim)
{
    switch(dim)
    {
    case 64:
        return 0;
    case HEAD_DIM:
        return 1;
    case 256:
        return 2;
    default:
        return 3;
    }
}

bool validDim(int dim)
{
    return dimIndex(dim) < 3;
}

const char* denseSegSymbol(bool bf16, const Forward& p)
{
    static constexpr std::array<const char*, 36> SYMBOLS = {
        "hkp_splitkv_seg_fp16_64_s0_a0_m0",  "hkp_splitkv_seg_fp16_64_s0_a1_m0",
        "hkp_splitkv_seg_fp16_64_s0_a0_m1",  "hkp_splitkv_seg_fp16_64_s1_a0_m0",
        "hkp_splitkv_seg_fp16_64_s1_a1_m0",  "hkp_splitkv_seg_fp16_64_s1_a0_m1",
        "hkp_splitkv_seg_fp16_128_s0_a0_m0", "hkp_splitkv_seg_fp16_128_s0_a1_m0",
        "hkp_splitkv_seg_fp16_128_s0_a0_m1", "hkp_splitkv_seg_fp16_128_s1_a0_m0",
        "hkp_splitkv_seg_fp16_128_s1_a1_m0", "hkp_splitkv_seg_fp16_128_s1_a0_m1",
        "hkp_splitkv_seg_fp16_256_s0_a0_m0", "hkp_splitkv_seg_fp16_256_s0_a1_m0",
        "hkp_splitkv_seg_fp16_256_s0_a0_m1", "hkp_splitkv_seg_fp16_256_s1_a0_m0",
        "hkp_splitkv_seg_fp16_256_s1_a1_m0", "hkp_splitkv_seg_fp16_256_s1_a0_m1",
        "hkp_splitkv_seg_bf16_64_s0_a0_m0",  "hkp_splitkv_seg_bf16_64_s0_a1_m0",
        "hkp_splitkv_seg_bf16_64_s0_a0_m1",  "hkp_splitkv_seg_bf16_64_s1_a0_m0",
        "hkp_splitkv_seg_bf16_64_s1_a1_m0",  "hkp_splitkv_seg_bf16_64_s1_a0_m1",
        "hkp_splitkv_seg_bf16_128_s0_a0_m0", "hkp_splitkv_seg_bf16_128_s0_a1_m0",
        "hkp_splitkv_seg_bf16_128_s0_a0_m1", "hkp_splitkv_seg_bf16_128_s1_a0_m0",
        "hkp_splitkv_seg_bf16_128_s1_a1_m0", "hkp_splitkv_seg_bf16_128_s1_a0_m1",
        "hkp_splitkv_seg_bf16_256_s0_a0_m0", "hkp_splitkv_seg_bf16_256_s0_a1_m0",
        "hkp_splitkv_seg_bf16_256_s0_a0_m1", "hkp_splitkv_seg_bf16_256_s1_a0_m0",
        "hkp_splitkv_seg_bf16_256_s1_a1_m0", "hkp_splitkv_seg_bf16_256_s1_a0_m1",
    };
    const size_t d = dimIndex(p.dim);
    if(d >= 3)
    {
        return nullptr;
    }
    const bool masked = p.left >= 0 || p.right >= 0;
    size_t mode = 0;
    if(masked)
    {
        mode = 2;
    }
    else if(p.sk % N == 0)
    {
        mode = 1;
    }
    const size_t idx = (static_cast<size_t>(bf16) * size_t{18}) + (d * size_t{6})
                       + (static_cast<size_t>(p.splits == 1) * size_t{3}) + mode;
    return SYMBOLS[idx];
}

const char* pagedSegSymbol(bool bf16, const Forward& p)
{
    static constexpr std::array<const char*, 12> SYMBOLS = {
        "hkp_splitkv_paged_fp16_64_s0",
        "hkp_splitkv_paged_fp16_64_s1",
        "hkp_splitkv_paged_fp16_128_s0",
        "hkp_splitkv_paged_fp16_128_s1",
        "hkp_splitkv_paged_fp16_256_s0",
        "hkp_splitkv_paged_fp16_256_s1",
        "hkp_splitkv_paged_bf16_64_s0",
        "hkp_splitkv_paged_bf16_64_s1",
        "hkp_splitkv_paged_bf16_128_s0",
        "hkp_splitkv_paged_bf16_128_s1",
        "hkp_splitkv_paged_bf16_256_s0",
        "hkp_splitkv_paged_bf16_256_s1",
    };
    const size_t d = dimIndex(p.dim);
    if(d >= 3)
    {
        return nullptr;
    }
    const size_t idx = (static_cast<size_t>(bf16) * size_t{6}) + (d * size_t{2})
                       + static_cast<size_t>(p.splits == 1);
    return SYMBOLS[idx];
}

const char* mergeSymbol(bool bf16, int dim)
{
    static constexpr std::array<const char*, 6> SYMBOLS = {
        "hkp_splitkv_merge_fp16_64",
        "hkp_splitkv_merge_fp16_128",
        "hkp_splitkv_merge_fp16_256",
        "hkp_splitkv_merge_bf16_64",
        "hkp_splitkv_merge_bf16_128",
        "hkp_splitkv_merge_bf16_256",
    };
    const size_t d = dimIndex(dim);
    if(d >= 3)
    {
        return nullptr;
    }
    return SYMBOLS[(static_cast<size_t>(bf16) * size_t{3}) + d];
}
} // namespace

hipError_t resolveKernels(hipModule_t module, bool bf16, bool paged, const Forward& shape)
{
    if(!validDim(shape.dim))
    {
        return hipErrorInvalidValue;
    }
    const char* seg = paged ? pagedSegSymbol(bf16, shape) : denseSegSymbol(bf16, shape);
    if(const auto status = resolveSymbol(module, seg); status != hipSuccess)
    {
        return status;
    }
    if(shape.splits == 1)
    {
        return hipSuccess;
    }
    return resolveSymbol(module, mergeSymbol(bf16, shape.dim));
}

hipError_t launchForward(
    hipModule_t module, bool bf16, const Forward& shape, const Buffers& buffers, hipStream_t stream)
{
    if(!validDim(shape.dim))
    {
        return hipErrorInvalidValue;
    }
    Forward pCopy = shape;
    Buffers tCopy = buffers;
    std::array<void*, 2> params = {&pCopy, &tCopy};
    const auto gridX
        = static_cast<unsigned int>((shape.heads / shape.kvHeads * shape.sq + R - 1) / R);
    const auto gridY = static_cast<unsigned int>(shape.batch * shape.kvHeads);
    const auto gridZ = static_cast<unsigned int>(shape.splits);
    const char* seg = denseSegSymbol(bf16, shape);
    if(const auto status
       = launchKernel(module, seg, gridX, gridY, gridZ, 128, 1, 1, stream, params.data());
       status != hipSuccess || shape.splits == 1)
    {
        return status;
    }
    const int64_t nrows = static_cast<int64_t>(shape.batch) * shape.heads * shape.sq;
    return launchKernel(module,
                        mergeSymbol(bf16, shape.dim),
                        static_cast<unsigned int>((nrows + 3) / 4),
                        1,
                        1,
                        128,
                        1,
                        1,
                        stream,
                        params.data());
}

hipError_t launchPagedForward(hipModule_t module,
                              bool bf16,
                              const PagedForward& shape,
                              const PagedBuffers& buffers,
                              hipStream_t stream)
{
    const Forward& p = shape.base;
    if(!validDim(p.dim))
    {
        return hipErrorInvalidValue;
    }
    PagedForward pCopy = shape;
    PagedBuffers tCopy = buffers;
    std::array<void*, 2> params = {&pCopy, &tCopy};
    const auto gridX = static_cast<unsigned int>((p.heads / p.kvHeads * p.sq + R - 1) / R);
    const auto gridY = static_cast<unsigned int>(p.batch * p.kvHeads);
    const auto gridZ = static_cast<unsigned int>(p.splits);
    const char* seg = pagedSegSymbol(bf16, p);
    if(const auto status
       = launchKernel(module, seg, gridX, gridY, gridZ, 128, 1, 1, stream, params.data());
       status != hipSuccess || p.splits == 1)
    {
        return status;
    }
    Forward baseCopy = p;
    Buffers baseBufCopy = buffers.base;
    std::array<void*, 2> mergeParams = {&baseCopy, &baseBufCopy};
    const int64_t nrows = static_cast<int64_t>(p.batch) * p.heads * p.sq;
    return launchKernel(module,
                        mergeSymbol(bf16, p.dim),
                        static_cast<unsigned int>((nrows + 3) / 4),
                        1,
                        1,
                        128,
                        1,
                        1,
                        stream,
                        mergeParams.data());
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv
