// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose; see FlydslSdpaRdnaNative.cpp.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/HiprtcKernelCompiler.hpp"
#include "compilation/IKernelCompiler.hpp"
#include "compilation/KernelCompileOptions.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaCommon.hpp"

/**
 * @file FlydslSdpaRdnaDecodeNative.cpp
 * @brief The flyDSL RDNA SDPA decode pack's native half: kernel matching, scoring,
 *        dispatch, and the one function that registers them.
 *
 * Its objects are compiled ahead of time from
 * `flydsl/kernels_src/kernels/attention_rdna/flash_attn_decode_rdna.py`: the GQA group's
 * query heads and the query positions packed into 16-row tiles, the keys split across
 * workgroups, and a second kernel in the same object that merges the splits. A different
 * algorithm from the prefill kernel's, with its own argument lists, launch and workspace,
 * so it is an engine of its own (`hipkernel:flydsl_sdpa_rdna_decode`) rather than a knob of
 * the prefill one's. The two share the graph matcher and the checks in
 * FlydslSdpaRdnaCommon.hpp. This matcher declines only what the kernel cannot compute;
 * which of the two engines serves a graph both can is the heuristic's to decide.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

using namespace flydsl_sdpa_rdna;

// Per-device restrictions for the concrete WMMA K32 cohort.
constexpr std::string_view GFX1250_ARCH = "gfx1250";
constexpr int64_t GFX1250_WORKSPACE_CAP = int64_t{64} * 1024 * 1024;

bool isGfx1250DecodeDevice(const MatchContext& context)
{
    const std::string_view arch = context.deviceProperties.gcnArchName;
    return arch.substr(0, arch.find(':')) == GFX1250_ARCH;
}

// The contract with the installed descriptor files, which restate these same strings.
constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.flydsl_sdpa_rdna_decode.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "hipkernel.flydsl_sdpa_rdna_decode.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.flydsl_sdpa_rdna_decode.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.flydsl_sdpa_rdna_decode.dispatch";

/// The decode object's second kernel, which combines its KV splits. Same code object, so
/// it is loaded from the same archive entry by this symbol.
constexpr std::string_view MERGE_SYMBOL_FIELD = "merge_symbol";

/// The decode kernel packs the GQA group's query heads and the query positions into 16-row
/// tiles, one workgroup per tile along the grid's second dimension, as many tiles as fit it.
constexpr int64_t DECODE_ROWS = 16;
constexpr int64_t DECODE_MAX_ROW_TILES = 65535;
/// Waves per decode workgroup, keys per wave per step, and threads per merge workgroup:
/// the geometry the decode kernel and its merge were built with.
constexpr int64_t DECODE_WAVES = 4;
constexpr int64_t DECODE_TILE = 32;
constexpr int64_t DECODE_MERGE_THREADS = 64;
/// f32 statistics per split row of the workspace: the row's max (natural-log units) and its
/// sum, kept apart so the merge weighs a split by its sum even where max + ln(sum) would
/// round to the max (a lowest-finite bias on every key).
constexpr int64_t DECODE_SPLIT_STATS = 2;
/// Split-count bounds: a split should give each wave at least this many tiles, the splits
/// together should roughly fill the device, and never more than this many.
constexpr int64_t DECODE_MIN_TILES_PER_WAVE = 8;
constexpr int64_t DECODE_MAX_SPLITS = 64;
/// Compute units assumed when the device does not report its count.
constexpr int64_t DECODE_FALLBACK_COMPUTE_UNITS = 32;
/// Decode workgroups to aim for per reported unit. RDNA reports workgroup processors --
/// two CUs each -- in multiProcessorCount, so one workgroup per unit leaves half the
/// device idle at small batch; two fill it, and more splits than that cost more in the
/// merge and the shorter KV runs than they recover (measured on gfx1151).
constexpr int64_t DECODE_WORKGROUPS_PER_UNIT = 2;

/// A decode object's launch tile: its column split, and the 16-row tile it was built for.
std::optional<int64_t> decodeColumnSplit(const KernelDefinition& kernel)
{
    const auto blockM = integerMetadata(kernel, BLOCK_M_FIELD);
    const auto dvSplit = integerMetadata(kernel, DV_SPLIT_FIELD);
    if(blockM != DECODE_ROWS || !dvSplit.has_value() || *dvSplit <= 0)
    {
        return std::nullopt;
    }
    return dvSplit;
}

/// Whether a decode object takes several row tiles. The bias objects are built for one:
/// they already use the whole register file at head_dim 128 and up, and the row index a
/// tiled launch holds through the KV loop spills there.
bool decodeRowTiled(const KernelDefinition& kernel)
{
    return integerMetadata(kernel, HAS_BIAS_FIELD) == 0;
}

/// The decode launch's row tiles: (Hq / Hk) * Sq rows, 16 to a tile, or one.
int64_t decodeRowTiles(const SdpaProblem& problem, bool rowTiled)
{
    return rowTiled ? ((problem.numHeads / problem.numKvHeads) * problem.seqLenQ + DECODE_ROWS - 1)
                          / DECODE_ROWS
                    : 1;
}

/// How many KV splits a decode launch uses: enough workgroups to roughly fill the device
/// (DECODE_WORKGROUPS_PER_UNIT per reported unit), but no split so short that its waves have little to stream, and at most
/// DECODE_MAX_SPLITS. Deterministic in the problem and the device, so workspaceBytes and
/// prepare agree.
int64_t decodeSplits(const SdpaProblem& problem, int64_t rowTiles, int computeUnits)
{
    const int64_t units = (computeUnits > 0 ? computeUnits : DECODE_FALLBACK_COMPUTE_UNITS)
                          * DECODE_WORKGROUPS_PER_UNIT;
    const int64_t groups = std::max<int64_t>(1, problem.batch * problem.numKvHeads * rowTiles);
    const int64_t tiles = (problem.seqLenKv + DECODE_TILE - 1) / DECODE_TILE;
    const int64_t byWork = std::max<int64_t>(1, tiles / (DECODE_WAVES * DECODE_MIN_TILES_PER_WAVE));
    const int64_t byDevice = std::max<int64_t>(1, units / groups);
    return std::min({byWork, byDevice, DECODE_MAX_SPLITS});
}

/// Raw gfx1250 receipts favored powers of two: 4/8 splits for 512/1024 keys at
/// low occupancy, 16 for a lightly loaded 2K cache, and 32 for sparse 16K–32K
/// caches. Saturated 2K shapes were best at 1–2. Count column tiles as workgroups:
/// at D=256 with 8/16 batches of 16 KV heads the winners were 4/2 splits.
int64_t gfx1250DecodeSplits(const SdpaProblem& problem, int64_t rowTiles, int64_t dvSplit)
{
    const auto groups = checkedProduct({problem.batch, problem.numKvHeads, rowTiles, dvSplit});
    if(!groups.has_value() || *groups <= 0)
    {
        return 1;
    }
    const int64_t targetGroups = problem.headDim == 256 ? 1024 : 256;
    const auto byDevice = std::max<int64_t>(2, targetGroups / *groups);
    const auto keysPerSplit
        = problem.seqLenKv <= 1024 || (problem.headDim == 256 && *groups <= 8) ? 128 : 256;
    const auto byWork = problem.seqLenKv / keysPerSplit;
    const auto bytesPerSplit = checkedProduct({problem.batch,
                                               problem.numHeads,
                                               problem.seqLenQ,
                                               problem.headDimV + DECODE_SPLIT_STATS,
                                               static_cast<int64_t>(sizeof(float))});
    const auto byWorkspace = bytesPerSplit.has_value() && *bytesPerSplit > 0
                                 ? GFX1250_WORKSPACE_CAP / *bytesPerSplit
                                 : int64_t{0};
    const auto limit = std::min({int64_t{32}, byWork, byDevice, byWorkspace});
    int64_t splits = 1;
    while(splits * 2 <= limit)
    {
        splits *= 2;
    }
    return splits;
}

int64_t decodeSplitsFor(const MatchContext& context,
                        int64_t dvSplit,
                        const SdpaProblem& problem,
                        int64_t rowTiles)
{
    return isGfx1250DecodeDevice(context)
               ? gfx1250DecodeSplits(problem, rowTiles, dvSplit)
               : decodeSplits(problem, rowTiles, context.deviceProperties.multiProcessorCount);
}

/// The split workspace: a normalized f32 partial O and its row's max and sum per (batch,
/// query head, query position, split), or nothing when one split writes O directly.
std::optional<size_t> decodeWorkspaceBytes(const SdpaProblem& problem, int64_t splits)
{
    if(splits <= 1)
    {
        return size_t{0};
    }
    const auto elements = checkedProduct({problem.batch,
                                          problem.numHeads,
                                          problem.seqLenQ,
                                          splits,
                                          problem.headDimV + DECODE_SPLIT_STATS});
    if(!elements.has_value())
    {
        return std::nullopt;
    }
    return static_cast<size_t>(*elements) * sizeof(float);
}

/// The element span a decode object's 32-bit bias offsets reach: the GQA group's heads plus the
/// query positions and keys (with the tile overread) of one (batch, head) slice. nullopt past
/// int64.
std::optional<int64_t> decodeBiasSpan(const SdpaProblem& problem, const BiasStrides& strides)
{
    const auto lastHead = checkedProduct({problem.numHeads / problem.numKvHeads - 1, strides[1]});
    const auto lastQuery = checkedProduct({problem.seqLenQ - 1, strides[2]});
    const auto lastKey = checkedProduct({problem.seqLenKv - 1 + KV_TILE_OVERREAD, strides[3]});
    if(!lastHead.has_value() || !lastQuery.has_value() || !lastKey.has_value()
       || *lastHead > std::numeric_limits<int64_t>::max() - *lastKey
       || *lastQuery > std::numeric_limits<int64_t>::max() - *lastKey - *lastHead)
    {
        return std::nullopt;
    }
    return *lastHead + *lastQuery + *lastKey;
}

/// Whether a decode object's 32-bit bias offsets reach every row of its tile: they span the
/// GQA group's heads as well as the query positions and keys of one (batch, head) slice.
bool decodeBiasFits(const SdpaProblem& problem,
                    const BiasStrides& strides,
                    data_objects::DataType biasType)
{
    const auto span = decodeBiasSpan(problem, strides);
    return span.has_value() && *span <= biasSliceElementLimit(biasType);
}

/// Why decodeBiasFits() failed, for the decline log: the GQA group's span against the bias
/// type's element limit.
std::string describeDecodeBiasDecline(const data_objects::TensorAttributes& bias,
                                      const SdpaProblem& problem,
                                      const BiasStrides& strides)
{
    const auto span = decodeBiasSpan(problem, strides);
    return sdpa_graph::describeOperand("bias", bias) + ": one GQA group ("
           + std::to_string(problem.numHeads / problem.numKvHeads)
           + " query heads per KV head) spans "
           + (span.has_value() ? std::to_string(*span) + " elements"
                               : std::string("more than 2^63 elements"))
           + ", past the 32-bit buffer limit of "
           + std::to_string(biasSliceElementLimit(bias.data_type())) + " elements";
}

/// One past the last element @p tensor's dims and strides reach, or nullopt past int64.
std::optional<int64_t> wholeTensorElements(const data_objects::TensorAttributes& tensor)
{
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    if(dims == nullptr || strides == nullptr || dims->size() != strides->size())
    {
        return std::nullopt;
    }
    int64_t last = 1;
    for(flatbuffers::uoffset_t axis = 0; axis < dims->size(); ++axis)
    {
        const auto reach = checkedProduct({dims->Get(axis) - 1, strides->Get(axis)});
        if(!reach.has_value() || *reach > INT32_LIMIT)
        {
            return std::nullopt;
        }
        last += *reach;
    }
    return last;
}

/// Whether the merge kernel's 32-bit element offsets reach everything it addresses: it
/// indexes the split workspace by (row, split, column) and O and the LSE through their
/// strides over the whole tensor, not one (batch, head) slice.
bool decodeMergeReaches(const MatchContext& context,
                        const BoundTokens& bound,
                        const SdpaProblem& problem,
                        int64_t splits)
{
    const auto workspace = checkedProduct({problem.batch,
                                           problem.numHeads,
                                           problem.seqLenQ,
                                           splits,
                                           problem.headDimV + DECODE_SPLIT_STATS});
    if(!workspace.has_value() || *workspace > INT32_LIMIT)
    {
        return false;
    }
    for(const auto token : {O_TOKEN, STATS_TOKEN})
    {
        const auto uid = tryGetBoundInt(bound, token);
        if(!uid.has_value() || (token == STATS_TOKEN && *uid == NO_STATS))
        {
            continue;
        }
        const auto* tensor = findTensor(context, *uid);
        const auto elements = tensor == nullptr ? std::nullopt : wholeTensorElements(*tensor);
        if(!elements.has_value() || *elements > INT32_LIMIT)
        {
            return false;
        }
    }
    return true;
}

/// The main kernel's x extent, one workgroup per (batch, KV head, split, output-column tile),
/// or nullopt past int32 workgroups or 32 bits of work-items.
std::optional<int64_t> decodeMainGrid(const SdpaProblem& problem, int64_t splits, int64_t dvSplit)
{
    const auto grid = checkedProduct({problem.batch, problem.numKvHeads, splits, dvSplit});
    if(!grid.has_value() || *grid > INT32_LIMIT || !launchAxisFits(*grid, DECODE_WAVES * WAVE_SIZE))
    {
        return std::nullopt;
    }
    return grid;
}

/// The merge kernel's x extent, one workgroup per (batch, query head, query position), or
/// nullopt past int32 workgroups or 32 bits of work-items.
std::optional<int64_t> decodeMergeGrid(const SdpaProblem& problem)
{
    const auto grid = checkedProduct({problem.batch, problem.numHeads, problem.seqLenQ});
    if(!grid.has_value() || *grid > INT32_LIMIT || !launchAxisFits(*grid, DECODE_MERGE_THREADS))
    {
        return std::nullopt;
    }
    return grid;
}

/// Whether a decode object can compute the graph: one V head goes with each K head (the
/// rows of a tile share one KV head), and its rows fit -- any number of 16-row tiles the
/// grid's second dimension holds for a row-tiled object, one tile's for an object built
/// for one.
bool decodeServes(const SdpaProblem& problem, bool rowTiled)
{
    if(problem.numKvHeads != problem.numVHeads || !decodeMergeGrid(problem).has_value())
    {
        return false;
    }
    return rowTiled ? decodeRowTiles(problem, rowTiled) <= DECODE_MAX_ROW_TILES
                    : (problem.numHeads / problem.numKvHeads) * problem.seqLenQ <= DECODE_ROWS;
}

/// Dense BHSD or BSHD. Ignore strides on singleton axes, which are never indexed.
bool gfx1250DenseOperand(const data_objects::TensorAttributes& tensor)
{
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    for(const auto order : {std::array{HEAD_DIM_AXIS, SEQ_AXIS, HEAD_AXIS, BATCH_AXIS},
                            std::array{HEAD_DIM_AXIS, HEAD_AXIS, SEQ_AXIS, BATCH_AXIS}})
    {
        int64_t extent = 1;
        bool dense = true;
        for(const auto axis : order)
        {
            const auto dim = dims->Get(axis);
            const auto next = checkedProduct({extent, dim});
            if((dim > 1 && strides->Get(axis) != extent) || !next.has_value())
            {
                dense = false;
                break;
            }
            extent = *next;
        }
        if(dense && checkedProduct({extent, BYTES_PER_ELEMENT}).has_value())
        {
            return true;
        }
    }
    return false;
}

bool gfx1250DecodeMatches(const MatchContext& context,
                          const BoundTokens& bound,
                          const KernelDefinition& kernel,
                          const SdpaProblem& problem,
                          int64_t dvSplit)
{
    // Dense BF16/F16 split-KV decode: 1 <= Sq <= 16, Skv >= 64, D in {64, 128, 256},
    // causal in {0, 1}, any GQA ratio fitting the row-tile grid, with or without LSE stats.
    const int64_t expectedDvSplit = problem.headDim <= 128 ? 1 : problem.headDim / 128;
    const auto kernelCausal = integerMetadata(kernel, CAUSAL_FIELD);
    if((problem.dataType != data_objects::DataType::BFLOAT16
        && problem.dataType != data_objects::DataType::HALF)
       || problem.seqLenQ < 1 || problem.seqLenQ > DECODE_ROWS
       || (problem.headDim != 64 && problem.headDim != 128 && problem.headDim != 256)
       || problem.headDimV != problem.headDim || dvSplit != expectedDvSplit || problem.seqLenKv < 64
       || !kernelCausal.has_value() || (*kernelCausal != 0 && *kernelCausal != 1)
       || integerMetadata(kernel, HEAD_DIM_FIELD) != problem.headDim
       || integerMetadata(kernel, HEAD_DIM_V_FIELD) != problem.headDim
       || integerMetadata(kernel, BLOCK_N_FIELD) != DECODE_TILE
       || integerMetadata(kernel, HAS_BIAS_FIELD) != 0
       || integerMetadata(kernel, HAS_SINK_FIELD) != 0
       || integerMetadata(kernel, HAS_DROPOUT_FIELD).value_or(0) != 0)
    {
        return false;
    }
    const auto binding = flydslSdpaRdnaBinding(bound);
    const auto* attributes = sdpaNode(context);
    const bool hasMask = binding.rightBound != UNBOUNDED || binding.leftBound != UNBOUNDED;
    const bool causalMatches
        = *kernelCausal == 0 ? (!hasMask && binding.alignBottomRight == 0) : hasMask;
    if(attributes == nullptr || !causalMatches || binding.bias != NO_BIAS || binding.zeroBias
       || binding.sink != NO_SINK || binding.seqLenQ != NO_SEQ_LEN || binding.seqLenKv != NO_SEQ_LEN
       || binding.raggedOffsetQ != NO_SEQ_LEN || binding.raggedOffsetK != NO_SEQ_LEN
       || binding.rngDump != NO_RNG_DUMP || binding.scaleSource != ScaleSource::BAKED
       || binding.q == binding.o || attributes->padding_mask()
       || attributes->dropout_probability().has_value())
    {
        return false;
    }
    for(const auto uid : {binding.q, binding.k, binding.v, binding.o})
    {
        const auto* tensor = findTensor(context, uid);
        if(tensor == nullptr || !gfx1250DenseOperand(*tensor))
        {
            return false;
        }
    }
    const auto rowTiles = decodeRowTiles(problem, decodeRowTiled(kernel));
    const auto splits = gfx1250DecodeSplits(problem, rowTiles, dvSplit);
    // Inactive waves still issue bounded V loads in the last chunk. Keep their
    // byte offsets representable before the hardware checks the slice bounds.
    const auto tiles = (problem.seqLenKv + DECODE_TILE - 1) / DECODE_TILE;
    const auto chunk = (tiles + splits - 1) / splits;
    const auto roundedChunk = (chunk + DECODE_WAVES - 1) / DECODE_WAVES * DECODE_WAVES;
    const auto lastKey = ((splits - 1) * chunk + roundedChunk) * DECODE_TILE - 1;
    for(const auto uid : {binding.k, binding.v})
    {
        const auto stride = requireTensor(context, uid).strides()->Get(SEQ_AXIS);
        const auto lastRow = checkedProduct({lastKey, stride, BYTES_PER_ELEMENT});
        if(!lastRow || *lastRow > KV_SLICE_BYTE_LIMIT - problem.headDim * BYTES_PER_ELEMENT)
        {
            return false;
        }
    }
    const auto bytes = decodeWorkspaceBytes(problem, splits);
    return bytes && *bytes <= static_cast<size_t>(GFX1250_WORKSPACE_CAP)
           && decodeMainGrid(problem, splits, dvSplit).has_value()
           && decodeMergeGrid(problem).has_value()
           && decodeMergeReaches(context, bound, problem, splits);
}

/// Graph-scoped applicability of the decode engine: the family's graph match, and a bias whose
/// GQA group's offsets fit 32 bits. That fit depends on the graph alone, so a graph failing it
/// declines here, once, with the reason; the kernel match keeps the same check.
std::optional<BoundTokens> flydslSdpaRdnaDecodeGraphMatches(const MatchContext& context)
{
    auto matched = flydslSdpaRdnaGraphMatches(context);
    if(!matched.has_value())
    {
        return matched;
    }
    const auto* attributes = sdpaNode(context);
    if(attributes == nullptr || !attributes->attn_mask_tensor_uid().has_value())
    {
        return matched;
    }
    const auto* q = findTensor(context, attributes->q_tensor_uid());
    const auto* k = findTensor(context, attributes->k_tensor_uid());
    const auto* bias = findTensor(context, *attributes->attn_mask_tensor_uid());
    if(q == nullptr || k == nullptr || bias == nullptr)
    {
        return matched;
    }
    const auto problem = problemFor(*q, *k);
    const auto strides = servableBiasStrides(*bias,
                                             problem.batch,
                                             problem.numHeads,
                                             problem.seqLenQ,
                                             problem.seqLenKv,
                                             problem.dataType);
    if(strides.has_value() && !decodeBiasFits(problem, *strides, bias->data_type()))
    {
        const sdpa_graph::DeclinedBy declined{"flydsl_sdpa_rdna", "bias"};
        HIPDNN_PLUGIN_LOG_INFO(declined << describeDecodeBiasDecline(*bias, problem, *strides));
        return std::nullopt;
    }
    return matched;
}

/**
 * @brief Kernel-scoped applicability: does THIS candidate's baked metadata fit the graph?
 *
 * The family's shared checks (FlydslSdpaRdnaCommon.hpp), then the decode object's own: its
 * rows fit its launch, it names the merge kernel it launches, its column split divides its
 * head, and a bias's 32-bit offsets reach every row of its tile.
 */
bool flydslSdpaRdnaDecodeKernelMatches(const MatchContext& context,
                                       const BoundTokens& bound,
                                       const KernelDefinition& kernel)
{
    const bool gfx1250Object = kernel.arch.size() == 1 && kernel.arch.front() == GFX1250_ARCH;
    if(gfx1250Object != isGfx1250DecodeDevice(context))
    {
        return false;
    }
    SdpaProblem problem;
    if(!familyMatches(context, bound, kernel, problem))
    {
        return false;
    }
    // Packed (THD) sequences: the main kernel and its merge index every operand by batch
    // (the prefill objects serve them, RDNA kernel modification 29).
    const auto& varlenTokens = rdnaVarlenTokens();
    const auto raggedOffsetQ = tryGetBoundInt(bound, varlenTokens.raggedOffsetQ);
    if(!raggedOffsetQ.has_value() || *raggedOffsetQ != NO_SEQ_LEN)
    {
        return false;
    }
    const auto queryCumulative = tryGetBoundInt(bound, varlenTokens.queryCumulative);
    const auto keyCumulative = tryGetBoundInt(bound, varlenTokens.keyCumulative);
    if(!queryCumulative.has_value() || !keyCumulative.has_value() || *queryCumulative != 0
       || *keyCumulative != 0)
    {
        return false;
    }
    const auto dvSplit = decodeColumnSplit(kernel);
    const auto headDimMax = integerMetadata(kernel, HEAD_DIM_MAX_FIELD);
    if(!dvSplit.has_value() || !headDimMax.has_value() || *headDimMax % *dvSplit != 0
       || !decodeServes(problem, decodeRowTiled(kernel))
       || stringMetadata(kernel, MERGE_SYMBOL_FIELD).value_or("").empty())
    {
        return false;
    }
    if(gfx1250Object)
    {
        return gfx1250DecodeMatches(context, bound, kernel, problem, *dvSplit);
    }
    const auto splits = decodeSplits(problem,
                                     decodeRowTiles(problem, decodeRowTiled(kernel)),
                                     context.deviceProperties.multiProcessorCount);
    if(!decodeMainGrid(problem, splits, *dvSplit).has_value()
       || !decodeMergeReaches(context, bound, problem, splits))
    {
        return false;
    }
    const auto bias = tryGetBoundInt(bound, BIAS_TOKEN);
    if(bias.has_value() && *bias != NO_BIAS)
    {
        const auto* biasTensor = findTensor(context, *bias);
        const auto strides = biasTensor == nullptr ? std::nullopt
                                                   : servableBiasStrides(*biasTensor,
                                                                         problem.batch,
                                                                         problem.numHeads,
                                                                         problem.seqLenQ,
                                                                         problem.seqLenKv,
                                                                         problem.dataType);
        if(!strides.has_value() || !decodeBiasFits(problem, *strides, biasTensor->data_type()))
        {
            return false;
        }
    }
    return true;
}

/// Ranks candidates that survived kernelMatches by their descriptor `priority`: the
/// specialized objects above the generic ones, the narrower generic one above the wider.
double flydslSdpaRdnaDecodeScore(const MatchContext& /*context*/,
                                 const BoundTokens& /*bound*/,
                                 const KernelDefinition& kernel)
{
    return static_cast<double>(kernel.priority);
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/**
 * @brief The decode object's main kernel's argument list (flash_attn_decode_rdna.py).
 *
 * Q, K, V, O, LSE and the split workspace's O and (max, sum) pairs (pointers);
 * seq_len_q, seq_len_kv, num_heads, kv_group, right_bound, left_bound,
 * align_bottom_right, flags (bit 0 the LSE output, bit 1 per-batch lengths), num_splits
 * (i32); scale (f32); the (batch, sequence, head) strides of Q, K, V, O and LSE (i64);
 * the bias (pointer) and its (batch, head, query, key) strides (i64), read only by a
 * has_bias object; the head_dim (i32), read only by a generic object; the sink (pointer)
 * and its head stride (i64), read only by a has_sink object; the per-batch query and key
 * length pointers (null for a dense graph) and the packed-sequence offset pointers (always
 * null for now).
 */
const std::vector<KernelArgument>& flydslSdpaRdnaDecodeSignature()
{
    static const KernelArgument s_pointer{
        "global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, ""};
    static const KernelArgument s_i32{"by_value", static_cast<uint32_t>(sizeof(int32_t)), 0, ""};
    static const KernelArgument s_f32{"by_value", static_cast<uint32_t>(sizeof(float)), 0, ""};
    static const KernelArgument s_i64{"by_value", static_cast<uint32_t>(sizeof(int64_t)), 0, ""};
    static const std::vector<KernelArgument> s_signature{
        s_pointer, s_pointer, s_pointer, s_pointer, s_pointer, s_pointer, s_pointer, s_i32,
        s_i32,     s_i32,     s_i32,     s_i32,     s_i32,     s_i32,     s_i32,     s_i32,
        s_f32,     s_i64,     s_i64,     s_i64,     s_i64,     s_i64,     s_i64,     s_i64,
        s_i64,     s_i64,     s_i64,     s_i64,     s_i64,     s_i64,     s_i64,     s_i64,
        s_pointer, s_i64,     s_i64,     s_i64,     s_i64,     s_i32,     s_pointer, s_i64,
        s_pointer, s_pointer, s_pointer, s_pointer};
    return s_signature;
}

/**
 * @brief The decode object's merge kernel's argument list.
 *
 * O, LSE and the split workspace's O and (max, sum) pairs (pointers); seq_len_q, num_heads, flags,
 * num_splits (i32); the (batch, sequence, head) strides of O and LSE (i64); the
 * head_dim (i32), the width of a generic object's workspace and O rows; the sink (pointer)
 * and its head stride (i64), read only by a has_sink object; the per-batch query lengths
 * (pointer, null for a dense graph).
 */
const std::vector<KernelArgument>& flydslSdpaRdnaMergeSignature()
{
    static const KernelArgument s_pointer{
        "global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, ""};
    static const KernelArgument s_i32{"by_value", static_cast<uint32_t>(sizeof(int32_t)), 0, ""};
    static const KernelArgument s_i64{"by_value", static_cast<uint32_t>(sizeof(int64_t)), 0, ""};
    static const std::vector<KernelArgument> s_signature{s_pointer,
                                                         s_pointer,
                                                         s_pointer,
                                                         s_pointer,
                                                         s_i32,
                                                         s_i32,
                                                         s_i32,
                                                         s_i32,
                                                         s_i64,
                                                         s_i64,
                                                         s_i64,
                                                         s_i64,
                                                         s_i64,
                                                         s_i64,
                                                         s_i32,
                                                         s_pointer,
                                                         s_i64,
                                                         s_pointer};
    return s_signature;
}

/// The compiled main and merge kernels plus everything launch() needs, owning nothing that
/// points back into the MatchContext or BoundTokens it came from.
class PreparedFlydslSdpaRdnaDecode : public PreparedDispatch
{
public:
    PreparedFlydslSdpaRdnaDecode(IngestorKernelCode code,
                                 IngestorKernelCode mergeCode,
                                 FlydslSdpaRdnaBinding binding,
                                 SdpaProblem problem,
                                 std::optional<hipdnn_plugin_sdk::ScalarOperand> scaleOperand,
                                 std::array<OperandStrides, 5> strides,
                                 BiasStrides biasStrides,
                                 int64_t splits,
                                 bool rawScores,
                                 bool zeroBias)
        : _code(std::move(code))
        , _mergeCode(std::move(mergeCode))
        , _binding(binding)
        , _problem(problem)
        , _scaleOperand(scaleOperand)
        , _strides(strides)
        , _biasStrides(biasStrides)
        , _splits(splits)
        , _rawScores(rawScores)
        , _zeroBias(zeroBias)
    {
    }

    compilation::IRunnableKernel& mergeForStream(hipStream_t stream) const
    {
        return _mergeCode.kernelForStream(stream);
    }

    /// The decode launch's KV splits; 1 writes O directly and skips the merge.
    int64_t splits() const
    {
        return _splits;
    }

    compilation::IRunnableKernel& kernelForStream(hipStream_t stream) const
    {
        return _code.kernelForStream(stream);
    }

    const FlydslSdpaRdnaBinding& binding() const
    {
        return _binding;
    }

    const SdpaProblem& problem() const
    {
        return _problem;
    }

    const std::optional<hipdnn_plugin_sdk::ScalarOperand>& scaleOperand() const
    {
        return _scaleOperand;
    }

    /// Q, K, V, O and the LSE output (zeros when there is none), in that order.
    const std::array<OperandStrides, 5>& strides() const
    {
        return _strides;
    }

    /// The bias's (batch, head, query, key) strides; zeros when there is none.
    const BiasStrides& biasStrides() const
    {
        return _biasStrides;
    }

    /// Whether the object keeps its running max over unscaled scores (no bias): it takes a
    /// runtime scale only when rawScoresServe accepts it.
    bool rawScores() const
    {
        return _rawScores;
    }

    /// Whether the object reads the zero bias from the workspace (readsZeroBias).
    bool zeroBias() const
    {
        return _zeroBias;
    }

private:
    IngestorKernelCode _code;
    IngestorKernelCode _mergeCode;
    FlydslSdpaRdnaBinding _binding;
    SdpaProblem _problem;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> _scaleOperand;
    std::array<OperandStrides, 5> _strides;
    BiasStrides _biasStrides;
    int64_t _splits = 1;
    bool _rawScores;
    bool _zeroBias;
};

/**
 * @brief The native dispatch behind this pack's UDD. Everything graph/kernel-derived
 *        resolves once at prepare(); launch() only resolves buffers and the scale, so
 *        nothing mutates once prepared and concurrent execution is safe.
 */
class FlydslSdpaRdnaDecodeDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    /// @param kernelCompiler Must outlive this handler; both are process-lifetime. Unused in
    /// practice -- every kernel this pack selects comes from a kpack archive -- but
    /// buildIngestorKernelCode decides that from the kernel's source kind, not from here.
    /// @param kpackLoader Same must-outlive contract.
    FlydslSdpaRdnaDecodeDispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                                        const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
    }

    /// A launch with more than one KV split needs a partial O and LSE per split; a bias object
    /// run for a graph without a bias reads the zero bias after them (readsZeroBias).
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& bound,
                          const KernelDefinition& kernel) const override
    {
        const auto binding = flydslSdpaRdnaBinding(bound);
        auto problem
            = problemFor(requireTensor(context, binding.q), requireTensor(context, binding.k));
        problem.headDimV = requireTensor(context, binding.v).dims()->Get(HEAD_DIM_AXIS);
        const auto dvSplit = decodeColumnSplit(kernel);
        if(!dvSplit.has_value()
           || (isGfx1250DecodeDevice(context)
               && !flydslSdpaRdnaDecodeKernelMatches(context, bound, kernel)))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "flydsl_sdpa_rdna_decode: invalid workspace geometry");
        }
        const auto rowTiles = decodeRowTiles(problem, decodeRowTiled(kernel));
        const auto bytes
            = decodeWorkspaceBytes(problem, decodeSplitsFor(context, *dvSplit, problem, rowTiles));
        if(!bytes.has_value()
           || (isGfx1250DecodeDevice(context)
               && *bytes > static_cast<size_t>(GFX1250_WORKSPACE_CAP)))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, "flydsl_sdpa_rdna_decode: workspace overflows");
        }
        if(!readsZeroBias(binding, kernel))
        {
            return *bytes;
        }
        return zeroBiasOffset(*bytes) + zeroBiasBytes(problem.seqLenKv);
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto binding = flydslSdpaRdnaBinding(bound);

        // kernel_match declines a candidate without a usable column split, so this is
        // defence in depth.
        const auto dvSplit = decodeColumnSplit(kernel);
        if(isGfx1250DecodeDevice(context)
           && !flydslSdpaRdnaDecodeKernelMatches(context, bound, kernel))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, "flydsl_sdpa_rdna_decode: invalid gfx1250 launch");
        }
        if(!dvSplit.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "flydsl_sdpa_rdna_decode: kernel '" + toString(kernel.kernelId)
                    + "' declares no usable block_m/dv_split");
        }

        const auto& q = requireTensor(context, binding.q);
        const auto& k = requireTensor(context, binding.k);
        const auto& v = requireTensor(context, binding.v);
        const auto& o = requireTensor(context, binding.o);
        auto problem = problemFor(q, k);
        problem.numVHeads = v.dims()->Get(HEAD_AXIS);
        problem.headDimV = v.dims()->Get(HEAD_DIM_AXIS);

        // Build defines are ignored on the kpack path, but the signature still wants an
        // options object. Built from the arch alone: the tensor overload classifies a 4-D
        // stride order as NCHW or NHWC and throws for anything else, which attention
        // layouts are.
        const compilation::KernelCompileOptions options(context.deviceProperties.gcnArchName);

        auto code = buildIngestorKernelCode(_kernelCompiler,
                                            _kpackLoader,
                                            context,
                                            kernel,
                                            options,
                                            flydslSdpaRdnaDecodeSignature());

        // `batch_x_kvheads_x_splits_x_dv_split_by_row_tiles`: one workgroup of
        // DECODE_WAVES waves per (batch, KV head, split, output-column tile), by 16-row
        // tile along y; the merge, one workgroup per (batch, query head, position).
        const auto rowTiles = decodeRowTiles(problem, decodeRowTiled(kernel));
        const int64_t splits = decodeSplitsFor(context, *dvSplit, problem, rowTiles);
        const auto mergeSymbol = stringMetadata(kernel, MERGE_SYMBOL_FIELD);
        const auto mainGrid = decodeMainGrid(problem, splits, *dvSplit);
        const auto mergeGrid = decodeMergeGrid(problem);
        if(!mergeSymbol.has_value() || mergeSymbol->empty() || !mainGrid.has_value()
           || !mergeGrid.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "flydsl_sdpa_rdna_decode: kernel '" + toString(kernel.kernelId)
                    + "' names no merge kernel, or its launch overflows");
        }
        // The merge kernel is the same code object under another symbol, so the same
        // archive entry with that symbol and its own argument list.
        KernelDefinition mergeKernel = kernel;
        mergeKernel.source.symbol = *mergeSymbol;
        mergeKernel.source.signature = flydslSdpaRdnaMergeSignature();
        auto mergeCode = buildIngestorKernelCode(_kernelCompiler,
                                                 _kpackLoader,
                                                 context,
                                                 mergeKernel,
                                                 options,
                                                 flydslSdpaRdnaMergeSignature());
        code.setBlockSize(static_cast<unsigned int>(DECODE_WAVES * WAVE_SIZE), 1, 1);
        code.setGridSize(
            static_cast<unsigned int>(*mainGrid), static_cast<unsigned int>(rowTiles), 1);
        mergeCode.setBlockSize(static_cast<unsigned int>(DECODE_MERGE_THREADS), 1, 1);
        mergeCode.setGridSize(static_cast<unsigned int>(*mergeGrid), 1, 1);

        std::optional<hipdnn_plugin_sdk::ScalarOperand> scaleOperand;
        if(binding.scaleSource == ScaleSource::TENSOR)
        {
            scaleOperand = hipdnn_plugin_sdk::makeScalarOperand(
                context.graph.getTensorMap(), binding.scale, "scale");
        }

        BiasStrides biasStrides{0, 0, 0, 0};
        if(binding.bias != NO_BIAS)
        {
            const auto strides = servableBiasStrides(requireTensor(context, binding.bias),
                                                     problem.batch,
                                                     problem.numHeads,
                                                     problem.seqLenQ,
                                                     problem.seqLenKv,
                                                     problem.dataType);
            if(!strides.has_value())
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    "flydsl_sdpa_rdna_decode: the bound bias is not one the kernel can read");
            }
            biasStrides = *strides;
        }
        const bool zeroBias = readsZeroBias(binding, kernel);
        if(zeroBias)
        {
            biasStrides = ZERO_BIAS_STRIDES;
        }

        return std::make_unique<PreparedFlydslSdpaRdnaDecode>(
            std::move(code),
            std::move(mergeCode),
            binding,
            problem,
            scaleOperand,
            std::array<OperandStrides, 5>{stridesOf(q),
                                          stridesOf(k),
                                          stridesOf(v),
                                          stridesOf(o),
                                          binding.stats == NO_STATS
                                              ? OperandStrides{}
                                              : stridesOf(requireTensor(context, binding.stats))},
            biasStrides,
            splits,
            integerMetadata(kernel, HAS_BIAS_FIELD) != 1,
            zeroBias);
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& preparedSdpa = dynamic_cast<const PreparedFlydslSdpaRdnaDecode&>(prepared);
        const auto& binding = preparedSdpa.binding();
        const auto& problem = preparedSdpa.problem();
        const float scale = launchScale(binding,
                                        preparedSdpa.scaleOperand(),
                                        deviceBuffers,
                                        numDeviceBuffers,
                                        preparedSdpa.rawScores());

        const auto q
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.q, deviceBuffers, numDeviceBuffers);
        const auto k
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.k, deviceBuffers, numDeviceBuffers);
        const auto v
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.v, deviceBuffers, numDeviceBuffers);
        const auto o
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.o, deviceBuffers, numDeviceBuffers);
        // Each optional buffer is read only by the objects kernel_match pairs with a bound
        // one: the LSE when flags bit 0 is set, the bias by has_bias, the sink by has_sink.
        void* stats = optionalBuffer(binding.stats, deviceBuffers, numDeviceBuffers);
        void* bias = optionalBuffer(binding.bias, deviceBuffers, numDeviceBuffers);
        if(preparedSdpa.zeroBias())
        {
            // After the split partials (workspaceBytes).
            bias = stageZeroBias(
                workspace,
                zeroBiasOffset(decodeWorkspaceBytes(problem, preparedSdpa.splits()).value_or(0)),
                problem.seqLenKv,
                handle.getStream(),
                "flydsl_sdpa_rdna_decode");
        }
        void* sink = optionalBuffer(binding.sink, deviceBuffers, numDeviceBuffers);
        // The head stride, with bit 32 set for a FLOAT sink (kernel modification 31).
        const int64_t sinkStride = rdnaSinkStrideArgument(binding.sinkStride, binding.sinkFloat);

        const auto& s = preparedSdpa.strides();
        const auto& b = preparedSdpa.biasStrides();

        const auto splits = preparedSdpa.splits();
        if(splits > 1 && workspace == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, "flydsl_sdpa_rdna_decode: missing split workspace");
        }
        // The workspace is the partial O (f32, head_dim per row and split) followed by
        // each split row's (max, sum) pair, DECODE_SPLIT_STATS f32s; unused with one split.
        void* wsO = splits > 1 ? workspace : nullptr;
        void* wsMaxSum
            = splits > 1 ? static_cast<void*>(static_cast<char*>(workspace)
                                              + static_cast<size_t>(problem.batch * problem.numHeads
                                                                    * problem.seqLenQ * splits
                                                                    * problem.headDimV)
                                                    * sizeof(float))
                         : nullptr;
        const auto flags = rdnaLaunchFlags(binding);
        // Each batch's lengths under padding; null (the launch's lengths) for a dense graph.
        void* seqLenQ = optionalBuffer(binding.seqLenQ, deviceBuffers, numDeviceBuffers);
        void* seqLenKv = optionalBuffer(binding.seqLenKv, deviceBuffers, numDeviceBuffers);
        void* none = nullptr;
        // Changing these argument lists means changing flydslSdpaRdnaDecodeSignature() and
        // flydslSdpaRdnaMergeSignature() with them.
        preparedSdpa.kernelForStream(handle.getStream())
            .launch(handle.getStream(),
                    q.ptr,
                    k.ptr,
                    v.ptr,
                    o.ptr,
                    stats,
                    wsO,
                    wsMaxSum,
                    static_cast<int32_t>(problem.seqLenQ),
                    static_cast<int32_t>(problem.seqLenKv),
                    static_cast<int32_t>(problem.numHeads),
                    static_cast<int32_t>(problem.numHeads / problem.numKvHeads),
                    static_cast<int32_t>(binding.rightBound),
                    static_cast<int32_t>(binding.leftBound),
                    static_cast<int32_t>(binding.alignBottomRight),
                    flags,
                    static_cast<int32_t>(splits),
                    scale,
                    s[0].batch,
                    s[0].sequence,
                    s[0].head,
                    s[1].batch,
                    s[1].sequence,
                    s[1].head,
                    s[2].batch,
                    s[2].sequence,
                    s[2].head,
                    s[3].batch,
                    s[3].sequence,
                    s[3].head,
                    s[4].batch,
                    s[4].sequence,
                    s[4].head,
                    bias,
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                    static_cast<int32_t>(problem.headDim),
                    sink,
                    sinkStride,
                    seqLenQ,
                    seqLenKv,
                    none, // row_off_q: packed sequences, not served
                    none);
        if(splits > 1)
        {
            preparedSdpa.mergeForStream(handle.getStream())
                .launch(handle.getStream(),
                        o.ptr,
                        stats,
                        wsO,
                        wsMaxSum,
                        static_cast<int32_t>(problem.seqLenQ),
                        static_cast<int32_t>(problem.numHeads),
                        flags,
                        static_cast<int32_t>(splits),
                        s[3].batch,
                        s[3].sequence,
                        s[3].head,
                        s[4].batch,
                        s[4].sequence,
                        s[4].head,
                        static_cast<int32_t>(problem.headDim),
                        sink,
                        sinkStride,
                        seqLenQ);
        }
    }

private:
    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
};

} // namespace

compilation::KpackModuleCache& flydslSdpaRdnaDecodeKpackModuleCache()
{
    // Process-lifetime, and this pack's own: a cache key is (archive, toc_key, arch), so a
    // cache shared with another pack would answer that pack's lookups too.
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void resetFlydslSdpaRdnaDecodeModuleCache()
{
    flydslSdpaRdnaDecodeKpackModuleCache().clear();
}

namespace
{

/// This pack's dispatch handler, process-lifetime: the registry holds a non-owning pointer
/// to it, but a provider's Container is created and destroyed per handle.
const FlydslSdpaRdnaDecodeDispatchHandler& flydslSdpaRdnaDecodeDispatchHandler()
{
    static const compilation::HiprtcKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(
        flydslSdpaRdnaDecodeKpackModuleCache());
    static const FlydslSdpaRdnaDecodeDispatchHandler s_dispatchHandler(s_kernelCompiler,
                                                                       s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

void registerFlydslSdpaRdnaDecodeSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &flydslSdpaRdnaDecodeGraphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &flydslSdpaRdnaDecodeKernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &flydslSdpaRdnaDecodeScore);
    scope.add(std::string(DISPATCH_SYMBOL), &flydslSdpaRdnaDecodeDispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
