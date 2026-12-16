// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose; see FlydslSdpaCdnaNative.cpp.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_backward_attributes_generated.h>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/HiprtcKernelCompiler.hpp"
#include "compilation/IKernelCompiler.hpp"
#include "compilation/KernelCompileOptions.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/IngestorPreparedDispatch.hpp"
#include "engines/kernel_ingestor_engine/IngestorScalarBindings.hpp"
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdNativeShared.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaDropout.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaShared.hpp"

/**
 * @file FlydslSdpaBwdMergedNative.cpp
 * @brief The flyDSL SDPA backward engine of the merged kernel: graph match, kernel match,
 *        score, dispatch, and the one function that registers them.
 *
 * Every object is one launch of `fmha_bwd_merged_gfx950`, which computes dK, dV, dQ and, on
 * a bias graph, dBias in one grid, with no prep kernel and no Delta buffer. A bias object
 * also carries `fmha_bwd_dbias_reduce_gfx950`, the sum over a broadcast bias's batch and
 * head axes; it runs only when the graph's dBias is broadcast.
 *
 * Every row's `sources` name the launches `merged` (the kernel) and `tailzero`, and a bias
 * row's also `dbias_reduce`, an entry that names the row's own object and the reduce symbol;
 * the bias rows are the pack of the `dispatch_reduce` dispatch. After the
 * kernel and the reduce, a graph with padding_mask and at least one dense gradient output also
 * launches the tail-zero kernel, which zeroes the rows of those outputs past `seq_len`.
 *
 * The graph contract is the shared backward matcher's (FlydslSdpaBwdCommon.hpp) with its
 * default options: an f32 bias beside a 16-bit query declines [attn_mask] and V heads that
 * differ from K's decline [shape], and a dSink declines [sink] (SK-0), each logged with its
 * cause (the split engine opts into all four). A sink without a dSink is accepted: the kernel
 * reads the caller's LSE, which already holds the sink, so the plan passes no sink to it. The
 * matcher also declines rng_dump on
 * every engine (RN-1) and accepts is_deterministic_algorithm (DE-1; this kernel has one
 * writer per output) and max_total_seq_len_q/kv (MT-1). The merged engine adds what only it
 * knows: a row serves the head sizes its
 * tile covers, every bias object stages the bias through LDS, and `gqa_pack` rows serve only
 * grouped-query graphs.
 *
 * Launch arguments are a pure function of the plan prepare() resolves and the execute-time
 * buffers (launchArguments()), so one description of the merged kernarg list feeds
 * the launch, the signature the descriptor is checked against, and the tests' golden dumps.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

namespace bwd = flydsl_sdpa_bwd;
namespace native = flydsl_sdpa_bwd_native;
using native::BLOCK_KV_FIELD;
using native::BLOCK_M_FIELD;
using native::BLOCK_Q_FIELD;
using native::BLOCK_THREADS_FIELD;
using native::CAUSAL_FIELD;
using native::CLASS_BIAS;
using native::CLASS_CAUSAL;
using native::CLASS_PLAIN;
using native::DROPOUT_FIELD;
using native::DTYPE_FIELD;
using native::GQA_PACK_FIELD;
using native::GRID_YZ_LIMIT;
using native::HAS_BIAS_FIELD;
using native::HEAD_DIM_FIELD;
using native::INT32_LIMIT;
using native::LADDER;
using native::launchAxisFits;
using native::PADDED_FIELD;
using native::REDUCE_LAUNCH;
using native::REDUCE_SYMBOL_FIELD;
using native::reducePlanes;
using native::STORE_DB_FIELD;
using native::TAILZERO_LAUNCH;
using native::toInt32;

// The contract with the installed descriptor files, which restate these same strings.
constexpr std::string_view ENGINE_NAME = "hipkernel:flydsl_sdpa_bwd_merged";
/// Prefixes the message of every BAD_PARAM this engine raises.
constexpr std::string_view ERROR_SCOPE = "flydsl_sdpa_bwd_merged";
constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.flydsl_sdpa_bwd_merged.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "hipkernel.flydsl_sdpa_bwd_merged.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.flydsl_sdpa_bwd_merged.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.flydsl_sdpa_bwd_merged.dispatch";
/// The dispatch of the rows that name a `reduce_symbol`: their `sources` carry the dBias reduce
/// kernel as a launch of its own.
constexpr std::string_view REDUCE_DISPATCH_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_merged_reduce.dispatch";

/// The `dtype` spelling of the f16 rows, whose table ships no tile-160 object.
constexpr std::string_view F16_DTYPE = "f16";

/// The merged kernel's launch name in a row's `sources`.
constexpr std::string_view MERGED_LAUNCH = FLYDSL_SDPA_BWD_MERGED_LAUNCH;

// What graph_match binds for kernel_match.
constexpr std::string_view CLASS_TOKEN = "flydsl_sdpa_bwd_merged.class";
constexpr std::string_view DTYPE_TOKEN = "flydsl_sdpa_bwd_merged.dtype";
constexpr std::string_view HEAD_DIM_QK_TOKEN = "flydsl_sdpa_bwd_merged.head_dim_qk";
constexpr std::string_view HEAD_DIM_V_TOKEN = "flydsl_sdpa_bwd_merged.head_dim_v";
constexpr std::string_view DROPOUT_TOKEN = "flydsl_sdpa_bwd_merged.dropout";
constexpr std::string_view DBIAS_TOKEN = "flydsl_sdpa_bwd_merged.dbias";
constexpr std::string_view GQA_PACK_TOKEN = "flydsl_sdpa_bwd_merged.gqa_pack";
constexpr std::string_view BATCH_TOKEN = "flydsl_sdpa_bwd_merged.batch";
constexpr std::string_view HEADS_TOKEN = "flydsl_sdpa_bwd_merged.heads";
constexpr std::string_view KV_HEADS_TOKEN = "flydsl_sdpa_bwd_merged.kv_heads";
constexpr std::string_view SEQ_Q_TOKEN = "flydsl_sdpa_bwd_merged.seq_q";
constexpr std::string_view SEQ_KV_TOKEN = "flydsl_sdpa_bwd_merged.seq_kv";
constexpr std::string_view WINDOW_LEFT_TOKEN = "flydsl_sdpa_bwd_merged.window_left";
constexpr std::string_view WINDOW_RIGHT_TOKEN = "flydsl_sdpa_bwd_merged.window_right";
/// The reduce launch's grid y extent; 0 when the graph's dBias is not broadcast.
constexpr std::string_view REDUCE_PLANES_TOKEN = "flydsl_sdpa_bwd_merged.reduce_planes";
/// 1 when the graph's bias is one row for every query row (row stride 0); consumed by the
/// shipped gfx950 heuristic models.
constexpr std::string_view BIAS_ROW_BROADCAST_TOKEN = "flydsl_sdpa_bwd_merged.bias_row_broadcast";
// ---------------------------------------------------------------------------
// Kernel records
// ---------------------------------------------------------------------------

/// What the engine reads of a merged object's KMD record.
struct Row
{
    std::string dtype;
    int64_t tile = 0;
    int64_t causal = 0;
    int64_t hasBias = 0;
    int64_t dropout = 0;
    int64_t padded = 0;
    int64_t storeDb = 0;
    int64_t gqaPack = 0;
    int64_t blockThreads = 0;
    int64_t blockKv = 0;
    int64_t blockM = 0;
    int64_t blockQ = -1;
};

/// The record of @p kernel, or nullopt for one that lacks a field or holds it as another
/// type: a malformed record declines rather than throwing out of a match.
std::optional<Row> readRow(const KernelDefinition& kernel)
{
    using flydsl_sdpa::integerMetadata;
    const auto dtype = flydsl_sdpa::stringMetadata(kernel, DTYPE_FIELD);
    const auto tile = integerMetadata(kernel, HEAD_DIM_FIELD);
    const auto causal = integerMetadata(kernel, CAUSAL_FIELD);
    const auto hasBias = integerMetadata(kernel, HAS_BIAS_FIELD);
    const auto dropout = integerMetadata(kernel, DROPOUT_FIELD);
    const auto padded = integerMetadata(kernel, PADDED_FIELD);
    const auto storeDb = integerMetadata(kernel, STORE_DB_FIELD);
    const auto gqaPack = integerMetadata(kernel, GQA_PACK_FIELD);
    const auto blockThreads = integerMetadata(kernel, BLOCK_THREADS_FIELD);
    const auto blockKv = integerMetadata(kernel, BLOCK_KV_FIELD);
    const auto blockM = integerMetadata(kernel, BLOCK_M_FIELD);
    if(!dtype || !tile || !causal || !hasBias || !dropout || !padded || !storeDb || !gqaPack
       || !blockThreads || !blockKv || !blockM)
    {
        return std::nullopt;
    }
    return Row{*dtype,
               *tile,
               *causal,
               *hasBias,
               *dropout,
               *padded,
               *storeDb,
               *gqaPack,
               *blockThreads,
               *blockKv,
               *blockM,
               integerMetadata(kernel, BLOCK_Q_FIELD).value_or(-1)};
}

int64_t rungBelow(int64_t tile)
{
    int64_t below = 0;
    for(const int64_t rung : LADDER)
    {
        if(rung < tile)
        {
            below = rung;
        }
    }
    return below;
}

/// Whether an object of @p row's tile serves a graph of head dims @p headDimQk and
/// @p headDimV: an exact object serves dims equal to its tile; a padded one serves dims
/// above the rung below the tile (the kernel's mask floor) and at most the tile.
bool servesHeadDims(const Row& row, int64_t headDimQk, int64_t headDimV)
{
    if(row.padded == 0)
    {
        return headDimQk == row.tile && headDimV == row.tile;
    }
    return std::min(headDimQk, headDimV) > rungBelow(row.tile)
           && std::max(headDimQk, headDimV) <= row.tile;
}

/// The launch grid's x extent, one block per (batch, key tile, key head) and per (batch,
/// query tile, query head), or nullopt past int32 workgroups or 32 bits of work-items, or for a
/// record without geometry.
std::optional<int64_t> mergedGridBlocks(int64_t batch,
                                        int64_t numHeads,
                                        int64_t numKvHeads,
                                        int64_t seqLenQ,
                                        int64_t seqLenKv,
                                        const Row& row)
{
    if(row.blockThreads <= 0 || row.blockKv <= 0 || row.blockM <= 0)
    {
        return std::nullopt;
    }
    const int64_t keyTiles = (seqLenKv + row.blockKv - 1) / row.blockKv;
    const int64_t queryTiles = (seqLenQ + row.blockM - 1) / row.blockM;
    const auto keyBlocks = bwd::detail::checkedProduct({numKvHeads, keyTiles});
    const auto queryBlocks = bwd::detail::checkedProduct({numHeads, queryTiles});
    if(!keyBlocks || !queryBlocks || *keyBlocks > INT32_LIMIT || *queryBlocks > INT32_LIMIT)
    {
        return std::nullopt;
    }
    const auto blocks = bwd::detail::checkedProduct({batch, *keyBlocks + *queryBlocks});
    if(!blocks || *blocks > INT32_LIMIT || !launchAxisFits(*blocks, row.blockThreads))
    {
        return std::nullopt;
    }
    return blocks;
}

// ---------------------------------------------------------------------------
// Graph match and kernel match
// ---------------------------------------------------------------------------

/**
 * @brief Graph-scoped applicability: the shared backward matcher's contract, with what
 *        kernel_match needs bound.
 *
 * Each decline of a graph with an SDPA-backward node logs its cause at INFO; any other
 * graph declines silently.
 */
std::optional<BoundTokens> flydslSdpaBwdMergedGraphMatches(const MatchContext& context)
{
    if(!native::hasSdpaBackwardNode(context))
    {
        return std::nullopt;
    }
    const auto matched = bwd::matchSdpaBackward(context);
    if(const auto* decline = std::get_if<bwd::Decline>(&matched))
    {
        native::logDecline(ENGINE_NAME, decline->cause, decline->detail);
        return std::nullopt;
    }
    const auto& problem = std::get<bwd::SdpaBwdProblem>(matched);

    const auto dtype = flydsl_sdpa::kernelDataTypeName(problem.dtype);
    if(!dtype.has_value())
    {
        native::logDecline(
            ENGINE_NAME, "data_type", "the matcher served a dtype this engine has no spelling for");
        return std::nullopt;
    }
    // The merged table (`_instances.py`, `sdpa_bwd_merged`) builds exact objects at tiles 32 to
    // 256 and padded objects up to tile 128 (`gfx942` 1..128; `gfx950` <=32 and tile 96).
    // f16 has no tile-160 object. kernel_match keeps its per-row check.
    const int64_t largest = std::max(problem.headDimQk, problem.headDimV);
    const bool noF16Object = *dtype == F16_DTYPE && largest == 160;
    const bool exactTile = problem.headDimQk == problem.headDimV && largest > 128 && largest <= 256
                           && largest % 32 == 0 && !noF16Object;
    if(largest > 128 && !exactTile)
    {
        native::logDecline(ENGINE_NAME,
                           "head_size",
                           "head dims Qk " + std::to_string(problem.headDimQk) + ", V "
                               + std::to_string(problem.headDimV)
                               + " are covered by no merged object (<= 128, or equal at "
                               + (*dtype == F16_DTYPE ? "" : "160, ") + "192, 224 or 256)");
        return std::nullopt;
    }
    // BI-8: every merged bias object stages the bias through LDS.
    if(problem.biasUid != bwd::NO_UID && !native::stagesBias(problem))
    {
        native::logDecline(
            ENGINE_NAME,
            "bias",
            "the bias layout is outside the LDS staging contract every merged bias object "
            "needs (16-byte base, strides multiples of 16 bytes, last row padded to a "
            "whole 16-byte chunk)");
        return std::nullopt;
    }
    if(!problem.ragged.stats.ragged())
    {
        const bool batchStrided
            = problem.batch > 1 && problem.stats.batch != problem.numHeads * problem.seqLenQ;
        const bool headStrided = problem.numHeads > 1 && problem.stats.head != problem.seqLenQ;
        const bool seqStrided = problem.seqLenQ > 1 && problem.stats.seq != 1;
        if(batchStrided || headStrided || seqStrided)
        {
            native::logDecline(
                ENGINE_NAME,
                "layout",
                "dense stats must be packed [B, H, Sq]; strided stats route to sdpa_bwd_split");
            return std::nullopt;
        }
    }
    if(native::tailzeroMaskOf(problem) != 0 && !native::tailzeroGridOf(problem))
    {
        native::logDecline(ENGINE_NAME, "SP-TZ", "the tail-zero launch grid exceeds its limits");
        return std::nullopt;
    }

    int64_t graphClass = CLASS_PLAIN;
    if(problem.biasUid != bwd::NO_UID)
    {
        graphClass = CLASS_BIAS;
    }
    else if(problem.masked)
    {
        graphClass = CLASS_CAUSAL;
    }

    BoundTokens bound;
    bound[std::string(CLASS_TOKEN)] = graphClass;
    bound[std::string(DTYPE_TOKEN)] = *dtype;
    bound[std::string(HEAD_DIM_QK_TOKEN)] = problem.headDimQk;
    bound[std::string(HEAD_DIM_V_TOKEN)] = problem.headDimV;
    bound[std::string(DROPOUT_TOKEN)] = int64_t{problem.dropoutP > 0.0F ? 1 : 0};
    bound[std::string(DBIAS_TOKEN)] = int64_t{problem.dbiasUid != bwd::NO_UID ? 1 : 0};
    // The matcher guarantees Hq % Hk == 0, so more query heads than key heads is a group; a
    // pack object also needs every packed span inside the 32-bit buffer descriptor, else the
    // graph is served by the non-pack objects, which rebase per head.
    bound[std::string(GQA_PACK_TOKEN)]
        = int64_t{native::packedSpansFit(problem, native::PACK_MAX_BLOCK_Q) ? 1 : 0};
    bound[std::string(BATCH_TOKEN)] = problem.batch;
    bound[std::string(HEADS_TOKEN)] = problem.numHeads;
    bound[std::string(KV_HEADS_TOKEN)] = problem.numKvHeads;
    bound[std::string(SEQ_Q_TOKEN)] = problem.seqLenQ;
    bound[std::string(SEQ_KV_TOKEN)] = problem.seqLenKv;
    bound[std::string(WINDOW_LEFT_TOKEN)] = problem.windowLeft;
    bound[std::string(WINDOW_RIGHT_TOKEN)] = problem.windowRight;
    bound[std::string(REDUCE_PLANES_TOKEN)] = reducePlanes(problem);
    bound[std::string(BIAS_ROW_BROADCAST_TOKEN)]
        = int64_t{problem.biasUid != bwd::NO_UID && problem.biasStrides.seq == 0 ? 1 : 0};
    return bound;
}

/// What kernel_match reads of the bound tokens.
struct GraphFacts
{
    std::string dtype;
    int64_t graphClass = 0;
    int64_t headDimQk = 0;
    int64_t headDimV = 0;
    bool dropout = false;
    bool dbias = false;
    bool gqaPack = false;
    int64_t batch = 0;
    int64_t numHeads = 0;
    int64_t numKvHeads = 0;
    int64_t seqLenQ = 0;
    int64_t seqLenKv = 0;
    int64_t reducePlanes = 0;
};

std::optional<GraphFacts> readFacts(const BoundTokens& bound)
{
    const auto dtype = bound.find(std::string(DTYPE_TOKEN));
    if(dtype == bound.end() || !std::holds_alternative<std::string>(dtype->second))
    {
        return std::nullopt;
    }
    const auto graphClass = tryGetBoundInt(bound, CLASS_TOKEN);
    const auto headDimQk = tryGetBoundInt(bound, HEAD_DIM_QK_TOKEN);
    const auto headDimV = tryGetBoundInt(bound, HEAD_DIM_V_TOKEN);
    const auto dropout = tryGetBoundInt(bound, DROPOUT_TOKEN);
    const auto dbias = tryGetBoundInt(bound, DBIAS_TOKEN);
    const auto gqaPack = tryGetBoundInt(bound, GQA_PACK_TOKEN);
    const auto batch = tryGetBoundInt(bound, BATCH_TOKEN);
    const auto numHeads = tryGetBoundInt(bound, HEADS_TOKEN);
    const auto numKvHeads = tryGetBoundInt(bound, KV_HEADS_TOKEN);
    const auto seqLenQ = tryGetBoundInt(bound, SEQ_Q_TOKEN);
    const auto seqLenKv = tryGetBoundInt(bound, SEQ_KV_TOKEN);
    const auto planes = tryGetBoundInt(bound, REDUCE_PLANES_TOKEN);
    if(!graphClass || !headDimQk || !headDimV || !dropout || !dbias || !gqaPack || !batch
       || !numHeads || !numKvHeads || !seqLenQ || !seqLenKv || !planes)
    {
        return std::nullopt;
    }
    return GraphFacts{std::get<std::string>(dtype->second),
                      *graphClass,
                      *headDimQk,
                      *headDimV,
                      *dropout != 0,
                      *dbias != 0,
                      *gqaPack != 0,
                      *batch,
                      *numHeads,
                      *numKvHeads,
                      *seqLenQ,
                      *seqLenKv,
                      *planes};
}

/**
 * @brief Kernel-scoped applicability: the object's class, dtype, dropout, head-dim tile,
 *        dB store and GQA packing against the graph, and a launch grid within int32
 *        workgroups and 32-bit work-items on its x axis (the bias staging contract is
 *        graph_match's, BI-8).
 */
bool flydslSdpaBwdMergedKernelMatches(const MatchContext& /*context*/,
                                      const BoundTokens& bound,
                                      const KernelDefinition& kernel)
{
    const auto facts = readFacts(bound);
    const auto row = readRow(kernel);
    if(!facts || !row)
    {
        return false;
    }
    if(row->dtype != facts->dtype || (row->dropout != 0) != facts->dropout)
    {
        return false;
    }
    if(row->causal != (facts->graphClass == CLASS_CAUSAL ? 1 : 0)
       || row->hasBias != (facts->graphClass == CLASS_BIAS ? 1 : 0))
    {
        return false;
    }
    if(!servesHeadDims(*row, facts->headDimQk, facts->headDimV))
    {
        return false;
    }
    // store_db 0 builds the dQ role without its dB store.
    if(facts->dbias && row->storeDb == 0)
    {
        return false;
    }
    // A packed row serves dense GQA whose packed spans fit, at a query tile the span bound
    // covers: a row that records no tile, or one above the bound, serves nothing.
    if(row->gqaPack == 1
       && (!facts->gqaPack || row->blockQ <= 0 || row->blockQ > native::PACK_MAX_BLOCK_Q))
    {
        return false;
    }
    // The reduce launch puts one plane on each grid row.
    if(facts->reducePlanes > GRID_YZ_LIMIT)
    {
        return false;
    }
    return mergedGridBlocks(facts->batch,
                            facts->numHeads,
                            facts->numKvHeads,
                            facts->seqLenQ,
                            facts->seqLenKv,
                            *row)
        .has_value();
}

/// The score is the row's priority plus a tie-breaker in [-0.25, 0.5] for wave count / tile
/// geometry by sequence length (`gfx942` nw={1,2,4}, `gfx950` nw=2 mfma_rows=16). Rows of
/// equal score tie, and a tie breaks on kernelId.
double flydslSdpaBwdMergedScore(const MatchContext& context,
                                const BoundTokens& bound,
                                const KernelDefinition& kernel)
{
    const auto base = static_cast<double>(kernel.priority);
    const auto row = readRow(kernel);
    const auto seqQ = tryGetBoundInt(bound, SEQ_Q_TOKEN);
    const auto seqKv = tryGetBoundInt(bound, SEQ_KV_TOKEN);
    if(!row || !seqQ || !seqKv)
    {
        return base;
    }
    const auto windowLeft = tryGetBoundInt(bound, WINDOW_LEFT_TOKEN);
    const auto windowRight = tryGetBoundInt(bound, WINDOW_RIGHT_TOKEN);
    int64_t effSeqKv = *seqKv;
    const bool hasWindow = (windowLeft && *windowLeft != bwd::NO_WINDOW)
                           || (windowRight && *windowRight != bwd::NO_WINDOW && *windowRight != 0);
    if(hasWindow)
    {
        const int64_t leftSpan = (windowLeft && *windowLeft != bwd::NO_WINDOW)
                                     ? std::min(*seqKv, std::max<int64_t>(0, *windowLeft))
                                     : *seqKv;
        const int64_t rightSpan = (windowRight && *windowRight != bwd::NO_WINDOW)
                                      ? std::min(*seqKv, std::max<int64_t>(0, *windowRight))
                                      : *seqKv;
        const int64_t windowSum
            = (leftSpan >= *seqKv - rightSpan) ? *seqKv : (leftSpan + rightSpan);
        effSeqKv = std::max<int64_t>(1, std::min(*seqKv, windowSum));
    }
    const int64_t minSeq = std::min(*seqQ, effSeqKv);
    const int64_t maxSeq = std::max(*seqQ, effSeqKv);
    const int64_t mfmaRows = flydsl_sdpa::integerMetadata(kernel, "mfma_rows").value_or(-1);

    // gfx950 nw=2, mr=16: beats nw=4, mr=32 for tiny-S (<=128, or min<=16) and D=72/80 (tile=96, pad=1).
    if(mfmaRows == 16 && row->blockThreads == 128)
    {
        const auto headDimQk = tryGetBoundInt(bound, HEAD_DIM_QK_TOKEN);
        const auto headDimV = tryGetBoundInt(bound, HEAD_DIM_V_TOKEN);
        const bool needsPad96 = headDimQk && headDimV && (*headDimQk < 96 || *headDimV < 96);
        if(maxSeq <= 128 || minSeq <= 16 || (row->tile == 96 && row->padded == 1 && needsPad96))
        {
            return base + 0.5;
        }
        return base - 0.25;
    }
    // gfx942 / gfx90a merged_mfma16: nw=1 (64 threads), nw=2 (128 threads), nw=4 (256 threads).
    const std::string_view arch = context.deviceProperties.gcnArchName;
    const bool isGfx942OrGfx90a = arch.rfind("gfx942", 0) == 0 || arch.rfind("gfx90a", 0) == 0;
    if(isGfx942OrGfx90a && mfmaRows == -1 && row->blockKv == row->blockM
       && row->blockThreads == row->blockKv * 4)
    {
        int64_t wantedThreads = 256;
        if(minSeq <= 16)
        {
            wantedThreads = 64;
        }
        else if(maxSeq <= 77)
        {
            wantedThreads = 128;
        }
        if(row->blockThreads == wantedThreads)
        {
            return base + 0.5;
        }
    }
    return base;
}

// ---------------------------------------------------------------------------
// Launch values
// ---------------------------------------------------------------------------

/// Everything graph- and kernel-derived, resolved once at prepare(). Holds no reference to
/// the match context.
struct MergedPlan : native::BwdPlanCommon
{
    unsigned int gridBlocks = 0;
    /// The row fields a saved launch carries beside the problem.
    int64_t tile = 0;
    int64_t blockKv = 0;
    int64_t blockM = 0;
};

bwd::SdpaBwdProblem problemOf(const MatchContext& context)
{
    return native::matchedProblemOf(context, bwd::MatchOptions{}, ERROR_SCOPE);
}

/// The plan over a problem and the record of its kernel. The one place a plan is derived, so a
/// plan built at prepare() and one restored from saved values are the same function of their
/// inputs. @p reduceSymbol is kept when the problem's dBias is broadcast.
MergedPlan makePlan(const bwd::SdpaBwdProblem& problem,
                    const native::Uids& uids,
                    native::ScalarOperands scalars,
                    const Row& row,
                    std::string_view reduceSymbol,
                    const std::string& kernelName)
{
    const auto blocks = mergedGridBlocks(problem.batch,
                                         problem.numHeads,
                                         problem.numKvHeads,
                                         problem.seqLenQ,
                                         problem.seqLenKv,
                                         row);
    if(!blocks)
    {
        native::failBadParam(
            ERROR_SCOPE, "launch grid exceeds the launch limits for kernel '" + kernelName + "'");
    }
    MergedPlan plan;
    plan.problem = problem;
    plan.uids = uids;
    plan.blockThreads = static_cast<unsigned int>(row.blockThreads);
    plan.gridBlocks = static_cast<unsigned int>(*blocks);
    plan.tile = row.tile;
    plan.blockKv = row.blockKv;
    plan.blockM = row.blockM;

    native::bindProblemOperands(plan, uids, scalars, row.tile);

    plan.workspace = native::workspaceLayout(problem);
    if(plan.workspace.reduces)
    {
        plan.reduceSymbol = std::string(reduceSymbol);
        plan.reduceGrid = native::reduceGridOf(problem);
    }
    plan.tailzeroMask = native::tailzeroMaskOf(problem);
    if(plan.tailzeroMask != 0)
    {
        const auto tailzeroGrid = native::tailzeroGridOf(problem);
        if(!tailzeroGrid)
        {
            native::failBadParam(ERROR_SCOPE, "the tail-zero launch grid exceeds its limits");
        }
        plan.tailzeroGrid = *tailzeroGrid;
    }
    return plan;
}

MergedPlan planFor(const MatchContext& context, const KernelDefinition& kernel)
{
    const auto problem = problemOf(context);

    const auto row = readRow(kernel);
    if(!row)
    {
        native::failBadParam(ERROR_SCOPE,
                             "kernel '" + kernel.name + "' lacks a field of the merged record");
    }

    // Read only for a broadcast dBias: an object without one never names a reduce kernel.
    const auto reduceSymbol
        = flydsl_sdpa::stringMetadata(kernel, REDUCE_SYMBOL_FIELD).value_or(std::string());
    auto plan = makePlan(problem,
                         native::uidsOf(context),
                         native::scalarOperandsOf(context.graph.getTensorMap(), problem),
                         *row,
                         reduceSymbol,
                         kernel.name);
    if(plan.workspace.reduces && reduceSymbol.empty())
    {
        native::failBadParam(ERROR_SCOPE,
                             "kernel '" + kernel.name
                                 + "' serves a broadcast dBias but names no reduce kernel");
    }
    return plan;
}

/// The plan from saved values, with no graph, bound tokens or kernel record. The workspace
/// layout, grid, window, threshold and flags are recomputed from the restored problem, and a
/// problem that cannot be launched is refused. The plain handler also refuses a problem that
/// needs the reduce kernel, which it does not launch.
template <bool REDUCES>
MergedPlan restoredPlan(const SavedLaunchInputs& inputs)
{
    const auto launch = REDUCES ? readFlydslSdpaBwdMergedReduceLaunchInputs(inputs)
                                : readFlydslSdpaBwdMergedLaunchInputs(inputs);
    Row row;
    row.tile = launch.headDim;
    row.blockThreads = launch.blockThreads;
    row.blockKv = launch.blockKv;
    row.blockM = launch.blockM;

    const int64_t widest = std::max(launch.problem.headDimQk, launch.problem.headDimV);
    if(widest > row.tile)
    {
        detail::refuseBwdRestore(inputs,
                                 "the head dim " + std::to_string(widest)
                                     + " exceeds the tile head_dim " + std::to_string(row.tile)
                                     + " of the kernel");
    }

    MergedPlan plan;
    try
    {
        plan = makePlan(launch.problem,
                        launch.uids,
                        launch.scalars,
                        row,
                        std::string_view{},
                        "of the saved plan");
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        if(error.getStatus() != HIPDNN_PLUGIN_STATUS_BAD_PARAM)
        {
            throw;
        }
        detail::refuseBwdRestore(inputs,
                                 "the saved problem cannot be launched: " + error.getMessage());
    }
    if constexpr(!REDUCES)
    {
        if(plan.workspace.reduces)
        {
            detail::refuseBwdRestore(inputs,
                                     "the saved problem has a broadcast dBias, which needs the "
                                     "reduce kernel this dispatch does not launch");
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------
// Kernel argument lists
// ---------------------------------------------------------------------------

/**
 * @brief The merged kernel's arguments, in parameter order (`_PARAMS["merged"]` in
 *        `_sdpa_bwd_cdna_build.py`).
 *
 * A pointer is 8 bytes, a count or flag 4 (i32, f32) and a stride, offset or multiplier 8 (i64),
 * each at its natural offset: 82 arguments, the offset and statistics arguments after
 * `seqinfo_k1`. tie() is the one listing: launch passes it
 * through, mergedSignature() reads its types, and the tests' golden dumps serialize it.
 */
struct MergedKernargs
{
    void* q = nullptr;
    void* k = nullptr;
    void* v = nullptr;
    void* bias = nullptr;
    void* o = nullptr;
    void* dO = nullptr;
    void* dK = nullptr;
    void* dV = nullptr;
    void* dQ = nullptr;
    void* dBias = nullptr;
    void* lse = nullptr;
    int32_t batchSize = 0;
    void* seqinfoQ0 = nullptr;
    void* seqinfoQ1 = nullptr;
    void* seqinfoK0 = nullptr;
    void* seqinfoK1 = nullptr;
    int64_t mulQ = 0;
    int64_t mulK = 0;
    native::OffsetArgs offV;
    native::OffsetArgs offO;
    native::OffsetArgs offDO;
    native::OffsetArgs offDQ;
    native::OffsetArgs offDK;
    native::OffsetArgs offDV;
    native::StatsArgs stats;
    int32_t varlenBits = 0;
    int32_t numSeqlens = 0;
    int32_t maxSeqlenQ = 0;
    int32_t maxSeqlenK = 0;
    int32_t windowLeft = 0;
    int32_t windowRight = 0;
    void* philoxSeed = nullptr;
    void* philoxOffset1 = nullptr;
    int64_t philoxOffset2 = 0;
    int32_t idropoutP = 0;
    float dropoutScale = 1.0F;
    int32_t numHeadQ = 0;
    int32_t numHeadK = 0;
    int32_t hdimQk = 0;
    int32_t hdimVo = 0;
    float smScale = 0.0F;
    bwd::Strides strideQ;
    bwd::Strides strideK;
    bwd::Strides strideV;
    bwd::Strides strideO;
    bwd::Strides strideDO;
    bwd::Strides strideDK;
    bwd::Strides strideDV;
    bwd::Strides strideDQ;
    bwd::Strides strideB;
    bwd::Strides strideDB;
    int32_t rtFlags = 0;

    auto tie() const
    {
        return std::tie(q,
                        k,
                        v,
                        bias,
                        o,
                        dO,
                        dK,
                        dV,
                        dQ,
                        dBias,
                        lse,
                        batchSize,
                        seqinfoQ0,
                        seqinfoQ1,
                        seqinfoK0,
                        seqinfoK1,
                        mulQ,
                        mulK,
                        offV.offset,
                        offV.multiplier,
                        offO.offset,
                        offO.multiplier,
                        offDO.offset,
                        offDO.multiplier,
                        offDQ.offset,
                        offDQ.multiplier,
                        offDK.offset,
                        offDK.multiplier,
                        offDV.offset,
                        offDV.multiplier,
                        stats.offset.offset,
                        stats.offset.multiplier,
                        stats.strides.batch,
                        stats.strides.head,
                        stats.strides.seq,
                        varlenBits,
                        numSeqlens,
                        maxSeqlenQ,
                        maxSeqlenK,
                        windowLeft,
                        windowRight,
                        philoxSeed,
                        philoxOffset1,
                        philoxOffset2,
                        idropoutP,
                        dropoutScale,
                        numHeadQ,
                        numHeadK,
                        hdimQk,
                        hdimVo,
                        smScale,
                        strideQ.batch,
                        strideQ.head,
                        strideQ.seq,
                        strideK.batch,
                        strideK.head,
                        strideK.seq,
                        strideV.batch,
                        strideV.head,
                        strideV.seq,
                        strideO.batch,
                        strideO.head,
                        strideO.seq,
                        strideDO.batch,
                        strideDO.head,
                        strideDO.seq,
                        strideDK.batch,
                        strideDK.head,
                        strideDK.seq,
                        strideDV.batch,
                        strideDV.head,
                        strideDV.seq,
                        strideDQ.batch,
                        strideDQ.head,
                        strideDQ.seq,
                        strideB.batch,
                        strideB.head,
                        strideB.seq,
                        strideDB.batch,
                        strideDB.head,
                        strideDB.seq,
                        rtFlags);
    }
};

const std::vector<KernelArgument>& mergedSignature()
{
    static const std::vector<KernelArgument> s_signature = native::signatureOf<MergedKernargs>();
    return s_signature;
}

// ---------------------------------------------------------------------------
// Launch arguments
// ---------------------------------------------------------------------------

struct LaunchArguments
{
    MergedKernargs merged;
    std::optional<native::ReduceKernargs> reduce;
    /// Set when the graph needs the tail-zero launch after the kernel and the reduce.
    std::optional<native::TailzeroKernargs> tailzero;
    std::optional<native::SeedUpload> seedUpload;
};

/// Every argument of the launch, from the plan and the execute-time buffers; touches no
/// device. @p workspace is the caller's, laid out as plan.workspace says.
LaunchArguments launchArguments(const MergedPlan& plan,
                                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                uint32_t numDeviceBuffers,
                                void* workspace)
{
    const auto& problem = plan.problem;
    const auto& layout = plan.workspace;
    native::requireWorkspace(layout, workspace);
    const auto buffer = [&](int64_t uid) {
        return hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr;
    };

    LaunchArguments arguments;
    auto& m = arguments.merged;
    m.q = buffer(plan.uids.q);
    m.k = buffer(plan.uids.k);
    m.v = buffer(plan.uids.v);
    m.o = buffer(plan.uids.o);
    m.dO = buffer(plan.uids.dO);
    m.dK = buffer(plan.uids.dK);
    m.dV = buffer(plan.uids.dV);
    m.dQ = buffer(plan.uids.dQ);
    // The raw statistics of the forward: the kernel turns -inf into +inf itself.
    m.lse = buffer(plan.uids.stats);
    // A tensor the graph does not use is passed as O, as the harness does.
    m.bias = problem.biasUid != bwd::NO_UID ? buffer(problem.biasUid) : m.o;

    m.batchSize = toInt32(problem.batch, "batch");
    // Unread slots stay O, as the harness passes them; a padded graph's lengths are its
    // `seq_len_q` / `seq_len_kv` tensors, and nothing is packed (num_seqlens stays 0). A
    // dense tensor passes a null offset array and multiplier 0.
    m.seqinfoQ0 = problem.paddingMask ? buffer(problem.seqLenQUid) : m.o;
    m.seqinfoQ1 = native::offsetArgsOf(problem.ragged.q, buffer).offset;
    m.seqinfoK0 = problem.paddingMask ? buffer(problem.seqLenKvUid) : m.o;
    m.seqinfoK1 = native::offsetArgsOf(problem.ragged.k, buffer).offset;
    m.mulQ = problem.ragged.q.multiplier;
    m.mulK = problem.ragged.k.multiplier;
    m.offV = native::offsetArgsOf(problem.ragged.v, buffer);
    m.offO = native::offsetArgsOf(problem.ragged.o, buffer);
    m.offDO = native::offsetArgsOf(problem.ragged.dO, buffer);
    m.offDQ = native::offsetArgsOf(problem.ragged.dQ, buffer);
    m.offDK = native::offsetArgsOf(problem.ragged.dK, buffer);
    m.offDV = native::offsetArgsOf(problem.ragged.dV, buffer);
    m.stats = native::statsArgsOf(problem, buffer);
    m.stats.strides = native::rowStatsStrides(m.stats.strides, problem.seqLenQ);
    m.varlenBits = plan.varlenBits;
    m.numSeqlens = 0;
    m.maxSeqlenQ = toInt32(problem.seqLenQ, "seqlen_q");
    m.maxSeqlenK = toInt32(problem.seqLenKv, "seqlen_k");
    m.windowLeft = plan.window.left;
    m.windowRight = plan.window.right;

    const auto seed = native::bindSeed(
        problem, layout, plan.scalars, deviceBuffers, numDeviceBuffers, workspace, m.o);
    m.philoxSeed = seed.seed;
    m.philoxOffset1 = seed.offset;
    arguments.seedUpload = seed.upload;
    if(problem.seedForm != bwd::SeedForm::NONE)
    {
        m.idropoutP = plan.dropoutThreshold;
        m.dropoutScale = plan.dropoutScale;
    }
    // The one-offset API: the second Philox scalar is zero.
    m.philoxOffset2 = 0;

    m.numHeadQ = toInt32(problem.numHeads, "num_head_q");
    m.numHeadK = toInt32(problem.numKvHeads, "num_head_k");
    m.hdimQk = toInt32(problem.headDimQk, "hdim_qk");
    m.hdimVo = toInt32(problem.headDimV, "hdim_vo");
    m.smScale = native::resolveScale(problem, plan.scalars, deviceBuffers, numDeviceBuffers);

    m.strideQ = native::rowPitchStrides(problem.q, problem.seqLenQ, problem.headDimQk);
    m.strideK = native::rowPitchStrides(problem.k, problem.seqLenKv, problem.headDimQk);
    m.strideV = native::rowPitchStrides(problem.v, problem.seqLenKv, problem.headDimV);
    m.strideO = native::rowPitchStrides(problem.o, problem.seqLenQ, problem.headDimV);
    m.strideDO = native::rowPitchStrides(problem.dO, problem.seqLenQ, problem.headDimV);
    m.strideDK = native::rowPitchStrides(problem.dK, problem.seqLenKv, problem.headDimQk);
    m.strideDV = native::rowPitchStrides(problem.dV, problem.seqLenKv, problem.headDimV);
    m.strideDQ = native::rowPitchStrides(problem.dQ, problem.seqLenQ, problem.headDimQk);
    m.strideB = problem.biasUid != bwd::NO_UID ? problem.biasStrides : bwd::Strides{};

    // dBias: none requested leaves DB as O over zero strides, with which the kernel drops
    // every store; a broadcast one lands in the workspace and is summed after; any other
    // is written in place.
    m.dBias = m.o;
    if(problem.dbiasUid != bwd::NO_UID)
    {
        if(layout.reduces)
        {
            m.dBias = native::inWorkspace(workspace, layout.dbias.offset);
            m.strideDB = layout.dbiasStrides;

            arguments.reduce
                = native::reduceKernargsOf(problem, layout, m.dBias, buffer(problem.dbiasUid));
        }
        else
        {
            m.dBias = buffer(problem.dbiasUid);
            m.strideDB = problem.dbiasStrides;
            // The kernel bounds dB by Sq * stride_seq_q, so a zero row stride (a unit Sq)
            // drops every store: the row pitch stands in.
            if(m.strideDB.seq == 0)
            {
                m.strideDB.seq = problem.seqLenKv;
            }
        }
    }
    if(plan.tailzeroMask != 0)
    {
        arguments.tailzero = native::tailzeroKernargsOf(problem,
                                                        buffer(plan.uids.dQ),
                                                        buffer(plan.uids.dK),
                                                        buffer(plan.uids.dV),
                                                        buffer(problem.seqLenQUid),
                                                        buffer(problem.seqLenKvUid));
    }
    m.rtFlags = plan.runtimeFlags;
    return arguments;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

using LaunchRecord = native::LaunchRecord;

/// The merged kernel, the reduce kernel when the graph needs one, and the plan.
class PreparedFlydslSdpaBwdMerged : public IngestorPreparedDispatch
{
public:
    PreparedFlydslSdpaBwdMerged(MergedPlan plan,
                                IngestorKernelCode mergedCode,
                                LaunchRecord mergedRecord,
                                std::optional<IngestorKernelCode> reduceCode,
                                std::optional<LaunchRecord> reduceRecord,
                                std::optional<IngestorKernelCode> tailzeroCode,
                                std::optional<LaunchRecord> tailzeroRecord)
        : _plan(std::move(plan))
        , _merged(std::move(mergedCode))
        , _mergedRecord(std::move(mergedRecord))
        , _reduce(std::move(reduceCode))
        , _reduceRecord(std::move(reduceRecord))
        , _tailzero(std::move(tailzeroCode))
        , _tailzeroRecord(std::move(tailzeroRecord))
    {
    }

    const MergedPlan& plan() const
    {
        return _plan;
    }

    compilation::IRunnableKernel& mergedForStream(hipStream_t stream) const
    {
        return _merged.kernelForStream(stream);
    }

    compilation::IRunnableKernel& reduceForStream(hipStream_t stream) const
    {
        return _reduce->kernelForStream(stream);
    }

    compilation::IRunnableKernel& tailzeroForStream(hipStream_t stream) const
    {
        return _tailzero->kernelForStream(stream);
    }

    const IngestorKernelCode& kernelCode() const override
    {
        return _merged;
    }

    std::vector<IngestorLaunchedKernel> launchedKernels() const override
    {
        return native::launchedKernelsOf(MERGED_LAUNCH,
                                         _merged,
                                         _mergedRecord,
                                         {{REDUCE_LAUNCH, &_reduce, &_reduceRecord},
                                          {TAILZERO_LAUNCH, &_tailzero, &_tailzeroRecord}});
    }

    /// The scale, seed and offset the launch resolves at execute.
    std::vector<int64_t> userSuppliedPassByValueUids() const override
    {
        return native::userSuppliedUidsOf(_plan.scalars, true);
    }

private:
    MergedPlan _plan;
    IngestorKernelCode _merged;
    LaunchRecord _mergedRecord;
    std::optional<IngestorKernelCode> _reduce;
    std::optional<LaunchRecord> _reduceRecord;
    std::optional<IngestorKernelCode> _tailzero;
    std::optional<LaunchRecord> _tailzeroRecord;
};

/**
 * @brief The native dispatch behind one of this pack's UDDs: sizes the workspace, uploads the
 *        seed, launches the merged kernel and, for a broadcast dBias, the reduce kernel.
 *
 * With @p REDUCES the dispatch serves the rows that name a `reduce_symbol`: each carries the
 * reduce kernel as the launch `dbias_reduce` of its `sources`, built from its own entry. The
 * plain dispatch serves the rows that name none and refuses one that does.
 *
 * Saves and restores all its launches (supportsSavingAllLaunches()) under the contract of
 * its dispatch name (FlydslSdpaBwdLaunchValues.hpp). A stage that launches the reduce
 * kernel saves the launches `merged` and `dbias_reduce`, and one that launches the
 * tail-zero kernel also saves `tailzero`, each a code object of its own; a stage with
 * neither saves its one kernel under the empty name.
 */
template <bool REDUCES>
class FlydslSdpaBwdMergedDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    FlydslSdpaBwdMergedDispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                                       const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
    }

    std::set<std::string> launchNames() const override
    {
        std::set<std::string> names{std::string(MERGED_LAUNCH), std::string(TAILZERO_LAUNCH)};
        if constexpr(REDUCES)
        {
            names.insert(std::string(REDUCE_LAUNCH));
        }
        return names;
    }

    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& /*kernel*/) const override
    {
        return native::workspaceLayout(problemOf(context)).totalBytes;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& kernel) const override
    {
        auto plan = planFor(context, kernel);

        // Every launch's definition and the reduce and tail-zero argument lists are resolved
        // before any code object loads, so a row that lacks a launch or disagrees on the ABI
        // fails on the host whatever the state of the archive.
        const auto mergedKernel = launchKernelDefinition(kernel, std::string(MERGED_LAUNCH));
        std::optional<KernelDefinition> reduceKernel;
        if(plan.workspace.reduces)
        {
            if constexpr(REDUCES)
            {
                reduceKernel = launchKernelDefinition(kernel, std::string(REDUCE_LAUNCH));
                requireSignatureMatch(reduceKernel->source.signature,
                                      native::reduceSignature(),
                                      reduceKernel->source.symbol,
                                      describeDescriptor("kernel", kernel.name, kernel.kernelId));
            }
            else
            {
                native::failBadParam(
                    ERROR_SCOPE,
                    "kernel '" + kernel.name + "' names the reduce kernel '" + plan.reduceSymbol
                        + "' but is dispatched by the merged handler, which launches no "
                          "reduce: the merged_reduce handler does");
            }
        }
        std::optional<KernelDefinition> tailzeroKernel;
        if(plan.tailzeroMask != 0)
        {
            tailzeroKernel = launchKernelDefinition(kernel, std::string(TAILZERO_LAUNCH));
            requireSignatureMatch(tailzeroKernel->source.signature,
                                  native::tailzeroSignature(),
                                  tailzeroKernel->source.symbol,
                                  describeDescriptor("kernel", kernel.name, kernel.kernelId));
        }

        // Built from the arch alone; see FlydslRmsNormNative.cpp's prepare().
        const compilation::KernelCompileOptions options(context.deviceProperties.gcnArchName);
        auto mergedCode = buildIngestorKernelCode(
            _kernelCompiler, _kpackLoader, context, mergedKernel, options, mergedSignature());
        mergedCode.setBlockSize(plan.blockThreads, 1, 1);
        mergedCode.setGridSize(plan.gridBlocks, 1, 1);
        LaunchRecord mergedRecord{mergedKernel.source.kind, mergedKernel.source.signature};

        auto reduce
            = native::buildOptionalLaunch(_kernelCompiler,
                                          _kpackLoader,
                                          context,
                                          reduceKernel.has_value() ? &*reduceKernel : nullptr,
                                          options,
                                          native::reduceSignature(),
                                          native::REDUCE_THREADS,
                                          plan.reduceGrid.x,
                                          plan.reduceGrid.y);
        auto tailzero
            = native::buildOptionalLaunch(_kernelCompiler,
                                          _kpackLoader,
                                          context,
                                          tailzeroKernel.has_value() ? &*tailzeroKernel : nullptr,
                                          options,
                                          native::tailzeroSignature(),
                                          native::TAILZERO_THREADS,
                                          plan.tailzeroGrid.x,
                                          plan.tailzeroGrid.y);
        return std::make_unique<PreparedFlydslSdpaBwdMerged>(std::move(plan),
                                                             std::move(mergedCode),
                                                             std::move(mergedRecord),
                                                             std::move(reduce.code),
                                                             std::move(reduce.record),
                                                             std::move(tailzero.code),
                                                             std::move(tailzero.record));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& preparedBwd = dynamic_cast<const PreparedFlydslSdpaBwdMerged&>(prepared);
        const auto arguments
            = launchArguments(preparedBwd.plan(), deviceBuffers, numDeviceBuffers, workspace);
        const auto stream = handle.getStream();

        if(arguments.seedUpload.has_value())
        {
            native::uploadSeed(*arguments.seedUpload, workspace, stream);
        }
        // Changing either argument list means changing its struct with it: the signature the
        // descriptor is checked against is read from the same tie().
        std::apply(
            [&](const auto&... argument) {
                preparedBwd.mergedForStream(stream).launch(stream, argument...);
            },
            arguments.merged.tie());
        if(arguments.reduce.has_value())
        {
            std::apply(
                [&](const auto&... argument) {
                    preparedBwd.reduceForStream(stream).launch(stream, argument...);
                },
                arguments.reduce->tie());
        }
        if(arguments.tailzero.has_value())
        {
            std::apply(
                [&](const auto&... argument) {
                    preparedBwd.tailzeroForStream(stream).launch(stream, argument...);
                },
                arguments.tailzero->tie());
        }
    }

    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& prepared) const override
    {
        const auto& plan = dynamic_cast<const PreparedFlydslSdpaBwdMerged&>(prepared).plan();
        return SavedLaunchInputs{
            std::string(REDUCES ? FLYDSL_SDPA_BWD_MERGED_REDUCE_DISPATCH_SYMBOL_V1
                                : FLYDSL_SDPA_BWD_MERGED_DISPATCH_SYMBOL_V1),
            flydslSdpaBwdMergedLaunchValues(FlydslSdpaBwdMergedLaunchInputs{plan.problem,
                                                                            plan.uids,
                                                                            plan.scalars,
                                                                            plan.tile,
                                                                            plan.blockThreads,
                                                                            plan.blockKv,
                                                                            plan.blockM})};
    }

    std::unique_ptr<PreparedDispatch> restoreLaunch(const SavedLaunchInputs& inputs,
                                                    SavedKernelCode code,
                                                    int deviceOrdinal) const override
    {
        std::vector<SavedKernelCode> codes;
        codes.push_back(std::move(code));
        return restoreLaunches(inputs, std::move(codes), deviceOrdinal);
    }

    /// Refuses, in this order and each as INCOMPATIBLE: a kernel whose recorded signature is
    /// not the one this handler launches (the reduce kernel's is native::reduceSignature());
    /// a dispatch name of another contract; an extra, missing or mistyped launch value; a
    /// value out of range or a problem that cannot be launched; a set of launch names that is
    /// not the set the recomputed problem implies (the one unnamed launch without a reduce or
    /// tail-zero launch, otherwise `merged` with `dbias_reduce` and `tailzero` as the problem
    /// needs them); and code the driver refuses.
    std::unique_ptr<PreparedDispatch> restoreLaunches(const SavedLaunchInputs& inputs,
                                                      std::vector<SavedKernelCode> codes,
                                                      int deviceOrdinal) const override
    {
        const native::LaunchNames names{MERGED_LAUNCH, {}, REDUCE_LAUNCH, TAILZERO_LAUNCH, {}, {}};
        native::requireSavedSignatures(
            inputs, codes, names, mergedSignature(), native::tailzeroSignature());

        auto plan = restoredPlan<REDUCES>(inputs);

        const bool reduces = plan.workspace.reduces;
        const bool zeroesTails = plan.tailzeroMask != 0;
        const auto selected
            = native::selectSavedLaunches(inputs, codes, false, reduces, zeroesTails, names);
        if(reduces)
        {
            plan.reduceSymbol = selected.reduce->symbol;
        }

        auto merged = native::loadSavedKernel(inputs, std::move(*selected.primary), deviceOrdinal);
        merged.code.setBlockSize(plan.blockThreads, 1, 1);
        merged.code.setGridSize(plan.gridBlocks, 1, 1);

        auto reduce = native::loadOptionalLaunch(inputs,
                                                 selected.reduce,
                                                 deviceOrdinal,
                                                 native::REDUCE_THREADS,
                                                 plan.reduceGrid.x,
                                                 plan.reduceGrid.y);
        auto tailzero = native::loadOptionalLaunch(inputs,
                                                   selected.tailzero,
                                                   deviceOrdinal,
                                                   native::TAILZERO_THREADS,
                                                   plan.tailzeroGrid.x,
                                                   plan.tailzeroGrid.y);
        return std::make_unique<PreparedFlydslSdpaBwdMerged>(std::move(plan),
                                                             std::move(merged.code),
                                                             std::move(merged.record),
                                                             std::move(reduce.code),
                                                             std::move(reduce.record),
                                                             std::move(tailzero.code),
                                                             std::move(tailzero.record));
    }

    bool supportsSaving() const override
    {
        return true;
    }

    bool supportsSavingAllLaunches() const override
    {
        return true;
    }

private:
    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
};

compilation::KpackModuleCache& flydslSdpaBwdMergedKpackModuleCache()
{
    // This pack's own; see flydslSdpaCdnaKpackModuleCache().
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

/// Process-lifetime: the registry holds a non-owning pointer to it.
template <bool REDUCES>
const FlydslSdpaBwdMergedDispatchHandler<REDUCES>& flydslSdpaBwdMergedDispatchHandler()
{
    static const compilation::HiprtcKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(
        flydslSdpaBwdMergedKpackModuleCache());
    static const FlydslSdpaBwdMergedDispatchHandler<REDUCES> s_dispatchHandler(s_kernelCompiler,
                                                                               s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

void resetFlydslSdpaBwdMergedModuleCache()
{
    flydslSdpaBwdMergedKpackModuleCache().clear();
}

void registerFlydslSdpaBwdMergedSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &flydslSdpaBwdMergedGraphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &flydslSdpaBwdMergedKernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &flydslSdpaBwdMergedScore);
    scope.add(std::string(DISPATCH_SYMBOL), &flydslSdpaBwdMergedDispatchHandler<false>());
    scope.add(std::string(REDUCE_DISPATCH_SYMBOL), &flydslSdpaBwdMergedDispatchHandler<true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_MERGED_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdMergedDispatchHandler<false>());
    scope.add(std::string(FLYDSL_SDPA_BWD_MERGED_REDUCE_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdMergedDispatchHandler<true>());
}

const std::vector<KernelArgument>& flydslSdpaBwdMergedSignature()
{
    return mergedSignature();
}

FlydslSdpaBwdMergedLaunchDump describeFlydslSdpaBwdMergedLaunchForTesting(
    const MatchContext& context,
    const KernelDefinition& kernel,
    const std::vector<hipdnnPluginDeviceBuffer_t>& buffers,
    void* workspace)
{
    const auto plan = planFor(context, kernel);
    const auto arguments
        = launchArguments(plan, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace);

    FlydslSdpaBwdMergedLaunchDump dump;
    dump.kernarg = native::kernargImage(arguments.merged);
    dump.block = plan.blockThreads;
    dump.grid = {plan.gridBlocks, 1, 1};
    dump.workspaceBytes = plan.workspace.totalBytes;
    if(arguments.reduce.has_value())
    {
        dump.reduces = true;
        dump.reduceSymbol = plan.reduceSymbol;
        dump.reduceKernarg = native::kernargImage(*arguments.reduce);
        dump.reduceBlock = native::REDUCE_THREADS;
        dump.reduceGrid = {plan.reduceGrid.x, plan.reduceGrid.y, 1};
    }
    if(arguments.tailzero.has_value())
    {
        dump.tailzero = true;
        dump.tailzeroKernarg = native::kernargImage(*arguments.tailzero);
        dump.tailzeroBlock = native::TAILZERO_THREADS;
        dump.tailzeroGrid = {plan.tailzeroGrid.x, plan.tailzeroGrid.y, 1};
    }
    if(arguments.seedUpload.has_value())
    {
        dump.seedUploaded = true;
        dump.seedWords.assign(arguments.seedUpload->words.begin(),
                              arguments.seedUpload->words.end());
    }
    return dump;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
