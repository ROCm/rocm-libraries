// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose; see FlydslSdpaCdnaNative.cpp.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_backward_attributes_generated.h>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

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
#include "engines/kernel_ingestor_engine/SlottedDispatchSerialization.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdNativeShared.hpp"
#if defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdPitchCopy.hpp"
#endif
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaDropout.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaGfx1250LocalSchedule.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaShared.hpp"
#include "engines/kernel_ingestor_engine/packs/SdpaGraphMatch.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"
#include "engines/kernel_ingestor_engine/serialization/SerializableSourceKind.hpp"

/**
 * @file FlydslSdpaBwdSplitNative.cpp
 * @brief The slotted flyDSL SDPA backward engine (RFC 0021): graph match, one kernel match and
 *        one dispatch handler per slot, and the one function that registers them.
 *
 * The backward pass is three launches, one per slot, in this order: `prep` (Delta = sum of
 * O * dO and LSE', the statistics with -inf turned into +inf, both into the shared
 * workspace region), `dkdv` (dK and dV) and `dq` (dQ and, on a bias graph, dBias; a broadcast
 * dBias lands in the dq slot's scratch and is summed by the dBias reduce kernel, the
 * `dbias_reduce` launch of the `sources` of a row served by the `dq_reduce` dispatch: a
 * standalone object on gfx11-generic and for the 16-bit rows of gfx942 and gfx90a, a second kernel of the
 * row's own object on gfx950 and for their fp32 combined rows). The seed
 * and offset of a dropout graph reach the dkdv and dq kernels as pointers: 64-bit device
 * tensors are read in place, every other form is written into the shared region by the prep
 * slot.
 *
 * The graph contract is the shared backward matcher's (FlydslSdpaBwdCommon.hpp) with FLOAT
 * accepted, padded varlen included: the graph's `seq_len_q` and `seq_len_kv` tensors are the
 * kernels' per-batch lengths. The engine adds what only it knows: a workspace whose regions
 * cannot be proven to fit is declined (SP-WS). Which slot rows serve a graph is the kernel
 * match of each slot, over the fields the slot's KMD carries: the launch grid follows the
 * row's `grid`, a dq row serves a bias graph by the chunk-contract rule of its
 * `bias_stage_resolved` (see flydslSdpaBwdSplitKernelMatches), and a row serves a graph by its
 * `bias_f32` and `u2_role`. The graph match publishes the shared workspace as bound tokens
 * (`ws.*`); the handlers read them at prepare() and check them against the layout they
 * recompute.
 *
 * The dq slot's launches are the dQ kernel, the dBias reduce when the graph's dBias is
 * broadcast, and, when the graph has padding_mask and at least one dense gradient output, the
 * tail-zero launch (`tailzero`): it zeroes the rows of those outputs past `seq_len`, so a
 * padded dense gradient is zero beyond its lengths. A graph whose V heads differ from K's
 * (`u2_role` `dq` on the dq row, `dk` on the dkdv row) takes the `num_head_v` variants: the
 * dkdv row's `dkdv_u2` dispatch launches the dK-only object over the K heads and then the
 * dV-only object (`dvonly`) over the V heads, and the dq row's tail-zero launch is the V-head
 * object.
 *
 * A graph with sink and dSink takes the prep sink twin (a prep row of `sink` 1, dispatched by
 * `prep_sink`): the shared workspace gains an fp32 `sinkterm` region, zeroed by a memset ahead
 * of the twin, and a `dsink_reduce` launch after it sums the term into dSink. A graph with a
 * sink and no dSink is served by the plain prep rows: its sink is already in the caller's LSE.
 *
 * Launch arguments are a pure function of the plan prepare() resolves and the execute-time
 * buffers (launchArguments()), so one description of each kernel's argument list feeds the
 * launch, the signature the descriptor is checked against, and the tests' dumps.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

namespace bwd = flydsl_sdpa_bwd;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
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
using native::GRID_Z_LIMIT;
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
using Slot = FlydslSdpaBwdSplitSlot;

// The contract with the installed descriptor files, which restate these same strings.
constexpr std::string_view ENGINE_NAME = "hipkernel:flydsl_sdpa_bwd_split";
/// Prefixes the message of every BAD_PARAM this engine raises.
constexpr std::string_view ERROR_SCOPE = "flydsl_sdpa_bwd_split";
constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.flydsl_sdpa_bwd_split.graph_match";
constexpr std::string_view PREP_KERNEL_MATCHER_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.prep.kernel_match";
constexpr std::string_view DKDV_KERNEL_MATCHER_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.dkdv.kernel_match";
constexpr std::string_view DQ_KERNEL_MATCHER_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.dq.kernel_match";
constexpr std::string_view PREP_DISPATCH_SYMBOL = "hipkernel.flydsl_sdpa_bwd_split.prep.dispatch";
/// The prep slot's two-launch dispatch for a graph with dSink: every row is a sink twin and
/// carries the twin as `prep` and the dSink reduce kernel as `dsink_reduce`, in that launch
/// order. Only rows of `sink` 1 ride it, and no other prep dispatch serves such a row.
constexpr std::string_view PREP_SINK_DISPATCH_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.prep_sink.dispatch";
constexpr std::string_view DKDV_DISPATCH_SYMBOL = "hipkernel.flydsl_sdpa_bwd_split.dkdv.dispatch";
constexpr std::string_view DQ_DISPATCH_SYMBOL = "hipkernel.flydsl_sdpa_bwd_split.dq.dispatch";
/// The dq slot's multi-launch dispatches: every dq row carries its launches as `sources`, the
/// dQ kernel and the tail-zero kernel, and the rows of the `dq_reduce` dispatch (every row that
/// names a `reduce_symbol`) also the dBias reduce kernel as a launch of its own.
constexpr std::string_view DQ_REDUCE_DISPATCH_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.dq_reduce.dispatch";
/// The dkdv slot's two-launch dispatch for `Hk != Hv`: every row carries the dK-only object as
/// `dkdv` and the dV-only object as `dvonly`, in that launch order.
constexpr std::string_view DKDV_U2_DISPATCH_SYMBOL
    = "hipkernel.flydsl_sdpa_bwd_split.dkdv_u2.dispatch";
/// The dq slot's dispatch for `Hk != Hv`: every row carries the V-head dQ kernel as `dq` and the
/// V-head tail-zero kernel as `tailzero`.
constexpr std::string_view DQ_U2_DISPATCH_SYMBOL = "hipkernel.flydsl_sdpa_bwd_split.dq_u2.dispatch";

/// The launch names of a dkdv row's `sources` (`dkdv_u2` dispatch).
constexpr std::string_view DKDV_LAUNCH = "dkdv";
constexpr std::string_view DVONLY_LAUNCH = "dvonly";
/// The launch names of a dq row's `sources`.
constexpr std::string_view DQ_LAUNCH = FLYDSL_SDPA_BWD_DQ_LAUNCH;
/// The launch names of a prep sink row's `sources`.
constexpr std::string_view PREP_LAUNCH = FLYDSL_SDPA_BWD_PREP_LAUNCH;
constexpr std::string_view DSINK_REDUCE_LAUNCH = FLYDSL_SDPA_BWD_DSINK_REDUCE_LAUNCH;

// Kernel metadata fields beyond the shared ones, declared by each slot's KMD: they belong to the
// slot that names them.
/// The compiled dropout flag's form: with `rt`, dropout is a runtime branch on rt_flags.
constexpr std::string_view DFORM_FIELD = "dform";
/// `g1` (floor 0), `tail` (the rung below the tile), or the floor itself.
constexpr std::string_view FLOOR_FIELD = "floor";
/// prep: 1 is the sink twin, which also writes the per-row dSink term; only a graph with dSink
/// is served by it, any other by a row of 0.
constexpr std::string_view SINK_FIELD = "sink";
/// How the object's launch grid maps the problem onto x, y and z; see gridOf.
constexpr std::string_view GRID_FIELD = "grid";
/// dq and dkdv: 1 when the row's bias is FLOAT beside a 16-bit Q (fp32-Q rows carry 0).
constexpr std::string_view BIAS_F32_FIELD = "bias_f32";
/// dq: how the object reads the bias: `lds` (staged, 16-bit only), `direct` (loads directly and
/// a staged row exists for the graphs it serves), `direct_only` (loads directly and no staged
/// row serves those graphs), `na` for a row without a bias.
constexpr std::string_view BIAS_STAGE_RESOLVED_FIELD = "bias_stage_resolved";
constexpr std::string_view STAGE_LDS = "lds";
constexpr std::string_view STAGE_DIRECT = "direct";
constexpr std::string_view STAGE_DIRECT_ONLY = "direct_only";
constexpr std::string_view STAGE_NA = "na";
/// dq and dkdv: `none` for a row that serves `Hk == Hv`, `dk` (dkdv) and `dq` (dq) for the rows
/// that serve `Hk != Hv`.
constexpr std::string_view U2_ROLE_FIELD = "u2_role";
constexpr std::string_view U2_NONE = "none";
constexpr std::string_view U2_DK = "dk";
constexpr std::string_view U2_DQ = "dq";

/// The `grid` values, one launch order per spelling: x, y, z, with the batch always on z.
constexpr std::string_view GRID_PREP = FLYDSL_SDPA_BWD_GRID_PREP;
constexpr std::string_view GRID_DKDV_HEADS_FIRST = FLYDSL_SDPA_BWD_GRID_DKDV_HEADS_FIRST;
constexpr std::string_view GRID_DKDV_BLOCKS_FIRST = FLYDSL_SDPA_BWD_GRID_DKDV_BLOCKS_FIRST;
constexpr std::string_view GRID_DQ = FLYDSL_SDPA_BWD_GRID_DQ;
// A `dkdv_u2` row's `grid` is its dK-only object's; the dV-only object's grid is the same
// spelling over the V heads (`vheads_by_kvblocks_by_seqs`, `kvblocks_by_vheads_by_seqs`).

// What graph_match binds for kernel_match.
constexpr std::string_view CLASS_TOKEN = "flydsl_sdpa_bwd_split.class";
constexpr std::string_view DTYPE_TOKEN = "flydsl_sdpa_bwd_split.dtype";
constexpr std::string_view HEAD_DIM_QK_TOKEN = "flydsl_sdpa_bwd_split.head_dim_qk";
constexpr std::string_view HEAD_DIM_V_TOKEN = "flydsl_sdpa_bwd_split.head_dim_v";
constexpr std::string_view DROPOUT_TOKEN = "flydsl_sdpa_bwd_split.dropout";
constexpr std::string_view VARIABLE_WINDOW_TOKEN = "flydsl_sdpa_bwd_split.variable_window";
// Bit 2 is the donor's AOTriton Philox control.
constexpr int32_t RT_FLAG_VARIABLE_WINDOW = 8;
constexpr std::string_view DBIAS_TOKEN = "flydsl_sdpa_bwd_split.dbias";
/// 1 for a 16-bit bias graph outside the LDS staging contract (the kernel's bias chunk
/// contract): a dq row whose `bias_stage_resolved` is `lds` does not serve it, one that is
/// `direct` serves only it.
constexpr std::string_view BIAS_UNSTAGED_TOKEN = "flydsl_sdpa_bwd_split.bias_unstaged";
/// 1 when the bias is FLOAT beside a 16-bit Q: a row serves the graph iff its `bias_f32` is 1.
constexpr std::string_view BIAS_F32_TOKEN = "flydsl_sdpa_bwd_split.bias_f32";
/// 1 when V's heads differ from K's: a row serves the graph iff its `u2_role` is not `none`.
constexpr std::string_view V_HEADS_DIFFER_TOKEN = "flydsl_sdpa_bwd_split.v_heads_differ";
constexpr std::string_view GQA_PACK_TOKEN = "flydsl_sdpa_bwd_split.gqa_pack";
constexpr std::string_view BATCH_TOKEN = "flydsl_sdpa_bwd_split.batch";
constexpr std::string_view HEADS_TOKEN = "flydsl_sdpa_bwd_split.heads";
constexpr std::string_view KV_HEADS_TOKEN = "flydsl_sdpa_bwd_split.kv_heads";
constexpr std::string_view V_HEADS_TOKEN = "flydsl_sdpa_bwd_split.v_heads";
constexpr std::string_view SEQ_Q_TOKEN = "flydsl_sdpa_bwd_split.seq_q";
constexpr std::string_view SEQ_KV_TOKEN = "flydsl_sdpa_bwd_split.seq_kv";
/// The reduce launch's grid y extent; 0 when the graph's dBias is not broadcast.
constexpr std::string_view REDUCE_PLANES_TOKEN = "flydsl_sdpa_bwd_split.reduce_planes";
/// 1 when the graph has a dSink: a prep row serves it iff its `sink` is 1.
constexpr std::string_view SINK_TOKEN = "flydsl_sdpa_bwd_split.sink";

// The shared workspace region's tokens (RFC 0021 section 6.1): `ws.bytes` names its size in
// the UED's `shared_workspace`; the runtime checks `ws.scratch_offset` against it.
constexpr std::string_view WS_BYTES_TOKEN = "ws.bytes";
constexpr std::string_view WS_SCRATCH_OFFSET_TOKEN = "ws.scratch_offset";
constexpr std::string_view WS_DELTA_OFFSET_TOKEN = "ws.delta.offset";
constexpr std::string_view WS_LSE_OFFSET_TOKEN = "ws.lse.offset";
/// Published only when the seed and offset are written into the workspace.
constexpr std::string_view WS_SEED_OFFSET_TOKEN = "ws.seed.offset";
/// Published only when the graph has a dSink: the twin's per-row term, summed by dsink_reduce.
constexpr std::string_view WS_SINKTERM_OFFSET_TOKEN = "ws.sinkterm.offset";

/// The fp32 ladder: no 384, so the t512 tail floor is 256.
constexpr std::array<int64_t, 9> FP32_LADDER{32, 64, 96, 128, 160, 192, 224, 256, 512};

/// The largest query length a gfx11 head-dim-16 row of the small query tile serves: the dQ row with
/// `block_m` 16 (one 16-row wave) and the dK/dV row with `block_q` 16. Measured on gfx1101 at 16 CUs
/// with both gates open, the small rows run a backward graph in 0.16x the time of the policy-tile
/// rows up to Sq 16, 0.31x at 32, 0.52x at 64, 0.80x at 128 and 1.09x at 256. Above 128 the
/// policy-tile rows of the same head dim are the only candidates.
constexpr int64_t SMALL_SQ_MAX_DQ = 128;
constexpr int64_t SMALL_SQ_MAX_DKDV = 128;
/// The head-dim tile and the query-tile knob value that name a small-Sq row.
constexpr int64_t SMALL_SQ_TILE = 16;
constexpr int64_t SMALL_SQ_BLOCK = 16;

/// The prep kernel's threads per block (`BLOCK_THREADS` in `fmha_bwd_prep_gfx950.py`).
constexpr int64_t PREP_BLOCK_THREADS = 256;
constexpr int64_t PREP_MAX_LANES_PER_ROW = 16;
constexpr int64_t VECTOR_BYTES = 16;
/// The dsink_reduce kernel's threads per block (`_FIXED_BLOCK` in `_sdpa_bwd_cdna_build.py`);
/// its grid is one block per query head.
constexpr unsigned int DSINK_REDUCE_THREADS = 64;

constexpr std::string_view slotName(Slot slot)
{
    if(slot == Slot::PREP)
    {
        return "prep";
    }
    return slot == Slot::DKDV ? "dkdv" : "dq";
}

/// The kernel metadata spelling of a graph dtype, fp32 included.
std::optional<std::string> dtypeName(data_objects::DataType dataType)
{
    if(dataType == data_objects::DataType::FLOAT)
    {
        return std::string("fp32");
    }
    return flydsl_sdpa::kernelDataTypeName(dataType);
}

int64_t elementBytesOf(std::string_view dtype)
{
    return dtype == "fp32" ? 4 : 2;
}

/// The rung of @p dtype's ladder below @p tile, 0 below the first.
int64_t rungBelow(int64_t tile, std::string_view dtype)
{
    int64_t below = 0;
    const auto scan = [&](const auto& ladder) {
        for(const int64_t rung : ladder)
        {
            if(rung < tile)
            {
                below = rung;
            }
        }
    };
    if(dtype == "fp32")
    {
        scan(FP32_LADDER);
    }
    else
    {
        scan(LADDER);
    }
    return below;
}

// ---------------------------------------------------------------------------
// Workspace
// ---------------------------------------------------------------------------

native::WorkspaceRequest requestFor(const bwd::SdpaBwdProblem& problem)
{
    native::WorkspaceRequest request;
    request.rowStatistics = true;
    request.dbiasElementBytes = problem.biasElementBytes;
    request.sinkTerm = problem.dsinkUid != bwd::NO_UID;
    return request;
}

/// The reduce kernel's vector: the columns one thread owns, a 16-byte access of the dBias's
/// dtype.
int64_t reduceVectorOf(const bwd::SdpaBwdProblem& problem)
{
    return VECTOR_BYTES / static_cast<int64_t>(problem.biasElementBytes);
}

/// Why the regions of @p layout cannot be proven to fit, or empty when they can: every offset
/// and extent is an int64, each region starts at or after the end of the one before on a
/// 256-byte boundary, the shared regions end exactly at `sharedBytes` (`ws.bytes`), the
/// scratch offset is `sharedBytes` rounded up to 256, and the scratch region ends within the
/// total, all by checked arithmetic that does not trust the layout's own size_t sums.
std::string proveWorkspace(const native::WorkspaceLayout& layout)
{
    constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
    constexpr auto ALIGNMENT = static_cast<int64_t>(native::WORKSPACE_ALIGNMENT);
    const auto asInt = [](size_t value) {
        return value <= static_cast<size_t>(MAX) ? std::optional<int64_t>(value) : std::nullopt;
    };
    const auto add = [](int64_t lhs, int64_t rhs) {
        return rhs > MAX - lhs ? std::optional<int64_t>{} : std::optional<int64_t>(lhs + rhs);
    };

    struct Named
    {
        const char* name;
        native::Region region;
    };
    std::vector<Named> shared;
    if(layout.uploadsSeed)
    {
        shared.push_back({"seed", layout.seed});
    }
    shared.push_back({"delta", layout.delta});
    shared.push_back({"lse", layout.lse});
    if(layout.hasSinkterm)
    {
        shared.push_back({"sinkterm", layout.sinkterm});
    }

    int64_t cursor = 0;
    for(const auto& [name, region] : shared)
    {
        const auto offset = asInt(region.offset);
        const auto bytes = asInt(region.bytes);
        const auto end = offset && bytes ? add(*offset, *bytes) : std::nullopt;
        if(!end)
        {
            return std::string("the ") + name + " region overflows int64";
        }
        if(*offset < cursor || *offset % ALIGNMENT != 0)
        {
            return std::string("the ") + name + " region at " + std::to_string(*offset)
                   + " overlaps its predecessor or is not 256-byte aligned";
        }
        cursor = *end;
    }
    const auto sharedBytes = asInt(layout.sharedBytes);
    if(!sharedBytes || *sharedBytes != cursor)
    {
        return "ws.bytes is not the end of the last shared region (" + std::to_string(cursor) + ")";
    }
    const auto rounded = add(cursor, ALIGNMENT - 1);
    if(!rounded || *rounded / ALIGNMENT * ALIGNMENT != static_cast<int64_t>(layout.scratchOffset))
    {
        return "ws.scratch_offset is not ws.bytes rounded up to 256";
    }
    if(layout.reduces)
    {
        const auto offset = asInt(layout.dbias.offset);
        const auto bytes = asInt(layout.dbias.bytes);
        const auto end = offset && bytes ? add(*offset, *bytes) : std::nullopt;
        if(!end || *offset != static_cast<int64_t>(layout.scratchOffset)
           || static_cast<size_t>(*end) != layout.totalBytes)
        {
            return "the dBias scratch region overflows int64 or leaves the workspace";
        }
    }
    else if(layout.totalBytes != layout.sharedBytes)
    {
        return "the workspace has bytes past its shared regions and no scratch region";
    }
    return {};
}

/// The workspace the graph needs, proven, or the reason it cannot be.
native::WorkspaceLayout provenLayout(const bwd::SdpaBwdProblem& problem, std::string& why)
{
    native::WorkspaceLayout layout;
    try
    {
        layout = native::workspaceLayout(problem, requestFor(problem));
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& exception)
    {
        why = exception.getMessage();
        return {};
    }
    why = proveWorkspace(layout);
    return layout;
}

// ---------------------------------------------------------------------------
// Graph match
// ---------------------------------------------------------------------------

/// The head-dim bands the shipped f32-bias and `Hk != Hv` rows cover on @p arch, empty on an
/// architecture the engine knows no such rows for.
std::vector<bwd::HeadDimBand> parityBandsOf(std::string_view arch)
{
    // gfx12, gfx90a and gfx942 ship gfx11-style padded rows for these graphs.
    if(arch.rfind("gfx11", 0) == 0 || arch.rfind("gfx12", 0) == 0 || arch.rfind("gfx90a", 0) == 0
       || arch.rfind("gfx942", 0) == 0)
    {
        return {bwd::GFX11_PARITY_BANDS.begin(), bwd::GFX11_PARITY_BANDS.end()};
    }
    if(arch.rfind("gfx950", 0) == 0)
    {
        return {bwd::GFX950_PARITY_BANDS.begin(), bwd::GFX950_PARITY_BANDS.end()};
    }
    return {};
}

/// Logs, at INFO, that an f32-bias or `Hk != Hv` graph is admitted and whether its head dims
/// lie in the bands the shipped rows cover. A graph outside them is admitted here and then
/// declined by the ingestor for want of a serving row, as a 16-bit bias outside the staging
/// contract is on a device without a `direct` row.
void logParityCoverage(const MatchContext& context,
                       const bwd::SdpaBwdProblem& problem,
                       bool biasF32,
                       bool valueHeadsDiffer)
{
    const std::string_view arch = context.deviceProperties.gcnArchName;
    const auto bands = parityBandsOf(arch);
    const int64_t low = std::min(problem.headDimQk, problem.headDimV);
    const int64_t high = std::max(problem.headDimQk, problem.headDimV);
    const bool covered = std::any_of(bands.begin(), bands.end(), [&](const bwd::HeadDimBand& band) {
        return low > band.floor && high <= band.tile;
    });
    std::string bandText;
    for(const auto& band : bands)
    {
        bandText += (bandText.empty() ? "" : ", ") + std::string("(") + std::to_string(band.floor)
                    + ", " + std::to_string(band.tile) + "]";
    }
    HIPDNN_PLUGIN_LOG_INFO(ENGINE_NAME
                           << " admits a graph with "
                           << (biasF32 ? "an f32 bias beside a 16-bit query" : "")
                           << (biasF32 && valueHeadsDiffer ? " and " : "")
                           << (valueHeadsDiffer ? "V heads that differ from K's" : "")
                           << " at head dims Qk " << problem.headDimQk << ", V " << problem.headDimV
                           << "; the shipped rows for " << arch << " cover head dims in "
                           << (bandText.empty() ? std::string("no band") : bandText)
                           << ", so the graph is " << (covered ? "inside" : "outside")
                           << " them and is declined by the ingestor unless a row serves it");
}

bool perSequenceWindow(const bwd::SdpaBwdProblem& problem)
{
    return problem.paddingMask && problem.alignBottomRight
           && (problem.windowLeft != bwd::NO_WINDOW || problem.windowRight > 0);
}

bwd::MatchOptions splitMatchOptions(const MatchContext& context)
{
    const std::string_view arch = context.deviceProperties.gcnArchName;
    auto options = bwd::SPLIT_MATCH_OPTIONS;
    options.acceptPerSequenceBottomRightWindow = arch.substr(0, arch.find(':')) == "gfx1250";
    return options;
}

struct PitchRegion
{
    int32_t rows;
    size_t offset;
    int64_t native::Uids::*uid;
};

struct PitchRepack
{
    static constexpr size_t INPUTS = 5;
    int32_t widthWords;
    size_t sharedBytes;
    std::array<PitchRegion, 8> regions;
};

#if defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
// The fallback sees only fully packed BHSD/BSHD rows. Preserve each operand's
// physical order independently; length tensors and Stats use their original views.
std::optional<PitchRepack> oddPitchLayout(bwd::SdpaBwdProblem& problem)
{
    const auto b = problem.batch;
    const auto h = problem.numHeads;
    const auto k = problem.numKvHeads;
    const auto q = problem.seqLenQ;
    const auto s = problem.seqLenKv;
    const auto d = problem.headDimQk;
    const bool supportedWidth = problem.elementBytes == 2 ? d == 59 || d == 111 || d == 203
                                                          : problem.elementBytes == 4 && d == 203;
    if(!supportedWidth || problem.headDimV != d || b < 1 || b > 5 || h < 1 || h > 16 || k < 1
       || k > 16 || k != problem.numVHeads || q < 1 || q > 2048 || s < 1 || s > 2048
       || problem.ragged.any() || problem.biasUid != bwd::NO_UID || problem.dbiasUid != bwd::NO_UID
       || problem.dropoutP != 0.0F || problem.scaleSource != bwd::ScaleSource::VALUE)
    {
        return std::nullopt;
    }
    const auto layout = native::workspaceLayout(problem, requestFor(problem));
    if(layout.reduces || layout.uploadsSeed)
    {
        return std::nullopt;
    }
    struct Role
    {
        bwd::Strides& strides;
        int64_t native::Uids::*uid;
        int64_t heads;
        int64_t sequences;
    };
    using Uids = native::Uids;
    const std::array<Role, 8> roles{{
        {problem.q, &Uids::q, h, q},
        {problem.k, &Uids::k, k, s},
        {problem.v, &Uids::v, k, s},
        {problem.o, &Uids::o, h, q},
        {problem.dO, &Uids::dO, h, q},
        {problem.dQ, &Uids::dQ, h, q},
        {problem.dK, &Uids::dK, k, s},
        {problem.dV, &Uids::dV, k, s},
    }};
    const int64_t pitch = (d + 7) / 8 * 8;
    PitchRepack repack{
        static_cast<int32_t>(d * problem.elementBytes / 2), layout.scratchOffset, {}};
    std::array<bwd::Strides, roles.size()> packedStrides{};
    for(size_t i = 0; i < roles.size(); ++i)
    {
        const auto& [stride, uid, heads, seq] = roles[i];
        const bool bshd = (seq == 1 || stride.seq == heads * d) && (heads == 1 || stride.head == d);
        const bool bhsd = (seq == 1 || stride.seq == d) && (heads == 1 || stride.head == seq * d);
        if((b != 1 && stride.batch != heads * seq * d) || (!bshd && !bhsd))
        {
            return std::nullopt;
        }
        const auto rows = b * heads * seq;
        repack.regions[i] = {static_cast<int32_t>(rows), repack.sharedBytes, uid};
        repack.sharedBytes = native::alignedUp(
            repack.sharedBytes + static_cast<size_t>(rows * pitch * problem.elementBytes));
        packedStrides[i] = {b == 1 ? 0 : heads * seq * pitch,
                            heads == 1 ? 0 : (bshd ? pitch : seq * pitch),
                            bshd ? heads * pitch : pitch};
    }
    if(repack.sharedBytes > size_t{256} * 1024 * 1024)
    {
        return std::nullopt;
    }
    for(size_t i = 0; i < roles.size(); ++i)
    {
        roles[i].strides = packedStrides[i];
    }
    return repack;
}

void launchPitchCopy(const PitchRepack& repack,
                     const native::Uids& uids,
                     const hipdnnPluginDeviceBuffer_t* buffers,
                     uint32_t count,
                     void* workspace,
                     hipStream_t stream,
                     bool pack)
{
    const auto base = reinterpret_cast<uintptr_t>(workspace);
    BwdPitchCopyArgs args{};
    const auto first = pack ? size_t{0} : PitchRepack::INPUTS;
    for(size_t i = first; i < repack.regions.size(); ++i)
    {
        const auto& region = repack.regions[i];
        auto* external = static_cast<uint16_t*>(
            hipdnn_plugin_sdk::findDeviceBuffer(uids.*region.uid, buffers, count).ptr);
        const auto addr = reinterpret_cast<uintptr_t>(external);
        const auto bytes = static_cast<size_t>(region.rows) * static_cast<size_t>(repack.widthWords)
                           * sizeof(uint16_t);
        if(!external || addr % alignof(uint16_t) != 0
           || (addr < base ? base - addr < bytes : addr - base < repack.sharedBytes))
        {
            native::failBadParam(ERROR_SCOPE,
                                 "odd-pitch operand overlaps workspace or is unaligned");
        }
        // Pack verifies the gradient buffers too, before the first enqueue.
        if(!pack || i < PitchRepack::INPUTS)
        {
            auto* internal = static_cast<uint16_t*>(native::inWorkspace(workspace, region.offset));
            args.source[i - first] = pack ? external : internal;
            args.destination[i - first] = pack ? internal : external;
            args.rows[i - first] = region.rows;
        }
    }
    if(launchBwdPitchCopy(repack.widthWords, stream, args, pack) != hipSuccess)
    {
        native::failBadParam(ERROR_SCOPE, "odd-pitch copy failed to enqueue");
    }
}
#endif

constexpr std::string_view FP32_RUNTIME_TOKEN = "fp32_wmma.runtime";
constexpr std::string_view FP32_TIGHT_TOKEN = "fp32_wmma.tight";

bool matchesRuntimeFp32Wmma(const MatchContext& context, const bwd::SdpaBwdProblem& p)
{
    if(p.dtype != data_objects::DataType::FLOAT || p.headDimQk != p.headDimV || p.headDimQk > 256
       || p.numHeads > 128 || p.numVHeads != p.numKvHeads || p.seqLenQ < 128 || p.seqLenKv < 128
       || p.seqLenQ > 131072 || p.seqLenKv > 131072 || p.paddingMask || p.ragged.any()
       || p.dropoutP != 0.0F || p.biasUid != bwd::NO_UID || p.dbiasUid != bwd::NO_UID
       || p.scaleSource != bwd::ScaleSource::VALUE || context.deviceProperties.warpSize != 32
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    return !a.alibi_mask() && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && (p.masked ? a.right_bound().value_or(0) == 0
                        : a.right_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW);
}

std::variant<bwd::SdpaBwdProblem, bwd::Decline> matchSplitProblem(
    const MatchContext& context, std::optional<PitchRepack>& repack, bool* tightFp32 = nullptr)
{
    auto options = splitMatchOptions(context);
    auto matched = bwd::matchSdpaBackward(context, options);
    if(const auto* decline = std::get_if<bwd::Decline>(&matched);
       options.acceptPerSequenceBottomRightWindow && decline && decline->cause == "layout")
    {
        options.acceptUnalignedDataStrides = true;
        auto tight = bwd::matchSdpaBackward(context, options);
        if(auto* problem = std::get_if<bwd::SdpaBwdProblem>(&tight))
        {
#if defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
            if((repack = oddPitchLayout(*problem)))
            {
                return tight;
            }
#else
            static_cast<void>(repack);
#endif
            if(matchesRuntimeFp32Wmma(context, *problem))
            {
                if(tightFp32)
                {
                    *tightFp32 = true;
                }
                return tight;
            }
        }
    }
    return matched;
}

constexpr std::string_view DIRECT_WIDTH_TOKEN = "direct_width";
constexpr std::string_view DIRECT_GRAPH_SYMBOL = "hipkernel.flydsl_sdpa_bwd_direct.graph_match";
constexpr std::string_view DIRECT_DKDV_SYMBOL = "hipkernel.flydsl_sdpa_bwd_direct.dkdv.dispatch";
constexpr std::string_view DIRECT_DQ_SYMBOL = "hipkernel.flydsl_sdpa_bwd_direct.dq.dispatch";

int64_t directWidthOf(const KernelDefinition& kernel)
{
    switch(flydsl_sdpa::integerMetadata(kernel, "gfx1250_long_causal_bshd").value_or(0))
    {
    case 53:
        return 59;
    case 54:
        return 111;
    case 55:
        return 203;
    default:
        return 0;
    }
}

std::variant<bwd::SdpaBwdProblem, bwd::Decline> matchDirectProblem(const MatchContext& context)
{
    const bwd::Decline unsupported{};
    if(context.graph.nodeCount() != 1 || context.deviceProperties.warpSize != 32
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return unsupported;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return unsupported;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto* q = sdpa_graph::findTensor(context, a.q_tensor_uid());
    if(!q || !q->dims() || q->dims()->size() != 4 || q->dims()->Get(0) != 4
       || q->dims()->Get(2) != 2048
       || (q->dims()->Get(3) != 59 && q->dims()->Get(3) != 111 && q->dims()->Get(3) != 203))
    {
        return unsupported;
    }
    auto options = bwd::SPLIT_MATCH_OPTIONS;
    options.acceptUnalignedDataStrides = true;
    options.acceptDsink = false; // Direct dispatch has no prep slot.
    auto matched = bwd::matchSdpaBackward(context, options);
    const auto* p = std::get_if<bwd::SdpaBwdProblem>(&matched);
    if(!p)
    {
        return matched;
    }
    if(p->batch != 4 || p->seqLenQ != 2048 || p->numVHeads != p->numKvHeads
       || p->headDimV != p->headDimQk || p->paddingMask || p->ragged.any() || p->dropoutP != 0.0F
       || p->biasUid != bwd::NO_UID || p->dbiasUid != bwd::NO_UID
       || p->scaleSource != bwd::ScaleSource::VALUE)
    {
        return unsupported;
    }
    const bool causal = a.causal_mask() || a.right_bound().value_or(bwd::NO_WINDOW) == 0;
    const bool wide = p->headDimQk == 203 && p->dtype == data_objects::DataType::HALF && !causal
                      && p->numHeads == 16 && p->numKvHeads == 8 && p->seqLenKv == 579;
    const bool square
        = p->numHeads == 6 && p->numKvHeads == 6 && p->seqLenKv == p->seqLenQ
          && ((p->headDimQk == 59 && p->dtype == data_objects::DataType::HALF && !causal)
              || (p->headDimQk == 111 && p->dtype == data_objects::DataType::BFLOAT16 && causal));
    const auto right = causal ? 0 : bwd::NO_WINDOW;
    if((!wide && !square) || a.alibi_mask() || a.causal_mask_bottom_right()
       || a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(right) != right)
    {
        return unsupported;
    }

    const auto packed = [&](int64_t uid, int64_t heads, int64_t seq, bool stats = false) {
        const auto* t = sdpa_graph::findTensor(context, uid);
        const auto d = stats ? 1 : p->headDimQk;
        const bool headMajor = wide || stats;
        const std::array<int64_t, 4> dims{p->batch, heads, seq, d};
        const std::array<int64_t, 4> strides{
            heads * seq * d, headMajor ? seq * d : d, headMajor ? d : heads * d, 1};
        return t && t->dims() && t->strides()
               && t->data_type() == (stats ? data_objects::DataType::FLOAT : p->dtype)
               && std::equal(t->dims()->begin(), t->dims()->end(), dims.begin(), dims.end())
               && std::equal(
                   t->strides()->begin(), t->strides()->end(), strides.begin(), strides.end());
    };
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!packed(uid, p->numHeads, p->seqLenQ))
        {
            return unsupported;
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!packed(uid, p->numKvHeads, p->seqLenKv))
        {
            return unsupported;
        }
    }
    if(!packed(a.stats_tensor_uid(), p->numHeads, p->seqLenQ, true))
    {
        return unsupported;
    }
    return matched;
}

bool supportsVariableWindow(const KernelDefinition& kernel, Slot slot)
{
    if(slot == Slot::PREP)
    {
        return true;
    }
    const auto primary
        = kernel.sources.find(std::string(slot == Slot::DKDV ? DKDV_LAUNCH : DQ_LAUNCH));
    const auto& source = primary == kernel.sources.end() ? kernel.source : primary->second;
    if(source.kind != KernelSourceKind::KPACK)
    {
        return false;
    }
    const auto& symbol = source.symbol;
    if(slot == Slot::DKDV)
    {
        return symbol == "fmha_bwd_dkdv_gfx1250_kernel_0"
               || symbol == "fmha_bwd_dkdv_f32_gfx1250_kernel_0";
    }
    return symbol == "fmha_bwd_dq_gfx1250_kernel_0" || symbol == "fmha_bwd_dq_f32_gfx1250_kernel_0";
}

/**
 * @brief Graph-scoped applicability: the shared backward matcher's contract with every
 *        option the split engine takes (FLOAT, an f32 bias, V heads of their own), with the
 *        proven shared workspace (SP-WS) and what every kernel_match needs bound.
 *
 * Each decline of a graph with an SDPA-backward node logs its rule or cause at INFO; any
 * other graph declines silently.
 */
std::optional<BoundTokens> matchSplitGraph(const MatchContext& context, bool direct)
{
    if(!native::hasSdpaBackwardNode(context))
    {
        return std::nullopt;
    }
    std::optional<PitchRepack> repack;
    bool tightFp32 = false;
    const auto matched
        = direct ? matchDirectProblem(context) : matchSplitProblem(context, repack, &tightFp32);
    if(const auto* decline = std::get_if<bwd::Decline>(&matched))
    {
        if(!direct)
        {
            native::logDecline(ENGINE_NAME, decline->cause, decline->detail);
        }
        return std::nullopt;
    }
    const auto& problem = std::get<bwd::SdpaBwdProblem>(matched);

    const auto dtype = dtypeName(problem.dtype);
    if(!dtype.has_value())
    {
        native::logDecline(
            ENGINE_NAME, "data_type", "the matcher served a dtype this engine has no spelling for");
        return std::nullopt;
    }
    // The bias chunk contract: a 16-bit bias outside the LDS staging contract is served by a dq
    // row that loads the bias directly (`bias_stage_resolved` `direct` or `direct_only`) and
    // by no `lds` row; a bias inside it is served by an `lds` row, or a `direct_only` one.
    // An f32 bias and an fp32 query have no staged row. kernel_match applies the rule.
    const bool biasUnstaged = problem.biasUid != bwd::NO_UID && problem.biasElementBytes == 2
                              && !native::stagesBias(problem);
    if(biasUnstaged)
    {
        HIPDNN_PLUGIN_LOG_INFO(
            ENGINE_NAME
            << " [bias stage]: the 16-bit bias layout is outside the LDS staging contract "
               "(16-byte base, strides multiples of 16 bytes, last row padded to a whole 16-byte "
               "chunk); only dq rows whose bias_stage_resolved is 'direct' or 'direct_only' "
               "serve it, and the graph is declined unless the device has such a row");
    }
    const bool biasF32
        = problem.biasUid != bwd::NO_UID && problem.biasElementBytes != problem.elementBytes;
    const bool valueHeadsDiffer = problem.numVHeads != problem.numKvHeads;
    if(biasF32 || valueHeadsDiffer)
    {
        logParityCoverage(context, problem, biasF32, valueHeadsDiffer);
    }

    // SP-WS: every region of the shared workspace and the dBias scratch is sized by checked
    // arithmetic and proven to lie within the workspace the runtime will allocate.
    std::string why;
    const auto layout = direct ? native::WorkspaceLayout{} : provenLayout(problem, why);
    if(!why.empty())
    {
        native::logDecline(ENGINE_NAME, "SP-WS", why);
        return std::nullopt;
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
    if(direct)
    {
        bound[std::string(DIRECT_WIDTH_TOKEN)] = problem.headDimQk;
    }
    if(matchesRuntimeFp32Wmma(context, problem))
    {
        bound[std::string(FP32_RUNTIME_TOKEN)] = int64_t{1};
        if(tightFp32)
        {
            bound[std::string(FP32_TIGHT_TOKEN)] = int64_t{1};
        }
    }
    bound[std::string(DROPOUT_TOKEN)] = int64_t{problem.dropoutP > 0.0F ? 1 : 0};
    bound[std::string(VARIABLE_WINDOW_TOKEN)] = int64_t{perSequenceWindow(problem) ? 1 : 0};
    bound[std::string(DBIAS_TOKEN)] = int64_t{problem.dbiasUid != bwd::NO_UID ? 1 : 0};
    bound[std::string(BIAS_UNSTAGED_TOKEN)] = int64_t{biasUnstaged ? 1 : 0};
    bound[std::string(BIAS_F32_TOKEN)] = int64_t{biasF32 ? 1 : 0};
    bound[std::string(V_HEADS_DIFFER_TOKEN)] = int64_t{valueHeadsDiffer ? 1 : 0};
    // The matcher guarantees Hq % Hk == 0, so more query heads than key heads is a group; a
    // pack object also needs every packed span inside the 32-bit buffer descriptor, else the
    // graph is served by the non-pack objects, which rebase per head.
    bound[std::string(GQA_PACK_TOKEN)]
        = int64_t{native::packedSpansFit(problem, native::PACK_MAX_BLOCK_Q) ? 1 : 0};
    bound[std::string(BATCH_TOKEN)] = problem.batch;
    bound[std::string(HEADS_TOKEN)] = problem.numHeads;
    bound[std::string(KV_HEADS_TOKEN)] = problem.numKvHeads;
    bound[std::string(V_HEADS_TOKEN)] = problem.numVHeads;
    bound[std::string(SEQ_Q_TOKEN)] = problem.seqLenQ;
    bound[std::string(SEQ_KV_TOKEN)] = problem.seqLenKv;
    bound[std::string(REDUCE_PLANES_TOKEN)] = reducePlanes(problem);
    bound[std::string(SINK_TOKEN)] = int64_t{problem.dsinkUid != bwd::NO_UID ? 1 : 0};

    const auto sharedBytes = repack ? repack->sharedBytes : layout.sharedBytes;
    bound[std::string(WS_BYTES_TOKEN)] = static_cast<int64_t>(sharedBytes);
    bound[std::string(WS_SCRATCH_OFFSET_TOKEN)]
        = static_cast<int64_t>(repack ? sharedBytes : layout.scratchOffset);
    bound[std::string(WS_DELTA_OFFSET_TOKEN)] = static_cast<int64_t>(layout.delta.offset);
    bound[std::string(WS_LSE_OFFSET_TOKEN)] = static_cast<int64_t>(layout.lse.offset);
    if(layout.uploadsSeed)
    {
        bound[std::string(WS_SEED_OFFSET_TOKEN)] = static_cast<int64_t>(layout.seed.offset);
    }
    if(layout.hasSinkterm)
    {
        bound[std::string(WS_SINKTERM_OFFSET_TOKEN)] = static_cast<int64_t>(layout.sinkterm.offset);
    }
    return bound;
}

std::optional<BoundTokens> flydslSdpaBwdSplitGraphMatches(const MatchContext& context)
{
    return matchSplitGraph(context, false);
}

std::optional<BoundTokens> flydslSdpaBwdDirectGraphMatches(const MatchContext& context)
{
    return matchSplitGraph(context, true);
}

// ---------------------------------------------------------------------------
// Kernel records
// ---------------------------------------------------------------------------

/// What the engine reads of a slot object's KMD record; a field a slot does not carry keeps
/// its default.
struct Row
{
    std::string dtype;
    int64_t tile = 0;
    int64_t causal = 0;
    int64_t hasBias = 0;
    int64_t dropout = 0;
    bool runtimeDropout = false;
    int64_t padded = 0;
    int64_t floor = 0;
    int64_t sink = -1;
    int64_t gqaPack = -1;
    int64_t blockQ = -1;
    int64_t storeDb = -1;
    std::string reduceSymbol;
    int64_t blockThreads = 0;
    int64_t blockKv = 0;
    int64_t blockM = 0;
    std::string grid;
    /// dq and dkdv: the bias is FLOAT beside a 16-bit Q.
    int64_t biasF32 = 0;
    /// dq: `lds`, `direct`, `direct_only` or `na`.
    std::string biasStageResolved;
    /// dq and dkdv: `none`, `dk` (dkdv) or `dq` (dq).
    std::string u2Role;
};

/// Whether @p role is a `u2_role` spelling @p slot's rows carry.
bool u2RoleOf(Slot slot, const std::string& role)
{
    return role == U2_NONE || role == (slot == Slot::DKDV ? U2_DK : U2_DQ);
}

/// The floor of an object: `g1` is 0, `tail` the rung below the tile, anything else the
/// number, whether the descriptor spells it as a string or an integer.
std::optional<int64_t> floorOf(const KernelDefinition& kernel, int64_t tile, std::string_view dtype)
{
    if(const auto number = flydsl_sdpa::integerMetadata(kernel, FLOOR_FIELD))
    {
        return number;
    }
    const auto text = flydsl_sdpa::stringMetadata(kernel, FLOOR_FIELD);
    if(!text)
    {
        return std::nullopt;
    }
    if(*text == "g1")
    {
        return 0;
    }
    if(*text == "tail")
    {
        return rungBelow(tile, dtype);
    }
    int64_t value = 0;
    const auto* end = text->data() + text->size();
    const auto parsed = std::from_chars(text->data(), end, value);
    if(parsed.ec != std::errc{} || parsed.ptr != end)
    {
        return std::nullopt;
    }
    return value;
}

/// The record of @p kernel for @p slot, or nullopt for one that lacks a field the slot reads
/// or holds it as another type: a malformed record declines rather than throwing out of a
/// match.
std::optional<Row> readRow(const KernelDefinition& kernel, Slot slot)
{
    using flydsl_sdpa::integerMetadata;
    using flydsl_sdpa::stringMetadata;
    Row row;
    const auto dtype = stringMetadata(kernel, DTYPE_FIELD);
    const auto tile = integerMetadata(kernel, HEAD_DIM_FIELD);
    const auto padded = integerMetadata(kernel, PADDED_FIELD);
    if(!dtype || !tile || !padded)
    {
        return std::nullopt;
    }
    const auto grid = stringMetadata(kernel, GRID_FIELD);
    if(!grid)
    {
        return std::nullopt;
    }
    row.dtype = *dtype;
    row.tile = *tile;
    row.padded = *padded;
    row.grid = *grid;
    const auto floor = floorOf(kernel, row.tile, row.dtype);
    if(!floor)
    {
        return std::nullopt;
    }
    row.floor = *floor;

    if(slot == Slot::PREP)
    {
        // prep is class- and dropout-free: one object per dtype, tile and padded.
        const auto sink = integerMetadata(kernel, SINK_FIELD);
        if(!sink)
        {
            return std::nullopt;
        }
        row.sink = *sink;
        return row;
    }

    const auto causal = integerMetadata(kernel, CAUSAL_FIELD);
    const auto hasBias = integerMetadata(kernel, HAS_BIAS_FIELD);
    const auto dropout = integerMetadata(kernel, DROPOUT_FIELD);
    const auto dform = stringMetadata(kernel, DFORM_FIELD);
    const auto blockThreads = integerMetadata(kernel, BLOCK_THREADS_FIELD);
    if(!causal || !hasBias || !dropout || !dform || !blockThreads)
    {
        return std::nullopt;
    }
    const auto biasF32 = integerMetadata(kernel, BIAS_F32_FIELD);
    const auto u2Role = stringMetadata(kernel, U2_ROLE_FIELD);
    if(!biasF32 || (*biasF32 != 0 && *biasF32 != 1) || !u2Role || !u2RoleOf(slot, *u2Role))
    {
        return std::nullopt;
    }
    row.causal = *causal;
    row.hasBias = *hasBias;
    row.dropout = *dropout;
    row.runtimeDropout = *dform == "rt";
    row.blockThreads = *blockThreads;
    row.biasF32 = *biasF32;
    row.u2Role = *u2Role;

    if(slot == Slot::DKDV)
    {
        const auto gqaPack = integerMetadata(kernel, GQA_PACK_FIELD);
        const auto blockKv = integerMetadata(kernel, BLOCK_KV_FIELD);
        if(!gqaPack || !blockKv)
        {
            return std::nullopt;
        }
        row.gqaPack = *gqaPack;
        row.blockKv = *blockKv;
        row.blockQ = integerMetadata(kernel, BLOCK_Q_FIELD).value_or(-1);
        return row;
    }

    const auto storeDb = integerMetadata(kernel, STORE_DB_FIELD);
    const auto blockM = integerMetadata(kernel, BLOCK_M_FIELD);
    const auto biasStage = stringMetadata(kernel, BIAS_STAGE_RESOLVED_FIELD);
    if(!storeDb || !blockM || !biasStage
       || (*biasStage != STAGE_LDS && *biasStage != STAGE_DIRECT && *biasStage != STAGE_DIRECT_ONLY
           && *biasStage != STAGE_NA))
    {
        return std::nullopt;
    }
    row.storeDb = *storeDb;
    row.biasStageResolved = *biasStage;
    row.blockM = *blockM;
    // Read where the graph reduces; an object without a broadcast dBias never names one.
    row.reduceSymbol = stringMetadata(kernel, REDUCE_SYMBOL_FIELD).value_or(std::string());
    return row;
}

/// Whether @p row, a record of @p slot on @p arch, is a gfx11 small-Sq row (head-dim tile 16 with a
/// 16-row query tile) whose query-length bound @p seqLenQ exceeds.
bool declinedBySmallSqGate(const Row& row, Slot slot, std::string_view arch, int64_t seqLenQ)
{
    if(arch.rfind("gfx11", 0) != 0 || row.tile != SMALL_SQ_TILE)
    {
        return false;
    }
    if(slot == Slot::DKDV)
    {
        return row.blockQ == SMALL_SQ_BLOCK && seqLenQ > SMALL_SQ_MAX_DKDV;
    }
    return slot == Slot::DQ && row.blockM == SMALL_SQ_BLOCK && seqLenQ > SMALL_SQ_MAX_DQ;
}

/// Whether an object of @p row's tile serves a graph of head dims @p headDimQk and
/// @p headDimV: an exact object serves dims equal to its tile; a padded one serves dims above
/// its floor and at most the tile. prep reads only the V width (`hdim_vo`).
bool servesHeadDims(const Row& row, Slot slot, int64_t headDimQk, int64_t headDimV)
{
    const int64_t low = slot == Slot::PREP ? headDimV : std::min(headDimQk, headDimV);
    const int64_t high = slot == Slot::PREP ? headDimV : std::max(headDimQk, headDimV);
    if(row.padded == 0)
    {
        return low == row.tile && high == row.tile;
    }
    return low > row.floor && high <= row.tile;
}

// ---------------------------------------------------------------------------
// Graph facts and launch geometry
// ---------------------------------------------------------------------------

/// What kernel_match and prepare read of the bound tokens.
struct GraphFacts
{
    std::string dtype;
    int64_t graphClass = 0;
    int64_t headDimQk = 0;
    int64_t headDimV = 0;
    bool dropout = false;
    bool dbias = false;
    bool biasUnstaged = false;
    bool biasF32 = false;
    bool valueHeadsDiffer = false;
    bool gqaPack = false;
    int64_t batch = 0;
    int64_t numHeads = 0;
    int64_t numKvHeads = 0;
    int64_t numVHeads = 0;
    int64_t seqLenQ = 0;
    int64_t seqLenKv = 0;
    int64_t reducePlanes = 0;
    int64_t elementBytes = 0;
    bool sink = false;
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
    const auto biasUnstaged = tryGetBoundInt(bound, BIAS_UNSTAGED_TOKEN);
    const auto biasF32 = tryGetBoundInt(bound, BIAS_F32_TOKEN);
    const auto valueHeadsDiffer = tryGetBoundInt(bound, V_HEADS_DIFFER_TOKEN);
    const auto gqaPack = tryGetBoundInt(bound, GQA_PACK_TOKEN);
    const auto batch = tryGetBoundInt(bound, BATCH_TOKEN);
    const auto numHeads = tryGetBoundInt(bound, HEADS_TOKEN);
    const auto numKvHeads = tryGetBoundInt(bound, KV_HEADS_TOKEN);
    const auto numVHeads = tryGetBoundInt(bound, V_HEADS_TOKEN);
    const auto seqLenQ = tryGetBoundInt(bound, SEQ_Q_TOKEN);
    const auto seqLenKv = tryGetBoundInt(bound, SEQ_KV_TOKEN);
    const auto planes = tryGetBoundInt(bound, REDUCE_PLANES_TOKEN);
    const auto sink = tryGetBoundInt(bound, SINK_TOKEN);
    if(!graphClass || !headDimQk || !headDimV || !dropout || !dbias || !biasUnstaged || !biasF32
       || !valueHeadsDiffer || !gqaPack || !batch || !numHeads || !numKvHeads || !numVHeads
       || !seqLenQ || !seqLenKv || !planes || !sink)
    {
        return std::nullopt;
    }
    return GraphFacts{std::get<std::string>(dtype->second),
                      *graphClass,
                      *headDimQk,
                      *headDimV,
                      *dropout != 0,
                      *dbias != 0,
                      *biasUnstaged != 0,
                      *biasF32 != 0,
                      *valueHeadsDiffer != 0,
                      *gqaPack != 0,
                      *batch,
                      *numHeads,
                      *numKvHeads,
                      *numVHeads,
                      *seqLenQ,
                      *seqLenKv,
                      *planes,
                      elementBytesOf(std::get<std::string>(dtype->second)),
                      *sink != 0};
}

/// A launch grid.
struct Grid
{
    unsigned int x = 1;
    unsigned int y = 1;
    unsigned int z = 1;
};

/// The prep launch's rows per block: its 256 threads put `gcd(tile / VEC, 16)` lanes on a row,
/// VEC being the elements of a 16-byte access (`prep_threads_per_row`).
int64_t prepRowsPerBlock(int64_t tile, int64_t elementBytes)
{
    const int64_t vector = VECTOR_BYTES / elementBytes;
    const int64_t lanes = std::gcd(tile / vector, PREP_MAX_LANES_PER_ROW);
    return lanes > 0 ? PREP_BLOCK_THREADS / lanes : 0;
}

/// The threads per block of @p slot's launch, or 0 for a record without geometry.
int64_t blockThreadsOf(Slot slot, const Row& row)
{
    return slot == Slot::PREP ? PREP_BLOCK_THREADS : row.blockThreads;
}

/// The launch grid of @p slot, laid out as the row's `grid` field names (`_GRID_RULE` in
/// `_sdpa_bwd_cdna_build.py` and the gfx11 builders): x, y and z, the batch always last. prep
/// is (query row blocks, query heads, batch) and dq (query heads, query blocks, batch);
/// dkdv is (key heads, key blocks, batch) or (key blocks, key heads, batch). With
/// @p valueOnly, a dkdv row's dV-only launch (C6): the same spelling over the V heads, at the
/// block and key tile of the dK-only object. nullopt for a `grid` the slot does not know, past
/// the limits of an axis, or for a record without geometry.
std::optional<Grid>
    gridOf(Slot slot, const GraphFacts& facts, const Row& row, bool valueOnly = false)
{
    if(blockThreadsOf(slot, row) <= 0)
    {
        return std::nullopt;
    }
    const auto blocks = [](int64_t extent, int64_t tileRows) -> std::optional<int64_t> {
        if(tileRows <= 0)
        {
            return std::nullopt;
        }
        return (extent + tileRows - 1) / tileRows;
    };
    std::optional<int64_t> x;
    std::optional<int64_t> y;
    if(slot == Slot::PREP)
    {
        if(row.grid != GRID_PREP)
        {
            return std::nullopt;
        }
        x = blocks(facts.seqLenQ, prepRowsPerBlock(row.tile, facts.elementBytes));
        y = facts.numHeads;
    }
    else if(slot == Slot::DKDV)
    {
        const auto keyBlocks = blocks(facts.seqLenKv, row.blockKv);
        const int64_t heads = valueOnly ? facts.numVHeads : facts.numKvHeads;
        if(row.grid == GRID_DKDV_HEADS_FIRST)
        {
            x = heads;
            y = keyBlocks;
        }
        else if(row.grid == GRID_DKDV_BLOCKS_FIRST)
        {
            x = keyBlocks;
            y = heads;
        }
        else
        {
            return std::nullopt;
        }
    }
    else
    {
        if(row.grid != GRID_DQ)
        {
            return std::nullopt;
        }
        x = facts.numHeads;
        y = blocks(facts.seqLenQ, row.blockM);
    }
    // x may be as wide as int32 workgroups and 32 bits of work-items; y is limited to 65535 and
    // z (batch) to 65536.
    if(!x || !y || *x > INT32_LIMIT || !launchAxisFits(*x, blockThreadsOf(slot, row))
       || *y > GRID_YZ_LIMIT || facts.batch > GRID_Z_LIMIT)
    {
        return std::nullopt;
    }
    return Grid{static_cast<unsigned int>(*x),
                static_cast<unsigned int>(*y),
                static_cast<unsigned int>(facts.batch)};
}

bool matchesLocalSchedule(const MatchContext& context,
                          const MetadataValue& shape,
                          const GraphFacts& facts)
{
    namespace local = flydsl_sdpa_local_schedule;
    const bool causal = facts.graphClass == CLASS_CAUSAL;
    const bool legacy
        = local::matchesShape(shape, facts.seqLenQ, facts.seqLenKv, facts.headDimQk, causal);
    const bool fp16 = facts.seqLenQ == facts.seqLenKv
                      && (facts.headDimQk == 64 || facts.headDimQk == 128)
                      && local::matchesShape(shape,
                                             facts.seqLenQ,
                                             facts.seqLenKv,
                                             facts.headDimQk,
                                             causal,
                                             local::Profile::BWD_FP16_BSHD);
    const bool bf16Rect = facts.seqLenQ == 768 && facts.seqLenKv == 143 && facts.headDimQk == 64
                          && facts.graphClass == CLASS_PLAIN
                          && local::matchesShape(shape,
                                                 facts.seqLenQ,
                                                 facts.seqLenKv,
                                                 facts.headDimQk,
                                                 false,
                                                 local::Profile::BWD_BF16_RECT_BSHD);
    const bool fp32Short
        = facts.seqLenQ == 128 && facts.seqLenKv == 128
          && (facts.headDimQk == 192 || facts.headDimQk == 224 || facts.headDimQk == 256)
          && local::matchesShape(shape,
                                 facts.seqLenQ,
                                 facts.seqLenKv,
                                 facts.headDimQk,
                                 causal,
                                 local::Profile::BWD_FP32_SHORT_BSHD);
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.headDimQk != facts.headDimV || facts.dropout || facts.dbias
       || (facts.graphClass != CLASS_PLAIN && facts.graphClass != CLASS_CAUSAL)
       || (!legacy && !fp16 && !bf16Rect && !fp32Short) || context.graph.nodeCount() != 1)
    {
        return false;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return false;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    if(a.padding_mask() || a.scale_tensor_uid().has_value() || a.causal_mask_bottom_right()
       || a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(bwd::NO_WINDOW) > 0)
    {
        return false;
    }
    if(fp16 || bf16Rect || fp32Short)
    {
        // Keep the local schedule on the scale used in the qualification graph.
        const float measuredScale
            = fp32Short ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(facts.headDimQk)))
              : facts.headDimQk == 64 ? 0.125F
                                      : 0.08838834764831845F;
        if(a.attn_scale_value().value_or(1.0F) != measuredScale)
        {
            return false;
        }
    }
    const auto dtype = fp32Short ? data_objects::DataType::FLOAT
                       : fp16    ? data_objects::DataType::HALF
                                 : data_objects::DataType::BFLOAT16;
    const int64_t heads = fp32Short ? 4 : 16;
    const int64_t kvHeads = fp32Short ? 2 : 4;
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!local::matchesOperand(context, uid, heads, facts.seqLenQ, facts.headDimQk, dtype))
        {
            return false;
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!local::matchesOperand(context, uid, kvHeads, facts.seqLenKv, facts.headDimQk, dtype))
        {
            return false;
        }
    }
    return local::matchesOperand(
        context, a.stats_tensor_uid(), heads, facts.seqLenQ, 1, data_objects::DataType::FLOAT);
}

constexpr size_t C2_WORKSPACE_CEILING = 33 * 1024 * 1024;
constexpr int64_t SELECTIVE_PREFIX_POLICY = 9;
constexpr int32_t SELECTIVE_PREFIX_KEYS = 896;
constexpr int64_t SELECTIVE_UNMASKED_POLICY = 13;
constexpr int64_t ORDINARY_H32_PREFIX_POLICY = 14;
constexpr int64_t CAUSAL_RELAY_POLICY = 15;
constexpr int64_t FP16_TRANSPOSE_POLICY = 20;
constexpr int64_t D64_DQ_TDM_POLICY = 21;
constexpr int64_t D64_DKDV_TDM_SHORT_POLICY = 22;
constexpr int64_t D64_DKDV_TDM_LONG_POLICY = 23;
constexpr int64_t D128_DQ_TDM_POLICY = 24;
constexpr int64_t D128_NARROW_DKDV_POLICY = 25;
constexpr int64_t D256_DQ_WIDE_POLICY = 26;
constexpr int64_t D256_DKDV_Q16_POLICY = 27;
constexpr int64_t D128_CAUSAL_INTERVAL_POLICY = 28;
constexpr int64_t FP16_DKDV_LOW_VGPR_POLICY = 29;
constexpr int64_t FP16_D256_PAIRED_RELAY_POLICY = 30;
constexpr int64_t FP16_D64_RELAY_POLICY = 31;
constexpr int64_t BF16_D64_TDM_POLICY = 32;
constexpr int64_t BF16_D64_DQ_SYNC_POLICY = 33;
constexpr int64_t D32_PAIRED_TDM_POLICY = 34;
constexpr int64_t BF16_PLAIN_TRANSPOSE_POLICY = 35;
constexpr int64_t D256_PINNED_PRODUCER_POLICY = 36;
constexpr int64_t D128_HEAD_PACKED_POLICY = 37;
constexpr int64_t D128_HEAD_PACKED8_POLICY = 38;
constexpr int64_t D128_Q64_DKDV_POLICY = 39;
constexpr int64_t D64_MQA_PLAIN_C4_POLICY = 40;
constexpr int64_t D64_MQA_CAUSAL_C4_POLICY = 41;
constexpr int64_t D64_MQA_PLAIN_C8_POLICY = 42;
constexpr int64_t D64_MQA_CAUSAL_C8_POLICY = 43;
constexpr int64_t D64_MQA_PLAIN_C2_POLICY = 44;
constexpr int64_t D64_MQA_CAUSAL_C2_POLICY = 45;
constexpr int64_t D64_MQA_SHORT_DQ_POLICY = 46;
constexpr int64_t FP16_D256_MQA_C1_POLICY = 47;
constexpr int64_t FP16_D256_MQA_C4_POLICY = 48;
constexpr int64_t FP16_D256_MQA_C8_POLICY = 49;
constexpr int64_t FP16_D256_MQA_DQ_POLICY = 50;
constexpr int64_t BF16_D256_MQA_DKDV_POLICY = 51;
constexpr int64_t BF16_D256_MQA_DQ_POLICY = 52;
constexpr int64_t D128_TDM_RING_POLICY = 56;
constexpr int64_t D192_MIXED_DQ_POLICY = 57;
constexpr int64_t FP16_D128_RING_POLICY = 58;
constexpr int64_t FP16_D128_LOW_VGPR_RING_POLICY = 59;
constexpr int64_t LONG_PLAIN_D128_DQ_POLICY = 61;
constexpr int64_t LONG_PLAIN_D128_RING_POLICY = 62;

bool isFp16D256MqaSplitPolicy(int64_t policy)
{
    return policy == FP16_D256_MQA_C4_POLICY || policy == FP16_D256_MQA_C8_POLICY;
}

bool isD64MqaSplitPolicy(int64_t policy)
{
    return policy >= D64_MQA_PLAIN_C4_POLICY && policy <= D64_MQA_CAUSAL_C2_POLICY;
}

bool isD64MqaCausalPolicy(int64_t policy)
{
    return policy == D64_MQA_CAUSAL_C4_POLICY || policy == D64_MQA_CAUSAL_C8_POLICY
           || policy == D64_MQA_CAUSAL_C2_POLICY;
}

bool matchesD64MqaSplitGeometry(int64_t policy, int64_t batch, int64_t q, int64_t k)
{
    if(batch == 4)
    {
        return policy != D64_MQA_PLAIN_C8_POLICY && policy != D64_MQA_CAUSAL_C8_POLICY && q == 1023
               && k == 1024;
    }
    return batch == 1
           && (isD64MqaCausalPolicy(policy) ? (q == 1024 && k == 1023) : (q == 1023 && k == 1024));
}

bool isPrefixPolicy(int64_t policy)
{
    return policy == SELECTIVE_PREFIX_POLICY || policy == ORDINARY_H32_PREFIX_POLICY;
}

bool matchesSelectiveShape(const GraphFacts& facts)
{
    return facts.seqLenQ == 2048 && facts.numHeads == 28;
}

unsigned int gradientSplits(int64_t policy)
{
    switch(policy)
    {
    case SELECTIVE_PREFIX_POLICY:
    case ORDINARY_H32_PREFIX_POLICY:
    case 10:
        return 2;
    case 11:
        return 3;
    case 12:
        return 4;
    case 2:
        return 2;
    case D64_MQA_PLAIN_C2_POLICY:
    case D64_MQA_CAUSAL_C2_POLICY:
        return 2;
    case 6:
        return 3;
    case 7:
    case D64_MQA_PLAIN_C4_POLICY:
    case D64_MQA_CAUSAL_C4_POLICY:
    case FP16_D256_MQA_C4_POLICY:
        return 4;
    case D64_MQA_PLAIN_C8_POLICY:
    case D64_MQA_CAUSAL_C8_POLICY:
    case FP16_D256_MQA_C8_POLICY:
        return 8;
    default:
        return 0;
    }
}

size_t c2PartialBytes(int64_t length, unsigned int splits = 2)
{
    return static_cast<size_t>(length) * 4 * 128 * splits * 2 * sizeof(float);
}

size_t c2SharedBytes(int64_t length, int64_t heads)
{
    return 2 * native::alignedUp(static_cast<size_t>(length * heads) * sizeof(float));
}

bool matchesLongCausalBshd(const MatchContext& context, const GraphFacts& facts, bool c2 = false)
{
    namespace local = flydsl_sdpa_local_schedule;
    const auto sq = facts.seqLenQ;
    const auto heads = facts.numHeads;
    const auto kvHeads = facts.numKvHeads;
    // The regenerated product only held a repeatable stock win in the 32k
    // cohort. Keep shorter square workloads on their existing schedules.
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.dtype != "bf16" || facts.graphClass != CLASS_CAUSAL || facts.batch != 1
       || facts.headDimQk != 128 || facts.headDimV != 128 || facts.numVHeads != kvHeads
       || sq != facts.seqLenKv
       || (c2 ? (sq < 2048 || sq > 4096 || heads < 24 || heads > 40 || heads % 4 != 0
                 || kvHeads != 4
                 || c2SharedBytes(sq, heads) + c2PartialBytes(sq) > C2_WORKSPACE_CEILING)
              : ((heads != 32 && heads != 48 && heads != 64) || (kvHeads != 4 && kvHeads != 8)
                 || ((heads == 48 || heads == 64) && kvHeads != 4) || (sq != 32704 && sq != 32768)))
       || facts.dropout || facts.dbias || context.graph.nodeCount() != 1)
    {
        return false;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return false;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    if(a.padding_mask() || a.scale_tensor_uid().has_value() || a.causal_mask_bottom_right()
       || a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(0) != 0
       || a.attn_scale_value().value_or(1.0F) != 0.08838834764831845F)
    {
        return false;
    }
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!local::matchesOperand(context, uid, heads, sq, 128))
        {
            return false;
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!local::matchesOperand(context, uid, kvHeads, sq, 128))
        {
            return false;
        }
    }
    const auto* stats = flydsl_sdpa::findTensor(context, a.stats_tensor_uid());
    if(stats == nullptr || stats->ragged_offset_tensor_uid().has_value()
       || stats->data_type() != data_objects::DataType::FLOAT || stats->dims() == nullptr
       || stats->strides() == nullptr || stats->dims()->size() != 4
       || stats->strides()->size() != 4)
    {
        return false;
    }
    const auto& dims = *stats->dims();
    const auto& strides = *stats->strides();
    return dims.Get(0) == 1 && dims.Get(1) == heads && dims.Get(2) == sq && dims.Get(3) == 1
           && strides.Get(1) == sq && strides.Get(2) == 1;
}

bool matchesRelayBshd(const MatchContext& context, const GraphFacts& facts, bool causal)
{
    const auto batch = facts.batch;
    const auto qHeads = facts.numHeads;
    const auto kvHeads = facts.numKvHeads;
    const auto seq = facts.seqLenQ;
    constexpr std::array<int64_t, 5> H32_LENGTHS{6144, 13376, 17556, 30240, 37632};
    constexpr std::array<int64_t, 5> H40_LENGTHS{7800, 17160, 32760, 48360, 75600};
    const bool mha
        = batch == 1 && kvHeads == qHeads
          && ((qHeads == 9 && seq == 62208)
              || (qHeads == 32
                  && std::find(H32_LENGTHS.begin(), H32_LENGTHS.end(), seq) != H32_LENGTHS.end())
              || (qHeads == 40
                  && std::find(H40_LENGTHS.begin(), H40_LENGTHS.end(), seq) != H40_LENGTHS.end()));
    const bool gqa
        = qHeads == 64 && kvHeads == 8
          && ((batch == 2 && (seq == 16384 || seq == 32768)) || (batch == 16 && seq == 8192));
    const bool causalGqa = (batch == 2 && qHeads == 64 && kvHeads == 8
                            && (seq == 8192 || seq == 16384 || seq == 32768))
                           || (batch == 1
                               && ((qHeads == 64 && kvHeads == 4 && seq == 4096)
                                   || (qHeads == 128 && kvHeads == 8
                                       && (seq == 2048 || seq == 4096 || seq == 8192))));
    if(!(causal ? causalGqa : (mha || gqa)) || context.graph.nodeCount() != 1
       || facts.dtype != "bf16" || facts.graphClass != (causal ? CLASS_CAUSAL : CLASS_PLAIN)
       || facts.numVHeads != kvHeads || facts.seqLenKv != seq || facts.headDimQk != 128
       || facts.headDimV != 128 || facts.dropout || facts.dbias
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return false;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    if(a.padding_mask() || a.alibi_mask() || a.attn_mask_tensor_uid().has_value()
       || a.scale_tensor_uid().has_value() || a.causal_mask() != causal
       || a.causal_mask_bottom_right()
       || (causal && a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT)
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(causal ? 0 : bwd::NO_WINDOW) != (causal ? 0 : bwd::NO_WINDOW)
       || a.attn_scale_value().value_or(1.0F) != 0.08838834764831845F)
    {
        return false;
    }
    const auto packed = [&](int64_t uid, int64_t heads) {
        constexpr int64_t WIDTH = 128;
        const auto* tensor = flydsl_sdpa::findTensor(context, uid);
        if(tensor == nullptr || tensor->ragged_offset_tensor_uid().has_value()
           || tensor->data_type() != data_objects::DataType::BFLOAT16 || tensor->dims() == nullptr
           || tensor->strides() == nullptr || tensor->dims()->size() != 4
           || tensor->strides()->size() != 4)
        {
            return false;
        }
        const auto& dims = *tensor->dims();
        const auto& strides = *tensor->strides();
        return dims.Get(0) == batch && dims.Get(1) == heads && dims.Get(2) == seq
               && dims.Get(3) == WIDTH && (batch == 1 || strides.Get(0) == heads * seq * WIDTH)
               && strides.Get(1) == WIDTH && strides.Get(2) == heads * WIDTH && strides.Get(3) == 1;
    };
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!packed(uid, qHeads))
        {
            return false;
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!packed(uid, kvHeads))
        {
            return false;
        }
    }
    const auto* stats = flydsl_sdpa::findTensor(context, a.stats_tensor_uid());
    return stats != nullptr && !stats->ragged_offset_tensor_uid().has_value()
           && stats->data_type() == data_objects::DataType::FLOAT && stats->dims() != nullptr
           && stats->strides() != nullptr && stats->dims()->size() == 4
           && stats->strides()->size() == 4 && stats->dims()->Get(0) == batch
           && stats->dims()->Get(1) == qHeads && stats->dims()->Get(2) == seq
           && stats->dims()->Get(3) == 1 && stats->strides()->Get(1) == seq
           && stats->strides()->Get(2) == 1
           && (batch == 1 || stats->strides()->Get(0) == qHeads * seq);
}

bool matchesNativeMixedWidth(const MatchContext& context, const GraphFacts& facts, Slot slot)
{
    const auto heads = facts.numHeads;
    const auto seq = facts.seqLenQ;
    const bool causal = facts.graphClass == CLASS_CAUSAL;
    const bool newHoldout = causal ? heads == 64 && seq == 32768 : heads == 128 && seq == 16384;
    const bool measured
        = slot == Slot::DQ
              ? heads == (causal ? 128 : 64) && (seq == 16384 || seq == 32768)
              : ((heads == 64 && (seq == 8192 || seq == 16384 || (!causal && seq == 32768)))
                 || (heads == 128 && causal && (seq == 16384 || seq == 32768)));
    if(!(measured || newHoldout)
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.dtype != "bf16" || (!causal && facts.graphClass != CLASS_PLAIN) || facts.batch != 2
       || facts.numKvHeads != heads || facts.numVHeads != heads || facts.seqLenKv != seq
       || facts.headDimQk != 192 || facts.headDimV != 128 || facts.dropout || facts.dbias
       || context.graph.nodeCount() != 1)
    {
        return false;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return false;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    if(a.padding_mask() || a.scale_tensor_uid().has_value() || a.causal_mask_bottom_right()
       || a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(0) != 0
       || a.attn_scale_value().value_or(1.0F) != 0.07216878364870323F)
    {
        return false;
    }
    const auto matches = [&](int64_t uid, int64_t width, bool stats = false) {
        const auto* tensor = flydsl_sdpa::findTensor(context, uid);
        if(tensor == nullptr || tensor->ragged_offset_tensor_uid().has_value()
           || tensor->dims() == nullptr || tensor->strides() == nullptr
           || tensor->dims()->size() != 4 || tensor->strides()->size() != 4
           || tensor->data_type()
                  != (stats ? data_objects::DataType::FLOAT : data_objects::DataType::BFLOAT16))
        {
            return false;
        }
        const auto& dims = *tensor->dims();
        const auto& strides = *tensor->strides();
        return dims.Get(0) == 2 && dims.Get(1) == heads && dims.Get(2) == seq
               && dims.Get(3) == width && strides.Get(0) == seq * heads * width
               && strides.Get(1) == (stats ? seq : width)
               && strides.Get(2) == (stats ? 1 : heads * width) && (stats || strides.Get(3) == 1);
    };
    for(const auto uid : {a.q_tensor_uid(), a.k_tensor_uid(), a.dq_tensor_uid(), a.dk_tensor_uid()})
    {
        if(!matches(uid, 192))
        {
            return false;
        }
    }
    for(const auto uid : {a.o_tensor_uid(), a.do_tensor_uid(), a.v_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!matches(uid, 128))
        {
            return false;
        }
    }
    return matches(a.stats_tensor_uid(), 1, true);
}

enum class D256Schedule
{
    NarrowProducer,
    WideProducer,
    Dq,
    DqWide,
    Q16Producer,
    PinnedProducer,
};

bool matchesQualifiedD256(const MatchContext& context,
                          const GraphFacts& facts,
                          D256Schedule schedule)
{
    const auto heads = facts.numHeads;
    const auto sq = facts.seqLenQ;
    const auto sk = facts.seqLenKv;
    const bool wideMha = heads == 64 && facts.numKvHeads == 64 && sq == 32768;
    const bool gqa = facts.numKvHeads == 2;
    const bool isDq = schedule == D256Schedule::Dq;
    // These rectangles improve the split fallback only; they do not change hosted ranking.
    const bool bottomRight = (isDq || schedule == D256Schedule::WideProducer
                              || schedule == D256Schedule::PinnedProducer)
                             && gqa && heads == 32 && sq == 1024 && sk == 131072;
    const bool topLeftRectangle = isDq && gqa && heads == 24 && sq == 6144 && sk == 24576;
    const bool mqaMid = gqa && (heads == 16 || heads == 32) && (sq == 2048 || sq == 4096);
    const bool narrow
        = gqa
          && (mqaMid || (heads == 16 && (sq == 8192 || sq == 12288 || sq == 16384 || sq == 16385))
              || (heads == 24 && sq == 16384));
    const bool midMha
        = heads == 64 && facts.numKvHeads == 64 && (sq == 2048 || sq == 4096 || sq == 8192);
    const bool wideDq = midMha || mqaMid || (gqa && (heads == 16 || heads == 32) && sq == 16384)
                        || (gqa && heads == 16 && sq == 8192);
    const bool q16Producer = midMha || (gqa && heads == 32 && sq == 16384);
    bool square = sq == sk;
    switch(schedule)
    {
    case D256Schedule::NarrowProducer:
        square = square && narrow;
        break;
    case D256Schedule::WideProducer:
    case D256Schedule::Dq:
        square = square && (wideMha || (gqa && heads == 32 && (sq == 8192 || sq == 32768)));
        break;
    case D256Schedule::DqWide:
        square = square && wideDq;
        break;
    case D256Schedule::Q16Producer:
        square = square && q16Producer;
        break;
    case D256Schedule::PinnedProducer:
        // The alternate device compiler wins on these long tiles, but loses at S2048.
        square = square
                 && (wideMha
                     || (gqa
                         && ((heads == 16 && (sq == 8192 || sq == 16384))
                             || (heads == 32 && (sq == 8192 || sq == 32768)))));
        break;
    default:
        return false;
    }
    if(!(square || bottomRight || topLeftRectangle)
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.dtype != "bf16" || facts.graphClass != CLASS_CAUSAL || facts.batch != 1
       || facts.numVHeads != facts.numKvHeads || facts.headDimQk != 256 || facts.headDimV != 256
       || facts.dropout || facts.dbias || context.graph.nodeCount() != 1)
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto alignment = bottomRight ? data_objects::DiagonalAlignment::BOTTOM_RIGHT
                                       : data_objects::DiagonalAlignment::TOP_LEFT;
    if(a.padding_mask() || a.alibi_mask() || a.attn_mask_tensor_uid().has_value()
       || a.scale_tensor_uid().has_value() || !a.causal_mask() || a.causal_mask_bottom_right()
       || a.diagonal_alignment() != alignment
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(0) != 0 || a.attn_scale_value().value_or(1.0F) != 0.0625F)
    {
        return false;
    }
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!flydsl_sdpa_local_schedule::matchesOperand(context, uid, heads, sq, 256))
        {
            return false;
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!flydsl_sdpa_local_schedule::matchesOperand(context, uid, facts.numKvHeads, sk, 256))
        {
            return false;
        }
    }
    const auto* stats = flydsl_sdpa::findTensor(context, a.stats_tensor_uid());
    return stats != nullptr && !stats->ragged_offset_tensor_uid().has_value()
           && stats->data_type() == data_objects::DataType::FLOAT && stats->dims() != nullptr
           && stats->strides() != nullptr && stats->dims()->size() == 4
           && stats->strides()->size() == 4 && stats->dims()->Get(0) == 1
           && stats->dims()->Get(1) == heads && stats->dims()->Get(2) == sq
           && stats->dims()->Get(3) == 1 && stats->strides()->Get(1) == sq
           && stats->strides()->Get(2) == 1;
}

bool matchesFp16D256PairedRelay(const MatchContext& context, const GraphFacts& facts)
{
    constexpr int64_t width = 256;
    const auto h = facts.numHeads, hk = facts.numKvHeads;
    const auto sq = facts.seqLenQ, sk = facts.seqLenKv;
    const bool causal = facts.graphClass == CLASS_CAUSAL;
    // Keep the measured crossovers separate: the short BSHD rectangles have
    // different tails, while the packed BHSD square amortizes the relay across GQA.
    const bool bshd = h == 6 && hk == h
                      && (causal ? facts.batch == 5 && sq == 1024 && sk == 1023
                                 : facts.batch == 4 && sq == 1023 && sk == 1024);
    const bool bhsd = causal && facts.batch == 1 && h == 16 && hk == 8 && sq == 2048 && sk == sq;
    if(!(bshd || bhsd) || (!causal && facts.graphClass != CLASS_PLAIN) || facts.dtype != "f16"
       || facts.headDimQk != width || facts.headDimV != width || facts.numVHeads != hk
       || facts.dropout || facts.dbias || context.graph.nodeCount() != 1
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    if(a.padding_mask() || a.seq_len_q_tensor_uid().has_value()
       || a.seq_len_kv_tensor_uid().has_value() || a.alibi_mask()
       || a.attn_mask_tensor_uid().has_value() || a.scale_tensor_uid().has_value()
       || a.causal_mask() != causal || a.causal_mask_bottom_right()
       || a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(causal ? 0 : bwd::NO_WINDOW) != (causal ? 0 : bwd::NO_WINDOW)
       || a.attn_scale_value().value_or(1.0F) != (bhsd ? 0.125F : 0.0625F))
    {
        return false;
    }
    const auto packed = [&](int64_t uid, int64_t heads, int64_t seq, bool stats = false) {
        const auto* t = flydsl_sdpa::findTensor(context, uid);
        const int64_t d = stats ? 1 : width;
        return t != nullptr && !t->ragged_offset_tensor_uid().has_value()
               && t->data_type()
                      == (stats ? data_objects::DataType::FLOAT : data_objects::DataType::HALF)
               && t->dims() != nullptr && t->strides() != nullptr && t->dims()->size() == 4
               && t->strides()->size() == 4 && t->dims()->Get(0) == facts.batch
               && t->dims()->Get(1) == heads && t->dims()->Get(2) == seq && t->dims()->Get(3) == d
               && t->strides()->Get(0) == heads * seq * d
               && t->strides()->Get(1) == (stats || bhsd ? seq * d : d)
               && t->strides()->Get(2) == (stats || bhsd ? d : heads * d)
               && t->strides()->Get(3) == 1;
    };
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!packed(uid, h, sq))
        {
            return false;
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!packed(uid, hk, sk))
        {
            return false;
        }
    }
    return packed(a.stats_tensor_uid(), h, sq, true);
}

constexpr int64_t FP32_WMMA_D64_POLICY = 1100;
constexpr int64_t FP32_WMMA_D128_POLICY = 1101;
constexpr int64_t FP32_WMMA_D32_POLICY = 1102;
constexpr int64_t FP32_WMMA_D203_POLICY = 1103;
constexpr int64_t FP32_WMMA_RUNTIME_FIRST = 1110;
constexpr int64_t FP32_WMMA_RUNTIME_WIDE = 1113;
constexpr unsigned FP32_WMMA_CHANNEL_SLICES = 4;
constexpr unsigned FP32_WMMA_D203_CHANNELS = 4;
constexpr unsigned FP32_WMMA_D203_HEADS_PER_KV = 5;
constexpr unsigned FP32_WMMA_D203_MERGE_ROWS = 8;

bool matchesFp32Wmma(const MatchContext& context,
                     const GraphFacts& facts,
                     int64_t width,
                     bool tileAligned = false)
{
    const auto batch = facts.batch;
    const auto seq = facts.seqLenQ;
    const auto heads = facts.numHeads;
    const bool qualified
        = tileAligned ? seq >= 128 && seq % 32 == 0
                      : ((batch == 64 && seq == 512 && heads == (width == 128 ? 8 : 16))
                         || (width == 32 && batch == 256 && heads == 16 && seq == 256)
                         || (width == 64 && seq == 256
                             && ((batch == 64 && heads == 8) || (batch == 16 && heads == 16)))
                         || (width == 128 && batch == 64 && heads == 8 && seq == 64));
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.dtype != "fp32" || facts.graphClass != CLASS_PLAIN || facts.dropout || facts.dbias
       || !qualified || facts.numKvHeads != heads || facts.seqLenKv != seq
       || facts.headDimQk != width || facts.headDimV != width || context.graph.nodeCount() != 1)
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    if(a.padding_mask() || a.alibi_mask() || a.attn_mask_tensor_uid().has_value()
       || a.scale_tensor_uid().has_value() || a.causal_mask() || a.causal_mask_bottom_right()
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW)
    {
        return false;
    }
    const auto packed = [&](auto uid, int64_t d, bool stats) {
        const auto* t = flydsl_sdpa::findTensor(context, uid);
        return t != nullptr && !t->ragged_offset_tensor_uid().has_value()
               && t->data_type() == data_objects::DataType::FLOAT && t->dims() != nullptr
               && t->strides() != nullptr && t->dims()->size() == 4 && t->strides()->size() == 4
               && t->dims()->Get(0) == batch && t->dims()->Get(1) == heads
               && t->dims()->Get(2) == seq && t->dims()->Get(3) == d
               && t->strides()->Get(0) == heads * seq * d
               && t->strides()->Get(1) == (stats ? seq : d)
               && t->strides()->Get(2) == (stats ? 1 : heads * d) && t->strides()->Get(3) == 1;
    };
    for(const auto uid : {a.q_tensor_uid(),
                          a.k_tensor_uid(),
                          a.v_tensor_uid(),
                          a.o_tensor_uid(),
                          a.do_tensor_uid(),
                          a.dq_tensor_uid(),
                          a.dk_tensor_uid(),
                          a.dv_tensor_uid()})
    {
        if(!packed(uid, width, false))
        {
            return false;
        }
    }
    return packed(a.stats_tensor_uid(), 1, true);
}

bool matchesPackedBackward(const MatchContext& context,
                           const GraphFacts& facts,
                           const data_objects::SdpaBackwardAttributes& a,
                           data_objects::DataType dtype,
                           bool headMajor)
{
    const auto packed = [&](int64_t uid, int64_t heads, int64_t seq, bool stats) {
        const auto* t = flydsl_sdpa::findTensor(context, uid);
        if(!t || t->ragged_offset_tensor_uid().has_value()
           || t->data_type() != (stats ? data_objects::DataType::FLOAT : dtype) || !t->dims()
           || t->dims()->size() != 4 || !t->strides() || t->strides()->size() != 4)
        {
            return false;
        }
        const auto d = stats ? 1 : facts.headDimQk;
        const std::array<int64_t, 4> dims{facts.batch, heads, seq, d};
        const bool dense = stats || headMajor;
        const std::array<int64_t, 4> strides{
            heads * seq * d, dense ? seq * d : d, dense ? d : heads * d, 1};
        for(uint32_t i = 0; i < dims.size(); ++i)
        {
            if(t->dims()->Get(i) != dims[i] || (dims[i] > 1 && t->strides()->Get(i) != strides[i]))
            {
                return false;
            }
        }
        return true;
    };
    for(const auto uid : {a.q_tensor_uid(), a.o_tensor_uid(), a.do_tensor_uid(), a.dq_tensor_uid()})
    {
        if(!packed(uid, facts.numHeads, facts.seqLenQ, false))
        {
            return false;
        }
    }
    for(const auto uid : {a.k_tensor_uid(), a.v_tensor_uid(), a.dk_tensor_uid(), a.dv_tensor_uid()})
    {
        if(!packed(uid, facts.numKvHeads, facts.seqLenKv, false))
        {
            return false;
        }
    }
    return packed(a.stats_tensor_uid(), facts.numHeads, facts.seqLenQ, true);
}

bool matchesFp32D203Wmma(const MatchContext& context, const GraphFacts& facts)
{
    if(context.graph.nodeCount() != 1 || context.deviceProperties.warpSize != 32
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.graphClass != CLASS_PLAIN || facts.dtype != "fp32" || facts.dropout || facts.dbias
       || facts.batch != 1 || facts.numHeads != 10 || facts.numKvHeads != 2 || facts.numVHeads != 2
       || facts.seqLenQ != 143 || facts.seqLenKv != 579 || facts.headDimQk != 203
       || facts.headDimV != 203)
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    return !a.padding_mask() && !a.alibi_mask() && !a.attn_mask_tensor_uid().has_value()
           && !a.scale_tensor_uid().has_value() && !a.causal_mask() && !a.causal_mask_bottom_right()
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && matchesPackedBackward(context, facts, a, data_objects::DataType::FLOAT, true);
}

bool matchesPackedBshdBackward(const MatchContext& context,
                               const GraphFacts& facts,
                               const data_objects::SdpaBackwardAttributes& a,
                               data_objects::DataType dtype)
{
    return matchesPackedBackward(context, facts, a, dtype, false);
}

bool matchesExpandedD128Square(const MatchContext& context, const GraphFacts& facts, bool causal)
{
    const auto kvHeads = facts.numKvHeads;
    const auto seq = facts.seqLenQ;
    if(context.graph.nodeCount() != 1
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || (facts.dtype != "bf16" && (causal || facts.dtype != "f16"))
       || facts.graphClass != (causal ? CLASS_CAUSAL : CLASS_PLAIN) || facts.headDimQk != 128
       || facts.headDimV != 128 || facts.dropout || facts.dbias || facts.numVHeads != kvHeads
       || facts.numHeads < 2 || facts.numHeads > 64 || seq != facts.seqLenKv || seq < 8192
       || seq > (causal ? 32768 : 81920))
    {
        return false;
    }
    if(causal ? (facts.batch > 4 || kvHeads <= 0 || kvHeads > 8 || facts.numHeads <= kvHeads
                 || facts.numHeads / kvHeads > 16)
              : (facts.batch != 1 || facts.numHeads != kvHeads))
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && !a.causal_mask() && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(bwd::NO_WINDOW) == (causal ? 0 : bwd::NO_WINDOW)
           && a.attn_scale_value().value_or(1.0F) == 0.08838834764831843F
           && matchesPackedBshdBackward(context,
                                        facts,
                                        a,
                                        facts.dtype == "bf16" ? data_objects::DataType::BFLOAT16
                                                             : data_objects::DataType::HALF);
}

bool matchesExplicitCausalD256Gqa(const MatchContext& context, const GraphFacts& facts)
{
    const auto kvHeads = facts.numKvHeads;
    if(context.graph.nodeCount() != 1
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.dtype != "bf16" || facts.graphClass != CLASS_CAUSAL || facts.headDimQk != 256
       || facts.headDimV != 256 || facts.dropout || facts.dbias || facts.batch > 64
       || kvHeads < 2 || kvHeads > 8 || facts.numVHeads != kvHeads || facts.numHeads <= kvHeads
       || facts.numHeads > 64 || facts.numHeads / kvHeads > 16
       || facts.seqLenQ != facts.seqLenKv || facts.seqLenQ < 511 || facts.seqLenQ > 8192)
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && !a.causal_mask() && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(bwd::NO_WINDOW) == 0
           && a.attn_scale_value().value_or(1.0F) == 0.0625F
           && matchesPackedBshdBackward(context, facts, a, data_objects::DataType::BFLOAT16);
}

bool matchesBf16PlainTranspose(const MatchContext& context, const GraphFacts& facts)
{
    const auto width = facts.headDimQk;
    const auto q = facts.seqLenQ;
    const auto k = facts.seqLenKv;
    const auto h = facts.numHeads;
    const auto b = facts.batch;
    // The transpose crossovers are qualified only for these packed MHA geometries.
    const bool measured = (width == 64 && b == 8 && h == 32 && q == 8192 && k == 8192)
                          || (width == 128
                              && ((b == 16 && h == 16 && q == 512 && k == 4097)
                                  || (b == 5 && h == 6 && q == 1024 && k == 1023)));
    if(!measured || context.graph.nodeCount() != 1 || facts.dtype != "bf16"
       || facts.graphClass != CLASS_PLAIN || facts.headDimV != width || facts.dropout || facts.dbias
       || facts.numKvHeads != h || facts.numVHeads != h
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && !a.causal_mask() && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.attn_scale_value().value_or(1.0F) == (width == 64 ? 0.125F : 0.08838834764831843F)
           && matchesPackedBshdBackward(context, facts, a, data_objects::DataType::BFLOAT16);
}

bool isD128ShortVisiblePrefix(const GraphFacts& facts)
{
    return facts.batch == 1 && facts.numHeads == 32 && facts.numKvHeads == 8 && facts.seqLenQ == 256
           && facts.seqLenKv == 4096;
}

bool matchesD128CausalTranspose(const MatchContext& context,
                                const GraphFacts& facts,
                                Slot slot,
                                int64_t narrowGroup = 0)
{
    const auto b = facts.batch;
    const auto q = facts.seqLenQ;
    const auto k = facts.seqLenKv;
    const auto h = facts.numHeads;
    const auto hk = facts.numKvHeads;
    const bool trimmed = narrowGroup == 5 && slot == Slot::DKDV && isD128ShortVisiblePrefix(facts);
    if(context.graph.nodeCount() != 1 || facts.dtype != "bf16" || facts.graphClass != CLASS_CAUSAL
       || facts.headDimQk != 128 || facts.headDimV != 128 || facts.dropout || facts.dbias
       || hk != facts.numVHeads || (q < 512 && !trimmed) || (q & (q - 1)) != 0
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const bool shortGqa
        = b == 1 && q == k
          && (narrowGroup == 8 ? (h == 64 && hk == 8 && q == 512)
                               : q <= 1024 && ((h == 64 && hk == 4) || (h == 128 && hk == 8)));
    const bool q64Gqa = b == 1 && h == 40 && hk == 8 && q == 1024 && k == q;
    const bool mha = h == hk
                     && ((b == 1 && (h == 32 || h == 40) && q <= 8192)
                         || (h == 16 && ((b == 1 && q == 2048) || (b == 2 && q == 4096)))
                         || (b == 2 && h == 32 && q == 512));
    const bool gqa
        = b == 1
          && ((h == 28 && hk == 4 && q == 8192)
              || (h == 32 && ((hk == 8 && q >= 2048 && q <= 8192) || (hk == 4 && q == 8192)))
              || (h == 40 && hk == 8 && q >= (slot == Slot::DQ ? 1024 : 2048) && q <= 8192)
              || (h == 64 && hk == 8
                  && (q == 32768 || (slot == Slot::DQ ? (q == 512 || q == 4096) : q == 2048))));
    const bool square = q == k
                        && (mha || gqa || (slot == Slot::DQ && shortGqa)
                            || (b == 2 && h == 32 && hk == 4 && q == 8192)
                            || (slot == Slot::DQ
                                && ((b == 2 && h == 64 && hk == 8 && q == 2048)
                                    || (b == 3 && h == 32 && hk == 8 && q == 8192)
                                    || (b == 4 && h == 16 && hk == 2 && q == 4096))));
    const bool prefix
        = b == 1
          && ((q == 512 && k == 8192 && ((h == 28 && hk == 4) || ((h == 32 || h == 40) && hk == 8)))
              || (q == 2048
                  && ((h == 32 && hk == 8 && (k == 8192 || k == 32768))
                      || (h == 40 && hk == 8 && k == 32768)
                      || (h == 64 && (hk == 4 || hk == 8) && k == 16384))));
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto left = a.left_bound().value_or(bwd::NO_WINDOW);
    const bool finiteWindow
        = square && b == 1
          && ((h == 32 && hk == 8 && q >= 2048 && q <= 8192 && left == 4096)
              || (slot == Slot::DQ && h == 128 && hk == 8 && q == 512 && left == 128));
    // The larger square only qualified with the bounded left window.
    const bool longWindow = b == 1 && h == 32 && hk == 8 && q == 16384 && k == q && left == 4096;
    const bool measured = (narrowGroup == 0 && (square || prefix || longWindow))
                          || ((narrowGroup == 8 || narrowGroup == 16) && shortGqa)
                          || (narrowGroup == 5 && (q64Gqa || trimmed));
    if(!measured)
    {
        return false;
    }
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && (a.causal_mask() || (trimmed && a.right_bound().value_or(bwd::NO_WINDOW) == 0))
           && !a.causal_mask_bottom_right()
           && (a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT || prefix)
           && (left == bwd::NO_WINDOW || finiteWindow || longWindow)
           && a.right_bound().value_or(0) == 0
           && a.attn_scale_value().value_or(1.0F) == 0.08838834764831843F
           && matchesPackedBshdBackward(context, facts, a, data_objects::DataType::BFLOAT16);
}

bool matchesFp16Transpose(const MatchContext& context,
                          const GraphFacts& facts,
                          bool lowVgpr = false)
{
    const auto seq = facts.seqLenQ;
    const auto heads = facts.numHeads;
    const auto kvHeads = facts.numKvHeads;
    const bool causal = facts.graphClass == CLASS_CAUSAL;
    if(context.graph.nodeCount() != 1 || facts.dtype != "f16" || facts.headDimQk != 128
       || facts.headDimV != 128 || facts.dropout || facts.dbias || facts.numVHeads != kvHeads
       || kvHeads <= 0 || facts.seqLenKv != seq || seq < 512 || seq > 16384
       || (seq & (seq - 1)) != 0
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto group = heads / kvHeads;
    const bool causalRegion
        = facts.batch == 1 && heads >= 28 && heads <= 128 && heads % 4 == 0
          && (group == 1 || group == 4 || group == 5 || group == 7 || group == 8 || group == 16);
    const bool plainRegion
        = facts.batch == 4 && heads == 48 && kvHeads == heads && (seq == 1024 || seq == 4096);
    if(causal ? !causalRegion : (facts.graphClass != CLASS_PLAIN || !plainRegion))
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto right = causal ? 0 : bwd::NO_WINDOW;
    // The low-VGPR producer only wins in the longer causal regime. At S2048
    // the win is limited to MHA; shorter and windowed graphs keep the original.
    if(lowVgpr
       && (!causal || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
           || !((seq == 2048 && group == 1) || seq == 4096 || seq == 8192)))
    {
        return false;
    }
    const auto scale = a.attn_scale_value().value_or(1.0F);
    // The recovered plain Q1024 MHA route also has a measured BHSD layout.
    const bool headMajor = !causal && seq == 1024 && scale == 1.3F;
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && a.causal_mask() == causal && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.right_bound().value_or(right) == right
           && (causal || a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW)
           && (headMajor || scale == 0.08838834764831843F)
           && matchesPackedBackward(context, facts, a, data_objects::DataType::HALF, headMajor);
}

bool matchesRecoveredD128(const MatchContext& context,
                          const GraphFacts& facts,
                          bool causal,
                          Slot slot)
{
    const auto q = facts.seqLenQ;
    const auto k = facts.seqLenKv;
    const auto h = facts.numHeads;
    const auto hk = facts.numKvHeads;
    const bool smallGqa = (h == 28 && hk == 4) || (h == 32 && hk == 8);
    const bool wideGqa = h == 40 && hk == 8;
    const bool square = q == k
                        && ((smallGqa && (q == 512 || q == 1024)) || (wideGqa && q == 512)
                            || (h == 64 && ((hk == 8 && q == 1024) || (hk == 4 && q == 2048))));
    const bool prefix
        = (q == 512 && k == 8192 && (smallGqa || wideGqa))
          || (q == 2048
              && ((h == 32 && hk == 8 && k == 8192)
                  || (h == 64 && (hk == 4 || hk == 8) && k == 16384) || (wideGqa && k == 32768)));
    const auto batch = facts.batch;
    const bool tdm = slot == Slot::DQ;
    const bool bottomRight
        = tdm && causal && batch == 1 && h == 8 && hk == 1 && q == 1024 && k == 131072;
    const bool tdmSquare = tdm && causal && q == k && h == 64
                           && ((hk == 8 && ((batch == 1 && q == 2048) || (batch == 2 && q == 4096)))
                               || (batch == 1 && q == 8192 && (hk == 4 || hk == 8)));
    const bool tdmPrefix = tdm && causal
                           && ((batch == 1 && h == 64 && hk == 4 && q == 2048 && k == 16384)
                               || isD128ShortVisiblePrefix(facts));
    const bool plainSquare
        = q == k
          && ((batch == 2
               && ((h == 16 && hk == 2 && q == 2048) || (h == 32 && hk == 4 && q == 512)
                   || (h == 64 && hk == 8 && (q == 2048 || q == 4096 || q == 8192))))
              || (batch == 1 && h == 24 && hk == 24 && q == 4608));
    const bool plainRectangle = batch == 1 && h == 9 && hk == 9 && k == 62208
                                && (q == 985 || q == 1024 || q == 2048 || q == 4096 || q == 8192);
    const bool measured
        = causal ? (batch == 1 && (square || prefix)) || tdmSquare || tdmPrefix || bottomRight
                 : plainSquare || plainRectangle;
    if(!measured || context.graph.nodeCount() != 1 || facts.numVHeads != hk || facts.dtype != "bf16"
       || facts.graphClass != (causal ? CLASS_CAUSAL : CLASS_PLAIN) || facts.headDimQk != 128
       || facts.headDimV != 128 || facts.dropout || facts.dbias
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto right = causal ? 0 : bwd::NO_WINDOW;
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && (a.causal_mask() == causal
               || (tdmPrefix && isD128ShortVisiblePrefix(facts)
                   && a.right_bound().value_or(bwd::NO_WINDOW) == 0))
           && !a.causal_mask_bottom_right()
           && a.diagonal_alignment()
                  == (bottomRight ? data_objects::DiagonalAlignment::BOTTOM_RIGHT
                                  : data_objects::DiagonalAlignment::TOP_LEFT)
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(right) == right
           && a.attn_scale_value().value_or(1.0F) == 0.08838834764831843F
           && matchesPackedBshdBackward(context, facts, a, data_objects::DataType::BFLOAT16);
}

bool matchesD128CausalPacked(const MatchContext& context, const GraphFacts& facts)
{
    if(context.graph.nodeCount() != 1 || facts.dtype != "bf16" || facts.graphClass != CLASS_CAUSAL
       || facts.headDimQk != 128 || facts.headDimV != 128 || facts.dropout || facts.dbias
       || facts.numKvHeads != facts.numVHeads
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return false;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && a.causal_mask() && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(0) == 0
           && a.attn_scale_value().value_or(1.0F) == 0.08838834764831843F
           && matchesPackedBshdBackward(context, facts, a, data_objects::DataType::BFLOAT16);
}

bool matchesD128CausalIntervals(const MatchContext& context, const GraphFacts& facts)
{
    // Preserve the long and workspace-dependent producer selections.
    return facts.numHeads > facts.numKvHeads && facts.seqLenQ >= 512 && facts.seqLenQ <= 8192
           && facts.seqLenQ <= facts.seqLenKv && facts.seqLenKv <= 32768
           && matchesD128CausalPacked(context, facts)
           && !matchesLongCausalBshd(context, facts, true)
           && !matchesRecoveredD128(context, facts, true, Slot::DKDV);
}

bool matchesAdditionalD128CausalRing(const MatchContext& context, const GraphFacts& facts)
{
    const auto b = facts.batch;
    const auto h = facts.numHeads;
    const auto hk = facts.numKvHeads;
    const auto q = facts.seqLenQ;
    const auto k = facts.seqLenKv;
    const bool longGqa
        = b == 1 && q == 32768 && q == k && (h == 32 || h == 64) && (hk == 4 || hk == 8);
    const bool prefix = b == 1 && h == 32 && hk == 8 && q == 2048 && k == 32768;
    const bool mha = h == hk && q == k
                     && ((b == 1
                          && (((h == 32 || h == 40)
                               && (q == 512 || q == 1024 || q == 2048 || q == 4096 || q == 8192))
                              || (h == 16 && q == 2048)))
                         || (b == 2 && ((h == 16 && q == 4096) || (h == 32 && q == 512))));
    const bool wideGqa = (h == 64 && hk == 4) || (h == 128 && hk == 8);
    const bool shortGqa = b == 1 && q == k
                          && ((wideGqa && (q == 512 || q == 1024))
                              || (hk == 8 && ((h == 64 && q == 512) || (h == 40 && q == 1024))));
    return (longGqa || prefix || mha || shortGqa) && matchesD128CausalPacked(context, facts);
}

bool matchesD64Tdm(const MatchContext& context, const GraphFacts& facts, int64_t policy)
{
    const auto seq = facts.seqLenQ;
    const auto h = facts.numHeads;
    const auto hk = facts.numKvHeads;
    const bool causal = facts.graphClass == CLASS_CAUSAL;
    if(context.graph.nodeCount() != 1 || facts.dtype != "bf16" || facts.headDimQk != 64
       || facts.headDimV != 64 || facts.dropout || facts.dbias || facts.numVHeads != hk
       || seq != facts.seqLenKv
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto b = facts.batch;
    const bool shortShape
        = causal ? (b == 1 && h == 64 && hk == 8 && seq == 2048)
                       || (b == 2
                           && ((h == 32 && (hk == 4 || hk == h) && seq == 512)
                               || (h == 64 && hk == 8 && seq == 1024)))
                 : facts.graphClass == CLASS_PLAIN && b == 4 && h == 16 && hk == 2 && seq == 512;
    const bool longShape = causal
                           && ((b == 1 && h == 64 && hk == 8 && (seq == 4096 || seq == 8192))
                               || (b == 4 && h == 6 && hk == 6 && seq == 1024));
    const bool measured
        = policy == D64_DKDV_TDM_SHORT_POLICY ? shortShape
          : policy == D64_DKDV_TDM_LONG_POLICY
              ? longShape
              : shortShape || longShape || (causal && b == 8 && h == 16 && hk == 2 && seq == 8192);
    if(!measured)
    {
        return false;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto right = causal ? 0 : bwd::NO_WINDOW;
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && a.causal_mask() == causal && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(right) == right
           && a.attn_scale_value().value_or(1.0F) == 0.125F
           && matchesPackedBshdBackward(context, facts, a, data_objects::DataType::BFLOAT16);
}

bool matchesRecoveredD64(const MatchContext& context, const GraphFacts& facts, int64_t policy)
{
    const bool fp16 = policy == FP16_D64_RELAY_POLICY;
    const bool causal = facts.graphClass == CLASS_CAUSAL;
    const auto b = facts.batch;
    const auto h = facts.numHeads;
    const auto hk = facts.numKvHeads;
    const auto q = facts.seqLenQ;
    const auto k = facts.seqLenKv;
    if(context.graph.nodeCount() != 1 || facts.dtype != (fp16 ? "f16" : "bf16")
       || (!causal && facts.graphClass != CLASS_PLAIN) || facts.headDimQk != 64
       || facts.headDimV != 64 || facts.dropout || facts.dbias || facts.numVHeads != hk
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }

    const bool windowed = fp16 && causal && b == 1 && h == 64 && hk == 8 && q == 512 && k == q;
    const bool measured
        = fp16 ? (causal ? windowed || (b == 5 && h == 6 && hk == h && q == 1024 && k == q)
                         : b == 2 && h == 10 && hk == h && q == 1024 && (k == 77 || k == q))
               : b == 8 && h == 16 && hk == 2 && q == k && q == (causal ? 8192 : 2048);
    if(!measured || (causal && policy == BF16_D64_DQ_SYNC_POLICY))
    {
        return false;
    }

    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto right = causal ? 0 : bwd::NO_WINDOW;
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && a.causal_mask() == causal && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == (windowed ? 256 : bwd::NO_WINDOW)
           && a.right_bound().value_or(right) == right
           && a.attn_scale_value().value_or(1.0F) == 0.125F
           && matchesPackedBshdBackward(context,
                                        facts,
                                        a,
                                        fp16 ? data_objects::DataType::HALF
                                             : data_objects::DataType::BFLOAT16);
}

bool matchesD32PairedTdm(const MatchContext& context, const GraphFacts& facts)
{
    const bool bf16 = facts.dtype == "bf16";
    const bool causal = facts.graphClass == CLASS_CAUSAL;
    // The measured D32 rectangle uses MHA. Other masks, layouts and geometries
    // retain the generic producer.
    if(context.graph.nodeCount() != 1 || facts.headDimQk != 32 || facts.headDimV != 32
       || facts.batch != 4 || facts.numHeads != 6 || facts.numKvHeads != facts.numHeads
       || facts.numVHeads != facts.numHeads || facts.seqLenQ != 512 || facts.seqLenKv != 256
       || facts.dropout || facts.dbias
       || (bf16 ? facts.graphClass != CLASS_PLAIN : facts.dtype != "f16" || !causal)
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }

    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto right = causal ? 0 : bwd::NO_WINDOW;
    return !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.alibi_mask()
           && !a.attn_mask_tensor_uid().has_value() && !a.scale_tensor_uid().has_value()
           && a.causal_mask() == causal && !a.causal_mask_bottom_right()
           && a.diagonal_alignment() == data_objects::DiagonalAlignment::TOP_LEFT
           && a.left_bound().value_or(bwd::NO_WINDOW) == bwd::NO_WINDOW
           && a.right_bound().value_or(right) == right
           && a.attn_scale_value().value_or(1.0F) == 0.17677669529663687F
           && matchesPackedBshdBackward(context,
                                        facts,
                                        a,
                                        bf16 ? data_objects::DataType::BFLOAT16
                                             : data_objects::DataType::HALF);
}

bool matchesLengthMaskSchedule(Slot slot,
                               const MatchContext& context,
                               const GraphFacts& facts,
                               int64_t policy)
{
    if(slot == Slot::PREP || (policy == 6005 && slot != Slot::DKDV)
       || context.graph.nodeCount() != 1 || facts.dropout || facts.dbias
       || facts.numVHeads != facts.numKvHeads || facts.headDimQk != facts.headDimV
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    struct Region
    {
        int64_t batch, heads, kvHeads, sq, sk, width, producer;
        bool bf16, causal;
        bool dqOnly = false;
    };
    const bool d64Split = isD64MqaSplitPolicy(policy);
    if((d64Split && slot != Slot::DKDV) || (policy == D64_MQA_SHORT_DQ_POLICY && slot != Slot::DQ))
    {
        return false;
    }
    // Measured packed BSHD crossovers. Off-table shapes retain the generic split route.
    constexpr Region regions[] = {
        {4, 8, 1, 128, 217, 128, 5001, false, true},
        {4, 9, 9, 2048, 2048, 128, 5001, false, true},
        {4, 8, 1, 1024, 1023, 128, 5001, false, true},
        {1, 8, 1, 1024, 1024, 128, 5002, false, false},
        {4, 8, 1, 1024, 1024, 128, 5002, false, false},
        {4, 9, 9, 113, 211, 128, 5002, false, false},
        {4, 8, 8, 512, 256, 128, 5002, false, false},
        {4, 8, 1, 512, 256, 128, 5002, false, false},
        {4, 8, 1, 1023, 1024, 128, 5005, true, true},
        {1, 8, 1, 2048, 2048, 128, 5005, true, true},
        {4, 9, 9, 1024, 1023, 128, 5005, true, true},
        {4, 8, 8, 2048, 2048, 128, 5005, true, true},
        {4, 8, 1, 512, 256, 64, 5007, true, false},
        {4, 8, 1, 1023, 1024, 64, 5007, true, false},
        {1, 8, 1, 1024, 1024, 64, 5007, true, false},
        {1, 8, 1, 113, 203, 128, 5013, false, false},
        {4, 8, 8, 2048, 2048, 128, 5026, true, false},
        {4, 8, 1, 1023, 1024, 64, 5028, true, true},
        {1, 8, 1, 1023, 1024, 64, D64_MQA_SHORT_DQ_POLICY, true, false},
        {1, 8, 1, 256, 512, 64, D64_DKDV_TDM_LONG_POLICY, true, true},
        {1, 8, 1, 256, 512, 64, 5028, true, true, true},
        {1, 8, 8, 1024, 1023, 64, D64_DKDV_TDM_SHORT_POLICY, true, false},
        {1, 8, 8, 1024, 1023, 64, D64_DQ_TDM_POLICY, true, false},
        {1, 8, 1, 1023, 1024, 256, FP16_D256_MQA_C1_POLICY, false, true},
        {1, 8, 1, 1023, 1024, 256, FP16_D256_MQA_C4_POLICY, false, true},
        {1, 8, 1, 1023, 1024, 256, FP16_D256_MQA_C8_POLICY, false, true},
        {1, 8, 1, 1023, 1024, 256, FP16_D256_MQA_DQ_POLICY, false, true, true},
        {4, 8, 1, 128, 217, 256, BF16_D256_MQA_DKDV_POLICY, true, false},
        {4, 8, 1, 128, 217, 256, BF16_D256_MQA_DQ_POLICY, true, false, true},
        {4, 8, 8, 1024, 1024, 256, 6005, true, false},
    };
    const bool causal = facts.graphClass == CLASS_CAUSAL;
    const bool bf16 = facts.dtype == "bf16";
    if((!causal && facts.graphClass != CLASS_PLAIN) || (!bf16 && facts.dtype != "f16"))
    {
        return false;
    }
    const auto shapeMatches = [&](const Region& r) {
        const auto expected = slot == Slot::DQ && r.producer == 5013 ? 5002 : r.producer;
        return expected == policy && (!r.dqOnly || slot == Slot::DQ) && r.bf16 == bf16
               && r.causal == causal && r.batch == facts.batch && r.heads == facts.numHeads
               && r.kvHeads == facts.numKvHeads && r.sq == facts.seqLenQ && r.sk == facts.seqLenKv
               && r.width == facts.headDimQk;
    };
    const bool qualified
        = d64Split ? bf16 && facts.headDimQk == 64 && facts.numHeads == 8 && facts.numKvHeads == 1
                         && causal == isD64MqaCausalPolicy(policy)
                         && matchesD64MqaSplitGeometry(
                             policy, facts.batch, facts.seqLenQ, facts.seqLenKv)
                   : std::any_of(std::begin(regions), std::end(regions), shapeMatches);
    if(!qualified)
    {
        return false;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return false;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto width = facts.headDimQk;
    const float scale = width == 128 ? 0.08838834764831843F : (width == 64 ? 0.125F : 0.0625F);
    const auto right = causal ? 0 : bwd::NO_WINDOW;
    const bool hasCausalBound = a.causal_mask() || a.right_bound().value_or(bwd::NO_WINDOW) == 0;
    if(!a.padding_mask() || !a.seq_len_q_tensor_uid().has_value()
       || !a.seq_len_kv_tensor_uid().has_value() || a.alibi_mask()
       || a.attn_mask_tensor_uid().has_value() || a.scale_tensor_uid().has_value()
       || hasCausalBound != causal || a.causal_mask_bottom_right()
       || a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT
       || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
       || a.right_bound().value_or(right) != right || a.attn_scale_value().value_or(1.0F) != scale)
    {
        return false;
    }
    return matchesPackedBshdBackward(
        context, facts, a, bf16 ? data_objects::DataType::BFLOAT16 : data_objects::DataType::HALF);
}

bool matchesGeneralExact16Bit(const MatchContext& context,
                              const GraphFacts& facts,
                              std::string_view dtype,
                              int64_t tile,
                              bool causal)
{
    if(context.graph.nodeCount() != 1
       || hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || facts.dtype != dtype || facts.graphClass != (causal ? CLASS_CAUSAL : CLASS_PLAIN)
       || facts.headDimQk != tile || facts.headDimV != tile
       || facts.numVHeads != facts.numKvHeads || facts.dropout || facts.dbias)
    {
        return false;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::SdpaBackwardAttributes)
    {
        return false;
    }
    const auto& a = node.attributesAs<data_objects::SdpaBackwardAttributes>();
    if(a.padding_mask() || a.seq_len_q_tensor_uid().has_value()
       || a.seq_len_kv_tensor_uid().has_value() || a.alibi_mask()
       || a.attn_mask_tensor_uid().has_value() || a.scale_tensor_uid().has_value())
    {
        return false;
    }
    for(const auto uid : {a.q_tensor_uid(),
                          a.k_tensor_uid(),
                          a.v_tensor_uid(),
                          a.o_tensor_uid(),
                          a.do_tensor_uid(),
                          a.dq_tensor_uid(),
                          a.dk_tensor_uid(),
                          a.dv_tensor_uid(),
                          a.stats_tensor_uid()})
    {
        const auto* t = flydsl_sdpa::findTensor(context, uid);
        if(t == nullptr || t->ragged_offset_tensor_uid().has_value())
        {
            return false;
        }
    }
    return true;
}

bool isLowKvOccupancyD64(const GraphFacts& facts)
{
    const int64_t kvBlocks = (facts.seqLenKv + 63) / 64;
    const int64_t threshold = facts.numHeads >= 4 * facts.numKvHeads ? 256 : 128;
    if(facts.batch <= 0 || facts.numKvHeads <= 0 || kvBlocks <= 0)
    {
        return false;
    }
    return facts.batch < threshold && facts.numKvHeads < threshold && kvBlocks < threshold
           && facts.batch * facts.numKvHeads * kvBlocks < threshold;
}

// ---------------------------------------------------------------------------
// Kernel match
// ---------------------------------------------------------------------------

/// Whether a dq row of @p stage serves a graph whose 16-bit bias is outside the LDS staging
/// contract when @p unstaged: the chunk-contract rule. An `lds` row serves a bias inside the
/// contract; a `direct` row serves a bias outside it (a staged row serves every other graph
/// the row's geometry covers); a `direct_only` row, which no staged row backs, serves any bias.
/// `na` is a row without a bias. An `lds` row never serves an f32 bias (@p biasF32): staging is
/// 16-bit only, so an f32 bias and an fp32 query are served by `direct_only` rows.
bool servesBiasStage(const std::string& stage, bool unstaged, bool biasF32)
{
    if(stage == STAGE_LDS)
    {
        // A staged row holds a 16-bit bias; an f32 bias never binds to one.
        return !unstaged && !biasF32;
    }
    if(stage == STAGE_DIRECT)
    {
        return unstaged;
    }
    return stage == STAGE_DIRECT_ONLY;
}

/**
 * @brief Kernel-scoped applicability of one slot's object: dtype, head-dim tile, and what the
 *        slot's kernel is built for (class, dropout, packing, dB store, bias width and
 *        staging, V heads, the reduce kernel), against the graph, with a launch grid inside
 *        its limits.
 */
template <Slot SLOT>
bool flydslSdpaBwdSplitKernelMatches(const MatchContext& context,
                                     const BoundTokens& bound,
                                     const KernelDefinition& kernel)
{
    const auto facts = readFacts(bound);
    const auto row = readRow(kernel, SLOT);
    if(!facts || !row || row->dtype != facts->dtype)
    {
        return false;
    }
    const auto directWidth = tryGetBoundInt(bound, DIRECT_WIDTH_TOKEN).value_or(0);
    if(directWidth != directWidthOf(kernel))
    {
        return false;
    }
    if(facts->dtype == "fp32" && tryGetBoundInt(bound, FP32_TIGHT_TOKEN) == 1)
    {
        const auto policy = flydsl_sdpa::integerMetadata(kernel, "gfx1250_long_causal_bshd");
        const bool runtimeRow
            = policy && *policy >= FP32_WMMA_RUNTIME_FIRST && *policy <= FP32_WMMA_RUNTIME_WIDE;
        if(SLOT == Slot::PREP ? row->padded != 1 : !runtimeRow)
        {
            return false;
        }
    }
    static const std::string s_longCausalField = "gfx1250_long_causal_bshd";
    if(const auto it = kernel.metadata.find(s_longCausalField); it != kernel.metadata.end())
    {
        const auto* policy = std::get_if<int64_t>(&it->second);
        if(policy == nullptr)
        {
            return false;
        }
        switch(*policy)
        {
        case 0:
            break;
        case 1:
            if(SLOT == Slot::PREP
               || !(matchesLongCausalBshd(context, *facts)
                    || matchesD128CausalTranspose(context, *facts, SLOT)
                    || matchesExpandedD128Square(context, *facts, true)))
            {
                return false;
            }
            break;
        case 2:
        case 3:
            if(SLOT == Slot::PREP || (*policy == 2 && SLOT != Slot::DKDV)
               || !matchesLongCausalBshd(context, *facts, true))
            {
                return false;
            }
            break;
        case SELECTIVE_PREFIX_POLICY:
        case 10:
        case 11:
        case 12:
            if(SLOT != Slot::DKDV || !matchesSelectiveShape(*facts)
               || !matchesLongCausalBshd(context, *facts, true))
            {
                return false;
            }
            break;
        case ORDINARY_H32_PREFIX_POLICY:
            if(SLOT != Slot::DKDV || facts->seqLenQ != 2048 || facts->numHeads != 32
               || !matchesLongCausalBshd(context, *facts, true))
            {
                return false;
            }
            break;
        case SELECTIVE_UNMASKED_POLICY:
        case CAUSAL_RELAY_POLICY:
            if(SLOT == Slot::PREP || row->tile != 128 || row->padded != 0
               || !matchesRelayBshd(context, *facts, *policy == CAUSAL_RELAY_POLICY))
            {
                return false;
            }
            break;
        case 17:
        case 18:
        {
            const bool causal = *policy == 18;
            const bool longGqa = facts->batch == 2 && facts->numHeads == 64
                                 && facts->numKvHeads == 8 && facts->seqLenQ == 32768;
            const bool longMha = facts->batch == 1 && facts->numHeads == 40
                                 && facts->numKvHeads == 40
                                 && (facts->seqLenQ == 48360 || facts->seqLenQ == 75600);
            if(SLOT != Slot::DKDV || row->tile != 128 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 64 || blockThreadsOf(SLOT, *row) != 256
               || !(((longGqa || (!causal && longMha)) && matchesRelayBshd(context, *facts, causal))
                    || matchesRecoveredD128(context, *facts, causal, SLOT)))
            {
                return false;
            }
            break;
        }
        case D128_TDM_RING_POLICY:
        {
            const bool causal = row->causal != 0;
            const auto seq = facts->seqLenQ;
            const bool alignedGqa = facts->numHeads == 64 && facts->numKvHeads == 8
                                    && ((facts->batch == 2 && (seq == 16384 || seq == 32768))
                                        || (!causal && facts->batch == 16 && seq == 8192));
            // An unaligned Q tail disables the producer ring, not dQ's K/V interior.
            const bool plainTail = SLOT == Slot::DQ && !causal && facts->batch == 1
                                   && facts->numHeads == 40 && facts->numKvHeads == 40
                                   && (seq == 48360 || seq == 75600);
            const bool plainMha
                = !causal && facts->batch == 1 && facts->numHeads == facts->numKvHeads
                  && ((facts->numHeads == 32 && (seq == 6144 || seq == 13376 || seq == 37632))
                      || (facts->numHeads == 9 && seq == 62208));
            // The rectangle benefits from the dQ transport, not a producer switch.
            const bool plainPrefix
                = SLOT == Slot::DQ && !causal && (seq == 1024 || seq == 2048 || seq == 8192)
                  && facts->numHeads == 9 && matchesRecoveredD128(context, *facts, false, SLOT);
            // The shorter square GQA cohort uses the same packed, top-left contract
            // as the interval producer. Keep rectangular and split-KV routes separate.
            const bool intervalRing
                = causal && facts->batch <= 4 && facts->numHeads >= 16 && facts->numHeads <= 128
                  && facts->numKvHeads >= 2 && facts->numKvHeads <= 8
                  && facts->numHeads >= 4 * facts->numKvHeads
                  && facts->numHeads <= 16 * facts->numKvHeads && seq == facts->seqLenKv
                  && (seq == 2048 || seq == 4096 || seq == 8192)
                  && matchesD128CausalIntervals(context, *facts);
            // On the short recovered relay shapes, keep the incumbent dQ.
            const bool recoveredRing
                = SLOT == Slot::DKDV && causal && matchesRecoveredD128(context, *facts, true, SLOT);
            const bool generalCausal
                = causal && matchesGeneralExact16Bit(context, *facts, "bf16", 128, true)
                  && (SLOT == Slot::DKDV
                          ? !matchesLongCausalBshd(context, *facts, true)
                                && !matchesD128CausalIntervals(context, *facts)
                                && !isD128ShortVisiblePrefix(*facts)
                          : !matchesRecoveredD128(context, *facts, true, Slot::DQ));
            const bool generalPlain
                = !causal && matchesGeneralExact16Bit(context, *facts, "bf16", 128, false)
                  && !matchesRelayBshd(context, *facts, false)
                  && !matchesRecoveredD128(context, *facts, false, SLOT)
                  && !matchesBf16PlainTranspose(context, *facts);
            if(SLOT == Slot::PREP || row->tile != 128 || row->padded != 0
               || !(intervalRing || recoveredRing || plainPrefix || generalCausal || generalPlain
                    || (causal && matchesAdditionalD128CausalRing(context, *facts))
                    || ((alignedGqa || plainTail || plainMha)
                        && matchesRelayBshd(context, *facts, causal)))
               || (SLOT == Slot::DKDV
                       ? row->blockQ != 32 || row->blockKv != 64
                             || blockThreadsOf(SLOT, *row) != 256
                       : row->blockM != 64 || blockThreadsOf(SLOT, *row) != 128
                             || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32))
            {
                return false;
            }
            break;
        }
        case 6:
        case 7:
        {
            const auto length = facts->seqLenQ;
            const auto heads = facts->numHeads;
            // S3329/H32 did not exhibit the larger-split crossover.
            const bool qualified = (length == 2048 && heads == 32)
                                   || (length == 2113 && heads == 28)
                                   || (length == 2593 && heads == 36);
            if(SLOT != Slot::DKDV || !qualified || !matchesLongCausalBshd(context, *facts, true)
               || c2SharedBytes(length, heads) + c2PartialBytes(length, gradientSplits(*policy))
                      > C2_WORKSPACE_CEILING)
            {
                return false;
            }
            break;
        }
        case 4:
            if(SLOT != Slot::DQ || facts->numHeads == 48
               || !(facts->seqLenQ == 32768
                    || (facts->seqLenQ == 32704 && facts->numHeads == 32 && facts->numKvHeads == 8))
               || !matchesLongCausalBshd(context, *facts))
            {
                return false;
            }
            break;
        case 5:
            if(SLOT != Slot::DKDV || row->tile != 192 || row->padded != 1
               || flydsl_sdpa::integerMetadata(kernel, "head_dim_v").value_or(0) != 128
               || !matchesNativeMixedWidth(context, *facts, SLOT))
            {
                return false;
            }
            break;
        case D192_MIXED_DQ_POLICY:
        {
            if(SLOT != Slot::DQ || row->tile != 192 || row->padded != 1 || row->blockM != 64
               || blockThreadsOf(SLOT, *row) != 128
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32
               || flydsl_sdpa::integerMetadata(kernel, "head_dim_v") != 128
               || !matchesNativeMixedWidth(context, *facts, SLOT))
            {
                return false;
            }
            break;
        }
        case 8:
        case 19:
        case D256_PINNED_PRODUCER_POLICY:
        {
            const auto schedule
                = *policy == D256_PINNED_PRODUCER_POLICY
                      ? D256Schedule::PinnedProducer
                      : (*policy == 19 ? D256Schedule::WideProducer : D256Schedule::NarrowProducer);
            if(SLOT != Slot::DKDV || row->tile != 256 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 16 || blockThreadsOf(SLOT, *row) != 128
               || !(matchesQualifiedD256(context, *facts, schedule)
                    || (schedule == D256Schedule::NarrowProducer
                        && (matchesExplicitCausalD256Gqa(context, *facts)
                            || (matchesGeneralExact16Bit(context, *facts, "bf16", 256, row->causal != 0)
                                && !matchesQualifiedD256(
                                    context, *facts, D256Schedule::WideProducer)
                                && !matchesQualifiedD256(
                                    context, *facts, D256Schedule::Q16Producer))))))
            {
                return false;
            }
            break;
        }
        case 16:
            if(SLOT != Slot::DQ || row->tile != 256 || row->padded != 0 || row->blockM != 32
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 16
               || blockThreadsOf(SLOT, *row) != 128
               || !(matchesQualifiedD256(context, *facts, D256Schedule::Dq)
                    || (matchesGeneralExact16Bit(context, *facts, "bf16", 256, row->causal != 0)
                        && !matchesQualifiedD256(context, *facts, D256Schedule::DqWide))))
            {
                return false;
            }
            break;
        case D256_DQ_WIDE_POLICY:
            if(SLOT != Slot::DQ || row->tile != 256 || row->padded != 0 || row->blockM != 64
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 16
               || blockThreadsOf(SLOT, *row) != 512
               || !matchesQualifiedD256(context, *facts, D256Schedule::DqWide))
            {
                return false;
            }
            break;
        case D256_DKDV_Q16_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 256 || row->padded != 0 || row->blockQ != 16
               || row->blockKv != 64 || blockThreadsOf(SLOT, *row) != 512
               || !matchesQualifiedD256(context, *facts, D256Schedule::Q16Producer))
            {
                return false;
            }
            break;
        case FP16_D256_PAIRED_RELAY_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 256 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 16 || blockThreadsOf(SLOT, *row) != 128
               || !(matchesFp16D256PairedRelay(context, *facts)
                    || matchesGeneralExact16Bit(context, *facts, "f16", 256, row->causal != 0)))
            {
                return false;
            }
            break;
        case 1000:
        case 1001:
        case 1002:
        case 1010:
        case 1011:
        case 1012:
        {
            const int64_t variant = *policy % 10;
            const int64_t width = variant == 0 ? 64 : (variant == 1 ? 128 : 32);
            const bool runtimeSeq = *policy >= 1010;
            if(runtimeSeq != (facts->seqLenQ != 512) || SLOT == Slot::PREP || row->tile != width
               || row->padded != 0 || blockThreadsOf(SLOT, *row) != 64
               || (SLOT == Slot::DKDV ? row->blockQ != 32 || row->blockKv != 32
                                      : row->blockM != 32
                                            || flydsl_sdpa::integerMetadata(kernel, "block_n")
                                                   != (width == 128 ? 16 : 32))
               || !matchesFp32Wmma(context, *facts, width))
            {
                return false;
            }
            break;
        }
        case FP32_WMMA_D32_POLICY:
        case FP32_WMMA_D64_POLICY:
        case FP32_WMMA_D128_POLICY:
        case FP32_WMMA_D203_POLICY:
        {
            const bool wide = *policy == FP32_WMMA_D203_POLICY;
            const int64_t width = wide                              ? 256
                                  : *policy == FP32_WMMA_D32_POLICY ? 32
                                  : *policy == FP32_WMMA_D64_POLICY ? 64
                                                                    : 128;
            const auto threads = SLOT == Slot::DQ && width == 64 ? 32 : 64;
            if(SLOT == Slot::PREP || row->tile != width || row->padded != static_cast<int>(wide)
               || blockThreadsOf(SLOT, *row) != threads
               || (SLOT == Slot::DKDV ? row->blockQ != 32 || row->blockKv != 32
                                      : row->blockM != threads / 2
                                            || flydsl_sdpa::integerMetadata(kernel, "block_n")
                                                   != (width == 32 ? 32 : 16)))
            {
                return false;
            }
            if(wide ? !matchesFp32D203Wmma(context, *facts)
                    : (width == 128 && (SLOT != Slot::DKDV || facts->seqLenQ != 512))
                          || !matchesFp32Wmma(context, *facts, width, width != 128))
            {
                return false;
            }
            break;
        }
        case FP32_WMMA_RUNTIME_FIRST:
        case FP32_WMMA_RUNTIME_FIRST + 1:
        case FP32_WMMA_RUNTIME_FIRST + 2:
        case FP32_WMMA_RUNTIME_WIDE:
        {
            const int64_t width = int64_t{32} << (*policy - FP32_WMMA_RUNTIME_FIRST);
            const int64_t floor = width == 32 ? 0 : width / 2;
            const auto threads = SLOT == Slot::DQ && width == 64 ? 32 : 64;
            if(SLOT == Slot::PREP || tryGetBoundInt(bound, FP32_RUNTIME_TOKEN) != 1
               || row->padded != 1 || row->tile != width || facts->headDimQk <= floor
               || (SLOT == Slot::DQ && width == 128 && matchesFp32Wmma(context, *facts, width))
               || blockThreadsOf(SLOT, *row) != threads
               || (SLOT == Slot::DKDV ? row->blockQ != 32 || row->blockKv != 32
                                      : row->blockM != threads / 2
                                            || flydsl_sdpa::integerMetadata(kernel, "block_n")
                                                   != (width == 32 ? 32 : 16)))
            {
                return false;
            }
            break;
        }
        case FP16_TRANSPOSE_POLICY:
            if(SLOT == Slot::PREP || row->tile != 128 || row->padded != 0
               || blockThreadsOf(SLOT, *row) != 256
               || !(matchesFp16Transpose(context, *facts)
                    || (SLOT == Slot::DKDV && row->causal == 0
                        && matchesExpandedD128Square(context, *facts, false))
                    || matchesGeneralExact16Bit(context, *facts, "f16", 128, row->causal != 0))
               || (SLOT == Slot::DKDV
                       ? row->blockQ != 32 || row->blockKv != 64
                       : row->blockM != 64
                             || flydsl_sdpa::integerMetadata(kernel, "block_n").value_or(0) != 32))
            {
                return false;
            }
            break;
        case FP16_DKDV_LOW_VGPR_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 128 || row->padded != 0 || row->causal != 1
               || row->blockQ != 32 || row->blockKv != 64 || blockThreadsOf(SLOT, *row) != 256
               || !matchesFp16Transpose(context, *facts, true))
            {
                return false;
            }
            break;
        case FP16_D128_RING_POLICY:
        case FP16_D128_LOW_VGPR_RING_POLICY:
        {
            const bool lowVgpr = *policy == FP16_D128_LOW_VGPR_RING_POLICY;
            const bool measuredRing
                = facts->numHeads > facts->numKvHeads
                  && matchesFp16Transpose(context, *facts, lowVgpr)
                  && (lowVgpr || !matchesFp16Transpose(context, *facts, true));
            const bool generalRing
                = !lowVgpr && matchesGeneralExact16Bit(context, *facts, "f16", 128, true)
                  && !matchesFp16Transpose(context, *facts, false);
            if(SLOT != Slot::DKDV || row->tile != 128 || row->padded != 0 || row->causal != 1
               || facts->graphClass != CLASS_CAUSAL || row->blockQ != 32 || row->blockKv != 64
               || blockThreadsOf(SLOT, *row) != 256 || !(measuredRing || generalRing))
            {
                return false;
            }
            break;
        }
        case D64_DQ_TDM_POLICY:
            if(SLOT != Slot::DQ || row->tile != 64 || row->padded != 0
               || blockThreadsOf(SLOT, *row) != 128 || row->blockM != 64
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32
               || !(matchesD64Tdm(context, *facts, *policy)
                    || matchesLengthMaskSchedule(SLOT, context, *facts, *policy)
                    || matchesGeneralExact16Bit(context, *facts, "bf16", 64, row->causal != 0)))
            {
                return false;
            }
            break;
        case D64_DKDV_TDM_SHORT_POLICY:
        case D64_DKDV_TDM_LONG_POLICY:
        {
            const bool shortTile = *policy == D64_DKDV_TDM_SHORT_POLICY;
            if(SLOT != Slot::DKDV || row->tile != 64 || row->padded != 0
               || blockThreadsOf(SLOT, *row) != (shortTile ? 64 : 128)
               || row->blockQ != (shortTile ? 64 : 32) || row->blockKv != (shortTile ? 32 : 64)
               || !(matchesD64Tdm(context, *facts, *policy)
                    || matchesLengthMaskSchedule(SLOT, context, *facts, *policy)
                    || (shortTile
                        && matchesGeneralExact16Bit(context, *facts, "bf16", 64, row->causal != 0)
                        && !matchesD64Tdm(context, *facts, D64_DKDV_TDM_LONG_POLICY))))
            {
                return false;
            }
            break;
        }
        case FP16_D64_RELAY_POLICY:
        case BF16_D64_TDM_POLICY:
        case BF16_D64_DQ_SYNC_POLICY:
        {
            const bool generalD64
                = *policy == FP16_D64_RELAY_POLICY
                      ? matchesGeneralExact16Bit(context, *facts, "f16", 64, row->causal != 0)
                      : (*policy == BF16_D64_TDM_POLICY && !isLowKvOccupancyD64(*facts)
                         && matchesGeneralExact16Bit(context, *facts, "bf16", 64, row->causal != 0)
                         && !matchesD64Tdm(context, *facts, D64_DKDV_TDM_SHORT_POLICY)
                         && !matchesD64Tdm(context, *facts, D64_DKDV_TDM_LONG_POLICY));
            if(SLOT == Slot::PREP || row->tile != 64 || row->padded != 0
               || (*policy == BF16_D64_TDM_POLICY && SLOT != Slot::DKDV)
               || (*policy == BF16_D64_DQ_SYNC_POLICY && SLOT != Slot::DQ)
               || (SLOT == Slot::DKDV
                       ? row->blockQ != 32 || row->blockKv != 64
                             || blockThreadsOf(SLOT, *row)
                                    != (*policy == FP16_D64_RELAY_POLICY ? 256 : 128)
                       : row->blockM != 64 || blockThreadsOf(SLOT, *row) != 128
                             || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32)
               || !(matchesRecoveredD64(context, *facts, *policy) || generalD64))
            {
                return false;
            }
            break;
        }
        case D32_PAIRED_TDM_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 32 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 64 || blockThreadsOf(SLOT, *row) != 128
               || !matchesD32PairedTdm(context, *facts))
            {
                return false;
            }
            break;
        case BF16_PLAIN_TRANSPOSE_POLICY:
            if((SLOT != Slot::DKDV && SLOT != Slot::DQ) || row->tile != facts->headDimQk
               || row->padded != 0
               || !(matchesBf16PlainTranspose(context, *facts)
                    || (SLOT == Slot::DKDV
                        && (matchesExpandedD128Square(context, *facts, false)
                            || (row->tile == 128
                                && matchesGeneralExact16Bit(context, *facts, "bf16", 128, false))))))
            {
                return false;
            }
            if(SLOT == Slot::DKDV ? (row->blockQ != 32 || row->blockKv != 64
                                     || blockThreadsOf(SLOT, *row) != (row->tile == 64 ? 128 : 256))
                                  : (row->blockM != (row->tile == 64 ? 128 : 64)
                                     || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32
                                     || blockThreadsOf(SLOT, *row) != 256))
            {
                return false;
            }
            break;
        case LONG_PLAIN_D128_DQ_POLICY:
            if(SLOT != Slot::DQ || row->tile != 128 || row->padded != 1 || row->blockM != 64
               || facts->dtype != "f16"
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32
               || blockThreadsOf(SLOT, *row) != 256
               || !matchesExpandedD128Square(context, *facts, false))
            {
                return false;
            }
            break;
        case LONG_PLAIN_D128_RING_POLICY:
            if(SLOT != Slot::DQ || row->tile != 128 || row->padded != 0 || row->blockM != 64
               || facts->dtype != "bf16" || blockThreadsOf(SLOT, *row) != 128
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32
               || !(matchesExpandedD128Square(context, *facts, false)
                    || (matchesGeneralExact16Bit(context, *facts, "bf16", 128, false)
                        && !matchesBf16PlainTranspose(context, *facts)
                        && !matchesRecoveredD128(context, *facts, false, Slot::DQ))))
            {
                return false;
            }
            break;
        case 63:
            if((SLOT != Slot::DKDV && SLOT != Slot::DQ)
               || (facts->dtype != "bf16" && facts->dtype != "f16")
               || facts->headDimQk != 128
               || facts->headDimQk != facts->headDimV || row->tile != facts->headDimQk
               || row->padded != 0 || facts->graphClass != CLASS_BIAS || facts->biasF32
               || facts->dropout || facts->numVHeads != facts->numKvHeads)
            {
                return false;
            }
            if(SLOT == Slot::DKDV ? (row->blockQ != 32 || row->blockKv != 64
                                     || blockThreadsOf(SLOT, *row) != (row->tile == 64 ? 128 : 256))
                                  : (row->blockM != (row->tile == 64 ? 128 : 64)
                                     || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32
                                     || blockThreadsOf(SLOT, *row) != 256))
            {
                return false;
            }
            break;
        case D128_DQ_TDM_POLICY:
            if(SLOT != Slot::DQ || row->tile != 128 || row->padded != 0
               || blockThreadsOf(SLOT, *row) != 128 || row->blockM != 64
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 32
               || !matchesRecoveredD128(context, *facts, row->causal != 0, SLOT))
            {
                return false;
            }
            break;
        case D128_NARROW_DKDV_POLICY:
        case D128_HEAD_PACKED_POLICY:
        case D128_HEAD_PACKED8_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 128 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 32 || blockThreadsOf(SLOT, *row) != 128
               || !matchesD128CausalTranspose(
                   context, *facts, SLOT, *policy == D128_HEAD_PACKED8_POLICY ? 8 : 16))
            {
                return false;
            }
            break;
        case D128_Q64_DKDV_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 128 || row->padded != 0 || row->blockQ != 64
               || row->blockKv != 32 || blockThreadsOf(SLOT, *row) != 128
               || (isD128ShortVisiblePrefix(*facts) && row->grid != GRID_DKDV_BLOCKS_FIRST)
               || !matchesD128CausalTranspose(context, *facts, SLOT, 5))
            {
                return false;
            }
            break;
        case D128_CAUSAL_INTERVAL_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 128 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 64 || blockThreadsOf(SLOT, *row) != 256
               || !matchesD128CausalIntervals(context, *facts))
            {
                return false;
            }
            break;
        case D64_MQA_PLAIN_C4_POLICY:
        case D64_MQA_CAUSAL_C4_POLICY:
        case D64_MQA_PLAIN_C8_POLICY:
        case D64_MQA_CAUSAL_C8_POLICY:
        case D64_MQA_PLAIN_C2_POLICY:
        case D64_MQA_CAUSAL_C2_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 64 || row->padded != 0 || row->blockQ != 32
               || row->blockKv != 32 || row->grid != GRID_DKDV_BLOCKS_FIRST
               || blockThreadsOf(SLOT, *row) != 128
               || !matchesLengthMaskSchedule(SLOT, context, *facts, *policy))
            {
                return false;
            }
            break;
        case D64_MQA_SHORT_DQ_POLICY:
            if(SLOT != Slot::DQ || row->tile != 64 || row->padded != 0 || row->blockM != 64
               || blockThreadsOf(SLOT, *row) != 128
               || !matchesLengthMaskSchedule(SLOT, context, *facts, *policy))
            {
                return false;
            }
            break;
        case FP16_D256_MQA_C1_POLICY:
        case FP16_D256_MQA_C4_POLICY:
        case FP16_D256_MQA_C8_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 256 || row->padded != 0 || row->blockQ != 16
               || row->blockKv != 32 || row->grid != GRID_DKDV_BLOCKS_FIRST
               || blockThreadsOf(SLOT, *row) != 256
               || !matchesLengthMaskSchedule(SLOT, context, *facts, *policy))
            {
                return false;
            }
            break;
        case BF16_D256_MQA_DKDV_POLICY:
            if(SLOT != Slot::DKDV || row->tile != 256 || row->padded != 0 || row->blockQ != 16
               || row->blockKv != 16 || blockThreadsOf(SLOT, *row) != 128
               || !matchesLengthMaskSchedule(SLOT, context, *facts, *policy))
            {
                return false;
            }
            break;
        case FP16_D256_MQA_DQ_POLICY:
        case BF16_D256_MQA_DQ_POLICY:
            if(SLOT != Slot::DQ || row->tile != 256 || row->padded != 0 || row->blockM != 32
               || blockThreadsOf(SLOT, *row) != 128
               || flydsl_sdpa::integerMetadata(kernel, "block_n") != 16
               || !matchesLengthMaskSchedule(SLOT, context, *facts, *policy))
            {
                return false;
            }
            break;
        case 5001:
        case 5002:
        case 5005:
        case 5007:
        case 5013:
        case 5026:
        case 5028:
        case 6005:
            if(row->tile != facts->headDimQk || row->padded != (*policy == 6005 ? 1 : 0)
               || !matchesLengthMaskSchedule(SLOT, context, *facts, *policy))
            {
                return false;
            }
            break;
        case 53:
        case 54:
        case 55:
            if(SLOT == Slot::PREP || row->padded != 1)
            {
                return false;
            }
            break;
        default:
            return false;
        }
    }
    if(const auto* shape = flydsl_sdpa_local_schedule::shapeOf(kernel);
       shape != nullptr && (SLOT == Slot::PREP || !matchesLocalSchedule(context, *shape, *facts)))
    {
        return false;
    }
    if(tryGetBoundInt(bound, VARIABLE_WINDOW_TOKEN).value_or(0) != 0
       && !supportsVariableWindow(kernel, SLOT))
    {
        return false;
    }
    if(!servesHeadDims(*row, SLOT, facts->headDimQk, facts->headDimV))
    {
        return false;
    }
    if(declinedBySmallSqGate(*row, SLOT, context.deviceProperties.gcnArchName, facts->seqLenQ))
    {
        return false;
    }
    if constexpr(SLOT == Slot::PREP)
    {
        // The sink twin serves a graph with dSink and no other graph; a graph without one is
        // served by the plain rows, its sink already in the caller's LSE.
        if((row->sink == 1) != facts->sink)
        {
            return false;
        }
    }
    else
    {
        // A runtime-dropout object (dform rt) serves both states through rt_flags; a baked
        // one only its own.
        if(!row->runtimeDropout && (row->dropout != 0) != facts->dropout)
        {
            return false;
        }
        if(row->causal != (facts->graphClass == CLASS_CAUSAL ? 1 : 0)
           || row->hasBias != (facts->graphClass == CLASS_BIAS ? 1 : 0))
        {
            return false;
        }
        // A row reads the bias at the width it was built for, and a row built for V heads of
        // their own serves exactly the graphs that have them (`dk` on dkdv, `dq` on dq).
        if(row->biasF32 != (facts->biasF32 ? 1 : 0)
           || (row->u2Role != U2_NONE) != facts->valueHeadsDiffer)
        {
            return false;
        }
    }
    if constexpr(SLOT == Slot::DKDV)
    {
        // A packed object serves dense GQA whose packed spans fit, at a query tile the span
        // bound covers: a row that records no tile, or one above the bound, serves nothing.
        if(row->gqaPack == 1
           && (!facts->gqaPack || row->blockQ <= 0 || row->blockQ > native::PACK_MAX_BLOCK_Q))
        {
            return false;
        }
    }
    if constexpr(SLOT == Slot::DQ)
    {
        // The chunk contract: which rows serve a bias graph by how the row reads the bias.
        if(facts->graphClass == CLASS_BIAS
           && !servesBiasStage(row->biasStageResolved, facts->biasUnstaged, facts->biasF32))
        {
            return false;
        }
        // store_db 0 builds the dQ role without its dB store.
        if(facts->dbias && row->storeDb == 0)
        {
            return false;
        }
        // A broadcast dBias is summed by the reduce kernel the row names, one plane to each
        // grid row.
        if(facts->reducePlanes > 0
           && (row->reduceSymbol.empty() || facts->reducePlanes > GRID_YZ_LIMIT))
        {
            return false;
        }
    }
    if(!gridOf(SLOT, *facts, *row).has_value())
    {
        return false;
    }
    // The dV-only launch of a `dkdv_u2` row runs over the V heads.
    return SLOT != Slot::DKDV || row->u2Role == U2_NONE
           || gridOf(SLOT, *facts, *row, true).has_value();
}

// ---------------------------------------------------------------------------
// Launch values
// ---------------------------------------------------------------------------

/// Everything graph- and kernel-derived, resolved once at prepare(). Holds no reference to
/// the match context.
struct SplitPlan : native::BwdPlanCommon
{
    Slot slot = Slot::PREP;
    bool direct = false;
    Grid grid;
    size_t c2PartK = 0;
    size_t c2PartV = 0;
    size_t c2Bytes = 0;
    int32_t prefixKeys = 0;
    bool c2NeedsClear = false;
    bool fp32HeadSplit = false;
    int32_t dkdvKeyLimit = 0;
    size_t kvTailOffset = 0;
    size_t kvTailBytes = 0;
    /// The row serves a graph whose V heads differ from K's (`u2_role` not `none`): the
    /// kernel takes `num_head_v`, and the dq slot's tail-zero launch is the V-head object.
    bool u2 = false;
    /// A `dkdv` row with `u2`: the dV-only launch's grid, over the V heads. The launch has the
    /// dK-only launch's block and arguments.
    Grid dvonlyGrid;
    bool requiresGraphRestore = false;
    std::optional<PitchRepack> repack;
    /// The row fields a saved launch carries beside the problem.
    int64_t tile = 0;
    int64_t blockKv = 0;
    int64_t blockM = 0;
    std::string gridName;
    /// The prep row is the sink twin (`sink` 1): a dSink graph. Its dsink_reduce launch is
    /// one block per query head.
    bool sink = false;
    Grid dsinkGrid;
};

bwd::SdpaBwdProblem
    problemOf(const MatchContext& context, std::optional<PitchRepack>& repack, bool direct = false)
{
    auto matched = direct ? matchDirectProblem(context) : matchSplitProblem(context, repack);
    if(const auto* problem = std::get_if<bwd::SdpaBwdProblem>(&matched))
    {
        return *problem;
    }
    if(direct)
    {
        native::failBadParam(ERROR_SCOPE, "the graph no longer matches direct backward");
    }
    const auto& decline = std::get<bwd::Decline>(matched);
    native::failBadParam(ERROR_SCOPE,
                         "the graph no longer matches [" + decline.cause + "]: " + decline.detail);
}

/// Checks the tokens graph_match bound against the layout recomputed from the graph: a
/// handler addresses the workspace by the layout, and the runtime sized and checked it by the
/// tokens, so a disagreement is a bug, not a graph.
void requireTokens(const BoundTokens& bound, const native::WorkspaceLayout& layout)
{
    const auto require = [&](std::string_view token, size_t expected) {
        const auto value = tryGetBoundInt(bound, token);
        if(!value || *value < 0 || static_cast<size_t>(*value) != expected)
        {
            native::failBadParam(ERROR_SCOPE,
                                 "workspace token '" + std::string(token) + "' is "
                                     + (value ? std::to_string(*value) : std::string("missing"))
                                     + ", the layout of the graph has " + std::to_string(expected));
        }
    };
    require(WS_BYTES_TOKEN, layout.sharedBytes);
    require(WS_SCRATCH_OFFSET_TOKEN, layout.scratchOffset);
    require(WS_DELTA_OFFSET_TOKEN, layout.delta.offset);
    require(WS_LSE_OFFSET_TOKEN, layout.lse.offset);
    if(layout.hasSinkterm)
    {
        require(WS_SINKTERM_OFFSET_TOKEN, layout.sinkterm.offset);
    }
    if(layout.uploadsSeed)
    {
        require(WS_SEED_OFFSET_TOKEN, layout.seed.offset);
    }
}

/// The plan of @p slot over a problem and the record of its kernel. The one place a plan is
/// derived, so a plan built at prepare() and one restored from saved values are the same
/// function of their inputs. @p reduceSymbol is the dq slot's reduce symbol, kept when the
/// problem's dBias is broadcast.
SplitPlan makePlan(Slot slot,
                   const bwd::SdpaBwdProblem& problem,
                   const native::Uids& uids,
                   native::ScalarOperands scalars,
                   const Row& row,
                   const GraphFacts& facts,
                   std::string_view reduceSymbol,
                   const std::string& kernelName,
                   const KernelDefinition* kernel = nullptr,
                   std::optional<PitchRepack> repack = std::nullopt)
{
    const auto grid = gridOf(slot, facts, row);
    if(!grid)
    {
        native::failBadParam(ERROR_SCOPE,
                             "launch grid exceeds its limits for kernel '" + kernelName + "'");
    }
    SplitPlan plan;
    plan.slot = slot;
    plan.problem = problem;
    plan.uids = uids;
    plan.blockThreads = static_cast<unsigned int>(blockThreadsOf(slot, row));
    plan.grid = *grid;
    const auto policy = kernel == nullptr
                            ? 0
                            : flydsl_sdpa::integerMetadata(*kernel, "gfx1250_long_causal_bshd")
                                  .value_or(0);
    plan.direct = kernel != nullptr && directWidthOf(*kernel) != 0;
    plan.repack = std::move(repack);
    const bool variableWindow = slot != Slot::PREP && perSequenceWindow(problem);
    plan.requiresGraphRestore = plan.direct || plan.repack || variableWindow || policy != 0;
    if(slot == Slot::DQ && policy == FP32_WMMA_D203_POLICY)
    {
        plan.grid.y *= FP32_WMMA_D203_CHANNELS;
    }
    if(policy == FP32_WMMA_RUNTIME_WIDE)
    {
        auto& tiledAxis = slot == Slot::DKDV ? plan.grid.x : plan.grid.y;
        tiledAxis *= FP32_WMMA_CHANNEL_SLICES;
    }
    if(slot == Slot::DKDV && isD128ShortVisiblePrefix(facts) && policy == D128_Q64_DKDV_POLICY)
    {
        // Top-left causal: no query can see K >= Sq. The matched B1 BSHD dK/dV
        // tensors each have a contiguous suffix with no inter-row gaps.
        const auto rowBytes
            = static_cast<size_t>(facts.numKvHeads * facts.headDimQk) * sizeof(uint16_t);
        plan.dkdvKeyLimit = toInt32(facts.seqLenQ, "visible key length");
        plan.grid.x = static_cast<unsigned int>((facts.seqLenQ + row.blockKv - 1) / row.blockKv);
        plan.kvTailOffset = static_cast<size_t>(facts.seqLenQ) * rowBytes;
        plan.kvTailBytes = static_cast<size_t>(facts.seqLenKv - facts.seqLenQ) * rowBytes;
    }
    plan.u2 = row.u2Role != U2_NONE;
    if(slot == Slot::DKDV && plan.u2)
    {
        const auto dvonlyGrid = gridOf(slot, facts, row, true);
        if(!dvonlyGrid)
        {
            native::failBadParam(ERROR_SCOPE,
                                 "dV-only launch grid exceeds its limits for kernel '" + kernelName
                                     + "'");
        }
        plan.dvonlyGrid = *dvonlyGrid;
    }
    plan.tile = row.tile;
    plan.blockKv = row.blockKv;
    plan.blockM = row.blockM;
    plan.gridName = row.grid;

    native::bindProblemOperands(plan, uids, scalars, row.tile);
    if(variableWindow)
    {
        if(kernel == nullptr || !supportsVariableWindow(*kernel, slot))
        {
            native::failBadParam(ERROR_SCOPE, "kernel cannot resolve a per-sequence window");
        }
        // A larger bound is already unbounded relative to any live diagonal.
        // Clamp before the device adds or subtracts the actual length difference.
        const auto limit = std::max(problem.seqLenQ, problem.seqLenKv);
        const auto side = [limit](int64_t bound, int64_t shift) {
            return bound == bwd::NO_WINDOW
                       ? native::WINDOW_TOPLEFT
                       : toInt32(std::min(limit, bound - shift), "per-sequence window");
        };
        plan.window = {side(problem.windowLeft, 1), side(problem.windowRight, 0)};
        plan.runtimeFlags |= RT_FLAG_VARIABLE_WINDOW;
    }

    if(!plan.direct)
    {
        plan.workspace = native::workspaceLayout(problem, requestFor(problem));
    }
    if(plan.repack)
    {
        plan.workspace.sharedBytes = plan.repack->sharedBytes;
        plan.workspace.scratchOffset = plan.repack->sharedBytes;
    }
    if(slot == Slot::PREP)
    {
        // A row of the other kind would read arguments the graph does not supply, or leave
        // the graph's dSink unwritten.
        plan.sink = row.sink == 1;
        if(plan.sink != facts.sink)
        {
            native::failBadParam(ERROR_SCOPE,
                                 "kernel '" + kernelName + "' has sink " + std::to_string(row.sink)
                                     + " but the graph " + (facts.sink ? "has" : "has no")
                                     + " dSink");
        }
        plan.dsinkGrid = {static_cast<unsigned int>(facts.numHeads), 1, 1};
    }
    if(slot == Slot::DQ && plan.workspace.reduces)
    {
        plan.reduceSymbol = std::string(reduceSymbol);
        plan.reduceGrid = native::reduceGridOf(problem, reduceVectorOf(problem));
    }
    if(slot == Slot::DQ)
    {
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
    }
    return plan;
}

SplitPlan planFor(Slot slot,
                  const MatchContext& context,
                  const BoundTokens& bound,
                  const KernelDefinition& kernel)
{
    std::optional<PitchRepack> repack;
    const auto problem = problemOf(context, repack, directWidthOf(kernel) != 0);

    const auto row = readRow(kernel, slot);
    if(!row)
    {
        native::failBadParam(ERROR_SCOPE,
                             "kernel '" + kernel.name + "' lacks a field of the "
                                 + std::string(slotName(slot)) + " record");
    }
    const auto facts = readFacts(bound);
    if(!facts)
    {
        native::failBadParam(ERROR_SCOPE, "the bound tokens of the graph are incomplete");
    }

    auto plan = makePlan(slot,
                         problem,
                         native::uidsOf(context),
                         native::scalarOperandsOf(context.graph.getTensorMap(), problem),
                         *row,
                         *facts,
                         row->reduceSymbol,
                         kernel.name,
                         &kernel,
                         std::move(repack));
    requireTokens(bound, plan.workspace);
    if(slot == Slot::DQ && plan.workspace.reduces && row->reduceSymbol.empty())
    {
        native::failBadParam(ERROR_SCOPE,
                             "kernel '" + kernel.name
                                 + "' serves a broadcast dBias but names no reduce kernel");
    }
    return plan;
}

/// The graph facts the launch grid reads and the dSink flag (the graph has a dSink exactly when
/// its problem names one), from a restored problem.
GraphFacts factsOf(const bwd::SdpaBwdProblem& problem)
{
    GraphFacts facts;
    facts.batch = problem.batch;
    facts.numHeads = problem.numHeads;
    facts.numKvHeads = problem.numKvHeads;
    facts.numVHeads = problem.numVHeads;
    facts.seqLenQ = problem.seqLenQ;
    facts.seqLenKv = problem.seqLenKv;
    facts.elementBytes = static_cast<int64_t>(problem.elementBytes);
    facts.sink = problem.dsinkUid != bwd::NO_UID;
    return facts;
}

/// The plan of a slot from its saved values, with no graph, bound tokens or kernel record.
/// The workspace layout, grids, window, thresholds and flags are recomputed from the restored
/// problem, and a problem that cannot be launched is refused. The `prep_sink`, dkdv and dq
/// contracts save the dSink uid (the plain `prep` contract serves only a graph without one), so
/// the restored problem places the shared `sinkterm` region, and every region after it, where
/// prepare() placed them.
template <Slot SLOT, bool SOURCES, bool DQ_U2>
SplitPlan restoredPlan(const SavedLaunchInputs& inputs)
{
    bwd::SdpaBwdProblem problem;
    native::Uids uids;
    native::ScalarOperands scalars;
    Row row;
    row.u2Role = std::string(U2_NONE);
    if constexpr(SLOT == Slot::PREP)
    {
        const auto launch = SOURCES ? readFlydslSdpaBwdPrepSinkLaunchInputs(inputs)
                                    : readFlydslSdpaBwdPrepLaunchInputs(inputs);
        problem = launch.problem;
        uids = launch.uids;
        scalars = launch.scalars;
        row.tile = launch.headDim;
        row.grid = launch.grid;
        row.sink = SOURCES ? 1 : 0;
    }
    else if constexpr(SLOT == Slot::DKDV)
    {
        const auto launch = SOURCES ? readFlydslSdpaBwdDkdvU2LaunchInputs(inputs)
                                    : readFlydslSdpaBwdDkdvLaunchInputs(inputs);
        problem = launch.problem;
        uids = launch.uids;
        scalars = launch.scalars;
        row.tile = launch.headDim;
        row.blockThreads = launch.blockThreads;
        row.blockKv = launch.blockKv;
        row.grid = launch.grid;
        row.u2Role = std::string(SOURCES ? U2_DK : U2_NONE);
    }
    else
    {
        const auto launch = [&] {
            if constexpr(DQ_U2)
            {
                return readFlydslSdpaBwdDqU2LaunchInputs(inputs);
            }
            else if constexpr(SOURCES)
            {
                return readFlydslSdpaBwdDqReduceLaunchInputs(inputs);
            }
            else
            {
                return readFlydslSdpaBwdDqLaunchInputs(inputs);
            }
        }();
        problem = launch.problem;
        uids = launch.uids;
        scalars = launch.scalars;
        row.tile = launch.headDim;
        row.blockThreads = launch.blockThreads;
        row.blockM = launch.blockM;
        row.grid = launch.grid;
        row.u2Role = std::string(DQ_U2 ? U2_DQ : U2_NONE);
    }

    // The prep launch reads the value width only; the others read both.
    const int64_t widest
        = SLOT == Slot::PREP ? problem.headDimV : std::max(problem.headDimQk, problem.headDimV);
    if(widest > row.tile)
    {
        detail::refuseBwdRestore(inputs,
                                 "the head dim " + std::to_string(widest)
                                     + " exceeds the tile head_dim " + std::to_string(row.tile)
                                     + " of the kernel");
    }

    SplitPlan plan;
    try
    {
        plan = makePlan(SLOT,
                        problem,
                        uids,
                        scalars,
                        row,
                        factsOf(problem),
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
    const auto why = proveWorkspace(plan.workspace);
    if(!why.empty())
    {
        detail::refuseBwdRestore(inputs, "the saved problem has no provable workspace: " + why);
    }
    // The plain dq handler launches no reduce kernel: a problem that needs one is a plan of the
    // `dq_reduce` dispatch.
    if constexpr(SLOT == Slot::DQ && !SOURCES && !DQ_U2)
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
 * @brief The prep kernel's arguments, in parameter order (`_PARAMS["prep"]` in
 *        `_sdpa_bwd_cdna_build.py`): 27 arguments, the offset and statistics arguments after
 *        `seqinfo_q1`.
 *
 * A pointer is 8 bytes, a count or flag 4 and a stride 8 (i64), each at its natural offset.
 * tie() is the one listing: launch passes it through, the signature reads its types, and the
 * tests' dumps serialize it.
 */
struct PrepKernargs
{
    void* o = nullptr;
    void* dO = nullptr;
    void* lse = nullptr;
    void* lseWs = nullptr;
    void* delta = nullptr;
    void* seqinfoQ0 = nullptr;
    void* seqinfoQ1 = nullptr;
    native::OffsetArgs offO;
    native::OffsetArgs offDO;
    native::StatsArgs stats;
    int32_t varlenBits = 0;
    int32_t numSeqlens = 0;
    int32_t maxSeqlenQ = 0;
    int32_t numHeadQ = 0;
    int32_t hdimVo = 0;
    bwd::Strides strideO;
    bwd::Strides strideDO;

    auto tie() const
    {
        return std::tie(o,
                        dO,
                        lse,
                        lseWs,
                        delta,
                        seqinfoQ0,
                        seqinfoQ1,
                        offO.offset,
                        offO.multiplier,
                        offDO.offset,
                        offDO.multiplier,
                        stats.offset.offset,
                        stats.offset.multiplier,
                        stats.strides.batch,
                        stats.strides.head,
                        stats.strides.seq,
                        varlenBits,
                        numSeqlens,
                        maxSeqlenQ,
                        numHeadQ,
                        hdimVo,
                        strideO.batch,
                        strideO.head,
                        strideO.seq,
                        strideDO.batch,
                        strideDO.head,
                        strideDO.seq);
    }
};

/**
 * @brief The prep sink twin's arguments (`_PARAMS["prep_sink"]`): prep's 27, then the sink
 *        and the per-row dSink term it accumulates into (fp32 `[B, Hq, Sq]`, zeroed first):
 *        29 arguments.
 */
struct PrepSinkKernargs
{
    PrepKernargs prep;
    void* sink = nullptr;
    void* sinkTerm = nullptr;

    auto tie() const
    {
        return std::tuple_cat(prep.tie(), std::tie(sink, sinkTerm));
    }
};

/// The dSink reduce kernel's arguments (`_PARAMS["dsink_reduce"]`): the per-row term, the
/// user's dSink and the extents that bound the rows it sums: 9 arguments.
struct DsinkReduceKernargs
{
    void* sinkTerm = nullptr;
    void* dSink = nullptr;
    int32_t batchSize = 0;
    void* seqinfoQ0 = nullptr;
    void* seqinfoQ1 = nullptr;
    int32_t varlenBits = 0;
    int32_t numSeqlens = 0;
    int32_t maxSeqlenQ = 0;
    int32_t numHeadQ = 0;

    auto tie() const
    {
        return std::tie(sinkTerm,
                        dSink,
                        batchSize,
                        seqinfoQ0,
                        seqinfoQ1,
                        varlenBits,
                        numSeqlens,
                        maxSeqlenQ,
                        numHeadQ);
    }
};

/// The dK/dV kernel's arguments (`_PARAMS["dkdv"]`): 61 arguments, the offset arguments after
/// `seqinfo_k1`. With @p U2, the V-head variants' (`_PARAMS["dkdv_u2"]`, the dK-only and dV-only
/// objects alike): 62, `num_head_v` right after `num_head_k`.
template <bool U2>
struct DkdvKernargsT
{
    void* q = nullptr;
    void* k = nullptr;
    void* v = nullptr;
    void* bias = nullptr;
    void* dO = nullptr;
    void* dK = nullptr;
    void* dV = nullptr;
    void* lse = nullptr;
    void* delta = nullptr;
    void* seqinfoQ0 = nullptr;
    void* seqinfoQ1 = nullptr;
    void* seqinfoK0 = nullptr;
    void* seqinfoK1 = nullptr;
    int64_t mulQ = 0;
    int64_t mulK = 0;
    native::OffsetArgs offV;
    native::OffsetArgs offDO;
    native::OffsetArgs offDK;
    native::OffsetArgs offDV;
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
    /// Read only when @p U2.
    int32_t numHeadV = 0;
    int32_t hdimQk = 0;
    int32_t hdimVo = 0;
    float smScale = 0.0F;
    bwd::Strides strideQ;
    bwd::Strides strideK;
    bwd::Strides strideV;
    bwd::Strides strideDO;
    bwd::Strides strideDK;
    bwd::Strides strideDV;
    bwd::Strides strideB;
    int32_t rtFlags = 0;

    auto tie() const
    {
        const auto leading = std::tie(q,
                                      k,
                                      v,
                                      bias,
                                      dO,
                                      dK,
                                      dV,
                                      lse,
                                      delta,
                                      seqinfoQ0,
                                      seqinfoQ1,
                                      seqinfoK0,
                                      seqinfoK1,
                                      mulQ,
                                      mulK,
                                      offV.offset,
                                      offV.multiplier,
                                      offDO.offset,
                                      offDO.multiplier,
                                      offDK.offset,
                                      offDK.multiplier,
                                      offDV.offset,
                                      offDV.multiplier,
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
                                      numHeadK);
        const auto trailing = std::tie(hdimQk,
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
                                       strideDO.batch,
                                       strideDO.head,
                                       strideDO.seq,
                                       strideDK.batch,
                                       strideDK.head,
                                       strideDK.seq,
                                       strideDV.batch,
                                       strideDV.head,
                                       strideDV.seq,
                                       strideB.batch,
                                       strideB.head,
                                       strideB.seq,
                                       rtFlags);
        if constexpr(U2)
        {
            return std::tuple_cat(leading, std::tie(numHeadV), trailing);
        }
        else
        {
            return std::tuple_cat(leading, trailing);
        }
    }
};

/// The dQ kernel's arguments (`_PARAMS["dq"]`): 59 arguments, the offset arguments after
/// `seqinfo_k1`. With @p U2, the V-head variant's (`_PARAMS["dq_u2"]`): 60, `num_head_v` right
/// after `num_head_k`.
template <bool U2>
struct DqKernargsT
{
    void* q = nullptr;
    void* k = nullptr;
    void* v = nullptr;
    void* bias = nullptr;
    void* dO = nullptr;
    void* dQ = nullptr;
    void* dBias = nullptr;
    void* lse = nullptr;
    void* delta = nullptr;
    void* seqinfoQ0 = nullptr;
    void* seqinfoQ1 = nullptr;
    void* seqinfoK0 = nullptr;
    void* seqinfoK1 = nullptr;
    int64_t mulQ = 0;
    int64_t mulK = 0;
    native::OffsetArgs offV;
    native::OffsetArgs offDO;
    native::OffsetArgs offDQ;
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
    /// Read only when @p U2.
    int32_t numHeadV = 0;
    int32_t hdimQk = 0;
    int32_t hdimVo = 0;
    float smScale = 0.0F;
    bwd::Strides strideQ;
    bwd::Strides strideK;
    bwd::Strides strideV;
    bwd::Strides strideDO;
    bwd::Strides strideDQ;
    bwd::Strides strideB;
    bwd::Strides strideDB;
    int32_t rtFlags = 0;

    auto tie() const
    {
        const auto leading = std::tie(q,
                                      k,
                                      v,
                                      bias,
                                      dO,
                                      dQ,
                                      dBias,
                                      lse,
                                      delta,
                                      seqinfoQ0,
                                      seqinfoQ1,
                                      seqinfoK0,
                                      seqinfoK1,
                                      mulQ,
                                      mulK,
                                      offV.offset,
                                      offV.multiplier,
                                      offDO.offset,
                                      offDO.multiplier,
                                      offDQ.offset,
                                      offDQ.multiplier,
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
                                      numHeadK);
        const auto trailing = std::tie(hdimQk,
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
                                       strideDO.batch,
                                       strideDO.head,
                                       strideDO.seq,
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
        if constexpr(U2)
        {
            return std::tuple_cat(leading, std::tie(numHeadV), trailing);
        }
        else
        {
            return std::tuple_cat(leading, trailing);
        }
    }
};

using DkdvKernargs = DkdvKernargsT<false>;
using DkdvU2Kernargs = DkdvKernargsT<true>;
using DqKernargs = DqKernargsT<false>;
using DqU2Kernargs = DqKernargsT<true>;

/// The argument list of @p slot's kernel, the V-head variant's when @p u2, the sink twin's
/// (prep only) when @p sink.
const std::vector<KernelArgument>& signatureOfSlot(Slot slot, bool u2, bool sink = false)
{
    static const auto s_prep = native::signatureOf<PrepKernargs>();
    static const auto s_prepSink = native::signatureOf<PrepSinkKernargs>();
    static const auto s_dkdv = native::signatureOf<DkdvKernargs>();
    static const auto s_dkdvU2 = native::signatureOf<DkdvU2Kernargs>();
    static const auto s_dq = native::signatureOf<DqKernargs>();
    static const auto s_dqU2 = native::signatureOf<DqU2Kernargs>();
    if(slot == Slot::PREP)
    {
        return sink ? s_prepSink : s_prep;
    }
    if(slot == Slot::DKDV)
    {
        return u2 ? s_dkdvU2 : s_dkdv;
    }
    return u2 ? s_dqU2 : s_dq;
}

/// The dsink_reduce kernel's argument list.
const std::vector<KernelArgument>& dsinkReduceSignature()
{
    static const auto s_signature = native::signatureOf<DsinkReduceKernargs>();
    return s_signature;
}

// ---------------------------------------------------------------------------
// Launch arguments
// ---------------------------------------------------------------------------

struct LaunchArguments
{
    std::variant<PrepKernargs,
                 PrepSinkKernargs,
                 DkdvKernargs,
                 DkdvU2Kernargs,
                 DqKernargs,
                 DqU2Kernargs>
        kernel;
    std::optional<native::ReduceKernargs> reduce;
    /// Set on the prep launch only: it writes the seed region the other slots read.
    std::optional<native::SeedUpload> seedUpload;
    /// Set on the dq launch when the graph needs the tail-zero launch after the kernel and
    /// the reduce.
    std::optional<native::TailzeroKernargs> tailzero;
    /// The same launch of a graph whose V heads differ from K's: the V-head object's arguments.
    std::optional<native::TailzeroHvKernargs> tailzeroHv;
    /// Set on the prep launch of a graph with dSink: the launch that sums the twin's per-row
    /// term into dSink, after the twin.
    std::optional<DsinkReduceKernargs> dsink;
};

/// Every argument of the launch, from the plan and the execute-time buffers; touches no
/// device. @p workspace is the caller's unshifted base: every region is at the offset
/// plan.workspace says.
LaunchArguments launchArguments(const SplitPlan& plan,
                                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                uint32_t numDeviceBuffers,
                                void* workspace)
{
    const auto& problem = plan.problem;
    const auto& layout = plan.workspace;
    native::requireWorkspace(layout, workspace);
    const auto buffer = [&](int64_t uid) {
        if(plan.repack)
        {
            for(const auto& region : plan.repack->regions)
            {
                if(uid == plan.uids.*region.uid)
                {
                    return native::inWorkspace(workspace, region.offset);
                }
            }
        }
        return hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr;
    };
    const int64_t vector
        = bwd::detail::REQUIRED_ALIGNMENT_BYTES / static_cast<int64_t>(problem.elementBytes);
    const auto pitch = [&](const bwd::Strides& strides, int64_t rows, int64_t headDim) {
        return native::rowPitchStrides(strides, rows, headDim, vector);
    };

    // A tensor the graph does not use is passed as O, as the harness does.
    void* const unused = buffer(plan.uids.o);
    void* const delta = plan.direct ? unused : native::inWorkspace(workspace, layout.delta.offset);
    void* const lseWorkspace
        = plan.direct ? buffer(plan.uids.stats) : native::inWorkspace(workspace, layout.lse.offset);

    LaunchArguments arguments;
    if(plan.slot == Slot::PREP)
    {
        PrepKernargs prep;
        prep.o = unused;
        prep.dO = buffer(plan.uids.dO);
        // The raw statistics of the forward: the kernel writes LSE' with -inf turned into +inf.
        prep.lse = buffer(plan.uids.stats);
        prep.lseWs = lseWorkspace;
        prep.delta = delta;
        // Unread slots stay O, as the harness passes them; a padded graph's lengths are its
        // `seq_len_q` / `seq_len_kv` tensors, and nothing is packed (num_seqlens stays 0). A
        // dense tensor passes a null offset array and multiplier 0.
        prep.seqinfoQ0 = problem.paddingMask ? buffer(problem.seqLenQUid) : unused;
        prep.seqinfoQ1 = native::offsetArgsOf(problem.ragged.q, buffer).offset;
        prep.offO = native::offsetArgsOf(problem.ragged.o, buffer);
        prep.offDO = native::offsetArgsOf(problem.ragged.dO, buffer);
        prep.stats = native::statsArgsOf(problem, buffer);
        prep.varlenBits = plan.varlenBits;
        prep.numSeqlens = 0;
        prep.maxSeqlenQ = toInt32(problem.seqLenQ, "seqlen_q");
        prep.numHeadQ = toInt32(problem.numHeads, "num_head_q");
        prep.hdimVo = toInt32(problem.headDimV, "hdim_vo");
        prep.strideO = pitch(problem.o, problem.seqLenQ, problem.headDimV);
        prep.strideDO = pitch(problem.dO, problem.seqLenQ, problem.headDimV);
        if(plan.sink)
        {
            if(problem.dsinkUid == bwd::NO_UID || !layout.hasSinkterm)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "a sink twin row was chosen for a graph without dSink");
            }
            void* const sinkTerm = native::inWorkspace(workspace, layout.sinkterm.offset);
            arguments.kernel = PrepSinkKernargs{prep, buffer(problem.sinkUid), sinkTerm};
            DsinkReduceKernargs dsink;
            dsink.sinkTerm = sinkTerm;
            dsink.dSink = buffer(problem.dsinkUid);
            dsink.batchSize = toInt32(problem.batch, "batch");
            dsink.seqinfoQ0 = prep.seqinfoQ0;
            dsink.seqinfoQ1 = prep.seqinfoQ1;
            dsink.varlenBits = prep.varlenBits;
            dsink.numSeqlens = prep.numSeqlens;
            dsink.maxSeqlenQ = prep.maxSeqlenQ;
            dsink.numHeadQ = prep.numHeadQ;
            arguments.dsink = dsink;
        }
        else
        {
            arguments.kernel = prep;
        }
        const auto seed = native::bindSeed(
            problem, layout, plan.scalars, deviceBuffers, numDeviceBuffers, workspace, unused);
        arguments.seedUpload = seed.upload;
        return arguments;
    }

    const auto seed = native::bindSeed(
        problem, layout, plan.scalars, deviceBuffers, numDeviceBuffers, workspace, unused);
    void* const bias = problem.biasUid != bwd::NO_UID ? buffer(problem.biasUid) : unused;
    const bwd::Strides strideB
        = problem.biasUid != bwd::NO_UID ? problem.biasStrides : bwd::Strides{};
    const int32_t idropoutP = problem.seedForm != bwd::SeedForm::NONE ? plan.dropoutThreshold : 0;
    const float dropoutScale = problem.seedForm != bwd::SeedForm::NONE ? plan.dropoutScale : 1.0F;
    const float smScale
        = native::resolveScale(problem, plan.scalars, deviceBuffers, numDeviceBuffers);
    const auto strideQ = pitch(problem.q, problem.seqLenQ, problem.headDimQk);
    const auto strideK = pitch(problem.k, problem.seqLenKv, problem.headDimQk);
    const auto strideV = pitch(problem.v, problem.seqLenKv, problem.headDimV);
    const auto strideDO = pitch(problem.dO, problem.seqLenQ, problem.headDimV);

    if(plan.slot == Slot::DKDV)
    {
        const auto dkdvArguments = [&](auto d) {
            d.q = buffer(plan.uids.q);
            d.k = buffer(plan.uids.k);
            d.v = buffer(plan.uids.v);
            d.bias = bias;
            d.dO = buffer(plan.uids.dO);
            d.dK = buffer(plan.uids.dK);
            d.dV = buffer(plan.uids.dV);
            d.lse = lseWorkspace;
            d.delta = delta;
            d.seqinfoQ0 = problem.paddingMask ? buffer(problem.seqLenQUid) : unused;
            d.seqinfoK0 = problem.paddingMask ? buffer(problem.seqLenKvUid) : unused;
            d.seqinfoQ1 = native::offsetArgsOf(problem.ragged.q, buffer).offset;
            d.seqinfoK1 = native::offsetArgsOf(problem.ragged.k, buffer).offset;
            d.mulQ = problem.ragged.q.multiplier;
            d.mulK = problem.ragged.k.multiplier;
            d.offV = native::offsetArgsOf(problem.ragged.v, buffer);
            d.offDO = native::offsetArgsOf(problem.ragged.dO, buffer);
            d.offDK = native::offsetArgsOf(problem.ragged.dK, buffer);
            d.offDV = native::offsetArgsOf(problem.ragged.dV, buffer);
            d.varlenBits = plan.varlenBits;
            d.numSeqlens = 0;
            d.maxSeqlenQ = toInt32(problem.seqLenQ, "seqlen_q");
            d.maxSeqlenK = plan.dkdvKeyLimit != 0 ? plan.dkdvKeyLimit
                                                  : toInt32(problem.seqLenKv, "seqlen_k");
            d.windowLeft = plan.window.left;
            d.windowRight = plan.window.right;
            d.philoxSeed = seed.seed;
            d.philoxOffset1 = seed.offset;
            d.philoxOffset2 = 0;
            d.idropoutP = idropoutP;
            d.dropoutScale = dropoutScale;
            d.numHeadQ = toInt32(problem.numHeads, "num_head_q");
            d.numHeadK = toInt32(problem.numKvHeads, "num_head_k");
            d.hdimQk = toInt32(problem.headDimQk, "hdim_qk");
            d.hdimVo = toInt32(problem.headDimV, "hdim_vo");
            d.smScale = smScale;
            d.strideQ = strideQ;
            d.strideK = strideK;
            d.strideV = strideV;
            d.strideDO = strideDO;
            d.strideDK = pitch(problem.dK, problem.seqLenKv, problem.headDimQk);
            d.strideDV = pitch(problem.dV, problem.seqLenKv, problem.headDimV);
            d.strideB = strideB;
            d.rtFlags = plan.runtimeFlags;
            return d;
        };
        if(plan.u2)
        {
            auto d = dkdvArguments(DkdvU2Kernargs{});
            d.numHeadV = toInt32(problem.numVHeads, "num_head_v");
            arguments.kernel = d;
        }
        else
        {
            arguments.kernel = dkdvArguments(DkdvKernargs{});
        }
        return arguments;
    }

    const auto dqArguments = [&](auto d) {
        d.q = buffer(plan.uids.q);
        d.k = buffer(plan.uids.k);
        d.v = buffer(plan.uids.v);
        d.bias = bias;
        d.dO = buffer(plan.uids.dO);
        d.dQ = buffer(plan.uids.dQ);
        d.lse = lseWorkspace;
        d.delta = delta;
        d.seqinfoQ0 = problem.paddingMask ? buffer(problem.seqLenQUid) : unused;
        d.seqinfoK0 = problem.paddingMask ? buffer(problem.seqLenKvUid) : unused;
        d.seqinfoQ1 = native::offsetArgsOf(problem.ragged.q, buffer).offset;
        d.seqinfoK1 = native::offsetArgsOf(problem.ragged.k, buffer).offset;
        d.mulQ = problem.ragged.q.multiplier;
        d.mulK = problem.ragged.k.multiplier;
        d.offV = native::offsetArgsOf(problem.ragged.v, buffer);
        d.offDO = native::offsetArgsOf(problem.ragged.dO, buffer);
        d.offDQ = native::offsetArgsOf(problem.ragged.dQ, buffer);
        d.varlenBits = plan.varlenBits;
        d.numSeqlens = 0;
        d.maxSeqlenQ = toInt32(problem.seqLenQ, "seqlen_q");
        d.maxSeqlenK = toInt32(problem.seqLenKv, "seqlen_k");
        d.windowLeft = plan.window.left;
        d.windowRight = plan.window.right;
        d.philoxSeed = seed.seed;
        d.philoxOffset1 = seed.offset;
        d.philoxOffset2 = 0;
        d.idropoutP = idropoutP;
        d.dropoutScale = dropoutScale;
        d.numHeadQ = toInt32(problem.numHeads, "num_head_q");
        d.numHeadK = toInt32(problem.numKvHeads, "num_head_k");
        d.hdimQk = toInt32(problem.headDimQk, "hdim_qk");
        d.hdimVo = toInt32(problem.headDimV, "hdim_vo");
        d.smScale = smScale;
        d.strideQ = strideQ;
        d.strideK = strideK;
        d.strideV = strideV;
        d.strideDO = strideDO;
        d.strideDQ = pitch(problem.dQ, problem.seqLenQ, problem.headDimQk);
        d.strideB = strideB;
        d.rtFlags = plan.runtimeFlags;

        // dBias: none requested leaves DB as O over zero strides, with which the kernel drops
        // every store; a broadcast one lands in the scratch region and is summed after; any other
        // is written in place.
        d.dBias = unused;
        if(problem.dbiasUid != bwd::NO_UID)
        {
            if(layout.reduces)
            {
                d.dBias = native::inWorkspace(workspace, layout.dbias.offset);
                d.strideDB = layout.dbiasStrides;
                arguments.reduce
                    = native::reduceKernargsOf(problem, layout, d.dBias, buffer(problem.dbiasUid));
            }
            else
            {
                d.dBias = buffer(problem.dbiasUid);
                d.strideDB = problem.dbiasStrides;
                // The kernel bounds dB by Sq * stride_seq_q, so a zero row stride (a unit Sq)
                // drops every store: the row pitch stands in.
                if(d.strideDB.seq == 0)
                {
                    d.strideDB.seq = problem.seqLenKv;
                }
            }
        }
        if(plan.tailzeroMask != 0)
        {
            const auto tailzeroOf = [&](auto hv) {
                return native::tailzeroKernargsOf<decltype(hv)::value>(problem,
                                                                       buffer(plan.uids.dQ),
                                                                       buffer(plan.uids.dK),
                                                                       buffer(plan.uids.dV),
                                                                       buffer(problem.seqLenQUid),
                                                                       buffer(problem.seqLenKvUid));
            };
            if(plan.u2)
            {
                arguments.tailzeroHv = tailzeroOf(std::true_type{});
            }
            else
            {
                arguments.tailzero = tailzeroOf(std::false_type{});
            }
        }
        return d;
    };
    if(plan.u2)
    {
        auto d = dqArguments(DqU2Kernargs{});
        d.numHeadV = toInt32(problem.numVHeads, "num_head_v");
        arguments.kernel = d;
    }
    else
    {
        arguments.kernel = dqArguments(DqKernargs{});
    }
    return arguments;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

using LaunchRecord = native::LaunchRecord;

/// The slot's kernel, the dV-only kernel of a `dkdv_u2` row, the reduce and tail-zero kernels
/// when the graph needs them, the dSink reduce kernel of a sink twin, and the plan.
class PreparedFlydslSdpaBwdSplit : public IngestorPreparedDispatch
{
public:
    /// @param primaryLaunch The launch name of the slot's kernel when the dispatch also launches
    ///        the dV-only, reduce, tail-zero or dSink reduce kernel. Without them the slot's
    ///        kernel is the only launch, and unnamed.
    PreparedFlydslSdpaBwdSplit(SplitPlan plan,
                               IngestorKernelCode code,
                               LaunchRecord record,
                               std::optional<IngestorKernelCode> dvonlyCode,
                               std::optional<LaunchRecord> dvonlyRecord,
                               std::optional<IngestorKernelCode> reduceCode,
                               std::optional<LaunchRecord> reduceRecord,
                               std::optional<IngestorKernelCode> tailzeroCode,
                               std::optional<LaunchRecord> tailzeroRecord,
                               std::optional<IngestorKernelCode> dsinkCode,
                               std::optional<LaunchRecord> dsinkRecord,
                               std::string_view primaryLaunch)
        : _plan(std::move(plan))
        , _code(std::move(code))
        , _record(std::move(record))
        , _dvonly(std::move(dvonlyCode))
        , _dvonlyRecord(std::move(dvonlyRecord))
        , _reduce(std::move(reduceCode))
        , _reduceRecord(std::move(reduceRecord))
        , _tailzero(std::move(tailzeroCode))
        , _tailzeroRecord(std::move(tailzeroRecord))
        , _dsink(std::move(dsinkCode))
        , _dsinkRecord(std::move(dsinkRecord))
        , _primaryLaunch(primaryLaunch)
    {
    }

    bool hasDvonly() const
    {
        return _dvonly.has_value();
    }

    compilation::IRunnableKernel& dvonlyForStream(hipStream_t stream) const
    {
        return _dvonly->kernelForStream(stream);
    }

    const SplitPlan& plan() const
    {
        return _plan;
    }

    compilation::IRunnableKernel& kernelForStream(hipStream_t stream) const
    {
        return _code.kernelForStream(stream);
    }

    compilation::IRunnableKernel& reduceForStream(hipStream_t stream) const
    {
        return _reduce->kernelForStream(stream);
    }

    compilation::IRunnableKernel& tailzeroForStream(hipStream_t stream) const
    {
        return _tailzero->kernelForStream(stream);
    }

    compilation::IRunnableKernel& dsinkForStream(hipStream_t stream) const
    {
        return _dsink->kernelForStream(stream);
    }

    const IngestorKernelCode& kernelCode() const override
    {
        return _code;
    }

    const std::optional<IngestorKernelCode>& dvonlyCode() const
    {
        return _dvonly;
    }

    const std::optional<IngestorKernelCode>& reduceCode() const
    {
        return _reduce;
    }

    const std::optional<IngestorKernelCode>& tailzeroCode() const
    {
        return _tailzero;
    }

    const std::optional<IngestorKernelCode>& dsinkCode() const
    {
        return _dsink;
    }

    std::vector<IngestorLaunchedKernel> launchedKernels() const override
    {
        const auto reduceName = _primaryLaunch == "producer" ? "merge" : REDUCE_LAUNCH;
        return native::launchedKernelsOf(_primaryLaunch,
                                         _code,
                                         _record,
                                         {{DVONLY_LAUNCH, &_dvonly, &_dvonlyRecord},
                                          {reduceName, &_reduce, &_reduceRecord},
                                          {TAILZERO_LAUNCH, &_tailzero, &_tailzeroRecord},
                                          {DSINK_REDUCE_LAUNCH, &_dsink, &_dsinkRecord}});
    }

    /// The scalars the slot's launch resolves at execute: the seed and offset, and for every
    /// slot but prep the scale.
    std::vector<int64_t> userSuppliedPassByValueUids() const override
    {
        return native::userSuppliedUidsOf(_plan.scalars, _plan.slot != Slot::PREP);
    }

private:
    SplitPlan _plan;
    IngestorKernelCode _code;
    LaunchRecord _record;
    std::optional<IngestorKernelCode> _dvonly;
    std::optional<LaunchRecord> _dvonlyRecord;
    std::optional<IngestorKernelCode> _reduce;
    std::optional<LaunchRecord> _reduceRecord;
    std::optional<IngestorKernelCode> _tailzero;
    std::optional<LaunchRecord> _tailzeroRecord;
    std::optional<IngestorKernelCode> _dsink;
    std::optional<LaunchRecord> _dsinkRecord;
    std::string_view _primaryLaunch;
};

/**
 * @brief The native dispatch behind one slot's UDD: reports the slot's scratch, and launches
 *        the slot's kernel; prep first uploads the seed, dkdv of a `dkdv_u2` row follows its
 *        dK-only kernel with the dV-only one, dq follows its kernel with the reduce kernel
 *        when the graph's dBias is broadcast and the tail-zero kernel when the graph pads and
 *        some gradient output is dense (native::tailzeroMaskOf).
 *
 * Launches per dispatch, each in the `sources` of its rows: `dq` carries `dq` and `tailzero`;
 * `dq_reduce` carries `dq`, `dbias_reduce` and `tailzero`, each built from its own entry;
 * `dkdv_u2` carries `dkdv` and `dvonly`; `dq_u2` carries `dq` and `tailzero`; `prep_sink` carries
 * `prep` and `dsink_reduce`; `prep` and `dkdv` carry one kernel. The plain `dq` dispatch serves
 * the rows that name no reduce kernel and refuses one that does.
 *
 * With @p SOURCES on prep the dispatch serves the sink twin rows of a graph with dSink: the
 * launches are `prep` (the twin) and `dsink_reduce`, after a memset of the workspace's dSink
 * term; the plain prep dispatch refuses a twin row and this one refuses any other. With
 * @p SOURCES on dq the dispatch is `dq_reduce`, on dkdv `dkdv_u2` (dK-only and dV-only
 * launches).
 *
 * With @p DQ_U2 (dq only) the dispatch serves the rows of `u2_role` `dq`, whose launches are
 * the V-head dQ kernel and the V-head tail-zero kernel; the standard dq dispatches refuse
 * such a row and `dq_u2` refuses any other.
 *
 * The graph-aware `.saved.v1` contract also preserves the kernel policy metadata for
 * gfx1250, including the C2 and direct handlers.
 *
 * The generic handlers, `prep_sink`, `dkdv_u2` and `dq_u2` included, can save and restore
 * launches that need no graph or policy metadata under the `.v1` contract of their dispatch
 * (FlydslSdpaBwdLaunchValues.hpp). A stage that makes more than one launch saves each under its
 * name (`prep` and `dsink_reduce`; `dkdv` and `dvonly`; `dq` with `dbias_reduce` and `tailzero`
 * as the problem needs them); every other stage saves its one kernel under the empty launch
 * name. The `prep_sink` contract also saves the sink and dSink uids; the memset of the dSink
 * term, the workspace layout and the `dsink_reduce` grid are recomputed on restore.
 */
struct C2ProducerArgs : DkdvKernargs
{
    void* partK;
    void* partV;
    auto tie() const
    {
        return std::tuple_cat(DkdvKernargs::tie(), std::tie(partK, partV));
    }
};

struct C2MergeArgs
{
    void* partK;
    void* partV;
    void* dK;
    void* dV;
    bwd::Strides strideDK;
    bwd::Strides strideDV;
    float scale;
    int32_t length;
    auto tie() const
    {
        return std::tie(partK,
                        partV,
                        dK,
                        dV,
                        strideDK.batch,
                        strideDK.head,
                        strideDK.seq,
                        strideDV.batch,
                        strideDV.head,
                        strideDV.seq,
                        scale,
                        length);
    }
};

struct C2Layout
{
    size_t partK;
    size_t partV;
    size_t bytes;
};

C2Layout c2Layout(const bwd::SdpaBwdProblem& problem,
                  const native::WorkspaceLayout& shared,
                  int64_t policy)
{
    const auto length = problem.seqLenKv;
    if(policy == FP32_WMMA_D203_POLICY)
    {
        if(problem.batch != 1 || problem.numHeads != 10 || problem.numKvHeads != 2 || length != 579
           || problem.headDimQk != 203)
        {
            native::failBadParam(ERROR_SCOPE, "FP32 head-split workspace outside contract");
        }
        const auto plane
            = static_cast<size_t>(problem.numHeads * length * problem.headDimQk) * sizeof(float);
        return {shared.scratchOffset, shared.scratchOffset + plane, 2 * plane};
    }
    const auto splits = gradientSplits(policy);
    const bool wideMqa = isFp16D256MqaSplitPolicy(policy);
    if(isD64MqaSplitPolicy(policy) || wideMqa)
    {
        const bool qualified
            = wideMqa ? problem.batch == 1 && problem.seqLenQ == 1023 && length == 1024
                      : matchesD64MqaSplitGeometry(policy, problem.batch, problem.seqLenQ, length);
        const auto width = wideMqa ? 256 : 64;
        if(!qualified || problem.numHeads != 8 || problem.numKvHeads != 1 || problem.numVHeads != 1
           || problem.headDimQk != width || problem.headDimV != width || shared.reduces)
        {
            native::failBadParam(ERROR_SCOPE, "MQA split shape outside contract");
        }
        const auto planeBytes
            = static_cast<size_t>(problem.batch * problem.numKvHeads * length * problem.headDimQk)
              * splits * sizeof(float);
        return {shared.scratchOffset, shared.scratchOffset + planeBytes, 2 * planeBytes};
    }
    const bool prefix = isPrefixPolicy(policy);
    const auto partialLength = prefix ? SELECTIVE_PREFIX_KEYS : length;
    if(length < 2048 || length > 4096 || problem.seqLenQ != length || problem.batch != 1
       || problem.numHeads < 24 || problem.numHeads > 40 || problem.numHeads % 4 != 0
       || problem.numKvHeads != 4 || problem.headDimQk != 128 || problem.headDimV != 128
       || shared.reduces || shared.scratchOffset != c2SharedBytes(length, problem.numHeads)
       || (prefix
           && (length != 2048 || problem.numHeads != (policy == SELECTIVE_PREFIX_POLICY ? 28 : 32)))
       || splits == 0
       || shared.scratchOffset + c2PartialBytes(partialLength, splits) > C2_WORKSPACE_CEILING)
    {
        native::failBadParam(ERROR_SCOPE, "C2 shape or workspace outside contract");
    }
    const auto bytes = c2PartialBytes(partialLength, splits);
    return {shared.scratchOffset, shared.scratchOffset + bytes / 2, bytes};
}

template <Slot SLOT, bool SOURCES = false, bool DQ_U2 = false, bool C2 = false, bool DIRECT = false>
class FlydslSdpaBwdSplitDispatchHandler : public IKernelDispatchHandler<Handle>,
                                          public ISlottedDispatchSerialization
{
public:
    FlydslSdpaBwdSplitDispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                                      const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
        static_assert(!DQ_U2 || (SLOT == Slot::DQ && !SOURCES), "dq_u2 is a dq dispatch");
        static_assert(!DIRECT || (SLOT != Slot::PREP && !SOURCES && !DQ_U2 && !C2));
    }

    std::set<std::string> launchNames() const override
    {
        if constexpr(C2)
        {
            return {"producer", "merge"};
        }
        if constexpr(SLOT == Slot::PREP && SOURCES)
        {
            return {std::string(PREP_LAUNCH), std::string(DSINK_REDUCE_LAUNCH)};
        }
        if constexpr(SLOT == Slot::DKDV && SOURCES)
        {
            return {std::string(DKDV_LAUNCH), std::string(DVONLY_LAUNCH)};
        }
        if constexpr(SLOT == Slot::DQ)
        {
            std::set<std::string> names{std::string(DQ_LAUNCH), std::string(TAILZERO_LAUNCH)};
            if constexpr(SOURCES)
            {
                names.insert(std::string(REDUCE_LAUNCH));
            }
            return names;
        }
        return {};
    }

    /// The scratch of this slot only; the shared region is the graph match's `ws.bytes`.
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        if constexpr(DIRECT)
        {
            return 0;
        }
        if constexpr(C2)
        {
            std::optional<PitchRepack> repack;
            const auto problem = problemOf(context, repack);
            const auto policy = flydsl_sdpa::integerMetadata(kernel, "gfx1250_long_causal_bshd");
            auto shared = native::workspaceLayout(problem, requestFor(problem));
            if(repack)
            {
                shared.scratchOffset = repack->sharedBytes;
            }
            return c2Layout(problem, shared, policy.value_or(0)).bytes;
        }
        if constexpr(SLOT == Slot::DQ)
        {
            std::optional<PitchRepack> repack;
            const auto problem = problemOf(context, repack);
            const auto layout = native::workspaceLayout(problem, requestFor(problem));
            return layout.reduces ? layout.dbias.bytes : 0;
        }
        return 0;
    }

    std::string_view savedSlotName() const override
    {
        return slotName(SLOT);
    }

    size_t alignedSharedBytes(const MatchContext& context) const override
    {
        if constexpr(DIRECT)
        {
            if(!flydslSdpaBwdDirectGraphMatches(context))
            {
                refuseSlot("the saved graph does not match direct backward");
            }
            return 0;
        }
        std::optional<PitchRepack> repack;
        const auto problem = problemOf(context, repack);
        const auto bytes = repack
                               ? repack->sharedBytes
                               : native::workspaceLayout(problem, requestFor(problem)).sharedBytes;
        return alignSharedWorkspace(bytes);
    }

    serialization::SlotStagePayload captureSlot(const KernelDefinition& kernel,
                                                const PreparedDispatch& prepared,
                                                size_t scratchBytes) const override
    {
        const auto& split = dynamic_cast<const PreparedFlydslSdpaBwdSplit&>(prepared);
        serialization::SlotStagePayload stage;
        stage.name = slotName(SLOT);
        stage.kernelId = kernel.kernelId;
        stage.scratchBytes = scratchBytes;
        stage.dispatch = {savedDispatchSymbol(), kernel.metadata};
        const auto save = [&](std::string_view name, const IngestorKernelCode& code) {
            const auto& source
                = name.empty() ? kernel.source : kernel.sources.at(std::string(name));
            if(!serialization::isSerializableSourceKind(source.kind))
            {
                serialization::refuseIngestorPlanSave(
                    serialization::IngestorPlanRefusal::INCOMPATIBLE,
                    "slot " + stage.name + " has an unsupported source");
            }
            auto object = code.readCodeObject();
            stage.launches.emplace_back(name,
                                        SavedKernelCode{kernel.kernelId,
                                                        source.kind,
                                                        std::move(object.symbol),
                                                        std::move(object.target),
                                                        std::move(object.sha256),
                                                        source.signature,
                                                        std::move(object.bytes),
                                                        std::string(name)});
        };
        if constexpr(C2)
        {
            save("producer", split.kernelCode());
            save("merge", *split.reduceCode());
        }
        else
        {
            save(primaryLaunchName(), split.kernelCode());
            if(split.dvonlyCode())
            {
                save(DVONLY_LAUNCH, *split.dvonlyCode());
            }
            if(split.reduceCode())
            {
                save(REDUCE_LAUNCH, *split.reduceCode());
            }
            if(split.tailzeroCode())
            {
                save(TAILZERO_LAUNCH, *split.tailzeroCode());
            }
            if(split.dsinkCode())
            {
                save(DSINK_REDUCE_LAUNCH, *split.dsinkCode());
            }
        }
        return stage;
    }

    std::unique_ptr<PreparedDispatch>
        restoreSlot(const MatchContext& context,
                    serialization::SlotStagePayload stage) const override
    {
        if(stage.dispatch.dispatchSymbol != savedDispatchSymbol())
        {
            refuseSlot("the saved slot dispatch contract is not supported");
        }
        auto bound = matchSplitGraph(context, DIRECT);
        if(!bound)
        {
            refuseSlot("the saved graph does not match split backward");
        }
        KernelDefinition kernel;
        kernel.kernelId = stage.kernelId;
        kernel.name = "saved " + stage.name;
        kernel.metadata = std::move(stage.dispatch.values);
        for(const auto& [name, object] : stage.launches)
        {
            if(name.empty() && !primaryLaunchName().empty())
            {
                refuseSlot("unexpected unnamed slot launch");
            }
            KernelSource source;
            source.kind = object.sourceKind;
            source.symbol = object.symbol;
            source.signature = object.recordedSignature;
            if(name.empty())
            {
                kernel.source = std::move(source);
            }
            else
            {
                kernel.sources.emplace(name, std::move(source));
            }
        }
        if(!flydslSdpaBwdSplitKernelMatches<SLOT>(context, *bound, kernel)
           || workspaceBytes(context, *bound, kernel) != stage.scratchBytes)
        {
            refuseSlot("the saved slot metadata or scratch does not match the graph");
        }
        auto prepared = prepareImpl(context, *bound, kernel, &stage);
        if(std::any_of(stage.launches.begin(), stage.launches.end(), [](const auto& launch) {
               return !launch.second.codeObject.empty();
           }))
        {
            refuseSlot("the saved slot contains an unconsumed launch");
        }
        return prepared;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        return prepareImpl(context, bound, kernel, nullptr);
    }

private:
    static std::string_view primaryLaunchName()
    {
        if constexpr(C2)
        {
            return "producer";
        }
        else if constexpr(SLOT == Slot::DQ)
        {
            return DQ_LAUNCH;
        }
        else if constexpr((SLOT == Slot::DKDV || SLOT == Slot::PREP) && SOURCES)
        {
            return SLOT == Slot::PREP ? PREP_LAUNCH : DKDV_LAUNCH;
        }
        return {};
    }

public:
    static std::string savedDispatchSymbol()
    {
        if constexpr(DIRECT)
        {
            return std::string(SLOT == Slot::DKDV ? DIRECT_DKDV_SYMBOL : DIRECT_DQ_SYMBOL)
                   + ".saved.v1";
        }
        const std::string_view dispatch
            = C2                   ? "hipkernel.flydsl_sdpa_bwd_split.dkdv_c2.dispatch"
              : SLOT == Slot::PREP ? (SOURCES ? PREP_SINK_DISPATCH_SYMBOL : PREP_DISPATCH_SYMBOL)
              : SLOT == Slot::DKDV ? (SOURCES ? DKDV_U2_DISPATCH_SYMBOL : DKDV_DISPATCH_SYMBOL)
              : SOURCES            ? DQ_REDUCE_DISPATCH_SYMBOL
              : DQ_U2              ? DQ_U2_DISPATCH_SYMBOL
                                   : DQ_DISPATCH_SYMBOL;
        return std::string(dispatch) + ".saved.v1";
    }

private:
    [[noreturn]] static void refuseSlot(const char* reason)
    {
        serialization::refuseIngestorPlan(serialization::IngestorPlanRefusal::INCOMPATIBLE, reason);
    }

    std::unique_ptr<PreparedDispatch> prepareImpl(const MatchContext& context,
                                                  const BoundTokens& bound,
                                                  const KernelDefinition& kernel,
                                                  serialization::SlotStagePayload* saved) const
    {
        const auto codeFor = [&](std::string_view name,
                                 const KernelDefinition& source,
                                 const std::vector<KernelArgument>& signature) {
            if(saved == nullptr)
            {
                const compilation::KernelCompileOptions options(
                    context.deviceProperties.gcnArchName);
                return buildIngestorKernelCode(
                    _kernelCompiler, _kpackLoader, context, source, options, signature);
            }
            const auto found
                = std::find_if(saved->launches.begin(),
                               saved->launches.end(),
                               [name](const auto& item) { return item.first == name; });
            if(found == saved->launches.end() || found->second.codeObject.empty())
            {
                refuseSlot("the saved slot is missing a required launch");
            }
            auto object = std::move(found->second);
            found->second.codeObject.clear();
            requireSignatureMatch(object.recordedSignature, signature, object.symbol, kernel.name);
            return IngestorKernelCode::fromSavedKernelCode(
                std::move(object), kernel.name, context.deviceId);
        };
        if constexpr(DIRECT)
        {
            if(!flydslSdpaBwdSplitKernelMatches<SLOT>(context, bound, kernel))
            {
                native::failBadParam(ERROR_SCOPE, "direct backward invocation outside contract");
            }
        }
        auto plan = planFor(SLOT, context, bound, kernel);
        if constexpr(C2)
        {
            const auto row = readRow(kernel, SLOT);
            const auto policy
                = flydsl_sdpa::integerMetadata(kernel, "gfx1250_long_causal_bshd").value_or(0);
            const bool fp32HeadSplit = policy == FP32_WMMA_D203_POLICY;
            const auto splits
                = fp32HeadSplit ? FP32_WMMA_D203_HEADS_PER_KV : gradientSplits(policy);
            const bool d64 = isD64MqaSplitPolicy(policy);
            const bool wide = isFp16D256MqaSplitPolicy(policy);
            const bool mqa = d64 || wide;
            if(!flydslSdpaBwdSplitKernelMatches<SLOT>(context, bound, kernel) || !row || splits == 0
               || row->blockQ != (wide ? 16 : 32)
               || row->blockKv != (mqa || fp32HeadSplit ? 32 : 64)
               || plan.blockThreads
                      != (fp32HeadSplit ? 64
                          : d64         ? 128
                                        : 256)
               || (!d64 && plan.grid.z != 1) || (!fp32HeadSplit && plan.repack) || plan.u2)
            {
                native::failBadParam(ERROR_SCOPE, "C2 invocation outside contract");
            }
            const auto layout = c2Layout(plan.problem, plan.workspace, policy);
            const auto prefixTiles = isPrefixPolicy(policy) ? SELECTIVE_PREFIX_KEYS / 64 : 0;
            plan.prefixKeys = prefixTiles * 64;
            plan.c2PartK = layout.partK;
            plan.c2PartV = layout.partV;
            plan.c2Bytes = layout.bytes;
            plan.c2NeedsClear = !mqa && !fp32HeadSplit && prefixTiles == 0;
            plan.fp32HeadSplit = fp32HeadSplit;
            const auto producerKernel = launchKernelDefinition(kernel, "producer");
            auto producer = codeFor("producer",
                                    producerKernel,
                                    fp32HeadSplit ? native::signatureOf<DkdvKernargs>()
                                                  : native::signatureOf<C2ProducerArgs>());
            producer.setBlockSize(plan.blockThreads, 1, 1);
            producer.setGridSize(fp32HeadSplit ? plan.grid.x * FP32_WMMA_D203_CHANNELS
                                               : plan.grid.x + static_cast<unsigned>(prefixTiles),
                                 plan.grid.y,
                                 prefixTiles ? 1 : plan.grid.z * splits);
            const auto mergeKernel = launchKernelDefinition(kernel, "merge");
            auto merge = codeFor("merge",
                                 mergeKernel,
                                 native::signatureOf<C2MergeArgs>());
            merge.setBlockSize(128, 1, 1);
            const auto mergeRows = fp32HeadSplit
                                       ? static_cast<unsigned>(
                                             (plan.problem.seqLenKv + FP32_WMMA_D203_MERGE_ROWS - 1)
                                             / FP32_WMMA_D203_MERGE_ROWS)
                                   : mqa ? (plan.grid.x + 1) / 2
                                         : plan.grid.x;
            merge.setGridSize(prefixTiles ? static_cast<unsigned>(prefixTiles) : mergeRows,
                              plan.grid.y,
                              plan.grid.z);
            return std::make_unique<PreparedFlydslSdpaBwdSplit>(
                std::move(plan),
                std::move(producer),
                LaunchRecord{producerKernel.source.kind, producerKernel.source.signature},
                std::nullopt,
                std::nullopt,
                std::move(merge),
                LaunchRecord{mergeKernel.source.kind, mergeKernel.source.signature},
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                primaryLaunchName());
        }

        // Every launch's definition is resolved, and the reduce and tail-zero launches'
        // argument lists checked, before any code object loads, so a row that lacks a launch
        // or disagrees on an ABI fails on the host whatever the state of the archive.
        [[maybe_unused]] const bool reduces = !plan.reduceSymbol.empty();
        [[maybe_unused]] const bool zeroesTails = plan.tailzeroMask != 0;
        const auto& slotSignature = signatureOfSlot(SLOT, plan.u2, plan.sink);
        std::optional<KernelDefinition> dqLaunch;
        std::optional<KernelDefinition> dkLaunch;
        std::optional<KernelDefinition> dvonlyKernel;
        std::optional<KernelDefinition> reduceKernel;
        std::optional<KernelDefinition> tailzeroKernel;
        std::optional<KernelDefinition> prepLaunch;
        std::optional<KernelDefinition> dsinkKernel;
        if constexpr(SLOT == Slot::PREP)
        {
            // A twin row is launched by the `prep_sink` dispatch and no other.
            if(plan.sink != SOURCES)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "kernel '" + kernel.name + "' has sink "
                                         + (plan.sink ? "1" : "0") + " but is dispatched by the "
                                         + (SOURCES ? "prep_sink" : "prep") + " handler");
            }
            if constexpr(SOURCES)
            {
                prepLaunch = launchKernelDefinition(kernel, std::string(PREP_LAUNCH));
                dsinkKernel = launchKernelDefinition(kernel, std::string(DSINK_REDUCE_LAUNCH));
                requireSignatureMatch(dsinkKernel->source.signature,
                                      dsinkReduceSignature(),
                                      dsinkKernel->source.symbol,
                                      describeDescriptor("kernel", kernel.name, kernel.kernelId));
            }
        }
        if constexpr(SLOT == Slot::DKDV)
        {
            // A row serves V heads of its own exactly when its pack's dispatch launches both
            // objects.
            if(plan.u2 != SOURCES)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "kernel '" + kernel.name + "' has u2_role "
                                         + (plan.u2 ? "dk" : "none") + " but is dispatched by the "
                                         + (SOURCES ? "dkdv_u2" : "dkdv") + " handler");
            }
            if constexpr(SOURCES)
            {
                dkLaunch = launchKernelDefinition(kernel, std::string(DKDV_LAUNCH));
                dvonlyKernel = launchKernelDefinition(kernel, std::string(DVONLY_LAUNCH));
                for(const auto* launch : {&*dkLaunch, &*dvonlyKernel})
                {
                    requireSignatureMatch(
                        launch->source.signature,
                        slotSignature,
                        launch->source.symbol,
                        describeDescriptor("kernel", kernel.name, kernel.kernelId));
                }
            }
        }
        if constexpr(SLOT == Slot::DQ)
        {
            if(plan.u2 != DQ_U2)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "kernel '" + kernel.name + "' has u2_role "
                                         + (plan.u2 ? "dq" : "none") + " but is dispatched by the "
                                         + (DQ_U2 ? "dq_u2" : "dq") + " handler");
            }
            dqLaunch = launchKernelDefinition(kernel, std::string(DQ_LAUNCH));
            if constexpr(SOURCES)
            {
                if(reduces)
                {
                    reduceKernel = launchKernelDefinition(kernel, std::string(REDUCE_LAUNCH));
                    requireSignatureMatch(
                        reduceKernel->source.signature,
                        native::reduceSignature(),
                        reduceKernel->source.symbol,
                        describeDescriptor("kernel", kernel.name, kernel.kernelId));
                }
            }
            else if(reduces)
            {
                native::failBadParam(ERROR_SCOPE,
                                     "kernel '" + kernel.name + "' names the reduce kernel '"
                                         + plan.reduceSymbol
                                         + "' but is dispatched by the dq handler, which "
                                         + "launches no reduce: the dq_reduce handler does");
            }
            if(zeroesTails)
            {
                tailzeroKernel = launchKernelDefinition(kernel, std::string(TAILZERO_LAUNCH));
                requireSignatureMatch(tailzeroKernel->source.signature,
                                      plan.u2 ? native::tailzeroHvSignature()
                                              : native::tailzeroSignature(),
                                      tailzeroKernel->source.symbol,
                                      describeDescriptor("kernel", kernel.name, kernel.kernelId));
            }
        }
        const KernelDefinition* slotSource = &kernel;
        if(dqLaunch.has_value())
        {
            slotSource = &*dqLaunch;
        }
        else if(dkLaunch.has_value())
        {
            slotSource = &*dkLaunch;
        }
        else if(prepLaunch.has_value())
        {
            slotSource = &*prepLaunch;
        }
        const KernelDefinition& slotKernel = *slotSource;

        auto code = codeFor(primaryLaunchName(), slotKernel, slotSignature);
        code.setBlockSize(plan.blockThreads, 1, 1);
        code.setGridSize(plan.grid.x, plan.grid.y, plan.grid.z);
        LaunchRecord record{slotKernel.source.kind, slotKernel.source.signature};

        const auto optionalLaunch = [&](std::string_view name,
                                        const std::optional<KernelDefinition>& source,
                                        const std::vector<KernelArgument>& signature,
                                        unsigned int threads,
                                        Grid grid) {
            native::LoadedLaunch loaded;
            if(source)
            {
                loaded.code.emplace(codeFor(name, *source, signature));
                loaded.code->setBlockSize(threads, 1, 1);
                loaded.code->setGridSize(grid.x, grid.y, grid.z);
                loaded.record = LaunchRecord{source->source.kind, source->source.signature};
            }
            return loaded;
        };
        // The dV-only object uses the dK-only object's block, but runs over the V heads.
        auto dvonly = optionalLaunch(
            DVONLY_LAUNCH, dvonlyKernel, slotSignature, plan.blockThreads, plan.dvonlyGrid);
        auto reduce = optionalLaunch(REDUCE_LAUNCH,
                                     reduceKernel,
                                     native::reduceSignature(),
                                     native::REDUCE_THREADS,
                                     {plan.reduceGrid.x, plan.reduceGrid.y, 1});
        auto tailzero = optionalLaunch(
            TAILZERO_LAUNCH,
            tailzeroKernel,
            plan.u2 ? native::tailzeroHvSignature() : native::tailzeroSignature(),
            native::TAILZERO_THREADS,
            {plan.tailzeroGrid.x, plan.tailzeroGrid.y, 1});
        auto dsink = optionalLaunch(DSINK_REDUCE_LAUNCH,
                                    dsinkKernel,
                                    dsinkReduceSignature(),
                                    DSINK_REDUCE_THREADS,
                                    plan.dsinkGrid);
        return std::make_unique<PreparedFlydslSdpaBwdSplit>(std::move(plan),
                                                            std::move(code),
                                                            std::move(record),
                                                            std::move(dvonly.code),
                                                            std::move(dvonly.record),
                                                            std::move(reduce.code),
                                                            std::move(reduce.record),
                                                            std::move(tailzero.code),
                                                            std::move(tailzero.record),
                                                            std::move(dsink.code),
                                                            std::move(dsink.record),
                                                            primaryLaunchName());
    }

public:
    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& preparedSplit = dynamic_cast<const PreparedFlydslSdpaBwdSplit&>(prepared);
        const auto arguments
            = launchArguments(preparedSplit.plan(), deviceBuffers, numDeviceBuffers, workspace);
        const auto stream = handle.getStream();
#if defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
        if constexpr(SLOT == Slot::PREP)
        {
            const auto& plan = preparedSplit.plan();
            if(plan.repack)
            {
                launchPitchCopy(*plan.repack,
                                plan.uids,
                                deviceBuffers,
                                numDeviceBuffers,
                                workspace,
                                stream,
                                true);
            }
        }
#endif
        if constexpr(C2)
        {
            const auto& plan = preparedSplit.plan();
            const auto& d = std::get<DkdvKernargs>(arguments.kernel);
            auto* partK = static_cast<char*>(workspace) + plan.c2PartK;
            auto* partV = static_cast<char*>(workspace) + plan.c2PartV;
            // Prefix and D64 MQA producers overwrite every partial consumed by their merge.
            if(plan.c2NeedsClear && hipMemsetAsync(partK, 0, plan.c2Bytes, stream) != hipSuccess)
            {
                native::failBadParam(ERROR_SCOPE, "C2 workspace initialization failed");
            }
            const auto launch = [&](const auto&... args) {
                preparedSplit.kernelForStream(stream).launch(stream, args...);
            };
            if(plan.fp32HeadSplit)
            {
                auto producer = d;
                producer.dK = partK;
                producer.dV = partV;
                const auto dim = plan.problem.headDimQk;
                const auto pitch = plan.problem.seqLenKv * dim;
                producer.strideDK = {plan.problem.numHeads * pitch, pitch, dim};
                producer.strideDV = producer.strideDK;
                std::apply(launch, producer.tie());
            }
            else
            {
                std::apply(launch, C2ProducerArgs{d, partK, partV}.tie());
            }
            const C2MergeArgs merge{partK,
                                    partV,
                                    d.dK,
                                    d.dV,
                                    d.strideDK,
                                    d.strideDV,
                                    plan.fp32HeadSplit ? 1.0F : d.smScale,
                                    plan.prefixKeys ? plan.prefixKeys : d.maxSeqlenK};
            std::apply(
                [&](const auto&... args) {
                    preparedSplit.reduceForStream(stream).launch(stream, args...);
                },
                merge.tie());
            return;
        }

        if(arguments.seedUpload.has_value())
        {
            native::uploadSeed(*arguments.seedUpload, workspace, stream);
        }
        // The twin accumulates into the dSink term, so it starts at zero.
        if(arguments.dsink.has_value())
        {
            native::zeroSinkterm(preparedSplit.plan().workspace, workspace, stream);
        }
        // Changing an argument list means changing its struct with it: the signature the
        // descriptor is checked against is read from the same tie().
        const auto launchKernel = [&](compilation::IRunnableKernel& kernel) {
            std::visit(
                [&](const auto& kernargs) {
                    std::apply([&](const auto&... argument) { kernel.launch(stream, argument...); },
                               kernargs.tie());
                },
                arguments.kernel);
        };
        launchKernel(preparedSplit.kernelForStream(stream));
        if constexpr(SLOT == Slot::DKDV && !SOURCES)
        {
            const auto& plan = preparedSplit.plan();
            if(plan.kvTailBytes != 0)
            {
                const auto& d = std::get<DkdvKernargs>(arguments.kernel);
                for(void* output : {d.dK, d.dV})
                {
                    if(hipMemsetAsync(static_cast<char*>(output) + plan.kvTailOffset,
                                      0,
                                      plan.kvTailBytes,
                                      stream)
                       != hipSuccess)
                    {
                        native::failBadParam(ERROR_SCOPE, "zeroing the invisible KV suffix failed");
                    }
                }
            }
        }
        if(arguments.dsink.has_value())
        {
            std::apply(
                [&](const auto&... argument) {
                    preparedSplit.dsinkForStream(stream).launch(stream, argument...);
                },
                arguments.dsink->tie());
        }
        // A `dkdv_u2` row: the dV-only launch follows the dK-only one with the same arguments.
        if(preparedSplit.hasDvonly())
        {
            launchKernel(preparedSplit.dvonlyForStream(stream));
        }
        if(arguments.reduce.has_value())
        {
            std::apply(
                [&](const auto&... argument) {
                    preparedSplit.reduceForStream(stream).launch(stream, argument...);
                },
                arguments.reduce->tie());
        }
        if(arguments.tailzero.has_value())
        {
            std::apply(
                [&](const auto&... argument) {
                    preparedSplit.tailzeroForStream(stream).launch(stream, argument...);
                },
                arguments.tailzero->tie());
        }
        if(arguments.tailzeroHv.has_value())
        {
            std::apply(
                [&](const auto&... argument) {
                    preparedSplit.tailzeroForStream(stream).launch(stream, argument...);
                },
                arguments.tailzeroHv->tie());
        }
#if defined(HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
        if constexpr(SLOT == Slot::DQ)
        {
            const auto& plan = preparedSplit.plan();
            if(plan.repack)
            {
                launchPitchCopy(*plan.repack,
                                plan.uids,
                                deviceBuffers,
                                numDeviceBuffers,
                                workspace,
                                stream,
                                false);
            }
        }
#endif
    }

    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& prepared) const override
    {
        const auto& plan = dynamic_cast<const PreparedFlydslSdpaBwdSplit&>(prepared).plan();
        if constexpr(C2 || DIRECT)
        {
            return std::nullopt;
        }
        if(plan.requiresGraphRestore)
        {
            return std::nullopt;
        }
        if constexpr(SLOT == Slot::PREP)
        {
            const FlydslSdpaBwdPrepLaunchInputs launch{
                plan.problem, plan.uids, plan.scalars, plan.tile, plan.gridName};
            if constexpr(SOURCES)
            {
                return SavedLaunchInputs{
                    std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V1),
                    flydslSdpaBwdPrepSinkLaunchValues(launch)};
            }
            else
            {
                return SavedLaunchInputs{std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_DISPATCH_SYMBOL_V1),
                                         flydslSdpaBwdPrepLaunchValues(launch)};
            }
        }
        else if constexpr(SLOT == Slot::DKDV)
        {
            return SavedLaunchInputs{
                std::string(SOURCES ? FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_DISPATCH_SYMBOL_V1
                                    : FLYDSL_SDPA_BWD_SPLIT_DKDV_DISPATCH_SYMBOL_V1),
                flydslSdpaBwdDkdvLaunchValues(FlydslSdpaBwdDkdvLaunchInputs{plan.problem,
                                                                            plan.uids,
                                                                            plan.scalars,
                                                                            plan.tile,
                                                                            plan.blockThreads,
                                                                            plan.blockKv,
                                                                            plan.gridName})};
        }
        else
        {
            const std::string_view contract = [] {
                if constexpr(DQ_U2)
                {
                    return FLYDSL_SDPA_BWD_SPLIT_DQ_U2_DISPATCH_SYMBOL_V1;
                }
                else if constexpr(SOURCES)
                {
                    return FLYDSL_SDPA_BWD_SPLIT_DQ_REDUCE_DISPATCH_SYMBOL_V1;
                }
                else
                {
                    return FLYDSL_SDPA_BWD_SPLIT_DQ_DISPATCH_SYMBOL_V1;
                }
            }();
            return SavedLaunchInputs{
                std::string(contract),
                flydslSdpaBwdDqLaunchValues(FlydslSdpaBwdDqLaunchInputs{plan.problem,
                                                                        plan.uids,
                                                                        plan.scalars,
                                                                        plan.tile,
                                                                        plan.blockThreads,
                                                                        plan.blockM,
                                                                        plan.gridName})};
        }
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
    /// not the one this handler launches (the reduce kernel's is native::reduceSignature(), the
    /// tail-zero kernel's the V-head variant's for `dq_u2`, the `dsink_reduce` kernel's
    /// dsinkReduceSignature() and the `prep` kernel's the sink twin's for `prep_sink`); a
    /// dispatch name of another contract; an extra, missing or mistyped launch value; a value
    /// out of range or a problem that cannot be launched, `prep_sink` with a problem that has
    /// no dSink included; a set of launch names that is not the set the recomputed problem
    /// implies (the one unnamed launch without a dV-only, reduce, tail-zero or dSink reduce
    /// launch, otherwise `prep` with `dsink_reduce`, `dkdv` with `dvonly`, or `dq` with
    /// `dbias_reduce` and `tailzero` as the problem needs them); and code the driver refuses.
    std::unique_ptr<PreparedDispatch> restoreLaunches(const SavedLaunchInputs& inputs,
                                                      std::vector<SavedKernelCode> codes,
                                                      int deviceOrdinal) const override
    {
        if constexpr(C2 || DIRECT)
        {
            detail::refuseBwdRestore(inputs, "the dispatch requires a graph-aware slot plan");
        }
        const auto primaryName = primaryLaunchName();
        const native::LaunchNames names{
            primaryName, DVONLY_LAUNCH, REDUCE_LAUNCH, TAILZERO_LAUNCH, DSINK_REDUCE_LAUNCH};
        native::requireSavedSignatures(inputs,
                                       codes,
                                       names,
                                       signatureOfSlot(SLOT, IS_U2, IS_SINK_TWIN),
                                       DQ_U2 ? native::tailzeroHvSignature()
                                             : native::tailzeroSignature(),
                                       IS_SINK_TWIN ? &dsinkReduceSignature() : nullptr);

        auto plan = restoredPlan<SLOT, SOURCES, DQ_U2>(inputs);

        // The launches the problem implies, by name.
        const bool dvonly = SLOT == Slot::DKDV && plan.u2;
        const bool reduces = SLOT == Slot::DQ && plan.workspace.reduces;
        const bool zeroesTails = plan.tailzeroMask != 0;
        const bool dsinkReduces = plan.sink;
        const auto selected = native::selectSavedLaunches(
            inputs, codes, dvonly, reduces, zeroesTails, names, dsinkReduces);
        if(reduces)
        {
            plan.reduceSymbol = selected.reduce->symbol;
        }

        auto primary = native::loadSavedKernel(inputs, std::move(*selected.primary), deviceOrdinal);
        primary.code.setBlockSize(plan.blockThreads, 1, 1);
        primary.code.setGridSize(plan.grid.x, plan.grid.y, plan.grid.z);

        // The dV-only object runs at the dK-only object's block over the V heads.
        auto dvonlyLoaded = native::loadOptionalLaunch(inputs,
                                                       selected.dvonly,
                                                       deviceOrdinal,
                                                       plan.blockThreads,
                                                       plan.dvonlyGrid.x,
                                                       plan.dvonlyGrid.y,
                                                       plan.dvonlyGrid.z);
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
        // One block per query head, as at prepare().
        auto dsink = native::loadOptionalLaunch(inputs,
                                                selected.dsinkReduce,
                                                deviceOrdinal,
                                                DSINK_REDUCE_THREADS,
                                                plan.dsinkGrid.x,
                                                plan.dsinkGrid.y,
                                                plan.dsinkGrid.z);
        return std::make_unique<PreparedFlydslSdpaBwdSplit>(std::move(plan),
                                                            std::move(primary.code),
                                                            std::move(primary.record),
                                                            std::move(dvonlyLoaded.code),
                                                            std::move(dvonlyLoaded.record),
                                                            std::move(reduce.code),
                                                            std::move(reduce.record),
                                                            std::move(tailzero.code),
                                                            std::move(tailzero.record),
                                                            std::move(dsink.code),
                                                            std::move(dsink.record),
                                                            primaryLaunchName());
    }

    bool supportsSaving() const override
    {
        return !C2 && !DIRECT;
    }

    bool supportsSavingAllLaunches() const override
    {
        return !C2 && !DIRECT;
    }

private:
    /// The handlers whose rows serve V heads that differ from K's.
    static constexpr bool IS_U2 = (SLOT == Slot::DKDV && SOURCES) || DQ_U2;

    /// The handler whose rows are sink twins: the prep sink dispatch.
    static constexpr bool IS_SINK_TWIN = SLOT == Slot::PREP && SOURCES;

    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
};

compilation::KpackModuleCache& flydslSdpaBwdSplitKpackModuleCache()
{
    // This pack's own; see flydslSdpaCdnaKpackModuleCache().
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

/// Process-lifetime: the registry holds non-owning pointers to the handlers, which share
/// one compiler, one loader and the pack's module cache.
template <Slot SLOT, bool SOURCES = false, bool DQ_U2 = false>
const FlydslSdpaBwdSplitDispatchHandler<SLOT, SOURCES, DQ_U2>& flydslSdpaBwdSplitDispatchHandler()
{
    static const compilation::HiprtcKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(flydslSdpaBwdSplitKpackModuleCache());
    static const FlydslSdpaBwdSplitDispatchHandler<SLOT, SOURCES, DQ_U2> s_dispatchHandler(
        s_kernelCompiler, s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

bool shouldPreferQualifiedGfx1250SplitBackward(const MatchContext& context,
                                               const std::vector<DescriptorSet>& sets)
{
    const auto bound = flydslSdpaBwdSplitGraphMatches(context);
    const auto facts = bound ? readFacts(*bound) : std::nullopt;
    if(!facts)
    {
        return false;
    }
    const bool wide = matchesQualifiedD256(context, *facts, D256Schedule::WideProducer);
    const auto width = facts->headDimQk;
    const bool fp32 = (width == 32 || width == 64 || (width == 128 && facts->seqLenQ != 512))
                      && matchesFp32Wmma(context, *facts, width);
    if(!wide && !fp32
       && (facts->batch != 2 || facts->numHeads != 64 || facts->numKvHeads != 8
           || facts->seqLenQ != 32768 || !matchesRelayBshd(context, *facts, true)))
    {
        return false;
    }
    bool producer = false;
    bool dq = !wide && !fp32;
    for(const auto& set : sets)
    {
        if(set.engine.name != "hipkernel:flydsl_sdpa_bwd_split")
        {
            continue;
        }
        for(const auto& slot : set.slots)
        {
            const bool isProducer = slot.name == "dkdv";
            if((!isProducer && slot.name != "dq") || (isProducer ? producer : dq))
            {
                continue;
            }
            const int64_t fixedWmma = width == 32 ? 1002 : (width == 64 ? 1000 : 1001);
            const int64_t expected = fp32 ? fixedWmma + (facts->seqLenQ == 512 ? 0 : 10)
                                          : (isProducer ? (wide ? 19 : 18) : 16);
            for(const auto& pack : slot.packs)
            {
                const auto matches = [&](const auto& row) {
                    const auto entry = row.metadata.find("gfx1250_long_causal_bshd");
                    const auto* policy = entry == row.metadata.end()
                                             ? nullptr
                                             : std::get_if<int64_t>(&entry->second);
                    const auto& arch = row.arch.empty() ? pack.arch : row.arch;
                    return policy && *policy == expected
                           && std::find(arch.begin(), arch.end(), "gfx1250") != arch.end();
                };
                if(std::any_of(pack.kernels.begin(), pack.kernels.end(), matches))
                {
                    (isProducer ? producer : dq) = true;
                    if(producer && dq)
                    {
                        return true;
                    }
                    break;
                }
            }
        }
    }
    return false;
}

void resetFlydslSdpaBwdSplitModuleCache()
{
    flydslSdpaBwdSplitKpackModuleCache().clear();
}

namespace
{
constexpr std::string_view Q1_SCOPE = "flydsl_sdpa_bwd_decode";

struct Q1Problem
{
    int64_t batch;
    int64_t heads;
    int64_t kvHeads;
    int64_t keys;
    int64_t width;
    float scale;
    data_objects::DataType dtype;
    bool causal;
    bool padded;
    std::array<int64_t, 11> uids;
    std::array<size_t, 11> bytes;
};

std::optional<Q1Problem> matchQ1(const MatchContext& context)
{
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || context.deviceProperties.warpSize != 32 || context.graph.nodeCount() != 1)
    {
        return std::nullopt;
    }
    auto options = bwd::SPLIT_MATCH_OPTIONS;
    options.acceptUnalignedDataStrides = true;
    options.acceptDsink = false; // Q1 decode has no sink reduction.
    const auto matched = bwd::matchSdpaBackward(context, options);
    const auto* p = std::get_if<bwd::SdpaBwdProblem>(&matched);
    if(!p || p->seqLenQ != 1 || p->seqLenKv > 32768 || p->numHeads > 128
       || p->numKvHeads != p->numVHeads || p->headDimQk != p->headDimV || p->ragged.any()
       || p->dropoutP != 0.0F || p->biasUid != bwd::NO_UID || p->dbiasUid != bwd::NO_UID
       || p->scaleSource != bwd::ScaleSource::VALUE)
    {
        return std::nullopt;
    }
    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<data_objects::SdpaBackwardAttributes>();
    const auto h = p->numHeads;
    const auto k = p->numKvHeads;
    const auto s = p->seqLenKv;
    const auto d = p->headDimQk;
    const bool padded = p->paddingMask && d <= 128;
    const bool bf16 = p->dtype == data_objects::DataType::BFLOAT16;
    const bool causal = a.causal_mask() || a.right_bound().value_or(bwd::NO_WINDOW) == 0;
    if(padded)
    {
        if((!bf16 && p->dtype != data_objects::DataType::HALF) || p->batch != 4 || h != 9 || k != h
           || s != 147 || !p->paddingMask || a.alibi_mask() || a.causal_mask_bottom_right()
           || a.diagonal_alignment() != data_objects::DiagonalAlignment::TOP_LEFT
           || a.left_bound().value_or(bwd::NO_WINDOW) != bwd::NO_WINDOW
           || a.right_bound().value_or(causal ? 0 : bwd::NO_WINDOW)
                  != (causal ? 0 : bwd::NO_WINDOW))
        {
            return std::nullopt;
        }
        for(const auto uid : {p->seqLenQUid, p->seqLenKvUid})
        {
            const auto* length = sdpa_graph::findTensor(context, uid);
            if(!length || !length->strides() || length->strides()->size() != 4
               || length->strides()->Get(0) != 1)
            {
                return std::nullopt;
            }
        }
    }
    else if(!bf16 || p->batch != 1 || (d != 128 && d != 256) || p->masked || p->paddingMask)
    {
        return std::nullopt;
    }
    const std::array<int64_t, 4> query{h * d, d, h * d, 1};
    const std::array<int64_t, 4> key{k * s * d, d, k * d, 1};
    const std::array<int64_t, 4> stats{h, 1, 1, 1};
    const auto qBytes = static_cast<size_t>(p->batch * h * d * p->elementBytes);
    const auto kBytes = static_cast<size_t>(p->batch * k * s * d * p->elementBytes);
    const auto lengthBytes = static_cast<size_t>(p->batch) * sizeof(int32_t);
    Q1Problem problem{p->batch,
                      h,
                      k,
                      s,
                      d,
                      p->scaleValue,
                      p->dtype,
                      causal,
                      padded,
                      {a.q_tensor_uid(),
                       a.k_tensor_uid(),
                       a.v_tensor_uid(),
                       a.o_tensor_uid(),
                       a.do_tensor_uid(),
                       a.stats_tensor_uid(),
                       a.dk_tensor_uid(),
                       a.dv_tensor_uid(),
                       a.dq_tensor_uid(),
                       p->seqLenQUid,
                       p->seqLenKvUid},
                      {qBytes,
                       kBytes,
                       kBytes,
                       qBytes,
                       qBytes,
                       static_cast<size_t>(p->batch * h) * sizeof(float),
                       kBytes,
                       kBytes,
                       qBytes,
                       lengthBytes,
                       lengthBytes}};
    for(size_t i = 0; i < 9; ++i)
    {
        const auto* t = sdpa_graph::findTensor(context, problem.uids[i]);
        const auto* strides = t ? t->strides() : nullptr;
        const auto& expected
            = i == 5 ? stats : (i == 1 || i == 2 || i == 6 || i == 7 ? key : query);
        if(!strides
           || !std::equal(strides->begin(), strides->end(), expected.begin(), expected.end()))
        {
            return std::nullopt;
        }
    }
    return problem;
}

struct Q1Geometry
{
    unsigned tiles;
    unsigned producerThreads;
    size_t bytes;
    bool runtimeWidth = false;
};

std::optional<Q1Geometry> matchQ1Kernel(const Q1Problem& p, const KernelDefinition& kernel)
{
    const auto get = [&](std::string_view name) {
        return flydsl_sdpa::integerMetadata(kernel, name).value_or(-1);
    };
    const auto tiles = get("tiles");
    const auto threads = get("producer_threads");
    const auto width = get("width");
    if(get("heads_q") != p.heads || get("heads_kv") != p.kvHeads || get("keys") != p.keys)
    {
        return std::nullopt;
    }
    if(p.padded)
    {
        const auto dtype = p.dtype == data_objects::DataType::HALF ? "f16" : "bf16";
        const auto pitch = ((p.width + 31) / 32) * 32;
        const bool runtimeWidth = width == -pitch;
        if((!runtimeWidth && (width != p.width || (width != 59 && width != 111)))
           || flydsl_sdpa::stringMetadata(kernel, "dtype") != dtype
           || get("causal") != static_cast<int64_t>(p.causal) || threads != 128
           || tiles != (p.causal ? 10 : 37) || get("streamed_q") != 0)
        {
            return std::nullopt;
        }
        return Q1Geometry{static_cast<unsigned>(tiles),
                          128U,
                          static_cast<size_t>(p.batch * p.heads * tiles * pitch) * sizeof(float),
                          runtimeWidth};
    }
    if(width != p.width || tiles < 16 || tiles > 2048 || tiles % 16 != 0 || p.keys % tiles != 0
       || (threads != 64 && threads != 128 && threads != 256)
       || (p.keys / tiles) % (threads / 32) != 0)
    {
        return std::nullopt;
    }
    return Q1Geometry{static_cast<unsigned>(tiles),
                      static_cast<unsigned>(threads),
                      static_cast<size_t>(p.heads * tiles * p.width) * sizeof(float)};
}

std::optional<BoundTokens> q1GraphMatches(const MatchContext& context)
{
    return matchQ1(context) ? std::optional<BoundTokens>(BoundTokens{}) : std::nullopt;
}

bool q1KernelMatches(const MatchContext& context,
                     const BoundTokens&,
                     const KernelDefinition& kernel)
{
    const auto p = matchQ1(context);
    return p && matchQ1Kernel(*p, kernel).has_value();
}

double q1Score(const MatchContext&, const BoundTokens&, const KernelDefinition& kernel)
{
    return static_cast<double>(kernel.priority);
}

struct Q1Prepared final : PreparedDispatch
{
    Q1Prepared(Q1Problem p,
               size_t bytes,
               bool runtimeWidth_,
               DeviceId device,
               IngestorKernelCode producer,
               IngestorKernelCode merge)
        : problem(p)
        , workspaceBytes(bytes)
        , runtimeWidth(runtimeWidth_)
        , deviceId(device)
        , producerCode(std::move(producer))
        , mergeCode(std::move(merge))
        , producerKernel(producerCode.kernelFor(device))
        , mergeKernel(mergeCode.kernelFor(device))
    {
    }
    Q1Problem problem;
    size_t workspaceBytes;
    bool runtimeWidth;
    DeviceId deviceId;
    IngestorKernelCode producerCode;
    IngestorKernelCode mergeCode;
    const compilation::IRunnableKernel& producerKernel;
    const compilation::IRunnableKernel& mergeKernel;
};

class Q1Dispatch final : public IKernelDispatchHandler<Handle>, public ISlottedDispatchSerialization
{
public:
    explicit Q1Dispatch(compilation::KpackModuleCache& cache)
        : _loader(cache)
    {
    }

    std::set<std::string> launchNames() const override
    {
        return {"producer", "merge"};
    }

    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens&,
                          const KernelDefinition& kernel) const override
    {
        const auto p = matchQ1(context);
        const auto g = p ? matchQ1Kernel(*p, kernel) : std::nullopt;
        if(!g)
        {
            native::failBadParam(Q1_SCOPE, "incompatible decode geometry");
        }
        return g->bytes;
    }

    std::string_view savedSlotName() const override
    {
        return SDPA_BWD_DECODE_SLOT;
    }

    size_t alignedSharedBytes(const MatchContext&) const override
    {
        return 0;
    }

    static constexpr auto SAVED_DISPATCH = "hipkernel.flydsl_sdpa_bwd_decode.dispatch.saved.v1";

    serialization::SlotStagePayload captureSlot(const KernelDefinition& kernel,
                                                const PreparedDispatch& prepared,
                                                size_t scratchBytes) const override
    {
        const auto& plan = dynamic_cast<const Q1Prepared&>(prepared);
        serialization::SlotStagePayload stage;
        stage.name = savedSlotName();
        stage.kernelId = kernel.kernelId;
        stage.scratchBytes = scratchBytes;
        stage.dispatch = {SAVED_DISPATCH, kernel.metadata};
        const auto save = [&](const char* name, const IngestorKernelCode& code) {
            const auto& source = kernel.sources.at(name);
            if(!serialization::isSerializableSourceKind(source.kind))
            {
                serialization::refuseIngestorPlanSave(
                    serialization::IngestorPlanRefusal::INCOMPATIBLE,
                    "backward decode has an unsupported source");
            }
            auto object = code.readCodeObject();
            stage.launches.emplace_back(name,
                                        SavedKernelCode{kernel.kernelId,
                                                        source.kind,
                                                        std::move(object.symbol),
                                                        std::move(object.target),
                                                        std::move(object.sha256),
                                                        source.signature,
                                                        std::move(object.bytes),
                                                        name});
        };
        save("producer", plan.producerCode);
        save("merge", plan.mergeCode);
        return stage;
    }

    std::unique_ptr<PreparedDispatch>
        restoreSlot(const MatchContext& context,
                    serialization::SlotStagePayload stage) const override
    {
        const auto p = matchQ1(context);
        KernelDefinition kernel;
        kernel.kernelId = stage.kernelId;
        kernel.name = "saved backward decode";
        kernel.metadata = std::move(stage.dispatch.values);
        const auto g = p ? matchQ1Kernel(*p, kernel) : std::nullopt;
        if(stage.dispatch.dispatchSymbol != SAVED_DISPATCH || !g || g->bytes != stage.scratchBytes
           || stage.launches.size() != 2 || stage.launches[0].first != "producer"
           || stage.launches[1].first != "merge")
        {
            serialization::refuseIngestorPlan(serialization::IngestorPlanRefusal::INCOMPATIBLE,
                                              "saved backward decode contract does not match");
        }
        auto& producer = stage.launches[0].second;
        auto& merge = stage.launches[1].second;
        requireSignatureMatch(producer.recordedSignature,
                              producerSignature(p->padded, g->runtimeWidth),
                              producer.symbol,
                              kernel.name);
        requireSignatureMatch(
            merge.recordedSignature, mergeSignature(g->runtimeWidth), merge.symbol, kernel.name);
        return makePlan(context,
                        *p,
                        *g,
                        IngestorKernelCode::fromSavedKernelCode(
                            std::move(producer), kernel.name, context.deviceId),
                        IngestorKernelCode::fromSavedKernelCode(
                            std::move(merge), kernel.name, context.deviceId));
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens&,
                                              const KernelDefinition& kernel) const override
    {
        const auto p = matchQ1(context);
        const auto g = p ? matchQ1Kernel(*p, kernel) : std::nullopt;
        if(!g)
        {
            native::failBadParam(Q1_SCOPE, "incompatible decode geometry");
        }
        return makePlan(context,
                        *p,
                        *g,
                        buildIngestorKernelCode(_loader,
                                                context,
                                                launchKernelDefinition(kernel, "producer"),
                                                producerSignature(p->padded, g->runtimeWidth)),
                        buildIngestorKernelCode(_loader,
                                                context,
                                                launchKernelDefinition(kernel, "merge"),
                                                mergeSignature(g->runtimeWidth)));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& dispatch,
                const hipdnnPluginDeviceBuffer_t* buffers,
                uint32_t count,
                void* workspace) const override
    {
        const auto& plan = dynamic_cast<const Q1Prepared&>(dispatch);
        const auto stream = handle.getStream();
        const auto start = reinterpret_cast<uintptr_t>(workspace);
        if(!buffers || !workspace || start % 16 != 0
           || launchDeviceOrdinal(stream) != plan.deviceId)
        {
            native::failBadParam(
                Q1_SCOPE, "buffers and aligned workspace on the prepare device are required");
        }
        std::array<void*, 11> ptr{};
        const size_t operands = plan.problem.padded ? 11 : 9;
        const auto isGradient = [](size_t i) { return i >= 6 && i <= 8; };
        for(size_t i = 0; i < operands; ++i)
        {
            ptr[i] = hipdnn_plugin_sdk::findDeviceBuffer(plan.problem.uids[i], buffers, count).ptr;
            const auto addr = reinterpret_cast<uintptr_t>(ptr[i]);
            const auto overlap = [](uintptr_t a, size_t n, uintptr_t b, size_t m) {
                return a <= b ? b - a < n : a - b < m;
            };
            const size_t alignment = i == 5 || i >= 9 ? 4 : (plan.problem.padded ? 2 : 16);
            if(!ptr[i] || addr % alignment != 0
               || overlap(start, plan.workspaceBytes, addr, plan.problem.bytes[i]))
            {
                native::failBadParam(Q1_SCOPE,
                                     "invalid operand alignment or overlapping workspace");
            }
            for(size_t j = 0; i >= 6 && j < i; ++j)
            {
                if((isGradient(i) || isGradient(j))
                   && overlap(addr,
                              plan.problem.bytes[i],
                              reinterpret_cast<uintptr_t>(ptr[j]),
                              plan.problem.bytes[j]))
                {
                    native::failBadParam(Q1_SCOPE,
                                         "gradient operands must not alias other buffers");
                }
            }
        }
        if(plan.problem.padded)
        {
            const auto launchPadded = [&](auto... dim) {
                plan.producerKernel.launch(stream,
                                           ptr[0],
                                           ptr[1],
                                           ptr[2],
                                           ptr[3],
                                           ptr[4],
                                           ptr[5],
                                           ptr[6],
                                           ptr[7],
                                           workspace,
                                           ptr[9],
                                           ptr[10],
                                           plan.problem.scale,
                                           dim...);
                plan.mergeKernel.launch(stream, workspace, ptr[8], dim...);
            };
            if(plan.runtimeWidth)
            {
                launchPadded(static_cast<int32_t>(plan.problem.width));
            }
            else
            {
                launchPadded();
            }
            return;
        }
        else
        {
            plan.producerKernel.launch(stream,
                                       ptr[0],
                                       ptr[1],
                                       ptr[2],
                                       ptr[3],
                                       ptr[4],
                                       ptr[5],
                                       ptr[6],
                                       ptr[7],
                                       workspace,
                                       plan.problem.scale);
        }
        plan.mergeKernel.launch(stream, workspace, ptr[8]);
    }

private:
    static std::vector<KernelArgument> producerSignature(bool padded, bool runtimeWidth)
    {
        const KernelArgument pointer{"global_buffer", sizeof(void*), 0, ""};
        std::vector<KernelArgument> signature;
        signature.reserve((padded ? 12U : 10U) + (runtimeWidth ? 1U : 0U));
        signature.assign(padded ? 11 : 9, pointer);
        signature.push_back({"by_value", sizeof(float), 0, ""});
        if(runtimeWidth)
        {
            signature.push_back({"by_value", sizeof(int32_t), 0, ""});
        }
        return signature;
    }

    static std::vector<KernelArgument> mergeSignature(bool runtimeWidth)
    {
        const KernelArgument pointer{"global_buffer", sizeof(void*), 0, ""};
        if(runtimeWidth)
        {
            return {pointer, pointer, {"by_value", sizeof(int32_t), 0, ""}};
        }
        return {pointer, pointer};
    }

    static std::unique_ptr<PreparedDispatch> makePlan(const MatchContext& context,
                                                      const Q1Problem& p,
                                                      const Q1Geometry& g,
                                                      IngestorKernelCode producer,
                                                      IngestorKernelCode merge)
    {
        producer.setBlockSize(g.producerThreads, 1, 1);
        producer.setGridSize(
            g.tiles, static_cast<unsigned>(p.kvHeads), static_cast<unsigned>(p.batch));
        merge.setBlockSize(128, 1, 1);
        merge.setGridSize(static_cast<unsigned>(p.batch * p.heads),
                          p.padded ? 1U : static_cast<unsigned>(p.width / 32),
                          1);
        return std::make_unique<Q1Prepared>(
            p, g.bytes, g.runtimeWidth, context.deviceId, std::move(producer), std::move(merge));
    }

    compilation::KpackKernelLoader _loader;
};
} // namespace

void registerFlydslSdpaBwdSplitSymbols(SymbolScope<Handle>& scope)
{
    static const Q1Dispatch decodeHandler(flydslSdpaBwdSplitKpackModuleCache());
    scope.add("hipkernel.flydsl_sdpa_bwd_decode.graph_match", &q1GraphMatches);
    scope.add("hipkernel.flydsl_sdpa_bwd_decode.kernel_match", &q1KernelMatches);
    scope.add("hipkernel.flydsl_sdpa_bwd_decode.score", &q1Score);
    scope.add("hipkernel.flydsl_sdpa_bwd_decode.dispatch", &decodeHandler);
    scope.add(Q1Dispatch::SAVED_DISPATCH, &decodeHandler);
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &flydslSdpaBwdSplitGraphMatches);
    scope.add(std::string(PREP_KERNEL_MATCHER_SYMBOL),
              &flydslSdpaBwdSplitKernelMatches<Slot::PREP>);
    scope.add(std::string(DKDV_KERNEL_MATCHER_SYMBOL),
              &flydslSdpaBwdSplitKernelMatches<Slot::DKDV>);
    scope.add(std::string(DQ_KERNEL_MATCHER_SYMBOL), &flydslSdpaBwdSplitKernelMatches<Slot::DQ>);
    const auto addDispatch = [&scope](std::string_view symbol, const auto& handler) {
        scope.add(std::string(symbol), &handler);
        scope.add(handler.savedDispatchSymbol(), &handler);
    };
    addDispatch(PREP_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::PREP>());
    addDispatch(PREP_SINK_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::PREP, true>());
    addDispatch(DKDV_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::DKDV>());
    static const compilation::HiprtcKernelCompiler c2Compiler;
    static const compilation::KpackKernelLoader c2Loader(flydslSdpaBwdSplitKpackModuleCache());
    static const FlydslSdpaBwdSplitDispatchHandler<Slot::DKDV, false, false, true> c2Handler(
        c2Compiler, c2Loader);
    addDispatch("hipkernel.flydsl_sdpa_bwd_split.dkdv_c2.dispatch", c2Handler);
    scope.add(std::string(DIRECT_GRAPH_SYMBOL), &flydslSdpaBwdDirectGraphMatches);
    static const FlydslSdpaBwdSplitDispatchHandler<Slot::DKDV, false, false, false, true>
        directDkdv(c2Compiler, c2Loader);
    static const FlydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, false, false, true> directDq(
        c2Compiler, c2Loader);
    addDispatch(DIRECT_DKDV_SYMBOL, directDkdv);
    addDispatch(DIRECT_DQ_SYMBOL, directDq);
    addDispatch(DQ_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::DQ>());
    addDispatch(DQ_REDUCE_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::DQ, true>());
    addDispatch(DKDV_U2_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, true>());
    addDispatch(DQ_U2_DISPATCH_SYMBOL, flydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::PREP>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_PREP_SINK_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::PREP, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_REDUCE_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DKDV_U2_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DKDV, true>());
    scope.add(std::string(FLYDSL_SDPA_BWD_SPLIT_DQ_U2_DISPATCH_SYMBOL_V1),
              &flydslSdpaBwdSplitDispatchHandler<Slot::DQ, false, true>());
}

const std::vector<KernelArgument>&
    flydslSdpaBwdSplitSignature(FlydslSdpaBwdSplitSlot slot, bool valueHeads, bool sinkTwin)
{
    return signatureOfSlot(slot, valueHeads, sinkTwin);
}

const std::vector<KernelArgument>& flydslSdpaBwdDsinkReduceSignature()
{
    return dsinkReduceSignature();
}

FlydslSdpaBwdSplitLaunchDump describeFlydslSdpaBwdSplitLaunchForTesting(
    Slot slot,
    const MatchContext& context,
    const BoundTokens& bound,
    const KernelDefinition& kernel,
    const std::vector<hipdnnPluginDeviceBuffer_t>& buffers,
    void* workspace)
{
    const auto plan = planFor(slot, context, bound, kernel);
    const auto arguments
        = launchArguments(plan, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace);

    FlydslSdpaBwdSplitLaunchDump dump;
    std::visit([&](const auto& kernargs) { dump.kernarg = native::kernargImage(kernargs); },
               arguments.kernel);
    dump.block = plan.blockThreads;
    dump.grid = {plan.grid.x, plan.grid.y, plan.grid.z};
    dump.scratchBytes = slot == Slot::DQ && plan.workspace.reduces ? plan.workspace.dbias.bytes : 0;
    if(slot == Slot::DKDV && plan.u2)
    {
        dump.dvonly = true;
        dump.dvonlyBlock = plan.blockThreads;
        dump.dvonlyGrid = {plan.dvonlyGrid.x, plan.dvonlyGrid.y, plan.dvonlyGrid.z};
    }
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
    if(arguments.tailzeroHv.has_value())
    {
        dump.tailzero = true;
        dump.tailzeroKernarg = native::kernargImage(*arguments.tailzeroHv);
        dump.tailzeroBlock = native::TAILZERO_THREADS;
        dump.tailzeroGrid = {plan.tailzeroGrid.x, plan.tailzeroGrid.y, 1};
    }
    if(arguments.dsink.has_value())
    {
        dump.dsink = true;
        dump.dsinkKernarg = native::kernargImage(*arguments.dsink);
        dump.dsinkBlock = DSINK_REDUCE_THREADS;
        dump.dsinkGrid = {plan.dsinkGrid.x, plan.dsinkGrid.y, plan.dsinkGrid.z};
        dump.sinktermZeroed = true;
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
