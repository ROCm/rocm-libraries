// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "AlgorithmPlans.hpp"
#include "GroupedBackwardLaunch.hpp"
#include "SingleVisibleBackwardLaunch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string_view>
#include <utility>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaGfx1250Materialized.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine
{
namespace
{
namespace bwd = kernel_ingestor_engine::flydsl_sdpa_bwd;
namespace runtime = kernel_ingestor_engine::materialized_sdpa::detail;
namespace dense_sdpa = kernel_ingestor_engine::sdpa_graph;
namespace fb = hipdnn_flatbuffers_sdk::data_objects;
namespace single = single_visible_backward;
using grouped_backward::GemmMatrices;
using grouped_backward::Geometry;
using grouped_backward::MatrixView;
using grouped_backward::RowStrides;
using runtime::badParam;
using runtime::checkBlas;
using runtime::checkHip;
constexpr size_t ALIGNMENT = 256;
constexpr size_t MAX_WORKSPACE = 64 * size_t{1024} * 1024;
constexpr int MAX_SEQUENCE = 8192;
constexpr int MAX_HEADS = 64;
constexpr int QUERY_TILE = 128;
constexpr std::array SMALL_QUERY_TILES{64, 32};
constexpr int MAX_TILE_ROWS = 2048;
constexpr int KEY_TILE = 512;
// gfx1250 hardware supports 16-bit blockIdx.y (0..65535), i.e., gridDim.y up to 65536.
constexpr int MAX_BATCH_GRID = 65536;
constexpr int LANES_PER_WAVE = 32;
enum Role
{
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DQ,
    DK,
    DV,
    COUNT
};
using Buffers = std::array<float*, COUNT>;
constexpr std::array KV_ROLES{K, V, DK, DV};

struct Problem
{
    Geometry g;
    std::array<bwd::Strides, COUNT> strides;
    std::array<int64_t, COUNT> uids;
    std::array<size_t, COUNT> bytes;
};

std::optional<size_t> spanBytes(int batch, int heads, int seq, int width, bwd::Strides s)
{
    constexpr auto LIMIT = static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    auto elements = static_cast<size_t>(width);
    for(const auto& [extent, stride] :
        {std::pair{batch, s.batch}, std::pair{heads, s.head}, std::pair{seq, s.seq}})
    {
        size_t tail = 0;
        if(stride < 0 || __builtin_mul_overflow(extent - 1, stride, &tail)
           || __builtin_add_overflow(elements, tail, &elements) || elements > LIMIT / sizeof(float))
        {
            return std::nullopt;
        }
    }
    return elements * sizeof(float);
}

std::optional<Problem> match(const MatchContext& context)
{
    const auto& props = context.deviceProperties;
    if(hipdnn_plugin_sdk::stripArchFeatures(props.gcnArchName) != "gfx1250" || props.warpSize != 32)
    {
        return std::nullopt;
    }

    bwd::MatchOptions options;
    options.acceptFloat = true;
    const auto matched = bwd::matchSdpaBackward(context, options);
    const auto* p = std::get_if<bwd::SdpaBwdProblem>(&matched);
    // Structural mask/bias may hide NaNs independently for each score.
    // Zeroing P/dS cannot prevent 0*NaN in the following GEMMs, so only
    // accept plain graphs (an entire dead LSE row is handled separately).
    if(p == nullptr || p->dtype != bwd::data_objects::DataType::FLOAT
       || p->batch > std::numeric_limits<int>::max() || p->numVHeads != p->numKvHeads
       || p->seqLenQ < 1 || p->seqLenQ > MAX_SEQUENCE || p->seqLenKv < 1
       || p->seqLenKv > MAX_SEQUENCE || p->numHeads > MAX_HEADS || p->numKvHeads < 1 || p->masked
       || p->biasUid != bwd::NO_UID || p->dbiasUid != bwd::NO_UID || p->paddingMask
       || p->ragged.any() || p->dropoutP != 0 || p->scaleSource != bwd::ScaleSource::VALUE
       || !std::isfinite(p->scaleValue) || p->scaleValue == 0.0F)
    {
        return std::nullopt;
    }

    // GEMM can directly address either token-major or head-major K/V.
    // Q, O, dO and dQ are packed/scattered using their own row strides.
    const auto direct = [&](bwd::Strides s, int64_t width) {
        const auto heads = p->numKvHeads;
        const auto tokens = p->seqLenKv;
        return ((heads == 1 || s.head == width) && (tokens == 1 || s.seq == heads * width))
               || ((heads == 1 || s.head == tokens * width) && (tokens == 1 || s.seq == width));
    };
    if(!direct(p->k, p->headDimQk) || !direct(p->dK, p->headDimQk) || !direct(p->v, p->headDimV)
       || !direct(p->dV, p->headDimV))
    {
        return std::nullopt;
    }

    const auto& a
        = context.graph.getNodeWrapper(0).attributesAs<bwd::data_objects::SdpaBackwardAttributes>();
    if(a.seed_tensor_uid().has_value() || a.offset_tensor_uid().has_value()
       || a.dropout_mask_tensor_uid().has_value() || a.dropout_scale_tensor_uid().has_value()
       || a.dropout_scale_inv_tensor_uid().has_value() || a.seq_len_q_tensor_uid().has_value()
       || a.seq_len_kv_tensor_uid().has_value() || a.attn_mask_tensor_uid().has_value()
       || a.dbias_tensor_uid().has_value() || a.sink_token_tensor_uid().has_value()
       || a.dsink_token_tensor_uid().has_value() || a.rng_dump_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    const auto row = [](bwd::Strides s) { return RowStrides{s.seq, s.head, s.batch}; };
    const Geometry g{static_cast<int>(p->seqLenQ),
                     static_cast<int>(p->seqLenKv),
                     static_cast<int>(p->numHeads),
                     static_cast<int>(p->numKvHeads),
                     static_cast<int>(p->headDimQk),
                     static_cast<int>(p->headDimV),
                     static_cast<int>(p->batch),
                     p->scaleValue,
                     row(p->q),
                     row(p->dO),
                     row(p->o),
                     row(p->stats),
                     row(p->dQ)};
    Problem problem{g,
                    {p->q, p->k, p->v, p->o, p->dO, p->stats, p->dQ, p->dK, p->dV},
                    {a.q_tensor_uid(),
                     a.k_tensor_uid(),
                     a.v_tensor_uid(),
                     a.o_tensor_uid(),
                     a.do_tensor_uid(),
                     a.stats_tensor_uid(),
                     a.dq_tensor_uid(),
                     a.dk_tensor_uid(),
                     a.dv_tensor_uid()},
                    {}};
    for(const auto role : {Q, K, V, O, DO, LSE, DQ, DK, DV})
    {
        if(problem.uids[role] == bwd::NO_UID)
        {
            return std::nullopt;
        }
        const bool kv = role == K || role == V || role == DK || role == DV;
        int width = g.dv;
        if(role == LSE)
        {
            width = 1;
        }
        else if(role == Q || role == K || role == DQ || role == DK)
        {
            width = g.dqk;
        }
        const auto bytes = spanBytes(
            g.batch, kv ? g.kvHeads : g.heads, kv ? g.cols : g.seq, width, problem.strides[role]);
        if(!bytes)
        {
            return std::nullopt;
        }
        problem.bytes[role] = *bytes;
    }
    auto sorted = problem.uids;
    std::sort(sorted.begin(), sorted.end());
    if(std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
    {
        return std::nullopt;
    }
    return problem;
}

struct Scratch
{
    float* q = nullptr;
    float* dout = nullptr;
    float* dq = nullptr;
    float* p = nullptr;
    float* ds = nullptr;
    float* delta = nullptr;
    Buffers kv{};
};

struct Layout
{
    size_t packedQ, packedDo, scoreElements, kvOffset, pointerOffset, blasOffset, blasBytes;
    std::array<size_t, COUNT> kvElements;
    int queryTile, keyTile, batchTile;
    bool reuseQ;
    bool usesPointers() const
    {
        return pointerOffset != blasOffset;
    }
    bool packsKv() const
    {
        return kvOffset != pointerOffset;
    }
    size_t bytes() const
    {
        return ALIGNMENT - 1 + blasOffset + blasBytes;
    }
};

// A single affine stride can cross batch boundaries only when stepping to the
// next batch is equivalent to stepping past all of the KV heads. With one KV
// head, there is no within-batch stride to preserve.
std::optional<int64_t> flatPitch(int batches, int kvHeads, int64_t batch, int64_t head)
{
    if(batches == 1)
    {
        return head;
    }
    if(kvHeads == 1)
    {
        return batch;
    }
    if(batch % kvHeads == 0 && batch / kvHeads == head)
    {
        return head;
    }
    return std::nullopt;
}

GemmMatrices matricesFor(const Geometry& g,
                         const Problem& problem,
                         const Buffers& b,
                         const Scratch& s,
                         const Layout& layout)
{
    const int m = g.group() * g.seq;
    const auto packed = [&](float* data, int rows, int width) {
        const int64_t head = int64_t{rows} * width;
        return MatrixView{data, g.kvHeads * head, head, width};
    };
    const auto kv = [&](Role r, int width) {
        if(layout.kvElements[r] != 0)
        {
            return packed(s.kv[r], g.cols, width);
        }
        const auto stride = problem.strides[r];
        return MatrixView{
            b[r], stride.batch, stride.head, std::max(width, static_cast<int>(stride.seq))};
    };
    return {{packed(s.q, m, g.dqk),
             packed(s.dout, m, g.dv),
             packed(s.dq, m, g.dqk),
             packed(s.p, m, g.cols),
             packed(s.ds, m, g.cols),
             kv(K, g.dqk),
             kv(V, g.dv),
             kv(DK, g.dqk),
             kv(DV, g.dv)}};
}

// Encode the five GEMMs once so size query and execution use identical geometry,
// including batch count, pitches and the choice of API for each contraction.
// rocBLAS sees the physical row-major matrices as their column-major transposes.
rocblas_status gemm(rocblas_handle handle,
                    const Geometry& g,
                    int phase,
                    const Layout& layout,
                    const GemmMatrices& matrices,
                    float** pointers,
                    bool accumulateKv,
                    bool accumulateQ)
{
    using namespace grouped_backward;
    constexpr auto N = rocblas_operation_none;
    constexpr auto T = rocblas_operation_transpose;
    const int m = g.group() * g.seq;
    const int count = g.contractions();
    const float one = 1.0F;
    const float zero = 0.0F;
    // With key tiling, staging is reused across keys and gradients accumulate
    // when scattered. With one key tile, they accumulate in their GEMMs.
    const auto betaKv = [&](Role r) {
        return accumulateKv && (layout.reuseQ || layout.kvElements[r] == 0) ? one : zero;
    };
    const float& betaQ = accumulateQ ? one : zero;
    const auto submit = [&](rocblas_operation ta,
                            rocblas_operation tb,
                            int x,
                            int y,
                            int z,
                            const float& alpha,
                            const float& beta,
                            MatrixSlot a,
                            MatrixSlot b,
                            MatrixSlot c) {
        const auto aView = matrices.views[a];
        const auto bView = matrices.views[b];
        const auto cView = matrices.views[c];
        const auto stride
            = [&](MatrixView view) { return flatPitch(g.batch, g.kvHeads, view.batch, view.head); };
        const auto sa = stride(aView);
        const auto sb = stride(bView);
        const auto sc = stride(cView);
        if(sa && sb && sc)
        {
            return rocblas_sgemm_strided_batched(handle,
                                                 ta,
                                                 tb,
                                                 x,
                                                 y,
                                                 z,
                                                 &alpha,
                                                 aView.data,
                                                 aView.leading,
                                                 *sa,
                                                 bView.data,
                                                 bView.leading,
                                                 *sb,
                                                 &beta,
                                                 cView.data,
                                                 cView.leading,
                                                 *sc,
                                                 count);
        }

        const auto table = [&](MatrixSlot slot) {
            return pointers == nullptr ? nullptr : pointers + static_cast<ptrdiff_t>(slot) * count;
        };
        return rocblas_sgemm_batched(handle,
                                     ta,
                                     tb,
                                     x,
                                     y,
                                     z,
                                     &alpha,
                                     table(a),
                                     aView.leading,
                                     table(b),
                                     bView.leading,
                                     &beta,
                                     table(c),
                                     cView.leading,
                                     count);
    };
    switch(phase)
    {
    case 0: // QK^T
        return submit(T, N, g.cols, m, g.dqk, one, zero, KEYS, PACKED_Q, P);
    case 1: // dO V^T
        return submit(T, N, g.cols, m, g.dv, one, zero, VALUES, PACKED_DO, DS);
    case 2: // dV = P^T dO
        return submit(N, T, g.dv, g.cols, m, one, betaKv(DV), PACKED_DO, P, D_VALUES);
    case 3: // dK = scale dS^T Q
        return submit(N, T, g.dqk, g.cols, m, g.scale, betaKv(DK), PACKED_Q, DS, D_KEYS);
    default: // dQ = scale dS K
        return submit(N, N, g.dqk, m, g.cols, g.scale, betaQ, KEYS, DS, PACKED_DQ);
    }
}

enum class KvBatch
{
    AFFINE,
    POINTERS
};
std::optional<Layout>
    layoutFor(const Problem& problem, int queries, int keys, int batches, size_t cap, KvBatch mode)
{
    const auto& g = problem.g;
    const auto rowsPerBatch = static_cast<size_t>(queries) * static_cast<size_t>(g.heads);
    const auto batchCount = static_cast<size_t>(batches);
    // A single key tile may overwrite packed Q with dQ after its only dK GEMM.
    const bool reuseQ = keys == g.cols;
    const auto floatsPerRow = static_cast<size_t>(reuseQ ? g.dqk : 2 * g.dqk)
                              + static_cast<size_t>(g.dv) + 2 * static_cast<size_t>(keys) + 1;
    // Bound products before computing the allocation or narrowing launch indices.
    if(rowsPerBatch > cap / sizeof(float) / floatsPerRow / batchCount)
    {
        return std::nullopt;
    }
    const auto rows = rowsPerBatch * batchCount;
    const auto packedQ = rows * static_cast<size_t>(g.dqk);
    const auto packedDo = rows * static_cast<size_t>(g.dv);
    const auto scores = rows * static_cast<size_t>(keys);
    const auto align = [](size_t bytes) { return (bytes + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT; };
    const auto count = static_cast<size_t>(batches) * static_cast<size_t>(g.kvHeads);
    std::array<size_t, COUNT> kvElements{};
    size_t kvBytes = 0;
    bool usesPointers = false;
    for(const auto role : KV_ROLES)
    {
        const auto s = problem.strides[role];
        if(flatPitch(batches, g.kvHeads, s.batch, s.head))
        {
            continue;
        }
        if(mode == KvBatch::POINTERS)
        {
            usesPointers = true;
            continue;
        }
        const auto width = static_cast<size_t>(role == K || role == DK ? g.dqk : g.dv);
        const auto keyCount = static_cast<size_t>(keys);
        if(count > (cap - kvBytes) / sizeof(float) / width / keyCount)
        {
            return std::nullopt;
        }
        kvElements[role] = count * keyCount * width;
        kvBytes += kvElements[role] * sizeof(float);
    }
    const auto kvOffset = align(rows * floatsPerRow * sizeof(float));
    const auto pointerOffset = kvOffset + align(kvBytes);
    const auto pointerBytes
        = usesPointers ? count * grouped_backward::MATRIX_COUNT * sizeof(float*) : 0;
    Layout layout{packedQ,
                  packedDo,
                  scores,
                  kvOffset,
                  pointerOffset,
                  pointerOffset + align(pointerBytes),
                  ALIGNMENT,
                  kvElements,
                  queries,
                  keys,
                  batches,
                  reuseQ};
    return layout.bytes() <= cap ? std::optional<Layout>{layout} : std::nullopt;
}

bool query(rocblas_handle handle, const Problem& problem, Layout& layout, size_t cap)
{
    const auto& g = problem.g;
    const int queryTile = layout.queryTile;
    const int keyTile = layout.keyTile;

    checkBlas(rocblas_start_device_memory_size_query(handle), "start grouped BLAS workspace query");
    auto status = rocblas_status_success;
    // Query all combinations of first/full/tail tiles and their actual betas.
    // Repeated interior tiles have the same GEMM shapes and accumulation flags.
    const auto distinct = [](int begin, int tile, int total) {
        return begin == 0 || begin == tile || begin + tile > total;
    };
    for(int q = 0; q < g.seq && status == rocblas_status_success; q += queryTile)
    {
        if(!distinct(q, queryTile, g.seq))
        {
            continue;
        }
        for(int k = 0; k < g.cols && status == rocblas_status_success; k += keyTile)
        {
            if(!distinct(k, keyTile, g.cols))
            {
                continue;
            }
            auto tile = g;
            tile.seq = std::min(queryTile, g.seq - q);
            tile.cols = std::min(keyTile, g.cols - k);
            tile.batch = layout.batchTile;
            const auto matrices = matricesFor(tile, problem, {}, {}, layout);
            for(int phase = 0; phase < 5; ++phase)
            {
                const auto result
                    = gemm(handle, tile, phase, layout, matrices, nullptr, q != 0, k != 0);
                if(!runtime::isQueryStatus(result))
                {
                    status = result;
                    break;
                }
            }
        }
    }
    size_t bytes = 0;
    const auto stopped = rocblas_stop_device_memory_size_query(handle, &bytes);
    checkBlas(status, "query grouped BLAS workspace");
    checkBlas(stopped, "stop grouped BLAS workspace query");
    // Always supply a nonempty external buffer, even for zero-scratch solutions.
    layout.blasBytes = std::max(bytes, ALIGNMENT);
    return layout.blasBytes <= cap - layout.blasOffset - (ALIGNMENT - 1);
}

bool supportedEnvironment()
{
    const auto* numerics = std::getenv("ROCBLAS_CHECK_NUMERICS");
    return numerics == nullptr || std::strtol(numerics, nullptr, 0) == 0;
}

bool supportsDevicePointerBatch()
{
    if constexpr(runtime::HAS_NATIVE_BLASLT_BATCH)
    {
        return true;
    }
    // Older hipBLASLt integrations can read device pointer tables back on the
    // host. Keep the serial/strided route unless that backend is disabled.
    const auto* useLt = std::getenv("ROCBLAS_USE_HIPBLASLT");
    return useLt != nullptr && std::string_view(useLt) == "0";
}

std::optional<Problem> matchGrouped(const MatchContext& context, size_t cap)
{
    return cap != 0 && supportedEnvironment() ? match(context) : std::nullopt;
}

// Share candidate order and the minimum scratch calculation between discovery
// and preparation. Only preparation refines candidates with a rocBLAS query.
template <typename Fits>
std::optional<Layout> groupedLayout(const Problem& problem, size_t cap, Fits fits)
{
    cap = std::min(cap, MAX_WORKSPACE);
    const auto& g = problem.g;
    int queryLimit = QUERY_TILE;
    while(queryLimit * g.heads > MAX_TILE_ROWS)
    {
        queryLimit /= 2;
    }
    const int queries = std::min(g.seq, queryLimit);
    const int keys = std::min(g.cols, KEY_TILE);
    const auto tryShape = [&](int q, int k, int batches, KvBatch mode) -> std::optional<Layout> {
        auto candidate = layoutFor(problem, q, k, batches, cap, mode);
        if(candidate && !fits(*candidate, cap))
        {
            return std::nullopt;
        }
        return candidate;
    };
    const auto choose = [&](int batches, bool nonAffine, KvBatch mode) -> std::optional<Layout> {
        if(const auto full = tryShape(g.seq, g.cols, batches, mode))
        {
            return full;
        }
        for(const int keyTile : {g.cols, keys})
        {
            if(queries != g.seq || keyTile != g.cols)
            {
                if(const auto tiled = tryShape(queries, keyTile, batches, mode))
                {
                    return tiled;
                }
            }
            if(nonAffine)
            {
                // Leave room for staged KV matrices while keeping enough
                // query rows per GEMM to avoid a launch for every token.
                const int step = std::max(8, LANES_PER_WAVE / g.group());
                for(int q = (queries - 1) / step * step; q >= step; q -= step)
                {
                    if(const auto compact = tryShape(q, keyTile, batches, mode))
                    {
                        return compact;
                    }
                }
            }
            if(keyTile == keys)
            {
                break;
            }
        }
        return std::nullopt;
    };

    // Try concurrent batches first, preserving the one-shot B1 schedule and
    // preferring whole-key query tiles over splitting the dQ reduction.
    std::array<int, 2> affineBatches{};
    size_t affineCount = 0;
    for(int batches : {g.batch, 1})
    {
        if(batches > MAX_BATCH_GRID)
        {
            continue;
        }
        const bool nonAffine = std::any_of(KV_ROLES.begin(), KV_ROLES.end(), [&](Role role) {
            const auto s = problem.strides[role];
            return !flatPitch(batches, g.kvHeads, s.batch, s.head);
        });
        if(const auto affine = choose(batches, nonAffine, KvBatch::AFFINE))
        {
            return affine;
        }
        if(!nonAffine)
        {
            affineBatches[affineCount++] = batches;
        }
        // Pointer tables need less scratch, but are not capture-safe with
        // older hipBLASLt backends. Prefer affine SGEMM on every installation.
        if(nonAffine && supportsDevicePointerBatch())
        {
            if(const auto pointers = choose(batches, nonAffine, KvBatch::POINTERS))
            {
                return pointers;
            }
        }
        if(batches == 1)
        {
            break;
        }
        // If even the concurrent tiled schedule exceeds the cap, retain the
        // old serial-batch grouped schedule before falling back to row delta.
    }

    // Keep the existing concurrent and serial routes when they fit. Direct
    // affine KV needs no staging, so a bounded query ladder can recover a
    // grouped plan under tighter caps without scanning intermediate sizes.
    for(size_t i = 0; i < affineCount; ++i)
    {
        for(const int q : SMALL_QUERY_TILES)
        {
            if(q >= queries)
            {
                continue;
            }
            if(const auto wholeKey = tryShape(q, g.cols, affineBatches[i], KvBatch::AFFINE))
            {
                return wholeKey;
            }
            if(keys != g.cols)
            {
                if(const auto splitKey = tryShape(q, keys, affineBatches[i], KvBatch::AFFINE))
                {
                    return splitKey;
                }
            }
        }
    }
    return std::nullopt;
}

class GroupedPlan final : public Plan
{
public:
    GroupedPlan(Problem problem, int device, Layout layout)
        : _problem(problem)
        , _device(device)
        , _layout(layout)
    {
    }

    size_t getWorkspaceSize(const Handle& /*handle*/) const override
    {
        return _layout.bytes();
    }

    void execute(const Handle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t count,
                 void* workspace) const override
    {
        if(workspace == nullptr || deviceBuffers == nullptr)
        {
            badParam("grouped backward requires buffers and workspace");
        }
        Buffers b{};
        std::array<uintptr_t, COUNT> ends{};
        const auto isOutput = [](size_t i) { return i >= DQ; };
        for(size_t i = 0; i < b.size(); ++i)
        {
            const auto bytes = _problem.bytes[i];
            b[i] = static_cast<float*>(
                hipdnn_plugin_sdk::findDeviceBuffer(_problem.uids[i], deviceBuffers, count).ptr);
            const auto start = reinterpret_cast<uintptr_t>(b[i]);
            if(start == 0 || start % alignof(float) != 0
               || start > std::numeric_limits<uintptr_t>::max() - bytes)
            {
                badParam("invalid grouped backward operand address");
            }
            ends[i] = start + bytes;
        }
        const auto raw = reinterpret_cast<uintptr_t>(workspace);
        if(raw > std::numeric_limits<uintptr_t>::max() - _layout.bytes())
        {
            badParam("invalid grouped backward workspace address");
        }
        for(size_t i = 0; i < b.size(); ++i)
        {
            const auto address = reinterpret_cast<uintptr_t>(b[i]);
            if(raw < ends[i] && address < raw + _layout.bytes())
            {
                badParam("grouped backward workspace aliases an operand");
            }
            for(size_t j = i + 1; j < b.size(); ++j)
            {
                if((isOutput(i) || isOutput(j)) && address < ends[j]
                   && reinterpret_cast<uintptr_t>(b[j]) < ends[i])
                {
                    badParam("grouped backward gradient aliases another operand");
                }
            }
        }

        const auto stream = handle.getStream();
        int streamDevice = -1;
        checkHip(hipdnn_plugin_sdk::getDeviceFromStream(stream, &streamDevice),
                 "query stream device");
        if(streamDevice != _device)
        {
            badParam("grouped backward stream belongs to another device");
        }
        const device::ScopedDevice bind(_device);
        if(!bind.bound())
        {
            badParam("cannot bind grouped backward execution device");
        }
        hipStreamCaptureStatus capture = hipStreamCaptureStatusInvalidated;
        checkHip(hipStreamIsCapturing(stream, &capture), "query stream capture status");
        if(capture == hipStreamCaptureStatusInvalidated)
        {
            badParam("grouped backward stream capture is invalidated");
        }

        auto* base
            = static_cast<unsigned char*>(workspace) + (ALIGNMENT - raw % ALIGNMENT) % ALIGNMENT;
        Scratch scratch;
        scratch.q = reinterpret_cast<float*>(base);
        scratch.dout = scratch.q + _layout.packedQ;
        scratch.p = scratch.dout + _layout.packedDo;
        scratch.dq = _layout.reuseQ ? scratch.q : scratch.p;
        if(!_layout.reuseQ)
        {
            scratch.p += _layout.packedQ;
        }
        scratch.ds = scratch.p + _layout.scoreElements;
        scratch.delta = scratch.ds + _layout.scoreElements;
        auto* kvBase = reinterpret_cast<float*>(base + _layout.kvOffset);
        for(const auto role : KV_ROLES)
        {
            if(_layout.kvElements[role] != 0)
            {
                scratch.kv[role] = kvBase;
                kvBase += _layout.kvElements[role];
            }
        }
        auto** pointers = _layout.usesPointers()
                              ? reinterpret_cast<float**>(base + _layout.pointerOffset)
                              : nullptr;

        // Serialize host submission to the handle-owned rocBLAS handle. Concurrent GPU
        // executions require distinct workspace and non-overlapping output buffers.
        const std::lock_guard<std::mutex> lock(handle.rocblasMutex());
        const auto blas = handle.rocblasHandle(_device);
        if(blas == nullptr)
        {
            badParam("cannot acquire grouped backward rocBLAS handle");
        }
        runtime::BlasStream bindStream(blas, stream);
        checkBlas(rocblas_set_workspace(blas, base + _layout.blasOffset, _layout.blasBytes),
                  "bind grouped backward caller workspace");
        for(int batch = 0; batch < _problem.g.batch; batch += _layout.batchTile)
        {
            auto operands = b;
            for(size_t i = 0; i < b.size(); ++i)
            {
                operands[i] += batch * _problem.strides[i].batch;
            }
            enqueue(stream, blas, operands, scratch, pointers);
        }
        bindStream.reset();
    }

private:
    void enqueue(hipStream_t stream,
                 rocblas_handle blas,
                 const Buffers& b,
                 const Scratch& scratch,
                 float** pointers) const
    {
        auto g = _problem.g;
        g.batch = _layout.batchTile;
        const auto transfer = [&](Role role, const Buffers& operands) {
            const auto s = _problem.strides[role];
            return grouped_backward::KvTransfer{
                operands[role], scratch.kv[role], RowStrides{s.seq, s.head, s.batch}};
        };
        const auto packKv = [&](const Geometry& tile, const Buffers& operands) {
            if(scratch.kv[K] != nullptr || scratch.kv[V] != nullptr)
            {
                checkHip(grouped_backward::packKv(
                             stream, tile, transfer(K, operands), transfer(V, operands)),
                         "pack grouped K and V");
            }
        };
        const auto scatterKv = [&](const Geometry& tile, const Buffers& operands, bool add) {
            if(scratch.kv[DK] != nullptr || scratch.kv[DV] != nullptr)
            {
                checkHip(grouped_backward::scatterKv(
                             stream, tile, transfer(DK, operands), transfer(DV, operands), add),
                         "scatter grouped dK and dV");
            }
        };
        // Whole-key tiles reuse staged K/V across query tiles and accumulate
        // the staged gradients in place until a single final scatter.
        if(_layout.reuseQ)
        {
            packKv(g, b);
        }
        for(int q = 0; q < g.seq; q += _layout.queryTile)
        {
            auto tile = g;
            tile.seq = std::min(_layout.queryTile, g.seq - q);
            checkHip(grouped_backward::pack(stream,
                                            tile,
                                            q,
                                            b[Q],
                                            b[DO],
                                            b[O],
                                            b[LSE],
                                            scratch.q,
                                            scratch.dout,
                                            scratch.delta),
                     "pack grouped Q and dO");
            for(int k = 0; k < g.cols; k += _layout.keyTile)
            {
                tile.cols = std::min(_layout.keyTile, g.cols - k);
                auto operands = b;
                for(const auto role : KV_ROLES)
                {
                    operands[role] += k * _problem.strides[role].seq;
                }
                if(!_layout.reuseQ)
                {
                    packKv(tile, operands);
                }
                const auto matrices = matricesFor(tile, _problem, operands, scratch, _layout);
                if(pointers != nullptr)
                {
                    checkHip(grouped_backward::buildPointers(stream, tile, matrices, pointers),
                             "build grouped GEMM device pointer table");
                }

                // Tiles recompute P and dS from Q, K, dO, V and saved O/LSE.
                // The first contributor overwrites each output (beta = 0);
                // later tiles accumulate in stream order with no atomics.
                checkBlas(gemm(blas, tile, 0, _layout, matrices, pointers, false, false),
                          "grouped QK^T");
                checkBlas(gemm(blas, tile, 1, _layout, matrices, pointers, false, false),
                          "grouped dO V^T");
                checkHip(grouped_backward::derivative(
                             stream, tile, q, scratch.p, scratch.ds, scratch.delta, b[LSE]),
                         "compute grouped P and dS");
                checkBlas(gemm(blas, tile, 2, _layout, matrices, pointers, q != 0, false),
                          "grouped dV");
                checkBlas(gemm(blas, tile, 3, _layout, matrices, pointers, q != 0, false),
                          "grouped dK");
                checkBlas(gemm(blas, tile, 4, _layout, matrices, pointers, false, k != 0),
                          "grouped dQ");
                if(!_layout.reuseQ)
                {
                    scatterKv(tile, operands, q != 0);
                }
            }
            checkHip(grouped_backward::scatter(stream, tile, q, scratch.dq, b[LSE], b[DQ]),
                     "scatter grouped dQ");
        }
        if(_layout.reuseQ)
        {
            scatterKv(g, b, false);
        }
    }

    Problem _problem;
    int _device;
    Layout _layout;
};

struct SingleVisibleProblem
{
    single::Geometry g;
    std::array<int64_t, single::COUNT> uids;
    std::array<size_t, single::COUNT> bytes;
};

std::optional<SingleVisibleProblem> matchSingleVisible(const MatchContext& context)
{
    const auto& props = context.deviceProperties;
    if(hipdnn_plugin_sdk::stripArchFeatures(props.gcnArchName) != "gfx1250"
       || props.warpSize != LANES_PER_WAVE || !context.graph.isValid()
       || context.graph.nodeCount() != 1 || context.graph.getGraph().is_override_shape_enabled())
    {
        return std::nullopt;
    }
    const auto& wrapper = context.graph.getNodeWrapper(0);
    if(wrapper.attributesType() != fb::NodeAttributes::SdpaBackwardAttributes
       || !dense_sdpa::computesInFloat(context))
    {
        return std::nullopt;
    }
    const auto& a = wrapper.attributesAs<fb::SdpaBackwardAttributes>();
    const auto left = a.left_bound().value_or(-1);
    const auto right = a.right_bound().value_or(-1);
    const auto scale = a.attn_scale_value().value_or(1.0F);
    if(a.diagonal_alignment() != fb::DiagonalAlignment::TOP_LEFT || a.causal_mask_bottom_right()
       || left != -1 || (right != 0 && (right != -1 || !a.causal_mask())) || a.alibi_mask()
       || a.scale_tensor_uid().has_value() || !std::isfinite(scale)
       || a.attn_mask_tensor_uid().has_value() || a.dbias_tensor_uid().has_value()
       || a.dropout_probability().value_or(0.0F) != 0.0F || a.seed_tensor_uid().has_value()
       || a.offset_tensor_uid().has_value() || a.dropout_mask_tensor_uid().has_value()
       || a.dropout_scale_tensor_uid().has_value() || a.dropout_scale_inv_tensor_uid().has_value()
       || a.sink_token_tensor_uid().has_value() || a.dsink_token_tensor_uid().has_value()
       || a.rng_dump_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    const bool padded = a.padding_mask();
    if(a.seq_len_q_tensor_uid().has_value() != padded
       || a.seq_len_kv_tensor_uid().has_value() != padded)
    {
        return std::nullopt;
    }

    const auto* q = dense_sdpa::findTensor(context, a.q_tensor_uid());
    const auto* k = dense_sdpa::findTensor(context, a.k_tensor_uid());
    if(q == nullptr || k == nullptr || !dense_sdpa::isWellFormedOperand(*q)
       || !dense_sdpa::isWellFormedOperand(*k))
    {
        return std::nullopt;
    }
    const auto shape = dense_sdpa::problemFor(*q, *k);
    const bool measuredPaddedMha
        = shape.batch == 4 && shape.numQueryHeads == 9 && shape.numKvHeads == shape.numQueryHeads
          && shape.seqLenKv == 147 && shape.headSize == single::PADDED_WIDTH;
    const bool denseGqa
        = shape.headSize == single::DQK && shape.numKvHeads == 1 && shape.numQueryHeads >= 2
          && shape.numQueryHeads <= single::MAX_QUERY_HEADS && shape.batch <= MAX_BATCH_GRID
          && shape.seqLenKv <= std::numeric_limits<int>::max();
    if(shape.dataType != fb::DataType::BFLOAT16 || shape.seqLenQ != 1
       || !(padded ? measuredPaddedMha : denseGqa))
    {
        return std::nullopt;
    }
    SingleVisibleProblem problem{{static_cast<int>(shape.batch),
                                  static_cast<int>(shape.numQueryHeads),
                                  static_cast<int>(shape.seqLenKv),
                                  scale,
                                  padded},
                                 {a.q_tensor_uid(),
                                  a.k_tensor_uid(),
                                  a.v_tensor_uid(),
                                  a.o_tensor_uid(),
                                  a.do_tensor_uid(),
                                  a.stats_tensor_uid(),
                                  a.dq_tensor_uid(),
                                  a.dk_tensor_uid(),
                                  a.dv_tensor_uid(),
                                  a.seq_len_q_tensor_uid().value_or(bwd::NO_UID),
                                  a.seq_len_kv_tensor_uid().value_or(bwd::NO_UID)},
                                 {}};
    const size_t count = padded ? single::COUNT : single::DENSE_COUNT;
    auto sorted = problem.uids;
    const auto end = sorted.begin() + static_cast<std::ptrdiff_t>(count);
    std::sort(sorted.begin(), end);
    if(std::adjacent_find(sorted.begin(), end) != end)
    {
        return std::nullopt;
    }

    using Dims = std::array<int64_t, 4>;
    const auto b = shape.batch;
    const auto h = shape.numQueryHeads;
    const auto s = shape.seqLenKv;
    const auto dqk = padded ? single::PADDED_WIDTH : single::DQK;
    const auto dv = padded ? single::PADDED_WIDTH : single::DV_WIDTH;
    const Dims query{b, h, 1, dqk};
    const Dims key{b, shape.numKvHeads, s, dqk};
    const Dims value{b, shape.numKvHeads, s, dv};
    const Dims output{b, h, 1, dv};
    const Dims stats{b, h, 1, 1};
    const Dims lengths{b, 1, 1, 1};
    const std::array<Dims, single::COUNT> dims{
        query, key, value, output, output, stats, query, key, value, lengths, lengths};
    for(size_t i = 0; i < count; ++i)
    {
        const auto* tensor = dense_sdpa::findTensor(context, problem.uids[i]);
        const bool length = i >= single::Q_LENGTH;
        fb::DataType type = fb::DataType::BFLOAT16;
        if(length)
        {
            type = fb::DataType::INT32;
        }
        else if(i == single::LSE)
        {
            type = fb::DataType::FLOAT;
        }
        const int64_t requiredAlign = (length || i == single::LSE) ? 4 : 2;
        if(problem.uids[i] == bwd::NO_UID || tensor == nullptr || tensor->data_type() != type
           || !dense_sdpa::isWellFormedOperand(*tensor)
           || tensor->ragged_offset_tensor_uid().has_value()
           || tensor->ragged_offset_multiplier() != 1
           || !dense_sdpa::declaresAlignment(*tensor, requiredAlign)
           || !std::equal(dims[i].begin(), dims[i].end(), tensor->dims()->begin())
           || !dense_sdpa::hasBshdStrides(*tensor)
           || std::any_of(tensor->strides()->begin(), tensor->strides()->end(), [](int64_t stride) {
                  return stride < 0;
              }))
        {
            return std::nullopt;
        }
        const auto [batches, heads, seq, width] = dims[i];
        const auto elements = dense_sdpa::checkedProduct({batches, heads, seq, width});
        size_t elementBytes = sizeof(uint16_t);
        if(length)
        {
            elementBytes = sizeof(int32_t);
        }
        else if(i == single::LSE)
        {
            elementBytes = sizeof(float);
        }
        constexpr auto MAX_SPAN = static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max());
        if(!elements || static_cast<uint64_t>(*elements) > MAX_SPAN / elementBytes)
        {
            return std::nullopt;
        }
        problem.bytes[i] = static_cast<size_t>(*elements) * elementBytes;
    }
    return problem;
}

class SingleVisiblePlan final : public Plan
{
public:
    SingleVisiblePlan(SingleVisibleProblem problem, int device)
        : _problem(problem)
        , _device(device)
    {
    }

    size_t getWorkspaceSize(const Handle& /*handle*/) const override
    {
        return 0;
    }

    void execute(const Handle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t count,
                 void* /*workspace*/) const override
    {
        if(deviceBuffers == nullptr)
        {
            badParam("one-visible-key backward requires a variant pack");
        }
        single::Buffers buffers{};
        std::array<uintptr_t, single::COUNT> starts{};
        std::array<uintptr_t, single::COUNT> ends{};
        const size_t operands = _problem.g.paddedMha ? single::COUNT : single::DENSE_COUNT;
        const auto isOutput = [](size_t i) { return i >= single::DQ && i <= single::DV; };
        for(size_t i = 0; i < operands; ++i)
        {
            buffers.data[i]
                = hipdnn_plugin_sdk::findDeviceBuffer(_problem.uids[i], deviceBuffers, count).ptr;
            starts[i] = reinterpret_cast<uintptr_t>(buffers.data[i]);
            size_t alignment = alignof(uint16_t);
            if(i >= single::Q_LENGTH)
            {
                alignment = alignof(int32_t);
            }
            else if(i == single::LSE)
            {
                alignment = alignof(float);
            }
            if(starts[i] == 0 || starts[i] % alignment != 0
               || __builtin_add_overflow(starts[i], _problem.bytes[i], &ends[i]))
            {
                badParam("invalid one-visible-key backward operand address");
            }
            for(size_t j = 0; j < i; ++j)
            {
                if((isOutput(i) || isOutput(j)) && starts[i] < ends[j] && starts[j] < ends[i])
                {
                    badParam("one-visible-key backward gradient aliases another operand");
                }
            }
        }

        const auto stream = handle.getStream();
        int streamDevice = -1;
        checkHip(hipdnn_plugin_sdk::getDeviceFromStream(stream, &streamDevice),
                 "query one-visible-key backward stream device");
        if(streamDevice != _device)
        {
            badParam("one-visible-key backward stream belongs to another device");
        }
        const device::ScopedDevice bind(_device);
        if(!bind.bound())
        {
            badParam("cannot bind one-visible-key backward execution device");
        }
        checkHip(single::launch(stream, _problem.g, buffers), "launch one-visible-key backward");
    }

private:
    SingleVisibleProblem _problem;
    int _device;
};
} // namespace

std::optional<BackwardPreview> previewBackward(const MatchContext& context, size_t cap)
{
    if(const auto bytes = shortMhaBackwardWorkspace(context); bytes && *bytes <= cap)
    {
        return BackwardPreview{BackwardTier::SHORT_MHA, *bytes};
    }
    if(const auto problem = matchSingleVisible(context))
    {
        return BackwardPreview{problem->g.paddedMha ? BackwardTier::PADDED_SINGLE_VISIBLE_KEY
                                                    : BackwardTier::SINGLE_VISIBLE_KEY,
                               0};
    }
    if(const auto problem = matchGrouped(context, cap))
    {
        if(groupedLayout(*problem, cap, [](const Layout&, size_t) { return true; }))
        {
            // The candidate includes a minimum external BLAS region, not the
            // queried size. The cap bounds any grouped or fallback plan built
            // here; the constructed plan reports its exact requirement.
            return BackwardPreview{BackwardTier::GROUPED, cap};
        }
    }
    const auto bytes = fp32FallbackWorkspace(context, cap);
    if(!bytes)
    {
        return std::nullopt;
    }
    return BackwardPreview{*bytes == 0 ? BackwardTier::SCALAR : BackwardTier::ROW_DELTA, *bytes};
}

std::unique_ptr<Plan>
    makeBackwardPlan(const Handle& handle, const MatchContext& context, size_t cap)
{
    if(auto plan = makeShortMhaBackwardPlan(context, cap))
    {
        return plan;
    }
    if(auto problem = matchSingleVisible(context))
    {
        const device::ScopedDevice bind(context.deviceId);
        if(!bind.bound())
        {
            badParam("cannot bind one-visible-key backward preparation device");
        }
        checkHip(single::resolveKernels(problem->g), "resolve one-visible-key backward kernels");
        return std::make_unique<SingleVisiblePlan>(*problem, context.deviceId);
    }
    if(auto problem = matchGrouped(context, cap))
    {
        const device::ScopedDevice bind(context.deviceId);
        if(!bind.bound())
        {
            badParam("cannot bind grouped backward preparation device");
        }
        const auto layout = groupedLayout(*problem, cap, [&](Layout& candidate, size_t limit) {
            const std::lock_guard<std::mutex> lock(handle.rocblasMutex());
            const auto blas = handle.rocblasHandle(context.deviceId);
            if(blas == nullptr)
            {
                badParam("cannot create grouped backward rocBLAS handle");
            }
            return query(blas, *problem, candidate, limit);
        });
        if(layout)
        {
            checkHip(grouped_backward::resolveKernels(layout->usesPointers(), layout->packsKv()),
                     "resolve grouped backward kernels");
            return std::make_unique<GroupedPlan>(*problem, context.deviceId, *layout);
        }
    }
    return makeFp32FallbackPlan(context, cap);
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine
