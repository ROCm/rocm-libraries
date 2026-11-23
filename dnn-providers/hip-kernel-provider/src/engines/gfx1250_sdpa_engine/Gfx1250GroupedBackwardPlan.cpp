// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "AlgorithmPlans.hpp"
#include "GroupedBackwardLaunch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <utility>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaGfx1250Materialized.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine
{
namespace
{
namespace bwd = kernel_ingestor_engine::flydsl_sdpa_bwd;
namespace runtime = kernel_ingestor_engine::materialized_sdpa::detail;
using grouped_backward::Geometry;
using grouped_backward::RowStrides;
using runtime::badParam;
using runtime::checkBlas;
using runtime::checkHip;
constexpr size_t ALIGNMENT = 256;
constexpr size_t MAX_WORKSPACE = 64 * size_t{1024} * 1024;
constexpr int MAX_SEQUENCE = 8192;
constexpr int MAX_HEADS = 64;
constexpr int QUERY_TILE = 128;
constexpr int MAX_TILE_ROWS = 2048;
constexpr int KEY_TILE = 512;
enum Role { Q, K, V, O, DO, LSE, DQ, DK, DV, COUNT };
using Buffers = std::array<float*, COUNT>;

struct Problem
{
    Geometry g;
    int batch;
    std::array<bwd::Strides, COUNT> strides;
    std::array<int64_t, COUNT> uids;
    std::array<size_t, COUNT> bytes;
};

std::optional<size_t> spanBytes(int batch, int heads, int seq, int width, bwd::Strides s)
{
    constexpr auto limit = static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    size_t elements = static_cast<size_t>(width);
    for(const auto& [extent, stride] : {std::pair{batch, s.batch}, std::pair{heads, s.head},
                                       std::pair{seq, s.seq}})
    {
        size_t tail;
        if(stride < 0 || __builtin_mul_overflow(extent - 1, stride, &tail)
           || __builtin_add_overflow(elements, tail, &elements)
           || elements > limit / sizeof(float))
            return std::nullopt;
    }
    return elements * sizeof(float);
}

std::optional<Problem> match(const MatchContext& context)
{
    const auto& props = context.deviceProperties;
    if(hipdnn_plugin_sdk::stripArchFeatures(props.gcnArchName) != "gfx1250"
       || props.warpSize != 32)
        return std::nullopt;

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
       || p->seqLenKv > MAX_SEQUENCE || p->numHeads > MAX_HEADS || p->numKvHeads < 1
       || p->masked || p->biasUid != bwd::NO_UID || p->dbiasUid != bwd::NO_UID
       || p->paddingMask || p->ragged.any() || p->dropoutP != 0
       || p->scaleSource != bwd::ScaleSource::VALUE || !std::isfinite(p->scaleValue)
       || p->scaleValue == 0.0F)
        return std::nullopt;

    // GEMM can directly address either token-major or head-major K/V.
    // Q, O, dO and dQ are packed/scattered using their own row strides.
    const auto direct = [&](bwd::Strides s, int64_t width) {
        const auto heads = p->numKvHeads;
        const auto tokens = p->seqLenKv;
        return ((heads == 1 || s.head == width) && (tokens == 1 || s.seq == heads * width))
               || ((heads == 1 || s.head == tokens * width) && (tokens == 1 || s.seq == width));
    };
    if(!direct(p->k, p->headDimQk) || !direct(p->dK, p->headDimQk)
       || !direct(p->v, p->headDimV) || !direct(p->dV, p->headDimV))
        return std::nullopt;

    const auto& a = context.graph.getNodeWrapper(0)
                        .attributesAs<bwd::data_objects::SdpaBackwardAttributes>();
    if(a.seed_tensor_uid().has_value() || a.offset_tensor_uid().has_value()
       || a.dropout_mask_tensor_uid().has_value() || a.dropout_scale_tensor_uid().has_value()
       || a.dropout_scale_inv_tensor_uid().has_value() || a.seq_len_q_tensor_uid().has_value()
       || a.seq_len_kv_tensor_uid().has_value()
       || a.attn_mask_tensor_uid().has_value() || a.dbias_tensor_uid().has_value())
        return std::nullopt;
    const auto row = [](bwd::Strides s) { return RowStrides{s.seq, s.head}; };
    const Geometry g{static_cast<int>(p->seqLenQ), static_cast<int>(p->seqLenKv),
                     static_cast<int>(p->numHeads), static_cast<int>(p->numKvHeads),
                     static_cast<int>(p->headDimQk), static_cast<int>(p->headDimV),
                     p->scaleValue, row(p->q), row(p->dO), row(p->o), row(p->stats), row(p->dQ)};
    Problem problem{g, static_cast<int>(p->batch),
                    {p->q, p->k, p->v, p->o, p->dO, p->stats, p->dQ, p->dK, p->dV},
                    {a.q_tensor_uid(), a.k_tensor_uid(), a.v_tensor_uid(), a.o_tensor_uid(),
                     a.do_tensor_uid(), a.stats_tensor_uid(), a.dq_tensor_uid(),
                     a.dk_tensor_uid(), a.dv_tensor_uid()}, {}};
    for(const auto role : {Q, K, V, O, DO, LSE, DQ, DK, DV})
    {
        if(problem.uids[role] == bwd::NO_UID)
            return std::nullopt;
        const bool kv = role == K || role == V || role == DK || role == DV;
        const int width = role == LSE ? 1
                          : role == Q || role == K || role == DQ || role == DK ? g.dqk
                                                                             : g.dv;
        const auto bytes = spanBytes(problem.batch, kv ? g.kvHeads : g.heads,
                                     kv ? g.cols : g.seq, width, problem.strides[role]);
        if(!bytes)
            return std::nullopt;
        problem.bytes[role] = *bytes;
    }
    auto sorted = problem.uids;
    std::sort(sorted.begin(), sorted.end());
    if(std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        return std::nullopt;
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
};

// Encode the five GEMMs once so size query and execution use identical geometry.
// rocBLAS sees the physical row-major matrices as their column-major transposes.
rocblas_status gemm(rocblas_handle handle, const Geometry& g, int phase,
                    const Problem& problem, const Buffers& b, const Scratch& s,
                    bool accumulateKv, bool accumulateQ)
{
    constexpr auto N = rocblas_operation_none;
    constexpr auto T = rocblas_operation_transpose;
    const int m = g.group() * g.seq;
    const auto& strides = problem.strides;
    const auto ld = [&](Role r, int width) {
        return std::max(width, static_cast<int>(strides[r].seq));
    };
    const rocblas_stride packedQ = m * g.dqk;
    const rocblas_stride packedDo = m * g.dv;
    const rocblas_stride scores = m * g.cols;
    const float one = 1.0F;
    const float zero = 0.0F;
    const float& betaKv = accumulateKv ? one : zero;
    const float& betaQ = accumulateQ ? one : zero;
    const auto submit = [&](rocblas_operation ta, rocblas_operation tb, int x, int y, int z,
                            const float& alpha, const float& beta,
                            const float* a, int lda, rocblas_stride sa,
                            const float* rhs, int ldb, rocblas_stride sb,
                            float* c, int ldc, rocblas_stride sc) {
        return rocblas_sgemm_strided_batched(handle, ta, tb, x, y, z, &alpha, a, lda, sa,
                                            rhs, ldb, sb, &beta, c, ldc, sc, g.kvHeads);
    };
    switch(phase)
    {
    case 0: // QK^T
        return submit(T, N, g.cols, m, g.dqk, one, zero,
                      b[K], ld(K, g.dqk), strides[K].head, s.q, g.dqk, packedQ,
                      s.p, g.cols, scores);
    case 1: // dO V^T
        return submit(T, N, g.cols, m, g.dv, one, zero,
                      b[V], ld(V, g.dv), strides[V].head, s.dout, g.dv, packedDo,
                      s.ds, g.cols, scores);
    case 2: // dV = P^T dO
        return submit(N, T, g.dv, g.cols, m, one, betaKv, s.dout, g.dv, packedDo,
                      s.p, g.cols, scores, b[DV], ld(DV, g.dv), strides[DV].head);
    case 3: // dK = scale dS^T Q
        return submit(N, T, g.dqk, g.cols, m, g.scale, betaKv, s.q, g.dqk, packedQ,
                      s.ds, g.cols, scores, b[DK], ld(DK, g.dqk), strides[DK].head);
    default: // dQ = scale dS K
        return submit(N, N, g.dqk, m, g.cols, g.scale, betaQ,
                      b[K], ld(K, g.dqk), strides[K].head, s.ds, g.cols, scores,
                      s.dq, g.dqk, packedQ);
    }
}

class Blas
{
public:
    explicit Blas(int device) : _device(device) {}
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
    ~Blas()
    {
        if(_handle != nullptr)
        {
            const device::ScopedDevice bind(_device);
            if(bind.bound())
                static_cast<void>(rocblas_destroy_handle(_handle));
        }
    }
    void create()
    {
        checkBlas(rocblas_create_handle(&_handle), "create grouped backward rocBLAS handle");
        checkBlas(rocblas_set_math_mode(_handle, rocblas_default_math), "set FP32 math mode");
        checkBlas(rocblas_set_pointer_mode(_handle, rocblas_pointer_mode_host), "set host scalars");
        checkBlas(rocblas_set_workspace(_handle, nullptr, 0), "release default BLAS workspace");
    }
    rocblas_handle get() const { return _handle; }

private:
    int _device;
    rocblas_handle _handle = nullptr;
};

struct Layout
{
    size_t packedQ, packedDo, scoreElements, blasOffset, blasBytes;
    int queryTile, keyTile;
    bool reuseQ;
    size_t bytes() const { return ALIGNMENT - 1 + blasOffset + blasBytes; }
};

Layout layoutFor(const Geometry& g, int queries, int keys)
{
    const auto rows = static_cast<size_t>(queries * g.heads);
    const auto packedQ = rows * static_cast<size_t>(g.dqk);
    const auto packedDo = rows * static_cast<size_t>(g.dv);
    const auto scores = rows * static_cast<size_t>(keys);
    // A single key tile may overwrite packed Q with dQ after its only dK GEMM.
    const bool reuseQ = keys == g.cols;
    const auto elements = packedQ + packedDo + (reuseQ ? 0 : packedQ) + 2 * scores + rows;
    const auto offset = (elements * sizeof(float) + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
    return {packedQ, packedDo, scores, offset, ALIGNMENT, queries, keys, reuseQ};
}

std::optional<Layout> query(rocblas_handle handle, const Problem& problem, Layout layout, size_t cap)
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
            continue;
        for(int k = 0; k < g.cols && status == rocblas_status_success; k += keyTile)
        {
            if(!distinct(k, keyTile, g.cols))
                continue;
            auto tile = g;
            tile.seq = std::min(queryTile, g.seq - q);
            tile.cols = std::min(keyTile, g.cols - k);
            for(int phase = 0; phase < 5; ++phase)
            {
                const auto result = gemm(handle, tile, phase, problem, {}, {}, q != 0, k != 0);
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
    if(layout.blasBytes > cap - layout.blasOffset - (ALIGNMENT - 1))
        return std::nullopt;
    return layout;
}

bool supportedEnvironment()
{
    const auto* numerics = std::getenv("ROCBLAS_CHECK_NUMERICS");
    return numerics == nullptr || std::strtol(numerics, nullptr, 0) == 0;
}

std::optional<Layout> groupedLayout(const MatchContext& context, const Problem& problem,
                                    size_t cap, std::unique_ptr<Blas>& blas)
{
    cap = std::min(cap, MAX_WORKSPACE);
    const auto& g = problem.g;
    int queryLimit = QUERY_TILE;
    while(queryLimit * g.heads > MAX_TILE_ROWS)
        queryLimit /= 2;
    const int queries = std::min(g.seq, queryLimit);
    const int keys = std::min(g.cols, KEY_TILE);
    const auto full = layoutFor(g, g.seq, g.cols);
    const auto queryTiled = layoutFor(g, queries, g.cols);
    const auto tiled = layoutFor(g, queries, keys);
    if(full.bytes() > cap && queryTiled.bytes() > cap && tiled.bytes() > cap)
        return std::nullopt;

    const device::ScopedDevice bind(context.deviceId);
    if(!bind.bound())
        badParam("cannot bind grouped backward workspace query device");
    blas = std::make_unique<Blas>(context.deviceId);
    blas->create();
    rocblas_initialize();
    // Preserve the fast one-shot schedule when it fits. When query tiling is
    // necessary, try keeping all keys in one GEMM before splitting dQ's sum.
    if(full.bytes() <= cap)
    {
        if(const auto result = query(blas->get(), problem, full, cap))
            return result;
    }
    if(queryTiled.bytes() <= cap && queries != g.seq)
    {
        if(const auto result = query(blas->get(), problem, queryTiled, cap))
            return result;
    }
    if(tiled.bytes() <= cap && keys != g.cols)
        return query(blas->get(), problem, tiled, cap);
    return std::nullopt;
}

class GroupedPlan final : public Plan
{
public:
    GroupedPlan(Problem problem, int device, Layout layout, std::unique_ptr<Blas> blas)
        : _problem(std::move(problem)), _device(device), _layout(layout), _blas(std::move(blas))
    {
    }

    size_t getWorkspaceSize(const Handle&) const override { return _layout.bytes(); }

    void execute(const Handle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t count,
                 void* workspace) const override
    {
        if(workspace == nullptr || deviceBuffers == nullptr)
            badParam("grouped backward requires buffers and workspace");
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
                badParam("invalid grouped backward operand address");
            ends[i] = start + bytes;
        }
        const auto raw = reinterpret_cast<uintptr_t>(workspace);
        if(raw > std::numeric_limits<uintptr_t>::max() - _layout.bytes())
            badParam("invalid grouped backward workspace address");
        for(size_t i = 0; i < b.size(); ++i)
        {
            const auto address = reinterpret_cast<uintptr_t>(b[i]);
            if(raw < ends[i] && address < raw + _layout.bytes())
                badParam("grouped backward workspace aliases an operand");
            for(size_t j = i + 1; j < b.size(); ++j)
                if((isOutput(i) || isOutput(j))
                   && address < ends[j] && reinterpret_cast<uintptr_t>(b[j]) < ends[i])
                    badParam("grouped backward gradient aliases another operand");
        }

        const auto stream = handle.getStream();
        int streamDevice = -1;
        checkHip(hipdnn_plugin_sdk::getDeviceFromStream(stream, &streamDevice), "query stream device");
        if(streamDevice != _device)
            badParam("grouped backward stream belongs to another device");
        const device::ScopedDevice bind(_device);
        if(!bind.bound())
            badParam("cannot bind grouped backward execution device");
        hipStreamCaptureStatus capture = hipStreamCaptureStatusInvalidated;
        checkHip(hipStreamIsCapturing(stream, &capture), "query stream capture status");
        if(capture == hipStreamCaptureStatusInvalidated)
            badParam("grouped backward stream capture is invalidated");

        auto* base = static_cast<unsigned char*>(workspace)
                     + (ALIGNMENT - raw % ALIGNMENT) % ALIGNMENT;
        Scratch scratch;
        scratch.q = reinterpret_cast<float*>(base);
        scratch.dout = scratch.q + _layout.packedQ;
        scratch.p = scratch.dout + _layout.packedDo;
        scratch.dq = _layout.reuseQ ? scratch.q : scratch.p;
        if(!_layout.reuseQ)
            scratch.p += _layout.packedQ;
        scratch.ds = scratch.p + _layout.scoreElements;
        scratch.delta = scratch.ds + _layout.scoreElements;

        // Serialize only host submission to this plan-owned handle. Concurrent GPU
        // executions require distinct workspace and non-overlapping output buffers.
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto blas = _blas->get();
        runtime::BlasStream bindStream(blas, stream);
        checkBlas(rocblas_set_workspace(blas, base + _layout.blasOffset, _layout.blasBytes),
                  "bind grouped backward caller workspace");
        // Reuse the same caller workspace for each independent batch, preserving
        // per-operand batch pitch and ordering on the execution stream.
        for(int batch = 0; batch < _problem.batch; ++batch)
        {
            auto operands = b;
            for(size_t i = 0; i < b.size(); ++i)
                operands[i] += batch * _problem.strides[i].batch;
            enqueue(stream, blas, operands, scratch);
        }
        bindStream.reset();
    }

private:
    void enqueue(hipStream_t stream, rocblas_handle blas, const Buffers& b,
                 const Scratch& scratch) const
    {
        const auto& g = _problem.g;
        for(int q = 0; q < g.seq; q += _layout.queryTile)
        {
            auto tile = g;
            tile.seq = std::min(_layout.queryTile, g.seq - q);
            checkHip(grouped_backward::pack(stream, tile, q, b[Q], b[DO], b[O], b[LSE],
                                            scratch.q, scratch.dout, scratch.delta),
                     "pack grouped Q and dO");
            for(int k = 0; k < g.cols; k += _layout.keyTile)
            {
                tile.cols = std::min(_layout.keyTile, g.cols - k);
                auto operands = b;
                for(const auto role : {K, V, DK, DV})
                    operands[role] += k * _problem.strides[role].seq;

                // Tiles recompute P and dS from Q, K, dO, V and saved O/LSE.
                // The first contributor overwrites each output (beta = 0);
                // later tiles accumulate in stream order with no atomics.
                checkBlas(gemm(blas, tile, 0, _problem, operands, scratch, false, false),
                          "grouped QK^T");
                checkBlas(gemm(blas, tile, 1, _problem, operands, scratch, false, false),
                          "grouped dO V^T");
                checkHip(grouped_backward::derivative(stream, tile, q, scratch.p, scratch.ds,
                                                      scratch.delta, b[LSE]),
                         "compute grouped P and dS");
                checkBlas(gemm(blas, tile, 2, _problem, operands, scratch, q != 0, false),
                          "grouped dV");
                checkBlas(gemm(blas, tile, 3, _problem, operands, scratch, q != 0, false),
                          "grouped dK");
                checkBlas(gemm(blas, tile, 4, _problem, operands, scratch, false, k != 0),
                          "grouped dQ");
            }
            checkHip(grouped_backward::scatter(stream, tile, q, scratch.dq, b[LSE], b[DQ]),
                     "scatter grouped dQ");
        }
    }

    Problem _problem;
    int _device;
    Layout _layout;
    std::unique_ptr<Blas> _blas;
    mutable std::mutex _mutex;
};
} // namespace

std::optional<BackwardSelection> selectBackward(const MatchContext& context, size_t cap)
{
    if(cap != 0 && supportedEnvironment())
    {
        if(const auto problem = match(context))
        {
            std::unique_ptr<Blas> blas;
            if(const auto layout = groupedLayout(context, *problem, cap, blas))
                return BackwardSelection{BackwardTier::Grouped, layout->bytes()};
        }
    }
    const auto bytes = fp32FallbackWorkspace(context, cap);
    if(!bytes)
        return std::nullopt;
    return BackwardSelection{*bytes == 0 ? BackwardTier::Scalar : BackwardTier::RowDelta, *bytes};
}

std::optional<size_t> backwardWorkspace(const MatchContext& context, size_t cap)
{
    const auto selected = selectBackward(context, cap);
    return selected ? std::optional<size_t>{selected->workspaceBytes} : std::nullopt;
}

std::unique_ptr<Plan> makeBackwardPlan(const MatchContext& context, size_t cap)
{
    if(cap != 0 && supportedEnvironment())
    {
        if(auto problem = match(context))
        {
            std::unique_ptr<Blas> blas;
            if(const auto layout = groupedLayout(context, *problem, cap, blas))
            {
                const device::ScopedDevice bind(context.deviceId);
                if(!bind.bound())
                    badParam("cannot bind grouped backward preparation device");
                checkHip(grouped_backward::resolveKernels(), "resolve grouped backward kernels");
                return std::make_unique<GroupedPlan>(
                    std::move(*problem), context.deviceId, *layout, std::move(blas));
            }
        }
    }
    return makeFp32FallbackPlan(context, cap);
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine
