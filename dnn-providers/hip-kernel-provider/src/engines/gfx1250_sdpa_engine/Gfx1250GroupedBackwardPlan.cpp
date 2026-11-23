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
using grouped_backward::ScoreTile;
using runtime::badParam;
using runtime::checkBlas;
using runtime::checkHip;
constexpr int D = 64;
constexpr size_t ALIGNMENT = 256;
constexpr size_t MAX_WORKSPACE = 64 * size_t{1024} * 1024;
constexpr int MAX_SEQUENCE = 8192;
constexpr int MAX_HEADS = 64;
constexpr int QUERY_TILE = 128;
constexpr int MAX_TILE_ROWS = 2048;
constexpr int KEY_TILE = 512;
enum Role { Q, K, V, O, DO, LSE, DQ, DK, DV, BIAS, DBIAS, COUNT };
using Buffers = std::array<float*, COUNT>;

struct Problem
{
    Geometry g;
    ScoreTile scoreTile;
    bool legacy;
    std::array<int64_t, COUNT> uids;
    std::array<size_t, COUNT> bytes;
};

// The shared matcher validates score tensor dimensions, unit key stride and
// non-overlap of dBias elements. Bound the full addressed span (including any
// padding) separately so alias checks and device offsets cover every plane.
std::optional<size_t> scoreBytes(const bwd::SdpaBwdProblem& p, const bwd::Strides& strides)
{
    constexpr auto limit = std::numeric_limits<int32_t>::max();
    if(strides.seq < 0 || strides.seq > limit || strides.head < 0 || strides.head > limit)
        return std::nullopt;
    const auto elements = (p.seqLenQ - 1) * strides.seq + (p.numHeads - 1) * strides.head
                          + p.seqLenKv;
    if(elements > limit / static_cast<int>(sizeof(float)))
        return std::nullopt;
    return static_cast<size_t>(elements) * sizeof(float);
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
    if(p == nullptr || p->dtype != bwd::data_objects::DataType::FLOAT || p->batch != 1
       || p->headDimQk != D || p->headDimV != D || p->numVHeads != p->numKvHeads
       || p->seqLenQ < 1 || p->seqLenQ > MAX_SEQUENCE || p->seqLenKv < 1
       || p->seqLenKv > MAX_SEQUENCE || p->numHeads > MAX_HEADS
       || p->numKvHeads < 1 || p->numHeads <= p->numKvHeads
       || p->paddingMask || p->ragged.any() || p->dropoutP != 0
       || p->scaleSource != bwd::ScaleSource::VALUE || !std::isfinite(p->scaleValue))
        return std::nullopt;

    constexpr std::array<std::array<int64_t, 4>, 5> shapes{{
        {32, 512, 32, 2}, {128, 512, 16, 4}, {256, 256, 8, 2},
        {32, 1024, 32, 8}, {17, 512, 32, 2}}};
    const std::array shape{p->seqLenQ, p->seqLenKv, p->numHeads, p->numKvHeads};
    const bool legacy = !p->masked && p->biasUid == bwd::NO_UID
                        && std::find(shapes.begin(), shapes.end(), shape) != shapes.end();

    for(const auto& strides : {p->q, p->o, p->dO, p->dQ})
        if(strides.head != D || (p->seqLenQ > 1 && strides.seq != D * p->numHeads))
            return std::nullopt;
    for(const auto& strides : {p->k, p->v, p->dK, p->dV})
        if((p->numKvHeads > 1 && strides.head != D)
           || (p->seqLenKv > 1 && strides.seq != D * p->numKvHeads))
            return std::nullopt;
    // Saved LSE is a scalar per query row; accept both compact stats orders.
    if(!(((p->seqLenQ == 1 || p->stats.seq == 1) && p->stats.head == p->seqLenQ)
         || (p->stats.head == 1 && (p->seqLenQ == 1 || p->stats.seq == p->numHeads))))
        return std::nullopt;

    const auto& a = context.graph.getNodeWrapper(0)
                        .attributesAs<bwd::data_objects::SdpaBackwardAttributes>();
    if(a.seed_tensor_uid().has_value() || a.offset_tensor_uid().has_value()
       || a.dropout_mask_tensor_uid().has_value() || a.dropout_scale_tensor_uid().has_value()
       || a.dropout_scale_inv_tensor_uid().has_value() || a.seq_len_q_tensor_uid().has_value()
       || a.seq_len_kv_tensor_uid().has_value()
       || (a.attn_mask_tensor_uid().has_value() && p->biasUid == bwd::NO_UID)
       || (a.dbias_tensor_uid().has_value() && p->dbiasUid == bwd::NO_UID))
        return std::nullopt;
    const Geometry g{static_cast<int>(p->seqLenQ), static_cast<int>(p->seqLenKv),
                     static_cast<int>(p->numHeads), static_cast<int>(p->numKvHeads),
                     p->scaleValue, p->stats.seq, p->stats.head};
    const ScoreTile scoreTile{0, 0, static_cast<int>(p->diagonalOffset),
                             p->windowLeft, p->windowRight, p->biasStrides.seq,
                             p->biasStrides.head, p->dbiasStrides.seq, p->dbiasStrides.head,
                             p->dbiasUid != bwd::NO_UID && p->biasBroadcastHead};
    Problem problem{g, scoreTile, legacy,
                    {a.q_tensor_uid(), a.k_tensor_uid(), a.v_tensor_uid(), a.o_tensor_uid(),
                     a.do_tensor_uid(), a.stats_tensor_uid(), a.dq_tensor_uid(),
                     a.dk_tensor_uid(), a.dv_tensor_uid(), p->biasUid, p->dbiasUid}, {}};
    if(std::find(problem.uids.begin(), problem.uids.begin() + BIAS, bwd::NO_UID)
       != problem.uids.begin() + BIAS)
        return std::nullopt;
    const auto qBytes = static_cast<size_t>(g.rows()) * D * sizeof(float);
    const auto kvBytes = static_cast<size_t>(g.cols * g.kvHeads) * D * sizeof(float);
    problem.bytes = {qBytes, kvBytes, kvBytes, qBytes, qBytes,
                     static_cast<size_t>(g.rows()) * sizeof(float), qBytes, kvBytes, kvBytes, 0, 0};
    for(const auto role : {BIAS, DBIAS})
    {
        if(problem.uids[role] == bwd::NO_UID)
            continue;
        const auto bytes = scoreBytes(*p, role == BIAS ? p->biasStrides : p->dbiasStrides);
        if(!bytes)
            return std::nullopt;
        problem.bytes[role] = *bytes;
    }
    auto sorted = problem.uids;
    const auto end = std::remove(sorted.begin(), sorted.end(), bwd::NO_UID);
    std::sort(sorted.begin(), end);
    if(std::adjacent_find(sorted.begin(), end) != end)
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
                    const Buffers& b, const Scratch& s, bool accumulateKv, bool accumulateQ)
{
    constexpr auto N = rocblas_operation_none;
    constexpr auto T = rocblas_operation_transpose;
    const int m = g.group() * g.seq;
    const int ldKv = g.kvHeads * D;
    const rocblas_stride packed = m * D;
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
        return submit(T, N, g.cols, m, D, one, zero, b[K], ldKv, D, s.q, D, packed,
                      s.p, g.cols, scores);
    case 1: // dO V^T
        return submit(T, N, g.cols, m, D, one, zero, b[V], ldKv, D, s.dout, D, packed,
                      s.ds, g.cols, scores);
    case 2: // dV = P^T dO
        return submit(N, T, D, g.cols, m, one, betaKv, s.dout, D, packed, s.p, g.cols,
                      scores, b[DV], ldKv, D);
    case 3: // dK = scale dS^T Q
        return submit(N, T, D, g.cols, m, g.scale, betaKv, s.q, D, packed, s.ds, g.cols,
                      scores, b[DK], ldKv, D);
    default: // dQ = scale dS K
        return submit(N, N, D, m, g.cols, g.scale, betaQ, b[K], ldKv, D, s.ds, g.cols,
                      scores, s.dq, D, packed);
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
    size_t packedElements, scoreElements, blasOffset, blasBytes;
    int queryTile, keyTile;
    size_t bytes() const { return ALIGNMENT - 1 + blasOffset + blasBytes; }
};

std::optional<Layout> query(rocblas_handle handle, const Problem& problem, size_t cap)
{
    cap = std::min(cap, MAX_WORKSPACE);
    const auto& g = problem.g;
    // Keep the score/packing footprint below 10 MiB even at maximum heads,
    // leaving space for rocBLAS under the engine's 16 MiB workspace cap.
    int queryLimit = QUERY_TILE;
    while(queryLimit * g.heads > MAX_TILE_ROWS)
        queryLimit /= 2;
    const int queryTile = problem.legacy ? g.seq : std::min(g.seq, queryLimit);
    const int keyTile = problem.legacy ? g.cols : std::min(g.cols, KEY_TILE);
    const auto rows = static_cast<size_t>(queryTile * g.heads);
    const auto packed = rows * D;
    const auto scores = rows * static_cast<size_t>(keyTile);
    const auto packedMatrices = problem.legacy ? 2 : size_t{3};
    const auto offset
        = ((packedMatrices * packed + 2 * scores + rows) * sizeof(float) + ALIGNMENT - 1)
          / ALIGNMENT * ALIGNMENT;
    if(cap < offset + ALIGNMENT - 1)
        return std::nullopt;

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
                const auto result = gemm(handle, tile, phase, {}, {}, q != 0, k != 0);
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
    bytes = std::max(bytes, ALIGNMENT);
    if(bytes > cap - offset - (ALIGNMENT - 1))
        return std::nullopt;
    return Layout{packed, scores, offset, bytes, queryTile, keyTile};
}

bool supportedEnvironment()
{
    const auto* numerics = std::getenv("ROCBLAS_CHECK_NUMERICS");
    return numerics == nullptr || std::strtol(numerics, nullptr, 0) == 0;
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
        const auto isOutput = [](size_t i) { return (i >= DQ && i <= DV) || i == DBIAS; };
        for(size_t i = 0; i < b.size(); ++i)
        {
            const auto bytes = _problem.bytes[i];
            if(bytes == 0)
                continue;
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
            if(b[i] == nullptr)
                continue;
            const auto address = reinterpret_cast<uintptr_t>(b[i]);
            if(raw < ends[i] && address < raw + _layout.bytes())
                badParam("grouped backward workspace aliases an operand");
            for(size_t j = i + 1; j < b.size(); ++j)
                if(b[j] != nullptr && (isOutput(i) || isOutput(j))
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
        scratch.dout = scratch.q + _layout.packedElements;
        scratch.p = scratch.dout + _layout.packedElements;
        // The legacy one-shot schedule can reuse packed Q after its only dK
        // GEMM; tiled execution keeps Q live across the key tiles.
        scratch.dq = _problem.legacy ? scratch.q : scratch.p;
        if(!_problem.legacy)
            scratch.p += _layout.packedElements;
        scratch.ds = scratch.p + _layout.scoreElements;
        scratch.delta = scratch.ds + _layout.scoreElements;

        // Serialize only host submission to this plan-owned handle. Concurrent GPU
        // executions require distinct workspace and non-overlapping output buffers.
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto blas = _blas->get();
        runtime::BlasStream bindStream(blas, stream);
        checkBlas(rocblas_set_workspace(blas, base + _layout.blasOffset, _layout.blasBytes),
                  "bind grouped backward caller workspace");
        enqueue(stream, blas, b, scratch);
        bindStream.reset();
    }

private:
    void enqueue(hipStream_t stream, rocblas_handle blas, const Buffers& b,
                 const Scratch& scratch) const
    {
        const auto& g = _problem.g;
        auto scores = _problem.scoreTile;
        for(int q = 0; q < g.seq; q += _layout.queryTile)
        {
            auto tile = g;
            tile.seq = std::min(_layout.queryTile, g.seq - q);
            scores.queryBegin = q;
            const auto qOffset = q * g.heads * D;
            checkHip(grouped_backward::pack(stream, tile, b[Q] + qOffset, b[DO] + qOffset,
                                            b[O] + qOffset, scratch.q, scratch.dout,
                                            scratch.delta), "pack grouped Q and dO");
            for(int k = 0; k < g.cols; k += _layout.keyTile)
            {
                tile.cols = std::min(_layout.keyTile, g.cols - k);
                scores.keyBegin = k;
                const auto kvOffset = k * g.kvHeads * D;
                auto operands = b;
                for(const auto role : {K, V, DK, DV})
                    operands[role] += kvOffset;

                // Tiles recompute P and dS from Q, K, dO, V and saved O/LSE.
                // The first contributor overwrites each output (beta = 0);
                // later tiles accumulate in stream order with no atomics.
                checkBlas(gemm(blas, tile, 0, operands, scratch, false, false), "grouped QK^T");
                checkBlas(gemm(blas, tile, 1, operands, scratch, false, false), "grouped dO V^T");
                if(_problem.legacy)
                    checkHip(grouped_backward::derivative(stream, tile, scratch.p, scratch.ds,
                                                          scratch.delta, b[LSE]),
                             "compute grouped P and dS");
                else
                    checkHip(grouped_backward::derivativeTile(stream, tile, scores, scratch.p,
                                              scratch.ds, scratch.delta, b[LSE], b[BIAS], b[DBIAS]),
                             "compute grouped P and dS tile");
                checkBlas(gemm(blas, tile, 2, operands, scratch, q != 0, false), "grouped dV");
                checkBlas(gemm(blas, tile, 3, operands, scratch, q != 0, false), "grouped dK");
                checkBlas(gemm(blas, tile, 4, operands, scratch, false, k != 0), "grouped dQ");
            }
            checkHip(grouped_backward::scatter(stream, tile, scratch.dq, b[DQ] + qOffset),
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

std::optional<size_t> backwardWorkspace(const MatchContext& context, size_t cap)
{
    if(cap == 0)
    {
        return fp32FallbackWorkspace(context);
    }
    const auto problem = match(context);
    if(!problem || !supportedEnvironment())
    {
        return fp32FallbackWorkspace(context);
    }
    const device::ScopedDevice bind(context.deviceId);
    if(!bind.bound())
        badParam("cannot bind grouped backward workspace query device");
    Blas blas(context.deviceId);
    blas.create();
    rocblas_initialize();
    const auto layout = query(blas.get(), *problem, cap);
    return layout ? std::optional<size_t>{layout->bytes()} : fp32FallbackWorkspace(context);
}

std::unique_ptr<Plan> makeBackwardPlan(const MatchContext& context, size_t cap)
{
    if(cap == 0)
    {
        return makeFp32FallbackPlan(context);
    }
    const auto problem = match(context);
    if(!problem || !supportedEnvironment())
    {
        return makeFp32FallbackPlan(context);
    }
    const device::ScopedDevice bind(context.deviceId);
    if(!bind.bound())
        badParam("cannot bind grouped backward preparation device");
    auto blas = std::make_unique<Blas>(context.deviceId);
    blas->create();
    rocblas_initialize();
    const auto layout = query(blas->get(), *problem, cap);
    if(!layout)
    {
        blas.reset();
        return makeFp32FallbackPlan(context);
    }
    checkHip(grouped_backward::resolveKernels(!problem->legacy, problem->scoreTile.reduceDbias),
             "resolve grouped backward kernels");
    return std::make_unique<GroupedPlan>(*problem, context.deviceId, *layout, std::move(blas));
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine
