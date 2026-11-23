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
using runtime::badParam;
using runtime::checkBlas;
using runtime::checkHip;
constexpr int D = 64;
constexpr size_t ALIGNMENT = 256;
constexpr size_t MAX_WORKSPACE = 64 * size_t{1024} * 1024;
enum Role { Q, K, V, O, DO, LSE, DQ, DK, DV, COUNT };
using Buffers = std::array<float*, COUNT>;

struct Problem
{
    Geometry g;
    std::array<int64_t, COUNT> uids;
};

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
       || p->masked || p->windowLeft != bwd::NO_WINDOW || p->windowRight != bwd::NO_WINDOW
       || p->paddingMask || p->ragged.any() || p->biasUid != bwd::NO_UID
       || p->dbiasUid != bwd::NO_UID || p->dropoutP != 0
       || p->scaleSource != bwd::ScaleSource::VALUE || !std::isfinite(p->scaleValue))
        return std::nullopt;

    constexpr std::array<std::array<int64_t, 4>, 5> shapes{{
        {32, 512, 32, 2}, {128, 512, 16, 4}, {256, 256, 8, 2},
        {32, 1024, 32, 8}, {17, 512, 32, 2}}};
    const std::array shape{p->seqLenQ, p->seqLenKv, p->numHeads, p->numKvHeads};
    if(std::find(shapes.begin(), shapes.end(), shape) == shapes.end())
        return std::nullopt;

    for(const auto& strides : {p->q, p->o, p->dO, p->dQ})
        if(strides.head != D || strides.seq != D * p->numHeads)
            return std::nullopt;
    for(const auto& strides : {p->k, p->v, p->dK, p->dV})
        if(strides.head != D || strides.seq != D * p->numKvHeads)
            return std::nullopt;
    // Saved LSE is a scalar per query row; accept both compact stats orders.
    if(!((p->stats.seq == 1 && p->stats.head == p->seqLenQ)
         || (p->stats.head == 1 && p->stats.seq == p->numHeads)))
        return std::nullopt;

    const auto& a = context.graph.getNodeWrapper(0)
                        .attributesAs<bwd::data_objects::SdpaBackwardAttributes>();
    if(a.seed_tensor_uid().has_value() || a.offset_tensor_uid().has_value()
       || a.dropout_mask_tensor_uid().has_value() || a.dropout_scale_tensor_uid().has_value()
       || a.dropout_scale_inv_tensor_uid().has_value() || a.seq_len_q_tensor_uid().has_value()
       || a.seq_len_kv_tensor_uid().has_value())
        return std::nullopt;
    Problem problem{{static_cast<int>(p->seqLenQ), static_cast<int>(p->seqLenKv),
                     static_cast<int>(p->numHeads), static_cast<int>(p->numKvHeads),
                     p->scaleValue, p->stats.seq, p->stats.head},
                    {a.q_tensor_uid(), a.k_tensor_uid(), a.v_tensor_uid(), a.o_tensor_uid(),
                     a.do_tensor_uid(), a.stats_tensor_uid(), a.dq_tensor_uid(),
                     a.dk_tensor_uid(), a.dv_tensor_uid()}};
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
    float* p = nullptr;
    float* ds = nullptr;
    float* delta = nullptr;
};

// Encode the five GEMMs once so size query and execution use identical geometry.
// rocBLAS sees the physical row-major matrices as their column-major transposes.
rocblas_status gemm(rocblas_handle handle, const Geometry& g, int phase,
                    const Buffers& b, const Scratch& s)
{
    constexpr auto N = rocblas_operation_none;
    constexpr auto T = rocblas_operation_transpose;
    const int m = g.group() * g.seq;
    const int ldKv = g.kvHeads * D;
    const rocblas_stride packed = m * D;
    const rocblas_stride scores = m * g.cols;
    const float one = 1.0F;
    const float zero = 0.0F;
    const auto submit = [&](rocblas_operation ta, rocblas_operation tb, int x, int y, int z,
                            const float& alpha, const float* a, int lda, rocblas_stride sa,
                            const float* rhs, int ldb, rocblas_stride sb,
                            float* c, int ldc, rocblas_stride sc) {
        return rocblas_sgemm_strided_batched(handle, ta, tb, x, y, z, &alpha, a, lda, sa,
                                            rhs, ldb, sb, &zero, c, ldc, sc, g.kvHeads);
    };
    switch(phase)
    {
    case 0: // QK^T
        return submit(T, N, g.cols, m, D, one, b[K], ldKv, D, s.q, D, packed,
                      s.p, g.cols, scores);
    case 1: // dO V^T
        return submit(T, N, g.cols, m, D, one, b[V], ldKv, D, s.dout, D, packed,
                      s.ds, g.cols, scores);
    case 2: // dV = P^T dO
        return submit(N, T, D, g.cols, m, one, s.dout, D, packed, s.p, g.cols, scores,
                      b[DV], ldKv, D);
    case 3: // dK = scale dS^T Q
        return submit(N, T, D, g.cols, m, g.scale, s.q, D, packed, s.ds, g.cols, scores,
                      b[DK], ldKv, D);
    default: // dQ = scale dS K; Q is dead and can be overwritten.
        return submit(N, N, D, m, g.cols, g.scale, b[K], ldKv, D, s.ds, g.cols, scores,
                      s.q, D, packed);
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
    size_t bytes() const { return ALIGNMENT - 1 + blasOffset + blasBytes; }
};

std::optional<Layout> query(rocblas_handle handle, const Geometry& g, size_t cap)
{
    cap = std::min(cap, MAX_WORKSPACE);
    const auto rows = static_cast<size_t>(g.rows());
    const auto packed = rows * D;
    const auto scores = rows * static_cast<size_t>(g.cols);
    const auto offset = ((2 * packed + 2 * scores + rows) * sizeof(float) + ALIGNMENT - 1)
                        / ALIGNMENT * ALIGNMENT;
    if(cap < offset + ALIGNMENT - 1)
        return std::nullopt;

    checkBlas(rocblas_start_device_memory_size_query(handle), "start grouped BLAS workspace query");
    auto status = rocblas_status_success;
    for(int phase = 0; phase < 5; ++phase)
    {
        const auto result = gemm(handle, g, phase, {}, {});
        if(!runtime::isQueryStatus(result))
        {
            status = result;
            break;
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
    return Layout{packed, scores, offset, bytes};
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
        const auto& g = _problem.g;
        for(size_t i = 0; i < b.size(); ++i)
        {
            b[i] = static_cast<float*>(
                hipdnn_plugin_sdk::findDeviceBuffer(_problem.uids[i], deviceBuffers, count).ptr);
            const auto start = reinterpret_cast<uintptr_t>(b[i]);
            const bool kv = i == K || i == V || i == DK || i == DV;
            const auto elements = i == LSE ? g.rows() : kv ? g.cols * g.kvHeads * D : g.rows() * D;
            const size_t bytes = sizeof(float) * static_cast<size_t>(elements);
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
            for(size_t j = std::max(i + 1, static_cast<size_t>(DQ)); j < b.size(); ++j)
                if(address < ends[j] && reinterpret_cast<uintptr_t>(b[j]) < ends[i])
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
        scratch.ds = scratch.p + _layout.scoreElements;
        scratch.delta = scratch.ds + _layout.scoreElements;

        // Serialize only host submission to this plan-owned handle. Concurrent GPU
        // executions require distinct workspace and non-overlapping output buffers.
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto blas = _blas->get();
        runtime::BlasStream bindStream(blas, stream);
        checkBlas(rocblas_set_workspace(blas, base + _layout.blasOffset, _layout.blasBytes),
                  "bind grouped backward caller workspace");
        checkHip(grouped_backward::pack(stream, g, b[Q], b[DO], b[O], scratch.q,
                                        scratch.dout, scratch.delta), "pack grouped Q and dO");
        checkBlas(gemm(blas, g, 0, b, scratch), "grouped QK^T");
        checkBlas(gemm(blas, g, 1, b, scratch), "grouped dO V^T");
        checkHip(grouped_backward::derivative(stream, g, scratch.p, scratch.ds, scratch.delta,
                                              b[LSE]), "compute grouped P and dS");
        checkBlas(gemm(blas, g, 2, b, scratch), "grouped dV");
        checkBlas(gemm(blas, g, 3, b, scratch), "grouped dK");
        checkBlas(gemm(blas, g, 4, b, scratch), "grouped dQ");
        checkHip(grouped_backward::scatter(stream, g, scratch.q, b[DQ]), "scatter grouped dQ");
        bindStream.reset();
    }

private:
    Problem _problem;
    int _device;
    Layout _layout;
    std::unique_ptr<Blas> _blas;
    mutable std::mutex _mutex;
};
} // namespace

std::optional<size_t> backwardWorkspace(const MatchContext& context, size_t cap)
{
    const auto problem = match(context);
    if(!problem || !supportedEnvironment())
        return std::nullopt;
    const device::ScopedDevice bind(context.deviceId);
    if(!bind.bound())
        badParam("cannot bind grouped backward workspace query device");
    Blas blas(context.deviceId);
    blas.create();
    rocblas_initialize();
    const auto layout = query(blas.get(), problem->g, cap);
    return layout ? std::optional<size_t>{layout->bytes()} : std::nullopt;
}

std::unique_ptr<Plan> makeBackwardPlan(const MatchContext& context, size_t cap)
{
    const auto problem = match(context);
    if(!problem || !supportedEnvironment())
        return nullptr;
    const device::ScopedDevice bind(context.deviceId);
    if(!bind.bound())
        badParam("cannot bind grouped backward preparation device");
    auto blas = std::make_unique<Blas>(context.deviceId);
    blas->create();
    rocblas_initialize();
    const auto layout = query(blas->get(), problem->g, cap);
    if(!layout)
        return nullptr;
    checkHip(grouped_backward::resolveKernels(), "resolve grouped backward kernels");
    return std::make_unique<GroupedPlan>(*problem, context.deviceId, *layout, std::move(blas));
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine
