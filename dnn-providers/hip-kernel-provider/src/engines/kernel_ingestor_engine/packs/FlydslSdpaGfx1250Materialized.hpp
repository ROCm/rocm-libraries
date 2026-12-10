// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <rocblas/rocblas.h>

#if defined(HIPDNN_HAS_HIPBLASLT)
#include <hipblaslt/hipblaslt-version.h>
#endif

#include "device/ScopedDevice.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::materialized_sdpa
{

using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::PreparedDispatch;

// Single-batch FP32, with unit stride in the innermost dimension. Strides are in
// elements and ordered Q, K, V, O, LSE. For top-left causal attention, cols is
// the reachable KV length (min(seqQ, seqKV)), not the physical KV length.
struct Shape
{
    int32_t seqQ, heads, kvHeads, cols, width;
    bool causal;
    float scale;
    std::array<int64_t, 5> seqStrides, headStrides;
    bool splitQueries = false;
};

inline const std::vector<KernelArgument>& signature()
{
    static const KernelArgument s_pointer{"global_buffer", sizeof(void*), 0, ""};
    static const KernelArgument s_i32{"by_value", sizeof(int32_t), 0, ""};
    static const KernelArgument s_f32{"by_value", sizeof(float), 0, ""};
    static const KernelArgument s_i64{"by_value", sizeof(int64_t), 0, ""};
    // Q, K, V, O, LSE, scores, table; seqQ, heads, kvHeads, cols, phase;
    // scale; Q/K/V/O head strides, LSE sequence/head strides, causal.
    static const std::vector<KernelArgument> s_args{
        s_pointer, s_pointer, s_pointer, s_pointer, s_pointer, s_pointer, s_pointer,
        s_i32,     s_i32,     s_i32,     s_i32,     s_i32,     s_f32,     s_i64,
        s_i64,     s_i64,     s_i64,     s_i64,     s_i64,     s_i64};
    return s_args;
}

namespace detail
{
constexpr unsigned int THREADS = 128;
constexpr int32_t MAX_COLS = 1024; // The largest row the local normalization helper handles.
constexpr size_t ALIGNMENT = 256;
constexpr size_t MAX_WORKSPACE = size_t{64} * 1024 * 1024;
constexpr size_t TABLE_COUNT = 5;
static_assert(sizeof(void*) == sizeof(uint64_t), "device table ABI uses uint64_t addresses");

#if defined(HIPBLASLT_VERSION_MAJOR) && defined(HIPBLASLT_VERSION_MINOR) \
    && defined(HIPBLASLT_VERSION_PATCH)
constexpr bool HAS_NATIVE_BLASLT_BATCH
    = HIPBLASLT_VERSION_MAJOR > 1
      || (HIPBLASLT_VERSION_MAJOR == 1
          && (HIPBLASLT_VERSION_MINOR > 4
              || (HIPBLASLT_VERSION_MINOR == 4 && HIPBLASLT_VERSION_PATCH >= 1)));
#else
constexpr bool HAS_NATIVE_BLASLT_BATCH = false;
#endif

[[noreturn]] inline void badParam(const char* message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   std::string("materialized SDPA: ") + message);
}

inline void checkHip(hipError_t status, const char* operation)
{
    if(status != hipSuccess)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            std::string("materialized SDPA: ") + operation + ": " + hipGetErrorString(status));
    }
}

inline void checkBlas(rocblas_status status, const char* operation)
{
    if(status != rocblas_status_success)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       std::string("materialized SDPA: ")
                                                           + operation + ": "
                                                           + rocblas_status_to_string(status));
    }
}

inline bool isQueryStatus(rocblas_status status)
{
    return status == rocblas_status_success || status == rocblas_status_size_increased
           || status == rocblas_status_size_unchanged;
}

inline size_t alignUp(size_t size)
{
    if(size > MAX_WORKSPACE)
    {
        badParam("workspace exceeds the size limit");
    }
    return (size + ALIGNMENT - 1) & ~(ALIGNMENT - 1);
}

struct Layout
{
    size_t rows;
    size_t tableOffset;
    size_t blasOffset;
    size_t blasBytes = 0;

    size_t bytes() const
    {
        // The caller's base address need not already be aligned. All region offsets
        // are relative to the first aligned address in the allocation.
        return ALIGNMENT - 1 + blasOffset + blasBytes;
    }

    void setBlasBytes(size_t size)
    {
        // rocblas_set_workspace(nullptr, 0) leaves allocation management enabled.
        // Bind a nonempty caller region even on a backend that reports zero scratch.
        blasBytes = std::max(ALIGNMENT, alignUp(size));
        if(bytes() > MAX_WORKSPACE)
        {
            badParam("workspace exceeds the size limit");
        }
    }
};

inline bool usesStrided(const Shape& shape)
{
    // One KV head broadcasts with stride zero. MHA has uniform head strides.
    // For the remaining GQA ratios use tables to keep two GEMM submissions.
    return shape.kvHeads == 1 || shape.kvHeads == shape.heads;
}

inline Layout layoutFor(const Shape& s)
{
    if(s.seqQ <= 0 || s.heads <= 0 || s.kvHeads <= 0 || s.heads % s.kvHeads != 0 || s.cols <= 0
       || s.cols > MAX_COLS || s.width <= 0 || !std::isfinite(s.scale))
    {
        badParam("invalid shape");
    }

    const auto cols = static_cast<size_t>(s.cols);
    const auto heads = static_cast<size_t>(s.heads);
    // Bound the grid, score and table arithmetic before multiplying. The table
    // indexing in phase 0 also uses signed int32.
    if(heads > MAX_WORKSPACE / (sizeof(uint64_t) * TABLE_COUNT)
       || static_cast<size_t>(s.seqQ) > MAX_WORKSPACE / sizeof(float) / cols / heads)
    {
        badParam("workspace exceeds the size limit");
    }
    Layout layout{};
    layout.rows = static_cast<size_t>(s.seqQ) * heads;
    layout.tableOffset = alignUp(layout.rows * cols * sizeof(float));
    layout.blasOffset = layout.tableOffset
                        + (usesStrided(s) ? 0 : alignUp(heads * TABLE_COUNT * sizeof(uint64_t)));
    layout.setBlasBytes(0);

    for(size_t i = 0; i < s.seqStrides.size(); ++i)
    {
        const bool kv = i == 1 || i == 2;
        const int64_t seq = kv ? s.cols : s.seqQ;
        const int64_t nheads = kv ? s.kvHeads : s.heads;
        const int64_t width = i == 4 ? 1 : s.width;
        const int64_t seqStride = s.seqStrides[i];
        const int64_t headStride = s.headStrides[i];
        constexpr auto MAX_ELEMENTS
            = std::numeric_limits<std::ptrdiff_t>::max() / static_cast<int64_t>(sizeof(float));
        if(seqStride < width || headStride < width
           || (i != 4 && seqStride > std::numeric_limits<rocblas_int>::max())
           || headStride > MAX_ELEMENTS / nheads || seqStride > MAX_ELEMENTS / seq)
        {
            badParam("invalid operand strides");
        }
        const int64_t seqSpan = (seq - 1) * seqStride;
        const int64_t headSpan = (nheads - 1) * headStride;
        if(seqSpan > MAX_ELEMENTS - headSpan - width
           || (seq > 1 && nheads > 1 && seqStride < headSpan + width
               && headStride < seqSpan + width))
        {
            badParam("overlapping or overflowing operand strides");
        }
    }
    return layout;
}

inline rocblas_status qk(rocblas_handle handle,
                         const Shape& s,
                         const float* const* k,
                         const float* const* q,
                         float* const* scores)
{
    // A row-major [query, key] score matrix is seen by BLAS as [key, query].
    // Scale is applied by the softmax, not the GEMM.
    constexpr float ONE = 1.0F;
    constexpr float ZERO = 0.0F;
    return rocblas_sgemm_batched(handle,
                                 rocblas_operation_transpose,
                                 rocblas_operation_none,
                                 s.cols,
                                 s.seqQ,
                                 s.width,
                                 &ONE,
                                 k,
                                 static_cast<rocblas_int>(s.seqStrides[1]),
                                 q,
                                 static_cast<rocblas_int>(s.seqStrides[0]),
                                 &ZERO,
                                 scores,
                                 s.cols,
                                 s.heads);
}

inline rocblas_status pv(rocblas_handle handle,
                         const Shape& s,
                         const float* const* v,
                         const float* const* probabilities,
                         float* const* o)
{
    // BLAS sees the row-major [query, width] output as [width, query].
    constexpr float ONE = 1.0F;
    constexpr float ZERO = 0.0F;
    return rocblas_sgemm_batched(handle,
                                 rocblas_operation_none,
                                 rocblas_operation_none,
                                 s.width,
                                 s.seqQ,
                                 s.cols,
                                 &ONE,
                                 v,
                                 static_cast<rocblas_int>(s.seqStrides[2]),
                                 probabilities,
                                 s.cols,
                                 &ZERO,
                                 o,
                                 static_cast<rocblas_int>(s.seqStrides[3]),
                                 s.heads);
}

inline rocblas_status
    qkStrided(rocblas_handle handle, const Shape& s, const float* k, const float* q, float* scores)
{
    constexpr float ONE = 1.0F;
    constexpr float ZERO = 0.0F;
    return rocblas_sgemm_strided_batched(handle,
                                         rocblas_operation_transpose,
                                         rocblas_operation_none,
                                         s.cols,
                                         s.seqQ,
                                         s.width,
                                         &ONE,
                                         k,
                                         static_cast<rocblas_int>(s.seqStrides[1]),
                                         s.kvHeads == 1 ? 0 : s.headStrides[1],
                                         q,
                                         static_cast<rocblas_int>(s.seqStrides[0]),
                                         s.headStrides[0],
                                         &ZERO,
                                         scores,
                                         s.cols,
                                         static_cast<int64_t>(s.cols) * s.seqQ,
                                         s.heads);
}

inline rocblas_status pvStrided(
    rocblas_handle handle, const Shape& s, const float* v, const float* probabilities, float* o)
{
    constexpr float ONE = 1.0F;
    constexpr float ZERO = 0.0F;
    return rocblas_sgemm_strided_batched(handle,
                                         rocblas_operation_none,
                                         rocblas_operation_none,
                                         s.width,
                                         s.seqQ,
                                         s.cols,
                                         &ONE,
                                         v,
                                         static_cast<rocblas_int>(s.seqStrides[2]),
                                         s.kvHeads == 1 ? 0 : s.headStrides[2],
                                         probabilities,
                                         s.cols,
                                         static_cast<int64_t>(s.cols) * s.seqQ,
                                         &ZERO,
                                         o,
                                         static_cast<rocblas_int>(s.seqStrides[3]),
                                         s.headStrides[3],
                                         s.heads);
}

// Owned by one plan (or temporary size query) and created and destroyed on its
// device. Creating the handle and releasing its default allocation are prep-only.
class BlasHandle
{
public:
    struct SharedBlas
    {
        std::mutex mutex;
        rocblas_handle handle = nullptr;
    };

    static void checkEnvironment()
    {
        // rocBLAS numerical checking can synchronize and allocate extra memory.
        if(const auto* numerics = std::getenv("ROCBLAS_CHECK_NUMERICS");
           numerics != nullptr && std::strtol(numerics, nullptr, 0) != 0)
        {
            badParam("ROCBLAS_CHECK_NUMERICS is incompatible with this dispatch");
        }
        if constexpr(!HAS_NATIVE_BLASLT_BATCH)
        {
            // Older rocBLAS/hipBLASLt integrations copy pointer arrays back to the
            // host. Do not use that backend on either captured or ordinary streams.
            const auto* useLt = std::getenv("ROCBLAS_USE_HIPBLASLT");
            if(useLt == nullptr || std::string_view(useLt) != "0")
            {
                badParam("pointer-batched GEMM requires hipBLASLt >= 1.4.1 or "
                         "ROCBLAS_USE_HIPBLASLT=0");
            }
        }
    }

    // Process-lifetime per-device rocBLAS handle to avoid per-plan/per-query
    // handle creation and teardown. Caller has already made deviceOrdinal current.
    static SharedBlas& shared(int deviceOrdinal)
    {
        checkEnvironment();
        static std::mutex s_mapMutex;
        // Intentionally leaked at process exit so rocBLAS handles are not destroyed
        // after HIP runtime teardown.
        static auto* s_handles = new std::unordered_map<int, std::unique_ptr<SharedBlas>>();
        const std::lock_guard<std::mutex> lock(s_mapMutex);
        auto& slot = (*s_handles)[deviceOrdinal];
        if(!slot)
        {
            auto created = std::make_unique<SharedBlas>();
            checkBlas(rocblas_create_handle(&created->handle), "rocblas_create_handle");
            checkBlas(rocblas_set_pointer_mode(created->handle, rocblas_pointer_mode_host),
                      "rocblas_set_pointer_mode");
            checkBlas(rocblas_set_workspace(created->handle, nullptr, 0),
                      "release rocBLAS default workspace");
            rocblas_initialize();
            slot = std::move(created);
        }
        return *slot;
    }
};

inline size_t queryBlasBytes(rocblas_handle handle, const Shape& shape)
{
    checkBlas(rocblas_start_device_memory_size_query(handle), "start rocBLAS workspace query");
    // Size-query mode does not read device arrays. The two GEMMs are ordered on
    // one stream, so the API tracks their maximum rather than their sum.
    const bool strided = usesStrided(shape);
    const auto qkStatus = strided ? qkStrided(handle, shape, nullptr, nullptr, nullptr)
                                  : qk(handle, shape, nullptr, nullptr, nullptr);
    rocblas_status pvStatus = rocblas_status_success;
    if(isQueryStatus(qkStatus))
    {
        pvStatus = strided ? pvStrided(handle, shape, nullptr, nullptr, nullptr)
                           : pv(handle, shape, nullptr, nullptr, nullptr);
    }
    size_t bytes = std::numeric_limits<size_t>::max();
    const auto stopStatus = rocblas_stop_device_memory_size_query(handle, &bytes);
    if(!isQueryStatus(qkStatus))
    {
        checkBlas(qkStatus, "query QK workspace");
    }
    if(!isQueryStatus(pvStatus))
    {
        checkBlas(pvStatus, "query PV workspace");
    }
    checkBlas(stopStatus, "stop rocBLAS workspace query");
    return bytes;
}

// Do not leave a caller stream attached between executions: it may be destroyed
// immediately after use, and rocBLAS can consult the old stream on the next rebind.
class BlasStream
{
public:
    BlasStream(rocblas_handle handle, hipStream_t stream)
        : _handle(handle)
    {
        checkBlas(rocblas_set_stream(_handle, stream), "bind rocBLAS stream");
    }

    ~BlasStream()
    {
        if(_handle != nullptr)
        {
            static_cast<void>(rocblas_set_stream(_handle, nullptr));
        }
    }

    BlasStream(const BlasStream&) = delete;
    BlasStream& operator=(const BlasStream&) = delete;

    void reset()
    {
        checkBlas(rocblas_set_stream(_handle, nullptr), "unbind rocBLAS stream");
        _handle = nullptr;
    }

private:
    rocblas_handle _handle;
};
} // namespace detail

// Keep scratch sizes (not handles or allocations) for repeated plan requests.
// Overridden backend selection is queried afresh; it may change the GEMM choice.
inline detail::Layout queriedLayout(const Shape& shape, int deviceOrdinal)
{
    auto layout = detail::layoutFor(shape);
    detail::BlasHandle::checkEnvironment();
    using Key = std::tuple<int,
                           int32_t,
                           int32_t,
                           int32_t,
                           int32_t,
                           int32_t,
                           std::array<int64_t, 5>,
                           std::array<int64_t, 5>>;
    struct Entry
    {
        Key key;
        size_t bytes;
    };
    static std::mutex s_mutex;
    static std::array<std::optional<Entry>, 16> s_cache{};
    const Key key{deviceOrdinal,
                  shape.seqQ,
                  shape.heads,
                  shape.kvHeads,
                  shape.cols,
                  shape.width,
                  shape.seqStrides,
                  shape.headStrides};
    const bool cacheable = std::getenv("ROCBLAS_USE_HIPBLASLT") == nullptr;
    std::unique_lock<std::mutex> lock(s_mutex, std::defer_lock);
    if(cacheable)
    {
        lock.lock();
        for(const auto& entry : s_cache)
        {
            if(entry && entry->key == key)
            {
                layout.setBlasBytes(entry->bytes);
                return layout;
            }
        }
    }
    const device::ScopedDevice bind(deviceOrdinal);
    if(!bind.bound())
    {
        detail::badParam("cannot bind workspace query device");
    }
    auto& blas = detail::BlasHandle::shared(deviceOrdinal);
    size_t bytes = 0;
    {
        const std::lock_guard<std::mutex> blasLock(blas.mutex);
        bytes = detail::queryBlasBytes(blas.handle, shape);
    }
    layout.setBlasBytes(bytes);
    if(cacheable)
    {
        const auto empty = std::find(s_cache.begin(), s_cache.end(), std::nullopt);
        if(empty != s_cache.end())
        {
            *empty = Entry{key, bytes};
        }
    }
    return layout;
}

struct QueryTile
{
    Shape shape;
    int64_t offset = 0;
};

inline std::array<QueryTile, 3> queryTiles(const Shape& shape)
{
    std::array<QueryTile, 3> tiles{{{shape}, {}, {}}};
    if(shape.splitQueries)
    {
        int32_t block = 0;
        if(shape.seqQ == 257)
        {
            block = 129;
        }
        else if(shape.seqQ == 513)
        {
            block = 193;
        }
        if(!shape.causal || shape.seqQ != shape.cols || block == 0)
        {
            detail::badParam("invalid split-query shape");
        }
        int32_t begin = 0;
        for(auto& tile : tiles)
        {
            if(begin == shape.seqQ)
            {
                break;
            }
            const int32_t end = std::min(begin + block, shape.seqQ);
            tile = {shape, begin};
            tile.shape.seqQ = end - begin;
            tile.shape.cols = end;
            begin = end;
        }
    }
    return tiles;
}

inline detail::Layout workspaceLayout(const std::array<QueryTile, 3>& tiles, int deviceOrdinal)
{
    auto layout = queriedLayout(tiles[0].shape, deviceOrdinal);
    for(size_t i = 1; i < tiles.size() && tiles[i].offset != 0; ++i)
    {
        const auto tail = queriedLayout(tiles[i].shape, deviceOrdinal);
        const auto tableBytes = layout.blasOffset - layout.tableOffset;
        layout.tableOffset = std::max(layout.tableOffset, tail.tableOffset);
        layout.blasOffset = layout.tableOffset + tableBytes;
        layout.setBlasBytes(std::max(layout.blasBytes, tail.blasBytes));
    }
    return layout;
}

inline size_t workspaceBytes(const Shape& shape, int deviceOrdinal)
{
    return workspaceLayout(queryTiles(shape), deviceOrdinal).bytes();
}

class Plan final : public PreparedDispatch
{
public:
    Plan(IngestorKernelCode code, const Shape& shape, int deviceOrdinal)
        : _code(std::move(code))
        , _tiles(queryTiles(shape))
        , _deviceOrdinal(deviceOrdinal)
        , _layout(workspaceLayout(_tiles, deviceOrdinal))
    {
        const device::ScopedDevice bind(deviceOrdinal);
        if(!bind.bound())
        {
            detail::badParam("cannot bind preparation device");
        }
        _blas = &detail::BlasHandle::shared(deviceOrdinal);
        _kernel = &_code.kernelFor(deviceOrdinal); // Resolve now, never during capture.
        _kernel->setBlockSize(detail::THREADS, 1, 1);
        _kernel->setSharedMemBytes(0);
    }

    // Q, K, V, O, LSE must all be nonnull and belong to the plan device. The
    // caller supplies at least workspaceBytes bytes, disjoint from the buffers.
    // Overlapping GPU executions need different workspace and disjoint outputs.
    // Keep the module (plan), buffers and workspace alive through GPU completion,
    // including every replay. Captured graphs retain the addresses captured here.
    void execute(hipStream_t stream, const std::array<void*, 5>& buffers, void* workspace) const
    {
        if(workspace == nullptr || std::any_of(buffers.begin(), buffers.end(), [](const void* p) {
               return p == nullptr || reinterpret_cast<uintptr_t>(p) % alignof(float) != 0;
           }))
        {
            detail::badParam("missing workspace or missing/misaligned operand");
        }
        int streamDevice = -1;
        detail::checkHip(hipdnn_plugin_sdk::getDeviceFromStream(stream, &streamDevice),
                         "query stream device");
        if(streamDevice != _deviceOrdinal)
        {
            detail::badParam("stream belongs to a different device");
        }
        const device::ScopedDevice bind(_deviceOrdinal);
        if(!bind.bound())
        {
            detail::badParam("cannot bind execution device");
        }
        hipStreamCaptureStatus capture = hipStreamCaptureStatusInvalidated;
        detail::checkHip(hipStreamIsCapturing(stream, &capture), "query stream capture status");
        if(capture != hipStreamCaptureStatusNone && capture != hipStreamCaptureStatusActive)
        {
            detail::badParam("stream capture is invalidated");
        }

        const size_t misalignment = reinterpret_cast<uintptr_t>(workspace) % detail::ALIGNMENT;
        auto* base = static_cast<unsigned char*>(workspace)
                     + (misalignment == 0 ? 0 : detail::ALIGNMENT - misalignment);
        auto* scores = reinterpret_cast<float*>(base);
        auto* table = reinterpret_cast<uint64_t*>(base + _layout.tableOffset);

        // IRunnableKernel stores its grid, and the rocBLAS handle stores its stream
        // and scratch. Serialize the host enqueues, not GPU work. No stream wait,
        // allocation, pointer staging or lazy pack resolution occurs here.
        const std::lock_guard<std::mutex> lock(_mutex);
        const std::lock_guard<std::mutex> blasLock(_blas->mutex);
        const auto blas = _blas->handle;
        detail::BlasStream bindStream(blas, stream);
        detail::checkBlas(rocblas_set_workspace(blas, base + _layout.blasOffset, _layout.blasBytes),
                          "bind caller workspace");
        enqueue(stream, blas, _tiles[0], buffers, scores, table);
        for(size_t t = 1; t < _tiles.size() && _tiles[t].offset != 0; ++t)
        {
            auto tailBuffers = buffers;
            for(const auto i : {0U, 3U, 4U})
            {
                tailBuffers[i] = static_cast<float*>(buffers[i])
                                 + _tiles[t].offset * _tiles[t].shape.seqStrides[i];
            }
            enqueue(stream, blas, _tiles[t], tailBuffers, scores, table);
        }
        bindStream.reset();
    }

private:
    void enqueue(hipStream_t stream,
                 rocblas_handle blas,
                 const QueryTile& tile,
                 const std::array<void*, 5>& buffers,
                 float* scores,
                 uint64_t* table) const
    {
        const auto& shape = tile.shape;
        const auto rows
            = static_cast<unsigned int>(shape.seqQ) * static_cast<unsigned int>(shape.heads);
        if(detail::usesStrided(shape))
        {
            detail::checkBlas(detail::qkStrided(blas,
                                                shape,
                                                static_cast<const float*>(buffers[1]),
                                                static_cast<const float*>(buffers[0]),
                                                scores),
                              "strided QK GEMM");
            launchPhase(stream, tile, buffers, scores, nullptr, 1, rows);
            detail::checkBlas(detail::pvStrided(blas,
                                                shape,
                                                static_cast<const float*>(buffers[2]),
                                                scores,
                                                static_cast<float*>(buffers[3])),
                              "strided PV GEMM");
            return;
        }
        const auto heads = static_cast<size_t>(shape.heads);
        const auto inputTable
            = [&](size_t i) { return reinterpret_cast<const float* const*>(table + i * heads); };
        const auto outputTable
            = [&](size_t i) { return reinterpret_cast<float* const*>(table + i * heads); };
        launchPhase(stream, tile, buffers, scores, table, 0, 1);
        detail::checkBlas(detail::qk(blas, shape, inputTable(1), inputTable(0), outputTable(4)),
                          "QK GEMM");
        launchPhase(stream, tile, buffers, scores, table, 1, rows);
        detail::checkBlas(detail::pv(blas, shape, inputTable(2), inputTable(4), outputTable(3)),
                          "PV GEMM");
    }

    void launchPhase(hipStream_t stream,
                     const QueryTile& tile,
                     const std::array<void*, 5>& buffers,
                     float* scores,
                     uint64_t* table,
                     int32_t phase,
                     unsigned int grid) const
    {
        const auto& shape = tile.shape;
        _kernel->setGridSize(grid, 1, 1);
        _kernel->launch(stream,
                        buffers[0],
                        buffers[1],
                        buffers[2],
                        buffers[3],
                        buffers[4],
                        scores,
                        table,
                        shape.seqQ,
                        shape.heads,
                        shape.kvHeads,
                        shape.cols,
                        phase,
                        shape.scale,
                        shape.headStrides[0],
                        shape.headStrides[1],
                        shape.headStrides[2],
                        shape.headStrides[3],
                        shape.seqStrides[4],
                        shape.headStrides[4],
                        shape.causal ? tile.offset + 1 : 0);
    }

    IngestorKernelCode _code;
    std::array<QueryTile, 3> _tiles;
    int _deviceOrdinal;
    detail::Layout _layout;
    detail::BlasHandle::SharedBlas* _blas = nullptr;
    compilation::IRunnableKernel* _kernel = nullptr;
    mutable std::mutex _mutex;
};

} // namespace hip_kernel_provider::kernel_ingestor_engine::materialized_sdpa
