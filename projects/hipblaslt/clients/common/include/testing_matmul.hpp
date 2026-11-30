/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#pragma once

// --partitions runs through the experimental PartitionedGemm, so a target that includes this
// header links roc::hipblaslt_experimental (hipblaslt-clients-common does).
#if !defined(ROCM_ENABLE_EXPERIMENTAL_APIS) || !ROCM_ENABLE_EXPERIMENTAL_APIS
#error "testing_matmul.hpp needs roc::hipblaslt_experimental (ROCM_ENABLE_EXPERIMENTAL_APIS=1)"
#endif
#include <hipblaslt/hipblaslt-experimental.h>

#include "allclose.hpp"
#include "candidate_search.hpp"
#include "cblas_interface.hpp"
#include "cotenant.hpp"
#include "efficiency_monitor.hpp"
#include "fast_check.hpp"
#include "flops.hpp"
#include "hipBuffer.hpp"
#include "hipblaslt_bench_options.hpp"
#include "hipblaslt_datatype2string.hpp"
#include "hipblaslt_init.hpp"
#include "hipblaslt_math.hpp"
#include "hipblaslt_random.hpp"
#include "hipblaslt_test.hpp"
#include "hipblaslt_vector.hpp"
#include "memory_estimate_check.hpp"
#include "mx_tile128x4.hpp"
#include "partition_devices.hpp"
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
#include "mxDataGen.hpp"
#endif
// Ungated: generateW4A16Input is used even without the MX data generator.
#include "near.hpp"
#include "norm.hpp"
#include "relaunch_compare.hpp"
#include "testing_matmul_grouped_c.hpp"
#include "ulp.hpp"
#include "uniform_check.hpp"
#include "unit.hpp"
#include "utility.hpp"
#include "w4a16_datagen.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <hipblaslt/hipblaslt-ext-op.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>
#include <iomanip>
#include <map>
#include <memory>
#include <numeric>
#include <omp.h>
#include <optional>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

// Convert element count to byte count, accounting for sub-byte packing.
// FP4 (4-bit) packs 2 elements per byte; all other types use realDataTypeSize.
size_t elementsToBytes(size_t numElements, hipDataType dtype)
{
    if(static_cast<int>(dtype) == HIP_R_4F_E2M1 || dtype == HIP_R_4I)
        return numElements / 2;
    return numElements * realDataTypeSize(dtype);
}

bool isSwizzleSupported(hipDataType datatype)
{
    switch(datatype)
    {
    case HIP_R_16BF:
    case HIP_R_16F:
    case HIP_R_8F_E4M3_FNUZ:
    case HIP_R_4F_E2M1:
    case HIP_R_6F_E2M3:
    case HIP_R_6F_E3M2:
        return true;
    default:
        return false;
    }
}

bool isFp6Datatype(hipDataType datatype)
{
    return static_cast<int>(datatype) == HIP_R_6F_E2M3
           || static_cast<int>(datatype) == HIP_R_6F_E3M2;
}

bool MXUseRocroller()
{
#ifdef HIPBLASLT_USE_ROCROLLER
    return hipblaslt_get_arch() != 1250;
#else
    return false;
#endif
}

hipblasLtOrder_t orderForDatatype(hipDataType datatype)
{
    switch(datatype)
    {
    case HIP_R_16F:
    case HIP_R_16BF:
        return HIPBLASLT_ORDER_COL16_4R8;
    case HIP_R_8F_E4M3_FNUZ:
        return HIPBLASLT_ORDER_COL16_4R16;
    case HIP_R_4F_E2M1:
        return HIPBLASLT_ORDER_COL16_4R32;
    case HIP_R_6F_E2M3:
    case HIP_R_6F_E3M2:
        return HIPBLASLT_ORDER_COL256_R128_EXT;
    default:
        throw std::runtime_error("unsupported datatype in orderForDatatype");
    }
}

// gfx950 ships the F4 subtile swizzle (K padded to 32 B); other archs follow the enum (64 B).
inline bool swizzleDeviceIsGfx950()
{
    static const bool isGfx950 = [] {
        int device = 0;
        hipDeviceProp_t props;
        return hipGetDevice(&device) == hipSuccess
               && hipGetDeviceProperties(&props, device) == hipSuccess
               && !strncmp(props.gcnArchName, "gfx950", 6);
    }();
    return isGfx950;
}

// The order of a swizzled operand: orderOverride (--orderA, --orderB) when set.
hipblasLtOrder_t swizzleOrder(hipDataType datatype, int32_t orderOverride)
{
    return orderOverride != 0 ? static_cast<hipblasLtOrder_t>(orderOverride)
                              : orderForDatatype(datatype);
}

bool isPlacedFp6Order(hipblasLtOrder_t order)
{
    return order == HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_EXT
           || order == HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT;
}

// HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT: scale starts with the
// [rows][K block] scales of a K-contiguous operand and is replaced by their placed image.
void placePage24Scales(HipHostBuffer& scale, size_t rows, size_t kBlocks)
{
    if(rows != mx_tile128x4::kPlacedScaleRows)
        throw std::invalid_argument("HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT "
                                    "needs 4096 rows; got "
                                    + std::to_string(rows));
    uint8_t* const             bytes = scale.as<uint8_t>();
    std::vector<uint8_t> const raw(bytes, bytes + rows * kBlocks);
    std::vector<uint8_t> const placed = mx_tile128x4::placeScales(raw, kBlocks);
    if(placed.size() > scale.getNumBytes())
        throw std::invalid_argument("placed scale buffer is smaller than the mode needs");
    std::memcpy(bytes, placed.data(), placed.size());
}

// The one shape hipblasLtMatrixTransform places: 4096 rows of K = 65536. Other placed shapes
// are placed on the host.
bool page24TransformShape(size_t rows, size_t k)
{
    return rows == 4096 && k == 65536;
}

// Writes every rotating block of dst with hipblasLtMatrixTransform from image, an m x n COL
// matrix of `type` in orderA: order 107 or 108 from 48-byte tiles, or scale mode 1020 from
// 128x4 scales.
void page24Transform(hipblasLtHandle_t           handle,
                     hipStream_t                 stream,
                     HipDeviceBuffer&            dst,
                     size_t                      block_count,
                     const std::vector<uint8_t>& image,
                     hipDataType                 type,
                     uint64_t                    m,
                     uint64_t                    n,
                     hipblasLtOrder_t            orderA,
                     hipblasLtOrder_t            orderC,
                     int32_t                     scaleMode)
{
    HipDeviceBuffer dImage(HIP_R_8U, image.size());
    CHECK_DEVICE_ALLOCATION(dImage.memcheck());
    CHECK_HIP_ERROR(hipMemcpy(dImage.buf(), image.data(), image.size(), hipMemcpyHostToDevice));
    CHECK_HIP_ERROR(hipMemsetAsync(dst.buf(), 0, dst.getNumBytes(), stream));

    hipblasLtMatrixTransformDesc_t desc;
    CHECK_HIPBLASLT_ERROR(hipblasLtMatrixTransformDescCreate(&desc, HIP_R_32F));
    CHECK_HIPBLASLT_ERROR(hipblasLtMatrixTransformDescSetAttribute(
        desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_C_SCALE_MODE_EXT, &scaleMode, sizeof(scaleMode)));
    hipblasLtMatrixLayout_t layoutA, layoutC;
    CHECK_HIPBLASLT_ERROR(hipblasLtMatrixLayoutCreate(&layoutA, type, m, n, m));
    CHECK_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
        layoutA, HIPBLASLT_MATRIX_LAYOUT_ORDER, &orderA, sizeof(orderA)));
    CHECK_HIPBLASLT_ERROR(hipblasLtMatrixLayoutCreate(&layoutC, type, m, n, m));
    CHECK_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
        layoutC, HIPBLASLT_MATRIX_LAYOUT_ORDER, &orderC, sizeof(orderC)));
    size_t const blockBytes = dst.getNumBytes() / block_count;
    for(size_t i_block = 0; i_block < block_count; i_block++)
        CHECK_HIPBLASLT_ERROR(hipblasLtMatrixTransform(handle,
                                                       desc,
                                                       nullptr,
                                                       dImage.buf(),
                                                       layoutA,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       dst.as<char>() + i_block * blockBytes,
                                                       layoutC,
                                                       stream));
    CHECK_HIP_ERROR(hipStreamSynchronize(stream));
    CHECK_HIPBLASLT_ERROR(hipblasLtMatrixLayoutDestroy(layoutA));
    CHECK_HIPBLASLT_ERROR(hipblasLtMatrixLayoutDestroy(layoutC));
    CHECK_HIPBLASLT_ERROR(hipblasLtMatrixTransformDescDestroy(desc));
}

// placePage24Scales on the device: scale starts as there.
void transformPage24Scales(hipblasLtHandle_t    handle,
                           hipStream_t          stream,
                           HipDeviceBuffer&     dScale,
                           const HipHostBuffer& scale,
                           size_t               rows,
                           size_t               kBlocks,
                           size_t               block_count)
{
    uint8_t const*             bytes = scale.as<uint8_t>();
    std::vector<uint8_t> const raw(bytes, bytes + rows * kBlocks);
    page24Transform(handle,
                    stream,
                    dScale,
                    block_count,
                    mx_tile128x4::shuffleScales(raw, rows, kBlocks),
                    HIP_R_8F_UE8M0,
                    kBlocks,
                    rows,
                    HIPBLASLT_ORDER_COL,
                    HIPBLASLT_ORDER_COL,
                    HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT);
}

// Whether transformSwizzledOperand, not swizzle_operand, writes this operand.
bool transformsSwizzledOperand(hipDataType datatype, int32_t orderOverride, size_t m_n, size_t k)
{
    return isFp6Datatype(datatype) && isPlacedFp6Order(swizzleOrder(datatype, orderOverride))
           && page24TransformShape(m_n, k);
}

// swizzle_operand of a placed FP6 order, on the device into every rotating block of dst.
void transformSwizzledOperand(hipblasLtHandle_t    handle,
                              hipStream_t          stream,
                              HipDeviceBuffer&     dst,
                              size_t               block_count,
                              const HipHostBuffer& src,
                              hipDataType          datatype,
                              size_t               b,
                              size_t               m_n,
                              size_t               k,
                              size_t               ld,
                              int32_t              orderOverride)
{
    if(ld != k)
        throw std::invalid_argument("HIPBLASLT_ORDER_COL256_R128_* orders require ld equal to K");
    if(b != 1)
        throw std::invalid_argument("HIPBLASLT_ORDER_COL256_R128_* orders require batch count 1");
    std::vector<uint8_t> tiled(m_n * k * 6 / 8);
    mx_tile128x4::tileFp6Data(
        tiled.data(), src.as<uint8_t>(), m_n, k, mx_tile128x4::TileOrder::P48);
    page24Transform(handle,
                    stream,
                    dst,
                    block_count,
                    tiled,
                    datatype,
                    k,
                    m_n,
                    HIPBLASLT_ORDER_COL256_R128_P48_EXT,
                    swizzleOrder(datatype, orderOverride),
                    HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F);
}

// The near-die GEMM reads the closer memory only when A, B and their scales sit in one
// physically contiguous allocation, each at a 512 MiB-aligned offset in its first 32 GiB so
// that bits 21 and 28 of an offset match the base; near_die_arena_gtest.cpp makes the same
// request. The driver finds that span only while little device memory is in use, so the
// arena is opened before the other buffers.
struct PlacedArena
{
    static constexpr size_t kBytes     = (size_t(64) << 30) + (size_t(2) << 20);
    static constexpr size_t kSlotAlign = size_t(512) << 20;
    static constexpr size_t kLimit     = size_t(32) << 30;

    void*       raw  = nullptr;
    size_t      next = 0;
    std::string why;

    PlacedArena()                              = default;
    PlacedArena(const PlacedArena&)            = delete;
    PlacedArena& operator=(const PlacedArena&) = delete;
    ~PlacedArena()
    {
        if(raw)
            static_cast<void>(hipFree(raw));
    }

    bool open()
    {
        memory_pool<d_memory>::ReleaseCached();
        size_t free = 0, total = 0;
        static_cast<void>(hipMemGetInfo(&free, &total));
        if(hipExtMallocWithFlags(&raw, kBytes, hipDeviceMallocContiguous) != hipSuccess || !raw)
        {
            static_cast<void>(hipGetLastError());
            raw = nullptr;
            why = "the near-die arena, a contiguous allocation of " + std::to_string(kBytes >> 20)
                  + " MiB, failed with " + std::to_string((total - free) >> 20)
                  + " MiB of device memory in use; it needs under 2048 MiB";
            return false;
        }
        if(reinterpret_cast<uintptr_t>(raw) % (size_t(2) << 20) != 0)
        {
            why = "the near-die arena is not aligned to 2 MiB";
            return false;
        }
        return true;
    }

    // Appends a buffer of `elements` in the next slot to v.
    bool place(std::vector<HipDeviceBuffer>& v, hipDataType type, size_t elements)
    {
        size_t const bytes = elements * realDataTypeSize(type);
        size_t const off   = (next + kSlotAlign - 1) / kSlotAlign * kSlotAlign;
        if(off + bytes > kLimit)
        {
            why = "the near-die arena has no slot of " + std::to_string(bytes >> 20)
                  + " MiB in its first 32 GiB";
            return false;
        }
        next = off + bytes;
        v.emplace_back(type, elements, static_cast<void*>(static_cast<char*>(raw) + off));
        return true;
    }
};

// Whether A, B and their scales of a problem go in the near-die arena: when
// hipblasLtMatrixTransform writes an operand or the scales of A or B.
bool usesPlacedArena(const Arguments& arg,
                     hipDataType      TiA,
                     hipDataType      TiB,
                     bool             do_swizzle_a,
                     bool             do_swizzle_b,
                     size_t           m,
                     size_t           n,
                     size_t           k)
{
    auto const page24 = hipblaslt_scaling_format::Block_32_UE8M0_128_4_PAGE24_EXT;
    return (do_swizzle_a && transformsSwizzledOperand(TiA, arg.order_a, m, k))
           || (do_swizzle_b && transformsSwizzledOperand(TiB, arg.order_b, n, k))
           || (arg.scaleA == page24 && page24TransformShape(m, k))
           || (arg.scaleB == page24 && page24TransformShape(n, k));
}

// A placed FP6 operand's device block is larger than its host copy: only the host bytes
// are uploaded, to the first block, which the swizzle later overwrites in every block.
hipError_t uploadOperand(HipDeviceBuffer& dBuf, const HipHostBuffer& hBuf, size_t block_count)
{
    if(dBuf.getNumBytes() / block_count <= hBuf.getNumBytes())
        return synchronize(dBuf, hBuf, block_count);
    return hipMemcpy(dBuf.as<char>(), hBuf.as<char>(), hBuf.getNumBytes(), hipMemcpyHostToDevice);
}

void calculateKforSwizzling(
    hipDataType datatype, const Arguments& arg, size_t& MiK, size_t& MiKv, size_t& PackK)
{
    switch(datatype)
    {
    case HIP_R_32F:
        if(arg.compute_type == HIPBLAS_COMPUTE_32F_FAST_TF32)
        {
            MiK  = 8;
            MiKv = 2;
        }
        else
        {
            MiK  = 4;
            MiKv = 1;
        }
        break;
    case HIP_R_64F:
        MiK  = 4;
        MiKv = 1;
        break;
    case HIP_R_16F:
    case HIP_R_16BF:
        MiK  = 16;
        MiKv = 4;
        break;
    case HIP_R_8I:
    case HIP_R_8F_E5M2_FNUZ:
    case HIP_R_8F_E4M3_FNUZ:
    case HIP_R_8F_E4M3:
    case HIP_R_8F_E5M2:
        MiK  = 32;
        MiKv = 8;
        break;
    case HIP_R_4F_E2M1:
        // For fp4 viewed as uint8: matches shuffle_weight with layout=(16,16)
        // BK=32 bytes, K=16 bytes, BK/K=2
        MiK  = 16; // K inner block = 16 bytes
        MiKv = 8;
        break;
    case HIP_R_6F_E2M3:
    case HIP_R_6F_E3M2:
        // Sizing only: HIPBLASLT_ORDER_COL256_R128_EXT tiles hold 128 K per row, see
        // tile_fp6_tensor.
        MiK  = 128;
        MiKv = 16;
        break;
    default:
        throw std::runtime_error("unsupported datatype in calculateKforSwizzling");
    }

    PackK = 16 / MiKv / realDataTypeSize(datatype);
}

// K blocks (MiK * PackK) that K is rounded up to a multiple of: 2 for F4 off gfx950 (64 B).
inline size_t swizzleKBlockMultiple(hipDataType datatype)
{
    return (static_cast<int>(datatype) == HIP_R_4F_E2M1 && !swizzleDeviceIsGfx950()) ? 2 : 1;
}

// K padding unit in elements. gfx950 F4 keeps its original value.
size_t swizzledKPadUnitElements(hipDataType datatype, const Arguments& arg)
{
    size_t MiK = 0, MiKv = 0, PackK = 0;
    calculateKforSwizzling(datatype, arg, MiK, MiKv, PackK);
    size_t unit = MiK * PackK * swizzleKBlockMultiple(datatype);
    if(static_cast<int>(datatype) == HIP_R_4F_E2M1 && !swizzleDeviceIsGfx950())
        unit *= 2;
    return unit;
}

template <typename T,
          std::enable_if_t<true
#if defined(HIPBLASLT_USE_FP6) && defined(HIPBLASLT_USE_BF6)
                               && (!std::is_same<hipblaslt_f6x16, T>::value)
                               && (!std::is_same<hipblaslt_bf6x16, T>::value)
#endif
#if defined(HIPBLASLT_USE_FP4)
                               && (!std::is_same<hipblaslt_f4x2, T>::value)
#endif
                               ,
                           bool>
          = true>
float typeToFloat(T* buf, size_t idx)
{
    return static_cast<float>(buf[idx]);
}

#if(defined(HIPBLASLT_USE_FP6) && defined(HIPBLASLT_USE_BF6)) || defined(HIPBLASLT_USE_FP4)
template <typename T,
          std::enable_if_t<false
#if defined(HIPBLASLT_USE_FP6) && defined(HIPBLASLT_USE_BF6)
                               || std::is_same<hipblaslt_f6x16, T>::value
                               || std::is_same<hipblaslt_bf6x16, T>::value
#endif
#if defined(HIPBLASLT_USE_FP4)
                               || std::is_same<hipblaslt_f4x2, T>::value
#endif
                           ,
                           bool>
          = true>
float typeToFloat(T* buf, size_t idx)
{
    size_t oIdx = idx / T::packed_size;
    size_t iIdx = idx % T::packed_size;

    return buf[oIdx].castElement(iIdx);
}
#endif

template <typename T, typename S>
std::vector<float> mx_type_to_f32(T* buf, S* sbuf, size_t row, size_t col, size_t srow, size_t scol)
{
    std::vector<float> ref(row * col, 0.0f);

    for(size_t c = 0; c < col; c++)
    {
        for(size_t r = 0; r < row; r++)
        {
            size_t rIndex = r + c * row;
            size_t sIndex = r / srow + c / scol * (row / srow);
            ref[rIndex]   = typeToFloat(buf, rIndex) * fabs(typeToFloat(sbuf, sIndex));
        }
    }

    return ref;
}

// Raw-pointer overload so callers can pass per-batch offsets into packed
// (sub-byte) data buffers via uint8_t* arithmetic without taking a sub-view
// of HipHostBuffer.
std::vector<float> mx_type_to_f32(hipDataType type,
                                  hipDataType stype,
                                  void*       buf_ptr,
                                  void*       sbuf_ptr,
                                  size_t      row,
                                  size_t      col,
                                  size_t      srow,
                                  size_t      scol)
{
    switch(type)
    {
    case HIP_R_8F_E4M3:
        switch(stype)
        {
        case HIP_R_8F_UE8M0:
            return mx_type_to_f32(reinterpret_cast<hipblaslt_f8*>(buf_ptr),
                                  reinterpret_cast<hipblaslt_e8*>(sbuf_ptr),
                                  row,
                                  col,
                                  srow,
                                  scol);
        default:
            hipblaslt_cerr << "Error type in mx_type_to_f32()" << std::endl;
            throw std::runtime_error("Error type in mx_type_to_f32()");
        }
    case HIP_R_8F_E5M2:
        switch(stype)
        {
        case HIP_R_8F_UE8M0:
            return mx_type_to_f32(reinterpret_cast<hipblaslt_bf8*>(buf_ptr),
                                  reinterpret_cast<hipblaslt_e8*>(sbuf_ptr),
                                  row,
                                  col,
                                  srow,
                                  scol);
        default:
            hipblaslt_cerr << "Error type in mx_type_to_f32()" << std::endl;
            throw std::runtime_error("Error type in mx_type_to_f32()");
        }
#if defined(HIPBLASLT_USE_FP6)
    case HIP_R_6F_E2M3:
        switch(stype)
        {
        case HIP_R_8F_UE8M0:
            return mx_type_to_f32(reinterpret_cast<hipblaslt_f6x16*>(buf_ptr),
                                  reinterpret_cast<hipblaslt_e8*>(sbuf_ptr),
                                  row,
                                  col,
                                  srow,
                                  scol);
        default:
            hipblaslt_cerr << "Error type in mx_type_to_f32()" << std::endl;
            throw std::runtime_error("Error type in mx_type_to_f32()");
        }
#endif
#if defined(HIPBLASLT_USE_BF6)
    case HIP_R_6F_E3M2:
        switch(stype)
        {
        case HIP_R_8F_UE8M0:
            return mx_type_to_f32(reinterpret_cast<hipblaslt_bf6x16*>(buf_ptr),
                                  reinterpret_cast<hipblaslt_e8*>(sbuf_ptr),
                                  row,
                                  col,
                                  srow,
                                  scol);
        default:
            hipblaslt_cerr << "Error type in mx_type_to_f32()" << std::endl;
            throw std::runtime_error("Error type in mx_type_to_f32()");
        }
#endif
#if defined(HIPBLASLT_USE_FP4)
    case HIP_R_4F_E2M1:
        switch(stype)
        {
        case HIP_R_8F_UE8M0:
            return mx_type_to_f32(reinterpret_cast<hipblaslt_f4x2*>(buf_ptr),
                                  reinterpret_cast<hipblaslt_e8*>(sbuf_ptr),
                                  row,
                                  col,
                                  srow,
                                  scol);
        case HIP_R_8F_E4M3:
            return mx_type_to_f32(reinterpret_cast<hipblaslt_f4x2*>(buf_ptr),
                                  reinterpret_cast<hipblaslt_f8*>(sbuf_ptr),
                                  row,
                                  col,
                                  srow,
                                  scol);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wswitch"
        case HIP_R_8F_E5M3_EXT:
#pragma GCC diagnostic pop
            return mx_type_to_f32(reinterpret_cast<hipblaslt_f4x2*>(buf_ptr),
                                  reinterpret_cast<hipblaslt_e5m3*>(sbuf_ptr),
                                  row,
                                  col,
                                  srow,
                                  scol);
        default:
            hipblaslt_cerr << "Error type in mx_type_to_f32()" << std::endl;
            throw std::runtime_error("Error type in mx_type_to_f32()");
        }
#endif
    default:
        hipblaslt_cerr << "Error type in mx_type_to_f32()" << std::endl;
        throw std::runtime_error("Error type in mx_type_to_f32()");
    }
}

std::vector<float> mx_type_to_f32(hipDataType    type,
                                  hipDataType    stype,
                                  HipHostBuffer& buf,
                                  HipHostBuffer& sbuf,
                                  size_t         row,
                                  size_t         col,
                                  size_t         srow,
                                  size_t         scol)
{
    return mx_type_to_f32(type, stype, buf.buf(), sbuf.buf(), row, col, srow, scol);
}

template <typename T>
void swizzle_tensor(T*               dst,
                    const T*         src,
                    hipDataType      datatype,
                    const Arguments& arg,
                    size_t           b,
                    size_t           m_n,
                    size_t           k,
                    size_t           ld,
                    bool             colMaj)
{
    if(ld < k)
        throw std::runtime_error("invalid value of ld in swizzle_tensor: ld must be >= k.");

    // currently, if A then it means MiM = 16, if B then it means MiN = 16
    size_t MiM_N = 16;
    size_t MiK = 0, MiKv = 0, PackK = 0;
    calculateKforSwizzling(datatype, arg, MiK, MiKv, PackK);

    // [b, M/16, 16, K/(MiK*PackK), MiK/MiKv, MiKv*PackK] permuted to
    // [b, M/16, K/(MiK*PackK), MiK/MiKv, 16, MiKv*PackK], zero padded.
    const size_t KV  = MiKv * PackK;
    const size_t K1  = MiK / MiKv;
    const size_t MK  = MiK * PackK;
    const size_t nMo = (m_n + MiM_N - 1) / MiM_N;
    const size_t nKo = ((k + MK - 1) / MK + swizzleKBlockMultiple(datatype) - 1)
                       / swizzleKBlockMultiple(datatype) * swizzleKBlockMultiple(datatype);
#pragma omp parallel for collapse(2) schedule(static)
    for(size_t bb = 0; bb < b; bb++)
        for(size_t mo = 0; mo < nMo; mo++)
        {
            T* out = dst + (bb * nMo + mo) * MiM_N * nKo * MK;
            for(size_t ko = 0; ko < nKo; ko++)
                for(size_t k1 = 0; k1 < K1; k1++)
                    for(size_t mm = 0; mm < MiM_N; mm++)
                        for(size_t k2 = 0; k2 < KV; k2++)
                        {
                            size_t m  = mo * MiM_N + mm;
                            size_t kk = (ko * K1 + k1) * KV + k2;
                            T      v  = T(0);
                            if(m < m_n && kk < k)
                                v = colMaj ? src[(bb * k + kk) * ld + m]
                                           : src[(bb * m_n + m) * ld + kk];
                            *out++ = v;
                        }
        }
}

void swizzle_tensor_type(HipHostBuffer&       dst,
                         const HipHostBuffer& src,
                         hipDataType          datatype,
                         const Arguments&     arg,
                         size_t               b,
                         size_t               m_n,
                         size_t               k,
                         size_t               ld,
                         bool                 colMaj)
{
    switch(datatype)
    {
    case HIP_R_32F:
        swizzle_tensor<float>(
            dst.as<float>(), src.as<float>(), datatype, arg, b, m_n, k, ld, colMaj);
        return;
    case HIP_R_16F:
        swizzle_tensor<hipblasLtHalf>(
            dst.as<hipblasLtHalf>(), src.as<hipblasLtHalf>(), datatype, arg, b, m_n, k, ld, colMaj);
        return;
    case HIP_R_16BF:
        swizzle_tensor<hip_bfloat16>(
            dst.as<hip_bfloat16>(), src.as<hip_bfloat16>(), datatype, arg, b, m_n, k, ld, colMaj);
        return;
    case HIP_R_8F_E4M3_FNUZ:
        swizzle_tensor<hipblaslt_f8_fnuz>(dst.as<hipblaslt_f8_fnuz>(),
                                          src.as<hipblaslt_f8_fnuz>(),
                                          datatype,
                                          arg,
                                          b,
                                          m_n,
                                          k,
                                          ld,
                                          colMaj);
        return;
    case HIP_R_8F_E5M2_FNUZ:
        swizzle_tensor<hipblaslt_bf8_fnuz>(dst.as<hipblaslt_bf8_fnuz>(),
                                           src.as<hipblaslt_bf8_fnuz>(),
                                           datatype,
                                           arg,
                                           b,
                                           m_n,
                                           k,
                                           ld,
                                           colMaj);
        return;
    case HIP_R_8F_E4M3:
        swizzle_tensor<hipblaslt_f8>(
            dst.as<hipblaslt_f8>(), src.as<hipblaslt_f8>(), datatype, arg, b, m_n, k, ld, colMaj);
        return;
    case HIP_R_8F_E5M2:
        swizzle_tensor<hipblaslt_bf8>(
            dst.as<hipblaslt_bf8>(), src.as<hipblaslt_bf8>(), datatype, arg, b, m_n, k, ld, colMaj);
        return;
    case HIP_R_4F_E2M1:
        // fp4: 2 elements per byte, so k_bytes = k/2, ld_bytes = ld/2
        swizzle_tensor<uint8_t>(
            dst.as<uint8_t>(), src.as<uint8_t>(), datatype, arg, b, m_n, k / 2, ld / 2, colMaj);
        return;
    default:
        hipblaslt_cerr << "Error type in swizzle_tensor_type()" << std::endl;
    }
}

// The HIPBLASLT_ORDER_COL256_R128_* orders. src holds m_n packed FP6 rows of k elements.
void tile_fp6_tensor(HipHostBuffer&       dst,
                     const HipHostBuffer& src,
                     size_t               b,
                     size_t               m_n,
                     size_t               k,
                     size_t               ld,
                     hipblasLtOrder_t     order)
{
    if(ld != k)
        throw std::invalid_argument("HIPBLASLT_ORDER_COL256_R128_* orders require ld equal to K");
    if(b != 1)
        throw std::invalid_argument("HIPBLASLT_ORDER_COL256_R128_* orders require batch count 1");
    uint8_t*       out = dst.as<uint8_t>();
    uint8_t const* in  = src.as<uint8_t>();
    switch(order)
    {
    case HIPBLASLT_ORDER_COL256_R128_EXT:
        mx_tile128x4::tileFp6Data(out, in, m_n, k);
        return;
    case HIPBLASLT_ORDER_COL256_R128_P48_EXT:
        mx_tile128x4::tileFp6Data(out, in, m_n, k, mx_tile128x4::TileOrder::P48);
        return;
    case HIPBLASLT_ORDER_COL256_R128_P16_EXT:
        mx_tile128x4::tileFp6Data(out, in, m_n, k, mx_tile128x4::TileOrder::P16);
        return;
    case HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_EXT:
    case HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT:
    {
        bool const split = order == HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT;
        if(dst.getNumBytes() < mx_tile128x4::placedFp6Bytes(m_n, split))
            throw std::invalid_argument("placed FP6 buffer is smaller than the order needs");
        std::memset(out, 0, dst.getNumBytes());
        mx_tile128x4::placeFp6Data(out, in, m_n, k, split);
        return;
    }
    default:
        throw std::invalid_argument("FP6 swizzle: unsupported order " + std::to_string(order));
    }
}

void swizzle_operand(HipHostBuffer&       dst,
                     const HipHostBuffer& src,
                     hipDataType          datatype,
                     const Arguments&     arg,
                     size_t               b,
                     size_t               m_n,
                     size_t               k,
                     size_t               ld,
                     int32_t              orderOverride)
{
    if(isFp6Datatype(datatype))
        tile_fp6_tensor(dst, src, b, m_n, k, ld, swizzleOrder(datatype, orderOverride));
    else
        swizzle_tensor_type(dst, src, datatype, arg, b, m_n, k, ld, false);
}

// Device version of swizzle_tensor with colMaj == false and ld == k. Elements are moved as raw
// bits, so the padding is the all-zero encoding, which is zero in every swizzled type.
template <typename T>
__global__ void swizzle_tensor_kernel(T*       dst,
                                      const T* src,
                                      size_t   total,
                                      size_t   m_n,
                                      size_t   k,
                                      size_t   KV,
                                      size_t   K1,
                                      size_t   nMo,
                                      size_t   nKo)
{
    constexpr size_t MiM_N = 16;
    const size_t     step  = size_t(gridDim.x) * blockDim.x;
    for(size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step)
    {
        size_t t  = i;
        size_t k2 = t % KV;
        t /= KV;
        size_t mm = t % MiM_N;
        t /= MiM_N;
        size_t k1 = t % K1;
        t /= K1;
        size_t ko = t % nKo;
        t /= nKo;
        size_t m  = (t % nMo) * MiM_N + mm;
        size_t bb = t / nMo;
        size_t kk = (ko * K1 + k1) * KV + k2;
        dst[i]    = (m < m_n && kk < k) ? src[(bb * m_n + m) * k + kk] : T(0);
    }
}

// Swizzles every block of dBuf on the device, producing what swizzle_operand produces on the
// host. Block 0 must hold the b x m_n x k operand at row stride k; the host copy is the same data
// expanded to row stride ld by synchronize(hBuf, dBuf, ..., true). Sets swizzled to false, leaving
// dBuf untouched, when the caller has to use swizzle_operand instead.
hipError_t swizzle_operand_device(HipDeviceBuffer& dBuf,
                                  hipDataType      datatype,
                                  const Arguments& arg,
                                  size_t           b,
                                  size_t           m_n,
                                  size_t           k,
                                  size_t           ld,
                                  size_t           block_count,
                                  hipStream_t      stream,
                                  bool&            swizzled)
{
    swizzled       = false;
    const bool fp4 = static_cast<int>(datatype) == HIP_R_4F_E2M1;
    // The host path reads fp4 rows at a stride of ld / 2 bytes, which is the device row stride
    // only when ld == k.
    if(isFp6Datatype(datatype) || (fp4 && ld != k) || dBuf.use_HMM)
        return hipSuccess;

    size_t MiK = 0, MiKv = 0, PackK = 0;
    calculateKforSwizzling(datatype, arg, MiK, MiKv, PackK);
    const size_t kElems     = fp4 ? k / 2 : k;
    const size_t elemBytes  = fp4 ? 1 : realDataTypeSize(datatype);
    const size_t KV         = MiKv * PackK;
    const size_t K1         = MiK / MiKv;
    const size_t MK         = MiK * PackK;
    const size_t nMo        = (m_n + 15) / 16;
    const size_t kMult      = swizzleKBlockMultiple(datatype);
    const size_t nKo        = ((kElems + MK - 1) / MK + kMult - 1) / kMult * kMult;
    const size_t total      = b * nMo * 16 * nKo * MK;
    const size_t outBytes   = total * elemBytes;
    const size_t blockBytes = dBuf.getNumBytes() / block_count;
    if((elemBytes != 1 && elemBytes != 2) || total == 0 || outBytes > blockBytes)
        return hipSuccess;

    void*      tmp = nullptr;
    hipError_t err = hipMalloc(&tmp, outBytes);
    // Also drops any earlier unchecked error, so the launch check below sees only this launch.
    (void)hipGetLastError();
    if(err != hipSuccess)
        return hipSuccess;

    const dim3 block(256);
    const dim3 grid(std::min<size_t>((total + block.x - 1) / block.x, 1 << 20));
    if(elemBytes == 1)
        swizzle_tensor_kernel<<<grid, block, 0, stream>>>(
            (uint8_t*)tmp, dBuf.as<uint8_t>(), total, m_n, kElems, KV, K1, nMo, nKo);
    else
        swizzle_tensor_kernel<<<grid, block, 0, stream>>>(
            (uint16_t*)tmp, dBuf.as<uint16_t>(), total, m_n, kElems, KV, K1, nMo, nKo);
    err = hipGetLastError();
    for(size_t i = 0; err == hipSuccess && i < block_count; i++)
        err = hipMemcpyAsync(
            dBuf.as<char>() + i * blockBytes, tmp, outBytes, hipMemcpyDeviceToDevice, stream);
    if(err == hipSuccess)
        err = hipStreamSynchronize(stream);
    (void)hipFree(tmp);
    swizzled = err == hipSuccess;
    return err;
}

template <typename Tout>
Tout cast_from_type(void* in, hipDataType type, size_t index)
{
    constexpr bool tout_is_real = !is_std_complex_v<Tout>;
    switch(type)
    {
    case HIP_R_32F:
        return static_cast<Tout>((static_cast<float*>(in))[index]);
    case HIP_R_64F:
        return static_cast<Tout>((static_cast<double*>(in))[index]);
    case HIP_C_32F:
    {
        auto val = (static_cast<std::complex<float>*>(in))[index];
        if constexpr(tout_is_real)
            return static_cast<Tout>(val.real()); // Extract real part
        else
            return static_cast<Tout>(val); // Cast complex-to-complex
    }
    case HIP_C_64F:
    {
        auto val = (static_cast<std::complex<double>*>(in))[index];
        if constexpr(tout_is_real)
            return static_cast<Tout>(val.real()); // Extract real part
        else
            return static_cast<Tout>(val); // Cast complex-to-complex
    }
    case HIP_R_16F:
        return static_cast<Tout>((static_cast<hipblasLtHalf*>(in))[index]);
    case HIP_R_16BF:
        return static_cast<Tout>((static_cast<hip_bfloat16*>(in))[index]);
    case HIP_R_8F_E4M3_FNUZ:
        return static_cast<Tout>(
            static_cast<hipblasLtHalf>((static_cast<hipblaslt_f8_fnuz*>(in))[index]));
    case HIP_R_8F_E5M2_FNUZ:
        return static_cast<Tout>(
            static_cast<hipblasLtHalf>((static_cast<hipblaslt_bf8_fnuz*>(in))[index]));
    case HIP_R_8F_E4M3:
        return static_cast<Tout>(
            static_cast<hipblasLtHalf>((static_cast<hipblaslt_f8*>(in))[index]));
    case HIP_R_8F_E5M2:
        return static_cast<Tout>(
            static_cast<hipblasLtHalf>((static_cast<hipblaslt_bf8*>(in))[index]));
    case HIP_R_32I:
        return static_cast<Tout>((static_cast<int32_t*>(in))[index]);
    case HIP_R_8I:
        return static_cast<Tout>((static_cast<hipblasLtInt8*>(in))[index]);
    case HIP_R_6F_E2M3:
        hipblaslt_cerr << "cast_from_type() does not support FP6" << std::endl;
        return 0;
    case HIP_R_6F_E3M2:
        hipblaslt_cerr << "cast_from_type() does not support BF6" << std::endl;
        return 0;
    case HIP_R_4F_E2M1:
        hipblaslt_cerr << "cast_from_type() does not support FP4" << std::endl;
        return 0;
    default:
        hipblaslt_cerr << "Error type in cast_from_type()" << std::endl;
        return 0;
    }
}

template <typename Tin>
void saturate_cast_to_type(void* dst, Tin src, hipDataType typeD, size_t indexD)
{
    switch(typeD)
    {
    case HIP_R_32F:
        static_cast<float*>(dst)[indexD] = saturate_cast<float>(src);
        return;
    case HIP_R_64F:
        static_cast<double*>(dst)[indexD] = saturate_cast<double>(src);
        return;
    case HIP_R_16F:
        static_cast<hipblasLtHalf*>(dst)[indexD] = saturate_cast<hipblasLtHalf>(src);
        return;
    case HIP_R_16BF:
        static_cast<hip_bfloat16*>(dst)[indexD] = saturate_cast<hip_bfloat16>(src);
        return;
    case HIP_R_8F_E4M3_FNUZ:
        static_cast<hipblaslt_f8_fnuz*>(dst)[indexD] = saturate_cast<hipblaslt_f8_fnuz>(src);
        return;
    case HIP_R_8F_E5M2_FNUZ:
        static_cast<hipblaslt_bf8_fnuz*>(dst)[indexD] = saturate_cast<hipblaslt_bf8_fnuz>(src);
        return;
    case HIP_R_8F_E4M3:
        static_cast<hipblaslt_f8*>(dst)[indexD] = saturate_cast<hipblaslt_f8>(src);
        return;
    case HIP_R_8F_E5M2:
        static_cast<hipblaslt_bf8*>(dst)[indexD] = saturate_cast<hipblaslt_bf8>(src);
        return;
    case HIP_R_32I:
        static_cast<int32_t*>(dst)[indexD] = saturate_cast<int32_t>(src);
        return;
    case HIP_R_8I:
        static_cast<hipblasLtInt8*>(dst)[indexD] = saturate_cast<hipblasLtInt8>(src);
        return;
    case HIP_R_6F_E2M3:
        hipblaslt_cerr << "cast_from_type() does not support FP6!" << std::endl;
        return;
    case HIP_R_6F_E3M2:
        hipblaslt_cerr << "cast_from_type() does not support BF6!" << std::endl;
        return;
    case HIP_R_4F_E2M1:
        hipblaslt_cerr << "cast_from_type() does not support FP4!" << std::endl;
        return;
    default:
        hipblaslt_cerr << "Error type in cast_from_type()" << std::endl;
    }
}

template <typename Ti, typename Tc, typename Tact, typename F>
void epilogue_func(int64_t     m,
                   int64_t     n,
                   int64_t     ld,
                   int64_t     lde,
                   Ti*         in,
                   void*       out,
                   Tc*         out_raw,
                   Tc*         amaxD,
                   void*       e,
                   hipDataType aux_type,
                   Tc          scaleD,
                   Tc          scaleE,
                   bool        enable_bias,
                   void*       bias,
                   hipDataType bias_type,
                   Tact        arg1,
                   Tact        arg2,
                   F&          act_func,
                   bool        gradient,
                   hipDataType To)
{
    for(int i = 0; i < m; i++)
    {
        Ti bias_data = enable_bias ? cast_from_type<Ti>(bias, bias_type, i) : 0;

#define CALCULATE_EPILOGUE_ACT                                                                 \
    auto pos     = j * ld + i;                                                                 \
    auto epos    = j * lde + i;                                                                \
    auto in_Tact = static_cast<Tact>(in[pos]) + bias_data;                                     \
    if(e && !gradient)                                                                         \
    {                                                                                          \
        saturate_cast_to_type(e, (in_Tact * scaleE), aux_type, epos);                          \
    }                                                                                          \
    Tact in_Tact_act = 0;                                                                      \
    if(gradient)                                                                               \
    {                                                                                          \
        in_Tact_act = act_func(cast_from_type<Tact>(e, aux_type, epos), arg1, arg2) * in_Tact; \
    }                                                                                          \
    else                                                                                       \
        in_Tact_act = act_func(in_Tact, arg1, arg2);

        if(amaxD == nullptr)
        {
#pragma omp parallel for
            for(int j = 0; j < n; j++)
            {
                CALCULATE_EPILOGUE_ACT;
                saturate_cast_to_type(out, in_Tact_act * scaleD, To, pos);
                *(out_raw + pos) = static_cast<Tc>(in_Tact_act * scaleD);
            }
        }
        else
        {
            for(int j = 0; j < n; j++)
            {
                CALCULATE_EPILOGUE_ACT;
                *amaxD = *amaxD > std::abs(static_cast<Tc>(in_Tact_act))
                             ? *amaxD
                             : std::abs(static_cast<Tc>(in_Tact_act));
                saturate_cast_to_type(out, in_Tact_act * scaleD, To, pos);
                *(out_raw + pos) = static_cast<Tc>(in_Tact_act * scaleD);
            }
        }
    }
}

template <typename Tact, typename F>
void epilogue_func(int64_t     m,
                   int64_t     n,
                   int64_t     ld,
                   int64_t     lde,
                   void*       in,
                   void*       out,
                   void*       out_raw,
                   void*       amaxD,
                   void*       e,
                   hipDataType aux_type,
                   void*       scaleD,
                   void*       scaleE,
                   bool        enable_bias,
                   void*       bias,
                   hipDataType bias_type,
                   Tact        arg1,
                   Tact        arg2,
                   F&          act_func,
                   bool        gradient,
                   hipDataType To,
                   hipDataType Tc)
{
    switch(Tc)
    {
    case HIP_R_32F:
        epilogue_func(m,
                      n,
                      ld,
                      lde,
                      (float*)in,
                      out,
                      (float*)out_raw,
                      (float*)amaxD,
                      e,
                      aux_type,
                      *(float*)scaleD,
                      *(float*)scaleE,
                      enable_bias,
                      bias,
                      bias_type,
                      arg1,
                      arg2,
                      act_func,
                      gradient,
                      To);
        return;
    case HIP_R_64F:
        epilogue_func(m,
                      n,
                      ld,
                      lde,
                      (double*)in,
                      out,
                      (double*)out_raw,
                      (double*)amaxD,
                      e,
                      aux_type,
                      *(double*)scaleD,
                      *(double*)scaleE,
                      enable_bias,
                      bias,
                      bias_type,
                      arg1,
                      arg2,
                      act_func,
                      gradient,
                      To);
        return;
    case HIP_R_32I:
        epilogue_func(m,
                      n,
                      ld,
                      lde,
                      (int32_t*)in,
                      out,
                      (int32_t*)out_raw,
                      (int32_t*)amaxD,
                      e,
                      aux_type,
                      *(int32_t*)scaleD,
                      *(int32_t*)scaleE,
                      enable_bias,
                      bias,
                      bias_type,
                      arg1,
                      arg2,
                      act_func,
                      gradient,
                      To);
        return;
    default:
        hipblaslt_cerr << "Error type in epilogue_func()" << std::endl;
        return;
    }
}

template <typename Ti, typename Tc>
void epilogue_func(int64_t     m,
                   int64_t     n,
                   int64_t     ld,
                   int64_t     lde,
                   Ti*         in,
                   void*       out,
                   Tc*         out_raw,
                   Tc*         amaxD,
                   void*       e,
                   hipDataType aux_type,
                   Tc          scaleD,
                   Tc          scaleE,
                   bool        enable_bias,
                   void*       bias,
                   hipDataType bias_type,
                   bool        gradient,
                   hipDataType To)
{
#define CALCULATE_EPILOGUE_BASIC                                   \
    auto pos  = j * ld + i;                                        \
    auto epos = j * lde + i;                                       \
    Tc   temp = static_cast<Ti>(*(in + pos)) + bias_data;          \
    if(e)                                                          \
    {                                                              \
        saturate_cast_to_type(e, (temp * scaleE), aux_type, epos); \
    }

    for(int i = 0; i < m; i++)
    {
        Ti bias_data = enable_bias ? cast_from_type<Ti>(bias, bias_type, i) : 0;

        if(amaxD == nullptr)
        {
#pragma omp parallel for
            for(int j = 0; j < n; j++)
            {
                CALCULATE_EPILOGUE_BASIC;
                temp *= scaleD;
                saturate_cast_to_type(out, temp, To, pos);
                *(out_raw + pos) = static_cast<Tc>(temp);
            }
        }
        else
        {
            for(int j = 0; j < n; j++)
            {
                CALCULATE_EPILOGUE_BASIC;
                *amaxD = *amaxD > std::abs(static_cast<Tc>(temp)) ? *amaxD
                                                                  : std::abs(static_cast<Tc>(temp));
                temp *= scaleD;
                saturate_cast_to_type(out, temp, To, pos);
                *(out_raw + pos) = static_cast<Tc>(temp);
            }
        }
    }
}

void epilogue_func(int64_t     m,
                   int64_t     n,
                   int64_t     ld,
                   int64_t     lde,
                   void*       in,
                   void*       out,
                   void*       out_raw,
                   void*       amaxD,
                   void*       e,
                   hipDataType aux_type,
                   void*       scaleD,
                   void*       scaleE,
                   bool        enable_bias,
                   void*       bias,
                   hipDataType bias_type,
                   bool        gradient,
                   hipDataType To,
                   hipDataType Tc)
{
    switch(Tc)
    {
    case HIP_R_32F:
        epilogue_func(m,
                      n,
                      ld,
                      lde,
                      (float*)in,
                      out,
                      (float*)out_raw,
                      (float*)amaxD,
                      e,
                      aux_type,
                      *(float*)scaleD,
                      *(float*)scaleE,
                      enable_bias,
                      bias,
                      bias_type,
                      gradient,
                      To);
        return;
    case HIP_R_64F:
        epilogue_func(m,
                      n,
                      ld,
                      lde,
                      (double*)in,
                      out,
                      (double*)out_raw,
                      (double*)amaxD,
                      e,
                      aux_type,
                      *(double*)scaleD,
                      *(double*)scaleE,
                      enable_bias,
                      bias,
                      bias_type,
                      gradient,
                      To);
        return;
    case HIP_R_32I:
        epilogue_func(m,
                      n,
                      ld,
                      lde,
                      (int32_t*)in,
                      out,
                      (int32_t*)out_raw,
                      (int32_t*)amaxD,
                      e,
                      aux_type,
                      *(int32_t*)scaleD,
                      *(int32_t*)scaleE,
                      enable_bias,
                      bias,
                      bias_type,
                      gradient,
                      To);
        return;
    default:
        hipblaslt_cerr << "Error type in epilogue_func()" << std::endl;
        return;
    }
}

template <bool SumLd, typename Tc>
void reduction_func(void*       workspace,
                    hipDataType ti,
                    void*       bias,
                    hipDataType bias_type,
                    int         length,
                    int         k,
                    int         s1,
                    int         s2,
                    int         s3,
                    int         batch_count)
{
    assert(batch_count == 1);
    for(int batch = 0; batch < batch_count; batch++)
    {
        for(int i1 = 0; i1 < length; i1++)
        {
            Tc sum = 0;
            for(int i2 = 0; i2 < k; i2++)
            {
                if constexpr(SumLd)
                {
                    sum += cast_from_type<Tc>(workspace, ti, i1 * s2 + i2 * s1 + batch * s3);
                }
                else
                {
                    sum += cast_from_type<Tc>(workspace, ti, i1 * s1 + i2 * s2 + batch * s3);
                }
            }
            saturate_cast_to_type(bias, sum, bias_type, i1);
        }
    }
}

auto _relu = [](auto in, auto /*arg1*/, auto /*arg2*/) -> decltype(in) {
    return static_cast<decltype(in)>(std::max(static_cast<decltype(in)>(0), in));
};

auto _drelu = [](auto in, auto /*arg1*/, auto /*arg2*/) -> decltype(in) {
    return static_cast<decltype(in)>(in > static_cast<decltype(in)>(0) ? 1 : 0);
};

auto _gelu = [](auto in, auto /*arg1*/, auto /*arg2*/) -> decltype(in) {
    using Tc = float;

    constexpr auto k0    = static_cast<Tc>(0.7978845608028654);
    constexpr auto k1    = static_cast<Tc>(0.044715);
    Tc             in_Tc = static_cast<Tc>(in);

    return static_cast<decltype(in)>(
        0.5f * (in_Tc * (1.f + std::tanh(k0 * (in_Tc * (1.f + k1 * (in_Tc * in_Tc)))))));
};

auto _dgelu = [](auto in, auto /*arg1*/, auto /*arg2*/) -> decltype(in) {
    using Tc = float;

    constexpr auto k0    = static_cast<Tc>(0.0535161);
    constexpr auto k1    = static_cast<Tc>(0.398942);
    constexpr auto k2    = static_cast<Tc>(0.0356774);
    constexpr auto k3    = static_cast<Tc>(0.797885);
    Tc             in_Tc = static_cast<Tc>(in);

    Tc pow3 = in_Tc * in_Tc * in_Tc;
    Tc x1   = k0 * pow3 + k1 * in_Tc;
    Tc xx   = k2 * pow3 + k3 * in_Tc;
    Tc x2   = 4 / pow(exp(-xx) + exp(xx), 2);
    Tc tmp  = 0.5 * tanh(xx) + x1 * x2 + 0.5;
    return static_cast<decltype(in)>(0.5f * tanh(xx) + x1 * x2 + 0.5f);
};

// swish with beta=1
auto _silu = [](auto in, auto /*arg1*/, auto /*arg2*/) -> decltype(in) {
    using Tc = float;
    Tc in_Tc = static_cast<Tc>(in);
    return static_cast<decltype(in)>(in_Tc / (1.f + exp(-in_Tc)));
};

// clamp
auto _clamp = [](auto in, auto alpha, auto beta) -> decltype(in) {
    using Tc = float;
    Tc in_Tc = static_cast<Tc>(in);
    return static_cast<decltype(in)>(
        std::max(static_cast<Tc>(alpha), std::min(in_Tc, static_cast<Tc>(beta))));
};

auto _sigmoid = [](auto in, auto /*arg1*/, auto /*arg2*/) -> decltype(in) {
    return static_cast<decltype(in)>(static_cast<decltype(in)>(1)
                                     / (static_cast<decltype(in)>(1) + std::exp(-in)));
};

void testing_matmul_bad_arg(const Arguments& arg)
{
    const int64_t M = 128;
    const int64_t N = 128;
    const int64_t K = 128;

    const int64_t lda = 128;
    const int64_t ldb = 128;
    const int64_t ldc = 128;

    const size_t safe_size = N * lda;

    const hipblasOperation_t transA = HIPBLAS_OP_T;
    const hipblasOperation_t transB = HIPBLAS_OP_N;

    // allocate memory on device
    HipDeviceBuffer dA(arg.a_type, safe_size / 2, arg.HMM);
    HipDeviceBuffer dB(arg.b_type, safe_size, arg.HMM);
    HipDeviceBuffer dC(arg.c_type, safe_size, arg.HMM);
    HipDeviceBuffer dD(arg.d_type, safe_size, arg.HMM);
    CHECK_DEVICE_ALLOCATION(dA.memcheck());
    CHECK_DEVICE_ALLOCATION(dB.memcheck());
    CHECK_DEVICE_ALLOCATION(dC.memcheck());
    CHECK_DEVICE_ALLOCATION(dD.memcheck());

    hipblaslt_local_handle        handle{arg};
    hipblaslt_local_matrix_layout matA(M, K, lda, arg.a_type);
    hipblaslt_local_matrix_layout matB(K, N, ldb, arg.b_type);
    hipblaslt_local_matrix_layout matC(M, N, ldc, arg.c_type);
    hipblaslt_local_matrix_layout matD(M, N, ldc, arg.d_type);
    hipblaslt_local_matmul_descr  matmul(transA,
                                        transB,
                                        arg.compute_type,
                                        arg.scale_type,
                                        arg.compute_input_typeA,
                                        arg.compute_input_typeB);

    size_t                     workspace_size = 0;
    hipblaslt_local_preference pref;

    void* workspace = nullptr;
    float alpha = 1.0, beta = 0.0;

    hipStream_t stream = nullptr;
}

void copy_gemm_to_host(hipStream_t                   stream,
                       const uint32_t&               gemm_count,
                       std::vector<HipHostBuffer>&   hDst,
                       std::vector<HipDeviceBuffer>& dSrc)
{

    CHECK_HIP_ERROR(hipStreamSynchronize(stream));
    for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
    {
        CHECK_HIP_ERROR(synchronize(hDst[gemmIdx], dSrc[gemmIdx], 0, 0, 0, 0, 1, false, stream));
    }
}

template <typename T>
void dumpBuffer(const char* title, T* buf, size_t M, size_t N)
{
    hipblaslt_cout << "----- DUMP: " << title << " -----" << std::endl;
    for(int n = 0; n < N; n++)
    {
        for(int m = 0; m < M; m++)
        {
            hipblaslt_cout << buf[m + n * M] << " ";
        }
        hipblaslt_cout << std::endl;
    }
}

void dumpBuffer(const char* title, hipDataType To, HipHostBuffer& buf, size_t M, size_t N)
{
    switch(To)
    {
    case HIP_R_32F:
        dumpBuffer(title, buf.as<float>(), M, N);
        break;
    default:
        hipblaslt_cerr << "Error type in near_check_general" << std::endl;
        break;
    }

    return;
}

// Length of one bias vector, before any padding or stride between batches.
inline int64_t bias_vector_length(hipblaslt_bias_source source, int64_t m, int64_t n)
{
    return source == hipblaslt_bias_source::b ? n : m;
}

// The CPU bias-gradient reference supports one batch. Check before computing or reading it.
inline void validate_bias_gradient_batch_count(const Arguments& arg, int64_t batches)
{
    if(arg.gradient && arg.bias_vector && batches > 1
       && (arg.unit_check || arg.norm_check || arg.allclose_check))
        throw std::invalid_argument("bias-gradient verification supports only one batch");
}

// The MX element types integer_exact data supports (makeIntegerExactMX in mxDataGen.cpp).
inline bool integer_exact_mx_element_type(hipDataType t)
{
    return t == HIP_R_8F_E4M3 || t == HIP_R_8F_E5M2 || t == HIP_R_6F_E2M3 || t == HIP_R_6F_E3M2;
}

// Returns why fast_check cannot verify this configuration, or an empty string when it can.
inline std::string fast_check_unsupported_reason(const Arguments&     arg,
                                                 hipblasLtBatchMode_t batchMode,
                                                 bool                 do_swizzle,
                                                 hipDataType          TiA,
                                                 hipDataType          TiB,
                                                 hipDataType          To,
                                                 hipDataType          Tc)
{
    if(arg.initialization != hipblaslt_initialization::integer_exact)
        return "fast_check requires initialization: integer_exact";
    if(arg.timing)
        return "fast_check does not support timing runs";
    if(batchMode != HIPBLASLT_BATCH_MODE_STRIDED || arg.grouped_gemm > 0)
        return "fast_check supports single strided-batched GEMMs only";
    if(arg.gradient
       && (arg.activation_type != hipblaslt_activation_type::none || arg.use_e || !arg.bias_vector
           || arg.bias_source == hipblaslt_bias_source::d))
        return "fast_check supports a gradient epilogue only as a bias gradient from A or B "
               "(BGRADA, BGRADB), with no activation and no E input";
    if(arg.gradient && arg.batch_count > 1)
        return "fast_check checks a bias gradient for a single batch only";
    if(!arg.gradient && arg.activation_type != hipblaslt_activation_type::none
       && arg.activation_type != hipblaslt_activation_type::relu
       && arg.activation_type != hipblaslt_activation_type::clamp)
        return "fast_check checks only the relu and clamp activations, which keep integers "
               "exact; GELU, SiLU and sigmoid do not";
    if(!arg.gradient && arg.activation_type != hipblaslt_activation_type::none && !arg.use_e)
        return "fast_check checks an activation through E, the pre-activation output, so it "
               "requires use_e";
    // MX: integer_exact fills fp8 elements with small integers and E8M0 scales with 1, 2 or 4,
    // and fast_check checks against the dequantized values, so both operands must be MX fp8.
    if(isBlockScaling(arg.scaleA) || isBlockScaling(arg.scaleB))
    {
        auto isMxFp8 = [](hipDataType t) { return t == HIP_R_8F_E4M3 || t == HIP_R_8F_E5M2; };
        if(!isBlockScaling(arg.scaleA) || !isBlockScaling(arg.scaleB))
            return "fast_check supports MX scales only on both A and B";
        if(!isMxFp8(TiA) || !isMxFp8(TiB))
            return "fast_check supports MX scales only with fp8 (E4M3, E5M2) A and B";
        // integer_exact writes E8M0 scale codes, which a UE4M3 or UE5M3 format would read as
        // other values.
        if(scaleDataType(arg.scaleA) != HIP_R_8F_UE8M0
           || scaleDataType(arg.scaleB) != HIP_R_8F_UE8M0)
            return "fast_check supports MX scales only in an E8M0 (UE8M0) format";
        // Other orientations have not established agreement between the generator's
        // reference and the device scale layout. In particular, the MX caller currently
        // treats C differently from T even for real inputs. Refuse before allocation.
        if(char_to_hipblas_operation(arg.transA) != HIPBLAS_OP_T
           || char_to_hipblas_operation(arg.transB) != HIPBLAS_OP_N)
            return "fast_check with MX scales requires transA=T and transB=N";
        if(arg.K[0] % blockSize(arg.scaleA) != 0 || arg.K[0] % blockSize(arg.scaleB) != 0)
            return "fast_check supports MX scales only when K is a multiple of the scale block";
        if(arg.batch_count > 1)
            return "fast_check supports MX scales for a single batch only";
    }
    if(do_swizzle)
        return "fast_check does not support swizzled A or B";
    // Without a gradient, fast_check models the bias as one value per row of D, which is what
    // bias_source a and d allocate. bias_source b allocates one value per column.
    if(!arg.gradient && arg.bias_vector && arg.bias_source == hipblaslt_bias_source::b)
        return "fast_check supports a bias with one value per row of D (bias_source a or d), not "
               "bias_source b";
    const int64_t bias_length = bias_vector_length(arg.bias_source, arg.M[0], arg.N[0]);
    if(arg.bias_vector && arg.bias_stride > 0 && arg.bias_stride < bias_length)
        return "fast_check requires bias_stride to be at least the bias vector's length, "
               + std::to_string(bias_length);
    for(hipDataType t : {TiA, TiB, To, Tc})
    {
        std::string why;
        if(!fast_check_supported_type(t, &why))
            return why;
    }
    return {};
}

// Returns why --partitions cannot run this configuration, or an empty string when it can.
// PartitionedGemm takes what the extension Gemm takes; setProblem refuses the epilogue and MX
// combinations it cannot slice, and the run is skipped then.
inline std::string partitioned_unsupported_reason(const Arguments& arg,
                                                  hipDataType      TiA,
                                                  hipDataType      TiB,
                                                  hipDataType      To)
{
    if(arg.split_dim != 'M' && arg.split_dim != 'N' && arg.split_dim != 'B')
        return "split_dim must be M, N or B";
    // Every partition needs at least one index of the split dimension.
    const int64_t splitSize = arg.split_dim == 'M'   ? arg.M[0]
                              : arg.split_dim == 'N' ? arg.N[0]
                                                     : int64_t(arg.batch_count);
    if(splitSize < int64_t(arg.partitions))
        return std::string("the split dimension (") + arg.split_dim + " = "
               + std::to_string(splitSize) + ") is smaller than --partitions "
               + std::to_string(int(arg.partitions));
    if(arg.grouped_gemm > 0 || arg.batch_mode != 0)
        return "partitions support a single strided-batched GEMM only";
    if(arg.scaleE)
        return "partitions do not support an aux scale (scaleE), as the extension Gemm does not";
    if(arg.bias_vector && arg.bias_stride > 0)
        return "partitions do not support a bias per batch (bias_stride)";
    if(isW4A16Scaling(arg.scaleA))
        return "partitions do not support int4 group scales (w4a16)";
    if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT
       || arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT)
        return "partitions do not support BLK32_UE8M0_128_4 scales (they need an order"
               " PartitionedGemm cannot set)";
    // gatherOutputs() reduces amaxD over the partitions in the bench's alpha type.
    const hipDataType Talpha = (TiA == HIP_C_32F || TiA == HIP_C_64F)
                                   ? TiA
                                   : computeTypeToRealDataType(arg.compute_type);
    if(arg.amaxD && Talpha != HIP_R_32F && Talpha != HIP_R_64F)
        return "partitions reduce amaxD over the partitions in f32 or f64 only";
    if(arg.swizzle_a || arg.swizzle_b)
        return "partitions do not support swizzled A or B";
    if(arg.rotating != 0)
        return "partitions do not support rotating buffers";
    if(arg.algo_method != 0)
        return "partitions use the heuristic solution selection only (algo_method 0)";
    if(arg.use_user_args)
        return "partitions do not support user arguments";
    return {};
}

// Returns why this process cannot select Stream-K solutions, or an empty string when it can.
// TensileLite reads TENSILE_SOLUTION_SELECTION_METHOD once per process (Debug::Instance). A case's
// tensile_solution_selection_method sets the variable per handle, after that read, so a case that
// needs the Stream-K solutions needs the variable set when the process starts; this is that value.
// On gfx950 the Stream-K library is the only one, and the variable has no effect.
inline const bool kStreamKSelectedAtStartup = [] {
    const char* method = getenv("TENSILE_SOLUTION_SELECTION_METHOD");
    return method && !strcmp(method, "2");
}();

inline std::string streamk_unavailable_reason()
{
    int device = 0;
    if(hipGetDevice(&device) == hipSuccess)
    {
        hipDeviceProp_t props;
        if(hipGetDeviceProperties(&props, device) == hipSuccess
           && !strncmp(props.gcnArchName, "gfx950", 6))
            return {};
    }
    if(kStreamKSelectedAtStartup)
        return {};
    return "this case covers Stream-K solutions, which the library offers only when the process "
           "starts with TENSILE_SOLUTION_SELECTION_METHOD=2";
}

// Skips the test when buffer placement is unavailable on this platform, and fails it when the
// placement request is invalid.
#ifdef GOOGLE_TEST
#define CHECK_PLACEMENT(ok, unsupported, why) \
    do                                        \
    {                                         \
        if(!(ok))                             \
        {                                     \
            if(unsupported)                   \
                GTEST_SKIP() << (why);        \
            else                              \
                FAIL() << (why);              \
        }                                     \
    } while(0)
#else
#define CHECK_PLACEMENT(ok, unsupported, why)     \
    do                                            \
    {                                             \
        if(!(ok))                                 \
        {                                         \
            hipblaslt_cerr << (why) << std::endl; \
            return;                               \
        }                                         \
    } while(0)
#endif

// Fails the test or the bench run when a placed MXFP6 problem cannot get its arena slots: the
// near-die kernels would read ordinary memory instead.
#ifdef GOOGLE_TEST
#define CHECK_ARENA(ok, why) \
    do                       \
    {                        \
        if(!(ok))            \
            FAIL() << (why); \
    } while(0)
#else
#define CHECK_ARENA(ok, why)                                   \
    do                                                         \
    {                                                          \
        if(!(ok))                                              \
        {                                                      \
            hipblaslt_cerr << "error: " << (why) << std::endl; \
            exit(EXIT_FAILURE);                                \
        }                                                      \
    } while(0)
#endif

// Seed for the fast_check probe vectors: FNV-1a over the test name, so a failure reproduces.
inline uint64_t fast_check_seed(const Arguments& arg)
{
    uint64_t h = 0xcbf29ce484222325ull;
    for(const char* c = arg.name; *c; c++)
        h = (h ^ uint8_t(*c)) * 0x100000001b3ull;
    return h;
}

// Names one solution for failure messages: its position in this test's list and its library
// index. with_kernel adds the kernel name.
inline std::string solution_description(hipblasLtHandle_t      handle,
                                        hipblasLtMatmulAlgo_t& algo,
                                        size_t                 sol,
                                        size_t                 count,
                                        bool                   with_kernel)
{
    std::ostringstream s;
    s << "solution " << sol << " of " << count << " (library index "
      << hipblaslt_ext::getIndexFromAlgo(algo);
    if(with_kernel)
        s << ", kernel " << hipblaslt_ext::getKernelNameFromAlgo(handle, algo);
    s << ")";
    return s.str();
}

// After check(), names the solution that the failure lines it printed were for.
// reported_before is hipblaslt_bench_options::reported_failures() before check().
inline void report_failed_solution(int64_t                reported_before,
                                   hipblasLtHandle_t      handle,
                                   hipblasLtMatmulAlgo_t& algo,
                                   size_t                 sol,
                                   size_t                 count)
{
    if(hipblaslt_bench_options::reported_failures() > reported_before)
        hipblaslt_cerr << "the failed checks above are for "
                       << solution_description(handle, algo, sol, count, true) << std::endl;
}

// The norm check of one output of one gemm, made one batch at a time. The limit applies to each
// batch, so many accurate batches do not add up to a failure; total_error, which the norm_error
// column reports, sums the batches.
struct OutputNormCheck
{
    double  limit       = 0.0;
    bool    can_compare = false; // false when the type has no limit or no norm_check_general
    double  total_error = 0.0;
    double  worst_error = 0.0; // NaN when any batch's error is NaN
    int64_t worst_batch = 0;

    bool passed() const
    {
        return can_compare && worst_error < limit;
    }
};

// Compares each of the batches of an output, read as rows x cols with leading dimension ld.
// batch_data(batch) returns the {reference, result} pointers of that batch.
template <typename BatchData>
OutputNormCheck norm_check_batches(hipDataType type,
                                   double      limit,
                                   int64_t     rows,
                                   int64_t     cols,
                                   int64_t     ld,
                                   int64_t     batches,
                                   BatchData   batch_data)
{
    OutputNormCheck check;
    check.limit       = limit;
    check.can_compare = limit > 0.0 && norm_check_general_supports(type);
    for(int64_t batch = 0; check.can_compare && batch < batches; batch++)
    {
        const auto [gold, result] = batch_data(batch);
        const double error
            = std::abs(norm_check_general('F', rows, cols, ld, 0, gold, result, 1, type));
        check.total_error += error;
        if(!std::isnan(check.worst_error) && (std::isnan(error) || error > check.worst_error))
        {
            check.worst_error = error;
            check.worst_batch = batch;
        }
    }
    return check;
}

// batch_data for norm_check_batches when the batches lie stride elements apart in one buffer.
inline auto
    strided_batches(HipHostBuffer& gold, HipHostBuffer& result, int64_t stride, hipDataType type)
{
    const size_t stride_bytes = stride * realDataTypeSize(type);
    return [&gold, &result, stride_bytes](int64_t batch) {
        return std::pair<void*, void*>{gold.as<char>() + batch * stride_bytes,
                                       result.as<char>() + batch * stride_bytes};
    };
}

// Prints why the norm check of output failed, if it did, and adds the failure to failures.
inline void report_norm_check(const OutputNormCheck& check,
                              const char*            output,
                              int64_t                gemm,
                              hipDataType            type,
                              int64_t&               failures)
{
    if(check.passed())
        return;
    failures++;
    if(!check.can_compare)
        hipblaslt_cerr << "norm check of " << output << " of gemm " << gemm
                       << " not done: no norm limit or comparison for "
                       << hip_datatype_to_string(type) << ", so " << output << " was not verified"
                       << std::endl;
    else
        hipblaslt_cerr << "norm check failed for " << output << " of gemm " << gemm << ": batch "
                       << check.worst_batch << " has norm_error " << check.worst_error
                       << ", at or above the limit of " << check.limit << std::endl;
}

// The skip_launch_solution self-test, after check(): the solution that was never launched must
// fail the checks of D, and every other solution must pass them. outputsFilled names each other
// output the case checks (E, the bias gradient, amaxD) and whether check() read the NaN fill back
// from it, which only the solution that was never launched may leave. Returns whether sol is the
// solution that was never launched.
inline bool
    check_skip_launch_self_test(const Arguments&                                 arg,
                                int64_t                                          failures_before,
                                const std::vector<std::pair<std::string, bool>>& outputsFilled,
                                hipblasLtHandle_t                                handle,
                                hipblasLtMatmulAlgo_t&                           algo,
                                size_t                                           sol,
                                size_t                                           count)
{
    if(arg.skip_launch_solution < 0)
        return false;
    const bool skipped  = int64_t(sol) == arg.skip_launch_solution;
    const bool reported = hipblaslt_bench_options::verification_failures() > failures_before;
    std::vector<std::string> errors;
    if(skipped != reported)
        errors.push_back(skipped ? "was never launched, but D passed its checks"
                                 : "failed the checks of D");
    for(const auto& [output, filled] : outputsFilled)
        if(filled != skipped)
            errors.push_back(skipped
                                 ? "was never launched, but " + output + " did not hold the fill"
                                 : "left the fill in " + output);
    for(const auto& error : errors)
    {
        const std::string message
            = "skip_launch_solution: " + solution_description(handle, algo, sol, count, true) + " "
              + error;
#ifdef GOOGLE_TEST
        ADD_FAILURE() << message;
#else
        hipblaslt_cerr << message << std::endl;
#endif
    }
    return skipped;
}

// Compares host copies of the outputs (hD_1, and hE, hAmaxD and hBias where they are outputs)
// with the references. The caller copies them from the launch being checked.
void check(const Arguments&              arg,
           const uint32_t&               gemm_count,
           const std::vector<int64_t>&   M,
           const std::vector<int64_t>&   N,
           const std::vector<int64_t>&   ldd,
           const std::vector<int64_t>&   lde,
           const std::vector<int64_t>&   stride_d,
           const std::vector<int64_t>&   stride_e,
           const std::vector<int>&       num_batches,
           const std::vector<size_t>&    size_bias,
           std::vector<HipHostBuffer>&   hD_gold,
           std::vector<HipHostBuffer>&   hD_1,
           std::vector<HipHostBuffer>&   hAmaxD_gold,
           std::vector<HipHostBuffer>&   hAmaxD,
           std::vector<HipHostBuffer>&   hE_gold,
           std::vector<HipHostBuffer>&   hE,
           std::vector<HipHostBuffer>&   hBias_gold,
           std::vector<HipHostBuffer>&   hBias,
           std::vector<double>&          tol,
           double&                       hipblaslt_error,
           double&                       hipblaslt_atol,
           double&                       hipblaslt_rtol,
           double&                       hipblaslt_max_ulp,
           double&                       hipblaslt_avg_ulp,
           hipDataType                   To,
           hipDataType                   Tbias,
           hipDataType                   Taux,
           hipDataType                   Tc,
           hipblasLtBatchMode_t          batchMode = HIPBLASLT_BATCH_MODE_STRIDED)
{
    // ULP error accumulators (sum/count are used to derive the average below)
    double ulp_sum_total   = 0.0;
    size_t ulp_count_total = 0;

    // Every gemm and batch folds its allclose pair into this one; see allclose.hpp.
    if(arg.allclose_check)
    {
        hipblaslt_atol = 0;
        hipblaslt_rtol = 0;
    }

    for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
    {
        validate_bias_gradient_batch_count(arg, num_batches[gemmIdx]);
        // Check Inf/NaN consistency first so "Inf turned into NaN" bugs fail with a clear message.
        // Mirror the unit/norm-check buffer branching: pointer-array mode uses per-batch buffers,
        // so a strided read over num_batches would compare the wrong buffers / go out of bounds.
        if(arg.unit_check || arg.norm_check)
        {
            if(batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                check_special_value_consistency(M[gemmIdx],
                                                N[gemmIdx],
                                                ldd[gemmIdx],
                                                stride_d[gemmIdx],
                                                hD_gold[gemmIdx].buf(),
                                                hD_1[gemmIdx].buf(),
                                                num_batches[gemmIdx],
                                                To);
            }
            else
            {
                for(int batch = 0; batch < num_batches[gemmIdx]; batch++)
                {
                    check_special_value_consistency(M[gemmIdx],
                                                    N[gemmIdx],
                                                    ldd[gemmIdx],
                                                    0,
                                                    hD_gold[batch].buf(),
                                                    hD_1[batch].buf(),
                                                    1,
                                                    To);
                }
            }
        }
        if(arg.unit_check)
        {
            if(batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                if(tol[gemmIdx] != 0)
                {
                    near_check_general(M[gemmIdx],
                                       N[gemmIdx],
                                       ldd[gemmIdx],
                                       stride_d[gemmIdx],
                                       hD_gold[gemmIdx].buf(),
                                       hD_1[gemmIdx].buf(),
                                       num_batches[gemmIdx],
                                       tol[gemmIdx],
                                       To);
                }
                else
                {
                    unit_check_general(M[gemmIdx],
                                       N[gemmIdx],
                                       ldd[gemmIdx],
                                       stride_d[gemmIdx],
                                       hD_gold[gemmIdx].buf(),
                                       hD_1[gemmIdx].buf(),
                                       num_batches[gemmIdx],
                                       To);
                }
            }
            else if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                for(int batch = 0; batch < num_batches[gemmIdx]; batch++)
                {
                    if(tol[gemmIdx] != 0)
                    {
                        near_check_general(M[gemmIdx],
                                           N[gemmIdx],
                                           ldd[gemmIdx],
                                           0,
                                           hD_gold[batch].buf(),
                                           hD_1[batch].buf(),
                                           1,
                                           tol[gemmIdx],
                                           To);
                    }
                    else
                    {
                        unit_check_general(M[gemmIdx],
                                           N[gemmIdx],
                                           ldd[gemmIdx],
                                           0,
                                           hD_gold[batch].buf(),
                                           hD_1[batch].buf(),
                                           1,
                                           To);
                    }
                }
            }
            if(batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                if(arg.amaxD)
                {
                    if(tol[gemmIdx] != 0)
                    {
                        near_check_general(1,
                                           1,
                                           1,
                                           1,
                                           hAmaxD_gold[gemmIdx].buf(),
                                           hAmaxD[gemmIdx].buf(),
                                           1,
                                           tol[gemmIdx],
                                           Tc);
                    }
                    else
                    {
                        unit_check_general(
                            1, 1, 1, 1, hAmaxD_gold[gemmIdx].buf(), hAmaxD[gemmIdx].buf(), 1, Tc);
                    }
                }
                if(!arg.gradient && arg.use_e)
                {
                    if(tol[gemmIdx] != 0)
                    {
                        near_check_general(M[gemmIdx],
                                           N[gemmIdx],
                                           lde[gemmIdx],
                                           stride_e[gemmIdx],
                                           hE_gold[gemmIdx].buf(),
                                           hE[gemmIdx].buf(),
                                           num_batches[gemmIdx],
                                           tol[gemmIdx],
                                           Taux);
                    }
                    else
                    {
                        unit_check_general(M[gemmIdx],
                                           N[gemmIdx],
                                           lde[gemmIdx],
                                           stride_e[gemmIdx],
                                           hE_gold[gemmIdx].buf(),
                                           hE[gemmIdx].buf(),
                                           num_batches[gemmIdx],
                                           Taux);
                    }
                }
                if(arg.gradient && arg.bias_vector)
                {
                    if(tol[gemmIdx] != 0)
                    {
                        near_check_general(size_bias[gemmIdx],
                                           1,
                                           size_bias[gemmIdx],
                                           size_bias[gemmIdx],
                                           hBias_gold[gemmIdx].buf(),
                                           hBias[gemmIdx].buf(),
                                           num_batches[gemmIdx],
                                           tol[gemmIdx],
                                           Tbias);
                    }
                    else
                    {
                        unit_check_general(size_bias[gemmIdx],
                                           1,
                                           size_bias[gemmIdx],
                                           size_bias[gemmIdx],
                                           hBias_gold[gemmIdx].buf(),
                                           hBias[gemmIdx].buf(),
                                           num_batches[gemmIdx],
                                           Tbias);
                    }
                }
            }
        }

        if(arg.norm_check)
        {
            // Each check prints why it failed before its assertion can stop the run. Failed
            // checks of D count toward --verify_strict; those of the other outputs do not.
            const OutputNormCheck d = norm_check_batches(
                To,
                norm_tolerance(To, arg.compute_type, arg.a_type, arg.b_type),
                M[gemmIdx],
                N[gemmIdx],
                ldd[gemmIdx],
                num_batches[gemmIdx],
                [&](int64_t batch) {
                    if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
                        return std::pair<void*, void*>{hD_gold[batch].buf(), hD_1[batch].buf()};
                    return strided_batches(hD_gold[gemmIdx], hD_1[gemmIdx], stride_d[gemmIdx], To)(
                        batch);
                });
            hipblaslt_error += d.total_error;
            report_norm_check(
                d, "D", gemmIdx, To, hipblaslt_bench_options::verification_failures());
            if(arg.norm_check_assert)
            {
                CHECK_SUCCESS(d.passed());
            }
            if(batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                if(arg.amaxD)
                {
                    // amaxD is one scalar for the entire GEMM, including all its batches.
                    const OutputNormCheck amax = norm_check_batches(
                        Tc,
                        norm_tolerance(Tc),
                        1,
                        1,
                        1,
                        1,
                        strided_batches(hAmaxD_gold[gemmIdx], hAmaxD[gemmIdx], 1, Tc));
                    hipblaslt_error += amax.total_error;
                    report_norm_check(amax,
                                      "amaxD",
                                      gemmIdx,
                                      Tc,
                                      hipblaslt_bench_options::extra_check_failures());
                    if(arg.norm_check_assert)
                    {
                        CHECK_SUCCESS(amax.passed());
                    }
                }
                if(!arg.gradient && arg.use_e)
                {
                    const OutputNormCheck e = norm_check_batches(
                        Taux,
                        norm_tolerance(Taux, arg.compute_type, arg.a_type, arg.b_type),
                        M[gemmIdx],
                        N[gemmIdx],
                        lde[gemmIdx],
                        num_batches[gemmIdx],
                        strided_batches(hE_gold[gemmIdx], hE[gemmIdx], stride_e[gemmIdx], Taux));
                    hipblaslt_error += e.total_error;
                    report_norm_check(
                        e, "E", gemmIdx, Taux, hipblaslt_bench_options::extra_check_failures());
                    if(arg.norm_check_assert)
                    {
                        CHECK_SUCCESS(e.passed());
                    }
                }
                if(arg.gradient && arg.bias_vector)
                {
                    const int64_t bias_length
                        = bias_vector_length(arg.bias_source, M[gemmIdx], N[gemmIdx]);
                    const OutputNormCheck bias = norm_check_batches(
                        Tbias,
                        norm_tolerance(Tbias),
                        bias_length,
                        1,
                        bias_length,
                        1,
                        strided_batches(hBias_gold[gemmIdx], hBias[gemmIdx], bias_length, Tbias));
                    hipblaslt_error += bias.total_error;
                    report_norm_check(bias,
                                      "the bias gradient",
                                      gemmIdx,
                                      Tbias,
                                      hipblaslt_bench_options::extra_check_failures());
                    if(arg.norm_check_assert)
                    {
                        CHECK_SUCCESS(bias.passed());
                    }
                }
            }
        }

        if(arg.allclose_check)
        {
            double          gemm_atol = 0;
            double          gemm_rtol = 0;
            AllcloseFailure failure;
            if(batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                allclose_check_general('F',
                                       M[gemmIdx],
                                       N[gemmIdx],
                                       ldd[gemmIdx],
                                       stride_d[gemmIdx],
                                       hD_gold[gemmIdx].buf(),
                                       hD_1[gemmIdx].buf(),
                                       num_batches[gemmIdx],
                                       gemm_atol,
                                       gemm_rtol,
                                       To,
                                       &failure);
            }
            else
            {
                for(int batch = 0; batch < num_batches[gemmIdx]; batch++)
                {
                    double          batch_atol;
                    double          batch_rtol;
                    AllcloseFailure batch_failure;
                    allclose_check_general('F',
                                           M[gemmIdx],
                                           N[gemmIdx],
                                           ldd[gemmIdx],
                                           0,
                                           hD_gold[batch].buf(),
                                           hD_1[batch].buf(),
                                           1,
                                           batch_atol,
                                           batch_rtol,
                                           To,
                                           &batch_failure);
                    allclose_merge_pair(gemm_atol, gemm_rtol, batch_atol, batch_rtol);
                    allclose_merge_failure(failure, batch_failure, batch);
                }
            }
            allclose_merge_pair(hipblaslt_atol, hipblaslt_rtol, gemm_atol, gemm_rtol);
            if(failure.bad_count)
            {
                hipblaslt_bench_options::verification_failures()++;
                hipblaslt_cerr << "allclose check failed for D of gemm " << gemmIdx << ": "
                               << allclose_failure_message(failure) << std::endl;
            }
            // The skip_launch_solution self-test expects the solution it never launched to fail
            // here, and fails the case itself when any other solution does.
            if(arg.norm_check_assert && arg.skip_launch_solution < 0)
                CHECK_SUCCESS(failure.bad_count == 0);
        }

        if(arg.ulp_check)
        {
            if(batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                ulp_check_general(M[gemmIdx],
                                  N[gemmIdx],
                                  ldd[gemmIdx],
                                  stride_d[gemmIdx],
                                  hD_gold[gemmIdx].buf(),
                                  hD_1[gemmIdx].buf(),
                                  num_batches[gemmIdx],
                                  hipblaslt_max_ulp,
                                  ulp_sum_total,
                                  ulp_count_total,
                                  To);
            }
            else
            {
                for(int batch = 0; batch < num_batches[gemmIdx]; batch++)
                {
                    ulp_check_general(M[gemmIdx],
                                      N[gemmIdx],
                                      ldd[gemmIdx],
                                      0,
                                      hD_gold[batch].buf(),
                                      hD_1[batch].buf(),
                                      1,
                                      hipblaslt_max_ulp,
                                      ulp_sum_total,
                                      ulp_count_total,
                                      To);
                }
            }
        }
    }

    if(arg.ulp_check && ulp_count_total > 0)
        hipblaslt_avg_ulp = ulp_sum_total / ulp_count_total;
}

// A function to determine the default aux_type
hipDataType derive_unset_aux_type(const Arguments& arg)
{
    static const std::set<hipDataType> supported_aux_types = {
        HIP_R_16F,
        HIP_R_16BF,
        HIP_R_8F_E4M3_FNUZ,
        HIP_R_8F_E4M3,
    };

    hipDataType real_aux_type = arg.aux_type;

    // when aux type is unset
    if(arg.aux_type == HIPBLASLT_DATATYPE_INVALID)
    {
        real_aux_type = arg.d_type;
    }

    if(real_aux_type != arg.d_type && supported_aux_types.count(real_aux_type) == 0)
        throw std::invalid_argument("Invalid aux type "
                                    + std::string(hip_datatype_to_string(real_aux_type)));

    return real_aux_type;
}

void testing_matmul_with_bias(const Arguments& arg,
                              hipDataType      TiA,
                              hipDataType      TiB,
                              hipDataType      To,
                              hipDataType      Tc,
                              hipDataType      TciA,
                              hipDataType      TciB,
                              hipDataType      Tbias,
                              hipDataType      Taux);

void testing_matmul(const Arguments& arg)
{
    hipDataType tiA = arg.a_type;
    hipDataType tiB = arg.b_type;
    hipDataType to  = arg.c_type;
    hipDataType tc  = computeTypeToRealDataType(arg.compute_type);
    hipDataType tciA, tciB;

    // after this, tciA and tciB should not be invalid
    std::tie(tciA, tciB) = derive_unset_compute_input_type(arg);

    // after this, real bias type should not be invalid
    hipDataType real_bias_type = derive_unset_bias_type(arg);
    Arguments   arg_revised    = arg;
    arg_revised.bias_type      = real_bias_type;

    hipDataType real_aux_type = derive_unset_aux_type(arg);
    arg_revised.aux_type      = real_aux_type;

    // Set the values of flush, rotating size, cold_iters and hot_iters only for internal use
    hipblasltSetFlushValue(arg.flush);
    hipblasltSetRotatingBufferSizeValue(arg.rotating);
    hipblasltSetColdIterationsValue(arg.cold_iters);
    hipblasltSetHotIterationsValue(arg.iters);

    // maf2_0_unit_scale is the MAF2.0 plan for block-scaled FP8 and FP4 (all scales 1, N(0,1)
    // data); reject block-scaled FP6 before any resources are created.
    auto const unitScaleType = [](hipDataType t) {
        return t == HIP_R_8F_E4M3 || t == HIP_R_8F_E5M2
               || t == static_cast<hipDataType>(HIP_R_4F_E2M1);
    };
    if(arg.initialization == hipblaslt_initialization::maf2_0_unit_scale
       && ((isBlockScaling(arg.scaleA) && !unitScaleType(arg.a_type))
           || (isBlockScaling(arg.scaleB) && !unitScaleType(arg.b_type))))
        throw std::invalid_argument(
            "maf2_0_unit_scale applies to block-scaled fp8 and fp4 inputs only; use maf2_0");

    // integer_exact: skip gfx11 only for 16-bit A (fp16/bf16)—GPU vs CPU exact match unreliable there;
    // f32/f64 (and TF32x1 f32 path) still run on Navi.
    if(arg.initialization == hipblaslt_initialization::integer_exact)
    {
        const bool is_16bit = (tiA == HIP_R_16F || tiA == HIP_R_16BF);
        if(hipblaslt_get_arch_major() == 11 && is_16bit)
        {
            hipblaslt_cout << "Skipping integer_exact on gfx11 for 16-bit float (fp16/bf16 A)"
                           << std::endl;
            return;
        }
        // fast_check models the rounding of large results into 16-bit outputs, so the limit
        // applies only when a host reference comparison runs.
        // A misspelled pattern must fail here rather than be hidden by the skip below.
        IntegerExactPattern pattern = IntegerExactPattern::standard;
        if(!parse_integer_exact_pattern(arg.integer_exact_pattern, pattern))
        {
            std::string why = std::string("unknown integer_exact_pattern '")
                              + arg.integer_exact_pattern + "'; use ternary or sparse_k";
#ifdef GOOGLE_TEST
            FAIL() << why;
#else
            hipblaslt_cerr << why << std::endl;
            return;
#endif
        }
        // sparse_k keeps every result below 2 * 17 * 4 + 4 = 140 whatever K is, as long as alpha
        // and beta are at most 2 and nothing else scales the result.
        const bool host_reference = arg.unit_check || arg.norm_check || arg.allclose_check;
        const bool sparse_k_bounded
            = pattern == IntegerExactPattern::sparse_k && std::fabs(arg.alpha) <= 2
              && std::fabs(arg.beta) <= 2 && !arg.scaleAlpha_vector && !arg.bias_vector
              && arg.scaleA == hipblaslt_scaling_format::none
              && arg.scaleB == hipblaslt_scaling_format::none && !arg.scaleC && !arg.scaleD;
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
        // MX integer_exact data is exact against the fp32 host reference only while
        // integerExactMXSumBound(K) * |alpha| stays below 2^24 (see mxDataGen.hpp).
        if(host_reference && (isBlockScaling(arg.scaleA) || isBlockScaling(arg.scaleB)))
        {
            const int32_t gemm_count = std::max(1, arg.grouped_gemm);
            for(int32_t i = 0; i < gemm_count; i++)
            {
                const double bound = double(integerExactMXSumBound(arg.K[i]))
                                     * std::max(1.0, std::fabs(double(arg.alpha)));
                if(bound >= double(kIntegerExactMXExactLimit))
                {
                    std::string why = "integer_exact MX data with K=" + std::to_string(arg.K[i])
                                      + " bounds |alpha * D| by " + std::to_string(bound)
                                      + ", which is not below 2^24, so the exact host check "
                                        "does not hold";
#ifdef GOOGLE_TEST
                    FAIL() << why;
#else
                    hipblaslt_cerr << why << std::endl;
                    return;
#endif
                }
            }
        }
#endif
        if(is_16bit && (host_reference || !arg.fast_check) && !sparse_k_bounded)
        {
            // alpha=2: |2*dot|<=8K; beta=-2 adds 2*C. fp16 exact int ~2048 => K<=256 for both betas used
            const int32_t k_limit
                = (arg.alpha == 2.0f && (arg.beta == 0.0f || arg.beta == -2.0f)) ? 256 : 512;
            const int32_t gemm_count = std::max(1, arg.grouped_gemm);
            for(int32_t i = 0; i < gemm_count; i++)
            {
                if(arg.K[i] > k_limit)
                {
                    hipblaslt_cout << "Skipping integer_exact: 16-bit format with K=" << arg.K[i]
                                   << " > " << k_limit << " (exact representability limit)"
                                   << std::endl;
                    return;
                }
            }
        }
    }

    // FP16 full-matrix accumulator probe (see hipblaslt_init_device fp16_accumulator_probe).
    if(arg.initialization == hipblaslt_initialization::fp16_accumulator_probe)
    {
        if(tiA != HIP_R_16F || tiB != HIP_R_16F || to != HIP_R_16F || arg.d_type != HIP_R_16F
           || arg.compute_type != HIPBLAS_COMPUTE_32F)
        {
            hipblaslt_cout
                << "Skipping fp16_accumulator_probe: requires f16 A/B/C/D and HIPBLAS_COMPUTE_32F"
                << std::endl;
            return;
        }
        if(arg.transA != 'N' || arg.transB != 'N')
        {
            hipblaslt_cout << "Skipping fp16_accumulator_probe: only NN transposes supported"
                           << std::endl;
            return;
        }
        if(arg.grouped_gemm > 0)
        {
            hipblaslt_cout << "Skipping fp16_accumulator_probe: grouped_gemm not supported"
                           << std::endl;
            return;
        }
        if(arg.bias_vector || arg.activation_type != hipblaslt_activation_type::none || arg.use_e
           || arg.gradient || arg.scaleA != hipblaslt_scaling_format::none
           || arg.scaleB != hipblaslt_scaling_format::none || arg.scaleC || arg.scaleD || arg.scaleE
           || arg.scaleAlpha_vector || arg.device_scalar_alpha || arg.amaxScaleA || arg.amaxScaleB
           || arg.amaxD)
        {
            hipblaslt_cout
                << "Skipping fp16_accumulator_probe: requires default epilogue (no bias, "
                   "activation, aux, or scaling)"
                << std::endl;
            return;
        }
        if(arg.beta != 0.0f)
        {
            hipblaslt_cout << "Skipping fp16_accumulator_probe: requires beta == 0" << std::endl;
            return;
        }
        const int32_t gemm_count_pe = std::max(1, arg.grouped_gemm);
        for(int32_t i = 0; i < gemm_count_pe; i++)
        {
            if((arg.K[i] & 1) != 0)
            {
                hipblaslt_cout << "Skipping fp16_accumulator_probe: odd K not supported (K="
                               << arg.K[i] << ")" << std::endl;
                return;
            }
        }
    }

    // Require K-contiguous A, unbatched scales, and shapes supported without a tail loop.
    if(isW4A16Scaling(arg.scaleA))
    {
        const int   groupSize = w4a16GroupSize(arg.scaleA);
        const char* why       = nullptr;
        if(arg.a_type != HIP_R_4I)
            why = "requires --a_type i4_r";
        else if(tiB != HIP_R_16BF && tiB != HIP_R_16F)
            why = "requires a bf16 or f16 B";
        else if(arg.c_type != tiB || arg.d_type != tiB)
            why = "requires C and D to have B's type";
        else if(arg.transA != 'T' || arg.transB != 'N')
            why = "requires TN (--transA T --transB N)";
        else if(arg.grouped_gemm > 0)
            why = "does not support grouped GEMM";
        else if(arg.batch_count > 1)
            why = "does not support batch_count > 1 (the scale tensor has no batch dimension)";
        else if(arg.lda[0] < arg.K[0] || arg.lda[0] % 8 != 0)
            why = "requires lda >= K and lda % 8 == 0";
        else if(arg.K[0] % groupSize != 0)
            why = "requires K to be a multiple of the scale group size";
        else if(arg.K[0] % 8 != 0)
            why = "requires K to be a multiple of 8 (one dword of int4 per global load)";
        if(why)
        {
#ifdef GOOGLE_TEST
            GTEST_SKIP() << "w4a16 " << why;
#else
            hipblaslt_cout << "Skipping w4a16: " << why << std::endl;
            return;
#endif
        }
    }

    if(arg.partitions > 1)
    {
        const std::string reason = partitioned_unsupported_reason(arg, arg.a_type, arg.b_type, arg.c_type);
        if(!reason.empty())
        {
#ifdef GOOGLE_TEST
            GTEST_SKIP() << reason;
#else
            hipblaslt_cout << "Skipping partitions: " << reason << std::endl;
            return;
#endif
        }
    }

    if(arg.api_method == kApiMethodGroupedC)
    {
        const std::string reason = groupedCApiUnsupportedReason(arg);
        if(!reason.empty())
            hipblaslt_cerr << "api_method grouped_gemm_c " << reason << std::endl;
        CHECK_SUCCESS(reason.empty());
    }

    // for all f8/bf8 cases including mix mode
    if((realDataTypeSize(tiA) == 1 || realDataTypeSize(tiB) == 1) && tc != HIP_R_32I)
    {
        if(to == HIP_R_16BF || to == HIP_R_32F)
        {
            if(real_bias_type == HIP_R_16BF)
            {
                return testing_matmul_with_bias(
                    arg_revised, tiA, tiB, to, tc, tciA, tciB, HIP_R_16BF, real_aux_type);
            }
            else
            {
                return testing_matmul_with_bias(
                    arg_revised, tiA, tiB, to, tc, tciA, tciB, HIP_R_32F, real_aux_type);
            }
        }
        else
        {
            if(real_bias_type == HIP_R_16F || real_bias_type == HIP_R_16BF)
            {
                return testing_matmul_with_bias(
                    arg_revised, tiA, tiB, to, tc, tciA, tciB, real_bias_type, real_aux_type);
            }
            else
            {
                return testing_matmul_with_bias(
                    arg_revised, tiA, tiB, to, tc, tciA, tciB, HIP_R_32F, real_aux_type);
            }
        }
    }
    else if(to == HIP_R_16F)
    {
        if(real_bias_type == HIP_R_16F)
        {
            return testing_matmul_with_bias(
                arg_revised, tiA, tiB, to, tc, tciA, tciB, HIP_R_16F, real_aux_type);
        }
        else
        {
            return testing_matmul_with_bias(
                arg_revised, tiA, tiB, to, tc, tciA, tciB, HIP_R_32F, real_aux_type);
        }
    }
    else if(to == HIP_R_16BF)
    {
        if(real_bias_type == HIP_R_16BF)
        {
            return testing_matmul_with_bias(
                arg_revised, tiA, tiB, to, tc, tciA, tciB, HIP_R_16BF, real_aux_type);
        }
        else
        {
            return testing_matmul_with_bias(
                arg_revised, tiA, tiB, to, tc, tciA, tciB, HIP_R_32F, real_aux_type);
        }
    }
    else if(to == HIP_R_32F || to == HIP_R_32I || to == HIP_R_8I || to == HIP_R_64F
            || to == HIP_C_32F || to == HIP_C_64F)
    {
        //set Tbias to To
        return testing_matmul_with_bias(
            arg_revised, tiA, tiB, to, tc, tciA, tciB, to, real_aux_type);
    }
    // shouldn't arrive here
    hipblaslt_test_invalid{}(arg);
    return;
}

// Owns a hipStream_t and destroys it when it goes out of scope, including on early returns
// (gtest assertions) and exceptions.
class HipStreamOwner
{
public:
    HipStreamOwner() = default;
    ~HipStreamOwner()
    {
        if(m_stream)
            (void)hipStreamDestroy(m_stream);
    }
    HipStreamOwner(const HipStreamOwner&)            = delete;
    HipStreamOwner& operator=(const HipStreamOwner&) = delete;

    hipStream_t* put()
    {
        return &m_stream;
    }
    operator hipStream_t() const
    {
        return m_stream;
    }

private:
    hipStream_t m_stream = nullptr;
};

// The GemmEpilogue scaling type of a hipblaslt-bench scale format.
inline hipblasLtMatmulMatrixScale_t extMatrixScale(hipblaslt_scaling_format f)
{
    switch(f)
    {
    case hipblaslt_scaling_format::Vector:
        return HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    case hipblaslt_scaling_format::Block_32_UE8M0:
        return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    case hipblaslt_scaling_format::Block_16_UE8M0:
        return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE8M0_EXT;
    case hipblaslt_scaling_format::Block_32_UE4M3:
        return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE4M3_EXT;
    case hipblaslt_scaling_format::Block_16_UE4M3:
        return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    case hipblaslt_scaling_format::Block_32_UE5M3:
        return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE5M3_EXT;
    case hipblaslt_scaling_format::Block_16_UE5M3:
        return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT;
    case hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT:
        return HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT;
    case hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT:
        return HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT;
    case hipblaslt_scaling_format::Block_128_UE8M0:
        return HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT;
    case hipblaslt_scaling_format::Block_32_UE8M0_128_4_PAGE24_EXT:
        return HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT;
    default:
        // Client scale values match the public API enum.
        if(isW4A16Scaling(f))
            return static_cast<hipblasLtMatmulMatrixScale_t>(f);
        return HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    }
}

// --partitions N: one GEMM run as N slices with hipblaslt_experimental::PartitionedGemm. The slices run on the
// partitions of a GPU in DPX mode when the current device is one of them (see partition_devices.hpp),
// and all on the current device otherwise (SPX: the same result, only for checking results, not for speed).
// Partition 0 runs on the caller's handle and stream; this holds the others (handle, stream,
// workspace, counters). A, B, C and D live in the caller's device 0 buffers. A tensor placed Shared
// is read (or written) by the other partitions over peer access; a Replicated one gets a full
// copy on every partition device (inputs copied from device 0 in initialize(), the slices of a
// replicated D gathered back into the device 0 D by gatherOutputs()), so the copy-back, the check
// and the reporting of testing_matmul still see one full D. The epilogue tensors follow the
// placement of a matrix (see PartitionedExtras); amaxD is always one per partition, and the
// largest goes to the device 0 amaxD. run() joins every partition's stream back into the caller's
// stream, so a timer or an event on that stream covers the whole span.
struct PartitionedExtras
{
    enum Index
    {
        Bias,
        ScaleA,
        ScaleB,
        ScaleC,
        ScaleD,
        AlphaVec,
        Aux,
        AmaxD,
        Count
    };
    const void* ptr[Count]   = {}; // device 0 buffers, null when unused
    size_t      bytes[Count] = {};
    bool        alphaScalar  = false; // AlphaVec is the device scalar alpha
    bool        biasOut      = false; // a bias gradient
    bool        auxOut       = false;
    size_t      biasElem = 0, auxElem = 0;
    int64_t     lde = 0, strideE = 0;
    hipDataType amaxType = HIP_R_32F;

    // The matrix (A, B, C, D) whose placement extra `t` follows; -1: one per partition.
    int follows(int t) const
    {
        switch(t)
        {
        case Bias:
            return biasOut ? 3 : 2;
        case ScaleA:
            return 0;
        case ScaleB:
            return 1;
        case Aux:
            return 3;
        case AmaxD:
            return -1;
        default:
            return 2;
        }
    }
};

class PartitionedRun
{
public:
    PartitionedRun(const Arguments&   arg,
                   hipblasLtHandle_t  handle0,
                   hipStream_t        stream0,
                   hipblasOperation_t transA,
                   hipblasOperation_t transB)
        : m_dim(arg.split_dim == 'M'   ? hipblaslt_experimental::SplitDim::M
                : arg.split_dim == 'B' ? hipblaslt_experimental::SplitDim::Batch
                                       : hipblaslt_experimental::SplitDim::N)
        , m_dElem(realDataTypeSize(arg.d_type))
    {
        for(int t = 0; t < 4; t++)
            m_replicated[t] = arg.part_place[t] == 'R';
        // Only a shared tensor is reached across devices; replicas are copied with hipMemcpy.
        const bool anyShared = std::any_of(
            std::begin(m_replicated), std::end(m_replicated), [](bool r) { return !r; });
        int previous = 0;
        check(hipGetDevice(&previous), "hipGetDevice");
        m_devices = hipblaslt_partitions::partitionDevices(size_t(arg.partitions), previous);
        try
        {
            std::vector<hipblasLtHandle_t> handles{handle0};
            m_streams.push_back(stream0);
            // One counter per partition plus one for checkpoint(), in host memory every device
            // can reach: the partitions are ordered with stream writes and waits on them.
            // Created here, so that run() only enqueues.
            for(int i = 0; i <= int(arg.partitions); i++)
            {
                void* word = nullptr;
                check(hipHostMalloc(
                          &word, sizeof(uint64_t), hipHostMallocCoherent | hipHostMallocPortable),
                      "hipHostMalloc");
                m_counters.push_back(static_cast<uint64_t*>(word));
                *m_counters.back() = 0;
            }
            for(int i = 1; i < int(arg.partitions); i++)
            {
                check(hipSetDevice(m_devices[i]), "hipSetDevice");
                m_handleOwners.push_back(std::make_unique<hipblaslt_local_handle>(arg));
                handles.push_back(static_cast<hipblasLtHandle_t&>(*m_handleOwners.back()));
                hipStream_t stream = nullptr;
                check(hipStreamCreate(&stream), "hipStreamCreate");
                m_streams.push_back(stream);
                if(anyShared && m_devices[i] != previous) // reach the caller's buffers
                {
                    hipError_t peer = hipDeviceEnablePeerAccess(previous, 0);
                    if(peer != hipSuccess && peer != hipErrorPeerAccessAlreadyEnabled)
                        throw std::runtime_error("no peer access from device "
                                                 + std::to_string(m_devices[i]) + " to device "
                                                 + std::to_string(previous));
                    static_cast<void>(hipGetLastError());
                }
            }
            check(hipSetDevice(previous), "hipSetDevice");
            m_gemm = std::make_unique<hipblaslt_experimental::PartitionedGemm>(handles,
                                                                               transA,
                                                                               transB,
                                                                               arg.a_type,
                                                                               arg.b_type,
                                                                               arg.c_type,
                                                                               arg.d_type,
                                                                               arg.compute_type);
        }
        catch(...)
        {
            release(); // a throwing constructor does not run the destructor
            throw;
        }
    }

    ~PartitionedRun()
    {
        release();
    }

    void release()
    {
        int previous = 0;
        static_cast<void>(hipGetDevice(&previous));
        for(size_t i = 1; i < m_streams.size(); i++)
        {
            static_cast<void>(hipSetDevice(m_devices[i]));
            static_cast<void>(hipStreamSynchronize(m_streams[i]));
            static_cast<void>(hipStreamDestroy(m_streams[i]));
            if(i - 1 < m_workspaces.size())
                static_cast<void>(hipFree(m_workspaces[i - 1]));
            for(auto& replica : m_replica)
                if(i - 1 < replica.size())
                    static_cast<void>(hipFree(replica[i - 1]));
            for(auto& replica : m_extraReplica)
                if(i - 1 < replica.size())
                    static_cast<void>(hipFree(replica[i - 1]));
        }
        static_cast<void>(hipSetDevice(previous));
        for(uint64_t* word : m_counters)
            static_cast<void>(hipHostFree(word));
        m_counters.clear();
        m_streams.resize(std::min<size_t>(m_streams.size(), 1));
        m_workspaces.clear();
        for(auto& replica : m_replica)
            replica.clear();
        for(auto& replica : m_extraReplica)
            replica.clear();
    }
    PartitionedRun(const PartitionedRun&)            = delete;
    PartitionedRun& operator=(const PartitionedRun&) = delete;

    // The full problem; A, B, C and D are the device 0 buffers (`*Bytes` is their size, which a
    // replica copies), and `extras` the epilogue tensors of `epilogue`.
    hipblasStatus_t setProblem(int64_t                            m,
                               int64_t                            n,
                               int64_t                            k,
                               int64_t                            batch,
                               int64_t                            lda,
                               int64_t                            ldb,
                               int64_t                            ldc,
                               int64_t                            ldd,
                               int64_t                            strideA,
                               int64_t                            strideB,
                               int64_t                            strideC,
                               int64_t                            strideD,
                               const void*                        a,
                               const void*                        b,
                               const void*                        c,
                               void*                              d,
                               size_t                             aBytes,
                               size_t                             bBytes,
                               size_t                             cBytes,
                               size_t                             dBytes,
                               const void*                        alpha,
                               const void*                        beta,
                               const hipblaslt_ext::GemmEpilogue& epilogue,
                               const PartitionedExtras&           extras)
    {
        const void*  src[4]   = {a, b, c, d};
        const size_t bytes[4] = {aBytes, bBytes, cBytes, dBytes};
        int          previous = 0;
        check(hipGetDevice(&previous), "hipGetDevice");
        for(int t = 0; t < 4; t++)
        {
            m_src[t]   = src[t];
            m_bytes[t] = bytes[t];
            if(!m_replicated[t] || !m_replica[t].empty())
                continue;
            for(size_t i = 1; i < m_streams.size(); i++)
            {
                check(hipSetDevice(m_devices[i]), "hipSetDevice");
                void* ptr = nullptr;
                check(hipMalloc(&ptr, std::max<size_t>(bytes[t], 1)), "hipMalloc");
                m_replica[t].push_back(ptr);
            }
        }
        m_extras = extras;
        for(int t = 0; t < PartitionedExtras::Count; t++)
        {
            if(extras.ptr[t] == nullptr || !extraReplicated(t) || !m_extraReplica[t].empty())
                continue;
            for(size_t i = 1; i < m_streams.size(); i++)
            {
                check(hipSetDevice(m_devices[i]), "hipSetDevice");
                void* ptr = nullptr;
                check(hipMalloc(&ptr, std::max<size_t>(extras.bytes[t], 1)), "hipMalloc");
                m_extraReplica[t].push_back(ptr);
            }
        }
        check(hipSetDevice(previous), "hipSetDevice");

        // One pointer per partition: the device 0 buffer repeated for a shared tensor, the device 0
        // buffer then the replicas for a replicated one.
        auto pointers = [&](int t) {
            std::vector<const void*> v{src[t]};
            for(size_t i = 1; i < m_streams.size(); i++)
                v.push_back(m_replicated[t] ? m_replica[t][i - 1] : src[t]);
            return v;
        };
        const auto pa = pointers(0), pb = pointers(1), pc = pointers(2), pd = pointers(3);
        std::vector<hipblaslt_ext::GemmInputs> in(m_streams.size());
        for(size_t i = 0; i < in.size(); i++)
        {
            in[i].setA(pa[i]);
            in[i].setB(pb[i]);
            in[i].setC(pc[i]);
            in[i].setD(pd[i]);
            in[i].setAlpha(alpha);
            in[i].setBeta(beta);
            auto extra = [&](int t) { return i == 0 ? extras.ptr[t] : extraPointer(t, i); };
            in[i].setBias(extra(PartitionedExtras::Bias));
            in[i].setScaleA(extra(PartitionedExtras::ScaleA));
            in[i].setScaleB(extra(PartitionedExtras::ScaleB));
            in[i].setScaleC(extra(PartitionedExtras::ScaleC));
            in[i].setScaleD(extra(PartitionedExtras::ScaleD));
            if(extras.alphaScalar)
                in[i].setScaleAlphaScalar(extra(PartitionedExtras::AlphaVec));
            else
                in[i].setScaleAlphaVec(extra(PartitionedExtras::AlphaVec));
            in[i].setAux(extra(PartitionedExtras::Aux));
            in[i].setAmaxD(extra(PartitionedExtras::AmaxD));
        }
        m_m      = m;
        m_n      = n;
        m_batch   = batch;
        m_ldd     = ldd;
        m_strideD = strideD;
        return m_gemm->setProblem(m,
                                  n,
                                  k,
                                  batch,
                                  lda,
                                  ldb,
                                  ldc,
                                  ldd,
                                  strideA,
                                  strideB,
                                  strideC,
                                  strideD,
                                  m_dim,
                                  epilogue,
                                  in);
    }

    // Copies the replicated inputs from the device 0 buffers to the partition devices. The
    // epilogue tensors are all copied: aux is an input of the gradient epilogues.
    void syncReplicas()
    {
        check(hipStreamSynchronize(m_streams[0]), "hipStreamSynchronize");
        for(int t = 0; t < 3; t++)
            for(size_t i = 1; i < m_streams.size() && m_replicated[t]; i++)
                check(hipMemcpy(m_replica[t][i - 1], m_src[t], m_bytes[t], hipMemcpyDefault),
                      "hipMemcpy");
        for(int t = 0; t < PartitionedExtras::Count; t++)
            for(size_t i = 1; i < m_extraReplica[t].size() + 1; i++)
                check(hipMemcpy(m_extraReplica[t][i - 1],
                                m_extras.ptr[t],
                                m_extras.bytes[t],
                                hipMemcpyDefault),
                      "hipMemcpy");
    }

    // After a run: copies each partition's slice of a replicated D (and aux and bias gradient)
    // into the device 0 buffer, and the largest amaxD into the device 0 amaxD, where the copy-back
    // and the check read them. Not part of a timed run.
    void gatherOutputs()
    {
        check(hipStreamSynchronize(m_streams[0]), "hipStreamSynchronize");
        using X = PartitionedExtras;
        for(size_t i = 1; i < m_streams.size(); i++)
        {
            int64_t offset = 0, size = 0;
            if(m_gemm->getSlice(i, offset, size) != HIPBLAS_STATUS_SUCCESS)
                throw std::runtime_error("getSlice failed");
            if(m_replicated[3])
                gatherMatrix(
                    m_src[3], m_replica[3][i - 1], m_ldd, m_strideD, m_dElem, offset, size);
            if(m_extras.auxOut && extraReplicated(X::Aux))
                gatherMatrix(m_extras.ptr[X::Aux],
                             m_extraReplica[X::Aux][i - 1],
                             m_extras.lde,
                             m_extras.strideE,
                             m_extras.auxElem,
                             offset,
                             size);
            // A bias gradient runs along the split dimension (setProblem refuses the others).
            if(m_extras.biasOut && extraReplicated(X::Bias))
                check(hipMemcpy(static_cast<char*>(const_cast<void*>(m_extras.ptr[X::Bias]))
                                    + offset * m_extras.biasElem,
                                static_cast<char*>(m_extraReplica[X::Bias][i - 1])
                                    + offset * m_extras.biasElem,
                                size * m_extras.biasElem,
                                hipMemcpyDefault),
                      "hipMemcpy");
        }
        // Each partition wrote the amax of its own slice; NaN (an unwritten sentinel) wins.
        if(m_extras.ptr[X::AmaxD] != nullptr && m_streams.size() > 1)
        {
            const bool f64  = m_extras.amaxType == HIP_R_64F;
            auto       read = [&](const void* p) {
                double v = 0;
                float  f = 0;
                check(hipMemcpy(f64 ? static_cast<void*>(&v) : static_cast<void*>(&f),
                                p,
                                f64 ? sizeof(double) : sizeof(float),
                                hipMemcpyDefault),
                      "hipMemcpy");
                return f64 ? v : double(f);
            };
            double amax = read(m_extras.ptr[X::AmaxD]);
            for(void* replica : m_extraReplica[X::AmaxD])
            {
                const double v = read(replica);
                amax = std::isnan(amax) || std::isnan(v) ? std::nan("") : std::max(amax, v);
            }
            const float amaxF = float(amax);
            check(
                hipMemcpy(const_cast<void*>(m_extras.ptr[X::AmaxD]),
                          f64 ? static_cast<const void*>(&amax) : static_cast<const void*>(&amaxF),
                          f64 ? sizeof(double) : sizeof(float),
                          hipMemcpyDefault),
                "hipMemcpy");
        }
    }

    hipblasStatus_t algoGetHeuristic(int                                            requestCount,
                                     const hipblaslt_ext::GemmPreference&           pref,
                                     std::vector<hipblasLtMatmulHeuristicResult_t>& results)
    {
        return m_gemm->algoGetHeuristic(requestCount, pref, results);
    }

    // The workspace size that every partition needs for `algo`, or a failure status.
    hipblasStatus_t isAlgoSupported(hipblasLtMatmulAlgo_t& algo, size_t& workspaceBytes)
    {
        std::vector<size_t> sizes;
        auto                status = m_gemm->isAlgoSupported(algo, sizes);
        workspaceBytes             = sizes.empty() ? 0 : *std::max_element(sizes.begin(), sizes.end());
        return status;
    }

    // `workspace0` is partition 0's workspace (the caller's); the others are allocated here.
    hipblasStatus_t initialize(const hipblasLtMatmulAlgo_t& algo, void* workspace0, size_t bytes)
    {
        syncReplicas();
        std::vector<void*> workspaces{workspace0};
        if(m_workspaces.empty())
            for(size_t i = 1; i < m_streams.size(); i++)
            {
                int previous = 0;
                check(hipGetDevice(&previous), "hipGetDevice");
                check(hipSetDevice(m_devices[i]), "hipSetDevice");
                void* ptr = nullptr;
                check(hipMalloc(&ptr, std::max<size_t>(bytes, 1)), "hipMalloc");
                m_workspaces.push_back(ptr);
                check(hipSetDevice(previous), "hipSetDevice");
            }
        workspaces.insert(workspaces.end(), m_workspaces.begin(), m_workspaces.end());
        m_gemm->setMaxWorkspaceBytes(bytes);
        return m_gemm->initialize(algo, workspaces, true, m_streams);
    }

    // Ready, set, go: the other partitions wait for the work already queued on stream0 (a
    // sentinel fill of D, for example). Needed once after such work, not on every launch.
    void checkpoint()
    {
        const uint64_t gate = ++m_gate;
        check(hipStreamWriteValue64(m_streams[0], m_counters.back(), gate, 0),
              "hipStreamWriteValue64");
        for(size_t i = 1; i < m_streams.size(); i++)
            check(hipStreamWaitValue64(
                      m_streams[i], m_counters.back(), gate, hipStreamWaitValueGte),
                  "hipStreamWaitValue64");
    }

    // The instruction cache flush of --flush on the other partitions; the caller's stream gets
    // its own from the timing loop. So every partition starts its next slice after a flush.
    void flushOthers(int32_t grid)
    {
        int previous = 0;
        check(hipGetDevice(&previous), "hipGetDevice");
        for(size_t i = 1; i < m_streams.size(); i++)
        {
            check(hipSetDevice(m_devices[i]), "hipSetDevice");
            hipblaslt_bench::launch_flush_icache(grid, m_streams[i]);
        }
        check(hipSetDevice(previous), "hipSetDevice");
    }

    // One launch of every partition, joined on the GPU (PartitionedGemm::run does not join
    // them), the way the TensileLite client joins a split: after its slice every partition
    // writes the launch number into its own counter and waits for the other counters. So
    // stream0 sees the whole span, and the next launch starts when this one has finished
    // everywhere.
    hipblasStatus_t run()
    {
        auto status = m_gemm->run(m_streams);
        if(status != HIPBLAS_STATUS_SUCCESS || m_streams.size() < 2)
            return status;
        const uint64_t launch = ++m_launch;
        const size_t count = m_streams.size();
        for(size_t i = 0; i < count; i++)
        {
            check(hipStreamWriteValue64(m_streams[i], m_counters[i], launch, 0),
                  "hipStreamWriteValue64");
            for(size_t k = 1; k < count; k++)
                check(hipStreamWaitValue64(m_streams[i],
                                           m_counters[(i + k) % count],
                                           launch,
                                           hipStreamWaitValueGte),
                      "hipStreamWaitValue64");
        }
        return status;
    }

private:
    static void check(hipError_t e, const char* what)
    {
        if(e != hipSuccess)
            throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
    }

    // Whether epilogue tensor `t` has a copy per partition: amaxD always, the others when the
    // matrix they follow is replicated.
    bool extraReplicated(int t) const
    {
        const int follows = m_extras.follows(t);
        return follows < 0 || m_replicated[follows];
    }

    // Partition i's pointer to epilogue tensor `t` (i >= 1).
    const void* extraPointer(int t, size_t i) const
    {
        if(m_extras.ptr[t] == nullptr)
            return nullptr;
        return extraReplicated(t) ? m_extraReplica[t][i - 1] : m_extras.ptr[t];
    }

    // Copies slice [offset, offset + size) of a column-major m x n matrix (per batch) from a
    // partition's copy into the device 0 one. An M slice is `size` rows of every column, an N
    // slice is `size` whole columns, and a batch slice is `size` whole matrices.
    void gatherMatrix(const void* dst0,
                      const void* src,
                      int64_t     ld,
                      int64_t     stride,
                      size_t      elem,
                      int64_t     offset,
                      int64_t     size)
    {
        char*        dst   = static_cast<char*>(const_cast<void*>(dst0));
        const char*  from  = static_cast<const char*>(src);
        const size_t pitch = size_t(ld) * elem;
        if(m_dim == hipblaslt_experimental::SplitDim::Batch)
        {
            for(int64_t b = offset; b < offset + size; b++)
            {
                const size_t at = size_t(b) * size_t(stride) * elem;
                check(hipMemcpy2D(dst + at,
                                  pitch,
                                  from + at,
                                  pitch,
                                  size_t(m_m) * elem,
                                  size_t(m_n),
                                  hipMemcpyDefault),
                      "hipMemcpy2D");
            }
            return;
        }
        const bool   splitM     = m_dim == hipblaslt_experimental::SplitDim::M;
        const size_t elemOffset = splitM ? size_t(offset) : size_t(offset) * size_t(ld);
        const size_t width      = (splitM ? size_t(size) : size_t(m_m)) * elem;
        const size_t height     = splitM ? size_t(m_n) : size_t(size);
        for(int64_t b = 0; b < m_batch; b++)
        {
            const size_t at = (size_t(b) * size_t(stride) + elemOffset) * elem;
            check(hipMemcpy2D(dst + at, pitch, from + at, pitch, width, height, hipMemcpyDefault),
                  "hipMemcpy2D");
        }
    }

    hipblaslt_experimental::SplitDim                       m_dim;
    size_t                                                 m_dElem = 0;
    bool                                                   m_replicated[4] = {};
    std::vector<void*>                                     m_replica[4]; // partitions 1..N-1
    PartitionedExtras                                      m_extras;
    std::vector<void*> m_extraReplica[PartitionedExtras::Count]; // partitions 1..N-1
    const void*                                            m_src[4]   = {};
    size_t                                                 m_bytes[4] = {};
    int64_t m_m = 0, m_n = 0, m_batch = 1, m_ldd = 0, m_strideD = 0;
    std::vector<std::unique_ptr<hipblaslt_local_handle>>   m_handleOwners;
    std::vector<int>                                       m_devices; // device of each partition
    std::vector<hipStream_t>                               m_streams; // [0] is the caller's
    std::vector<void*>                                     m_workspaces; // partitions 1..N-1
    std::vector<uint64_t*>                                 m_counters; // per partition + gate, host memory
    uint64_t                                               m_launch = 0;
    uint64_t                                               m_gate   = 0;
    std::unique_ptr<hipblaslt_experimental::PartitionedGemm> m_gemm;
};

void testing_matmul_with_bias(const Arguments& arg,
                              hipDataType      TiA,
                              hipDataType      TiB,
                              hipDataType      To,
                              hipDataType      Tc,
                              hipDataType      TciA,
                              hipDataType      TciB,
                              hipDataType      Tbias,
                              hipDataType      Taux)
{
    validate_bias_gradient_batch_count(arg, arg.batch_count);
    hipblasOperation_t transA(char_to_hipblas_operation(arg.transA));
    hipblasOperation_t transB(char_to_hipblas_operation(arg.transB));

    // Only the FP4 x FP4 preswizzled kernels accept K along the stored columns.
    // Reject other orientations before allocation or MX input generation, also in Release builds.
    bool const preswizzledAnyLayout = TiA == HIP_R_4F_E2M1 && TiB == HIP_R_4F_E2M1;
    if(!preswizzledAnyLayout)
    {
        if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT
           && transA != HIPBLAS_OP_T)
            throw std::invalid_argument("scaleA=1001 requires transA=T");
        if(arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT
           && transB != HIPBLAS_OP_N)
            throw std::invalid_argument("scaleB=1001 requires transB=N");
    }

    // MX scales are sized below from the logical extent, but the generator is handed the
    // leading dimension as its stride and sizes its own buffer from that. A padded leading
    // dimension therefore produces more scales than were allocated, which the generator
    // memcpys over the end of the host buffer, and swizzles on a grid the device does not
    // read back the same way. Reject it here, alongside the orientation guards and before
    // the stream and events exist, so throwing does not leak them.
    for(int i = 0; i < std::max(1, arg.grouped_gemm); i++)
    {
        auto const aRow = transA == HIPBLAS_OP_N ? arg.M[i] : arg.K[i];
        auto const bRow = transB == HIPBLAS_OP_N ? arg.K[i] : arg.N[i];
        if(isBlockScaling(arg.scaleA) && arg.lda[i] != aRow)
            throw std::invalid_argument("MX scales require lda equal to the rows stored");
        if(isBlockScaling(arg.scaleB) && arg.ldb[i] != bRow)
            throw std::invalid_argument("MX scales require ldb equal to the rows stored");
    }

    double gpu_time_used, cpu_time_used, gpu_mem_gbytes;
    gpu_time_used = cpu_time_used = gpu_mem_gbytes = 0.0;
    bool                   HMM                     = arg.HMM;
    hipblaslt_local_handle handle{arg};
    // The stream must be declared before every device buffer, including placedWorkspace. Locals
    // are destroyed in reverse order, so the buffers go first and ~PlacedRegion's
    // hipDeviceSynchronize() drains this stream before it is destroyed. Before ROCm 7.1,
    // destroying a stream with pending work leaks its last command, which keeps a placed window
    // alive and breaks a later hipMemAddressFree at the same address.
    HipStreamOwner stream_owner;
    CHECK_HIP_ERROR(hipStreamCreate(stream_owner.put()));
    hipStream_t stream = stream_owner; // non-owning copy; some helpers take hipStream_t&

    using HipEventOwner
        = std::unique_ptr<std::remove_pointer_t<hipEvent_t>, decltype(&hipEventDestroy)>;
    hipEvent_t event_gpu_time_start, event_gpu_time_end;
    CHECK_HIP_ERROR(hipEventCreate(&event_gpu_time_start));
    HipEventOwner event_gpu_time_start_owner{event_gpu_time_start, &hipEventDestroy};
    CHECK_HIP_ERROR(hipEventCreate(&event_gpu_time_end));
    HipEventOwner event_gpu_time_end_owner{event_gpu_time_end, &hipEventDestroy};

    // --partitions N (validated in testing_matmul): the problem is run as slices on N devices.
    const bool                      partitioned = arg.partitions > 1;
    std::unique_ptr<PartitionedRun> partitionedRun;
    if(partitioned)
        partitionedRun = std::make_unique<PartitionedRun>(arg, handle, stream, transA, transB);
    // Whether the C++ extension objects (Gemm, or PartitionedGemm) launch the problem.
    const bool useExtPath = arg.use_ext || partitioned;

    // If input type is complex then alpha is set to complex datatype else compute type 
    hipDataType Talpha = (TiA == HIP_C_32F || TiA == HIP_C_64F) ?  TiA : Tc;

    bool    do_grouped_gemm = arg.grouped_gemm > 0;
    int32_t gemm_count      = std::max(1, arg.grouped_gemm);
    // (batch_mode value : 0 for Strided Batched Gemm, 1 for General Batched Gemm)
    hipblasLtBatchMode_t batchMode = static_cast<hipblasLtBatchMode_t>(arg.batch_mode);
    
    const bool useDeviceAlpha = arg.scaleAlpha_vector || arg.device_scalar_alpha;
    if(arg.device_scalar_alpha && arg.scaleAlpha_vector)
    {
        hipblaslt_cout << "device_scalar_alpha and scaleAlpha_vector are mutually exclusive."
                       << std::endl;
        return;
    }

    int64_t rotating  = arg.rotating * 1024 * 1024;

    std::vector<int64_t> M(gemm_count), N(gemm_count), K(gemm_count), lda(gemm_count),
        ldb(gemm_count), ldc(gemm_count), ldd(gemm_count), lde(gemm_count);
    std::vector<computeTypeInterface> h_alpha(gemm_count, computeTypeInterface{}),
        h_beta(gemm_count, computeTypeInterface{});
    std::vector<int64_t> A_row(gemm_count), A_col(gemm_count), B_row(gemm_count), B_col(gemm_count);
    std::vector<int64_t> stride_a(gemm_count), stride_da(gemm_count), stride_b(gemm_count),
        stride_db(gemm_count), stride_c(gemm_count), stride_d(gemm_count), stride_e(gemm_count);
    std::vector<bool>   do_batched(gemm_count), epilogue_on(gemm_count, false), inArena(gemm_count);
    std::vector<int>    num_batches(gemm_count);
    std::vector<size_t> size_A(gemm_count), size_dA(gemm_count), size_B(gemm_count),
        size_dB(gemm_count), size_C(gemm_count), size_D(gemm_count), size_D_copy(gemm_count),
        size_E(gemm_count), size_bias(gemm_count), size_scaleAlphaVec(gemm_count),
        size_scaleAVec(gemm_count), size_scaleBVec(gemm_count);

    std::vector<hipblasLtMatrixLayout_t> matA(gemm_count), matB(gemm_count), matC(gemm_count),
        matD(gemm_count);
    std::vector<std::vector<hipblasLtMatmulDesc_t>> matmul;
    using MatrixLayoutOwner = std::unique_ptr<std::remove_pointer_t<hipblasLtMatrixLayout_t>,
                                              decltype(&hipblasLtMatrixLayoutDestroy)>;
    using MatmulDescOwner = std::unique_ptr<std::remove_pointer_t<hipblasLtMatmulDesc_t>,
                                           decltype(&hipblasLtMatmulDescDestroy)>;
    std::vector<MatrixLayoutOwner> matrix_layout_owners;
    std::vector<MatmulDescOwner>   matmul_desc_owners;
    std::vector<hipblasLtEpilogue_t> epilogue(gemm_count, HIPBLASLT_EPILOGUE_DEFAULT);
    std::vector<float>               act0(gemm_count), act1(gemm_count);

    // Declared before the buffers that point into it, so it is freed after them.
    PlacedArena                   arena;
    std::vector<HipDeviceBuffer>  dA, dB, dC, dD, dE, dBias;
    std::vector<HipDeviceBuffer>* dDp;
    std::vector<HipDeviceBuffer>  dScaleAlphaVec, dScaleA, dScaleB, dScaleC, dScaleD, dScaleE,
        dAmaxD;

    std::vector<HipHostBuffer> hE, hE_gold, hBias, hBias_gold;
    std::vector<HipHostBuffer> hA, hB, hC, hD_gold, hD_1;
    // Strided batches: hC only seeds hD_gold unless c_equal_d restores C from it, so it is
    // released before hD_1, the device result, is allocated. This lowers the host peak.
    auto hD_1_follows_hC = [&](int i) {
        return batchMode == HIPBLASLT_BATCH_MODE_STRIDED && size_D_copy[i] && !arg.c_equal_d;
    };
    // Whether the strided CPU reference runs an epilogue. The memory estimate needs it before
    // epilogue_on is set; keep the two in step.
    const bool epilogue_reference = batchMode == HIPBLASLT_BATCH_MODE_STRIDED
                                    && (arg.bias_vector || arg.scaleAlpha_vector || arg.amaxD
                                        || arg.activation_type == hipblaslt_activation_type::relu
                                        || arg.activation_type == hipblaslt_activation_type::gelu
                                        || arg.activation_type == hipblaslt_activation_type::swish
                                        || arg.activation_type == hipblaslt_activation_type::clamp);
    // Contiguous host copies of the A, B and C regions, without padding, for fast_check, and the
    // expected probe sums, which depend only on the inputs and are shared by every solution.
    std::vector<std::unique_ptr<char[]>> fcA(gemm_count), fcB(gemm_count), fcC(gemm_count);
    std::vector<hipDataType>             fcTypeA(gemm_count), fcTypeB(gemm_count);
    std::vector<FastCheckExpected>       fcExpected(gemm_count);
    std::vector<HipHostBuffer> hScaleAlphaVec, hScaleA, hScaleB, hScaleC, hScaleD, hScaleE,
        hAmaxD_gold, hAmaxD, hD_gold_epl, hBias_gold_epl;

    // These two vectors store the float values of MX data. mxDataGenerator
    // can generate MX data and return the corresponding float values. The float
    // values can be directly used for CPU verification (cblas_gemm) instead
    // of converting the MX data to float again.
    std::vector<std::vector<float>> refA, refB;

    std::vector<void*> alpha_in(gemm_count);

    bool do_swizzle_a = arg.swizzle_a && isSwizzleSupported(TiA);
    bool do_swizzle_b = arg.swizzle_b && isSwizzleSupported(TiB);
    bool mx_use_rocroller = MXUseRocroller();

    // Need to split into two for loop to calculate the rotating buffer
    int64_t totalRotatingSizeNeeded = 0;
    for(int i = 0; i < gemm_count; i++)
    {
        M[i] = arg.M[i];
        N[i] = arg.N[i];
        K[i] = arg.K[i];
        set_alpha_type(h_alpha[i], arg, Tc, TiA);
        set_beta_type(h_beta[i], arg, Tc, TiA);
        lda[i] = arg.lda[i];
        ldb[i] = arg.ldb[i];
        ldc[i] = arg.ldc[i];
        ldd[i] = arg.ldd[i];
        lde[i] = arg.lde[i];

        A_row[i] = transA == HIPBLAS_OP_N ? M[i] : K[i];
        A_col[i] = transA == HIPBLAS_OP_N ? K[i] : M[i];
        B_row[i] = transB == HIPBLAS_OP_N ? K[i] : N[i];
        B_col[i] = transB == HIPBLAS_OP_N ? N[i] : K[i];

        do_batched[i]  = (arg.batch_count > 1);
        num_batches[i] = (do_batched[i] ? arg.batch_count : 1);

        if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
        {
            stride_a[i] = do_batched[i] ? arg.stride_a[i] : lda[i] * A_col[i];
            stride_b[i] = do_batched[i] ? arg.stride_b[i] : ldb[i] * B_col[i];
            stride_c[i] = do_batched[i] ? arg.stride_c[i] : ldc[i] * N[i];
            stride_d[i] = do_batched[i] ? arg.stride_d[i] : ldd[i] * N[i];
            stride_e[i] = do_batched[i] ? arg.stride_e[i] : lde[i] * N[i];
        }
        else
        {
            // Keeping the stride logic same as how it is handled in Grouped GEMM case
            stride_a[i] = lda[i] * A_col[i];
            stride_b[i] = ldb[i] * B_col[i];
            stride_c[i] = ldc[i] * N[i];
            stride_d[i] = ldd[i] * N[i];
            stride_e[i] = lde[i] * N[i];
        }

        if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
        {
            size_A[i] = hipblaslt_bench::rotating_tensor_elements(
                lda[i], A_col[i], num_batches[i], stride_a[i]);
        }
        else
        {
            size_A[i] = stride_a[i];
        }
        // for (!do_swizzle_a) case, we can use size_dA and stride_da instead of size_A and stride_a
        size_dA[i]   = size_A[i];
        stride_da[i] = stride_a[i];
        if(do_swizzle_a)
        {
            size_t MiM = 16;
            size_t  K_block = swizzledKPadUnitElements(TiA, arg);
            int64_t stride_swizzle
                = ((M[i] + MiM - 1) / MiM) * MiM * ((K[i] + K_block - 1) / K_block) * K_block;
            if(do_batched[i] && stride_a[i] != 0)
            {
                stride_da[i] = stride_swizzle;

                //TODO: support arbitrary stride_a for both hipblaslt-bench and hipblaslt-test when swizzled
                if(stride_a[i] != lda[i] * A_col[i] && stride_a[i] != stride_swizzle)
                    hipblaslt_cerr << "Warning: swizzle_a does not yet support arbitrary stride_a!"
                                   << std::endl;
            }
            size_dA[i] = (batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) ? stride_swizzle : (num_batches[i] * stride_swizzle);
            hipblasLtOrder_t const orderA = swizzleOrder(TiA, arg.order_a);
            if(isPlacedFp6Order(orderA))
                size_dA[i] = mx_tile128x4::placedFp6Bytes(
                    M[i], orderA == HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT);
        }

        if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
        {
            size_B[i] = hipblaslt_bench::rotating_tensor_elements(
                ldb[i], B_col[i], num_batches[i], stride_b[i]);
        }
        else
        {
            size_B[i] = stride_b[i];
        }
        // for (!do_swizzle_b) case, we can use size_dB and stride_db instead of size_B and stride_b
        size_dB[i]   = size_B[i];
        stride_db[i] = stride_b[i];
        if(do_swizzle_b)
        {
            size_t MiN = 16;
            size_t  K_block = swizzledKPadUnitElements(TiB, arg);
            int64_t stride_swizzle
                = ((N[i] + MiN - 1) / MiN) * MiN * ((K[i] + K_block - 1) / K_block) * K_block;
            if(do_batched[i] && stride_b[i] != 0)
            {
                stride_db[i] = stride_swizzle;

                //TODO: support arbitrary stride_b for both hipblaslt-bench and hipblaslt-test when swizzled
                if(stride_b[i] != ldb[i] * B_col[i] && stride_b[i] != stride_swizzle)
                    hipblaslt_cerr << "Warning: swizzle_b does not yet support arbitrary stride_b!"
                                   << std::endl;
            }
            size_dB[i] = (batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) ? stride_swizzle : (num_batches[i] * stride_swizzle);
            hipblasLtOrder_t const orderB = swizzleOrder(TiB, arg.order_b);
            if(isPlacedFp6Order(orderB))
                size_dB[i] = mx_tile128x4::placedFp6Bytes(
                    N[i], orderB == HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT);
        }
        if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
        {
            size_C[i] = hipblaslt_bench::rotating_tensor_elements(
                ldc[i], N[i], num_batches[i], stride_c[i]);
            size_D[i] = hipblaslt_bench::rotating_tensor_elements(
                ldd[i], N[i], num_batches[i], stride_d[i]);
            size_E[i] = arg.use_e ? hipblaslt_bench::rotating_tensor_elements(
                                        lde[i], N[i], num_batches[i], stride_e[i])
                                  : 0;
        }
        else
        {
            size_C[i] = ldc[i] * N[i];
            size_D[i] = ldd[i] * N[i];
            size_E[i] = lde[i] * N[i];
        }
        if(arg.c_equal_d)
        {
            ldd[i]      = arg.ldc[i];
            stride_d[i] = stride_c[i];
            size_D[i]   = size_C[i];
        }

        size_D_copy[i] = (arg.unit_check || arg.norm_check || arg.allclose_check) ? size_D[i] : 0;
        size_scaleAlphaVec[i] = arg.scaleAlpha_vector ? M[i] : (arg.device_scalar_alpha ? 1 : 0);

        if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
        {
            if(arg.scaleA == hipblaslt_scaling_format::Scalar)
                size_scaleAVec[i] = 1;
            else if(arg.scaleA == hipblaslt_scaling_format::Vector)
                size_scaleAVec[i] = M[i];
            else if(isW4A16Scaling(arg.scaleA))
            {
                // Byte count for scales of B's type and optional packed zero-points.
                size_scaleAVec[i] = w4a16::scaleBytes(
                    M[i], (K[i] + w4a16GroupSize(arg.scaleA) - 1) / w4a16GroupSize(arg.scaleA),
                    isW4A16ZeroPoint(arg.scaleA));
            }
            else if(isBlockScaling(arg.scaleA))
                size_scaleAVec[i] = blockScaleBufferSize(
                    A_row[i], A_col[i], arg.scaleA, transA == HIPBLAS_OP_T, mx_use_rocroller);
            else
                size_scaleAVec[i] = 0;
            if(arg.scaleB == hipblaslt_scaling_format::Scalar)
                size_scaleBVec[i] = 1;
            else if(arg.scaleB == hipblaslt_scaling_format::Vector)
                size_scaleBVec[i] = N[i];
            else if(isBlockScaling(arg.scaleB))
                size_scaleBVec[i] = blockScaleBufferSize(
                    B_row[i], B_col[i], arg.scaleB, transB == HIPBLAS_OP_N, mx_use_rocroller);
            else
                size_scaleBVec[i] = 0;
        }
        else
        {
            if(arg.scaleA == hipblaslt_scaling_format::Scalar)
                size_scaleAVec[i] = 1;
            else if(arg.scaleA == hipblaslt_scaling_format::none)
                size_scaleAVec[i] = 0;
            else
            {
                hipblaslt_cout << "Only Tensorwide scaling is supported for General Batched GEMM"
                               << std::endl;
                return;
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar)
                size_scaleBVec[i] = 1;
            else if(arg.scaleB == hipblaslt_scaling_format::none)
                size_scaleBVec[i] = 0;
            else
            {
                hipblaslt_cout << "Only Tensorwide scaling is supported for General Batched GEMM"
                               << std::endl;
                return;
            }
        }
        if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
        {
            if(arg.bias_vector)
            {
                size_bias[i] = hipblaslt_bench::rotating_bias_elements(
                    bias_vector_length(arg.bias_source, M[i], N[i]),
                    arg.bias_stride,
                    num_batches[i]);
            }
            else
            {
                size_bias[i] = 0;
            }
        }
        else
        {
            size_bias[i] = 0;
        }
        inArena[i]
            = batchMode == HIPBLASLT_BATCH_MODE_STRIDED
              && usesPlacedArena(arg, TiA, TiB, do_swizzle_a, do_swizzle_b, M[i], N[i], K[i]);
        hipblaslt_bench::RotatingTensors tensors;
        tensors.a               = size_dA[i] * realDataTypeSize(TiA);
        tensors.b               = size_dB[i] * realDataTypeSize(TiB);
        tensors.c               = size_C[i] * sizeof(To);
        tensors.d               = size_D[i] * realDataTypeSize(To);
        tensors.e               = size_E[i] * realDataTypeSize(To);
        tensors.bias            = size_bias[i] * realDataTypeSize(Tbias);
        tensors.scale_alpha_vec = size_scaleAlphaVec[i] * realDataTypeSize(Talpha);
        tensors.scale_a         = size_scaleAVec[i] * realDataTypeSize(Talpha);
        tensors.scale_b         = size_scaleBVec[i] * realDataTypeSize(Talpha);
        tensors.reads_c         = get_computeInterface(h_beta[i], Tc) != 0;
        // For General Batched GEMM, the Matrices aren't stored in a continuous buffer across batches.
        // Hence size_dA doesn't account for all batches.
        tensors.general_batched = batchMode != HIPBLASLT_BATCH_MODE_STRIDED;
        tensors.num_batches     = num_batches[i];
        totalRotatingSizeNeeded += hipblaslt_bench::rotating_block_bytes(tensors);
    }

    gpu_mem_gbytes = static_cast<double>(totalRotatingSizeNeeded) / (1024 * 1024 * 1024);

    // fast_check alone needs no padded host copies of A, B and D, and no host reference.
    const bool fast_check_only
        = arg.fast_check && !(arg.unit_check || arg.norm_check || arg.allclose_check);
    if(arg.fast_check)
    {
        std::string why = fast_check_unsupported_reason(
            arg, batchMode, do_swizzle_a || do_swizzle_b, TiA, TiB, To, Tc);
        for(int i = 0; i < gemm_count && why.empty(); i++)
        {
            if(isBlockScaling(arg.scaleA) && (lda[i] != A_row[i] || ldb[i] != B_row[i]))
                why = "fast_check with MX scales requires lda and ldb equal to the rows stored";
            else if(lda[i] < A_row[i] || ldb[i] < B_row[i] || ldc[i] < M[i] || ldd[i] < M[i])
                why = "fast_check requires each leading dimension to be at least the number of "
                      "rows stored";
            else if(num_batches[i] > 1
                    && (stride_a[i] < lda[i] * A_col[i] || stride_b[i] < ldb[i] * B_col[i]
                        || stride_c[i] < ldc[i] * N[i] || stride_d[i] < ldd[i] * N[i]))
                why = "fast_check requires batch strides that do not overlap";
        }
        if(!why.empty())
        {
#ifdef GOOGLE_TEST
            FAIL() << why;
#else
            hipblaslt_cerr << why << std::endl;
            return;
#endif
        }
    }

    if(arg.placement[0])
    {
        static const char* operands[]
            = {"a", "b", "c", "d", "bias", "scale_alpha_vec", "scale_a", "scale_b", "workspace"};
        std::string why;
        if(!arg.fast_check)
            why = "placement requires fast_check";
        else if(std::none_of(std::begin(operands), std::end(operands), [&](const char* o) {
                    return !strcmp(o, arg.placement);
                }))
            why = std::string("unknown placement operand '") + arg.placement + "'";
        else if(HMM)
            why = "placement does not support HMM";
        else if(arg.c_equal_d && !strcmp(arg.placement, "d"))
            why = "with c_equal_d, D is C: place c instead of d";
        else if(!strcmp(arg.placement, "bias") && !arg.bias_vector)
            why = "placing the bias requires bias_vector";
        else if(!strcmp(arg.placement, "scale_alpha_vec") && !arg.scaleAlpha_vector)
            why = "placing the scaleAlpha vector requires scaleAlpha_vector";
        else if((!strcmp(arg.placement, "scale_a") && !isBlockScaling(arg.scaleA))
                || (!strcmp(arg.placement, "scale_b") && !isBlockScaling(arg.scaleB)))
            why = "placing scale_a or scale_b requires MX block scales";
        if(!why.empty())
        {
#ifdef GOOGLE_TEST
            FAIL() << why;
#else
            hipblaslt_cerr << why << std::endl;
            return;
#endif
        }
    }

    if(arg.fast_check_repeat != 1 || arg.fast_check_inject != -1)
    {
        std::string why;
        if(!arg.fast_check)
            why = "fast_check_repeat and fast_check_inject require fast_check";
        else if(arg.fast_check_repeat < 1)
            why = "fast_check_repeat must be at least 1";
        else if(arg.fast_check_inject < -1)
            why = "fast_check_inject must be -1 (no injection) or an iteration number";
        else if(arg.fast_check_inject >= arg.fast_check_repeat)
            why = "fast_check_inject must name an iteration below fast_check_repeat";
        if(!why.empty())
        {
#ifdef GOOGLE_TEST
            FAIL() << why;
#else
            hipblaslt_cerr << why << std::endl;
            return;
#endif
        }
    }

    if(arg.uniform_check_inject && arg.uniform_check == hipblaslt_uniform_check::none)
    {
#ifdef GOOGLE_TEST
        FAIL() << "uniform_check_inject requires uniform_check";
#else
        hipblaslt_cerr << "uniform_check_inject requires uniform_check" << std::endl;
        return;
#endif
    }

    // The self-test counts the allclose failures that check() reports per solution: unit_check
    // and norm_check would fail the case outright on the NaN in the skipped solution's D. The
    // skipped solution follows one that wrote D.
    if(arg.skip_launch_solution != -1)
    {
        std::string why;
        if(arg.skip_launch_solution < 1)
            why = "skip_launch_solution must be -1 (none) or a position after the first solution";
        else if(!arg.allclose_check || arg.unit_check || arg.norm_check || arg.fast_check
                || arg.c_equal_d)
            why = "skip_launch_solution requires allclose_check, without unit_check, norm_check, "
                  "fast_check or c_equal_d";
        else if(arg.use_ext || arg.grouped_gemm || batchMode != HIPBLASLT_BATCH_MODE_STRIDED)
            why = "skip_launch_solution supports only the C API with strided batches";
        if(!why.empty())
        {
#ifdef GOOGLE_TEST
            FAIL() << why;
#else
            hipblaslt_cerr << why << std::endl;
            return;
#endif
        }
    }

    // uniform_check: ucRows and ucCols say whether the row or column direction runs. A requested
    // direction that cannot run says why on stderr and its solutions report skip; a reason found
    // here also leaves its inputs as generated.
    const bool  ucRowOn = arg.uniform_check == hipblaslt_uniform_check::row;
    const bool  ucColOn = arg.uniform_check == hipblaslt_uniform_check::column;
    bool        ucRows = ucRowOn, ucCols = ucColOn;
    std::string ucSkip;
    auto        skipUniformCheck = [&](bool& on, const char* direction, const std::string& why) {
        on     = false;
        ucSkip = why;
        hipblaslt_cerr << "uniform_check " << direction << " not done: " << why << std::endl;
    };
    auto subByte = [](hipDataType t) {
        const int v = static_cast<int>(t);
        return v == HIP_R_4F_E2M1 || v == HIP_R_6F_E2M3 || v == HIP_R_6F_E3M2 || t == HIP_R_4I
               || t == HIP_R_4U;
    };
    const char* cEqualD = arg.c_equal_d && (arg.beta != 0 || arg.betai != 0)
                              ? "c_equal_d with a nonzero beta: each launch reads the D the "
                                "previous launch wrote"
                              : nullptr;
    if(ucRows)
    {
        if(std::all_of(M.begin(), M.end(), [](int64_t m) { return m <= 1; }))
            skipUniformCheck(ucRows, "row", "M is 1: D has a single row, so no row is compared");
        else if(arg.partitions > 1)
            skipUniformCheck(ucRows,
                             "row",
                             "--partitions: each partition runs its own GEMM on its slice of D");
        else if(cEqualD)
            skipUniformCheck(ucRows, "row", cEqualD);
        else if(isW4A16Scaling(arg.scaleA))
            skipUniformCheck(ucRows, "row", "w4a16 group scales");
        else if(isBlockScaling(arg.scaleA))
        {
            if(transA != HIPBLAS_OP_T)
                skipUniformCheck(ucRows, "row", "MX A requires transA=T");
            else if(mx_use_rocroller
                    || arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT)
                skipUniformCheck(ucRows, "row", "MX A with padded or preswizzled scales");
            for(int i = 0; i < gemm_count && ucRows; i++)
                if(lda[i] != A_row[i] || K[i] % 128 != 0)
                    skipUniformCheck(
                        ucRows, "row", "MX A requires lda equal to K and K a multiple of 128");
        }
        else if(subByte(TiA))
            skipUniformCheck(ucRows, "row", "sub-byte A without MX scales");
    }
    if(ucCols)
    {
        if(std::all_of(N.begin(), N.end(), [](int64_t n) { return n <= 1; }))
            skipUniformCheck(
                ucCols, "column", "N is 1: D has a single column, so no column is compared");
        else if(arg.partitions > 1)
            skipUniformCheck(ucCols,
                             "column",
                             "--partitions: each partition runs its own GEMM on its slice of D");
        else if(cEqualD)
            skipUniformCheck(ucCols, "column", cEqualD);
        else if(isBlockScaling(arg.scaleB))
            skipUniformCheck(ucCols, "column", "block-scaled B");
        else if(subByte(TiB))
            skipUniformCheck(ucCols, "column", "sub-byte B without block scales");
    }
    if(ucRows || ucCols)
    {
        // Every summation order gives the same D for these inputs.
        const auto init    = arg.initialization;
        auto       integer = [](hipDataType t) {
            return t == HIP_R_8I || t == HIP_R_8U || t == HIP_R_32I || t == HIP_R_4I
                   || t == HIP_R_4U;
        };
        if(init == hipblaslt_initialization::rand_int
           || init == hipblaslt_initialization::integer_exact
           || init == hipblaslt_initialization::zero || init == hipblaslt_initialization::special
           || init == hipblaslt_initialization::fp16_accumulator_probe
           || init == hipblaslt_initialization::inf || init == hipblaslt_initialization::neg_inf
           || init == hipblaslt_initialization::nan || init == hipblaslt_initialization::neg_zero)
            hipblaslt_cerr << "warning: --uniform_check with initialization "
                           << hipblaslt_initialization2string(init)
                           << ": these inputs sum exactly in any order, so a pass shows little; "
                              "use hpl, trig_float or norm_dist"
                           << std::endl;
        else if(integer(TiA) || integer(TiB))
            hipblaslt_cerr << "warning: --uniform_check with integer input types: they sum "
                              "exactly in any order, so a pass shows little"
                           << std::endl;
    }

    IntegerExactPattern      iePattern = IntegerExactPattern::standard;
    IntegerExactPatternScope iePatternScope;
    if(arg.integer_exact_pattern[0])
    {
        std::string why;
        if(arg.initialization != hipblaslt_initialization::integer_exact)
            why = "integer_exact_pattern requires initialization: integer_exact";
        else if(!parse_integer_exact_pattern(arg.integer_exact_pattern, iePattern))
            why = std::string("unknown integer_exact_pattern '") + arg.integer_exact_pattern
                  + "'; use ternary or sparse_k";
        if(!why.empty())
        {
#ifdef GOOGLE_TEST
            FAIL() << why;
#else
            hipblaslt_cerr << why << std::endl;
            return;
#endif
        }
    }

    if(arg.requires_streamk)
    {
        std::string why = streamk_unavailable_reason();
        if(!why.empty())
        {
#ifdef GOOGLE_TEST
            GTEST_SKIP() << why;
#else
            hipblaslt_cerr << why << std::endl;
            return;
#endif
        }
    }

    // Calculating block count
    auto plan = hipblaslt_bench::compute_rotating_buffer_plan(
        arg.adaptive, arg.max_iters, arg.cold_iters, arg.iters, rotating, totalRotatingSizeNeeded);
    int32_t block_count = plan.block_count;
    if(rotating > 0)
    {
        hipblaslt_cout << "Rotating buffer " << rotating / (1024 * 1024) << " MiB. "
                       << "Needed Size: " << totalRotatingSizeNeeded / (1024 * 1024) << " MiB. "
                       << "Needed block count: " << block_count;
        if(plan.capped)
            hipblaslt_cout << " (Capped to max iters: " << plan.iter_cap << ")";
        hipblaslt_cout << std::endl;
    }

    // A case that needs more memory than the runner has skips with the amounts, rather than
    // failing an allocation or getting the process killed when the host runs out. hipblaslt-test
    // checks every case; hipblaslt-bench checks fast_check cases. The estimate follows the
    // allocations below: the device buffers block_count times for the rotating buffers, a
    // workspace of at most user_allocated_workspace, the host buffers, and the larger of the
    // swizzle's scratch arrays and the float or double copies the CPU reference makes.
#ifdef GOOGLE_TEST
    const bool                         memory_preflight = true;
    std::optional<MemoryEstimateCheck> memoryEstimateCheck;
#else
    const bool memory_preflight = arg.fast_check;
#endif
    if(memory_preflight)
    {
        const size_t sizeTo = realDataTypeSize(To), sizeAlpha = realDataTypeSize(Talpha);
        // The pointer-array path allocates every operand once per batch.
        const size_t copies
            = batchMode == HIPBLASLT_BATCH_MODE_STRIDED ? 1 : size_t(std::max(arg.batch_count, 1));
        const bool host_reference = arg.unit_check || arg.norm_check || arg.allclose_check;
        // cblas_gemm computes in double for int32 and in at least float for every other type.
        const size_t sizeRef
            = Tc == HIP_R_32I ? sizeof(double) : std::max(sizeof(float), realDataTypeSize(Tc));
        size_t hostBytes = 0, deviceBytes = 0, transientBytes = 0;
        for(int i = 0; i < gemm_count; i++)
        {
            // An arena problem's A, B and scales are in the arena, counted once below.
            const size_t operandBytes
                = size_A[i] * realDataTypeSize(TiA) + size_B[i] * realDataTypeSize(TiB)
                  + (size_scaleAVec[i] + size_scaleBVec[i]) * num_batches[i] * sizeAlpha;
            deviceBytes
                += ((inArena[i] ? 0 : operandBytes) + (arg.c_equal_d ? 0 : size_C[i]) * sizeTo
                    + size_D[i] * sizeTo + size_E[i] * realDataTypeSize(Taux)
                    + size_bias[i] * realDataTypeSize(Tbias) + size_scaleAlphaVec[i] * sizeAlpha)
                   * size_t(block_count) * copies;
            const bool mxA = isBlockScaling(arg.scaleA), mxB = isBlockScaling(arg.scaleB);
            if(arg.fast_check)
            {
                // MX keeps both a float reference and a float copy for fast_check.
                // Other inputs keep only the compact copy in their original type.
                hostBytes += size_t(A_row[i] * A_col[i] * num_batches[i])
                                 * (mxA ? 2 * sizeof(float) : realDataTypeSize(TiA))
                             + size_t(B_row[i] * B_col[i] * num_batches[i])
                                   * (mxB ? 2 * sizeof(float) : realDataTypeSize(TiB))
                             + size_t(M[i] * N[i] * num_batches[i]) * sizeTo;
            }
            else if(mxA || mxB)
            {
                // The float values of the MX operands, which the CPU reference reads.
                hostBytes += (mxA ? size_A[i] : 0) * sizeof(float)
                             + (mxB ? size_B[i] : 0) * sizeof(float);
            }
            // W4A16 keeps a float copy of A, dequantized, for the CPU reference.
            if(isW4A16Scaling(arg.scaleA))
                hostBytes += size_t(lda[i]) * size_t(M[i]) * sizeof(float);
            // The host buffers, each as large as the pool pins it (host_pool_capacity).
            size_t pinned = 0;
            auto   pin    = [&](size_t bytes, size_t count = 1) {
                pinned += host_pool_capacity(bytes) * count;
            };
            if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
            {
                // MX generation also retains its packed host operands, even in fast_check_only
                // mode.
                if(!fast_check_only || mxA)
                    pin(size_A[i] * realDataTypeSize(TiA));
                if(!fast_check_only || mxB)
                    pin(size_B[i] * realDataTypeSize(TiB));
                const size_t bytesC = size_C[i] * sizeTo, bytesD = size_D_copy[i] * sizeTo;
                // hD_1 reuses hC's memory when the pool would hand it out for that size.
                const bool hD_1_reuses_hC = hD_1_follows_hC(i)
                                            && host_pool_capacity(bytesC) >= bytesD
                                            && host_pool_capacity(bytesC) < 2 * bytesD;
                if(!fast_check_only || arg.c_equal_d)
                    pin(bytesC);
                pin(bytesD, hD_1_reuses_hC ? 1 : 2);
                if(epilogue_reference)
                    pin(size_D_copy[i] * sizeAlpha, 2);
                pin(size_bias[i] * realDataTypeSize(Tbias), 2);
                pin(size_E[i] * realDataTypeSize(Taux), arg.use_e && !arg.gradient ? 2 : 1);
                pin(size_scaleAlphaVec[i] * sizeAlpha);
            }
            else
            {
                // Each pointer-array batch has its own A, B, C, two copies of D and two of the
                // bias; the scale vectors below are allocated once.
                pin(size_A[i] * realDataTypeSize(TiA));
                pin(size_B[i] * realDataTypeSize(TiB));
                pin(size_C[i] * sizeTo);
                pin(size_D_copy[i] * sizeTo, 2);
                pin(size_bias[i] * realDataTypeSize(Tbias), 2);
                pinned *= copies;
            }
            pin(size_scaleAVec[i] * num_batches[i] * sizeAlpha);
            pin(size_scaleBVec[i] * num_batches[i] * sizeAlpha);
            // The temporary host copies a swizzled A or B is built in before it is uploaded.
            if(do_swizzle_a)
                pin(size_dA[i] * realDataTypeSize(TiA));
            if(do_swizzle_b)
                pin(size_dB[i] * realDataTypeSize(TiB));
            hostBytes += pinned;
            // Memory held only for a while, freed before the next use: the swizzle builds the
            // layout in up to three arrays the size of the swizzled operand, and the CPU
            // reference copies one batch of A and B, and of D when cblas_gemm computes in
            // another type than the D it is given (To, or Tc with an epilogue).
            if(do_swizzle_a)
                transientBytes = std::max(transientBytes, 3 * size_dA[i] * realDataTypeSize(TiA));
            if(do_swizzle_b)
                transientBytes = std::max(transientBytes, 3 * size_dB[i] * realDataTypeSize(TiB));
            const bool promoted = Tc == HIP_R_32I || Tc == HIP_R_16F;
            if(host_reference)
                transientBytes = std::max(
                    transientBytes,
                    (size_t(A_col[i]) * size_t(lda[i]) + size_t(B_col[i]) * size_t(ldb[i])
                     + (To != Tc || promoted ? size_t(N[i]) * size_t(ldd[i]) : 0))
                        * sizeRef);
        }
        // scaleC, scaleD and scaleE are one value each, and amaxD two on the host (result and
        // reference); the device count reuses the host's, which is at least as large.
        const size_t sideScalars
            = size_t(arg.scaleC) + size_t(arg.scaleD) + size_t(arg.scaleE) + 2 * size_t(arg.amaxD);
        deviceBytes += size_t(arg.user_allocated_workspace) * size_t(block_count)
                       + size_t(gemm_count) * sideScalars * sizeAlpha;
        if(std::find(inArena.begin(), inArena.end(), true) != inArena.end())
            deviceBytes += PlacedArena::kBytes;
        hostBytes += size_t(gemm_count) * sideScalars * sizeAlpha + transientBytes;
        std::string why = fast_check_memory_shortfall(deviceBytes, hostBytes);
        if(!why.empty())
            SKIP_FOR_MEMORY(why);
#ifdef GOOGLE_TEST
        if(arg.threads <= 1)
            memoryEstimateCheck.emplace(hostBytes);
#endif
    }

    // Calculating block count end
    if(std::find(inArena.begin(), inArena.end(), true) != inArena.end())
    {
        // near_die_arena_gtest.cpp times these kernels on trig_float data; other data, and
        // the default hpl in particular, gives times that cannot be compared with it.
        CHECK_ARENA(arg.initialization == hipblaslt_initialization::trig_float,
                    std::string("a placed MXFP6 problem in the near-die arena needs "
                                "--initialization trig_float; got ")
                        + hipblaslt_initialization2string(arg.initialization));
        for(const char* operand : {"a", "b", "scale_a", "scale_b"})
            CHECK_ARENA(strcmp(arg.placement, operand) != 0,
                        std::string("--placement ") + operand
                            + " cannot be combined with the near-die arena");
        // A rotation block after the first would start at an offset that is not a slot.
        CHECK_ARENA(block_count == 1,
                    "the near-die arena holds one rotation block of each operand; got "
                        + std::to_string(block_count));
#ifdef GOOGLE_TEST
        if(!arena.open())
            SKIP_FOR_MEMORY(arena.why);
#else
        CHECK_ARENA(arena.open(), arena.why);
#endif
    }
    matmul.resize(block_count, std::vector<hipblasLtMatmulDesc_t>(gemm_count));

    for(int i = 0; i < gemm_count; i++)
    {
        CHECK_HIPBLASLT_ERROR(
            hipblasLtMatrixLayoutCreate(&(matA[i]), arg.a_type, A_row[i], A_col[i], lda[i]));
        matrix_layout_owners.push_back({matA[i], &hipblasLtMatrixLayoutDestroy});
        CHECK_HIPBLASLT_ERROR(
            hipblasLtMatrixLayoutCreate(&(matB[i]), arg.b_type, B_row[i], B_col[i], ldb[i]));
        matrix_layout_owners.push_back({matB[i], &hipblasLtMatrixLayoutDestroy});
        CHECK_HIPBLASLT_ERROR(
            hipblasLtMatrixLayoutCreate(&(matC[i]), arg.c_type, M[i], N[i], ldc[i]));
        matrix_layout_owners.push_back({matC[i], &hipblasLtMatrixLayoutDestroy});
        CHECK_HIPBLASLT_ERROR(
            hipblasLtMatrixLayoutCreate(&(matD[i]), arg.d_type, M[i], N[i], ldd[i]));
        matrix_layout_owners.push_back({matD[i], &hipblasLtMatrixLayoutDestroy});

        if(do_swizzle_a)
        {
            hipblasLtOrder_t orderA = swizzleOrder(TiA, arg.order_a);
            CHECK_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                matA[i], HIPBLASLT_MATRIX_LAYOUT_ORDER, &orderA, sizeof(orderA)));
        }

        if(do_swizzle_b)
        {
            hipblasLtOrder_t orderB = swizzleOrder(TiB, arg.order_b);
            CHECK_HIPBLASLT_ERROR(hipblasLtMatrixLayoutSetAttribute(
                matB[i], HIPBLASLT_MATRIX_LAYOUT_ORDER, &orderB, sizeof(orderB)));
        }

        if(do_batched[i] || batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
        {
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(
                    matA[i], HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &(num_batches[i]), sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(
                    matB[i], HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &(num_batches[i]), sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(
                    matC[i], HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &(num_batches[i]), sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(
                    matD[i], HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &(num_batches[i]), sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(matA[i],
                                                  HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                  &(stride_da[i]),
                                                  sizeof(int64_t)),
                HIPBLAS_STATUS_SUCCESS);

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(matB[i],
                                                  HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                  &(stride_db[i]),
                                                  sizeof(int64_t)),
                HIPBLAS_STATUS_SUCCESS);

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(matC[i],
                                                  HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                  &(stride_c[i]),
                                                  sizeof(int64_t)),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(matD[i],
                                                  HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                  &(stride_d[i]),
                                                  sizeof(int64_t)),
                HIPBLAS_STATUS_SUCCESS);
        }

        if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
        {
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(
                    matA[i], HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &batchMode, sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(
                    matB[i], HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &batchMode, sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(
                    matC[i], HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &batchMode, sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);
            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatrixLayoutSetAttribute(
                    matD[i], HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &batchMode, sizeof(int)),
                HIPBLAS_STATUS_SUCCESS);
        }

        CHECK_HIPBLASLT_ERROR(
            hipblasLtMatmulDescCreate(&(matmul[0][i]), arg.compute_type, arg.scale_type));
        matmul_desc_owners.push_back({matmul[0][i], &hipblasLtMatmulDescDestroy});

        EXPECT_HIPBLAS_STATUS(
            hipblasLtMatmulDescSetAttribute(
                matmul[0][i], HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT, &TciA, sizeof(void*)),
            HIPBLAS_STATUS_SUCCESS);

        EXPECT_HIPBLAS_STATUS(
            hipblasLtMatmulDescSetAttribute(
                matmul[0][i], HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT, &TciB, sizeof(void*)),
            HIPBLAS_STATUS_SUCCESS);
        CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
            matmul[0][i], HIPBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(int32_t)));
        CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
            matmul[0][i], HIPBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(int32_t)));

        // Forward CLI knobs from hipblaslt-bench into the matmul descriptor.
        {
            int32_t sm = hipblaslt_bench_options::sm_count_target();
            if(sm != 0)
            {
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    matmul[0][i],
                    HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
                    &sm,
                    sizeof(sm)));
            }
            int32_t dyn = hipblaslt_bench_options::streamk_tile_scheduling_mode();
            if(dyn >= 0)
            {
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    matmul[0][i],
                    HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                    &dyn,
                    sizeof(dyn)));
            }
        }

        if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
        {
            if(arg.bias_vector)
            {
                epilogue_on[i] = true;
                switch(arg.activation_type)
                {
                case hipblaslt_activation_type::relu:
                    epilogue[i] = HIPBLASLT_EPILOGUE_RELU_BIAS;
                    break;
                case hipblaslt_activation_type::gelu:
                    epilogue[i] = HIPBLASLT_EPILOGUE_GELU_BIAS;
                    break;
                case hipblaslt_activation_type::swish:
                    epilogue[i] = HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT;
                    break;
                case hipblaslt_activation_type::clamp:
                    epilogue[i] = HIPBLASLT_EPILOGUE_CLAMP_BIAS_EXT;
                    break;
                default:
                    epilogue[i] = HIPBLASLT_EPILOGUE_BIAS;
                    break;
                }
            }
            else
            {
                switch(arg.activation_type)
                {
                case hipblaslt_activation_type::relu:
                    epilogue[i]    = HIPBLASLT_EPILOGUE_RELU;
                    epilogue_on[i] = true;
                    break;
                case hipblaslt_activation_type::gelu:
                    epilogue[i]    = HIPBLASLT_EPILOGUE_GELU;
                    epilogue_on[i] = true;
                    break;
                case hipblaslt_activation_type::swish:
                    epilogue[i]    = HIPBLASLT_EPILOGUE_SWISH_EXT;
                    epilogue_on[i] = true;
                    break;
                case hipblaslt_activation_type::clamp:
                    epilogue[i]    = HIPBLASLT_EPILOGUE_CLAMP_EXT;
                    epilogue_on[i] = true;
                    break;
                default:
                    break;
                }
            }
            if(epilogue_on[i])
            {
                act0[i] = arg.activation_arg1;
                act1[i] = arg.activation_arg2;
            }
            if(arg.gradient)
            {
                switch(epilogue[i])
                {
                case HIPBLASLT_EPILOGUE_BIAS:
                {
                    switch(arg.bias_source)
                    {
                    case hipblaslt_bias_source::a:
                        epilogue[i] = HIPBLASLT_EPILOGUE_BGRADA;
                        break;
                    case hipblaslt_bias_source::b:
                        epilogue[i] = HIPBLASLT_EPILOGUE_BGRADB;
                        break;
                    default:
                        break;
                    }
                }
                break;
                case HIPBLASLT_EPILOGUE_GELU:
                    CHECK_SUCCESS(arg.use_e
                                  && "Must enable use e if gradient is enabled with gelu.");
                    epilogue[i] = HIPBLASLT_EPILOGUE_DGELU;
                    break;
                case HIPBLASLT_EPILOGUE_GELU_BIAS:
                    CHECK_SUCCESS(arg.use_e
                                  && "Must enable use e if gradient is enabled with gelu.");
                    epilogue[i] = HIPBLASLT_EPILOGUE_DGELU_BGRAD;
                    break;
                case HIPBLASLT_EPILOGUE_RELU:
                    CHECK_SUCCESS(arg.use_e
                                  && "Must enable use e if gradient is enabled with relu.");
                    epilogue[i] = HIPBLASLT_EPILOGUE_DRELU;
                    break;
                case HIPBLASLT_EPILOGUE_RELU_BIAS:
                    CHECK_SUCCESS(arg.use_e
                                  && "Must enable use e if gradient is enabled with relu.");
                    epilogue[i] = HIPBLASLT_EPILOGUE_DRELU_BGRAD;
                    break;
                default:
                    break;
                }
            }
            if(arg.use_e)
            {
                switch(epilogue[i])
                {
                case HIPBLASLT_EPILOGUE_RELU:
                    epilogue[i] = HIPBLASLT_EPILOGUE_RELU_AUX;
                    break;
                case HIPBLASLT_EPILOGUE_RELU_BIAS:
                    epilogue[i] = HIPBLASLT_EPILOGUE_RELU_AUX_BIAS;
                    break;
                case HIPBLASLT_EPILOGUE_GELU:
                    epilogue[i] = HIPBLASLT_EPILOGUE_GELU_AUX;
                    break;
                case HIPBLASLT_EPILOGUE_GELU_BIAS:
                    epilogue[i] = HIPBLASLT_EPILOGUE_GELU_AUX_BIAS;
                    break;
                case HIPBLASLT_EPILOGUE_SWISH_EXT:
                    epilogue[i] = HIPBLASLT_EPILOGUE_SWISH_AUX_EXT;
                    break;
                case HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT:
                    epilogue[i] = HIPBLASLT_EPILOGUE_SWISH_AUX_BIAS_EXT;
                    break;
                case HIPBLASLT_EPILOGUE_CLAMP_EXT:
                    epilogue[i] = HIPBLASLT_EPILOGUE_CLAMP_AUX_EXT;
                    break;
                case HIPBLASLT_EPILOGUE_CLAMP_BIAS_EXT:
                    epilogue[i] = HIPBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT;
                    break;
                case HIPBLASLT_EPILOGUE_DGELU:
                case HIPBLASLT_EPILOGUE_DGELU_BGRAD:
                    // DGELU_AUX and DGELU_AUX_BGRAD already use E
                    break;
                case HIPBLASLT_EPILOGUE_DRELU:
                case HIPBLASLT_EPILOGUE_DRELU_BGRAD:
                    // DRELU_AUX and DRELU_AUX_BGRAD already use E
                    break;
                default:
                    hipblaslt_cerr << "The activation type " << epilogue[i]
                                   << " does not support '--use_e'.\n";
                    CHECK_SUCCESS(false);
                    break;
                }
            }

            if(arg.scaleAlpha_vector)
            {
                epilogue_on[i] = true;
            }

            // allocate memory on device; the operand named by arg.placement crosses a 4 GiB
            // boundary. allocate() returns false when that placement failed.
            std::string placement_why;
            bool        placement_unsupported = false;
            auto        allocate              = [&](std::vector<HipDeviceBuffer>& v,
                                hipDataType                   type,
                                size_t                        elements,
                                const char*                   operand) {
                if(i == 0 && !strcmp(arg.placement, operand))
                {
                    v.emplace_back(type,
                                   elements,
                                   size_t(arg.placement_offset),
                                   &placement_why,
                                   &placement_unsupported);
                    return v.back().buf() != nullptr;
                }
                v.emplace_back(type, elements, HMM);
                return true;
            };
            if(inArena[i])
            {
                CHECK_ARENA(arena.place(dA, TiA, size_dA[i] * block_count), arena.why);
                CHECK_ARENA(arena.place(dB, TiB, size_dB[i] * block_count), arena.why);
            }
            else
            {
                CHECK_PLACEMENT(allocate(dA, TiA, size_dA[i] * block_count, "a"),
                                placement_unsupported,
                                placement_why);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
                CHECK_PLACEMENT(allocate(dB, TiB, size_dB[i] * block_count, "b"),
                                placement_unsupported,
                                placement_why);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            CHECK_PLACEMENT(allocate(dC, To, size_C[i] * block_count, "c"),
                            placement_unsupported,
                            placement_why);
            CHECK_DEVICE_ALLOCATION(hipGetLastError());

            if(!arg.c_equal_d)
            {
                CHECK_PLACEMENT(allocate(dD, To, size_D[i] * block_count, "d"),
                                placement_unsupported,
                                placement_why);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
                dDp = &dD;
            }
            else
                dDp = &dC;

            if(size_bias[i] * block_count != 0)
            {
                CHECK_PLACEMENT(allocate(dBias, Tbias, size_bias[i] * block_count, "bias"),
                                placement_unsupported,
                                placement_why);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }

            if(useDeviceAlpha)
            {
                CHECK_PLACEMENT(allocate(dScaleAlphaVec,
                                         Talpha,
                                         size_scaleAlphaVec[i] * block_count,
                                         "scale_alpha_vec"),
                                placement_unsupported,
                                placement_why);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }

            if(arg.use_e)
            {
                dE.emplace_back(Taux, size_E[i] * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }

            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::Vector)
            {
                dScaleA.emplace_back(Talpha, size_scaleAVec[i] * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            else if(isBlockScaling(arg.scaleA) || isW4A16Scaling(arg.scaleA))
            {
                // For MX format, use uint8_t for the scale (E8M0), allocate for all batches. A
                // placed scale buffer is typed int8 so its poison windows hold 0x28, which E8M0
                // reads as 2^-87: a misdirected scale read collapses its block toward zero.
                if(inArena[i])
                    CHECK_ARENA(arena.place(dScaleA,
                                            HIP_R_8U,
                                            size_scaleAVec[i] * num_batches[i] * block_count),
                                arena.why);
                else if(!strcmp(arg.placement, "scale_a"))
                    CHECK_PLACEMENT(allocate(dScaleA,
                                             HIP_R_8I,
                                             size_scaleAVec[i] * num_batches[i] * block_count,
                                             "scale_a"),
                                    placement_unsupported,
                                    placement_why);
                else
                    dScaleA.emplace_back(
                        HIP_R_8U, size_scaleAVec[i] * num_batches[i] * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::Vector)
            {
                dScaleB.emplace_back(Talpha, size_scaleBVec[i] * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            else if(isBlockScaling(arg.scaleB))
            {
                // For MX format, use uint8_t for the scale (E8M0), allocate for all batches
                if(inArena[i])
                    CHECK_ARENA(arena.place(dScaleB,
                                            HIP_R_8U,
                                            size_scaleBVec[i] * num_batches[i] * block_count),
                                arena.why);
                else if(!strcmp(arg.placement, "scale_b"))
                    CHECK_PLACEMENT(allocate(dScaleB,
                                             HIP_R_8I,
                                             size_scaleBVec[i] * num_batches[i] * block_count,
                                             "scale_b"),
                                    placement_unsupported,
                                    placement_why);
                else
                    dScaleB.emplace_back(
                        HIP_R_8U, size_scaleBVec[i] * num_batches[i] * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.scaleC)
            {
                dScaleC.emplace_back(Talpha, 1, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.scaleD)
            {
                dScaleD.emplace_back(Talpha, 1, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.amaxD)
            {
                epilogue_on[i] = true;
                dAmaxD.emplace_back(Talpha, 1, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.scaleE)
            {
                dScaleE.emplace_back(Talpha, 1, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }

            // Naming: dX is in GPU (device) memory. hK is in CPU (host) memory
            // MX operands are generated on the host, so they keep their host copy.
            // synchronize(dX, hX) copies the whole padded device buffer, so hX must cover it.
            const size_t hostElemsA = do_swizzle_a ? std::max(size_A[i], size_dA[i]) : size_A[i];
            const size_t hostElemsB = do_swizzle_b ? std::max(size_B[i], size_dB[i]) : size_B[i];
            hA.emplace_back(TiA, fast_check_only && !isBlockScaling(arg.scaleA) ? 0 : hostElemsA);
            hB.emplace_back(TiB, fast_check_only && !isBlockScaling(arg.scaleB) ? 0 : hostElemsB);
            // With c_equal_d, hC restores the shared C/D buffer before each solution.
            hC.emplace_back(To, fast_check_only && !arg.c_equal_d ? 0 : size_C[i]);
            hD_gold.emplace_back(To, size_D_copy[i]);
            // hD_1 is allocated after this loop, once hC has seeded hD_gold and can be released.
            if(size_bias[i] * block_count != 0)
            {
                hBias.emplace_back(Tbias, size_bias[i]);
                hBias_gold.emplace_back(Tbias, size_bias[i]);
            }

            // Only the epilogue reference reads these two; each is D in the compute type.
            if(epilogue_on[i] != epilogue_reference)
            {
                hipblaslt_cerr << "epilogue_reference is out of step with epilogue_on" << std::endl;
                CHECK_SUCCESS(false);
            }
            // Without an epilogue they are empty, so that index i still means gemm i.
            const size_t size_D_epl = epilogue_on[i] ? size_D_copy[i] : 0;
            hD_gold_epl.emplace_back(Talpha, size_D_epl);
            hBias_gold_epl.emplace_back(Talpha, size_D_epl); // Reduction for matrix D

            if(useDeviceAlpha)
                hScaleAlphaVec.emplace_back(Talpha, size_scaleAlphaVec[i]);

            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::Vector)
            {
                hScaleA.emplace_back(Talpha, size_scaleAVec[i]);
            }
            else if(isBlockScaling(arg.scaleA) || isW4A16Scaling(arg.scaleA))
            {
                hScaleA.emplace_back(HIP_R_8U, size_scaleAVec[i] * num_batches[i]);
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::Vector)
            {
                hScaleB.emplace_back(Talpha, size_scaleBVec[i]);
            }
            else if(isBlockScaling(arg.scaleB))
            {
                hScaleB.emplace_back(HIP_R_8U, size_scaleBVec[i] * num_batches[i]);
            }
            if(arg.scaleC)
                hScaleC.emplace_back(Talpha, 1);
            if(arg.scaleD)
                hScaleD.emplace_back(Talpha, 1);
            if(arg.amaxD)
            {
                hAmaxD_gold.emplace_back(Talpha, 1);
                hAmaxD.emplace_back(Talpha, 1);
            }
            if(arg.scaleE)
                hScaleE.emplace_back(Talpha, 1);

            if(arg.use_e)
            {
                hE.emplace_back(Taux, size_E[i]);
                if(!arg.gradient)
                {
                    hE_gold.emplace_back(Taux, size_E[i]);
                }
            }
        }
        else
        {
            if(arg.device_scalar_alpha)
            {
                dScaleAlphaVec.emplace_back(
                    Talpha, size_scaleAlphaVec[i] * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
                hScaleAlphaVec.emplace_back(Talpha, size_scaleAlphaVec[i]);
            }

            for(int batchCount = 0; batchCount < arg.batch_count; batchCount++)
            {
                // allocate memory on device
                dA.emplace_back(TiA, size_dA[i] * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
                dB.emplace_back(TiB, size_dB[i] * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
                dC.emplace_back(To, size_C[i] * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());

                if(!arg.c_equal_d)
                {
                    dD.emplace_back(To, size_D[i] * block_count, HMM);
                    CHECK_DEVICE_ALLOCATION(hipGetLastError());
                    dDp = &dD;
                }
                else
                    dDp = &dC;

                if(size_bias[i] * block_count != 0)
                {
                    dBias.emplace_back(Tbias, size_bias[i] * block_count, HMM);
                    CHECK_DEVICE_ALLOCATION(hipGetLastError());
                }

                if(arg.scaleAlpha_vector)
                {
                    hipblaslt_cout << "General Batched GEMM does not support scaleAlpha_vector."
                                   << std::endl;
                    return;
                }

                if(arg.use_e)
                {
                    hipblaslt_cout << "General Batched GEMM does not support use_e." << std::endl;
                    return;
                }

                // Naming: dX is in GPU (device) memory. hK is in CPU (host) memory
                hA.emplace_back(TiA, do_swizzle_a ? std::max(size_A[i], size_dA[i]) : size_A[i]);
                hB.emplace_back(TiB, do_swizzle_b ? std::max(size_B[i], size_dB[i]) : size_B[i]);
                hC.emplace_back(To, size_C[i]);
                hD_gold.emplace_back(To, size_D_copy[i]);
                hD_1.emplace_back(To, size_D_copy[i]);
                if(size_bias[i] * block_count != 0)
                {
                    hBias.emplace_back(Tbias, size_bias[i]);
                    hBias_gold.emplace_back(Tbias, size_bias[i]);
                }
            }
            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::none)
            {
                dScaleA.emplace_back(Talpha, size_scaleAVec[i] * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            else
            {
                hipblaslt_cout << "General Batched GEMM only support Tensorwide scaling."
                               << std::endl;
                return;
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::none)
            {
                dScaleB.emplace_back(Talpha, size_scaleBVec[i] * block_count, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            else
            {
                hipblaslt_cout << "General Batched GEMM only support Tensorwide scaling."
                               << std::endl;
                return;
            }
            if(arg.scaleC)
            {
                dScaleC.emplace_back(Talpha, 1, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.scaleD)
            {
                dScaleD.emplace_back(Talpha, 1, HMM);
                CHECK_DEVICE_ALLOCATION(hipGetLastError());
            }
            if(arg.amaxD)
            {
                hipblaslt_cout << "General Batched GEMM doesn't support Epilogues."
                               << "Only Scaling and Quantization is supported for post processing"
                               << std::endl;
                return;
            }
            if(arg.scaleE)
            {
                hipblaslt_cout << "General Batched GEMM doesn't support Epilogues."
                               << "Only Scaling and Quantization is supported for post processing"
                               << std::endl;
                return;
            }
            if(arg.scaleAlpha_vector)
            {
                hipblaslt_cout << "General Batched GEMM does not support scaleAlpha_vector."
                               << std::endl;
                return;
            }

            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::none)
            {
                hScaleA.emplace_back(Talpha, size_scaleAVec[i]);
            }
            else
            {
                hipblaslt_cout << "General Batched GEMM only support Tensorwide scaling."
                               << std::endl;
                return;
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::none)
            {
                hScaleB.emplace_back(Talpha, size_scaleBVec[i]);
            }
            else
            {
                hipblaslt_cout << "General Batched GEMM only support Tensorwide scaling."
                               << std::endl;
                return;
            }
            if(arg.scaleC)
                hScaleC.emplace_back(Talpha, 1);
            if(arg.scaleD)
                hScaleD.emplace_back(Talpha, 1);
        }

        // A failed pinned allocation leaves a null buffer that the initialization below would
        // write through.
        CHECK_HOST_ALLOCATION(host_allocation_failure({&hA,
                                                       &hB,
                                                       &hC,
                                                       &hD_gold,
                                                       &hD_1,
                                                       &hBias,
                                                       &hBias_gold,
                                                       &hE,
                                                       &hE_gold,
                                                       &hScaleAlphaVec,
                                                       &hScaleA,
                                                       &hScaleB,
                                                       &hScaleC,
                                                       &hScaleD,
                                                       &hScaleE,
                                                       &hAmaxD_gold,
                                                       &hAmaxD,
                                                       &hD_gold_epl,
                                                       &hBias_gold_epl}));

        hipblaslt_seedrand();

        // For ULP validation, force hpl / trig_float A/B/C inputs to be
        // positive-only so the reference dot products do not cancel toward zero
        // (near-zero outputs inflate the per-element ULP error spuriously).
        set_ulp_positive_init_state(arg.ulp_check);
        set_integer_exact_pattern_state(iePattern, size_t(K[i]), transA != HIPBLAS_OP_N);

#if HIPBLASLT_ENABLE_MXDATAGENERATOR
        hipDeviceProp_t mxProp{};
        if(isBlockScaling(arg.scaleA) || isBlockScaling(arg.scaleB))
            CHECK_HIP_ERROR(hipGetDeviceProperties(&mxProp, 0));
#endif

        size_t scaleA_row = ((transA == HIPBLAS_OP_T) ? blockSize(arg.scaleA) : 1);
        size_t scaleA_col = ((transA == HIPBLAS_OP_T) ? 1 : blockSize(arg.scaleA));
        if(isW4A16Scaling(arg.scaleA))
        {
            // Keep dequantized A for the reference GEMM.
            refA.emplace_back(generateW4A16Input(hA[i].buf(),
                                                 hScaleA[i].buf(),
                                                 TiB,
                                                 M[i],
                                                 K[i],
                                                 lda[i],
                                                 w4a16GroupSize(arg.scaleA),
                                                 isW4A16ZeroPoint(arg.scaleA),
                                                 arg.int4_encoding));
            CHECK_HIP_ERROR(synchronize(dA[i], hA[i], block_count));
            CHECK_HIP_ERROR(synchronize(dScaleA[i], hScaleA[i], block_count));
        }
        else if(isBlockScaling(arg.scaleA))
        {
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
            if(arg.initialization != hipblaslt_initialization::hpl
               && arg.initialization != hipblaslt_initialization::trig_float
               && arg.initialization != hipblaslt_initialization::uniform_01
               && arg.initialization != hipblaslt_initialization::zero
               && arg.initialization != hipblaslt_initialization::norm_dist
               && arg.initialization != hipblaslt_initialization::rand_int
               && arg.initialization != hipblaslt_initialization::uniform_low_precision
               && arg.initialization != hipblaslt_initialization::maf1_0
               && arg.initialization != hipblaslt_initialization::maf2_0
               && arg.initialization != hipblaslt_initialization::maf2_0_unit_scale
               && !(arg.initialization == hipblaslt_initialization::integer_exact
                    && integer_exact_mx_element_type(TiA)))
            {
#ifdef GOOGLE_TEST
                GTEST_SKIP() << "unsupported MX initialization: "
                             << hipblaslt_initialization2string(arg.initialization);
#else
                hipblaslt_cout
                    << "Initialization of microscaling data only allows hpl, trig_float, "
                       "uniform_01, zero, norm_dist, rand_int, uniform_low_precision, "
                       "maf1_0, maf2_0, maf2_0_unit_scale, "
                       "or integer_exact with fp8 or fp6 elements, not "
                    << hipblaslt_initialization2string(arg.initialization) << std::endl;
                return;
#endif
            }
            if(arg.algo_method == 1)
            {
#ifdef GOOGLE_TEST
                GTEST_SKIP() << "MX data types do not support algorithm \"all\"";
#else
                hipblaslt_cout << "MX data types do not support algorithm \"all\"" << std::endl;
                return;
#endif
            }
            MXScaleLayout const scaleLayoutA
                = mxScaleLayoutForFormat(arg.scaleA, mxProp.gcnArchName);
            size_t dataBatchBytesA  = (num_batches[i] > 1) ? elementsToBytes(stride_a[i], TiA) : 0;
            size_t scaleBatchBytesA = (num_batches[i] > 1) ? size_scaleAVec[i] : 0;
            std::vector<float> refAAll;
            refAAll.reserve(static_cast<size_t>(A_row[i]) * A_col[i] * num_batches[i]);
            for(int64_t b = 0; b < num_batches[i]; b++)
            {
                auto* dataPtrA  = reinterpret_cast<uint8_t*>(hA[i].buf()) + b * dataBatchBytesA;
                auto* scalePtrA = reinterpret_cast<uint8_t*>(hScaleA[i].buf()) + b * scaleBatchBytesA;
                auto batchRef
                    = generateMXInput(TiA,
                                      scaleDataType(arg.scaleA),
                                      dataPtrA,
                                      scalePtrA,
                                      A_row[i],
                                      A_col[i],
                                      lda[i],
                                      transA == HIPBLAS_OP_T,
                                      blockSize(arg.scaleA),
                                      1,
                                      /*isMatrixA=*/true,
                                      scaleLayoutA,
                                      hipblaslt_initialization2string(arg.initialization),
                                      /*min_val=*/-1.0f,
                                      /*max_val=*/1.0f,
                                      /*scaleInitMethod=*/"",
                                      mxSeedIndex(/*isMatrixA=*/true, b, stride_a[i]));
                refAAll.insert(refAAll.end(), batchRef.begin(), batchRef.end());
            }
            if(ucRows && scaleLayoutA != MXScaleLayout::None)
                skipUniformCheck(ucRows, "row", "MX A with swizzled scales");
            if(ucRows)
            {
                // Logical row m of op(A) is stored column m: K packed elements and K / blockSize
                // natural-order scales, both contiguous since lda == K.
                const int    tiA       = static_cast<int>(TiA);
                const size_t bits      = tiA == HIP_R_4F_E2M1                             ? 4
                                         : tiA == HIP_R_6F_E2M3 || tiA == HIP_R_6F_E3M2 ? 6
                                                                                        : 8;
                const size_t colBytes  = size_t(K[i]) * bits / 8;
                const size_t kBlocks   = size_t(K[i]) / blockSize(arg.scaleA);
                for(int64_t b = 0; b < num_batches[i]; b++)
                {
                    auto* dataPtrA = reinterpret_cast<uint8_t*>(hA[i].buf()) + b * dataBatchBytesA;
                    auto* scalePtrA
                        = reinterpret_cast<uint8_t*>(hScaleA[i].buf()) + b * scaleBatchBytesA;
                    float* refPtrA = refAAll.data() + size_t(b) * K[i] * M[i];
                    for(int64_t m = 1; m < M[i]; m++)
                    {
                        std::memcpy(dataPtrA + m * colBytes, dataPtrA, colBytes);
                        std::memcpy(scalePtrA + m * kBlocks, scalePtrA, kBlocks);
                        std::memcpy(refPtrA + m * K[i], refPtrA, K[i] * sizeof(float));
                    }
                }
            }
            refA.emplace_back(std::move(refAAll));
            CHECK_HIP_ERROR(uploadOperand(dA[i], hA[i], block_count));
            if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_128_4_PAGE24_EXT
               && page24TransformShape(M[i], K[i]))
                transformPage24Scales(handle,
                                      stream,
                                      dScaleA[i],
                                      hScaleA[i],
                                      M[i],
                                      K[i] / blockSize(arg.scaleA),
                                      block_count);
            else
            {
                if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_128_4_PAGE24_EXT)
                    placePage24Scales(hScaleA[i], M[i], K[i] / blockSize(arg.scaleA));
                CHECK_HIP_ERROR(synchronize(dScaleA[i], hScaleA[i], block_count));
            }
#else
#ifdef GOOGLE_TEST
            GTEST_SKIP() << "MX data initialization requires HIPBLASLT_ENABLE_MXDATAGENERATOR=ON at build time";
#else
            hipblaslt_cout << "MX data initialization requires HIPBLASLT_ENABLE_MXDATAGENERATOR=ON at build time"
                           << std::endl;
            return;
#endif
#endif
        }
        else
        {
            if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
            {
                hipblaslt_init_device(ABC_dims::A,
                                      arg.initialization,
                                      alpha_isnan_type(arg, Talpha),
                                      dA[i].buf(),
                                      A_row[i],
                                      A_col[i],
                                      (do_swizzle_a) ? A_row[i] : lda[i],
                                      TiA,
                                      (do_swizzle_a && stride_a[i] != 0) ? A_row[i] * A_col[i]
                                                                         : stride_a[i],
                                      num_batches[i]);
            }
            else
            {
                for(int batchCount = 0; batchCount < num_batches[i]; batchCount++)
                {
                    hipblaslt_init_device(ABC_dims::A,
                                          arg.initialization,
                                          alpha_isnan_type(arg, Talpha),
                                          dA[batchCount].buf(),
                                          A_row[i],
                                          A_col[i],
                                          (do_swizzle_a) ? A_row[i] : lda[i],
                                          TiA,
                                          (do_swizzle_a && stride_a[i] != 0) ? A_row[i] * A_col[i]
                                                                             : stride_a[i],
                                          1,
                                          -1,
                                          batchCount);
                }
            }
        }

        size_t scaleB_row = ((transB == HIPBLAS_OP_T) ? 1 : blockSize(arg.scaleB));
        size_t scaleB_col = ((transB == HIPBLAS_OP_T) ? blockSize(arg.scaleB) : 1);
        if(isBlockScaling(arg.scaleB))
        {
#if HIPBLASLT_ENABLE_MXDATAGENERATOR
            // MX B always goes through mxDataGenerator (mirrors the A side above).
            if(arg.initialization != hipblaslt_initialization::hpl
               && arg.initialization != hipblaslt_initialization::trig_float
               && arg.initialization != hipblaslt_initialization::uniform_01
               && arg.initialization != hipblaslt_initialization::zero
               && arg.initialization != hipblaslt_initialization::norm_dist
               && arg.initialization != hipblaslt_initialization::rand_int
               && arg.initialization != hipblaslt_initialization::uniform_low_precision
               && arg.initialization != hipblaslt_initialization::maf1_0
               && arg.initialization != hipblaslt_initialization::maf2_0
               && arg.initialization != hipblaslt_initialization::maf2_0_unit_scale
               && !(arg.initialization == hipblaslt_initialization::integer_exact
                    && integer_exact_mx_element_type(TiB)))
            {
#ifdef GOOGLE_TEST
                GTEST_SKIP() << "unsupported MX initialization: "
                             << hipblaslt_initialization2string(arg.initialization);
#else
                hipblaslt_cout
                    << "Initialization of microscaling data only allows hpl, trig_float, "
                       "uniform_01, zero, norm_dist, rand_int, uniform_low_precision, "
                       "maf1_0, maf2_0, maf2_0_unit_scale, "
                       "or integer_exact with fp8 or fp6 elements, not "
                    << hipblaslt_initialization2string(arg.initialization) << std::endl;
                return;
#endif
            }
            if(arg.algo_method == 1)
            {
#ifdef GOOGLE_TEST
                GTEST_SKIP() << "MX data types do not support algorithm \"all\"";
#else
                hipblaslt_cout << "MX data types do not support algorithm \"all\"" << std::endl;
                return;
#endif
            }
            MXScaleLayout const scaleLayoutB
                = mxScaleLayoutForFormat(arg.scaleB, mxProp.gcnArchName);
            size_t             dataBatchBytesB    = (num_batches[i] > 1)
                                                        ? elementsToBytes(stride_b[i], TiB)
                                                        : 0;
            size_t             scaleBatchBytesB   = (num_batches[i] > 1) ? size_scaleBVec[i] : 0;
            std::vector<float> refBAll;
            refBAll.reserve(static_cast<size_t>(B_row[i]) * B_col[i] * num_batches[i]);
            for(int64_t b = 0; b < num_batches[i]; b++)
            {
                auto* dataPtrB  = reinterpret_cast<uint8_t*>(hB[i].buf()) + b * dataBatchBytesB;
                auto* scalePtrB = reinterpret_cast<uint8_t*>(hScaleB[i].buf()) + b * scaleBatchBytesB;
                auto batchRef
                    = generateMXInput(TiB,
                                      scaleDataType(arg.scaleB),
                                      dataPtrB,
                                      scalePtrB,
                                      B_row[i],
                                      B_col[i],
                                      ldb[i],
                                      transB == HIPBLAS_OP_T,
                                      1,
                                      blockSize(arg.scaleB),
                                      /*isMatrixA=*/false,
                                      scaleLayoutB,
                                      hipblaslt_initialization2string(arg.initialization),
                                      /*min_val=*/-1.0f,
                                      /*max_val=*/1.0f,
                                      /*scaleInitMethod=*/"",
                                      mxSeedIndex(/*isMatrixA=*/false, b, stride_b[i]));
                refBAll.insert(refBAll.end(), batchRef.begin(), batchRef.end());
            }
            refB.emplace_back(std::move(refBAll));
            CHECK_HIP_ERROR(uploadOperand(dB[i], hB[i], block_count));
            if(arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_128_4_PAGE24_EXT
               && page24TransformShape(N[i], K[i]))
                transformPage24Scales(handle,
                                      stream,
                                      dScaleB[i],
                                      hScaleB[i],
                                      N[i],
                                      K[i] / blockSize(arg.scaleB),
                                      block_count);
            else
            {
                if(arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_128_4_PAGE24_EXT)
                    placePage24Scales(hScaleB[i], N[i], K[i] / blockSize(arg.scaleB));
                CHECK_HIP_ERROR(synchronize(dScaleB[i], hScaleB[i], block_count));
            }
#else
#ifdef GOOGLE_TEST
            GTEST_SKIP() << "MX data initialization requires HIPBLASLT_ENABLE_MXDATAGENERATOR=ON at build time";
#else
            hipblaslt_cout << "MX data initialization requires HIPBLASLT_ENABLE_MXDATAGENERATOR=ON at build time"
                           << std::endl;
            return;
#endif
#endif
        }
        else
        {
            if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
            {
                hipblaslt_init_device(ABC_dims::B,
                                      arg.initialization,
                                      alpha_isnan_type(arg, Talpha),
                                      dB[i].buf(),
                                      B_row[i],
                                      B_col[i],
                                      (do_swizzle_b) ? B_row[i] : ldb[i],
                                      TiB,
                                      (do_swizzle_b && stride_b[i] != 0) ? B_row[i] * B_col[i]
                                                                         : stride_b[i],
                                      num_batches[i]);
            }
            else
            {
                for(int batchCount = 0; batchCount < num_batches[i]; batchCount++)
                {
                    hipblaslt_init_device(ABC_dims::B,
                                          arg.initialization,
                                          alpha_isnan_type(arg, Talpha),
                                          dB[batchCount].buf(),
                                          B_row[i],
                                          B_col[i],
                                          (do_swizzle_b) ? B_row[i] : ldb[i],
                                          TiB,
                                          (do_swizzle_b && stride_b[i] != 0) ? B_row[i] * B_col[i]
                                                                             : stride_b[i],
                                          1,
                                          -1,
                                          batchCount);
                }
            }
        }

        if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
        {
            hipblaslt_init_device(ABC_dims::C,
                                  arg.initialization,
                                  beta_isnan_type(arg, Talpha),
                                  dC[i].buf(),
                                  M[i],
                                  N[i],
                                  ldc[i],
                                  To,
                                  stride_c[i],
                                  num_batches[i]);

            // uniform_check: for the row direction, every logical row of op(A) and every row of
            // C equal row 0; for the column direction, every logical column of op(B) and every
            // column of C equal column 0. On the null stream, after the device initialization
            // and before the copies below.
            if(ucRows)
            {
                if(!isBlockScaling(arg.scaleA))
                {
                    const int64_t ldA = do_swizzle_a ? A_row[i] : lda[i];
                    const int64_t sA  = (do_swizzle_a && stride_a[i] != 0) ? A_row[i] * A_col[i]
                                                                           : stride_a[i];
                    auto          fillA = transA == HIPBLAS_OP_N ? uniform_check_fill_rows_device
                                                                 : uniform_check_fill_cols_device;
                    CHECK_HIP_ERROR(fillA(dA[i].buf(),
                                          realDataTypeSize(TiA),
                                          A_row[i],
                                          A_col[i],
                                          ldA,
                                          sA,
                                          num_batches[i],
                                          hipStreamDefault));
                }
                CHECK_HIP_ERROR(uniform_check_fill_rows_device(dC[i].buf(),
                                                               realDataTypeSize(To),
                                                               M[i],
                                                               N[i],
                                                               ldc[i],
                                                               stride_c[i],
                                                               num_batches[i],
                                                               hipStreamDefault));
            }
            if(ucCols)
            {
                const int64_t ldB = do_swizzle_b ? B_row[i] : ldb[i];
                const int64_t sB
                    = (do_swizzle_b && stride_b[i] != 0) ? B_row[i] * B_col[i] : stride_b[i];
                // Logical column n of op(B) is stored column n for transB=N and row n for T.
                auto fillB = transB == HIPBLAS_OP_N ? uniform_check_fill_cols_device
                                                    : uniform_check_fill_rows_device;
                CHECK_HIP_ERROR(fillB(dB[i].buf(),
                                      realDataTypeSize(TiB),
                                      B_row[i],
                                      B_col[i],
                                      ldB,
                                      sB,
                                      num_batches[i],
                                      hipStreamDefault));
                CHECK_HIP_ERROR(uniform_check_fill_cols_device(dC[i].buf(),
                                                               realDataTypeSize(To),
                                                               M[i],
                                                               N[i],
                                                               ldc[i],
                                                               stride_c[i],
                                                               num_batches[i],
                                                               hipStreamDefault));
            }

        // generateMXInput already produced the reference floats and the
        // kernel-ready scale layout for both A and B; nothing to do here.
            if(arg.fast_check)
            {
                CHECK_HIP_ERROR(fast_check_poison_padding_device(
                    {dA[i].buf(), TiA, A_row[i], A_col[i], lda[i], stride_a[i]},
                    num_batches[i],
                    size_A[i],
                    stream));
                CHECK_HIP_ERROR(fast_check_poison_padding_device(
                    {dB[i].buf(), TiB, B_row[i], B_col[i], ldb[i], stride_b[i]},
                    num_batches[i],
                    size_B[i],
                    stream));
                CHECK_HIP_ERROR(fast_check_poison_padding_device(
                    {dC[i].buf(), To, M[i], N[i], ldc[i], stride_c[i]},
                    num_batches[i],
                    size_C[i],
                    stream));
                CHECK_HIP_ERROR(hipStreamSynchronize(stream));

                fcA[i].reset(
                    new char[size_t(A_row[i] * A_col[i] * num_batches[i]) * realDataTypeSize(TiA)]);
                fcB[i].reset(
                    new char[size_t(B_row[i] * B_col[i] * num_batches[i]) * realDataTypeSize(TiB)]);
                CHECK_HIP_ERROR(fast_check_copy_region_to_host(
                    fcA[i].get(),
                    {dA[i].buf(), TiA, A_row[i], A_col[i], lda[i], stride_a[i]},
                    num_batches[i],
                    stream));
                CHECK_HIP_ERROR(fast_check_copy_region_to_host(
                    fcB[i].get(),
                    {dB[i].buf(), TiB, B_row[i], B_col[i], ldb[i], stride_b[i]},
                    num_batches[i],
                    stream));
                fcTypeA[i] = TiA;
                fcTypeB[i] = TiB;
                // MX: check against the dequantized values, element times block scale, which the
                // generator returns in the stored layout (lda and ldb equal the rows here).
                if(isBlockScaling(arg.scaleA))
                {
                    fcA[i].reset(new char[refA[i].size() * sizeof(float)]);
                    std::memcpy(fcA[i].get(), refA[i].data(), refA[i].size() * sizeof(float));
                    fcTypeA[i] = HIP_R_32F;
                }
                if(isBlockScaling(arg.scaleB))
                {
                    fcB[i].reset(new char[refB[i].size() * sizeof(float)]);
                    std::memcpy(fcB[i].get(), refB[i].data(), refB[i].size() * sizeof(float));
                    fcTypeB[i] = HIP_R_32F;
                }
                // fast_check reads C only when beta is nonzero.
                if(get_computeInterface(h_beta[i], Tc) != 0)
                {
                    fcC[i].reset(new char[size_t(M[i] * N[i] * num_batches[i]) * realDataTypeSize(To)]);
                    CHECK_HIP_ERROR(fast_check_copy_region_to_host(
                        fcC[i].get(),
                        {dC[i].buf(), To, M[i], N[i], ldc[i], stride_c[i]},
                        num_batches[i],
                        stream));
                }
                if(fast_check_only && arg.c_equal_d)
                    CHECK_HIP_ERROR(synchronize(hC[i], dC[i], 0, 0, 0, 0, 1, false, stream));
            }

            // broadcast first block
            CHECK_HIP_ERROR(broadcast(dA[i], block_count));
            CHECK_HIP_ERROR(broadcast(dB[i], block_count));
            CHECK_HIP_ERROR(broadcast(dC[i], block_count));

            if(arg.unit_check || arg.norm_check || arg.allclose_check || do_swizzle_a
               || do_swizzle_b)
            {
                CHECK_HIP_ERROR(synchronize(hA[i],
                                            dA[i],
                                            num_batches[i],
                                            A_row[i],
                                            A_col[i],
                                            lda[i],
                                            realDataTypeSize(TiA),
                                            do_swizzle_a,
                                            stream));
                // B is always stored as K×N in memory; use (K, N, ldb) not (B_row, B_col) to avoid row > lda when transB=T
                CHECK_HIP_ERROR(synchronize(hB[i],
                                            dB[i],
                                            num_batches[i],
                                            K[i],
                                            N[i],
                                            ldb[i],
                                            realDataTypeSize(TiB),
                                            do_swizzle_b,
                                            stream));
                CHECK_HIP_ERROR(synchronize(hC[i], dC[i], 0, 0, 0, 0, 1, false, stream));

                if(arg.dump_matrix)
                {
                    for(int batchId = 0; batchId < num_batches[i]; batchId++){
                        hipblasltDispatchValuesToFile(transA,
                                                    TiA,
                                                    M[i],
                                                    K[i],
                                                    lda[i],
                                                    hA[i].buf(),
                                                    "batch_" + std::to_string(batchId) + "_" + std::to_string(i) + "_A_input.txt");
                        hipblasltDispatchValuesToFile(transB,
                                                    TiB,
                                                    K[i],
                                                    N[i],
                                                    ldb[i],
                                                    hB[i].buf(),
                                                    "batch_" + std::to_string(batchId) + "_" + std::to_string(i) + "_B_input.txt");
                        hipblasltDispatchValuesToFile(HIPBLAS_OP_N,
                                                    To,
                                                    M[i],
                                                    N[i],
                                                    ldc[i],
                                                    hC[i].buf(),
                                                    "batch_" + std::to_string(batchId) + "_" + std::to_string(i) + "_C_input.txt");
                    }
                }
            }

            // hA is dA expanded by rows of A_row elements, the row stride k the device path reads.
            bool swizzled = false;
            if(do_swizzle_a && transformsSwizzledOperand(TiA, arg.order_a, M[i], K[i]))
            {
                transformSwizzledOperand(handle,
                                         stream,
                                         dA[i],
                                         block_count,
                                         hA[i],
                                         TiA,
                                         num_batches[i],
                                         M[i],
                                         K[i],
                                         lda[i],
                                         arg.order_a);
                swizzled = true;
            }
            else if(do_swizzle_a && A_row[i] == K[i])
                CHECK_HIP_ERROR(swizzle_operand_device(dA[i],
                                                       TiA,
                                                       arg,
                                                       num_batches[i],
                                                       M[i],
                                                       K[i],
                                                       lda[i],
                                                       block_count,
                                                       stream,
                                                       swizzled));
            if(do_swizzle_a && !swizzled)
            {
                HipHostBuffer tmp(TiA, size_dA[i]);
                CHECK_HOST_ALLOCATION(host_allocation_failure(tmp));
                swizzle_operand(
                    tmp, hA[i], TiA, arg, num_batches[i], M[i], K[i], lda[i], arg.order_a);
                CHECK_HIP_ERROR(synchronize(dA[i], tmp, block_count));
            }

            swizzled = false;
            if(do_swizzle_b && transformsSwizzledOperand(TiB, arg.order_b, N[i], K[i]))
            {
                transformSwizzledOperand(handle,
                                         stream,
                                         dB[i],
                                         block_count,
                                         hB[i],
                                         TiB,
                                         num_batches[i],
                                         N[i],
                                         K[i],
                                         ldb[i],
                                         arg.order_b);
                swizzled = true;
            }
            else if(do_swizzle_b)
                CHECK_HIP_ERROR(swizzle_operand_device(dB[i],
                                                       TiB,
                                                       arg,
                                                       num_batches[i],
                                                       N[i],
                                                       K[i],
                                                       ldb[i],
                                                       block_count,
                                                       stream,
                                                       swizzled));
            if(do_swizzle_b && !swizzled)
            {
                HipHostBuffer tmp(TiB, size_dB[i]);
                CHECK_HOST_ALLOCATION(host_allocation_failure(tmp));
                swizzle_operand(
                    tmp, hB[i], TiB, arg, num_batches[i], N[i], K[i], ldb[i], arg.order_b);
                CHECK_HIP_ERROR(synchronize(dB[i], tmp, block_count));
            }

            if(arg.gradient && arg.use_e)
            {
                hipblaslt_init(hE[i].buf(), M[i], N[i], lde[i], Taux, stride_e[i], num_batches[i]);
                if(ucRows)
                    uniform_check_fill_rows_host(hE[i].buf(),
                                                 realDataTypeSize(Taux),
                                                 M[i],
                                                 N[i],
                                                 lde[i],
                                                 stride_e[i],
                                                 num_batches[i]);
                if(ucCols)
                    uniform_check_fill_cols_host(hE[i].buf(),
                                                 realDataTypeSize(Taux),
                                                 M[i],
                                                 N[i],
                                                 lde[i],
                                                 stride_e[i],
                                                 num_batches[i]);
            }

            if(arg.bias_vector)
            {
                // Filling up unique bias values for each batch in Strided Batch
                if(arg.bias_stride > 0)
                    hipblaslt_init(hBias[i].buf(), arg.bias_stride, 1, arg.bias_stride, Tbias, arg.bias_stride, num_batches[i]);
                else
                    hipblaslt_init(hBias[i].buf(), size_bias[i], 1, size_bias[i], Tbias);
                // A forward bias is along M whatever bias_source says; a gradient bias is an
                // output.
                if(ucRows && !arg.gradient)
                    uniform_check_fill_constant_host(
                        hBias[i].buf(), realDataTypeSize(Tbias), size_bias[i]);
            }

            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::Vector)
            {
                // MAF1.0 (as mblas-bench): a scalar or vector scale factor of 0.5.
                if(arg.initialization == hipblaslt_initialization::maf1_0)
                    hipblaslt_init_constant(hScaleA[i].buf(), size_scaleAVec[i], Talpha, 0.5);
                else if(arg.norm_check)
                    hipblaslt_init_small(
                        hScaleA[i].buf(), size_scaleAVec[i], 1, size_scaleAVec[i], Talpha);
                else
                    hipblaslt_init(
                        hScaleA[i].buf(), size_scaleAVec[i], 1, size_scaleAVec[i], Talpha);
                if(ucRows)
                    uniform_check_fill_constant_host(
                        hScaleA[i].buf(), realDataTypeSize(Talpha), size_scaleAVec[i]);
            }

            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::Vector)
            {
                // MAF1.0 (as mblas-bench): a scalar or vector scale factor of 0.5.
                if(arg.initialization == hipblaslt_initialization::maf1_0)
                    hipblaslt_init_constant(hScaleB[i].buf(), size_scaleBVec[i], Talpha, 0.5);
                else if(arg.norm_check)
                    hipblaslt_init_small(
                        hScaleB[i].buf(), size_scaleBVec[i], 1, size_scaleBVec[i], Talpha);
                else
                    hipblaslt_init(
                        hScaleB[i].buf(), size_scaleBVec[i], 1, size_scaleBVec[i], Talpha);
                if(ucCols)
                    uniform_check_fill_constant_host(
                        hScaleB[i].buf(), realDataTypeSize(Talpha), size_scaleBVec[i]);
            }

            if(arg.scaleC)
            {
                if(To == HIP_R_8F_E4M3_FNUZ || To == HIP_R_8F_E5M2_FNUZ)
                {
                    hipblaslt_init_small(hScaleC[i].buf(), 1, 1, 1, Talpha);
                }
                else
                {
                    hipblaslt_init(hScaleC[i].buf(), 1, 1, 1, Talpha);
                }
            }

            if(arg.scaleD)
            {
                if(To == HIP_R_8F_E4M3_FNUZ || To == HIP_R_8F_E5M2_FNUZ)
                {
                    hipblaslt_init_small(hScaleD[i].buf(), 1, 1, 1, Talpha);
                }
                else
                {
                    hipblaslt_init(hScaleD[i].buf(), 1, 1, 1, Talpha);
                }
            }

            if(arg.amaxD)
                hipblaslt_init_zero(hAmaxD_gold[i].buf(), 1, 1, 1, Talpha);

            if(arg.scaleE)
                hipblaslt_init(hScaleE[i].buf(), 1, 1, 1, Talpha);

            if(arg.scaleAlpha_vector)
            {
                hipblaslt_init(hScaleAlphaVec[i].buf(), M[i], 1, M[i], Talpha);
                if(ucRows)
                    uniform_check_fill_constant_host(
                        hScaleAlphaVec[i].buf(), realDataTypeSize(Talpha), M[i]);
            }
            else if(arg.device_scalar_alpha)
                std::memcpy(hScaleAlphaVec[i].buf(), &h_alpha[i], realDataTypeSize(Talpha));

            if(arg.gradient && arg.use_e)
            {
                CHECK_HIP_ERROR(synchronize(dE[i], hE[i], block_count));
            }
            if(!arg.gradient && arg.bias_vector)
            {
                CHECK_HIP_ERROR(synchronize(dBias[i], hBias[i], block_count));
                // A kernel that reads a bias entry past M, in the gap before the next batch's
                // vector, reads poison and produces a wrong D.
                if(arg.fast_check && arg.bias_stride > M[i])
                {
                    fast_check_poison_padding_device(
                        {dBias[i].buf(), Tbias, M[i], 1, arg.bias_stride, arg.bias_stride},
                        num_batches[i],
                        size_bias[i],
                        stream);
                    CHECK_HIP_ERROR(hipStreamSynchronize(stream));
                }
            }

            if(useDeviceAlpha)
            {
                CHECK_HIP_ERROR(synchronize(dScaleAlphaVec[i], hScaleAlphaVec[i], block_count));
                alpha_in[i] = dScaleAlphaVec[i].buf();
                set_computeInterface(
                    h_alpha[i],
                    1.0,
                    Tc, 
                    TiA); // use dScaleAlphaVec instead; inline alpha is 1.0
            }
            else
                alpha_in[i] = &(h_alpha[i]);

            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::Vector)
            {
                if(arg.amaxScaleA && (arg.a_type == HIP_R_32F || arg.a_type == HIP_R_16F))
                {
                    CHECK_HIPBLASLT_ERROR(hipblasltExtAMax(arg.a_type,
                                                           HIP_R_32F,
                                                           dScaleA[i].buf(),
                                                           dA[i].buf(),
                                                           A_row[i],
                                                           A_col[i],
                                                           stream));

                    CHECK_HIP_ERROR(synchronize(hScaleA[i], dScaleA[i]));
                }
                else
                    CHECK_HIP_ERROR(synchronize(dScaleA[i], hScaleA[i], block_count));
            }

            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::Vector)
            {
                if(arg.amaxScaleB && (arg.b_type == HIP_R_32F || arg.b_type == HIP_R_16F))
                {
                    CHECK_HIPBLASLT_ERROR(hipblasltExtAMax(arg.b_type,
                                                           HIP_R_32F,
                                                           dScaleB[i].buf(),
                                                           dB[i].buf(),
                                                           B_row[i],
                                                           B_col[i],
                                                           stream));
                    CHECK_HIP_ERROR(synchronize(hScaleB[i], dScaleB[i]));
                }
                else
                    CHECK_HIP_ERROR(synchronize(dScaleB[i], hScaleB[i], block_count));
            }

            if(arg.scaleC)
                CHECK_HIP_ERROR(synchronize(dScaleC[i], hScaleC[i]));

            if(arg.scaleD)
                CHECK_HIP_ERROR(synchronize(dScaleD[i], hScaleD[i]));

            if(arg.scaleE)
                CHECK_HIP_ERROR(synchronize(dScaleE[i], hScaleE[i]));

            //// copy data from CPU to device end
            if(size_D_copy[i])
            {
                // BLAS computes in place in D_gold, so seed beta*C using D's
                // layout even when C and D have different leading dimensions or strides.
                const size_t elementBytes = realDataTypeSize(To);
                std::memset(hD_gold[i].buf(), 0, hD_gold[i].getNumBytes());
                hipblaslt_copy_matrix(hC[i].as<char>(),
                                       hD_gold[i].as<char>(),
                                       M[i] * elementBytes,
                                       N[i],
                                       ldc[i] * elementBytes,
                                       ldd[i] * elementBytes,
                                       stride_c[i] * elementBytes,
                                       stride_d[i] * elementBytes,
                                       num_batches[i]);
                if(epilogue_on[i])
                    transform_buf(hD_gold[i], hD_gold_epl[i], To, Talpha);
            }
            if(epilogue_on[i])
            {
                EXPECT_HIPBLAS_STATUS(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE,
                                                    &(epilogue[i]),
                                                    sizeof(epilogue[i])),
                    HIPBLAS_STATUS_SUCCESS);
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG0_EXT,
                                                    &(act0[i]),
                                                    sizeof(act0[i])));
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG1_EXT,
                                                    &(act1[i]),
                                                    sizeof(act1[i])));
            }

            if(arg.use_e)
            {
                void* e_addr = dE[i].buf();
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
                                                    &e_addr,
                                                    sizeof(void*)));
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE,
                                                    &arg.aux_type,
                                                    sizeof(hipDataType)));
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    matmul[0][i], HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &lde[i], sizeof(int64_t)));
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE,
                                                    &stride_e[i],
                                                    sizeof(int64_t)));
            }

            if(arg.bias_vector)
            {
                const void* bias_addr;
                int32_t bias_stride = arg.bias_stride;
                EXPECT_HIPBLAS_STATUS(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                                    &arg.bias_type,
                                                    sizeof(hipDataType)),
                    HIPBLAS_STATUS_SUCCESS);
                bias_addr = dBias[i].buf();

                EXPECT_HIPBLAS_STATUS(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                    &bias_addr,
                                                    sizeof(void*)),
                    HIPBLAS_STATUS_SUCCESS);
                
                if(bias_stride > 0)
                    EXPECT_HIPBLAS_STATUS(
                        hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                        HIPBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE,
                                                        &bias_stride,
                                                        sizeof(bias_stride)),
                        HIPBLAS_STATUS_SUCCESS);
            }

            if(arg.scaleA != hipblaslt_scaling_format::none)
            {
                hipblasLtMatmulDescAttributes_t attr = HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER;

                void* scaleA_addr = (void*)(dScaleA[i].buf());
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    matmul[0][i], attr, &scaleA_addr, sizeof(void*)));

                hipblasLtMatmulMatrixScale_t mode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
                if(arg.scaleA == hipblaslt_scaling_format::Vector)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
                }
                // For MX format (SCALE_POINTER_BLOCK), set the scale mode
                // Set the row and col sizes of scale block for matrix A
                else if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
                }
                else if(arg.scaleA == hipblaslt_scaling_format::Block_16_UE8M0)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE8M0_EXT;
                }
                else if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE4M3)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE4M3_EXT;
                }
                else if(arg.scaleA == hipblaslt_scaling_format::Block_16_UE4M3)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                }
                else if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE5M3)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE5M3_EXT;
                }
                else if(arg.scaleA == hipblaslt_scaling_format::Block_16_UE5M3)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT;
                }
                else if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT;
                }
                else if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT;
                }
                else if(arg.scaleA == hipblaslt_scaling_format::Block_128_UE8M0)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT;
                }
                else if(arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_128_4_PAGE24_EXT)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT;
                }
                else if(isW4A16Scaling(arg.scaleA))
                {
                    // Client scale values match the public API enum.
                    mode = static_cast<hipblasLtMatmulMatrixScale_t>(arg.scaleA);
                    CHECK_HIPBLASLT_ERROR(
                        hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                        HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT,
                                                        &arg.int4_encoding,
                                                        sizeof(arg.int4_encoding)));
                }

                if(mode != HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)
                {
                    auto attr = HIPBLASLT_MATMUL_DESC_A_SCALE_MODE;
                    CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                        matmul[0][i], attr, &mode, sizeof(uint32_t)));
                }
            }

            if(arg.scaleB != hipblaslt_scaling_format::none)
            {
                hipblasLtMatmulDescAttributes_t attr = HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER;

                void* scaleB_addr = (void*)(dScaleB[i].buf());
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    matmul[0][i], attr, &scaleB_addr, sizeof(void*)));

                hipblasLtMatmulMatrixScale_t mode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
                if(arg.scaleB == hipblaslt_scaling_format::Vector)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
                }
                // For MX format (SCALE_POINTER_BLOCK), set the scale mode
                // Set the row and col sizes of scale block for matrix B
                else if(arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
                }
                else if(arg.scaleB == hipblaslt_scaling_format::Block_16_UE8M0)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE8M0_EXT;
                }
                else if(arg.scaleB == hipblaslt_scaling_format::Block_32_UE4M3)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE4M3_EXT;
                }
                else if(arg.scaleB == hipblaslt_scaling_format::Block_16_UE4M3)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                }
                else if(arg.scaleB == hipblaslt_scaling_format::Block_32_UE5M3)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE5M3_EXT;
                }
                else if(arg.scaleB == hipblaslt_scaling_format::Block_16_UE5M3)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT;
                }
                else if(arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT;
                }
                else if(arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT;
                }
                else if(arg.scaleB == hipblaslt_scaling_format::Block_128_UE8M0)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT;
                }
                else if(arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_128_4_PAGE24_EXT)
                {
                    mode = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT;
                }

                if(mode != HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)
                {
                    auto attr = HIPBLASLT_MATMUL_DESC_B_SCALE_MODE;
                    CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                        matmul[0][i], attr, &mode, sizeof(uint32_t)));
                }
            }

            if(arg.scaleC)
            {
                void* scaleC_addr = dScaleC[i].buf();
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_C_SCALE_POINTER,
                                                    &scaleC_addr,
                                                    sizeof(void*)));
            }

            if(arg.scaleD)
            {
                void* scaleD_addr = dScaleD[i].buf();
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                                                    &scaleD_addr,
                                                    sizeof(void*)));
            }

            if(arg.amaxD)
            {
                void* amaxD_addr = dAmaxD[i].buf();
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER,
                                                    &amaxD_addr,
                                                    sizeof(void*)));
            }

            if(arg.scaleE)
            {
                void* scaleE_addr = dScaleE[i].buf();
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    matmul[0][i],
                    HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER,
                    &scaleE_addr,
                    sizeof(void*)));
            }

            if(useDeviceAlpha)
            {
                hipblasLtPointerMode_t scale_mode
                    = arg.device_scalar_alpha
                          ? HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_SCALAR_BETA_HOST_EXT
                          : HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST;
                EXPECT_HIPBLAS_STATUS(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_POINTER_MODE,
                                                    &scale_mode,
                                                    sizeof(scale_mode)),
                    HIPBLAS_STATUS_SUCCESS);
            }
        }
        else
        {
            for(int batchCount = 0; batchCount < num_batches[i]; batchCount++)
            {
                hipblaslt_init_device(ABC_dims::C,
                                      arg.initialization,
                                      beta_isnan_type(arg, Talpha),
                                      dC[batchCount].buf(),
                                      M[i],
                                      N[i],
                                      ldc[i],
                                      To,
                                      stride_c[i],
                                      1,
                                      -1,
                                      batchCount);
                if(ucRows)
                {
                    auto fillA = transA == HIPBLAS_OP_N ? uniform_check_fill_rows_device
                                                        : uniform_check_fill_cols_device;
                    CHECK_HIP_ERROR(fillA(dA[batchCount].buf(),
                                          realDataTypeSize(TiA),
                                          A_row[i],
                                          A_col[i],
                                          do_swizzle_a ? A_row[i] : lda[i],
                                          0,
                                          1,
                                          hipStreamDefault));
                    CHECK_HIP_ERROR(uniform_check_fill_rows_device(dC[batchCount].buf(),
                                                                   realDataTypeSize(To),
                                                                   M[i],
                                                                   N[i],
                                                                   ldc[i],
                                                                   0,
                                                                   1,
                                                                   hipStreamDefault));
                }
                if(ucCols)
                {
                    auto fillB = transB == HIPBLAS_OP_N ? uniform_check_fill_cols_device
                                                        : uniform_check_fill_rows_device;
                    CHECK_HIP_ERROR(fillB(dB[batchCount].buf(),
                                          realDataTypeSize(TiB),
                                          B_row[i],
                                          B_col[i],
                                          do_swizzle_b ? B_row[i] : ldb[i],
                                          0,
                                          1,
                                          hipStreamDefault));
                    CHECK_HIP_ERROR(uniform_check_fill_cols_device(dC[batchCount].buf(),
                                                                   realDataTypeSize(To),
                                                                   M[i],
                                                                   N[i],
                                                                   ldc[i],
                                                                   0,
                                                                   1,
                                                                   hipStreamDefault));
                }
                // broadcast first block
                CHECK_HIP_ERROR(broadcast(dA[batchCount], block_count));
                CHECK_HIP_ERROR(broadcast(dB[batchCount], block_count));
                CHECK_HIP_ERROR(broadcast(dC[batchCount], block_count));

                if(arg.unit_check || arg.norm_check || arg.allclose_check || do_swizzle_a
                   || do_swizzle_b)
                {
                    CHECK_HIP_ERROR(synchronize(hA[batchCount],
                                                dA[batchCount],
                                                1,
                                                A_row[i],
                                                A_col[i],
                                                lda[i],
                                                realDataTypeSize(TiA),
                                                do_swizzle_a));
                    CHECK_HIP_ERROR(synchronize(hB[batchCount],
                                                dB[batchCount],
                                                1,
                                                B_row[i],
                                                B_col[i],
                                                ldb[i],
                                                realDataTypeSize(TiB),
                                                do_swizzle_b));
                    CHECK_HIP_ERROR(synchronize(hC[batchCount], dC[batchCount]));
                }
                if(arg.dump_matrix)
                {
                    hipblasltDispatchValuesToFile(transA,
                                                  TiA,
                                                  M[i],
                                                  K[i],
                                                  lda[i],
                                                  hA[batchCount].buf(),
                                                  "batch_" + std::to_string(i) + "_A_"
                                                      + std::to_string(batchCount) + "_input.txt");
                    hipblasltDispatchValuesToFile(transB,
                                                  TiB,
                                                  K[i],
                                                  N[i],
                                                  ldb[i],
                                                  hB[batchCount].buf(),
                                                  "batch_" + std::to_string(i) + "_B_"
                                                      + std::to_string(batchCount) + "_input.txt");
                    hipblasltDispatchValuesToFile(HIPBLAS_OP_N,
                                                  To,
                                                  M[i],
                                                  N[i],
                                                  ldc[i],
                                                  hC[batchCount].buf(),
                                                  "batch_" + std::to_string(i) + "_C_"
                                                      + std::to_string(batchCount) + "_input.txt");
                }
                if(do_swizzle_a && transformsSwizzledOperand(TiA, arg.order_a, M[i], K[i]))
                    transformSwizzledOperand(handle,
                                             stream,
                                             dA[batchCount],
                                             block_count,
                                             hA[batchCount],
                                             TiA,
                                             1,
                                             M[i],
                                             K[i],
                                             lda[i],
                                             arg.order_a);
                else if(do_swizzle_a)
                {
                    HipHostBuffer tmp(TiA, size_dA[i]);
                    CHECK_HOST_ALLOCATION(host_allocation_failure(tmp));
                    swizzle_operand(
                        tmp, hA[batchCount], TiA, arg, 1, M[i], K[i], lda[i], arg.order_a);
                    CHECK_HIP_ERROR(synchronize(dA[batchCount], tmp, block_count));
                }

                if(do_swizzle_b && transformsSwizzledOperand(TiB, arg.order_b, N[i], K[i]))
                    transformSwizzledOperand(handle,
                                             stream,
                                             dB[batchCount],
                                             block_count,
                                             hB[batchCount],
                                             TiB,
                                             1,
                                             N[i],
                                             K[i],
                                             ldb[i],
                                             arg.order_b);
                else if(do_swizzle_b)
                {
                    HipHostBuffer tmp(TiB, size_dB[i]);
                    CHECK_HOST_ALLOCATION(host_allocation_failure(tmp));
                    swizzle_operand(
                        tmp, hB[batchCount], TiB, arg, 1, N[i], K[i], ldb[i], arg.order_b);
                    CHECK_HIP_ERROR(synchronize(dB[batchCount], tmp, block_count));
                }
                //// copy data from CPU to device end
                if(size_D_copy[i])
                {
                    // Each pointer-array entry contains one matrix. Seed the
                    // in-place BLAS reference using D's leading dimension.
                    const size_t elementBytes = realDataTypeSize(To);
                    std::memset(hD_gold[batchCount].buf(), 0, hD_gold[batchCount].getNumBytes());
                    hipblaslt_copy_matrix(hC[batchCount].as<char>(),
                                          hD_gold[batchCount].as<char>(),
                                          M[i] * elementBytes,
                                          N[i],
                                          ldc[i] * elementBytes,
                                          ldd[i] * elementBytes);
                }
            }
            if(arg.scaleA == hipblaslt_scaling_format::Scalar)
            {
                if(arg.initialization == hipblaslt_initialization::maf1_0)
                    hipblaslt_init_constant(hScaleA[i].buf(), size_scaleAVec[i], Talpha, 0.5);
                else if(arg.norm_check)
                    hipblaslt_init_small(
                        hScaleA[i].buf(), size_scaleAVec[i], 1, size_scaleAVec[i], Talpha);
                else
                    hipblaslt_init(
                        hScaleA[i].buf(), size_scaleAVec[i], 1, size_scaleAVec[i], Talpha);
            }

            if(arg.scaleB == hipblaslt_scaling_format::Scalar)
            {
                if(arg.initialization == hipblaslt_initialization::maf1_0)
                    hipblaslt_init_constant(hScaleB[i].buf(), size_scaleBVec[i], Talpha, 0.5);
                else if(arg.norm_check)
                    hipblaslt_init_small(
                        hScaleB[i].buf(), size_scaleBVec[i], 1, size_scaleBVec[i], Talpha);
                else
                    hipblaslt_init(
                        hScaleB[i].buf(), size_scaleBVec[i], 1, size_scaleBVec[i], Talpha);
            }
            if(arg.scaleC)
            {
                if(To == HIP_R_8F_E4M3_FNUZ || To == HIP_R_8F_E5M2_FNUZ)
                {
                    hipblaslt_init_small(hScaleC[i].buf(), 1, 1, 1, Talpha);
                }
                else
                {
                    hipblaslt_init(hScaleC[i].buf(), 1, 1, 1, Talpha);
                }
            }

            if(arg.scaleD)
            {
                if(To == HIP_R_8F_E4M3_FNUZ || To == HIP_R_8F_E5M2_FNUZ)
                {
                    hipblaslt_init_small(hScaleD[i].buf(), 1, 1, 1, Talpha);
                }
                else
                {
                    hipblaslt_init(hScaleD[i].buf(), 1, 1, 1, Talpha);
                }
            }
            if(arg.scaleA == hipblaslt_scaling_format::Scalar)
            {
                if(arg.amaxScaleA && (arg.a_type == HIP_R_32F || arg.a_type == HIP_R_16F))
                {
                    CHECK_HIPBLASLT_ERROR(hipblasltExtAMax(arg.a_type,
                                                           HIP_R_32F,
                                                           dScaleA[i].buf(),
                                                           dA[i].buf(),
                                                           A_row[i],
                                                           A_col[i],
                                                           stream));

                    CHECK_HIP_ERROR(synchronize(hScaleA[i], dScaleA[i]));
                }
                else
                    CHECK_HIP_ERROR(synchronize(dScaleA[i], hScaleA[i], block_count));
            }

            if(arg.scaleB == hipblaslt_scaling_format::Scalar)
            {
                if(arg.amaxScaleB && (arg.b_type == HIP_R_32F || arg.b_type == HIP_R_16F))
                {
                    CHECK_HIPBLASLT_ERROR(hipblasltExtAMax(arg.b_type,
                                                           HIP_R_32F,
                                                           dScaleB[i].buf(),
                                                           dB[i].buf(),
                                                           B_row[i],
                                                           B_col[i],
                                                           stream));
                    CHECK_HIP_ERROR(synchronize(hScaleB[i], dScaleB[i]));
                }
                else
                    CHECK_HIP_ERROR(synchronize(dScaleB[i], hScaleB[i], block_count));
            }

            if(arg.scaleC)
                CHECK_HIP_ERROR(synchronize(dScaleC[i], hScaleC[i]));
            if(arg.scaleD)
                CHECK_HIP_ERROR(synchronize(dScaleD[i], hScaleD[i]));

            if(arg.device_scalar_alpha)
            {
                std::memcpy(
                    hScaleAlphaVec[i].buf(), &h_alpha[i], realDataTypeSize(Talpha));
                CHECK_HIP_ERROR(
                    synchronize(dScaleAlphaVec[i], hScaleAlphaVec[i], block_count));
                alpha_in[i] = dScaleAlphaVec[i].buf();
                set_computeInterface(h_alpha[i], 1.0, Tc, TiA);
            }
            else
                alpha_in[i] = &(h_alpha[i]);

            if(arg.scaleA == hipblaslt_scaling_format::Scalar)
            {
                hipblasLtMatmulDescAttributes_t attr        = HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER;
                void*                           scaleA_addr = (void*)(dScaleA[i].buf());
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    matmul[0][i], attr, &scaleA_addr, sizeof(void*)));
                hipblasLtMatmulMatrixScale_t mode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
                attr                              = HIPBLASLT_MATMUL_DESC_A_SCALE_MODE;
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i], attr, &mode, sizeof(uint32_t)));
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar)
            {
                hipblasLtMatmulDescAttributes_t attr        = HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER;
                void*                           scaleB_addr = (void*)(dScaleB[i].buf());
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    matmul[0][i], attr, &scaleB_addr, sizeof(void*)));
                hipblasLtMatmulMatrixScale_t mode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
                attr                              = HIPBLASLT_MATMUL_DESC_B_SCALE_MODE;
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i], attr, &mode, sizeof(uint32_t)));
            }
            if(arg.scaleC)
            {
                void* scaleC_addr = dScaleC[i].buf();
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_C_SCALE_POINTER,
                                                    &scaleC_addr,
                                                    sizeof(void*)));
            }
            if(arg.scaleD)
            {
                void* scaleD_addr = dScaleD[i].buf();
                CHECK_HIPBLASLT_ERROR(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                                                    &scaleD_addr,
                                                    sizeof(void*)));
            }

            if(arg.device_scalar_alpha)
            {
                hipblasLtPointerMode_t scale_mode
                    = HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_SCALAR_BETA_HOST_EXT;
                EXPECT_HIPBLAS_STATUS(
                    hipblasLtMatmulDescSetAttribute(matmul[0][i],
                                                    HIPBLASLT_MATMUL_DESC_POINTER_MODE,
                                                    &scale_mode,
                                                    sizeof(scale_mode)),
                    HIPBLAS_STATUS_SUCCESS);
            }
        }
        for(int32_t b = 1; b < matmul.size(); b++)
        {
            CHECK_HIPBLASLT_ERROR(
                hipblasLtMatmulDescCreate(&(matmul[b][i]), arg.compute_type, arg.scale_type));
            matmul_desc_owners.push_back({matmul[b][i], &hipblasLtMatmulDescDestroy});
            CHECK_HIPBLASLT_ERROR(hipblaslt_ext::copyMatmul(matmul[0][i], matmul[b][i]));

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatmulDescSetAttribute(matmul[b][i],
                                                HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT,
                                                &TciA,
                                                sizeof(void*)),
                HIPBLAS_STATUS_SUCCESS);

            EXPECT_HIPBLAS_STATUS(
                hipblasLtMatmulDescSetAttribute(matmul[b][i],
                                                HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT,
                                                &TciB,
                                                sizeof(void*)),
                HIPBLAS_STATUS_SUCCESS);

            // Forward CLI knobs from hipblaslt-bench into the matmul descriptor.
            {
                int32_t sm = hipblaslt_bench_options::sm_count_target();
                if(sm != 0)
                {
                    CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                        matmul[b][i],
                        HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
                        &sm,
                        sizeof(sm)));
                }
                int32_t dyn = hipblaslt_bench_options::streamk_tile_scheduling_mode();
                if(dyn >= 0)
                {
                    CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                        matmul[b][i],
                        HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                        &dyn,
                        sizeof(dyn)));
                }
            }

            if(batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                // Update bias, E
                if(arg.bias_vector)
                {
                    const void* bias_addr
                        = (const void*)(dBias[i].as<char>()
                                        + b * size_bias[i] * realDataTypeSize(Tbias));
                    EXPECT_HIPBLAS_STATUS(
                        hipblasLtMatmulDescSetAttribute(matmul[b][i],
                                                        HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                        &bias_addr,
                                                        sizeof(void*)),
                        HIPBLAS_STATUS_SUCCESS);
                }
                if(arg.use_e)
                {
                    void* e_addr
                        = (void*)(dE[i].as<char>() + b * size_E[i] * realDataTypeSize(Taux));
                    CHECK_HIPBLASLT_ERROR(
                        hipblasLtMatmulDescSetAttribute(matmul[b][i],
                                                        HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
                                                        &e_addr,
                                                        sizeof(void*)));
                }
            }
            if(arg.scaleA != hipblaslt_scaling_format::none)
            {
                hipblasLtMatmulDescAttributes_t attr = HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER;
                void* scaleA_addr = (void*)(dScaleA[i].as<char>() + b * size_scaleAVec[i]);
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    matmul[b][i], attr, &scaleA_addr, sizeof(void*)));
            }

            if(arg.scaleB != hipblaslt_scaling_format::none)
            {
                hipblasLtMatmulDescAttributes_t attr = HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER;
                void* scaleB_addr = (void*)(dScaleB[i].as<char>() + b * size_scaleBVec[i]);
                CHECK_HIPBLASLT_ERROR(hipblasLtMatmulDescSetAttribute(
                    matmul[b][i], attr, &scaleB_addr, sizeof(void*)));
            }
        }
    }

    // Nothing reads a released hC again, so hD_1 takes its place instead of adding to the peak.
    // This comes after the loop above because its allocation check scans every hC.
    if(batchMode == HIPBLASLT_BATCH_MODE_STRIDED)
    {
        for(int i = 0; i < gemm_count; i++)
        {
            if(hD_1_follows_hC(i))
                hC[i].release();
            hD_1.emplace_back(To, size_D_copy[i]);
            CHECK_HOST_ALLOCATION(host_allocation_failure(hD_1.back()));
        }
    }

    // set preference
    size_t                     max_workspace_size = arg.user_allocated_workspace;
    hipblaslt_local_preference pref;
    EXPECT_HIPBLAS_STATUS(
        hipblasLtMatmulPreferenceSetAttribute(pref,
                                              HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &max_workspace_size,
                                              sizeof(max_workspace_size)),
        HIPBLAS_STATUS_SUCCESS);

    // set workspace
    std::unique_ptr<device_vector<unsigned char>> dWorkspace;
    size_t                        workspace_size = 0;

    // set user args
    hipblaslt_ext::UserArguments* userArgs   = nullptr;
    hipblaslt_ext::UserArguments* d_userArgs = nullptr;

    // Get Heuristic results
    int32_t requestAlgoCount = arg.requested_solution_num < 0 ? HIPBLASLT_MAX_REQUESTED_SOLUTION_NUM
                                                              : arg.requested_solution_num;
    int     returnedAlgoCount = 0;
    std::vector<hipblasLtMatmulHeuristicResult_t> heuristicResult;
    std::vector<size_t>                           heuristicTuningIndex;
    std::unique_ptr<GroupedCApiProblem>           groupedC;

    // Cpp API
    hipblaslt_ext::GemmPreference gemmPref;
    gemmPref.setMaxWorkspaceBytes(max_workspace_size);
    std::vector<hipblaslt_ext::Gemm>                    gemmVec;
    std::vector<hipblaslt_ext::GroupedGemm>             groupedGemmVec;
    std::vector<std::vector<hipblaslt_ext::GemmInputs>> extinputs;

    //Updating the gemm_count for the below section of the code
    // as batch_count for reusing existing GroupedGEMM code for General Batched GEMM
    batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY ? gemm_count = arg.batch_count : gemm_count;
    // C to Cpp API for GG
    const auto groupedGemmBlockCount = do_grouped_gemm ? block_count : 0;
    std::vector<std::vector<void*>> da(groupedGemmBlockCount, std::vector<void*>(gemm_count));
    std::vector<std::vector<void*>> db(groupedGemmBlockCount, std::vector<void*>(gemm_count));
    std::vector<std::vector<void*>> dc(groupedGemmBlockCount, std::vector<void*>(gemm_count));
    std::vector<std::vector<void*>> dd(groupedGemmBlockCount, std::vector<void*>(gemm_count)); 

    std::vector<uint64_t*> dda, ddb, ddc, ddd;
    if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
    {
        for(int i = 0; i < block_count; i++)
        {
            uint64_t* ptr = nullptr;
            CHECK_HIP_ERROR(hipMalloc(&ptr, gemm_count * sizeof(uint64_t*)));
            dda.push_back(ptr);

            CHECK_HIP_ERROR(hipMalloc(&ptr, gemm_count * sizeof(uint64_t*)));
            ddb.push_back(ptr);

            CHECK_HIP_ERROR(hipMalloc(&ptr, gemm_count * sizeof(uint64_t*)));
            ddc.push_back(ptr);

            CHECK_HIP_ERROR(hipMalloc(&ptr, gemm_count * sizeof(uint64_t*)));
            ddd.push_back(ptr);
        }
    }

    for(int32_t b = 0; b < block_count; b++)
    {
        if(!do_grouped_gemm)
            gemmVec.push_back(hipblaslt_ext::Gemm(handle,
                                                  transA,
                                                  transB,
                                                  arg.a_type,
                                                  arg.b_type,
                                                  arg.c_type,
                                                  arg.d_type,
                                                  arg.compute_type));
        else
            groupedGemmVec.push_back(hipblaslt_ext::GroupedGemm(handle,
                                                                transA,
                                                                transB,
                                                                arg.a_type,
                                                                arg.b_type,
                                                                arg.c_type,
                                                                arg.d_type,
                                                                arg.compute_type));
    }

    std::vector<hipblaslt_ext::GemmEpilogue> extepilogue;
    hipblaslt_ext::GemmProblemType           extproblemtype;
    auto descriptorAlphaForBlock = [&](int32_t block) -> const void* {
        return arg.device_scalar_alpha
                   ? dScaleAlphaVec[0].as<char>()
                         + block * size_scaleAlphaVec[0] * realDataTypeSize(Talpha)
                   : alpha_in[0];
    };
    if(arg.use_ext_setproblem && batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
    {
        extinputs.resize(block_count, std::vector<hipblaslt_ext::GemmInputs>(gemm_count));
        extepilogue.resize(gemm_count);

        for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
        {
            auto  bias_type = HIPBLASLT_DATATYPE_INVALID;
            auto  aux_type  = HIPBLASLT_DATATYPE_INVALID;
            void* bias_addr = nullptr;
            for(int32_t b = 0; b < block_count; b++)
            {
                if(arg.bias_vector)
                {
                    bias_type = arg.bias_type;
                    bias_addr = (void*)(dBias[gemmIdx].as<char>()
                                        + b * size_bias[gemmIdx] * realDataTypeSize(bias_type));
                }
                if(arg.use_e)
                {
                    aux_type = arg.aux_type;
                }
                if(b == 0)
                {
                    extepilogue[gemmIdx].setMode(epilogue[gemmIdx]);
                    extepilogue[gemmIdx].setBiasDataType(bias_type);
                    extepilogue[gemmIdx].setAuxDataType(aux_type);
                    extepilogue[gemmIdx].setAuxLeadingDimension(lde[gemmIdx]);
                    extepilogue[gemmIdx].setAuxBatchStride(stride_e[gemmIdx]);
                    extepilogue[gemmIdx].setScalingAType(extMatrixScale(arg.scaleA));
                    extepilogue[gemmIdx].setScalingBType(extMatrixScale(arg.scaleB));
                }
                extinputs[b][gemmIdx].setA((void*)((dA[gemmIdx].as<char>())
                                                   + b * size_dA[gemmIdx] * realDataTypeSize(TiA)));
                extinputs[b][gemmIdx].setB((void*)((dB[gemmIdx].as<char>())
                                                   + b * size_dB[gemmIdx] * realDataTypeSize(TiB)));
                extinputs[b][gemmIdx].setC(
                    (void*)((dC[gemmIdx].as<char>()) + b * size_C[gemmIdx] * realDataTypeSize(To)));
                extinputs[b][gemmIdx].setD((void*)(((*dDp)[gemmIdx].as<char>())
                                                   + b * size_D[gemmIdx] * realDataTypeSize(To)));
                extinputs[b][gemmIdx].setAlpha(&h_alpha[gemmIdx]);
                extinputs[b][gemmIdx].setBeta(&h_beta[gemmIdx]);
                extinputs[b][gemmIdx].setBias(bias_addr);
                extinputs[b][gemmIdx].setScaleA(
                    arg.scaleA != hipblaslt_scaling_format::none
                        ? (void*)((dScaleA[gemmIdx].as<char>()) + b * size_scaleAVec[gemmIdx])
                        : nullptr);
                extinputs[b][gemmIdx].setScaleB(
                    arg.scaleB != hipblaslt_scaling_format::none
                        ? (void*)((dScaleB[gemmIdx].as<char>()) + b * size_scaleBVec[gemmIdx])
                        : nullptr);
                extinputs[b][gemmIdx].setScaleC(arg.scaleC ? dScaleC[gemmIdx].as<char>() : nullptr);
                extinputs[b][gemmIdx].setScaleD(arg.scaleD ? dScaleD[gemmIdx].as<char>() : nullptr);
                extinputs[b][gemmIdx].setScaleAux(arg.scaleE ? dScaleE[gemmIdx].as<char>()
                                                             : nullptr);
                extinputs[b][gemmIdx].setAmaxD(arg.amaxD ? dAmaxD[gemmIdx].as<char>() : nullptr);
                if(arg.use_e)
                    extinputs[b][gemmIdx].setAux(
                        (void*)((dE[gemmIdx].as<char>())
                                + b * size_E[gemmIdx] * realDataTypeSize(Taux)));
                if(arg.scaleAlpha_vector)
                    extinputs[b][gemmIdx].setScaleAlphaVec(
                        (void*)((dScaleAlphaVec[gemmIdx].as<char>())
                                + b * size_scaleAlphaVec[gemmIdx] * realDataTypeSize(Talpha)));
                else if(arg.device_scalar_alpha)
                    extinputs[b][gemmIdx].setScaleAlphaScalar(
                        (void*)((dScaleAlphaVec[gemmIdx].as<char>())
                                + b * size_scaleAlphaVec[gemmIdx] * realDataTypeSize(Talpha)));
            }
        }
        extproblemtype.setOpA(transA);
        extproblemtype.setOpB(transB);
        extproblemtype.setTypeA(arg.a_type);
        extproblemtype.setTypeB(arg.b_type);
        extproblemtype.setTypeC(arg.c_type);
        extproblemtype.setTypeD(arg.d_type);
        extproblemtype.setTypeCompute(arg.compute_type);
        if(isW4A16Scaling(arg.scaleA))
            extproblemtype.setInt4EncodingA(
                static_cast<hipblasLtInt4Encoding_t>(arg.int4_encoding));

        if(do_swizzle_a)
        {
            hipblasLtOrder_t orderA = swizzleOrder(TiA, arg.order_a);
            extproblemtype.setOrderA(orderA);
        }
        if(do_swizzle_b)
        {
            hipblasLtOrder_t orderB = swizzleOrder(TiB, arg.order_b);
            extproblemtype.setOrderB(orderB);
        }
    }
    else if(arg.grouped_gemm)
    {
        for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
        {
            for(int32_t b = 0; b < block_count; b++)
            {
                da[b][gemmIdx] = (void*)((dA[gemmIdx].as<char>())
                                         + b * size_dA[gemmIdx] * realDataTypeSize(TiA));
                db[b][gemmIdx] = (void*)((dB[gemmIdx].as<char>())
                                         + b * size_dB[gemmIdx] * realDataTypeSize(TiB));
                dc[b][gemmIdx] = (void*)((dC[gemmIdx].as<char>())
                                         + b * size_C[gemmIdx] * realDataTypeSize(To));
                dd[b][gemmIdx] = (void*)(((*dDp)[gemmIdx].as<char>())
                                         + b * size_D[gemmIdx] * realDataTypeSize(To));
            }
        }
    }
    else if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
    {
        std::vector<uint64_t*> da1(gemm_count), db1(gemm_count), dc1(gemm_count), dd1(gemm_count);
        for(int32_t b = 0; b < block_count; b++)
        {
            for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
            {
                da1[gemmIdx] = reinterpret_cast<uint64_t*>(
                    (dA[gemmIdx].as<char>()) + b * size_dA[0] * realDataTypeSize(TiA));
                db1[gemmIdx] = reinterpret_cast<uint64_t*>(
                    (dB[gemmIdx].as<char>()) + b * size_dB[0] * realDataTypeSize(TiB));
                dc1[gemmIdx] = reinterpret_cast<uint64_t*>(
                    (dC[gemmIdx].as<char>()) + b * size_C[0] * realDataTypeSize(To));
                dd1[gemmIdx] = reinterpret_cast<uint64_t*>(
                    (*dDp)[gemmIdx].as<char>() + b * size_D[0] * realDataTypeSize(To));
            }
            CHECK_HIP_ERROR(hipMemcpy(
                dda[b], da1.data(), gemm_count * sizeof(uint64_t*), hipMemcpyHostToDevice));
            CHECK_HIP_ERROR(hipMemcpy(
                ddb[b], db1.data(), gemm_count * sizeof(uint64_t*), hipMemcpyHostToDevice));
            CHECK_HIP_ERROR(hipMemcpy(
                ddc[b], dc1.data(), gemm_count * sizeof(uint64_t*), hipMemcpyHostToDevice));
            CHECK_HIP_ERROR(hipMemcpy(
                ddd[b], dd1.data(), gemm_count * sizeof(uint64_t*), hipMemcpyHostToDevice));
        }
    }

    hipblaslt_ext::GemmType gemmType = do_grouped_gemm
                                           ? hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM
                                           : hipblaslt_ext::GemmType::HIPBLASLT_GEMM;

    // Remove duplicate
    std::vector<uint32_t> gsu_vector;
    std::vector<uint32_t> wgm_vector;
    for(int32_t i = 0; i < MAX_SUPPORTED_NUM_PROBLEMS; i++)
    {
        if(arg.gsu_vector[i] == -1)
            break;
        gsu_vector.push_back(arg.gsu_vector[i]);
    }
    for(int32_t i = 0; i < MAX_SUPPORTED_NUM_PROBLEMS; i++)
    {
        if(arg.wgm_vector[i] == -1)
            break;
        wgm_vector.push_back(arg.wgm_vector[i]);
    }
    std::set<uint32_t> remove_duplicate(gsu_vector.begin(), gsu_vector.end());
    gsu_vector.assign(remove_duplicate.begin(), remove_duplicate.end());
    remove_duplicate = std::set<uint32_t>(wgm_vector.begin(), wgm_vector.end());
    wgm_vector.assign(remove_duplicate.begin(), remove_duplicate.end());
    std::vector<hipblaslt_ext::GemmTuning> tuningVec;
    if(arg.use_ext)
    {
        for(size_t wgm = 0; wgm < wgm_vector.size(); wgm++)
            for(size_t gsu = 0; gsu < gsu_vector.size(); gsu++)
            {
                hipblaslt_ext::GemmTuning tuning;
                tuning.setSplitK(gsu_vector[gsu]);
                tuning.setWgm(wgm_vector[wgm]);
                tuningVec.push_back(tuning);
            }
    }
    else
    {
        // C API does not support
        tuningVec.push_back(hipblaslt_ext::GemmTuning());
    }

    if(arg.algo_method == 2)
    {
        heuristicResult.clear();
        heuristicTuningIndex.clear();

        const bool indicesAreDiscovered = (arg.solution_index == -1);

        std::vector<int> validIndices;
        auto             discoverValidIndices = [&]() {
            std::vector<hipblasLtMatmulHeuristicResult_t> allAlgos;
            EXPECT_HIPBLAS_STATUS(hipblaslt_ext::getAllAlgos(handle,
                                                             gemmType,
                                                             transA,
                                                             transB,
                                                             arg.a_type,
                                                             arg.b_type,
                                                             arg.c_type,
                                                             arg.d_type,
                                                             arg.compute_type,
                                                             allAlgos),
                                  HIPBLAS_STATUS_SUCCESS);
            validIndices.reserve(allAlgos.size());
            for(auto& a : allAlgos)
            {
                validIndices.push_back(hipblaslt_ext::getIndexFromAlgo(a.algo));
            }
        };

        if(indicesAreDiscovered)
        {
            discoverValidIndices();
        }

        bool selectionWasAttempted = false;

        auto searchForSupportedAlgoViaIndexAPI = [&]() {
            constexpr size_t batchSize        = 100;
            size_t           batchStart       = 0;
            bool             explicitConsumed = false;

            auto nextBatchOfIndices = [&]() -> std::optional<std::vector<int>> {
                if(indicesAreDiscovered)
                {
                    if(batchStart >= validIndices.size())
                    {
                        return std::nullopt;
                    }
                    const size_t batchEnd
                        = std::min<size_t>(batchStart + batchSize, validIndices.size());
                    std::vector<int> batch(validIndices.begin() + batchStart,
                                           validIndices.begin() + batchEnd);
                    batchStart = batchEnd;
                    return batch;
                }
                if(explicitConsumed)
                {
                    return std::nullopt;
                }
                explicitConsumed = true;
                return std::vector<int>{arg.solution_index};
            };

            auto fetchAlgosForBatch
                = [&](std::vector<int>&                              batch,
                      std::vector<hipblasLtMatmulHeuristicResult_t>& candidates) {
                      candidates.clear();
                      const auto status
                          = hipblaslt_ext::getAlgosFromIndex(handle, batch, candidates);
                      if(indicesAreDiscovered)
                      {
                          EXPECT_HIPBLAS_STATUS(status, HIPBLAS_STATUS_SUCCESS);
                      }
                  };

            auto configureExtGemmForCurrentProblem = [&]() {
                if(arg.use_ext_setproblem)
                {
                    for(int32_t b = 0; b < block_count; b++)
                    {
                        CHECK_HIPBLASLT_ERROR(gemmVec[b].setProblem(M[0],
                                                                    N[0],
                                                                    K[0],
                                                                    num_batches[0],
                                                                    lda[0],
                                                                    ldb[0],
                                                                    ldc[0],
                                                                    ldd[0],
                                                                    stride_da[0],
                                                                    stride_db[0],
                                                                    stride_c[0],
                                                                    stride_d[0],
                                                                    extepilogue[0],
                                                                    extinputs[b][0],
                                                                    extproblemtype));
                    }
                    return;
                }
                for(int32_t b = 0; b < block_count; b++)
                {
                    CHECK_HIPBLASLT_ERROR(gemmVec[b].setProblem(
                        matmul[b][0],
                        descriptorAlphaForBlock(b),
                        (dA[0].as<char>()) + b * size_dA[0] * realDataTypeSize(TiA),
                        matA[0],
                        (dB[0].as<char>()) + b * size_dB[0] * realDataTypeSize(TiB),
                        matB[0],
                        &h_beta[0],
                        (dC[0].as<char>()) + b * size_C[0] * realDataTypeSize(To),
                        matC[0],
                        ((*dDp)[0].as<char>()) + b * size_D[0] * realDataTypeSize(To),
                        matD[0]));
                }
            };

            auto configureGroupedGemmForCurrentProblem = [&]() {
                if(arg.use_ext_setproblem)
                {
                    auto num_batches_64
                        = std::vector<int64_t>{num_batches.begin(), num_batches.end()};
                    for(int32_t b = 0; b < block_count; b++)
                    {
                        CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].setProblem(M,
                                                                           N,
                                                                           K,
                                                                           num_batches_64,
                                                                           lda,
                                                                           ldb,
                                                                           ldc,
                                                                           ldd,
                                                                           stride_da,
                                                                           stride_db,
                                                                           stride_c,
                                                                           stride_d,
                                                                           extepilogue,
                                                                           extinputs[b],
                                                                           extproblemtype));
                    }
                    return;
                }
                std::vector<void*> h_alpha_void, h_beta_void;
                for(size_t i = 0; i < h_alpha.size(); i++)
                {
                    h_alpha_void.push_back(&h_alpha[i]);
                    h_beta_void.push_back(&h_beta[i]);
                }
                for(int32_t b = 0; b < block_count; b++)
                {
                    if(arg.device_scalar_alpha)
                        for(size_t i = 0; i < h_alpha.size(); ++i)
                            h_alpha_void[i]
                                = static_cast<char*>(dScaleAlphaVec[i].buf())
                                  + b * size_scaleAlphaVec[i] * realDataTypeSize(Talpha);
                    CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].setProblem(matmul[b],
                                                                       h_alpha_void,
                                                                       da[b],
                                                                       matA,
                                                                       db[b],
                                                                       matB,
                                                                       h_beta_void,
                                                                       dc[b],
                                                                       matC,
                                                                       dd[b],
                                                                       matD));
                }
            };

            auto collectTuningsForFirstViableAlgo
                = [&](std::vector<hipblasLtMatmulHeuristicResult_t>& candidates,
                      auto&                                          gemmObject,
                      bool&                                          foundAlgo) {
                      foundAlgo = false;
                      for(int j = 0; j < returnedAlgoCount; j++)
                      {
                          for(size_t t = 0; t < tuningVec.size(); t++)
                          {
                              size_t tmpWorkspaceSize = 0;
                              if(gemmObject.isAlgoSupported(
                                     candidates[j].algo, tuningVec[t], tmpWorkspaceSize)
                                 != HIPBLAS_STATUS_SUCCESS)
                              {
                                  continue;
                              }
                              if(tmpWorkspaceSize > max_workspace_size)
                              {
                                  continue;
                              }
                              heuristicResult.push_back(candidates[j]);
                              heuristicTuningIndex.push_back(t);
                              workspace_size = std::max(workspace_size, tmpWorkspaceSize);
                              foundAlgo      = true;
                          }
                          CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
                          if(foundAlgo)
                          {
                              break;
                          }
                      }
                  };

            auto collectAllSupportedAlgosViaCAPI
                = [&](std::vector<hipblasLtMatmulHeuristicResult_t>& candidates,
                      bool&                                          foundAlgo) {
                      foundAlgo = false;
                      for(int j = 0; j < returnedAlgoCount; j++)
                      {
                          size_t tmpWorkspaceSize = 0;
                          if(hipblaslt_ext::matmulIsAlgoSupported(handle,
                                                                  matmul[0][0],
                                                                  alpha_in[0],
                                                                  matA[0],
                                                                  matB[0],
                                                                  &h_beta[0],
                                                                  matC[0],
                                                                  matD[0],
                                                                  candidates[j].algo,
                                                                  tmpWorkspaceSize)
                                 == HIPBLAS_STATUS_SUCCESS
                             && tmpWorkspaceSize <= max_workspace_size)
                          {
                              heuristicResult.push_back(candidates[j]);
                              heuristicTuningIndex.push_back(0);
                              workspace_size = std::max(workspace_size, tmpWorkspaceSize);
                              foundAlgo      = true;
                          }
                          CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
                      }
                  };

            auto trySelectFromBatch
                = [&](std::vector<hipblasLtMatmulHeuristicResult_t>& candidates,
                      bool&                                          foundAlgo) {
                      returnedAlgoCount = candidates.size();
                      foundAlgo         = false;
                      if(do_grouped_gemm)
                      {
                          configureGroupedGemmForCurrentProblem();
                          collectTuningsForFirstViableAlgo(
                              candidates, groupedGemmVec[0], foundAlgo);
                          return;
                      }
                      if(arg.use_ext && batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
                      {
                          configureExtGemmForCurrentProblem();
                          collectTuningsForFirstViableAlgo(candidates, gemmVec[0], foundAlgo);
                          return;
                      }
                      collectAllSupportedAlgosViaCAPI(candidates, foundAlgo);
                  };

            while(auto batch = nextBatchOfIndices())
            {
                std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
                fetchAlgosForBatch(*batch, candidates);
                if(candidates.empty())
                {
                    break;
                }
                selectionWasAttempted = true;
                bool foundAlgo        = false;
                trySelectFromBatch(candidates, foundAlgo);
                if(foundAlgo)
                {
                    break;
                }
            }
        };

        auto verifyMixedValidityContract = [&]() {
            auto verifyShape = [&](const char*             shapeName,
                                   const std::vector<int>& indices,
                                   hipblasStatus_t         expectedStatus,
                                   size_t                  expectedValidCount) {
                std::vector<hipblasLtMatmulHeuristicResult_t> mixedOut;
                std::vector<int>                              indicesCopy = indices;
                const auto                                    status
                    = hipblaslt_ext::getAlgosFromIndex(handle, indicesCopy, mixedOut);
                if(status != expectedStatus || mixedOut.size() != expectedValidCount)
                {
                    hipblaslt_cerr
                        << "verifyMixedValidityContract[" << shapeName
                        << "]: status=" << hipblas_status_to_string(status) << " (expected "
                        << hipblas_status_to_string(expectedStatus)
                        << "), mixedOut.size()=" << mixedOut.size() << " (expected "
                        << expectedValidCount << ")" << std::endl;
                }
                EXPECT_HIPBLAS_STATUS(status, expectedStatus);
#ifdef GOOGLE_TEST
                EXPECT_EQ(mixedOut.size(), expectedValidCount) << "shape: " << shapeName;
#endif
            };

            const size_t numValid = validIndices.size();

            {
                std::vector<int> shape = validIndices;
                shape.push_back(std::numeric_limits<int>::max());
                verifyShape("trailing-invalid", shape, HIPBLAS_STATUS_INVALID_VALUE, numValid);
            }
            {
                std::vector<int> shape = validIndices;
                shape.insert(shape.begin() + (numValid / 2),
                             std::numeric_limits<int>::max());
                verifyShape("middle-invalid", shape, HIPBLAS_STATUS_INVALID_VALUE, numValid);
            }
            {
                std::vector<int> shape = validIndices;
                std::reverse(shape.begin(), shape.end());
                verifyShape("reversed", shape, HIPBLAS_STATUS_SUCCESS, numValid);
            }
            {
                std::vector<int> shape;
                shape.reserve(2 * numValid);
                for(int idx : validIndices)
                {
                    shape.push_back(idx);
                    shape.push_back(idx);
                }
                verifyShape("duplicated", shape, HIPBLAS_STATUS_SUCCESS, 2 * numValid);
            }
            {
                verifyShape("empty", {}, HIPBLAS_STATUS_SUCCESS, 0);
            }
            {
                // INT_MIN is avoided here because under HIPBLASLT_USE_ROCROLLER negative
                // indices route to a different (rocroller) code path; two large positive
                // out-of-range values pin the all-miss return in both build configs.
                const std::vector<int> shape{std::numeric_limits<int>::max(),
                                             std::numeric_limits<int>::max() - 1};
                verifyShape("all-invalid", shape, HIPBLAS_STATUS_INVALID_VALUE, 0);
            }
        };

        searchForSupportedAlgoViaIndexAPI();

        if(!indicesAreDiscovered)
        {
            if(!selectionWasAttempted)
            {
                hipblaslt_cerr
                    << "MatmulAlgoIndex: explicit solution_index=" << arg.solution_index
                    << " returned no candidates from getAlgosFromIndex() (M=" << M[0]
                    << " N=" << N[0] << " K=" << K[0] << " batch=" << num_batches[0]
                    << " transA=" << arg.transA << " transB=" << arg.transB
                    << " a=" << hip_datatype_to_string(arg.a_type)
                    << " b=" << hip_datatype_to_string(arg.b_type)
                    << " c=" << hip_datatype_to_string(arg.c_type)
                    << " d=" << hip_datatype_to_string(arg.d_type)
                    << " compute=" << hipblas_computetype_to_string(arg.compute_type) << ")"
                    << std::endl;
                CHECK_SOLUTION_FOUND(0);
            }
            else
            {
                CHECK_SOLUTION_FOUND(heuristicResult.size());
            }
        }
        else if(!validIndices.empty())
        {
            if(heuristicResult.empty())
            {
                hipblaslt_cerr
                    << "MatmulAlgoIndex: " << validIndices.size()
                    << " algo indices discovered via getAllAlgos() but none produced a "
                       "viable algo+tuning under the workspace budget (M="
                    << M[0] << " N=" << N[0] << " K=" << K[0]
                    << " batch=" << num_batches[0] << " transA=" << arg.transA
                    << " transB=" << arg.transB
                    << " a=" << hip_datatype_to_string(arg.a_type)
                    << " b=" << hip_datatype_to_string(arg.b_type)
                    << " c=" << hip_datatype_to_string(arg.c_type)
                    << " d=" << hip_datatype_to_string(arg.d_type)
                    << " compute=" << hipblas_computetype_to_string(arg.compute_type) << ")"
                    << std::endl;
                CHECK_SOLUTION_FOUND(0);
            }
            verifyMixedValidityContract();
        }
    }
    else if(arg.algo_method == 1)
    {
        std::vector<hipblasLtMatmulHeuristicResult_t> tmpAlgo;
        EXPECT_HIPBLAS_STATUS(hipblaslt_ext::getAllAlgos(handle,
                                                         gemmType,
                                                         transA,
                                                         transB,
                                                         arg.a_type,
                                                         arg.b_type,
                                                         arg.c_type,
                                                         arg.d_type,
                                                         arg.compute_type,
                                                         tmpAlgo),
                              HIPBLAS_STATUS_SUCCESS);
        returnedAlgoCount = tmpAlgo.size();
        heuristicResult.clear();
        heuristicTuningIndex.clear();
        int requestCount = 0;
        if(!do_grouped_gemm)
        {
            if(arg.use_ext && batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                if(arg.use_ext_setproblem)
                {
                    for(int32_t b = 0; b < block_count; b++)
                        CHECK_HIPBLASLT_ERROR(gemmVec[b].setProblem(M[0],
                                                                    N[0],
                                                                    K[0],
                                                                    num_batches[0],
                                                                    lda[0],
                                                                    ldb[0],
                                                                    ldc[0],
                                                                    ldd[0],
                                                                    stride_da[0],
                                                                    stride_db[0],
                                                                    stride_c[0],
                                                                    stride_d[0],
                                                                    extepilogue[0],
                                                                    extinputs[b][0],
                                                                    extproblemtype));
                }
                else
                {
                    for(int32_t b = 0; b < block_count; b++)
                        CHECK_HIPBLASLT_ERROR(gemmVec[b].setProblem(
                            matmul[b][0],
                            descriptorAlphaForBlock(b),
                            (dA[0].as<char>()) + b * size_dA[0] * realDataTypeSize(TiA),
                            matA[0],
                            (dB[0].as<char>()) + b * size_dB[0] * realDataTypeSize(TiB),
                            matB[0],
                            &h_beta[0],
                            (dC[0].as<char>()) + b * size_C[0] * realDataTypeSize(To),
                            matC[0],
                            ((*dDp)[0].as<char>()) + b * size_D[0] * realDataTypeSize(To),
                            matD[0]));
                }
                for(int j = 0; j < returnedAlgoCount; j++)
                {
                    int addRequest = 0;
                    for(size_t t = 0; t < tuningVec.size(); t++)
                    {
                        size_t tmpWorkspaceSize = 0;
                        if(gemmVec[0].isAlgoSupported(
                               tmpAlgo[j].algo, tuningVec[t], tmpWorkspaceSize)
                           == HIPBLAS_STATUS_SUCCESS)
                        {
                            if(tmpWorkspaceSize <= max_workspace_size)
                            {
                                addRequest = 1;
                                heuristicResult.push_back(tmpAlgo[j]);
                                heuristicTuningIndex.push_back(t);
                                workspace_size = std::max(workspace_size, tmpWorkspaceSize);
                            }
                        }
                    }
                    CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
                    requestCount += addRequest;
                    if(requestCount >= requestAlgoCount)
                    {
                        break;
                    }
                }
            }
            else
            {
                for(int j = 0; j < returnedAlgoCount; j++)
                {
                    int addRequest = 0;
                    for(size_t t = 0; t < 1; t++) // C API not supported yet
                    {
                        size_t tmpWorkspaceSize             = 0;
                        tmpAlgo[j].algo.max_workspace_bytes = max_workspace_size;
                        if(hipblaslt_ext::matmulIsAlgoSupported(handle,
                                                                matmul[0][0],
                                                                alpha_in[0],
                                                                matA[0],
                                                                matB[0],
                                                                &h_beta[0],
                                                                matC[0],
                                                                matD[0],
                                                                tmpAlgo[j].algo,
                                                                tmpWorkspaceSize)
                           == HIPBLAS_STATUS_SUCCESS)
                        {
                            if(tmpWorkspaceSize <= max_workspace_size)
                            {
                                addRequest = 1;
                                heuristicResult.push_back(tmpAlgo[j]);
                                heuristicTuningIndex.push_back(t);
                                workspace_size = std::max(workspace_size, tmpWorkspaceSize);
                            }
                        }
                    }
                    CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
                    requestCount += addRequest;
                    if(requestCount >= requestAlgoCount)
                    {
                        break;
                    }
                }
            }
        }
        else
        {
            if(arg.use_ext_setproblem)
            {
                auto num_batches_64 = std::vector<int64_t>{num_batches.begin(), num_batches.end()};
                for(int32_t b = 0; b < block_count; b++)
                    CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].setProblem(M,
                                                                       N,
                                                                       K,
                                                                       num_batches_64,
                                                                       lda,
                                                                       ldb,
                                                                       ldc,
                                                                       ldd,
                                                                       stride_da,
                                                                       stride_db,
                                                                       stride_c,
                                                                       stride_d,
                                                                       extepilogue,
                                                                       extinputs[b],
                                                                       extproblemtype));
            }
            else
            {
                std::vector<void*> h_alpha_void, h_beta_void;
                for(size_t i = 0; i < h_alpha.size(); i++)
                {
                    h_alpha_void.push_back(&h_alpha[i]);
                    h_beta_void.push_back(&h_beta[i]);
                }

                for(int32_t b = 0; b < block_count; b++)
                {
                    if(arg.device_scalar_alpha)
                        for(size_t i = 0; i < h_alpha.size(); ++i)
                            h_alpha_void[i]
                                = static_cast<char*>(dScaleAlphaVec[i].buf())
                                  + b * size_scaleAlphaVec[i] * realDataTypeSize(Talpha);
                    CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].setProblem(matmul[b],
                                                                       h_alpha_void,
                                                                       da[b],
                                                                       matA,
                                                                       db[b],
                                                                       matB,
                                                                       h_beta_void,
                                                                       dc[b],
                                                                       matC,
                                                                       dd[b],
                                                                       matD));
                }
            }

            for(int j = 0; j < returnedAlgoCount; j++)
            {
                int    addRequest       = 0;
                size_t tmpWorkspaceSize = 0;
                for(size_t t = 0; t < tuningVec.size(); t++)
                {
                    if(groupedGemmVec[0].isAlgoSupported(
                           tmpAlgo[j].algo, tuningVec[t], tmpWorkspaceSize)
                       == HIPBLAS_STATUS_SUCCESS)
                    {
                        if(tmpWorkspaceSize <= max_workspace_size)
                        {
                            addRequest = 1;
                            heuristicResult.push_back(tmpAlgo[j]);
                            heuristicTuningIndex.push_back(t);
                            workspace_size = std::max(workspace_size, tmpWorkspaceSize);
                        }
                    }
                }
                CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
                requestCount += addRequest;
                if(requestCount >= requestAlgoCount)
                {
                    break;
                }
            }
        }
    }
    else
    {
        std::vector<hipblasLtMatmulHeuristicResult_t> tmpAlgo;

        if(!do_grouped_gemm)
        {
            if(partitioned)
            {
                // The epilogue and its tensors, as the extension Gemm path sets them; the device
                // alpha goes in as scaleAlphaVec (or the scalar), with the host alpha at 1.
                using X = PartitionedExtras;
                hipblaslt_ext::GemmEpilogue partEpilogue;
                PartitionedExtras           extras;
                auto                        put = [&](int t, std::vector<HipDeviceBuffer>& v) {
                    if(!v.empty())
                    {
                        extras.ptr[t]   = v[0].buf();
                        extras.bytes[t] = v[0].getNumBytes();
                    }
                };
                partEpilogue.setMode(epilogue[0]);
                partEpilogue.setAct0(act0[0]);
                partEpilogue.setAct1(act1[0]);
                if(arg.bias_vector)
                {
                    partEpilogue.setBiasDataType(arg.bias_type);
                    put(X::Bias, dBias);
                    extras.biasOut  = arg.gradient;
                    extras.biasElem = realDataTypeSize(Tbias);
                }
                if(arg.use_e)
                {
                    partEpilogue.setAuxDataType(arg.aux_type);
                    partEpilogue.setAuxLeadingDimension(lde[0]);
                    partEpilogue.setAuxBatchStride(stride_e[0]);
                    put(X::Aux, dE);
                    extras.auxOut  = !arg.gradient;
                    extras.auxElem = realDataTypeSize(Taux);
                    extras.lde     = lde[0];
                    extras.strideE = stride_e[0] != 0 ? stride_e[0] : lde[0] * N[0];
                }
                partEpilogue.setScalingAType(extMatrixScale(arg.scaleA));
                partEpilogue.setScalingBType(extMatrixScale(arg.scaleB));
                if(arg.scaleA != hipblaslt_scaling_format::none)
                    put(X::ScaleA, dScaleA);
                if(arg.scaleB != hipblaslt_scaling_format::none)
                    put(X::ScaleB, dScaleB);
                if(arg.scaleC)
                    put(X::ScaleC, dScaleC);
                if(arg.scaleD)
                    put(X::ScaleD, dScaleD);
                if(useDeviceAlpha)
                    put(X::AlphaVec, dScaleAlphaVec);
                extras.alphaScalar = arg.device_scalar_alpha;
                if(arg.amaxD)
                    put(X::AmaxD, dAmaxD);
                extras.amaxType = Talpha; // f32 or f64 (partitioned_unsupported_reason)
                const hipblasStatus_t partStatus
                    = partitionedRun->setProblem(M[0],
                                                 N[0],
                                                 K[0],
                                                 num_batches[0],
                                                 lda[0],
                                                 ldb[0],
                                                 ldc[0],
                                                 ldd[0],
                                                 stride_da[0],
                                                 stride_db[0],
                                                 stride_c[0],
                                                 stride_d[0],
                                                 dA[0].buf(),
                                                 dB[0].buf(),
                                                 dC[0].buf(),
                                                 (*dDp)[0].buf(),
                                                 dA[0].getNumBytes(),
                                                 dB[0].getNumBytes(),
                                                 dC[0].getNumBytes(),
                                                 (*dDp)[0].getNumBytes(),
                                                 &h_alpha[0],
                                                 &h_beta[0],
                                                 partEpilogue,
                                                 extras);
                // A combination PartitionedGemm cannot slice (the reason is in the error log).
                if(partStatus == HIPBLAS_STATUS_NOT_SUPPORTED)
                {
#ifdef GOOGLE_TEST
                    GTEST_SKIP() << "PartitionedGemm does not support this split of the problem";
#else
                    hipblaslt_cout << "Skipping partitions: PartitionedGemm does not support this"
                                      " split of the problem (see the error log)"
                                   << std::endl;
                    return;
#endif
                }
                CHECK_HIPBLASLT_ERROR(partStatus);
                CHECK_HIPBLASLT_ERROR(
                    partitionedRun->algoGetHeuristic(requestAlgoCount, gemmPref, tmpAlgo));
                heuristicResult.clear();
                heuristicTuningIndex.clear();
                for(int j = 0; j < tmpAlgo.size(); j++)
                {
                    size_t tmpWorkspaceSize = 0;
                    if(partitionedRun->isAlgoSupported(tmpAlgo[j].algo, tmpWorkspaceSize)
                       == HIPBLAS_STATUS_SUCCESS)
                    {
                        if(tmpWorkspaceSize <= max_workspace_size)
                        {
                            heuristicResult.push_back(tmpAlgo[j]);
                            heuristicTuningIndex.push_back(0);
                            workspace_size = std::max(workspace_size, tmpWorkspaceSize);
                        }
                    }
                    CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
                }
                returnedAlgoCount = heuristicResult.size();
            }
            else if(arg.use_ext && batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                if(arg.use_ext_setproblem)
                {
                    for(int32_t b = 0; b < block_count; b++)
                        CHECK_HIPBLASLT_ERROR(gemmVec[b].setProblem(M[0],
                                                                    N[0],
                                                                    K[0],
                                                                    num_batches[0],
                                                                    lda[0],
                                                                    ldb[0],
                                                                    ldc[0],
                                                                    ldd[0],
                                                                    stride_da[0],
                                                                    stride_db[0],
                                                                    stride_c[0],
                                                                    stride_d[0],
                                                                    extepilogue[0],
                                                                    extinputs[b][0],
                                                                    extproblemtype));
                }
                else
                {
                    for(int32_t b = 0; b < block_count; b++)
                        CHECK_HIPBLASLT_ERROR(gemmVec[b].setProblem(
                            matmul[b][0],
                            descriptorAlphaForBlock(b),
                            (dA[0].as<char>()) + b * size_dA[0] * realDataTypeSize(TiA),
                            matA[0],
                            (dB[0].as<char>()) + b * size_dB[0] * realDataTypeSize(TiB),
                            matB[0],
                            &h_beta[0],
                            (dC[0].as<char>()) + b * size_C[0] * realDataTypeSize(To),
                            matC[0],
                            ((*dDp)[0].as<char>()) + b * size_D[0] * realDataTypeSize(To),
                            matD[0]));
                }
                CHECK_HIPBLASLT_ERROR(
                    gemmVec[0].algoGetHeuristic(requestAlgoCount, gemmPref, tmpAlgo));
                heuristicResult.clear();
                heuristicTuningIndex.clear();
                for(int j = 0; j < tmpAlgo.size(); j++)
                {
                    for(size_t t = 0; t < tuningVec.size(); t++)
                    {
                        size_t tmpWorkspaceSize = 0;
                        if(gemmVec[0].isAlgoSupported(
                               tmpAlgo[j].algo, tuningVec[t], tmpWorkspaceSize)
                           == HIPBLAS_STATUS_SUCCESS)
                        {
                            if(tmpWorkspaceSize <= max_workspace_size)
                            {
                                heuristicResult.push_back(tmpAlgo[j]);
                                heuristicTuningIndex.push_back(t);
                                workspace_size = std::max(workspace_size, tmpWorkspaceSize);
                            }
                        }
                    }
                    CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
                }
                returnedAlgoCount = heuristicResult.size();
            }
            else
            {

                std::vector<hipblasLtMatmulHeuristicResult_t> tmpAlgo(requestAlgoCount);
                EXPECT_HIPBLAS_STATUS((hipblasLtMatmulAlgoGetHeuristic(handle,
                                                                       matmul[0][0],
                                                                       matA[0],
                                                                       matB[0],
                                                                       matC[0],
                                                                       matD[0],
                                                                       pref,
                                                                       requestAlgoCount,
                                                                       tmpAlgo.data(),
                                                                       &returnedAlgoCount)),
                                      HIPBLAS_STATUS_SUCCESS);
                heuristicResult.clear();
                for(int32_t i = 0; i < returnedAlgoCount; i++)
                {
                    heuristicResult.push_back(tmpAlgo[i]);
                }
                heuristicTuningIndex.resize(heuristicResult.size(), 0); // C API not supported yet
            }

            for(int i = 0; i < returnedAlgoCount; i++)
                workspace_size = std::max(workspace_size, heuristicResult[i].workspaceSize);
            CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
        }
        else if(arg.api_method == kApiMethodGroupedC)
        {
            const bool                      mx = arg.scaleA != hipblaslt_scaling_format::none;
            std::vector<std::vector<void*>> sa(mx ? block_count : 0,
                                               std::vector<void*>(gemm_count));
            std::vector<std::vector<void*>> sb(sa);
            for(int32_t b = 0; b < int32_t(sa.size()); b++)
                for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
                {
                    sa[b][gemmIdx] = dScaleA[gemmIdx].as<char>() + b * size_scaleAVec[gemmIdx];
                    sb[b][gemmIdx] = dScaleB[gemmIdx].as<char>() + b * size_scaleBVec[gemmIdx];
                }
            groupedC = std::make_unique<GroupedCApiProblem>(handle,
                                                            arg,
                                                            transA,
                                                            transB,
                                                            M,
                                                            N,
                                                            K,
                                                            lda,
                                                            ldb,
                                                            ldc,
                                                            ldd,
                                                            da,
                                                            db,
                                                            dc,
                                                            dd,
                                                            sa,
                                                            sb,
                                                            max_workspace_size);
            EXPECT_HIPBLAS_STATUS(groupedC->status(), HIPBLAS_STATUS_SUCCESS);
            EXPECT_HIPBLAS_STATUS(groupedC->heuristic(requestAlgoCount, heuristicResult),
                                  HIPBLAS_STATUS_SUCCESS);
            heuristicTuningIndex.assign(heuristicResult.size(), 0);
            for(auto& result : heuristicResult)
                workspace_size = std::max(workspace_size, result.workspaceSize);
            CHECK_RETURNED_WORKSPACE_SIZE(workspace_size, max_workspace_size);
        }
        else
        {
            if(arg.use_ext_setproblem)
            {
                auto num_batches_64 = std::vector<int64_t>{num_batches.begin(), num_batches.end()};
                for(int32_t b = 0; b < block_count; b++)
                    CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].setProblem(M,
                                                                       N,
                                                                       K,
                                                                       num_batches_64,
                                                                       lda,
                                                                       ldb,
                                                                       ldc,
                                                                       ldd,
                                                                       stride_da,
                                                                       stride_db,
                                                                       stride_c,
                                                                       stride_d,
                                                                       extepilogue,
                                                                       extinputs[b],
                                                                       extproblemtype));
            }
            else
            {
                std::vector<void*> h_alpha_void, h_beta_void;
                for(size_t i = 0; i < h_alpha.size(); i++)
                {
                    h_alpha_void.push_back(&h_alpha[i]);
                    h_beta_void.push_back(&h_beta[i]);
                }
                for(int32_t b = 0; b < block_count; b++)
                {
                    if(arg.device_scalar_alpha)
                        for(size_t i = 0; i < h_alpha.size(); ++i)
                            h_alpha_void[i]
                                = static_cast<char*>(dScaleAlphaVec[i].buf())
                                  + b * size_scaleAlphaVec[i] * realDataTypeSize(Talpha);
                    CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].setProblem(matmul[b],
                                                                       h_alpha_void,
                                                                       da[b],
                                                                       matA,
                                                                       db[b],
                                                                       matB,
                                                                       h_beta_void,
                                                                       dc[b],
                                                                       matC,
                                                                       dd[b],
                                                                       matD));
                }
            }

            CHECK_HIPBLASLT_ERROR(
                groupedGemmVec[0].algoGetHeuristic(requestAlgoCount, gemmPref, tmpAlgo));
            heuristicResult.clear();
            heuristicTuningIndex.clear();
            for(int j = 0; j < tmpAlgo.size(); j++)
            {
                for(size_t t = 0; t < tuningVec.size(); t++)
                {
                    size_t tmpWorkspaceSize = 0;
                    if(groupedGemmVec[0].isAlgoSupported(
                           tmpAlgo[j].algo, tuningVec[t], tmpWorkspaceSize)
                       == HIPBLAS_STATUS_SUCCESS)
                    {
                        heuristicResult.push_back(tmpAlgo[j]);
                        heuristicTuningIndex.push_back(t);
                    }
                }
            }
            workspace_size = max_workspace_size;
        }
    }

    returnedAlgoCount = heuristicResult.size();

    // A size-threshold sweep may reach shapes the library declines; that is a correct answer.
    // On a chip a case names in require_solution_chip_ids, a solution must exist.
    bool requireSolution = false;
    if(arg.require_solution_chip_ids[0] != 0)
    {
        int device = 0;
        int chipId = 0;
        if(hipGetDevice(&device) == hipSuccess
           && hipDeviceGetAttribute(&chipId, hipDeviceAttributePciChipId, device) == hipSuccess
           && chipId != 0)
            requireSolution = std::find(std::begin(arg.require_solution_chip_ids),
                                        std::end(arg.require_solution_chip_ids),
                                        chipId)
                              != std::end(arg.require_solution_chip_ids);
    }
    if(arg.allow_no_solution && !requireSolution && returnedAlgoCount == 0)
    {
#ifdef GOOGLE_TEST
        GTEST_SKIP() << "the library offers no solution for this shape";
#else
        hipblaslt_cout << "the library offers no solution for this shape" << std::endl;
        return;
#endif
    }
    CHECK_SOLUTION_FOUND(returnedAlgoCount);

    // A Stream-K case that got no Stream-K kernel (TileProcessingStrategy StreamK, "TPSSK" in the
    // kernel name) would pass while testing none.
    if(arg.requires_streamk)
    {
        bool streamk = false;
        for(auto& r : heuristicResult)
            streamk |= hipblaslt_ext::getKernelNameFromAlgo(handle, r.algo).find("_TPSSK_")
                       != std::string::npos;
        if(!streamk)
        {
            const std::string why = "none of the " + std::to_string(heuristicResult.size())
                                    + " solutions for this case is a Stream-K kernel";
#ifdef GOOGLE_TEST
            GTEST_SKIP() << why;
#else
            hipblaslt_cout << why << std::endl;
            return;
#endif
        }
    }

    if(arg.skip_launch_solution >= int64_t(heuristicResult.size()))
    {
        const std::string why = "skip_launch_solution " + std::to_string(arg.skip_launch_solution)
                                + " needs at least " + std::to_string(arg.skip_launch_solution + 1)
                                + " solutions, and this case has "
                                + std::to_string(heuristicResult.size());
#ifdef GOOGLE_TEST
        GTEST_SKIP() << why;
#else
        hipblaslt_cout << why << std::endl;
        return;
#endif
    }

    // A placed workspace replaces the normal one, which placement runs never use: placement
    // requires fast_check, and fast_check refuses timing runs.
    const bool placeWorkspace = !strcmp(arg.placement, "workspace");
    dWorkspace                = std::make_unique<device_vector<unsigned char>>(
        placeWorkspace ? 0 : workspace_size * block_count, 1, HMM);
    CHECK_DEVICE_ALLOCATION(dWorkspace->memcheck());

    // One initialize and one run of candidate `sol` on rotation block `b`, whichever API
    // launches the problem: a Gemm, or the PartitionedGemm of --partitions.
    auto initializeCandidate = [&](int32_t b, size_t sol, void* workspace) {
        if(partitioned)
        {
            CHECK_HIPBLASLT_ERROR(
                partitionedRun->initialize(heuristicResult[sol].algo, workspace, workspace_size));
            return;
        }
        gemmVec[b].setMaxWorkspaceBytes(workspace_size);
        CHECK_HIPBLASLT_ERROR(gemmVec[b].initialize(
            heuristicResult[sol].algo, tuningVec[heuristicTuningIndex[sol]], workspace));
    };
    auto runCandidate = [&](int32_t b) {
        if(partitioned)
            CHECK_HIPBLASLT_ERROR(partitionedRun->run());
        else
            CHECK_HIPBLASLT_ERROR(gemmVec[b].run(stream));
    };

    // The workspace the checked solutions use. A placed workspace moves for each solution, so
    // that solution's own workspace straddles the 4 GiB boundary.
    std::unique_ptr<PlacedRegion> placedWorkspace;
    void*                         workspacePtr   = static_cast<unsigned char*>(*dWorkspace);
    size_t                        workspaceBytes = workspace_size;
    if(placeWorkspace)
    {
        std::string why;
        bool        unsupported = false;
        // Whether any solution needs a workspace depends on the library and GPU, so a run with
        // none has nothing to place: a skip, not a failure.
        if(workspace_size == 0)
        {
            why         = "no solution here uses a workspace, so there is nothing to place";
            unsupported = true;
        }
        else
            // Twice the workspace (plus room for the boundary to land on a mapping granule), so
            // that each solution's start can sit below the boundary with the whole workspace
            // size, which any solution may use, still mapped after it.
            placedWorkspace = PlacedRegion::create(2 * workspace_size + (size_t(4) << 20),
                                                   size_t(arg.placement_offset),
                                                   HIP_R_8I,
                                                   &why,
                                                   &unsupported);
        CHECK_PLACEMENT(placedWorkspace != nullptr, unsupported, why);
        workspacePtr = placedWorkspace->ptr();
    }

    if(arg.use_user_args)
    {
        CHECK_HIP_ERROR(
            hipHostMalloc(&userArgs, gemm_count * sizeof(hipblaslt_ext::UserArguments)));
        CHECK_HIP_ERROR(hipMalloc(&d_userArgs,
                                  block_count * gemm_count * sizeof(hipblaslt_ext::UserArguments)));
    }

    auto ptrs = benchmark_allocation();

    if(arg.adaptive)
    {
        hipblaslt_bench::TimingConfig cfg;
        cfg.warmup_time         = arg.warmup_time;
        cfg.sample_time         = arg.sample_time;
        cfg.measure_time        = arg.measure_time;
        cfg.max_measure_time    = arg.max_measure_time;
        cfg.min_iters           = arg.min_iters;
        cfg.max_iters           = arg.max_iters;
        cfg.noise_threshold     = arg.noise_threshold;
        cfg.stability_threshold = arg.stability_threshold;
        cfg.stability_window    = arg.stability_window;
        cfg.stability_interval  = arg.stability_interval;
        hipblaslt_cout << hipblaslt_bench::format_adaptive_timing_summary(cfg) << std::endl;
    }

    if(arg.print_solution_found)
        hipblaslt_cout << "Is supported " << heuristicResult.size()
                       << " / Total solutions: " << returnedAlgoCount * tuningVec.size()
                       << std::endl;

    if(heuristicResult.size() != heuristicTuningIndex.size())
    {
        hipblaslt_cerr << "Internal error, heuristicResult.size() != heuristicTuningIndex.size() "
                       << heuristicResult.size() << " != " << heuristicTuningIndex.size()
                       << std::endl;
        exit(EXIT_FAILURE);
    }

    // get CPU result
    if(arg.unit_check || arg.norm_check || arg.allclose_check)
    {
        if(arg.timing)
        {
            cpu_time_used = get_time_us_no_sync();
        }

#define epilogue_param                                                                      \
    M[gemmIdx], N[gemmIdx], ldd[gemmIdx], lde[gemmIdx],                                     \
        (hD_gold_epl[gemmIdx].as<char>() + pos * realDataTypeSize(Talpha)),                 \
        (hD_gold[gemmIdx].as<char>() + pos * realDataTypeSize(To)),                         \
        (hBias_gold_epl[gemmIdx].as<char>() + pos * realDataTypeSize(Talpha)),              \
        arg.amaxD ? hAmaxD_gold[gemmIdx].as<char>() + 0 : nullptr, ePos, Taux, scaleDValue, \
        scaleEValue, applyBias
        gemm_count = std::max(1, arg.grouped_gemm); //Resetting the gemm_count for GroupedGemm
        for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
        {
            auto alpha = h_alpha[gemmIdx];
            if(arg.device_scalar_alpha)
                set_computeInterface(alpha, hScaleAlphaVec[gemmIdx].buf(), Talpha, TiA);
            auto                 betaTemp = h_beta[gemmIdx];
            computeTypeInterface tempSC{};
            if(arg.scaleC)
            {
                // betaTemp *= hScaleC[gemmIdx][0];
                set_computeInterface(tempSC, hScaleC[gemmIdx].buf(), Tc, TiA);
                mul_computeInterface(betaTemp, tempSC, Tc, TiA);
            }

            computeTypeInterface scale{};
            set_computeInterface(scale, 1, Talpha, TiA);
            void* scaleAVec   = (arg.scaleA == hipblaslt_scaling_format::Scalar
                               || arg.scaleA == hipblaslt_scaling_format::Vector)
                                    ? hScaleA[gemmIdx].buf()
                                    : (void*)(&scale);
            void* scaleBVec   = (arg.scaleB == hipblaslt_scaling_format::Scalar
                               || arg.scaleB == hipblaslt_scaling_format::Vector)
                                    ? hScaleB[gemmIdx].buf()
                                    : (void*)(&scale);
            void* scaleDValue = arg.scaleD ? hScaleD[gemmIdx].buf() : (void*)(&scale);
            void* scaleEValue = arg.scaleE ? hScaleE[gemmIdx].buf() : (void*)(&scale);

            // Reference A is already dequantized; do not apply its scale again.
            bool const isScaleAMXFormat = isBlockScaling(arg.scaleA) || isW4A16Scaling(arg.scaleA);
            bool const isScaleBMXFormat = isBlockScaling(arg.scaleB);

            for(int batchIdx = 0; batchIdx < num_batches[gemmIdx]; batchIdx++)
            {
                if(epilogue_on[gemmIdx])
                {
                    // Note: for MX types, pass the reference float instead so there is
                    //       no need to convert them to float in cblas_gemm
                    cblas_gemm(
                        transA,
                        transB,
                        M[gemmIdx],
                        N[gemmIdx],
                        K[gemmIdx],
                        alpha,
                        isScaleAMXFormat
                            ? reinterpret_cast<char*>(refA[gemmIdx].data())
                                  + stride_a[gemmIdx] * batchIdx * realDataTypeSize(HIP_R_32F)
                            : hA[gemmIdx].as<char>()
                                  + stride_a[gemmIdx] * batchIdx * realDataTypeSize(TiA),
                        lda[gemmIdx],
                        isScaleBMXFormat
                            ? reinterpret_cast<char*>(refB[gemmIdx].data())
                                  + stride_b[gemmIdx] * batchIdx * realDataTypeSize(HIP_R_32F)
                            : hB[gemmIdx].as<char>()
                                  + stride_b[gemmIdx] * batchIdx * realDataTypeSize(TiB),
                        ldb[gemmIdx],
                        betaTemp,
                        hD_gold_epl[gemmIdx].as<char>()
                            + stride_d[gemmIdx] * batchIdx * realDataTypeSize(Talpha),
                        ldd[gemmIdx],
                        arg.scaleAlpha_vector ? hScaleAlphaVec[gemmIdx].as<char>() + 0 : nullptr,
                        scaleAVec,
                        scaleBVec,
                        (void*)(&scale),
                        (arg.scaleA == hipblaslt_scaling_format::Vector),
                        (arg.scaleB == hipblaslt_scaling_format::Vector),
                        isScaleAMXFormat ? HIP_R_32F : TiA,
                        isScaleBMXFormat ? HIP_R_32F : TiB,
                        Tc,
                        Tc,
                        isScaleAMXFormat ? HIP_R_32F : TciA,
                        isScaleBMXFormat ? HIP_R_32F : TciB,
                        false,
                        isBlockScaling(arg.scaleA),
                        isBlockScaling(arg.scaleB));

                    auto                        pos    = stride_d[gemmIdx] * batchIdx;
                    std::vector<HipHostBuffer>* hEInst = arg.gradient ? &hE : &hE_gold;
                    void*                       ePos      = ((*hEInst).size() <= gemmIdx)
                                                                ? nullptr
                                                                : ((*hEInst)[gemmIdx].as<char>()
                                        + stride_e[gemmIdx] * batchIdx * realDataTypeSize(Taux));
                    auto  applyBias = arg.gradient ? false : arg.bias_vector;
                    void* hBias_buf = ((hBias).size() <= gemmIdx) ? nullptr : hBias[gemmIdx].buf();
                    if(applyBias && arg.bias_stride > 0)
                    {
                        hBias_buf = ((char*)hBias_buf) + (arg.bias_stride * batchIdx * realDataTypeSize(Tbias));
                    }
                    switch(arg.activation_type)
                    {
                        case hipblaslt_activation_type::gelu:
                            if(arg.gradient)
                                epilogue_func(epilogue_param,
                                            hBias_buf,
                                            Tbias,
                                            arg.activation_arg1,
                                            arg.activation_arg2,
                                            ::_dgelu,
                                            true,
                                            To,
                                            Talpha);
                            else
                            {
                                epilogue_func(epilogue_param,
                                            hBias_buf,
                                            Tbias,
                                            arg.activation_arg1,
                                            arg.activation_arg2,
                                            ::_gelu,
                                            false,
                                            To,
                                            Talpha);
                            }
                            break;
                        case hipblaslt_activation_type::relu:
                            if(arg.gradient)
                            {
                                epilogue_func(epilogue_param,
                                            hBias_buf,
                                            Tbias,
                                            arg.activation_arg1,
                                            arg.activation_arg2,
                                            ::_drelu,
                                            true,
                                            To,
                                            Talpha);
                            }
                            else
                            {
                                epilogue_func(epilogue_param,
                                            hBias_buf,
                                            Tbias,
                                            arg.activation_arg1,
                                            arg.activation_arg2,
                                            ::_relu,
                                            false,
                                            To,
                                            Talpha);
                            }
                            break;
                        case hipblaslt_activation_type::swish:
                            epilogue_func(epilogue_param,
                                        hBias_buf,
                                        Tbias,
                                        arg.activation_arg1,
                                        arg.activation_arg2,
                                        ::_silu,
                                        arg.gradient,
                                        To,
                                        Talpha);
                            break;
                        case hipblaslt_activation_type::clamp:
                            epilogue_func(epilogue_param,
                                        hBias_buf,
                                        Tbias,
                                        arg.activation_arg1,
                                        arg.activation_arg2,
                                        ::_clamp,
                                        arg.gradient,
                                        To,
                                        Talpha);
                            break;
                        default:
                            epilogue_func(epilogue_param, hBias_buf, Tbias, false, To, Talpha);
                            break;
                    }

                    if(arg.gradient && arg.bias_vector && batchIdx == num_batches[gemmIdx] - 1)
                    {
                        auto *hBias_gold_buf = hBias_gold[gemmIdx].buf();
                        if(arg.bias_stride > 0 && hBias_gold_buf != nullptr)
                        {
                            hBias_gold_buf = (char*)hBias_gold_buf + arg.bias_stride * batchIdx * realDataTypeSize(Tbias);
                        }
                        if(arg.bias_source == hipblaslt_bias_source::d)
                        {
                            reduction_func<false, float>(hBias_gold_epl[gemmIdx].as<char>()
                                                             + pos * realDataTypeSize(Talpha),
                                                         Talpha,
                                                         hBias_gold_buf,
                                                         Tbias,
                                                         M[gemmIdx],
                                                         N[gemmIdx],
                                                         1,
                                                         ldd[gemmIdx],
                                                         stride_d[gemmIdx],
                                                         num_batches[gemmIdx]);
                        }
                        else
                        {
                            bool sumLd = false;
                            int  s1 = 1, s2 = 1, s3 = 1;
                            auto reduc = [&sumLd,
                                          &s1,
                                          &s2,
                                          &s3,
                                          &hBias_gold_buf,
                                          &Tbias,
                                          &size_bias,
                                          &K,
                                          &num_batches,
                                          &gemmIdx,
                                          &arg](void* ptr, hipDataType Ti) {
                                if(sumLd)
                                {
                                    reduction_func<true, float>(ptr,
                                                                Ti,
                                                                hBias_gold_buf,
                                                                Tbias,
                                                                size_bias[gemmIdx],
                                                                K[gemmIdx],
                                                                s1,
                                                                s2,
                                                                s3,
                                                                num_batches[gemmIdx]);
                                }
                                else
                                {
                                    reduction_func<false, float>(ptr,
                                                                 Ti,
                                                                 hBias_gold_buf,
                                                                 Tbias,
                                                                 size_bias[gemmIdx],
                                                                 K[gemmIdx],
                                                                 s1,
                                                                 s2,
                                                                 s3,
                                                                 num_batches[gemmIdx]);
                                }
                            };
                            if(arg.bias_source == hipblaslt_bias_source::a)
                            {
                                void* ptr = hA[gemmIdx].buf();
                                s2        = lda[gemmIdx];
                                s3        = stride_a[gemmIdx];
                                sumLd     = transA == HIPBLAS_OP_N ? false : true;
                                reduc(ptr, TiA);
                            }
                            else if(arg.bias_source == hipblaslt_bias_source::b)
                            {
                                void* ptr = hB[gemmIdx].buf();
                                s2        = ldb[gemmIdx];
                                s3        = stride_b[gemmIdx];
                                sumLd     = transB == HIPBLAS_OP_N ? true : false;
                                reduc(ptr, TiB);
                            }
                        }
                    }
                }
                else if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) //For General Batch GEMM
                {
                    // Note: for MX types, pass the reference float instead so there is
                    //       no need to convert them to float in cblas_gemm
                    
                    // Added this logic to mimic the rocblas test quick_gemm_batched_bad_arg_f32_r_bad_arg_F
                    // This rocblas test passes alpha, A and B as 0 but beta as non-zero with valid C and D
                    // To mimic this behavior if --sizek is passed as 0 in hipblaslt-bench for --batch_mode 1, size_dA and size_dB
                    // will be set to 0 since A is MxK and B is KxN. In this case, we pass the pointer array A and B for 
                    // General batched GEMM as nullptr and introduced an explicit check for AddressA and AddressB != 0
                    // in KernelWriterAssembly.py since the dereference of AddressA and AddressB for 
                    // General Batched GEMM happens before the alphaNonZero check.                    
                    void *ptrA = (size_dA[0]) ? hA[batchIdx].as<char>() : nullptr;
                    void *ptrB = (size_dB[0]) ? hB[batchIdx].as<char>() : nullptr;                    
                    cblas_gemm(transA,
                               transB,
                               M[gemmIdx],
                               N[gemmIdx],
                               K[gemmIdx],
                               alpha,
                               ptrA,
                               lda[gemmIdx],
                               ptrB,
                               ldb[gemmIdx],
                               betaTemp,
                               hD_gold[batchIdx].as<char>(),
                               ldd[gemmIdx],
                               nullptr,
                               scaleAVec,
                               scaleBVec,
                               scaleDValue,
                               (arg.scaleA == hipblaslt_scaling_format::Vector),
                               (arg.scaleB == hipblaslt_scaling_format::Vector),
                               isScaleAMXFormat ? HIP_R_32F : TiA,
                               isScaleBMXFormat ? HIP_R_32F : TiB,
                               To,
                               Tc,
                               isScaleAMXFormat ? HIP_R_32F : TciA,
                               isScaleBMXFormat ? HIP_R_32F : TciB,
                               false,
                               isBlockScaling(arg.scaleA),
                               isBlockScaling(arg.scaleB));
                }
                else
                {
                    // Note: for MX types, pass the reference float instead so there is
                    //       no need to convert them to float in cblas_gemm
                    cblas_gemm(
                        transA,
                        transB,
                        M[gemmIdx],
                        N[gemmIdx],
                        K[gemmIdx],
                        alpha,
                        isScaleAMXFormat
                            ? reinterpret_cast<char*>(refA[gemmIdx].data())
                                  + stride_a[gemmIdx] * batchIdx * realDataTypeSize(HIP_R_32F)
                            : hA[gemmIdx].as<char>()
                                  + stride_a[gemmIdx] * batchIdx * realDataTypeSize(TiA),
                        lda[gemmIdx],
                        isScaleBMXFormat
                            ? reinterpret_cast<char*>(refB[gemmIdx].data())
                                  + stride_b[gemmIdx] * batchIdx * realDataTypeSize(HIP_R_32F)
                            : hB[gemmIdx].as<char>()
                                  + stride_b[gemmIdx] * batchIdx * realDataTypeSize(TiB),
                        ldb[gemmIdx],
                        betaTemp,
                        hD_gold[gemmIdx].as<char>()
                            + stride_d[gemmIdx] * batchIdx * realDataTypeSize(To),
                        ldd[gemmIdx],
                        nullptr,
                        scaleAVec,
                        scaleBVec,
                        scaleDValue,
                        (arg.scaleA == hipblaslt_scaling_format::Vector),
                        (arg.scaleB == hipblaslt_scaling_format::Vector),
                        isScaleAMXFormat ? HIP_R_32F : TiA,
                        isScaleBMXFormat ? HIP_R_32F : TiB,
                        To,
                        Tc,
                        isScaleAMXFormat ? HIP_R_32F : TciA,
                        isScaleBMXFormat ? HIP_R_32F : TciB,
                        false,
                        isBlockScaling(arg.scaleA),
                        isBlockScaling(arg.scaleB));
                }
            }
        }

        if(arg.timing)
        {
            cpu_time_used = get_time_us_no_sync() - cpu_time_used;
        }
    }
    void* alpha_ptr = nullptr;
    void* beta_ptr  = nullptr;

    if(gemm_count > 0)
    {
        if(TiA == HIP_C_32F || TiA == HIP_C_64F)
        {
            if(TiA == HIP_C_32F)
            {
                alpha_ptr = useDeviceAlpha ? (void*)dScaleAlphaVec[0].buf()
                                           : (void*)&(h_alpha[0].cf);
                beta_ptr  = (void*)&(h_beta[0].cf);
            }
            else if(TiA == HIP_C_64F)
            {

                alpha_ptr = useDeviceAlpha ? (void*)dScaleAlphaVec[0].buf()
                                           : (void*)&(h_alpha[0].cd);
                beta_ptr  = (void*)&(h_beta[0].cd);
            }
        }
        else
        {
            switch(Tc)
            {
            case HIP_R_32F:
                alpha_ptr = useDeviceAlpha ? (void*)dScaleAlphaVec[0].buf()
                                           : (void*)&(h_alpha[0].f32);
                beta_ptr  = (void*)&(h_beta[0].f32);
                break;
            case HIP_R_64F:
                alpha_ptr = useDeviceAlpha ? (void*)dScaleAlphaVec[0].buf()
                                           : (void*)&(h_alpha[0].f64);
                beta_ptr  = (void*)&(h_beta[0].f64);
                break;
            case HIP_R_16F:
                alpha_ptr = useDeviceAlpha ? (void*)dScaleAlphaVec[0].buf()
                                           : (void*)&(h_alpha[0].f16);
                beta_ptr  = (void*)&(h_beta[0].f16);
                break;
            case HIP_R_32I:
                alpha_ptr = useDeviceAlpha ? (void*)dScaleAlphaVec[0].buf()
                                           : (void*)&(h_alpha[0].i32);
                beta_ptr  = (void*)&(h_beta[0].i32);
                break;
            default:
                hipblaslt_cerr << "FATAL: Unsupported type in pointer setup for hipblasLtMatmul"
                               << std::endl;
                alpha_ptr = nullptr;
                beta_ptr  = nullptr;
            }
        }
    }
    // Every solution writes the same outputs, so one that leaves an output unwritten would be
    // checked against the previous solution's result. Fill each output before each verified
    // launch so that cannot pass.
    const bool verifyOutputs
        = arg.unit_check || arg.norm_check || arg.allclose_check || arg.fast_check;
    const bool verifyD          = verifyOutputs && !arg.c_equal_d;
    auto       fillWithSentinel = [&](HipDeviceBuffer& buffer, hipDataType type) {
        hipError_t err = fast_check_fill_sentinel_device(
            buffer.buf(), type, buffer.getNumBytes() / realDataTypeSize(type), stream);
        // fast_check rejects other types up front; all ones still poisons them.
        if(err == hipErrorInvalidValue)
            err = hipMemsetAsync(buffer.buf(), 0xFF, buffer.getNumBytes(), stream);
        CHECK_HIP_ERROR(err);
    };
    auto fillOutputsWithSentinel = [&]() {
        if(verifyD)
            for(auto& d : dD)
                fillWithSentinel(d, To);
        // When uniform_check is the only check, an element of D the kernel leaves unwritten keeps
        // its row index, or column index for the column check (see
        // uniform_check_fill_row_index_device). With c_equal_d beta is 0 (else uniform_check is
        // skipped), so C, which is D, is not read. With c_equal_d and a value check, the later C
        // restore replaces this fill and the value check catches unwritten elements.
        else if(ucRows || ucCols)
        {
            const size_t elem = realDataTypeSize(To);
            if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
                for(int b = 0; b < arg.batch_count; b++)
                    CHECK_HIP_ERROR(uniform_check_fill_row_index_device(
                        (*dDp)[b].buf(), elem, M[0], N[0], ldd[0], 0, 1, stream, ucCols));
            else
                for(int i = 0; i < gemm_count; i++)
                    CHECK_HIP_ERROR(uniform_check_fill_row_index_device((*dDp)[i].buf(),
                                                                        elem,
                                                                        M[i],
                                                                        N[i],
                                                                        ldd[i],
                                                                        stride_d[i],
                                                                        num_batches[i],
                                                                        stream,
                                                                        ucCols));
        }
        if(!verifyOutputs)
            return;
        // E is an input when the gradient reads it, and the bias vector is an output only as a
        // gradient.
        if(arg.use_e && !arg.gradient)
            for(auto& e : dE)
                fillWithSentinel(e, Taux);
        if(arg.gradient && arg.bias_vector)
            for(auto& bias : dBias)
                fillWithSentinel(bias, Tbias);
        // All ones reads back as NaN (or -1 in int32), which no kernel's amaxD can equal.
        if(arg.amaxD)
            for(auto& amax : dAmaxD)
                CHECK_HIP_ERROR(hipMemsetAsync(amax.buf(), 0xFF, amax.getNumBytes(), stream));
        // The fills are queued on this stream only; hold the other partitions until they ran.
        if(partitionedRun)
            partitionedRun->checkpoint();
    };
    // The checks compare the first launch of each solution. Copy its outputs to the host before a
    // later launch can change them: under c_equal_d each launch reads the previous launch's D as
    // C. dCount is the number of D buffers (batch_count in pointer-array mode).
    auto copyOutputsToHost = [&](uint32_t dCount) {
        // A replicated D of --partitions holds each slice on its own device: bring them to D.
        if(partitioned)
            partitionedRun->gatherOutputs();
        copy_gemm_to_host(stream, dCount, hD_1, (*dDp));
        if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            return;
        for(int i = 0; i < gemm_count; i++)
        {
            if(arg.use_e && !arg.gradient)
                CHECK_HIP_ERROR(synchronize(hE[i], dE[i], 0, 0, 0, 0, 1, false, stream));
            if(arg.amaxD)
                CHECK_HIP_ERROR(synchronize(hAmaxD[i], dAmaxD[i], 0, 0, 0, 0, 1, false, stream));
            if(arg.gradient && arg.bias_vector)
                CHECK_HIP_ERROR(synchronize(hBias[i], dBias[i], 0, 0, 0, 0, 1, false, stream));
        }
    };
    bool skippedSolutionChecked = false;
    // For the skip_launch_solution self-test: each output besides D that the case checks, and
    // whether check() read the NaN fill back from it.
    auto outputsFilled = [&]() {
        std::vector<std::pair<std::string, bool>> filled;
        if(arg.skip_launch_solution < 0)
            return filled;
        for(int i = 0; i < gemm_count; i++)
        {
            if(arg.use_e && !arg.gradient)
                filled.emplace_back("E", std::isnan(fast_check_load(hE[i].buf(), Taux, 0)));
            if(arg.gradient && arg.bias_vector)
                filled.emplace_back("the bias gradient",
                                    std::isnan(fast_check_load(hBias[i].buf(), Tbias, 0)));
            if(arg.amaxD)
                filled.emplace_back("amaxD",
                                    std::isnan(fast_check_load(hAmaxD[i].buf(), Talpha, 0)));
        }
        return filled;
    };
    // uniform_check: checks on the device that the D of rotation block 0 is uniform in the running
    // direction, and reports a failure on stderr without stopping the run. With uniform summation
    // order on, a failure counts toward --verify_strict.
    std::unique_ptr<HipDeviceBuffer> dUniformResult, dUniformFlags;
    if(ucRows || ucCols)
    {
        // Flags for every (batch, line) pair of the largest D checked in one call; a
        // pointer-array call checks one batch.
        const bool pointerArray = batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
        size_t     flagsBytes   = 0;
        for(int i = 0; i < (pointerArray ? 1 : gemm_count); i++)
            flagsBytes = std::max(
                flagsBytes,
                uniform_check_flags_bytes(ucCols ? M[i] : N[i], pointerArray ? 1 : num_batches[i]));
        dUniformResult
            = std::make_unique<HipDeviceBuffer>(HIP_R_8I, sizeof(UniformCheckDeviceResult));
        dUniformFlags = std::make_unique<HipDeviceBuffer>(HIP_R_8I, flagsBytes);
        CHECK_HIP_ERROR(dUniformResult->memcheck());
        CHECK_HIP_ERROR(dUniformFlags->memcheck());
    }
    // How many solutions the uniform check ran on; a case that checked none skips at the end.
    size_t  ucChecked = 0;
    int32_t ucUso     = 0;
    if(ucRows || ucCols)
        CHECK_HIPBLASLT_ERROR(hipblasLtGetUniformSummationOrder(handle, &ucUso));
    // void, since CHECK_HIP_ERROR returns from it under gtest.
    auto checkUniform = [&](size_t sol, UniformCheckResult& result) {
        if(ucRowOn != ucRows || ucColOn != ucCols)
            result.status = UniformCheckResult::Status::skip;
        if(!ucRows && !ucCols)
            return;
        ++ucChecked;
        auto*        dResult = dUniformResult->as<UniformCheckDeviceResult>();
        void*        flags   = dUniformFlags->buf();
        const size_t elem    = realDataTypeSize(To);
        // uniform_check_inject flips one bit of the last element of line 0 of the first D, in
        // batch 0, for the compare only. It needs that line to have more than one element (M > 1
        // for the row direction, N > 1 for the column one), else the flipped element is the
        // reference.
        auto flipInjected = [&]() -> hipError_t {
            const int64_t  row = ucCols ? 0 : M[0] - 1, col = ucCols ? N[0] - 1 : 0;
            unsigned char* p
                = static_cast<unsigned char*>((*dDp)[0].buf()) + (col * ldd[0] + row) * elem;
            unsigned char byte = 0;
            hipError_t    err  = hipMemcpyAsync(&byte, p, 1, hipMemcpyDeviceToHost, stream);
            if(err == hipSuccess)
                err = hipStreamSynchronize(stream);
            byte ^= 1;
            if(err == hipSuccess)
                err = hipMemcpyAsync(p, &byte, 1, hipMemcpyHostToDevice, stream);
            if(err == hipSuccess)
                err = hipStreamSynchronize(stream);
            return err;
        };
        if(arg.uniform_check_inject)
            CHECK_HIP_ERROR(flipInjected());
        // One GEMM of a group at a time, so the first difference names its GEMM.
        const int groups     = batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY ? 1 : gemm_count;
        int       failedGemm = -1;
        UniformCheckDeviceResult h{};
        for(int i = 0; i < groups; i++)
        {
            CHECK_HIP_ERROR(uniform_check_reset_device(dResult, stream));
            if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
                for(int b = 0; b < arg.batch_count; b++)
                    CHECK_HIP_ERROR(uniform_check_device((*dDp)[b].buf(),
                                                         elem,
                                                         M[0],
                                                         N[0],
                                                         ldd[0],
                                                         0,
                                                         1,
                                                         ucCols,
                                                         flags,
                                                         dResult,
                                                         stream));
            else
                CHECK_HIP_ERROR(uniform_check_device((*dDp)[i].buf(),
                                                     elem,
                                                     M[i],
                                                     N[i],
                                                     ldd[i],
                                                     stride_d[i],
                                                     num_batches[i],
                                                     ucCols,
                                                     flags,
                                                     dResult,
                                                     stream));
            UniformCheckDeviceResult g;
            CHECK_HIP_ERROR(hipMemcpyAsync(&g, dResult, sizeof(g), hipMemcpyDeviceToHost, stream));
            CHECK_HIP_ERROR(hipStreamSynchronize(stream));
            if(g.bad && failedGemm < 0)
            {
                failedGemm = i;
                h.first    = g.first;
            }
            h.bad += g.bad;
        }
        if(arg.uniform_check_inject)
            CHECK_HIP_ERROR(flipInjected());
        result = {h.bad ? UniformCheckResult::Status::fail : UniformCheckResult::Status::pass,
                  int64_t(h.bad),
                  h.first_pos()};
        if(h.bad)
        {
            std::ostringstream msg;
            msg << "uniform_check " << (ucCols ? "column" : "row") << " failed for "
                << solution_description(
                       handle, heuristicResult[sol].algo, sol, heuristicResult.size(), true)
                << ": " << h.bad << (ucCols ? " rows" : " columns")
                << " of D are not uniform; the first difference is";
            if(gemm_count > 1)
                msg << " in GEMM " << failedGemm;
            msg << " at " << (ucCols ? "column " : "row ") << h.first_pos()
                << (ucCols ? ", row " : ", column ") << h.first_line();
#ifdef GOOGLE_TEST
            ADD_FAILURE() << msg.str();
#else
            hipblaslt_cerr << msg.str() << std::endl;
#endif
            if(ucUso)
                hipblaslt_bench_options::verification_failures()++;
        }
    };
    if(!arg.timing)
    {
        // fast_check launches and checks each solution fast_check_repeat times, solution by
        // solution, so a defect that fails only some launches is reported with its iteration.
        const int            fcIterations = arg.fast_check ? std::max(1, arg.fast_check_repeat) : 1;
        const bool           fcInjecting  = arg.fast_check && arg.fast_check_inject >= 0;
        FastCheckSolutionLog fcLog;
        // The problem fast_check verifies for GEMM i, with D at d_dev.
        auto fcProblem = [&](int i, const FastCheckMatrix& d_dev) {
            FastCheckProblem fp;
            fp.M           = M[i];
            fp.N           = N[i];
            fp.K           = K[i];
            fp.batch_count = num_batches[i];
            fp.transA      = transA != HIPBLAS_OP_N;
            fp.transB      = transB != HIPBLAS_OP_N;
            fp.A = {fcA[i].get(), fcTypeA[i], A_row[i], A_col[i], A_row[i], A_row[i] * A_col[i]};
            fp.B = {fcB[i].get(), fcTypeB[i], B_row[i], B_col[i], B_row[i], B_row[i] * B_col[i]};
            fp.C           = {fcC[i].get(), To, M[i], N[i], M[i], M[i] * N[i]};
            fp.D           = d_dev;
            fp.compute_type = Tc;
            fp.alpha        = get_computeInterface(h_alpha[i], Tc);
            fp.beta         = get_computeInterface(h_beta[i], Tc);
            if(arg.scaleAlpha_vector)
            {
                fp.scale_alpha_vec      = hScaleAlphaVec[i].buf();
                fp.scale_alpha_vec_type = Talpha;
            }
            if(arg.bias_vector && !arg.gradient)
            {
                fp.bias        = hBias[i].buf();
                fp.bias_type   = Tbias;
                fp.bias_stride = arg.bias_stride > 0 ? arg.bias_stride : 0;
            }
            if(arg.scaleA == hipblaslt_scaling_format::Scalar
               || arg.scaleA == hipblaslt_scaling_format::Vector)
            {
                fp.scale_a        = hScaleA[i].buf();
                fp.scale_a_vector = arg.scaleA == hipblaslt_scaling_format::Vector;
            }
            if(arg.scaleB == hipblaslt_scaling_format::Scalar
               || arg.scaleB == hipblaslt_scaling_format::Vector)
            {
                fp.scale_b        = hScaleB[i].buf();
                fp.scale_b_vector = arg.scaleB == hipblaslt_scaling_format::Vector;
            }
            fp.scale_ab_type = Talpha;
            if(arg.scaleC)
                fp.scale_c = fast_check_load(hScaleC[i].buf(), Talpha, 0);
            if(arg.scaleD)
                fp.scale_d = fast_check_load(hScaleD[i].buf(), Talpha, 0);
            fp.seed = fast_check_seed(arg);
            return fp;
        };
        // E is the pre-activation result times scaleE: the same check, with scaleE for scaleD.
        const bool fcCheckE = arg.fast_check && arg.use_e && !arg.gradient;
        const auto fcActivation
            = arg.activation_type == hipblaslt_activation_type::relu    ? FastCheckActivation::relu
              : arg.activation_type == hipblaslt_activation_type::clamp ? FastCheckActivation::clamp
                                                                        : FastCheckActivation::none;
        auto fcProblemE = [&](int i) {
            FastCheckProblem fp
                = fcProblem(i, {dE[i].buf(), Taux, M[i], N[i], lde[i], stride_e[i]});
            fp.scale_d = arg.scaleE ? fast_check_load(hScaleE[i].buf(), Talpha, 0) : 1;
            return fp;
        };
        std::vector<FastCheckExpected> fcExpectedE(fcCheckE ? gemm_count : 0);
        // The expected sums depend only on the inputs. Computing them before any launch also
        // refuses a configuration whose results the compute type cannot hold exactly.
        if(arg.fast_check)
            for(int i = 0; i < gemm_count; i++)
            {
                fcExpected[i] = fast_check_expected(
                    fcProblem(i, {(*dDp)[i].buf(), To, M[i], N[i], ldd[i], stride_d[i]}));
                if(fcCheckE && fcExpected[i].status.passed)
                    fcExpectedE[i] = fast_check_expected(fcProblemE(i));
                const FastCheckResult& status = fcCheckE && fcExpected[i].status.passed
                                                    ? fcExpectedE[i].status
                                                    : fcExpected[i].status;
                if(!status.passed)
                {
#ifdef GOOGLE_TEST
                    FAIL() << status.message;
#else
                    hipblaslt_cerr << status.message << std::endl;
                    return;
#endif
                }
            }
        for(size_t run = 0; run < heuristicResult.size() * fcIterations; run++)
        {
            const size_t sol  = run / fcIterations;
            const int    iter = int(run % fcIterations);
#ifdef GOOGLE_TEST
            SCOPED_TRACE(solution_description(
                             handle, heuristicResult[sol].algo, sol, heuristicResult.size(), false)
                         + (fcIterations > 1 ? ", iteration " + std::to_string(iter) : ""));
#endif
            if(placedWorkspace)
            {
                workspacePtr
                    = placedWorkspace->straddle(heuristicResult[sol].workspaceSize, workspace_size);
                workspaceBytes = heuristicResult[sol].workspaceSize;
            }
            fillOutputsWithSentinel();
            // Return the workspace to the zeros of a fresh allocation, so that a launch cannot
            // pass on the partial sums an earlier launch left there (a Stream-K fixup that reads
            // too early, for example). Zero rather than poison: kernels may rely on their flags
            // starting at zero.
            if(arg.fast_check && workspacePtr && workspace_size)
                CHECK_HIP_ERROR(hipMemsetAsync(workspacePtr, 0, workspace_size, stream));
            if((arg.unit_check || arg.norm_check || arg.allclose_check || arg.fast_check)
               && arg.c_equal_d)
            {
                if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) // Iterate for batch_count for General Batched GEMM
                {
                    for(int i = 0; i < arg.batch_count; i++)
                    {
                        CHECK_HIP_ERROR(synchronize(dC[i], hC[i], block_count));
                    }
                }
                else
                {
                    for(int i = 0; i < gemm_count; i++)
                    {
                        CHECK_HIP_ERROR(synchronize(dC[i], hC[i], block_count));
                    }
                }
            }
            if(!do_grouped_gemm)
            {
                if(useExtPath && batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
                {
                    initializeCandidate(0, sol, workspacePtr);
                    runCandidate(0);
                }
                else if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) //For General Batch GEMM
                {
                    CHECK_HIP_ERROR(hipStreamSynchronize(stream));
                    // Added this logic to mimic the rocblas test quick_gemm_batched_bad_arg_f32_r_bad_arg_F
                    // This rocblas test passes alpha, A and B as 0 but beta as non-zero with valid C and D
                    // To mimic this behavior if --sizek is passed as 0 in hipblaslt-bench for --batch_mode 1, size_dA and size_dB
                    // will be set to 0 since A is MxK and B is KxN. In this case, we pass the pointer array A and B for 
                    // General batched GEMM as nullptr and introduced an explicit check for AddressA and AddressB != 0
                    // in KernelWriterAssembly.py since the dereference of AddressA and AddressB for 
                    // General Batched GEMM happens before the alphaNonZero check.
                    void *ptrA = (size_dA[0]) ? dda[0] : nullptr;
                    void *ptrB = (size_dB[0]) ? ddb[0] : nullptr;                    
                    EXPECT_HIPBLAS_STATUS(hipblasLtMatmul(handle,
                                                          matmul[0][0],
                                                          alpha_in[0],
                                                          ptrA,
                                                          matA[0],
                                                          ptrB,
                                                          matB[0],
                                                          &(h_beta[0]),
                                                          ddc[0],
                                                          matC[0],
                                                          ddd[0],
                                                          matD[0],
                                                          &heuristicResult[sol].algo,
                                                          workspacePtr,
                                                          workspace_size,
                                                          stream),
                                          HIPBLAS_STATUS_SUCCESS);
                }
                else if(int64_t(sol) != arg.skip_launch_solution)
                {
                    CHECK_HIP_ERROR(hipStreamSynchronize(stream));
                    EXPECT_HIPBLAS_STATUS(hipblasLtMatmul(handle,
                                                          matmul[0][0],
                                                          alpha_ptr,
                                                          dA[0].buf(),
                                                          matA[0],
                                                          dB[0].buf(),
                                                          matB[0],
                                                          beta_ptr,
                                                          dC[0].buf(),
                                                          matC[0],
                                                          (*dDp)[0].buf(),
                                                          matD[0],
                                                          &heuristicResult[sol].algo,
                                                          workspacePtr,
                                                          workspace_size,
                                                          stream),
                                          HIPBLAS_STATUS_SUCCESS);
                }
            }
            else
            {
                //grouped gemm
                if(groupedC)
                {
                    EXPECT_HIPBLAS_STATUS(groupedC->run(0,
                                                        heuristicResult[sol].algo,
                                                        &h_alpha[0],
                                                        &h_beta[0],
                                                        *dWorkspace,
                                                        workspace_size,
                                                        stream),
                                          HIPBLAS_STATUS_SUCCESS);
                }
                else if(arg.use_user_args)
                {
                    groupedGemmVec[0].setMaxWorkspaceBytes(workspace_size);
                    CHECK_HIPBLASLT_ERROR(
                        groupedGemmVec[0].initialize(heuristicResult[sol].algo,
                                                     tuningVec[heuristicTuningIndex[0]],
                                                     workspacePtr));
                    groupedGemmVec[0].getDefaultValueForDeviceUserArguments(userArgs);
                    // Copy them to device memory
                    CHECK_HIP_ERROR(hipMemcpy(d_userArgs,
                                              userArgs,
                                              gemm_count * sizeof(hipblaslt_ext::UserArguments),
                                              hipMemcpyHostToDevice));

                    CHECK_HIPBLASLT_ERROR(groupedGemmVec[0].run(d_userArgs, stream));
                }
                else
                {
                    groupedGemmVec[0].setMaxWorkspaceBytes(workspace_size);
                    CHECK_HIPBLASLT_ERROR(
                        groupedGemmVec[0].initialize(heuristicResult[sol].algo,
                                                     tuningVec[heuristicTuningIndex[0]],
                                                     workspacePtr,
                                                     false,
                                                     stream));

                    CHECK_HIPBLASLT_ERROR(groupedGemmVec[0].run(stream));
                }
            }

            double              hipblaslt_error   = 0.0;
            double              hipblaslt_atol    = 1;
            double              hipblaslt_rtol    = 1;
            double              hipblaslt_max_ulp = 0.0;
            double              hipblaslt_avg_ulp = 0.0;
            std::vector<double> tol(gemm_count);
            if(arg.unit_check && (hipblaslt_get_arch_major() == 11) && realDataTypeSize(TiA) == 2
               && realDataTypeSize(TiB) == 2)
            {
                for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
                {
                    tol[gemmIdx] = K[gemmIdx] * sum_error_tolerance_for_gfx11_type(Tc, TiA, To);
                }
            }
            if(arg.initialization == hipblaslt_initialization::integer_exact)
            {
                for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
                    tol[gemmIdx] = 0;
            }
            else if(arg.initialization == hipblaslt_initialization::fp16_accumulator_probe)
            {
                for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
                    tol[gemmIdx] = 1e-2;
            }
            else if(arg.initialization == hipblaslt_initialization::norm_dist_one_special)
            {
                // Gaussian-filled inputs + batched GEMM: use near_check like fp16_accumulator_probe
                // (CPU ref vs GPU are not always bit-identical for f32/f16 accumulations).
                std::fill(tol.begin(), tol.end(), 1e-2);
            }

            if(arg.unit_check || arg.norm_check || arg.allclose_check)
            {
                if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) //For General Batch GEMM
                {
                    copyOutputsToHost(arg.batch_count);
                }
                else
                {
                    copyOutputsToHost(gemm_count);
                }
                const int64_t failures_before = hipblaslt_bench_options::verification_failures();
                const int64_t reported_before = hipblaslt_bench_options::reported_failures();
                check(arg,
                      gemm_count,
                      M,
                      N,
                      ldd,
                      lde,
                      stride_d,
                      stride_e,
                      num_batches,
                      size_bias,
                      hD_gold,
                      hD_1,
                      hAmaxD_gold,
                      hAmaxD,
                      hE_gold,
                      hE,
                      hBias_gold,
                      hBias,
                      tol,
                      hipblaslt_error,
                      hipblaslt_atol,
                      hipblaslt_rtol,
                      hipblaslt_max_ulp,
                      hipblaslt_avg_ulp,
                      To,
                      Tbias,
                      Taux,
                      Talpha,
                      batchMode);
                report_failed_solution(reported_before,
                                       handle,
                                       heuristicResult[sol].algo,
                                       sol,
                                       heuristicResult.size());
                skippedSolutionChecked |= check_skip_launch_self_test(arg,
                                                                      failures_before,
                                                                      outputsFilled(),
                                                                      handle,
                                                                      heuristicResult[sol].algo,
                                                                      sol,
                                                                      heuristicResult.size());
            }
            if(iter == 0)
            {
                UniformCheckResult uniform;
                checkUniform(sol, uniform);
            }
            if(arg.fast_check)
            {
                CHECK_HIP_ERROR(hipStreamSynchronize(stream));

                // The self-test corrupts one element of the last batch of D after the launch,
                // so only this iteration's result is wrong.
                const int64_t injRow = M[0] / 2, injCol = N[0] / 2, injBatch = num_batches[0] - 1;
                if(iter == arg.fast_check_inject)
                    CHECK_HIP_ERROR(fast_check_corrupt_element_device(
                        {(*dDp)[0].buf(), To, M[0], N[0], ldd[0], stride_d[0]},
                        injBatch,
                        injRow,
                        injCol,
                        stream));

                // Failures are reported as they are found, except in the self-test, which
                // collects them and checks that they fall on the corrupted iteration.
                bool        iterPassed = true;
                std::string iterReport;
                auto        reportFailure = [&](const std::string& what, const std::string& text) {
                    iterPassed = false;
                    const std::string report
                        = what + ", "
                          + solution_description(
                              handle, heuristicResult[sol].algo, sol, heuristicResult.size(), true)
                          + (fcIterations > 1 ? ", iteration " + std::to_string(iter) + " of "
                                                    + std::to_string(fcIterations)
                                                     : "")
                          + ":\n" + text;
                    iterReport += report;
                    if(fcInjecting)
                        return;
#ifdef GOOGLE_TEST
                    ADD_FAILURE() << report;
#else
                    hipblaslt_cerr << report << std::endl;
#endif
                };

                for(int i = 0; i < gemm_count; i++)
                {
                    FastCheckMatrix d_dev{(*dDp)[i].buf(), To, M[i], N[i], ldd[i], stride_d[i]};
                    FastCheckResult scan = fast_check_scan_padding_device(
                        d_dev, num_batches[i], size_D[i], arg.c_equal_d, stream);

                    FastCheckProblem fp = fcProblem(i, d_dev);
                    // With an activation D is not linear in the inputs; it is checked through E.
                    FastCheckResult res = fcActivation == FastCheckActivation::none
                                              ? fast_check_result_device(fp, fcExpected[i], stream)
                                              : FastCheckResult{};
                    if(fcCheckE)
                    {
                        FastCheckProblem fpE   = fcProblemE(i);
                        FastCheckResult  scanE = fast_check_scan_padding_device(
                            fpE.D, num_batches[i], size_E[i], false, stream);
                        FastCheckResult resE
                            = fast_check_result_device(fpE, fcExpectedE[i], stream);
                        if(!scanE.passed || !resE.passed)
                            reportFailure("fast_check E", scanE.message + resE.message);
                        else if(fcActivation != FastCheckActivation::none)
                        {
                            res = fast_check_activation_device(d_dev,
                                                               fpE.D,
                                                               num_batches[i],
                                                               fp.scale_d,
                                                               fpE.scale_d,
                                                               fcActivation,
                                                               arg.activation_arg1,
                                                               arg.activation_arg2,
                                                               stream,
                                                               nullptr);
                        }
                    }
                    if(arg.amaxD && scan.passed && res.passed)
                    {
                        double want = 0;
                        if(fcActivation != FastCheckActivation::none)
                            fast_check_activation_device(d_dev,
                                                         fcProblemE(i).D,
                                                         num_batches[i],
                                                         fp.scale_d,
                                                         fcProblemE(i).scale_d,
                                                         fcActivation,
                                                         arg.activation_arg1,
                                                         arg.activation_arg2,
                                                         stream,
                                                         &want);
                        else
                            want
                                = fast_check_amax_device(d_dev, num_batches[i], fp.scale_d, stream);
                        double got = 0;
                        CHECK_HIP_ERROR(
                            synchronize(hAmaxD[i], dAmaxD[i], 0, 0, 0, 0, 1, false, stream));
                        got = fast_check_load(hAmaxD[i].buf(), Talpha, 0);
                        if(std::isnan(want))
                            reportFailure("fast_check amaxD",
                                          "amaxD cannot be checked: the verified D or E holds "
                                          "values outside the range its type stores exactly, "
                                          "or is scaled by 0\n");
                        else if(!(got == want))
                            reportFailure("fast_check amaxD",
                                          "amaxD holds " + std::to_string(got)
                                              + ", the verified D gives " + std::to_string(want)
                                              + "\n");
                    }
                    if(arg.gradient && arg.bias_vector)
                    {
                        std::vector<char> hb(size_bias[i] * realDataTypeSize(Tbias));
                        CHECK_HIP_ERROR(
                            hipMemcpy(hb.data(), dBias[i].buf(), hb.size(), hipMemcpyDeviceToHost));
                        const char source = arg.bias_source == hipblaslt_bias_source::a ? 'a' : 'b';
                        FastCheckResult grad
                            = fast_check_bias_gradient(fp, source, hb.data(), Tbias);
                        if(!grad.passed)
                            reportFailure("fast_check bias gradient", grad.message);
                    }
                    if(!scan.passed || !res.passed)
                    {
                        std::vector<FastCheckBuffer> buffers
                            = {{"A", dA[i].buf(), size_A[i] * realDataTypeSize(TiA)},
                               {"B", dB[i].buf(), size_B[i] * realDataTypeSize(TiB)},
                               {"C", dC[i].buf(), size_C[i] * realDataTypeSize(To)},
                               {"D", (*dDp)[i].buf(), size_D[i] * realDataTypeSize(To)},
                               {"workspace", workspacePtr, workspaceBytes}};
                        if(arg.bias_vector)
                            buffers.push_back(
                                {"bias", dBias[i].buf(), size_bias[i] * realDataTypeSize(Tbias)});
                        if(arg.scaleAlpha_vector)
                            buffers.push_back({"scaleAlpha_vector",
                                               dScaleAlphaVec[i].buf(),
                                               size_scaleAlphaVec[i] * realDataTypeSize(Talpha)});
                        // MX scales are one byte each, and either can be placed.
                        if(isBlockScaling(arg.scaleA))
                            buffers.push_back(
                                {"scale_a", dScaleA[i].buf(), size_scaleAVec[i] * num_batches[i]});
                        if(isBlockScaling(arg.scaleB))
                            buffers.push_back(
                                {"scale_b", dScaleB[i].buf(), size_scaleBVec[i] * num_batches[i]});
                        reportFailure("fast_check",
                                      scan.message + res.message
                                          + fast_check_describe_buffers(buffers));
                    }
                }

                // A write that missed a placed operand by exactly 4 GiB lands in its poison.
                const PlacedRegion* placed = placedWorkspace.get();
                for(auto* v : {&dA, &dB, &dC, &dD, &dBias, &dScaleAlphaVec, &dScaleA, &dScaleB})
                    if(!placed && !v->empty() && (*v)[0].placement())
                        placed = (*v)[0].placement();
                // A placement that silently fell back to a normal allocation would pass while
                // testing nothing.
                const bool straddles = placed
                                       && (placed != placedWorkspace.get() || workspaceBytes <= 256
                                           || placed->crosses(workspacePtr, workspaceBytes));
                if(*arg.placement && !straddles)
                {
                    const std::string report
                        = std::string("fast_check placement: ") + arg.placement
                          + " was to cross a 4 GiB boundary but "
                          + (placed ? "this solution's range does not" : "no buffer was placed");
#ifdef GOOGLE_TEST
                    ADD_FAILURE() << report;
#else
                    hipblaslt_cerr << report << std::endl;
#endif
                }
                if(placed)
                {
                    FastCheckResult poison = placed->verify_poison(arg.placement, stream);
                    if(!poison.passed)
                        reportFailure("fast_check placement", poison.message);
                    CHECK_HIP_ERROR(placed->fill_poison(stream));
                }

                fcLog.record(sol,
                             hipblaslt_ext::getIndexFromAlgo(heuristicResult[sol].algo),
                             iterPassed ? std::string()
                                        : hipblaslt_ext::getKernelNameFromAlgo(
                                              handle, heuristicResult[sol].algo),
                             iter,
                             iterPassed);

                if(fcInjecting)
                {
                    // The corrupted iteration must fail and name the corrupted element; every
                    // other iteration must pass.
                    const std::string where = "batch " + std::to_string(injBatch) + ", row "
                                              + std::to_string(injRow) + ", col "
                                              + std::to_string(injCol);
                    std::string selfTestError;
                    if(iter == arg.fast_check_inject && iterPassed)
                        selfTestError = "fast_check_inject: the corrupted iteration "
                                        + std::to_string(iter) + " passed";
                    else if(iter == arg.fast_check_inject
                            && iterReport.find(where) == std::string::npos)
                        selfTestError = "fast_check_inject: the report for iteration "
                                        + std::to_string(iter) + " does not name " + where + ":\n"
                                        + iterReport;
                    else if(iter != arg.fast_check_inject && !iterPassed)
                        selfTestError = "fast_check_inject: iteration " + std::to_string(iter)
                                        + " was not corrupted but failed:\n" + iterReport;
                    if(!selfTestError.empty())
                    {
#ifdef GOOGLE_TEST
                        ADD_FAILURE() << selfTestError;
#else
                        hipblaslt_cerr << selfTestError << std::endl;
#endif
                    }
                }
            }
        }

        // Which solutions failed, and on which iterations, in one place at the end.
        const std::string fcSummary = fcInjecting ? std::string() : fcLog.summary(fcIterations);
        if(!fcSummary.empty())
        {
#ifdef GOOGLE_TEST
            ADD_FAILURE() << fcSummary;
#else
            hipblaslt_cerr << fcSummary << std::endl;
#endif
        }
    }
    else
    {
        // Get device information
        hipDeviceProp_t deviceProps;
        CHECK_HIP_ERROR(hipGetDeviceProperties(&deviceProps, 0));
        int32_t gpu_block3 = hipblaslt_bench::flush_icache_grid(deviceProps);

        // What the Winner line reports about a candidate, recorded when it is measured.
        struct CandidateReport
        {
            double      flops = 0.0;
            std::string s_name;
            std::string k_name;
            double      norm    = 0.0;
            double      atol    = 0.0;
            double      rtol    = 0.0;
            double      max_ulp = 0.0;
            double      avg_ulp = 0.0;

            UniformCheckResult uniform;
        };
        std::vector<CandidateReport> reports(heuristicResult.size());
        int number_cold_calls
            = ((arg.unit_check || arg.norm_check || arg.allclose_check) && arg.cold_iters == 0)
                  ? 1
                  : arg.cold_iters;
        // Adaptive timing ignores --cold_iters/--iters: warmup and batch are sized
        // inside run_measurement. Keep one cold call only when a result copy or the
        // skip-slow screen needs it.
        if(arg.adaptive)
            number_cold_calls = (arg.unit_check || arg.norm_check || arg.allclose_check
                                 || arg.skip_slow_solution_ratio != 0.0f)
                                    ? 1
                                    : 0;
        int number_hot_calls = arg.iters;

        // Adaptive timing configuration shared by every solution measured below.
        // Adaptive timing is gated on --adaptive; the per-knob settings apply only then.
        hipblaslt_bench::TimingConfig timingCfg;
        timingCfg.iters         = number_hot_calls;
        timingCfg.use_gpu_timer = arg.use_gpu_timer;
        timingCfg.adaptive      = arg.adaptive;
        if(arg.adaptive)
        {
            timingCfg.warmup_time      = arg.warmup_time;
            timingCfg.sample_time      = arg.sample_time;
            timingCfg.measure_time     = arg.measure_time;
            timingCfg.max_measure_time = arg.max_measure_time;
            timingCfg.min_iters          = arg.min_iters;
            timingCfg.max_iters          = arg.max_iters;
            timingCfg.noise_threshold    = arg.noise_threshold;
            timingCfg.stability_threshold = arg.stability_threshold;
            timingCfg.stability_window    = arg.stability_window;
            timingCfg.stability_interval  = arg.stability_interval;
        }
        if(arg.adaptive)
        {
            if(const auto err = hipblaslt_bench::validate_adaptive_config(timingCfg); !err.empty())
            {
                hipblaslt_cerr << "error: invalid adaptive timing config: " << err << std::endl;
                return;
            }
        }

        // Stop the sample loop if a launch hits a gtest fatal failure.
        auto timingAbort = []() -> bool {
#ifdef GOOGLE_TEST
            return ::testing::Test::HasFatalFailure();
#else
            return false;
#endif
        };

        const bool flushCalibrated
            = !arg.flush
              || hipblaslt_bench::flush_cost_us<ClientBenchmarkHooks>(arg.use_gpu_timer,
                                                                      deviceProps,
                                                                      event_gpu_time_start,
                                                                      event_gpu_time_end,
                                                                      stream,
                                                                      timingCfg.flush_us);

        hipblaslt_bench::SearchConfig searchCfg;
        searchCfg.cold_calls      = number_cold_calls;
        searchCfg.skip_slow_ratio = arg.skip_slow_solution_ratio;
        searchCfg.flush_grid      = gpu_block3;

        std::shared_ptr<EfficiencyMonitor>        perf_monitor;
        std::optional<hipblaslt_cotenant::Scoped> cotenant;

        // Cotenant startup (stream sync, launch, residency wait) stays before the timed region.
        auto startCotenant = [&]() {
            cotenant.emplace(hipblaslt_bench_options::cotenant_cus(),
                             hipblaslt_bench_options::cotenant_max_occupancy(),
                             stream);
        };

        // Every path prepares a candidate with this first.
        auto prepareCandidate = [&](size_t) {
            fillOutputsWithSentinel();
            if((arg.unit_check || arg.norm_check || arg.allclose_check) && arg.c_equal_d)
            {
                if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) //For General Batch GEMM
                {
                    for(int i = 0; i < arg.batch_count; i++)
                    {
                        CHECK_HIP_ERROR(synchronize(dC[i], hC[i], block_count));
                    }
                }
                else
                {
                    for(int i = 0; i < gemm_count; i++)
                    {
                        CHECK_HIP_ERROR(synchronize(dC[i], hC[i], block_count));
                    }
                }
            }
            perf_monitor = EfficiencyMonitor::create();
        };
        auto skipped = [&](size_t sol, double warm_time, double best_warm_time) {
            hipblaslt_cout << std::setprecision(2) << "Skip solution: " << sol
                           << " (best warm-up = " << best_warm_time / number_cold_calls
                           << " us , warm-up = " << warm_time / number_cold_calls
                           << " us, skip ratio = " << arg.skip_slow_solution_ratio << ")"
                           << std::endl;
            cotenant.reset();
        };
        auto measuring = [&](size_t) {
            assert(perf_monitor);
            perf_monitor->start();
        };
        // --post_bench_verify_iters: each launch path sets relaunch to one launch of rotation
        // block 0, which writes the D that the first cold launch copied to hD_1.
        std::function<void(size_t)>  relaunch;
        std::vector<HipDeviceBuffer> dD_reference;
        const int                    d_copies
            = batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY ? arg.batch_count : gemm_count;
        const int    post_iters          = hipblaslt_bench_options::post_bench_verify_iters();
        const size_t reference_elem_size = post_iters > 0 ? realDataTypeSize(To) : 0;
        auto elementsOf = [&](int c) { return hD_1[c].getNumBytes() / reference_elem_size; };
        std::unique_ptr<HipDeviceBuffer> dRelaunchSlots;
        if(post_iters > 0)
        {
            // Allocate the reference copy of D and the per-relaunch slots before the search, so
            // that a problem that is too big for the extra memory stops here with a message.
            size_t reference_bytes = 0;
            for(int c = 0; c < d_copies; c++)
                reference_bytes += hD_1[c].getNumBytes();
            const size_t slot_bytes = size_t(post_iters) * sizeof(RelaunchSlot);
            for(int c = 0; c < d_copies; c++)
                dD_reference.emplace_back(To, elementsOf(c));
            dRelaunchSlots        = std::make_unique<HipDeviceBuffer>(HIP_R_8I, slot_bytes);
            hipError_t allocation = dRelaunchSlots->memcheck();
            for(int c = 0; allocation == hipSuccess && c < d_copies; c++)
                allocation = dD_reference[c].memcheck();
            if(allocation != hipSuccess)
                hipblaslt_cerr << "--post_bench_verify_iters needs " << reference_bytes + slot_bytes
                               << " bytes of device memory for the reference copy of D and the "
                                  "per-relaunch results, and the allocation failed"
                               << std::endl;
            CHECK_DEVICE_ALLOCATION(allocation);
        }
        // Where element e of D copy c sits: copy c is gemm c, or batch c in pointer-array mode.
        auto describeElement = [&](int c, uint64_t e) {
            const bool    pointer_array = batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
            const int     gemm          = pointer_array ? 0 : c;
            const int64_t stride        = pointer_array ? 0 : stride_d[gemm];
            const int64_t batch         = pointer_array ? c : (stride ? int64_t(e) / stride : 0);
            const int64_t within        = int64_t(e) - (pointer_array ? 0 : batch * stride);
            return "gemm " + std::to_string(gemm) + ", batch " + std::to_string(batch) + ", row "
                   + std::to_string(within % ldd[gemm]) + ", column "
                   + std::to_string(within / ldd[gemm]);
        };
        // An element's bytes in hex, most significant byte first (little-endian), followed by its
        // decoded value when the type can be decoded and the value isn't NaN. The raw bytes are
        // what the compare kernel compared, so two NaNs with different bits stay distinguishable.
        auto describeValue = [&](const void* element) {
            std::ostringstream out;
            out << "0x" << std::hex << std::setfill('0');
            for(size_t i = reference_elem_size; i-- > 0;)
                out << std::setw(2) << int(static_cast<const unsigned char*>(element)[i]);
            const double decoded = fast_check_load(element, To, 0);
            if(!std::isnan(decoded))
                out << " (" << std::dec << std::setprecision(9) << decoded << ")";
            return out.str();
        };
        // Relaunches solution sol back to back, comparing each D bit for bit with hD_1 on the
        // device, and copies the per-relaunch results to the host once at the end.
        auto verifyRelaunches = [&](size_t sol, bool first_launch_failed) {
            const int relaunches = post_iters;
            for(int c = 0; c < d_copies; c++)
                CHECK_HIP_ERROR(hipMemcpyAsync(dD_reference[c].buf(),
                                               hD_1[c].buf(),
                                               hD_1[c].getNumBytes(),
                                               hipMemcpyHostToDevice,
                                               stream));

            RelaunchSlot* dSlots = dRelaunchSlots->as<RelaunchSlot>();
            CHECK_HIP_ERROR(relaunch_slots_reset_device(dSlots, relaunches, stream));
            for(int k = 0; k < relaunches; k++)
            {
                relaunch(sol);
                uint64_t offset = 0;
                for(int c = 0; c < d_copies; c++)
                {
                    CHECK_HIP_ERROR(relaunch_compare_device((*dDp)[c].buf(),
                                                            dD_reference[c].buf(),
                                                            elementsOf(c),
                                                            reference_elem_size,
                                                            offset,
                                                            dSlots + k,
                                                            stream));
                    CHECK_HIP_ERROR(relaunch_capture_first_device((*dDp)[c].buf(),
                                                                  elementsOf(c),
                                                                  reference_elem_size,
                                                                  offset,
                                                                  dSlots + k,
                                                                  stream));
                    offset += elementsOf(c);
                }
            }
            std::vector<RelaunchSlot> hSlots(relaunches);
            CHECK_HIP_ERROR(hipMemcpyAsync(hSlots.data(),
                                           dSlots,
                                           relaunches * sizeof(RelaunchSlot),
                                           hipMemcpyDeviceToHost,
                                           stream));
            CHECK_HIP_ERROR(hipStreamSynchronize(stream));

            int differing = 0;
            int first     = -1;
            for(int k = 0; k < relaunches; k++)
            {
                if(hSlots[k].count == 0)
                    continue;
                differing++;
                if(first < 0)
                    first = k;
            }
            if(!differing)
            {
                if(first_launch_failed)
                    hipblaslt_cerr
                        << "post_bench_verify_iters: all " << relaunches
                        << " relaunches matched the first launch, which already failed "
                           "the checks above, so a match doesn't mean the result is right"
                        << std::endl;
                return;
            }

            const RelaunchSlot& slot = hSlots[first];
            int                 c    = 0;
            uint64_t            e    = slot.first;
            while(c + 1 < d_copies && e >= elementsOf(c))
                e -= elementsOf(c++);
            hipblaslt_bench_options::verification_failures()++;
            hipblaslt_cerr
                << "post_bench_verify_iters failed for "
                << solution_description(
                       handle, heuristicResult[sol].algo, sol, heuristicResult.size(), true)
                << ": " << differing << " of " << relaunches
                << " relaunches gave a different D than the first launch"
                << (first_launch_failed ? " (which already failed the checks above)" : "")
                << ". In relaunch " << first + 1 << ", " << slot.count
                << " elements of D differ; the first is " << describeElement(c, e) << ": "
                << describeValue(slot.bits) << " instead of "
                << describeValue(hD_1[c].as<char>() + e * reference_elem_size) << std::endl;
        };
        auto measured = [&](size_t sol, hipblaslt_bench::TimingResult& timing) {
            // hipblaslt-bench stops a single GEMM's cotenant before the efficiency
            // monitor and a grouped GEMM's after it; keep both orders.
            if(!do_grouped_gemm)
                cotenant.reset();
            gpu_time_used = timing.median_us;
            perf_monitor->stop();
            cotenant.reset();

            double flops = 0;
            for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
            {
                flops += gemm_gflop_count(M[gemmIdx], N[gemmIdx], K[gemmIdx], Talpha);
                switch(arg.activation_type)
                {
                case hipblaslt_activation_type::relu:
                    flops += relu_gflop_count(M[gemmIdx], N[gemmIdx], Talpha);
                    break;
                case hipblaslt_activation_type::gelu:
                    flops += gelu_gflop_count(M[gemmIdx], N[gemmIdx], Talpha);
                    break;
                case hipblaslt_activation_type::swish:
                    flops += silu_gflop_count(M[gemmIdx], N[gemmIdx], Talpha);
                    break;
                case hipblaslt_activation_type::clamp:
                    flops += clamp_gflop_count(M[gemmIdx], N[gemmIdx], Talpha);
                    break;
                case hipblaslt_activation_type::sigmoid:
                    flops += sigmoid_gflop_count(M[gemmIdx], N[gemmIdx], Talpha);
                    break;
                default:
                    break;
                }
            }

            double              hipblaslt_error   = 0.0;
            double              hipblaslt_atol    = 1;
            double              hipblaslt_rtol    = 1;
            double              hipblaslt_max_ulp = 0.0;
            double              hipblaslt_avg_ulp = 0.0;
            std::vector<double> tol(gemm_count);
            if(arg.unit_check && (hipblaslt_get_arch_major() == 11) && realDataTypeSize(TiA) == 2
               && realDataTypeSize(TiB) == 2)
            {
                for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
                {
                    hipblaslt_cout << "k = " << K[gemmIdx] << "\n";
                    tol[gemmIdx] = K[gemmIdx] * sum_error_tolerance_for_gfx11_type(Tc, TiA, To);
                }
            }
            if(arg.initialization == hipblaslt_initialization::integer_exact)
            {
                for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
                    tol[gemmIdx] = 0;
            }
            else if(arg.initialization == hipblaslt_initialization::fp16_accumulator_probe)
            {
                for(int gemmIdx = 0; gemmIdx < gemm_count; gemmIdx++)
                    tol[gemmIdx] = 1e-2;
            }
            else if(arg.initialization == hipblaslt_initialization::norm_dist_one_special)
            {
                std::fill(tol.begin(), tol.end(), 1e-2);
            }
            bool first_launch_failed = false;
            if(arg.unit_check || arg.norm_check || arg.allclose_check)
            {
                if(arg.dump_matrix)
                {
                    for(int batchId = 0; batchId < num_batches[0]; batchId++)
                    {
                        hipblasltDispatchValuesToFile(HIPBLAS_OP_N,
                                                    To,
                                                    M[0],
                                                    N[0],
                                                    ldd[0],
                                                    hD_1[0].as<char>() + batchId * stride_d[0] * realDataTypeSize(To),
                                                    "batch_" + std::to_string(batchId) + "_D_output.txt");
                        hipblasltDispatchValuesToFile(HIPBLAS_OP_N,
                                                    To,
                                                    M[0],
                                                    N[0],
                                                    ldd[0],
                                                    hD_gold[0].as<char>() + batchId * stride_d[0] * realDataTypeSize(To),
                                                    "batch_" + std::to_string(batchId) + "_D_Gold_output.txt");
                    }
                }
                const int64_t failures_before = hipblaslt_bench_options::verification_failures();
                const int64_t reported_before = hipblaslt_bench_options::reported_failures();
                check(arg,
                      gemm_count,
                      M,
                      N,
                      ldd,
                      lde,
                      stride_d,
                      stride_e,
                      num_batches,
                      size_bias,
                      hD_gold,
                      hD_1,
                      hAmaxD_gold,
                      hAmaxD,
                      hE_gold,
                      hE,
                      hBias_gold,
                      hBias,
                      tol,
                      hipblaslt_error,
                      hipblaslt_atol,
                      hipblaslt_rtol,
                      hipblaslt_max_ulp,
                      hipblaslt_avg_ulp,
                      To,
                      Tbias,
                      Taux,
                      Talpha,
                      batchMode);
                report_failed_solution(reported_before,
                                       handle,
                                       heuristicResult[sol].algo,
                                       sol,
                                       heuristicResult.size());
                skippedSolutionChecked |= check_skip_launch_self_test(arg,
                                                                      failures_before,
                                                                      outputsFilled(),
                                                                      handle,
                                                                      heuristicResult[sol].algo,
                                                                      sol,
                                                                      heuristicResult.size());
                first_launch_failed
                    = hipblaslt_bench_options::verification_failures() > failures_before;
            }
            UniformCheckResult uniform;
            checkUniform(sol, uniform);
            if(post_iters > 0 && relaunch)
                verifyRelaunches(sol, first_launch_failed);
            else if(post_iters > 0)
            {
                // A launch path without a relaunch hook must not look verified.
                hipblaslt_bench_options::verification_failures()++;
                hipblaslt_cerr << "post_bench_verify_iters is not supported for this launch path, "
                                  "so the relaunches of solution "
                               << sol << " were not checked" << std::endl;
            }

#define argument_param                                                                            \
    e_transA, e_transB, e_grouped_gemm, e_batch_count, e_M, e_N, e_K, e_alpha, e_lda, e_stride_a, \
        e_beta, e_ldb, e_stride_b, e_ldc, e_stride_c, e_ldd, e_stride_d, e_a_type, e_b_type,      \
        e_c_type, e_d_type, e_compute_type, e_scaleA, e_scaleB, e_scaleC, e_scaleD, e_amaxD,      \
        e_swizzle_a, e_swizzle_b, e_activation_type, e_bias_vector, e_bias_type, e_aux_type

            const char* tuningEnv     = getenv("HIPBLASLT_TUNING_FILE");
            int32_t     solutionIndex = ((tuningEnv && heuristicResult.size() == 1)
                                     || (arg.print_solution_found && arg.print_kernel_info))
                                            ? hipblaslt_ext::getIndexFromAlgo(heuristicResult[sol].algo)
                                            : -1;
            std::string solutionName  = "";
            std::string kernelName    = "";
            std::string archName      = "";
            std::string cuNum         = "";

            // The tuning file has no grouped GEMM key, so a grouped winner would
            // be read back as a single GEMM of the same shape.
            if(tuningEnv && !do_grouped_gemm && heuristicResult.size() == 1)
            {
                archName = deviceProps.gcnArchName;
                cuNum    = std::to_string(deviceProps.multiProcessorCount);
            }

            if(arg.print_solution_found || tuningEnv)
            {
                // A tuning run records the winner's kernel name, which comes
                // from best_k_name below.
                if(arg.print_kernel_info || tuningEnv)
                {
                    if(arg.use_ext && batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
                    {
                        if(!do_grouped_gemm)
                        {
                            solutionName = gemmVec[0].getSolutionName();
                            kernelName   = gemmVec[0].getKernelName();
                        }
                        else
                        {
                            solutionName = groupedGemmVec[0].getSolutionName();
                            kernelName   = groupedGemmVec[0].getKernelName();
                        }

                        // The ext accessor joins every kernel the solution
                        // launches with "; ". Replay compares against the main
                        // kernel's name alone, which the algo accessor returns.
                        if(tuningEnv)
                            kernelName = hipblaslt_ext::getKernelNameFromAlgo(
                                handle, heuristicResult[sol].algo);
                    }
                    else
                    {
                        solutionName = hipblaslt_ext::getSolutionNameFromAlgo(
                            handle, heuristicResult[sol].algo);
                        kernelName = hipblaslt_ext::getKernelNameFromAlgo(
                            handle, heuristicResult[sol].algo);
                    }
                }
                ArgumentModel<argument_param>{}.log_args(
                    Talpha,
                    hipblaslt_cout,
                    sol,
                    solutionIndex,
                    solutionName,
                    kernelName,
                    archName,
                    cuNum,
                    arg,
                    (uint32_t)tuningVec[heuristicTuningIndex[sol]].getSplitK(),
                    (uint32_t)tuningVec[heuristicTuningIndex[sol]].getWgm(),
                    gpu_time_used,
                    flops,
                    gpu_mem_gbytes,
                    cpu_time_used,
                    hipblaslt_error,
                    hipblaslt_atol,
                    hipblaslt_rtol,
                    hipblaslt_max_ulp,
                    hipblaslt_avg_ulp,
                    timing,
                    uniform);
            }

            reports[sol] = {flops,
                            solutionName,
                            kernelName,
                            hipblaslt_error,
                            hipblaslt_atol,
                            hipblaslt_rtol,
                            hipblaslt_max_ulp,
                            hipblaslt_avg_ulp,
                            uniform};
        };

        // Every path reports its candidates through these.
        const auto reporting
            = hipblaslt_bench::search_callbacks().skipped(skipped).measuring(measuring).measured(
                measured);

        // A calibration that failed has already failed the test or exited, through
        // ClientBenchmarkHooks; without it nothing can be timed.
        hipblaslt_bench::SearchResult search;
        if(!flushCalibrated)
            search.aborted = true;
        else if(!do_grouped_gemm)
        {
            searchCfg.flush = arg.flush;
            if(useExtPath && batchMode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
            {
                relaunch = [&](size_t) { runCandidate(0); };
                search   = hipblaslt_bench::search_candidates<ClientBenchmarkHooks>(
                    heuristicResult.size(),
                    searchCfg,
                    timingCfg,
                    event_gpu_time_start,
                    event_gpu_time_end,
                    stream,
                    reporting
                        .prepare([&](size_t sol) {
                            prepareCandidate(sol);
                            for(int32_t b = 0; b < block_count; b++)
                                initializeCandidate(b, sol, *dWorkspace);
                            startCotenant();
                        })
                        .cold([&](size_t, int32_t i) {
                            runCandidate(i % block_count);
                            if(i == 0 && (arg.unit_check || arg.norm_check || arg.allclose_check))
                                copyOutputsToHost(gemm_count);
                        })
                        .launch([&](size_t, int64_t i) {
                            int b = static_cast<int>(i % block_count);
                            runCandidate(b);
                            if(partitioned && searchCfg.flush)
                                partitionedRun->flushOthers(searchCfg.flush_grid);
                        }),
                    timingAbort);
            }
            else if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY) //For General Batch GEMM
            {
                // One launch of candidate sol on rotation block i % block_count, cold or timed.
                auto launchBatched = [&](size_t sol, int64_t i) {
                    int  b          = static_cast<int>(i % block_count);
                    auto ptr_matmul = matmul[b][0];
                    auto ptr_alpha  = useDeviceAlpha
                                          ? dScaleAlphaVec[0].as<char>()
                                                + b * size_scaleAlphaVec[0]
                                                      * realDataTypeSize(Talpha)
                                          : alpha_in[0];
                    // Added this logic to mimic the rocblas test quick_gemm_batched_bad_arg_f32_r_bad_arg_F
                    // This rocblas test passes alpha, A and B as 0 but beta as non-zero with valid C and D
                    // To mimic this behavior if --sizek is passed as 0 in hipblaslt-bench for --batch_mode 1, size_dA and size_dB
                    // will be set to 0 since A is MxK and B is KxN. In this case, we pass the pointer array A and B for
                    // General batched GEMM as nullptr and introduced an explicit check for AddressA and AddressB != 0
                    // in KernelWriterAssembly.py since the dereference of AddressA and AddressB for
                    // General Batched GEMM happens before the alphaNonZero check.
                    void* ptrA = (size_dA[0]) ? dda[b] : nullptr;
                    void* ptrB = (size_dB[0]) ? ddb[b] : nullptr;
                    return hipblasLtMatmul(handle,
                                           ptr_matmul,
                                           ptr_alpha,
                                           ptrA,
                                           matA[0],
                                           ptrB,
                                           matB[0],
                                           &(h_beta[0]),
                                           ddc[b],
                                           matC[0],
                                           ddd[b],
                                           matD[0],
                                           &heuristicResult[sol].algo,
                                           *dWorkspace,
                                           workspace_size,
                                           stream);
                };
                relaunch = [&](size_t sol) {
                    EXPECT_HIPBLAS_STATUS(launchBatched(sol, 0), HIPBLAS_STATUS_SUCCESS);
                };
                search = hipblaslt_bench::search_candidates<ClientBenchmarkHooks>(
                    heuristicResult.size(),
                    searchCfg,
                    timingCfg,
                    event_gpu_time_start,
                    event_gpu_time_end,
                    stream,
                    reporting
                        .prepare([&](size_t sol) {
                            prepareCandidate(sol);
                            startCotenant();
                        })
                        .cold([&](size_t sol, int32_t i) {
                            EXPECT_HIPBLAS_STATUS(launchBatched(sol, i), HIPBLAS_STATUS_SUCCESS);
                            if(i == 0 && (arg.unit_check || arg.norm_check || arg.allclose_check))
                                copyOutputsToHost(arg.batch_count);
                        })
                        .launch([&](size_t sol, int64_t i) {
                            EXPECT_HIPBLAS_STATUS(launchBatched(sol, i), HIPBLAS_STATUS_SUCCESS);
                        }),
                    timingAbort);
            }
            else
            {
                // One launch of candidate sol on rotation block i % block_count, cold or timed.
                auto launchMatmul = [&](size_t sol, int64_t i) {
                    if(int64_t(sol) == arg.skip_launch_solution)
                        return HIPBLAS_STATUS_SUCCESS;
                    int  b          = static_cast<int>(i % block_count);
                    auto ptr_matmul = matmul[b][0];
                    return hipblasLtMatmul(
                        handle,
                        ptr_matmul,
                        alpha_ptr,
                        dA[0].as<char>() + b * size_dA[0] * realDataTypeSize(TiA),
                        matA[0],
                        dB[0].as<char>() + b * size_dB[0] * realDataTypeSize(TiB),
                        matB[0],
                        beta_ptr,
                        dC[0].as<char>() + b * size_C[0] * realDataTypeSize(To),
                        matC[0],
                        (*dDp)[0].as<char>() + b * size_D[0] * realDataTypeSize(To),
                        matD[0],
                        &heuristicResult[sol].algo,
                        *dWorkspace,
                        workspace_size,
                        stream);
                };
                relaunch = [&](size_t sol) {
                    EXPECT_HIPBLAS_STATUS(launchMatmul(sol, 0), HIPBLAS_STATUS_SUCCESS);
                };
                search = hipblaslt_bench::search_candidates<ClientBenchmarkHooks>(
                    heuristicResult.size(),
                    searchCfg,
                    timingCfg,
                    event_gpu_time_start,
                    event_gpu_time_end,
                    stream,
                    reporting
                        .prepare([&](size_t sol) {
                            prepareCandidate(sol);
                            startCotenant();
                        })
                        .cold([&](size_t sol, int32_t i) {
                            EXPECT_HIPBLAS_STATUS(launchMatmul(sol, i), HIPBLAS_STATUS_SUCCESS);
                            if(i == 0 && (arg.unit_check || arg.norm_check || arg.allclose_check))
                                copyOutputsToHost(gemm_count);
                        })
                        .launch([&](size_t sol, int64_t i) {
                            EXPECT_HIPBLAS_STATUS(launchMatmul(sol, i), HIPBLAS_STATUS_SUCCESS);
                        }),
                    timingAbort);
            }
        }
        else
        {
            // Grouped GEMM launches are timed back to back, with no flush between them.
            searchCfg.flush = false;
            if(groupedC)
            {
                auto runBlock = [&](size_t sol, int b) {
                    EXPECT_HIPBLAS_STATUS(
                        groupedC->run(b,
                                      heuristicResult[sol].algo,
                                      &h_alpha[0],
                                      &h_beta[0],
                                      (unsigned char*)(*dWorkspace) + b * workspace_size,
                                      workspace_size,
                                      stream),
                        HIPBLAS_STATUS_SUCCESS);
                };
                relaunch = [&](size_t sol) { runBlock(sol, 0); };
                search = hipblaslt_bench::search_candidates<ClientBenchmarkHooks>(
                    heuristicResult.size(),
                    searchCfg,
                    timingCfg,
                    event_gpu_time_start,
                    event_gpu_time_end,
                    stream,
                    reporting
                        .prepare([&](size_t sol) {
                            prepareCandidate(sol);
                            // A descriptor sets up its launch on its first hipblasLtMatmul.
                            // Block 0's first run is the first cold call, which the
                            // result check reads.
                            for(int32_t b = 1; b < block_count; b++)
                                runBlock(sol, b);
                            startCotenant();
                        })
                        .cold([&](size_t sol, int32_t i) {
                            runBlock(sol, i % block_count);
                            if(i == 0 && (arg.unit_check || arg.norm_check || arg.allclose_check))
                                copyOutputsToHost(gemm_count);
                        })
                        .launch([&](size_t sol, int64_t i) {
                            runBlock(sol, static_cast<int>(i % block_count));
                        }),
                    timingAbort);
            }
            else if(arg.use_user_args)
            {
                std::vector<unsigned char*> d_userArgsVec(block_count);
                relaunch = [&](size_t) {
                    CHECK_HIPBLASLT_ERROR(groupedGemmVec[0].run(d_userArgsVec[0], stream));
                };
                search = hipblaslt_bench::search_candidates<ClientBenchmarkHooks>(
                    heuristicResult.size(),
                    searchCfg,
                    timingCfg,
                    event_gpu_time_start,
                    event_gpu_time_end,
                    stream,
                    reporting
                        .prepare([&](size_t sol) {
                            prepareCandidate(sol);
                            //grouped gemm
                            for(int32_t b = 0; b < block_count; b++)
                            {
                                groupedGemmVec[b].setMaxWorkspaceBytes(workspace_size);
                                CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].initialize(
                                    heuristicResult[sol].algo,
                                    tuningVec[heuristicTuningIndex[sol]],
                                    ((unsigned char*)(*dWorkspace) + b * workspace_size)));
                                groupedGemmVec[b].getDefaultValueForDeviceUserArguments(userArgs);
                                d_userArgsVec[b]
                                    = (unsigned char*)d_userArgs
                                      + b * gemm_count * sizeof(hipblaslt_ext::UserArguments);
                                // Copy them to device memory
                                CHECK_HIP_ERROR(
                                    hipMemcpy(d_userArgsVec[b],
                                              userArgs,
                                              gemm_count * sizeof(hipblaslt_ext::UserArguments),
                                              hipMemcpyHostToDevice));
                            }
                            startCotenant();
                        })
                        .cold([&](size_t, int32_t i) {
                            CHECK_HIPBLASLT_ERROR(groupedGemmVec[i % block_count].run(
                                d_userArgsVec[i % block_count], stream));
                            if(i == 0 && (arg.unit_check || arg.norm_check || arg.allclose_check))
                                copyOutputsToHost(gemm_count);
                        })
                        .launch([&](size_t, int64_t i) {
                            int b = static_cast<int>(i % block_count);
                            CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].run(d_userArgsVec[b], stream));
                        }),
                    timingAbort);
            }
            else
            {
                relaunch = [&](size_t) { CHECK_HIPBLASLT_ERROR(groupedGemmVec[0].run(stream)); };
                search   = hipblaslt_bench::search_candidates<ClientBenchmarkHooks>(
                    heuristicResult.size(),
                    searchCfg,
                    timingCfg,
                    event_gpu_time_start,
                    event_gpu_time_end,
                    stream,
                    reporting
                        .prepare([&](size_t sol) {
                            prepareCandidate(sol);
                            //grouped gemm
                            for(int32_t b = 0; b < block_count; b++)
                            {
                                groupedGemmVec[b].setMaxWorkspaceBytes(workspace_size);
                                CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].initialize(
                                    heuristicResult[sol].algo,
                                    tuningVec[heuristicTuningIndex[sol]],
                                    ((unsigned char*)(*dWorkspace) + b * workspace_size),
                                    false,
                                    stream));
                            }
                            startCotenant();
                        })
                        .cold([&](size_t, int32_t i) {
                            CHECK_HIPBLASLT_ERROR(groupedGemmVec[i % block_count].run(stream));
                            if(i == 0 && (arg.unit_check || arg.norm_check || arg.allclose_check))
                                copyOutputsToHost(gemm_count);
                        })
                        .launch([&](size_t, int64_t i) {
                            int b = static_cast<int>(i % block_count);
                            CHECK_HIPBLASLT_ERROR(groupedGemmVec[b].run(stream));
                        }),
                    timingAbort);
            }
        }
        cotenant.reset();

        // An aborted search, or one that skipped every candidate, has no winner to report,
        // and the teardown below must still run.
        const size_t best_sol = search.best;
        if(!search.aborted && best_sol < heuristicResult.size() && heuristicResult.size() > 1)
        {
            const CandidateReport& best      = reports[best_sol];
            const char*            tuningEnv = getenv("HIPBLASLT_TUNING_FILE");
            int32_t     solutionIndex
                = (tuningEnv || arg.print_kernel_info)
                      ? hipblaslt_ext::getIndexFromAlgo(heuristicResult[best_sol].algo)
                      : -1;
            std::string solutionName = "";
            std::string kernelName   = "";
            std::string archName     = "";
            std::string cuNum        = "";
            if(tuningEnv && !do_grouped_gemm)
            {
                archName = deviceProps.gcnArchName;
                cuNum    = std::to_string(deviceProps.multiProcessorCount);
            }

            // Same reason as the per-candidate loop above.
            if(arg.print_kernel_info || tuningEnv)
            {
                solutionName = best.s_name;
                kernelName   = best.k_name;
            }

            hipblaslt_cout << "Winner: " << std::endl;
            ArgumentModel<argument_param>{}.log_args(
                Talpha,
                hipblaslt_cout,
                best_sol,
                solutionIndex,
                solutionName,
                kernelName,
                archName,
                cuNum,
                arg,
                (uint32_t)tuningVec[heuristicTuningIndex[best_sol]].getSplitK(),
                (uint32_t)tuningVec[heuristicTuningIndex[best_sol]].getWgm(),
                search.best_timing.median_us,
                best.flops,
                gpu_mem_gbytes,
                cpu_time_used,
                best.norm,
                best.atol,
                best.rtol,
                best.max_ulp,
                best.avg_ulp,
                search.best_timing,
                best.uniform);
        }
    }

    if(arg.skip_launch_solution >= 0 && !skippedSolutionChecked)
    {
        const std::string error = "skip_launch_solution: solution "
                                  + std::to_string(arg.skip_launch_solution) + " was never checked";
#ifdef GOOGLE_TEST
        ADD_FAILURE() << error;
#else
        hipblaslt_cerr << error << std::endl;
#endif
    }

    for(auto it : ptrs)
    {
        CHECK_HIP_ERROR(hipFree(it));
    }

    //Freeing the device memory allocated for the General Batched GEMM Pointer Arrays
    if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY)
    {
        for(int i = 0; i < block_count; i++)
        {
            CHECK_HIP_ERROR(hipFree(dda[i]));
            CHECK_HIP_ERROR(hipFree(ddb[i]));
            CHECK_HIP_ERROR(hipFree(ddc[i]));
            CHECK_HIP_ERROR(hipFree(ddd[i]));
        }
    }

    if(userArgs != nullptr)
        CHECK_HIP_ERROR(hipFree(userArgs));
    if(d_userArgs != nullptr)
        CHECK_HIP_ERROR(hipFree(d_userArgs));

    // The stream is destroyed by stream_owner after the device buffers (see its declaration).
    CHECK_HIP_ERROR(hipEventDestroy(event_gpu_time_start_owner.release()));
    CHECK_HIP_ERROR(hipEventDestroy(event_gpu_time_end_owner.release()));

#ifdef GOOGLE_TEST
    // A uniform_check case that checked no solution would otherwise pass while testing nothing.
    if(arg.uniform_check != hipblaslt_uniform_check::none && ucChecked == 0)
        GTEST_SKIP() << "uniform_check checked no solution"
                     << (ucSkip.empty() ? std::string() : ": " + ucSkip);
#endif
}
