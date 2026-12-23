/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

/**
 * @file hip.hpp
 * @brief HIP driver for position-independent operations on one or two sources.
 *
 * Selects and launches kernels for each layout pair, applies the value
 * operation to eight elements per thread and supports per-image byte lookups.
 */

#ifndef RPP_DRIVER_POINTWISE_HIP_HPP
#define RPP_DRIVER_POINTWISE_HIP_HPP

#include "driver/core/hip/pixel_io.hpp"
#include "driver/core/hip/schedule.hpp"

namespace rpp {

// Math beyond + - * for op functors, lane by lane.
__device__ __forceinline__ float4 vfloor(float4 x) {
    return make_float4(floorf(x.x), floorf(x.y), floorf(x.z), floorf(x.w));
}
__device__ __forceinline__ float4 vmin(float4 x, float hi) {
    return make_float4(fminf(x.x, hi), fminf(x.y, hi), fminf(x.z, hi), fminf(x.w, hi));
}
__device__ __forceinline__ float4 vmax(float4 x, float lo) {
    return make_float4(fmaxf(x.x, lo), fmaxf(x.y, lo), fmaxf(x.z, lo), fmaxf(x.w, lo));
}
__device__ __forceinline__ float4 vfma(float4 x, float a, float b) {
    return make_float4(fmaf(x.x, a, b), fmaf(x.y, a, b), fmaf(x.z, a, b), fmaf(x.w, a, b));
}
// x^g for x >= 0.
__device__ __forceinline__ float4 vpow(float4 x, float g) {
    return make_float4(powf(x.x, g), powf(x.y, g), powf(x.z, g), powf(x.w, g));
}
// a where x >= t, else b.
__device__ __forceinline__ float4 vselect_ge(float4 x, float t, float4 a, float4 b) {
    return make_float4(x.x >= t ? a.x : b.x, x.y >= t ? a.y : b.y, x.z >= t ? a.z : b.z,
                       x.w >= t ? a.w : b.w);
}

// Applies op to 8 elements: shift into S's working range, apply, clamp to D's, shift out. a holds
// the first source and receives the result; b is the second source when N is 2.
template <typename S, typename D, int N, typename Op>
__device__ __forceinline__ void apply_op8(const Op& op, d_float8* a, const d_float8* b) {
    constexpr float kOffset = PixelTraits<S>::kOffset;
    constexpr bool kClamp = !StoresUnclamped<Op>::value;
    for (int k = 0; k < 2; k++) {
        if constexpr (N == 1)
            a->f4[k] = from_working<D, kClamp>(op(a->f4[k] + kOffset));
        else
            a->f4[k] = from_working<D, kClamp>(op(a->f4[k] + kOffset, b->f4[k] + kOffset));
    }
}

// Loads or stores up to 8 consecutive elements, the n the row still holds.
template <typename Full, typename T>
__device__ __forceinline__ void load_elements8(Full full, T* p, int n, d_float8* v) {
    load_row8<1, false>(full, p, 0, n,
                        [&](T* q, uint) { rpp_hip_load8_and_unpack_to_float8(q, v); });
}
template <typename Full, typename T>
__device__ __forceinline__ void store_elements8(Full full, T* p, int n, d_float8* v) {
    store_row8<1, false>(full, p, 0, n, [&](T* q, uint) { rpp_hip_pack_float8_and_store8(q, v); });
}

// One thread handles 8 consecutive elements of one row (id_x) of one image (id_z), from each of
// the N sources.
template <typename S, typename D, int N, typename MakeOp>
__global__ void pointwise_pkd3_hip(Srcs<S, N> src, uint2 srcNH, D* dst, uint2 dstNH, RoiTensor rois,
                                   MakeOp makeOp) {
    const int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int id_y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int id_z = hipBlockIdx_z * hipBlockDim_z + hipThreadIdx_z;
    const int2 size = rois.size(id_z);
    if (id_y >= size.y || id_x >= size.x * 3) return;
    const int n = size.x * 3 - id_x;
    const int2 o = rois.origin(id_z);

    const uint srcIdx = id_z * srcNH.x + (id_y + o.y) * srcNH.y + id_x + o.x * 3;
    const uint dstIdx = id_z * dstNH.x + id_y * dstNH.y + id_x;
    with_row_end(n, [&](auto full) {
        d_float8 v[N];
        for (int i = 0; i < N; i++) load_elements8(full, src.p[i] + srcIdx, n, &v[i]);
        apply_op8<S, D, N>(makeOp(id_z), &v[0], &v[N - 1]);
        store_elements8(full, dst + dstIdx, n, &v[0]);
    });
}

/**
 * @brief Tuning of the HIP pointwise driver (pointwise_hip) for the params functor MakeOp.
 *
 * To override, specialize in the operator's kernel file and derive from HipBlockShape<X, Y> (16x16
 * by default; each thread handles 8 adjacent elements of one row), declaring:
 * - kUnrollPlanes: for planar layouts, issue the plane loads together.
 *
 * @tparam MakeOp The executor's params functor.
 */
template <typename MakeOp>
struct HipPointwiseSchedule : HipBlockShape<> {
    /**
     * @brief Planar layouts only: unroll the plane loop. This can hide load latency, at the cost
     * of more live registers, so leave it off for register-heavy ops.
     */
    static constexpr bool kUnrollPlanes = false;
};

template <bool UnrollPlanes, typename S, typename D, int N, typename MakeOp>
__global__ void pointwise_pln_hip(Srcs<S, N> src, uint3 srcNCH, D* dst, uint3 dstNCH, int planes,
                                  RoiTensor rois, MakeOp makeOp) {
    const int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int id_y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int id_z = hipBlockIdx_z * hipBlockDim_z + hipThreadIdx_z;
    const int2 size = rois.size(id_z);
    if (id_y >= size.y || id_x >= size.x) return;
    const int n = size.x - id_x;
    const int2 o = rois.origin(id_z);

    uint srcIdx = id_z * srcNCH.x + (id_y + o.y) * srcNCH.z + id_x + o.x;
    uint dstIdx = id_z * dstNCH.x + id_y * dstNCH.z + id_x;
    // The first plane is loaded before makeOp so its load overlaps the op's parameter reads, which
    // may be in host memory.
    with_row_end(n, [&](auto full) {
        d_float8 v[N];
        for (int i = 0; i < N; i++) load_elements8(full, src.p[i] + srcIdx, n, &v[i]);
        const auto op = makeOp(id_z);
        for (int p = 0;;) {
            apply_op8<S, D, N>(op, &v[0], &v[N - 1]);
            store_elements8(full, dst + dstIdx, n, &v[0]);
            ++p;
            // Pointwise images have one or three planes. A fixed upper bound lets the compiler
            // issue the remaining two planes together after the single-plane exit.
            if constexpr (UnrollPlanes) {
                if (planes == 1 || p == 3) break;
            } else if (p == planes) {
                break;
            }
            srcIdx += srcNCH.y;
            dstIdx += dstNCH.y;
            for (int i = 0; i < N; i++) load_elements8(full, src.p[i] + srcIdx, n, &v[i]);
        }
    });
}

template <typename S, typename D, int N, typename MakeOp>
__global__ void pointwise_pkd3_pln3_hip(Srcs<S, N> src, uint2 srcNH, D* dst, uint3 dstNCH,
                                        RoiTensor rois, MakeOp makeOp) {
    const int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int id_y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int id_z = hipBlockIdx_z * hipBlockDim_z + hipThreadIdx_z;
    const int2 size = rois.size(id_z);
    if (id_y >= size.y || id_x >= size.x) return;
    const int n = size.x - id_x;
    const int2 o = rois.origin(id_z);

    const uint srcIdx = id_z * srcNH.x + (id_y + o.y) * srcNH.y + (id_x + o.x) * 3;
    const uint dstIdx = id_z * dstNCH.x + id_y * dstNCH.z + id_x;
    with_row_end(n, [&](auto full) {
        d_float24 v[N];
        for (int i = 0; i < N; i++)
            load_row8<3, true>(full, src.p[i] + srcIdx, 0, n, [&](S* p, uint) {
                rpp_hip_load24_pkd3_and_unpack_to_float24_pln3(p, &v[i]);
            });
        const auto op = makeOp(id_z);
        for (int k = 0; k < 3; k++) apply_op8<S, D, N>(op, &v[0].f8[k], &v[N - 1].f8[k]);
        store_row8<3, false>(full, dst + dstIdx, dstNCH.y, n, [&](D* p, uint step) {
            rpp_hip_pack_float24_pln3_and_store24_pln3(p, step, &v[0]);
        });
    });
}

template <typename S, typename D, int N, typename MakeOp>
__global__ void pointwise_pln3_pkd3_hip(Srcs<S, N> src, uint3 srcNCH, D* dst, uint2 dstNH,
                                        RoiTensor rois, MakeOp makeOp) {
    const int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int id_y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int id_z = hipBlockIdx_z * hipBlockDim_z + hipThreadIdx_z;
    const int2 size = rois.size(id_z);
    if (id_y >= size.y || id_x >= size.x) return;
    const int n = size.x - id_x;
    const int2 o = rois.origin(id_z);

    const uint srcIdx = id_z * srcNCH.x + (id_y + o.y) * srcNCH.z + id_x + o.x;
    const uint dstIdx = id_z * dstNH.x + id_y * dstNH.y + id_x * 3;
    with_row_end(n, [&](auto full) {
        d_float24 v[N];
        for (int i = 0; i < N; i++)
            load_row8<3, false>(full, src.p[i] + srcIdx, srcNCH.y, n, [&](S* p, uint step) {
                rpp_hip_load24_pln3_and_unpack_to_float24_pkd3(p, step, &v[i]);
            });
        const auto op = makeOp(id_z);
        for (int k = 0; k < 3; k++) apply_op8<S, D, N>(op, &v[0].f8[k], &v[N - 1].f8[k]);
        store_row8<3, true>(full, dst + dstIdx, 0, n, [&](D* p, uint) {
            rpp_hip_pack_float24_pkd3_and_store24_pkd3(p, &v[0]);
        });
    });
}

// Picks and launches the kernel for the layout pair. One-channel images take the planar kernel
// whatever their layout.
template <typename Schedule, typename S, typename D, int N, typename MakeOp>
RppStatus pointwise_hip_launch(Srcs<S, N> src, RpptDescPtr srcDesc, D* dst, RpptDescPtr dstDesc,
                               RpptROIPtr roi, RpptRoiType roiType, Handle& handle, MakeOp makeOp) {
    const bool srcPkd3 = srcDesc->c == 3 && srcDesc->layout == RpptLayout::NHWC;
    const bool dstPkd3 = dstDesc->c == 3 && dstDesc->layout == RpptLayout::NHWC;
    const Rpp32u rowElements = dstDesc->w * (srcPkd3 && dstPkd3 ? 3 : 1);
    const dim3 block = Schedule::block();
    const dim3 grid = Schedule::grid(rowElements, dstDesc->h, dstDesc->n, 8);
    const uint2 srcNH = make_uint2(srcDesc->strides.nStride, srcDesc->strides.hStride);
    const uint2 dstNH = make_uint2(dstDesc->strides.nStride, dstDesc->strides.hStride);
    const uint3 srcNCH =
        make_uint3(srcDesc->strides.nStride, srcDesc->strides.cStride, srcDesc->strides.hStride);
    const uint3 dstNCH =
        make_uint3(dstDesc->strides.nStride, dstDesc->strides.cStride, dstDesc->strides.hStride);
    const RoiTensor rois = roi_tensor(roi, roiType, srcDesc);
    hipStream_t stream = handle.GetStream();

    if (srcPkd3 && dstPkd3)
        pointwise_pkd3_hip<S, D, N>
            <<<grid, block, 0, stream>>>(src, srcNH, dst, dstNH, rois, makeOp);
    else if (srcPkd3)
        pointwise_pkd3_pln3_hip<S, D, N>
            <<<grid, block, 0, stream>>>(src, srcNH, dst, dstNCH, rois, makeOp);
    else if (dstPkd3)
        pointwise_pln3_pkd3_hip<S, D, N>
            <<<grid, block, 0, stream>>>(src, srcNCH, dst, dstNH, rois, makeOp);
    else
        pointwise_pln_hip<Schedule::kUnrollPlanes><<<grid, block, 0, stream>>>(
            src, srcNCH, dst, dstNCH, static_cast<int>(srcDesc->c), rois, makeOp);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

// Params functors with costly per-pixel math can set this to run U8/I8 through a 256-entry table
// per image, filled on the device from the op itself before the image kernels run.
template <typename MakeOp>
struct HipByteLut : std::false_type {};

// table[b * 256 + i] is image b's op applied to working-range value i, rounded and clamped.
template <typename T, typename MakeOp>
__global__ void fill_byte_lut_hip(float* table, MakeOp makeOp) {
    const int i = hipThreadIdx_x;
    const int b = hipBlockIdx_y;
    const float y = makeOp(b)(make_float4(i, i, i, i)).x;
    table[b * 256 + i] = fminf(fmaxf(rintf(y), 0.0f), PixelTraits<T>::kMax);
}

// Generated tables store working-range floats. Caller-provided tables store D directly.
template <typename D>
struct ByteLutHipOp {
    const D* table;
    __device__ float4 operator()(float4 x) const {
        return make_float4(table[static_cast<int>(x.x)], table[static_cast<int>(x.y)],
                           table[static_cast<int>(x.z)], table[static_cast<int>(x.w)]) +
               PixelTraits<D>::kOffset;
    }
};

// Generated entries are already clamped. Preserve caller-provided entries verbatim.
template <typename D>
struct StoresUnclamped<ByteLutHipOp<D>> : std::true_type {};

template <typename D, bool PerImage>
struct ByteLutHipParams {
    const D* table;
    __device__ ByteLutHipOp<D> operator()(int b) const {
        return {PerImage ? table + b * 256 : table};
    }
};

// Applies makeOp(i) over image i's ROI for every image of the batch; the result is written at
// the dst origin. Ops map S's working range to D's; S and D are the same type for most ops.
template <typename S, typename D, typename MakeOp>
RppStatus pointwise_hip(S* src, RpptDescPtr srcDesc, D* dst, RpptDescPtr dstDesc, RpptROIPtr roi,
                        RpptRoiType roiType, Handle& handle, MakeOp makeOp) {
    // A generated lookup changes the functor, but retains the original operator's schedule.
    using Schedule = HipPointwiseSchedule<MakeOp>;
    if constexpr (std::is_same_v<S, D> && sizeof(S) == 1 && HipByteLut<MakeOp>::value) {
        float* table = handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem;
        fill_byte_lut_hip<S><<<dim3(1, dstDesc->n), 256, 0, handle.GetStream()>>>(table, makeOp);
        HIP_CHECK_LAUNCH_RETURN();
        return pointwise_hip_launch<Schedule>(Srcs<S, 1>{{src}}, srcDesc, dst, dstDesc, roi,
                                              roiType, handle,
                                              ByteLutHipParams<float, true>{table});
    } else {
        return pointwise_hip_launch<Schedule>(Srcs<S, 1>{{src}}, srcDesc, dst, dstDesc, roi,
                                              roiType, handle, makeOp);
    }
}

// dst = makeOp(i)(src1, src2) over image i's ROI for every image of the batch; src1 and src2 share
// srcDesc. The result is written at the dst origin.
template <typename S, typename D, typename MakeOp>
RppStatus pointwise_hip(S* src1, S* src2, RpptDescPtr srcDesc, D* dst, RpptDescPtr dstDesc,
                        RpptROIPtr roi, RpptRoiType roiType, Handle& handle, MakeOp makeOp) {
    return pointwise_hip_launch<HipPointwiseSchedule<MakeOp>>(
        Srcs<S, 2>{{src1, src2}}, srcDesc, dst, dstDesc, roi, roiType, handle, makeOp);
}

}  // namespace rpp

#endif  // RPP_DRIVER_POINTWISE_HIP_HPP
