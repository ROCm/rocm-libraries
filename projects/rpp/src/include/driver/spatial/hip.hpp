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
 * @brief HIP driver for operations that depend on the pixel position.
 *
 * Each thread processes up to eight adjacent pixels from one or two sources.
 * Partial blocks read and write only pixels inside the ROI extent.
 */

#ifndef RPP_DRIVER_SPATIAL_HIP_HPP
#define RPP_DRIVER_SPATIAL_HIP_HPP

#include "driver/core/hip/pixel_io.hpp"
#include "driver/core/hip/schedule.hpp"
#include "driver/core/hip/vector_math.hpp"
#include "driver/core/voxel.hpp"

namespace rpp {

/**
 * @brief Tuning of spatial_hip for the op functor MakeOp: only the thread block shape, 16x16 by
 * default. Each thread handles 8 adjacent pixels of one row.
 *
 * To override, specialize in the operator's kernel file and derive from HipBlockShape<X, Y>.
 *
 * @tparam MakeOp The executor's op functor.
 */
template <typename MakeOp>
struct HipSpatialSchedule : HipBlockShape<> {};

// The thread's block: up to 8 pixels of one row from ROI-local (x, y), n of which the row holds,
// as planar registers for both layouts. Only pixels inside the row are read and written.
template <int C, typename T, int N, typename Op>
__device__ __forceinline__ void spatial_hip_block(Srcs<T, N> in, HipPlaneSteps s, T* out,
                                                  HipPlaneSteps d, int n, int x, int y,
                                                  const Op& op) {
    with_row_end(n, [&](auto full) {
        float4 v[N][C][2];
        auto keep = [&](auto i, auto c, const d_float8& t) {
            v[i][c][0] = t.f4[0];
            v[i][c][1] = t.f4[1];
        };
        // Constant indices keep v in registers rather than in scratch memory.
        static_for<N>([&](auto i) {
            if (C == 3 && s.w == 3) {
                load_row8<3, true>(full, in.p[i], 0, n, [&](T* p, uint) {
                    d_float24 rgb;
                    rpp_hip_load24_pkd3_and_unpack_to_float24_pln3(p, &rgb);
                    static_for<C>([&](auto c) { keep(i, c, rgb.f8[c]); });
                });
            } else {
                static_for<C>([&](auto c) {
                    load_row8<1, false>(full, in.p[i] + c * s.c, 0, n, [&](T* p, uint) {
                        d_float8 t;
                        rpp_hip_load8_and_unpack_to_float8(p, &t);
                        keep(i, c, t);
                    });
                });
            }
        });
        constexpr float offset = PixelTraits<T>::kOffset;
        static_for<N>([&](auto i) {
            static_for<C>([&](auto c) {
                static_for<2>([&](auto k) { v[i][c][k] = v[i][c][k] + offset; });
            });
        });
        op(v, x, y);
        auto result = [&](auto c) {
            d_float8 t;
            static_for<2>([&](auto k) {
                t.f4[k] = from_working<T, !StoresUnclamped<Op>::value>(v[0][c][k]);
            });
            return t;
        };
        if (C == 3 && d.w == 3) {
            d_float24 rgb;
            static_for<C>([&](auto c) { rgb.f8[c] = result(c); });
            store_row8<3, true>(full, out, 0, n, [&](T* p, uint) {
                rpp_hip_pack_float24_pln3_and_store24_pkd3(p, &rgb);
            });
        } else {
            static_for<C>([&](auto c) {
                d_float8 t = result(c);
                store_row8<1, false>(full, out + c * d.c, 0, n,
                                     [&](T* p, uint) { rpp_hip_pack_float8_and_store8(p, &t); });
            });
        }
    });
}

// Eight ROI-local pixels per thread.
template <int C, typename T, int N, typename MakeOp>
__global__ void spatial_hip_kernel(Srcs<T, N> src, HipPlaneSteps s, T* dst, HipPlaneSteps d,
                                   RoiTensor rois, MakeOp makeOp) {
    const int x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int b = hipBlockIdx_z;
    const int2 size = rois.size(b);
    if (x >= size.x || y >= size.y) return;
    const int2 o = rois.origin(b);
    const auto in = src + (b * s.n + (y + o.y) * s.h + (x + o.x) * s.w);
    T* out = dst + b * d.n + y * d.h + x * d.w;
    spatial_hip_block<C>(in, s, out, d, size.x - x, x, y, makeOp(b, size.x, size.y));
}

// As spatial_hip_kernel over voxel boxes: z indexes the volume, plane and depth slice.
template <int C, typename T, typename MakeOp>
__global__ void spatial_voxel_hip_kernel(T* src, VoxelDesc s, T* dst, VoxelDesc d,
                                         const RpptROI3D* roi, RpptRoi3DType roiType,
                                         MakeOp makeOp) {
    const int x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int slice = hipBlockIdx_z;
    const int z = slice % d.d, p = slice / d.d % s.planes(), b = slice / d.d / s.planes();
    const RoiBox box = voxel_window(roi, b, roiType, s, d);
    if (z >= box.d || y >= box.h || x >= box.w) return;
    const Srcs<T, 1> in{{src + b * s.nStride + p * s.cStride + (box.z + z) * s.dStride +
                         (box.y + y) * s.hStride + (box.x + x) * s.elements()}};
    T* out = dst + b * d.nStride + p * d.cStride + z * d.dStride + y * d.hStride + x * d.elements();
    const HipPlaneSteps sStep{0, 0, static_cast<uint>(s.elements()), 1};
    const HipPlaneSteps dStep{0, 0, static_cast<uint>(d.elements()), 1};
    spatial_hip_block<C>(in, sStep, out, dStep, box.w - x, x, y, makeOp(b).at(z, p));
}

template <typename T, int N, typename MakeOp>
RppStatus spatial_hip(Srcs<T, N> src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                      RpptROIPtr roi, RpptRoiType roiType, Handle& handle, MakeOp makeOp) {
    using Schedule = HipSpatialSchedule<MakeOp>;
    const dim3 block = Schedule::block();
    const dim3 grid = Schedule::grid(dstDesc->w, dstDesc->h, dstDesc->n, 8);
    const auto s = hip_plane_steps(srcDesc), d = hip_plane_steps(dstDesc);
    const RoiTensor rois = roi_tensor(roi, roiType, srcDesc);
    if (srcDesc->c == 1)
        spatial_hip_kernel<1><<<grid, block, 0, handle.GetStream()>>>(src, s, dst, d, rois, makeOp);
    else
        spatial_hip_kernel<3><<<grid, block, 0, handle.GetStream()>>>(src, s, dst, d, rois, makeOp);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

// The voxel form of spatial_hip; see spatial_voxel_host. roi and anything makeOp reads must be
// readable on the device.
template <typename T, typename MakeOp>
RppStatus spatial_voxel_hip(T* src, const RpptGenericDesc* srcDesc, T* dst,
                            const RpptGenericDesc* dstDesc, const RpptROI3D* roi,
                            RpptRoi3DType roiType, Handle& handle, const MakeOp& makeOp) {
    const VoxelDesc s = voxel_desc(srcDesc), d = voxel_desc(dstDesc);
    using Schedule = HipBlockShape<>;
    const dim3 grid = Schedule::grid(d.w, d.h, d.n * d.planes() * d.d, 8);
    if (s.elements() == 3)
        spatial_voxel_hip_kernel<3><<<grid, Schedule::block(), 0, handle.GetStream()>>>(
            src, s, dst, d, roi, roiType, makeOp);
    else
        spatial_voxel_hip_kernel<1><<<grid, Schedule::block(), 0, handle.GetStream()>>>(
            src, s, dst, d, roi, roiType, makeOp);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_DRIVER_SPATIAL_HIP_HPP
