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
 * @file cpu.hpp
 * @brief HOST driver for operations that depend on the pixel position.
 *
 * Gives the op groups of adjacent pixels as planar registers with their ROI-local coordinates,
 * for one or two sources. A row's last pixels go through the same path on a planar copy, so the
 * op has no scalar form.
 */

#ifndef RPP_DRIVER_SPATIAL_CPU_HPP
#define RPP_DRIVER_SPATIAL_CPU_HPP

#include <algorithm>

#include "driver/core/cpu/iteration.hpp"
#include "driver/core/cpu/pixel_io.hpp"
#include "driver/core/cpu/rng.hpp"
#include "driver/core/cpu/vector_math.hpp"
#include "driver/core/pixel_traits.hpp"

namespace rpp {

// Pixels per load or store call of HostPixelIO<T> for C channels.
template <typename T, int C>
inline constexpr int kHostIoPixels = C == 1 ? HostPixelIO<T>::kStep : HostPixelIO<T>::kStep3 / 3;

template <int C, typename T, int N, int R>
void spatial_host_load(Srcs<T, N> src, PlaneSteps s, int x, vfloat8 (&v)[N][C][R]) {
    using IO = HostPixelIO<T>;
    constexpr int M = kHostIoPixels<T, C> / 8;
    static_for<N>([&](auto i) {
        static_for<R / M>([&](auto q) {
            T* p = src.p[i] + (x + q * kHostIoPixels<T, C>)*s.w;
            __m256 t[C * M];
            if constexpr (C == 1)
                IO::load(p, t);
            else if (s.w == 3)
                IO::load_pkd3(p, t);
            else
                IO::load_pln3(p, p + s.c, p + 2 * s.c, t);
            static_for<C>([&](auto c) {
                static_for<M>([&](auto j) { v[i][c][q * M + j] = {t[c * M + j]}; });
            });
        });
    });
}

template <bool Clamp, int C, typename T, int R>
void spatial_host_store(const vfloat8 (&v)[C][R], T* dst, PlaneSteps d) {
    using IO = HostPixelIO<T>;
    constexpr int M = kHostIoPixels<T, C> / 8;
    static_for<R / M>([&](auto q) {
        T* out = dst + q * kHostIoPixels<T, C> * d.w;
        __m256 t[C * M];
        static_for<C>([&](auto c) {
            static_for<M>([&](auto j) { t[c * M + j] = v[c][q * M + j].v; });
        });
        if constexpr (C == 1)
            IO::template store<Clamp>(out, t);
        else if (d.w == 3)
            IO::template store_pkd3<Clamp>(out, t);
        else
            IO::template store_pln3<Clamp>(out, out + d.c, out + 2 * d.c, t);
    });
}

// Optional native 8-bit path for a one-source op whose U8/I8 result depends only on the input
// bytes, the position and the image. Specialize it with enabled = true and
//   template <typename T, int C> static void apply(const Op&, __m256i (&p)[C], int x, int y)
// over the raw bytes of the 32 pixels from x, one register per plane. It must give what the op
// itself gives.
template <typename Op>
struct HostSpatialByteOp {
    static constexpr bool enabled = false;
};

template <int C, typename T, typename Op>
void spatial_host_byte_row(T* src, PlaneSteps s, T* dst, PlaneSteps d, int width, int y,
                           const Op& op) {
    static_assert(sizeof(T) == 1, "the byte path is for U8/I8 only");
    constexpr int kPixels = 32;
    auto u8 = [](T* p) { return reinterpret_cast<Rpp8u*>(p); };
    // The 96-byte PKD3 helpers touch bytes 96-99, so a block that has a packed side stops early
    // enough for the spill to land on pixels this row writes later.
    const int spill = C == 3 && (s.w == 3 || d.w == 3) ? 2 : 0;
    __m256i p[C];
    int x = 0;
    for (; x + kPixels + spill <= width; x += kPixels) {
        T* in = src + x * s.w;
        T* out = dst + x * d.w;
        if constexpr (C == 1)
            p[0] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in));
        else if (s.w == 3)
            rpp_load96_u8pkd3_to_u8pln3(u8(in), p);
        else
            rpp_load96_u8_avx(u8(in), u8(in + s.c), u8(in + 2 * s.c), p);
        HostSpatialByteOp<Op>::template apply<T>(op, p, x, y);
        if constexpr (C == 1)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), p[0]);
        else if (d.w == 3)
            rpp_store96_u8pln3_to_u8pkd3(u8(out), p);
        else
            rpp_store96_u8pln3_to_u8pln3(u8(out), u8(out + d.c), u8(out + 2 * d.c), p);
    }
    for (; x < width; x += kPixels) {
        const int n = std::min(kPixels, width - x);
        alignas(32) T planes[C][kPixels] = {};
        for (int c = 0; c < C; c++) {
            for (int j = 0; j < n; j++) planes[c][j] = src[(x + j) * s.w + c * s.c];
            p[c] = _mm256_load_si256(reinterpret_cast<const __m256i*>(planes[c]));
        }
        HostSpatialByteOp<Op>::template apply<T>(op, p, x, y);
        for (int c = 0; c < C; c++) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(planes[c]), p[c]);
            for (int j = 0; j < n; j++) dst[(x + j) * d.w + c * d.c] = planes[c][j];
        }
    }
}

template <int C, typename T, int N, typename Op>
void spatial_host_row(Srcs<T, N> src, PlaneSteps s, T* dst, PlaneSteps d, int width, int y,
                      const Op& op) {
    if constexpr (N == 1 && sizeof(T) == 1 && HostSpatialByteOp<Op>::enabled) {
        spatial_host_byte_row<C>(src.p[0], s, dst, d, width, y, op);
        return;
    }
    constexpr int kPixels = std::max(kHostIoPixels<T, C>, Op::kGroup);
    constexpr bool kClamp = !StoresUnclamped<Op>::value;
    const int spill = s.w == 3 ? HostPixelIO<T>::kOverread3 : 0;
    vfloat8 v[N][C][kPixels / 8];
    int x = 0;
    for (; (x + kPixels) * s.w + spill <= width * s.w; x += kPixels) {
        spatial_host_load<C>(src, s, x, v);
        op(v, x, y);
        spatial_host_store<kClamp>(v[0], dst + x * d.w, d);
    }
    for (; x < width; x += kPixels) {
        const int n = std::min(kPixels, width - x);
        T in[N][C][kPixels] = {}, out[C][kPixels];
        Srcs<T, N> copy{};
        for (int i = 0; i < N; i++) {
            copy.p[i] = &in[i][0][0];
            for (int c = 0; c < C; c++)
                for (int j = 0; j < n; j++) in[i][c][j] = src.p[i][(x + j) * s.w + c * s.c];
        }
        const PlaneSteps planar{0, 1, kPixels};
        spatial_host_load<C>(copy, planar, 0, v);
        op(v, x, y);
        spatial_host_store<kClamp>(v[0], &out[0][0], planar);
        for (int c = 0; c < C; c++)
            for (int j = 0; j < n; j++) dst[(x + j) * d.w + c * d.c] = out[c][j];
    }
}

// makeOp(b, width, height) binds the parameters of image b to its resolved ROI.
template <typename T, int N, typename MakeOp>
RppStatus spatial_host(Srcs<T, N> src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                       RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                       const MakeOp& makeOp) {
    const auto s = plane_steps(srcDesc), d = plane_steps(dstDesc);
    return for_each_image(
        handle, srcDesc, dstDesc, roiTensor, roiType,
        [&](int b, const RpptROI& roi, Rpp32u intraThreads) {
            const auto& r = roi.xywhROI;
            const auto op = makeOp(b, r.roiWidth, r.roiHeight);
            const auto in = src + (b * srcDesc->strides.nStride + r.xy.y * s.h + r.xy.x * s.w);
            T* out = dst + b * dstDesc->strides.nStride;
            for_each_row(r.roiHeight, intraThreads, [&](int y) {
                if (srcDesc->c == 1)
                    spatial_host_row<1>(in + y * s.h, s, out + y * d.h, d, r.roiWidth, y, op);
                else
                    spatial_host_row<3>(in + y * s.h, s, out + y * d.h, d, r.roiWidth, y, op);
            });
        });
}

// Applies a position op to each volume's ROI box, written at the dst origin, with ROI-local x, y
// and z. src and dst share a layout and channel count. makeOp(b) returns volume b's op, and
// op.at(z, channel) the op for one slice whose first register plane is that channel.
template <typename T, typename MakeOp>
RppStatus spatial_voxel_host(T* src, const RpptGenericDesc* srcDesc, T* dst,
                             const RpptGenericDesc* dstDesc, const RpptROI3D* roi,
                             RpptRoi3DType roiType, Handle& handle, const MakeOp& makeOp) {
    const VoxelDesc s = voxel_desc(srcDesc), d = voxel_desc(dstDesc);
    const PlaneSteps sStep{static_cast<std::ptrdiff_t>(s.hStride), s.elements(), 1};
    const PlaneSteps dStep{static_cast<std::ptrdiff_t>(d.hStride), d.elements(), 1};
    return for_each_volume(
        handle, s, d, roi, roiType, [&](int b, const RoiBox& box, Rpp32u intraThreads) {
            const auto op = makeOp(b);
            T* srcBox =
                src + b * s.nStride + box.z * s.dStride + box.y * s.hStride + box.x * s.elements();
            T* dstBox = dst + b * d.nStride;
            for_each_row(s.planes() * box.d * box.h, intraThreads, [&](int r) {
                const int p = r / (box.d * box.h), z = r / box.h % box.d, y = r % box.h;
                const Srcs<T, 1> in{{srcBox + p * s.cStride + z * s.dStride + y * s.hStride}};
                T* out = dstBox + p * d.cStride + z * d.dStride + y * d.hStride;
                const auto rowOp = op.at(z, p);
                if (s.elements() == 3)
                    spatial_host_row<3>(in, sStep, out, dStep, box.w, y, rowOp);
                else
                    spatial_host_row<1>(in, sStep, out, dStep, box.w, y, rowOp);
            });
        });
}

}  // namespace rpp

#endif  // RPP_DRIVER_SPATIAL_CPU_HPP
