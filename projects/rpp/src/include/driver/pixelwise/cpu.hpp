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
 * @brief HOST driver for operations that use all three channels of a pixel.
 *
 * Presents RGB channels together to the operation, handles packed and planar layouts, and
 * processes remaining pixels after the SIMD loop.
 */

#ifndef RPP_DRIVER_PIXELWISE_CPU_HPP
#define RPP_DRIVER_PIXELWISE_CPU_HPP

#include "driver/core/cpu/iteration.hpp"
#include "driver/core/cpu/pixel_io.hpp"
#include "driver/core/cpu/vector_math.hpp"

namespace rpp {

// Ops whose per-pixel math is exact on raw bytes can specialize this with enabled = true and a
// static void apply(const Op&, __m256i& r, __m256i& g, __m256i& b) over 32 raw pixels; U8/I8 then
// skip the f32 widening. Scalar tails still use the float op, so both must agree.
template <typename Op>
struct HostBytePixelOp {
    static constexpr bool enabled = false;
};

// One vector step of a HOST pixelwise row: kPixels RGB pixels loaded as R, G and B planes, whatever
// the layout. kSpill is how far a PKD3 load or store reaches past the step.
template <typename T, typename Op, bool Bytes = sizeof(T) == 1 && HostBytePixelOp<Op>::enabled>
struct HostPixelVec {
    using IO = HostPixelIO<T>;
    static constexpr int kPixels = IO::kStep3 / 3, kRegs = IO::kStep3 / 24, kSpill = 0;
    static constexpr bool kClamp = !StoresUnclamped<Op>::value;
    static constexpr bool kOne = PixelwiseToOneChannel<Op>::value;

    template <bool SrcPkd3, bool DstPkd3>
    static void step(const Op& op, T* s, Rpp32u sC, T* d, Rpp32u dC) {
        __m256 p[3 * kRegs];
        if constexpr (SrcPkd3)
            IO::load_pkd3(s, p);
        else
            IO::load_pln3(s, s + sC, s + 2 * sC, p);
        if constexpr (kOne) {
            static_assert(IO::kStep == kPixels, "one plane store covers the step");
            for (int k = 0; k < kRegs; k++)
                p[k] = op(vfloat8{p[k]}, vfloat8{p[kRegs + k]}, vfloat8{p[2 * kRegs + k]}).v;
            IO::template store<kClamp>(d, p);
        } else {
            for (int k = 0; k < kRegs; k++) {
                vfloat8 r{p[k]}, g{p[kRegs + k]}, b{p[2 * kRegs + k]};
                op(r, g, b);
                p[k] = r.v;
                p[kRegs + k] = g.v;
                p[2 * kRegs + k] = b.v;
            }
            if constexpr (DstPkd3)
                IO::template store_pkd3<kClamp>(d, p);
            else
                IO::template store_pln3<kClamp>(d, d + dC, d + 2 * dC, p);
        }
    }
};

template <typename T, typename Op>
struct HostPixelVec<T, Op, true> {
    static constexpr int kPixels = 32;
    static constexpr int kSpill = 4;  // the 96-byte PKD3 load/store helpers touch bytes 96-99
    static Rpp8u* u8(T* p) {
        return reinterpret_cast<Rpp8u*>(p);
    }

    template <bool SrcPkd3, bool DstPkd3>
    static void step(const Op& op, T* s, Rpp32u sC, T* d, Rpp32u dC) {
        __m256i p[3];
        if constexpr (SrcPkd3)
            rpp_load96_u8pkd3_to_u8pln3(u8(s), p);
        else
            rpp_load96_u8_avx(u8(s), u8(s + sC), u8(s + 2 * sC), p);
        HostBytePixelOp<Op>::apply(op, p[0], p[1], p[2]);
        if constexpr (DstPkd3)
            rpp_store96_u8pln3_to_u8pkd3(u8(d), p);
        else
            rpp_store96_u8pln3_to_u8pln3(u8(d), u8(d + dC), u8(d + 2 * dC), p);
    }
};

// One row of a HOST pixelwise image: vector steps, then a scalar tail. A PKD3 step that spills
// stops early enough that the spill lands on pixels this row writes later, never on the next row.
// The op is taken by value so the hot loop keeps it in registers.
template <typename T, typename Op>
struct HostPixelRow {
    using IO = HostPixelIO<T>;
    using Vec = HostPixelVec<T, Op>;

    // s and d are the row's first element; sC and dC the plane stride when not packed.
    template <bool SrcPkd3, bool DstPkd3>
    static void row(Op op, T* s, Rpp32u sC, T* d, Rpp32u dC, int width) {
        constexpr bool kClamp = !StoresUnclamped<Op>::value;
        constexpr bool kOne = PixelwiseToOneChannel<Op>::value;
        // A one-channel destination can be the last buffer row a PKD3 load would read past.
        constexpr int kSpill = kOne                 ? (SrcPkd3 ? IO::kOverread3 : 0)
                               : SrcPkd3 || DstPkd3 ? Vec::kSpill
                                                    : 0;
        int x = 0;
        for (; 3 * (x + Vec::kPixels) + kSpill <= 3 * width; x += Vec::kPixels)
            Vec::template step<SrcPkd3, DstPkd3>(op, s + (SrcPkd3 ? 3 * x : x), sC,
                                                 d + (DstPkd3 ? 3 * x : x), dC);
        const Rpp32u si = SrcPkd3 ? 1 : sC, di = DstPkd3 ? 1 : dC;
        for (; x < width; x++) {
            T* sp = s + (SrcPkd3 ? 3 * x : x);
            T* dp = d + (DstPkd3 ? 3 * x : x);
            float r = IO::to_float(sp[0]), g = IO::to_float(sp[si]), b = IO::to_float(sp[2 * si]);
            if constexpr (kOne) {
                dp[0] = IO::template from_float<kClamp>(op(r, g, b));
            } else {
                op(r, g, b);
                dp[0] = IO::template from_float<kClamp>(r);
                dp[di] = IO::template from_float<kClamp>(g);
                dp[2 * di] = IO::template from_float<kClamp>(b);
            }
        }
    }
};

// Applies makeOp(i)(r, g, b) to every pixel of image i's ROI (the whole image when roiTensor is
// null), for every image of the batch; the result is written at the dst origin. 3-channel images
// only, any NCHW/NHWC pair (PixelwiseToOneChannel ops write one channel instead). The op takes its
// three channels by reference, as float (scalar tail) and vfloat8, in T's working range.
template <typename T, typename MakeOp>
RppStatus pixelwise_host(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                         RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                         const MakeOp& makeOp) {
    using Op = decltype(makeOp(0));
    using Row = HostPixelRow<T, Op>;
    const bool srcPkd3 = srcDesc->layout == RpptLayout::NHWC;
    const bool dstPkd3 = dstDesc->c == 3 && dstDesc->layout == RpptLayout::NHWC;
    const Rpp32u srcH = srcDesc->strides.hStride, dstH = dstDesc->strides.hStride;
    const Rpp32u srcC = srcDesc->strides.cStride, dstC = dstDesc->strides.cStride;

    return for_each_image(
        handle, srcDesc, dstDesc, roiTensor, roiType,
        [&](int b, const RpptROI& roi, Rpp32u intraThreads) {
            const Op op = makeOp(b);
            const int width = roi.xywhROI.roiWidth;
            T* s = src + b * srcDesc->strides.nStride + roi.xywhROI.xy.y * srcH +
                   roi.xywhROI.xy.x * (srcPkd3 ? 3 : 1);
            T* d = dst + b * dstDesc->strides.nStride;
            auto rows = [&](auto srcTag, auto dstTag) {
                for_each_row(roi.xywhROI.roiHeight, intraThreads, [&](int y) {
                    Row::template row<decltype(srcTag)::value, decltype(dstTag)::value>(
                        op, s + y * srcH, srcC, d + y * dstH, dstC, width);
                });
            };
            if (srcPkd3 && dstPkd3)
                rows(std::true_type{}, std::true_type{});
            else if (srcPkd3)
                rows(std::true_type{}, std::false_type{});
            else if (dstPkd3)
                rows(std::false_type{}, std::true_type{});
            else
                rows(std::false_type{}, std::false_type{});
        });
}

}  // namespace rpp

#endif  // RPP_DRIVER_PIXELWISE_CPU_HPP
