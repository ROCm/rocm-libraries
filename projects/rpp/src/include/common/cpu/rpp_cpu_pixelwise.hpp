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

#ifndef RPP_CPU_PIXELWISE_HPP
#define RPP_CPU_PIXELWISE_HPP

#include "rpp_cpu_pointwise.hpp"

namespace rpp {

// One row of a HOST pixelwise image. Each step loads kPixels RGB pixels as R, G and B planes of
// kRegs vectors each, whatever the layout, and calls op(r, g, b) per vector; then a scalar tail.
// The op is taken by value so the hot loop keeps it in registers.
template <typename T, typename Op>
struct HostPixelRow {
    using IO = HostPixelIO<T>;
    static constexpr int kPixels = IO::kStep3 / 3, kRegs = IO::kStep3 / 24;

    static void apply(const Op& op, __m256* p) {
        for (int k = 0; k < kRegs; k++) {
            vfloat8 r{p[k]}, g{p[kRegs + k]}, b{p[2 * kRegs + k]};
            op(r, g, b);
            p[k] = r.v;
            p[kRegs + k] = g.v;
            p[2 * kRegs + k] = b.v;
        }
    }

    // s and d are the row's first element; sC and dC the plane stride when not packed.
    template <bool SrcPkd3, bool DstPkd3>
    static void row(Op op, T* s, Rpp32u sC, T* d, Rpp32u dC, int width) {
        int x = 0;
        for (; x + kPixels <= width; x += kPixels) {
            __m256 p[3 * kRegs];
            if constexpr (SrcPkd3)
                IO::load_pkd3(s + 3 * x, p);
            else
                IO::load_pln3(s + x, s + sC + x, s + 2 * sC + x, p);
            apply(op, p);
            if constexpr (DstPkd3)
                IO::store_pkd3(d + 3 * x, p);
            else
                IO::store_pln3(d + x, d + dC + x, d + 2 * dC + x, p);
        }
        const Rpp32u si = SrcPkd3 ? 1 : sC, di = DstPkd3 ? 1 : dC;
        for (; x < width; x++) {
            T* sp = s + (SrcPkd3 ? 3 * x : x);
            T* dp = d + (DstPkd3 ? 3 * x : x);
            float r = IO::to_float(sp[0]), g = IO::to_float(sp[si]), b = IO::to_float(sp[2 * si]);
            op(r, g, b);
            dp[0] = IO::from_float(r);
            dp[di] = IO::from_float(g);
            dp[2 * di] = IO::from_float(b);
        }
    }
};

// Applies makeOp(i)(r, g, b) to every pixel of image i's ROI (the whole image when roiTensor is
// null), for every image of the batch; the result is written at the dst origin. 3-channel images
// only, any NCHW/NHWC pair. The op takes its three channels by reference, as float (scalar tail)
// and vfloat8, in T's working range.
template <typename T, typename MakeOp>
RppStatus pixelwise_host(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                         RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                         const MakeOp& makeOp) {
    using Op = decltype(makeOp(0));
    using Row = HostPixelRow<T, Op>;
    const bool srcPkd3 = srcDesc->layout == RpptLayout::NHWC;
    const bool dstPkd3 = dstDesc->layout == RpptLayout::NHWC;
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

#endif  // RPP_CPU_PIXELWISE_HPP
