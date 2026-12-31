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
*/

// ND copy driver stand-ins: slice (with and without fill), concat (first and last axis, samples of
// unequal ROI) and transpose.
#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <array>
#include <vector>

#include "framework/driver_contract.hpp"
#include "framework/dtype.hpp"
#include "framework/nd_config_param.hpp"

using namespace rpptest;

namespace {

constexpr Rpp32u kRank = 3;
enum Path { kSlice, kSliceFill, kConcatFirst, kConcatLast, kTranspose201, kTranspose102 };

// ROI lengths differ between the samples of a batch.
Rpp32u sample_width(Rpp32u len, Rpp32u sample) {
    return len > sample ? len - sample : len;
}

// begin[rank], length[rank] per sample.
std::vector<Rpp32u> roi_tensor(Rpp32u n, const std::array<Rpp32u, kRank>& begin,
                               const std::array<Rpp32u, kRank>& length, Rpp32u len, int widthAxis) {
    std::vector<Rpp32u> roi;
    for (Rpp32u i = 0; i < n; ++i) {
        roi.insert(roi.end(), begin.begin(), begin.end());
        for (Rpp32u a = 0; a < kRank; ++a)
            roi.push_back(static_cast<int>(a) == widthAxis ? sample_width(len, i) : length[a]);
    }
    return roi;
}

// A parameter tensor the HIP backend can read.
template <typename T>
struct Pinned {
    PinnedArray<T> array;
    Pinned(RppBackend backend, const std::vector<T>& values) : array(backend, values.size()) {
        for (std::size_t i = 0; i < values.size(); ++i) array[i] = values[i];
    }
    T* data() {
        return array.data();
    }
};

template <typename T>
void run_nd_copy(const TestConfig& cfg, int path) {
    const bool partial = cfg.roi == Roi::Partial;
    const Rpp32u n = cfg.size.n, h = cfg.size.h;
    const Rpp32u x0 = partial ? kRoiX : 0, y0 = partial ? kRoiY : 0;
    const bool slicing = path == kSlice || path == kSliceFill;
    RppHandle handle(cfg.backend, n, 4);

    for (Rpp32u len : contract_widths()) {
        for (bool pad : {false, true}) {
            SCOPED_TRACE("width " + std::to_string(len) + (pad ? ", padded" : ", dense"));
            // Slice reads from channel 1 of 4.
            const Rpp32u srcC = slicing ? 4 : 3;
            const NdDims dims{n, h + y0, len + x0, srcC};
            NdDims dims2 = dims, dstDims{n, h, len, 3};
            std::vector<Rpp32s> anchor, shape;
            std::vector<Rpp32u> roi1, roi2, perm;
            if (slicing) {
                const Rpp32u over = path == kSliceFill ? 2 : 0;
                dstDims = {n, h + over, len + over, 3};
                for (Rpp32u i = 0; i < n; ++i) {
                    anchor.insert(anchor.end(),
                                  {static_cast<Rpp32s>(y0), static_cast<Rpp32s>(x0), 1});
                    shape.insert(shape.end(),
                                 {static_cast<Rpp32s>(h + over),
                                  static_cast<Rpp32s>(sample_width(len, i) + over), 3});
                }
                roi1 = roi_tensor(n, {0, 0, 0}, {h + y0, len + x0, srcC}, len, -1);
            } else if (path == kConcatFirst) {
                dims2 = {n, h + 1, len + x0, 3};
                dstDims = {n, 2 * h + 1, len, 3};
                roi1 = roi_tensor(n, {y0, x0, 0}, {h, len, 3}, len, 1);
                roi2 = roi_tensor(n, {1, x0, 0}, {h, len, 3}, len, 1);
            } else if (path == kConcatLast) {
                dims2 = {n, h + y0, len + x0, 2};
                dstDims = {n, h, len, 5};
                roi1 = roi_tensor(n, {y0, x0, 0}, {h, len, 3}, len, 1);
                roi2 = roi_tensor(n, {y0, x0, 0}, {h, len, 2}, len, 1);
            } else {
                perm = path == kTranspose201 ? std::vector<Rpp32u>{2, 0, 1}
                                             : std::vector<Rpp32u>{1, 0, 2};
                dstDims = path == kTranspose201 ? NdDims{n, 3, h, len} : NdDims{n, len, h, 3};
                roi1 = roi_tensor(n, {y0, x0, 0}, {h, len, 3}, len, 1);
            }

            GenericDescriptor src1(cfg.backend, dims, cfg.dtype, RpptLayout::NCHW,
                                   nd_pad_axis(dims, pad));
            GenericDescriptor src2(cfg.backend, dims2, cfg.dtype, RpptLayout::NCHW,
                                   nd_pad_axis(dims2, pad));
            GenericDescriptor dstDesc(cfg.backend, dstDims, cfg.dtype, RpptLayout::NCHW,
                                      nd_pad_axis(dstDims, pad));
            std::vector<T> in1(generic_element_count(*src1)), in2(generic_element_count(*src2));
            fill_input_nd<T>(in1.data(), *src1, cfg.dtype, 0);
            fill_input_nd<T>(in2.data(), *src2, cfg.dtype, 1);
            const T fillValue = from_double<T>(7);

            const auto reference = [&](T* out) {
                for_each_nd_coord(*dstDesc, [&](const NdDims& c) {
                    const Rpp32u i = c[0], w = sample_width(len, i);
                    const std::size_t at = nd_offset(*dstDesc, c);
                    if (slicing) {
                        const Rpp32u over = path == kSliceFill ? 2 : 0;
                        const Rpp32u y = y0 + c[1], x = x0 + c[2];
                        if (path == kSlice && c[2] >= w) return;
                        const bool inside = c[2] < w + over && y < h + y0 && x < len + x0;
                        out[at] = inside ? in1[nd_offset(*src1, {i, y, x, c[3] + 1})] : fillValue;
                    } else if (path == kConcatFirst) {
                        if (c[2] >= w) return;
                        out[at] = c[1] < h ? in1[nd_offset(*src1, {i, y0 + c[1], x0 + c[2], c[3]})]
                                  : c[1] < 2 * h
                                      ? in2[nd_offset(*src2, {i, 1 + c[1] - h, x0 + c[2], c[3]})]
                                      : out[at];
                    } else if (path == kConcatLast) {
                        if (c[2] >= w) return;
                        const NdDims s{i, y0 + c[1], x0 + c[2], c[3] < 3 ? c[3] : c[3] - 3};
                        out[at] = c[3] < 3 ? in1[nd_offset(*src1, s)] : in2[nd_offset(*src2, s)];
                    } else {
                        // dst axis k is source axis perm[k].
                        std::array<Rpp32u, kRank> s{};
                        for (Rpp32u k = 0; k < kRank; ++k) s[perm[k]] = c[k + 1];
                        if (s[1] >= w) return;
                        out[at] = in1[nd_offset(*src1, {i, y0 + s[0], x0 + s[1], s[2]})];
                    }
                });
            };

            const std::size_t count = generic_element_count(*dstDesc);
            const std::size_t bytes = generic_byte_size(*dstDesc, cfg.dtype);
            std::vector<T> golden = sentinel_buffer<T>(count);
            std::vector<T> other = sentinel_buffer<T>(count, 0x5A);
            reference(golden.data());
            reference(other.data());

            const std::size_t bytes1 = generic_byte_size(*src1, cfg.dtype);
            const std::size_t bytes2 = generic_byte_size(*src2, cfg.dtype);
            DeviceTensor a(cfg.backend, bytes1), b(cfg.backend, bytes2), dst(cfg.backend, bytes);
            a.write(in1.data(), bytes1);
            b.write(in2.data(), bytes2);
            std::vector<T> actual = sentinel_buffer<T>(count);
            dst.write(actual.data(), bytes);

            Pinned<Rpp32s> anchorMem(cfg.backend, anchor), shapeMem(cfg.backend, shape);
            Pinned<Rpp32u> roi1Mem(cfg.backend, roi1), roi2Mem(cfg.backend, roi2);
            Pinned<Rpp32u> permMem(cfg.backend, perm);
            Pinned<T> fillMem(cfg.backend, {fillValue});
            RppStatus status;
            if (slicing)
                status = rppt_slice(a.ptr(), src1.get(), dst.ptr(), dstDesc.get(), anchorMem.data(),
                                    shapeMem.data(), fillMem.data(), path == kSliceFill,
                                    roi1Mem.data(), handle.get(), cfg.backend);
            else if (path == kConcatFirst || path == kConcatLast)
                status = rppt_concat(a.ptr(), b.ptr(), src1.get(), src2.get(), dst.ptr(),
                                     dstDesc.get(), path == kConcatFirst ? 0 : 2, roi1Mem.data(),
                                     roi2Mem.data(), handle.get(), cfg.backend);
            else
                status = rppt_transpose(a.ptr(), src1.get(), dst.ptr(), dstDesc.get(),
                                        permMem.data(), roi1Mem.data(), handle.get(), cfg.backend);
            ASSERT_EQ(status, RPP_SUCCESS);
            handle.sync();
            dst.read(actual.data(), bytes);
            ASSERT_TRUE(check_contract(actual, golden, other, Bound{0.0}));
        }
    }
}

std::vector<WithParams<PathParam>> nd_copy_configs() {
    const std::vector<Roi> rois{Roi::Full, Roi::Partial};
    auto out = with_params<PathParam>(
        make_configs({DType::U8, DType::F32}, {Layout::PLN1}, rois, kContractSizes),
        {PathParam{kSlice, "slice"}, PathParam{kSliceFill, "slice_fill"}});
    const auto rest = with_params<PathParam>(
        make_configs(presets::kDefaultDTypes, {Layout::PLN1}, rois, kContractSizes),
        {PathParam{kConcatFirst, "concat_first"}, PathParam{kConcatLast, "concat_last"},
         PathParam{kTranspose201, "transpose_201"}, PathParam{kTranspose102, "transpose_102"}});
    out.insert(out.end(), rest.begin(), rest.end());
    return out;
}

}  // namespace

// Full name:
// Core_Driver/NdCopyDriverTest.Contract/<Backend>_<DType>to<DType>_PLN1_<Roi>_<Size>_<Path>
class NdCopyDriverTest : public SkipListTest<WithParams<PathParam>> {};

TEST_P(NdCopyDriverTest, Contract) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_nd_copy<Element<decltype(tag)>>(p.cfg, p.op.path); });
}

// The layout token is unused. Partial offsets the ROI (or the anchor) into each source sample.
INSTANTIATE_TEST_SUITE_P(Core_Driver, NdCopyDriverTest, ::testing::ValuesIn(nd_copy_configs()),
                         op_config_name<PathParam>);
