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

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/dtype.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "reference/lut_ref.hpp"

using namespace rpptest;

namespace {

// One table (documented length 65536) shared by the batch. Only the first 256 entries matter; the
// rest are zeroed so no read is indeterminate. The integer tables invert the intensity; the float
// tables run past 1, since entries are written without a clamp.
template <typename D>
void fill_lut(D* lut, DType dt) {
    for (std::size_t j = 0; j < 65536; ++j) {
        double value = 0.0;
        if (j < 256) {
            value = 255.0 - static_cast<double>(j);
            if (dt == DType::I8) value -= 128.0;
            if (dt == DType::F16 || dt == DType::F32) value /= 100.0;
        }
        lut[j] = static_cast<D>(value);
    }
}

template <typename S, typename D>
void run_lut(const TestConfig& cfg) {
    RpptDesc srcDesc = make_src_descriptor(cfg);  // RPP takes a non-const ptr
    RpptDesc dstDesc = make_dst_descriptor(cfg);
    const std::size_t srcBytes = byte_size(srcDesc, cfg.dtype);
    const std::size_t dstBytes = byte_size(dstDesc, cfg.dtypeOut);

    // The table is host/pinned memory even for HIP (the API keeps lutPtr host-side).
    PinnedArray<D> lut(cfg.backend, 65536);
    fill_lut<D>(lut.data(), cfg.dtypeOut);

    PinnedArray<RpptROI> roi(cfg.backend, cfg.size.n);
    const std::vector<RpptROI> roiVec = make_roi(srcDesc, cfg.roi);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) roi[i] = roiVec[i];

    std::vector<S> input(element_count(srcDesc));
    std::vector<D> golden(element_count(dstDesc)), actual(element_count(dstDesc));
    fill_input<S>(input.data(), input.size(), cfg.dtype);
    lut_reference<S, D>(input.data(), srcDesc, golden.data(), dstDesc, cfg.dtype, roi.data(), XYWH,
                        lut.data());

    DeviceTensor src(cfg.backend, srcBytes), dst(cfg.backend, dstBytes);
    src.write(input.data(), srcBytes);
    dst.write(golden.data(), dstBytes);  // define outside-ROI dst to mirror the golden

    RppHandle handle(cfg.backend, cfg.size.n);
    ASSERT_EQ(rppt_lut(src.ptr(), &srcDesc, dst.ptr(), &dstDesc, lut.data(), roi.data(), XYWH,
                       handle.get(), cfg.backend),
              RPP_SUCCESS);

    handle.sync();  // drain the op's stream before copying results back
    dst.read(actual.data(), dstBytes);

    // A look-up is bit-exact, so zero tolerance.
    EXPECT_TRUE(compare_roi<D>(actual.data(), golden.data(), dstDesc, roi.data(), XYWH, 0.0));
}

}  // namespace

// Full name: Image_Color/LutTest.Correctness/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>
class LutTest : public SkipListTest<TestConfig> {};

TEST_P(LutTest, Correctness) {
    const auto& cfg = GetParam();
    dispatch_dtype<DType::U8, DType::I8>(cfg.dtype, [&](auto s) {
        dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(cfg.dtypeOut, [&](auto d) {
            run_lut<Element<decltype(s)>, Element<decltype(d)>>(cfg);
        });
    });
}

// Integer sources only: the 256-entry intensity index is unambiguous there, whereas float
// indexing is not defined by the public API. Same-layout cases plus both directions of the fused
// output-layout conversion.
const std::vector<DTypeConv> kLutDTypes{{DType::U8, DType::U8},
                                        {DType::U8, DType::F16},
                                        {DType::U8, DType::F32},
                                        {DType::I8, DType::I8}};

INSTANTIATE_TEST_SUITE_P(Image_Color, LutTest,
                         ::testing::ValuesIn(concat_configs({
                             make_configs(kLutDTypes, presets::kLayoutsFullConv,
                                          {Roi::Full, Roi::Partial}, {presets::kTailWidthSize}),
                             make_configs(kLutDTypes, presets::kLayoutsFull,
                                          {Roi::Full, Roi::Partial},
                                          {presets::kDefaultSize, presets::kSubVectorSize}),
                         })),
                         config_param_name);
