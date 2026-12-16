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
#include "framework/tolerance.hpp"
#include "reference/random_erase_ref.hpp"

using namespace rpptest;

namespace {

template <typename T>
void run_random_erase(const TestConfig& cfg) {
    const Rpp32u channels = static_cast<Rpp32u>(channels_of(cfg.layoutIn));
    RpptDesc srcDesc = make_src_descriptor(cfg);  // RPP takes a non-const ptr
    RpptDesc dstDesc = make_dst_descriptor(cfg);
    const std::size_t count = element_count(srcDesc);
    const std::size_t bytes = byte_size(srcDesc, cfg.dtype);

    PinnedArray<RpptROI> roi(cfg.backend, cfg.size.n);
    const std::vector<RpptROI> roiVec = make_roi(srcDesc, cfg.roi);
    for (Rpp32u n = 0; n < cfg.size.n; ++n) roi[n] = roiVec[n];

    // One box per image inside its ROI. The origin is generally not a multiple of 255, so the
    // mod-255 tiling phase is exercised.
    PinnedArray<RpptRoiLtrb> boxes(cfg.backend, cfg.size.n);
    for (Rpp32u n = 0; n < cfg.size.n; ++n) {
        const RoiBounds rb = roi_bounds(roiVec[n], XYWH);
        RpptRoiLtrb b0{};
        b0.lt.x = static_cast<int>(rb.x0 + rb.w / 8);
        b0.lt.y = static_cast<int>(rb.y0 + rb.h / 8);
        b0.rb.x = b0.lt.x + static_cast<int>(rb.w / 4) - 1;
        b0.rb.y = b0.lt.y + static_cast<int>(rb.h / 4) - 1;
        boxes[n] = b0;
    }

    // 255*255*channels elements, non-constant so a wrong tile offset produces a visible diff.
    const std::size_t noiseCount = static_cast<std::size_t>(255) * 255 * channels;
    PinnedArray<T> noiseBuffer(cfg.backend, noiseCount);
    fill_input<T>(noiseBuffer.data(), noiseCount, cfg.dtype, /*salt=*/17);

    std::vector<T> input(count), golden(count), actual(count);
    fill_input<T>(input.data(), count, cfg.dtype);
    golden = input;
    random_erase_reference<T>(input.data(), srcDesc, golden.data(), dstDesc, cfg.dtype, roi.data(),
                              XYWH, boxes.data(), noiseBuffer.data());

    DeviceTensor src(cfg.backend, bytes), dst(cfg.backend, bytes);
    src.write(input.data(), bytes);
    dst.write(input.data(), bytes);  // define outside-ROI dst to mirror the golden

    RppHandle handle(cfg.backend, cfg.size.n);
    ASSERT_EQ(rppt_random_erase(src.ptr(), &srcDesc, dst.ptr(), &dstDesc, boxes.data(),
                                static_cast<void*>(noiseBuffer.data()), roi.data(), XYWH,
                                handle.get(), cfg.backend),
              RPP_SUCCESS);

    handle.sync();  // drain the op's stream before copying results back
    dst.read(actual.data(), bytes);

    EXPECT_TRUE(
        compare_roi<T>(actual.data(), golden.data(), dstDesc, roi.data(), XYWH, kExact(cfg.dtype)));
}

}  // namespace

// Full name:
// Image_Effects/RandomEraseTest.Correctness/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>
//
// The caller supplies both the box and the noise, so the op is deterministic.
class RandomEraseTest : public SkipListTest<TestConfig> {};

TEST_P(RandomEraseTest, Correctness) {
    const auto& cfg = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        cfg.dtype, [&](auto tag) { run_random_erase<Element<decltype(tag)>>(cfg); });
}

// Same-layout cases plus both directions of the fused output-layout conversion.
INSTANTIATE_TEST_SUITE_P(
    Image_Effects, RandomEraseTest,
    ::testing::ValuesIn(concat_configs({
        make_configs({DType::U8, DType::F16, DType::F32, DType::I8}, presets::kLayoutsFullConv,
                     {Roi::Full, Roi::Partial}, {presets::kTailWidthSize}),
        make_configs({DType::U8, DType::F16, DType::F32, DType::I8}, presets::kLayoutsFull,
                     {Roi::Full, Roi::Partial}, {presets::kDefaultSize, presets::kSubVectorSize}),
        // Boxes that cross the tile's wrap at 255 in both directions.
        make_configs({DType::U8, DType::F32}, presets::kLayoutsFull, {Roi::Full, Roi::Partial},
                     {Size{2, 700, 700}}),
    })),
    config_param_name);
