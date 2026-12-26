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

#include <cstring>
#include <string>
#include <vector>

#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/dtype.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "reference/channel_permute_ref.hpp"

using namespace rpptest;

namespace {

// Output channel i takes source channel order[i]; each value in 0..2 (documented range).
// tight: rows carry no padding and dst is followed by a guard region that must stay untouched.
struct ChannelPermuteParams {
    Rpp32u order[3];
    bool tight = false;
    std::string name() const {
        return "perm" + std::to_string(order[0]) + std::to_string(order[1]) +
               std::to_string(order[2]) + (tight ? "_tight" : "");
    }
};

constexpr std::size_t kGuardBytes = 256;
constexpr unsigned char kGuardByte = 0xA5;

template <typename T>
void run_channel_permute(const TestConfig& cfg, const ChannelPermuteParams& op) {
    RpptDesc srcDesc = make_src_descriptor(cfg, !op.tight);  // RPP takes a non-const ptr
    RpptDesc dstDesc = make_dst_descriptor(cfg, !op.tight);
    const std::size_t count = element_count(srcDesc);
    const std::size_t bytes = byte_size(srcDesc, cfg.dtype);
    const std::size_t guardElems = op.tight ? kGuardBytes / sizeof(T) : 0;

    // permutationTensor holds n contiguous per-image triples. The op takes no ROI; roi only drives
    // the golden over the full frame.
    PinnedArray<Rpp32u> perm(cfg.backend, 3 * cfg.size.n);
    PinnedArray<RpptROI> roi(cfg.backend, cfg.size.n);
    const std::vector<RpptROI> roiVec = make_roi(srcDesc, cfg.roi);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) {
        perm[i * 3 + 0] = op.order[0];
        perm[i * 3 + 1] = op.order[1];
        perm[i * 3 + 2] = op.order[2];
        roi[i] = roiVec[i];
    }

    std::vector<T> input(count), golden(count), actual(count + guardElems);
    fill_input<T>(input.data(), count, cfg.dtype);
    golden = input;
    channel_permute_reference<T>(input.data(), srcDesc, golden.data(), dstDesc, perm.data(),
                                 roi.data(), XYWH);

    // dst is pre-filled with a distinct pattern so a no-op kernel would be caught. A tight dst is
    // followed by guard bytes that no store may change.
    const std::size_t dstBytes = bytes + guardElems * sizeof(T);
    DeviceTensor src(cfg.backend, bytes), dst(cfg.backend, dstBytes);
    src.write(input.data(), bytes);
    std::vector<T> dstInit(count + guardElems);
    fill_input<T>(dstInit.data(), count, cfg.dtype, /*salt=*/1);
    if (op.tight) {
        auto* guard = reinterpret_cast<unsigned char*>(dstInit.data() + count);
        std::memset(guard, kGuardByte, guardElems * sizeof(T));
    }
    dst.write(dstInit.data(), dstBytes);

    RppHandle handle(cfg.backend, cfg.size.n);
    ASSERT_EQ(rppt_channel_permute(src.ptr(), &srcDesc, dst.ptr(), &dstDesc, perm.data(),
                                   handle.get(), cfg.backend),
              RPP_SUCCESS);

    handle.sync();  // drain the op's stream before copying results back
    dst.read(actual.data(), dstBytes);

    // Pure reordering, so bit-exact. HOST_I8toI8_PKD3 can fail because the HOST I8 packed kernel
    // reads out of bounds for a few elements; do not loosen the tolerance to hide it.
    EXPECT_TRUE(compare_roi<T>(actual.data(), golden.data(), dstDesc, roi.data(), XYWH, 0.0));
    if (op.tight) {
        EXPECT_EQ(
            std::memcmp(actual.data() + count, dstInit.data() + count, guardElems * sizeof(T)), 0)
            << "dst written past its end";
    }
}

// Padded cases over the standard grid, plus tight HOST U8 cases for the PLN3->PKD3 store helper:
// it writes 4 bytes past a 96-byte group, which reaches past dst when a row ends on a group
// boundary (NHWC->NHWC at width % 32 == 0, NCHW->NHWC at width % 96 == 0). The suite's padded rows
// and its widths 13/48/55 never get there. One image keeps the overrun deterministic.
std::vector<WithParams<ChannelPermuteParams>> channel_permute_cases() {
    auto cases = with_params<ChannelPermuteParams>(
        concat_configs({
            make_configs(presets::kDefaultDTypes, presets::kLayouts3ChConv, {Roi::Full},
                         {presets::kTailWidthSize}),
            make_configs(presets::kDefaultDTypes, presets::kLayouts3Ch, {Roi::Full},
                         {presets::kDefaultSize, presets::kSubVectorSize}),
        }),
        {ChannelPermuteParams{{2, 0, 1}}});
    std::vector<TestConfig> tight;
    for (const TestConfig& c : make_configs({DType::U8}, presets::kLayouts3ChConv, {Roi::Full},
                                            {Size{1, 16, 32}, Size{1, 16, 96}}))
        if (c.backend == RPP_HOST_BACKEND) tight.push_back(c);
    for (const auto& c :
         with_params<ChannelPermuteParams>(tight, {ChannelPermuteParams{{2, 0, 1}, true}}))
        cases.push_back(c);
    return cases;
}

}  // namespace

// Full name:
// Image_DataExchange/ChannelPermuteTest.Correctness/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Perm>
class ChannelPermuteTest : public SkipListTest<WithParams<ChannelPermuteParams>> {};

TEST_P(ChannelPermuteTest, Correctness) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_channel_permute<Element<decltype(tag)>>(p.cfg, p.op); });
}

// channel_permute is 3-channel only (c = 3) and takes no ROI, so PLN1 and Partial are not
// instantiated. A rotation {2,0,1} moves every channel and is sensitive to the mapping direction.
// Same-layout cases plus both directions of the fused output-layout conversion.
INSTANTIATE_TEST_SUITE_P(Image_DataExchange, ChannelPermuteTest,
                         ::testing::ValuesIn(channel_permute_cases()),
                         op_config_name<ChannelPermuteParams>);
