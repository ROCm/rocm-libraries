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
#include "reference/water_ref.hpp"

using namespace rpptest;

namespace {

// Nearest-neighbour sampling copies source texels verbatim, so every dtype is bit-exact.
constexpr double kTol = 0.0;

// Flat: zero amplitudes, an identity map, separating ROI-placement failures from wave-math ones.
// Wave: amplitudes push border rows/columns off the ROI, exercising the black-fill branch.
// tight: rows carry no padding and dst is followed by a guard region that must stay untouched.
enum class WaterKind { Flat, Wave };

struct WaterParams {
    WaterKind kind;
    bool tight = false;
    std::string name() const {
        return std::string(kind == WaterKind::Flat ? "Flat" : "Wave") + (tight ? "_tight" : "");
    }
    float amplitudeX() const {
        return kind == WaterKind::Wave ? 2.0f : 0.0f;
    }
    float amplitudeY() const {
        return kind == WaterKind::Wave ? 5.0f : 0.0f;
    }
};

constexpr float kFreqX = 5.8f, kFreqY = 1.2f, kPhaseX = 10.0f, kPhaseY = 15.0f;

constexpr std::size_t kGuardBytes = 256;
constexpr unsigned char kGuardByte = 0xA5;

template <typename T>
void run_water(const TestConfig& cfg, const WaterParams& op) {
    RpptDesc srcDesc = make_src_descriptor(cfg, !op.tight);
    RpptDesc dstDesc = make_dst_descriptor(cfg, !op.tight);
    const std::size_t count = element_count(srcDesc);
    const std::size_t bytes = byte_size(srcDesc, cfg.dtype);
    const std::size_t guardElems = op.tight ? kGuardBytes / sizeof(T) : 0;

    PinnedArray<RpptROI> roi(cfg.backend, cfg.size.n);
    const std::vector<RpptROI> roiVec = make_roi(srcDesc, cfg.roi);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) roi[i] = roiVec[i];

    PinnedArray<Rpp32f> amplX(cfg.backend, cfg.size.n), amplY(cfg.backend, cfg.size.n);
    PinnedArray<Rpp32f> freqX(cfg.backend, cfg.size.n), freqY(cfg.backend, cfg.size.n);
    PinnedArray<Rpp32f> phaseX(cfg.backend, cfg.size.n), phaseY(cfg.backend, cfg.size.n);
    for (Rpp32u n = 0; n < cfg.size.n; ++n) {
        amplX[n] = op.amplitudeX();
        amplY[n] = op.amplitudeY();
        freqX[n] = kFreqX;
        freqY[n] = kFreqY;
        phaseX[n] = kPhaseX;
        phaseY[n] = kPhaseY;
    }

    // The op writes the ROI-sized region at the destination origin; only that region is compared.
    std::vector<T> input(count), dstInit(count + guardElems), golden(count + guardElems),
        actual(count + guardElems);
    fill_input<T>(input.data(), count, cfg.dtype);
    fill_input<T>(dstInit.data(), count, cfg.dtype, /*salt=*/1);
    std::memset(dstInit.data() + count, kGuardByte, guardElems * sizeof(T));
    golden = dstInit;
    water_reference<T>(input.data(), srcDesc, golden.data(), dstDesc, cfg.dtype, roi.data(), XYWH,
                       amplX.data(), amplY.data(), freqX.data(), freqY.data(), phaseX.data(),
                       phaseY.data());

    const std::size_t dstBytes = bytes + guardElems * sizeof(T);
    DeviceTensor src(cfg.backend, bytes), dst(cfg.backend, dstBytes);
    src.write(input.data(), bytes);
    dst.write(dstInit.data(), dstBytes);

    RppHandle handle(cfg.backend, cfg.size.n);
    ASSERT_EQ(rppt_water(src.ptr(), &srcDesc, dst.ptr(), &dstDesc, amplX.data(), amplY.data(),
                         freqX.data(), freqY.data(), phaseX.data(), phaseY.data(), roi.data(), XYWH,
                         handle.get(), cfg.backend),
              RPP_SUCCESS);

    handle.sync();
    dst.read(actual.data(), dstBytes);

    // Uses the test's own ROI copy in case the backend rewrites the op's ROI to LTRB in place.
    EXPECT_TRUE(compare_roi<T>(actual.data(), golden.data(), dstDesc, roiVec.data(), XYWH, kTol));
    if (op.tight)
        EXPECT_EQ(
            std::memcmp(actual.data() + count, dstInit.data() + count, guardElems * sizeof(T)), 0)
            << "dst written past its end";
}

// The standard grid, plus tight HOST U8/I8 cases for the packed-output loops: they store 32 bytes
// per 8 pixels, so when fewer than 3 pixels follow the last group (width % 8 is 0, 1 or 2) the last
// row writes past dst, or onto the next image. The suite's padded rows hide it. One image keeps the
// overrun deterministic.
std::vector<WithParams<WaterParams>> water_cases() {
    auto cases = with_params<WaterParams>(
        concat_configs({
            make_configs({DType::U8, DType::F16, DType::F32}, presets::kLayoutsFullConv,
                         {Roi::Full, Roi::Partial}, {presets::kTailWidthSize}),
            make_configs({DType::U8, DType::F16, DType::F32}, presets::kLayoutsFull,
                         {Roi::Full, Roi::Partial},
                         {presets::kDefaultSize, presets::kSubVectorSize}),
        }),
        {WaterParams{WaterKind::Flat}, WaterParams{WaterKind::Wave}});
    // I8 Wave is skipped (skip_list.hpp, #18639): it compares out-of-image pixels against -128
    // while the kernel writes 0.
    for (DType dt : {DType::U8, DType::I8}) {
        std::vector<TestConfig> tight;
        for (const TestConfig& c :
             make_configs({dt}, presets::kLayouts3ChConv, {Roi::Full},
                          {Size{1, 16, 9}, Size{1, 16, 10}, Size{1, 16, 16}, Size{1, 16, 17},
                           Size{1, 16, 18}, Size{1, 16, 19}, Size{1, 16, 40}}))
            if (c.backend == RPP_HOST_BACKEND) tight.push_back(c);
        std::vector<WaterParams> params{WaterParams{WaterKind::Flat, true},
                                        WaterParams{WaterKind::Wave, true}};
        for (const auto& c : with_params<WaterParams>(tight, params)) cases.push_back(c);
    }
    return cases;
}

}  // namespace

// Full name:
// Image_Effects/WaterTest.Correctness/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Kind>
class WaterTest : public SkipListTest<WithParams<WaterParams>> {};

TEST_P(WaterTest, Correctness) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_water<Element<decltype(tag)>>(p.cfg, p.op); });
}

// I8 is covered only by the tight Flat cases.
INSTANTIATE_TEST_SUITE_P(Image_Effects, WaterTest, ::testing::ValuesIn(water_cases()),
                         op_config_name<WaterParams>);
