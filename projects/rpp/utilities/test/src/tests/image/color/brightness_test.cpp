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
#include "framework/tolerance.hpp"
#include "reference/brightness_ref.hpp"

using namespace rpptest;

namespace {

// alpha within the documented range 0 <= alpha <= 20; beta within 0 <= beta <= 255.
struct BrightnessParams {
    float alpha, beta;
    std::string name() const {
        return "a" + num_token(alpha) + "_b" + num_token(beta);
    }
};

template <typename T>
void run_brightness(const TestConfig& cfg, const BrightnessParams& op) {
    RpptDesc srcDesc = make_src_descriptor(cfg);  // RPP takes a non-const ptr
    RpptDesc dstDesc = make_dst_descriptor(cfg);
    const std::size_t count = element_count(srcDesc);
    const std::size_t bytes = byte_size(srcDesc, cfg.dtype);

    PinnedArray<Rpp32f> alpha(cfg.backend, cfg.size.n);
    PinnedArray<Rpp32f> beta(cfg.backend, cfg.size.n);
    PinnedArray<RpptROI> roi(cfg.backend, cfg.size.n);
    const std::vector<RpptROI> roiVec = make_roi(srcDesc, cfg.roi);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) {
        alpha[i] = op.alpha;
        beta[i] = op.beta;
        roi[i] = roiVec[i];
    }

    std::vector<T> input(count), golden(count), actual(count);
    fill_input<T>(input.data(), count, cfg.dtype);
    golden = input;
    brightness_reference<T>(input.data(), srcDesc, golden.data(), dstDesc, cfg.dtype, roi.data(),
                            XYWH, op.alpha, op.beta);

    DeviceTensor src(cfg.backend, bytes), dst(cfg.backend, bytes);
    src.write(input.data(), bytes);
    dst.write(input.data(), bytes);  // define outside-ROI dst to mirror the golden

    RppHandle handle(cfg.backend, cfg.size.n);
    ASSERT_EQ(rppt_brightness(src.ptr(), &srcDesc, dst.ptr(), &dstDesc, alpha.data(), beta.data(),
                              roi.data(), XYWH, handle.get(), cfg.backend),
              RPP_SUCCESS);

    handle.sync();  // drain the op's stream before copying results back
    dst.read(actual.data(), bytes);

    EXPECT_TRUE(compare_roi<T>(actual.data(), golden.data(), dstDesc, roi.data(), XYWH,
                               kRoundingTolerance(cfg.dtype)));
}

}  // namespace

// Full name:
// Image_Color/BrightnessTest.Correctness/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Alpha>_<Beta>
class BrightnessTest : public SkipListTest<WithParams<BrightnessParams>> {};

TEST_P(BrightnessTest, Correctness) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_brightness<Element<decltype(tag)>>(p.cfg, p.op); });
}

INSTANTIATE_TEST_SUITE_P(Image_Color, BrightnessTest,
                         ::testing::ValuesIn(with_params<BrightnessParams>(
                             concat_configs({
                                 make_configs(presets::kDefaultDTypes, presets::kLayoutsFullConv,
                                              {Roi::Full, Roi::Partial}, {presets::kTailWidthSize}),
                                 make_configs(presets::kDefaultDTypes, presets::kLayoutsFull,
                                              {Roi::Full, Roi::Partial},
                                              {presets::kDefaultSize, presets::kSubVectorSize}),
                             }),
                             {BrightnessParams{1.75f, 50.0f}})),
                         op_config_name<BrightnessParams>);

// ---- contract cases ----------------------------------------------------------------------------

namespace {

enum class Contract { HandleBatchLarger, Nhwc1Ch, Nchw1ChToNhwc1Ch, LtrbRoi };

struct BrightnessContractParams {
    Contract kind;
    std::string name() const {
        switch (kind) {
            case Contract::HandleBatchLarger:
                return "handleBatchPlus2";
            case Contract::Nhwc1Ch:
                return "nhwc1ch";
            case Contract::Nchw1ChToNhwc1Ch:
                return "nchw1chToNhwc1ch";
            case Contract::LtrbRoi:
                return "ltrb";
        }
        return "unknown";
    }
};

// Images past n that the parameter tensors and buffers are sized for; HandleBatchLarger also
// creates the handle with them. Any write to them is out of bounds.
constexpr Rpp32u kGuardImages = 2;

// The ROI is written at the dst origin, so rows at or past the ROI height, and every guard image,
// must still hold their input. Within a row, RPP may store a full vector past the ROI edge.
template <typename T>
::testing::AssertionResult rows_past_roi_untouched(const T* actual, const T* input,
                                                   const RpptDesc& dd, Rpp32u slots,
                                                   const RpptROI* roi, RpptRoiType roiType) {
    const Rpp32u planes = dd.layout == NCHW ? dd.c : 1;
    for (Rpp32u b = 0; b < slots; ++b) {
        const Rpp32u firstRow = b < dd.n ? roi_bounds(roi[b], roiType).h : 0;
        for (Rpp32u p = 0; p < planes; ++p)
            for (Rpp32u y = firstRow; y < dd.h; ++y) {
                const std::size_t row =
                    plane_base(dd, b, p) + static_cast<std::size_t>(y) * dd.strides.hStride;
                if (std::memcmp(&actual[row], &input[row], dd.strides.hStride * sizeof(T)) != 0)
                    return ::testing::AssertionFailure()
                           << "image " << b << " plane " << p << " row " << y << " was written";
            }
    }
    return ::testing::AssertionSuccess();
}

RpptROI to_ltrb(const RpptROI& r) {
    RpptROI out{};
    out.ltrbROI.lt.x = r.xywhROI.xy.x;
    out.ltrbROI.lt.y = r.xywhROI.xy.y;
    out.ltrbROI.rb.x = r.xywhROI.xy.x + r.xywhROI.roiWidth - 1;
    out.ltrbROI.rb.y = r.xywhROI.xy.y + r.xywhROI.roiHeight - 1;
    return out;
}

template <typename T>
void run_brightness_contract(const TestConfig& cfg, Contract kind) {
    const Rpp32u n = cfg.size.n;
    RpptDesc srcDesc = make_src_descriptor(cfg);
    RpptDesc dstDesc = make_dst_descriptor(cfg);
    if (kind == Contract::Nhwc1Ch || kind == Contract::Nchw1ChToNhwc1Ch) {
        const TensorShape s{n, 1, cfg.size.h, cfg.size.w};
        dstDesc = make_descriptor(s, cfg.dtype, Layout::PKD3);  // NHWC, one channel
        srcDesc = kind == Contract::Nhwc1Ch ? dstDesc : make_descriptor(s, cfg.dtype, Layout::PLN1);
    }
    const Rpp32u slots = n + kGuardImages;
    const Rpp32u handleBatch = kind == Contract::HandleBatchLarger ? slots : n;
    const std::size_t count = static_cast<std::size_t>(slots) * dstDesc.strides.nStride;
    const std::size_t bytes = count * dtype_size(cfg.dtype);
    const float alphaV = 1.75f, betaV = 50.0f;

    PinnedArray<Rpp32f> alpha(cfg.backend, slots);
    PinnedArray<Rpp32f> beta(cfg.backend, slots);
    PinnedArray<RpptROI> roi(cfg.backend, slots);
    const std::vector<RpptROI> roiVec = make_roi(srcDesc, cfg.roi);
    const RpptRoiType roiType = kind == Contract::LtrbRoi ? LTRB : XYWH;
    for (Rpp32u i = 0; i < slots; ++i) {
        alpha[i] = alphaV;
        beta[i] = betaV;
        roi[i] = roiType == LTRB ? to_ltrb(roiVec[i % n]) : roiVec[i % n];
    }
    const std::vector<RpptROI> roiBefore(roi.data(), roi.data() + slots);

    std::vector<T> input(count), golden(count), actual(count);
    fill_input<T>(input.data(), count, cfg.dtype);
    golden = input;
    brightness_reference<T>(input.data(), srcDesc, golden.data(), dstDesc, cfg.dtype,
                            roiBefore.data(), roiType, alphaV, betaV);

    DeviceTensor src(cfg.backend, bytes), dst(cfg.backend, bytes);
    src.write(input.data(), bytes);
    dst.write(input.data(), bytes);

    RppHandle handle(cfg.backend, handleBatch);
    ASSERT_EQ(rppt_brightness(src.ptr(), &srcDesc, dst.ptr(), &dstDesc, alpha.data(), beta.data(),
                              roi.data(), roiType, handle.get(), cfg.backend),
              RPP_SUCCESS);
    handle.sync();
    dst.read(actual.data(), bytes);

    EXPECT_TRUE(compare_roi<T>(actual.data(), golden.data(), dstDesc, roiBefore.data(), roiType,
                               kRoundingTolerance(cfg.dtype)));
    EXPECT_TRUE(rows_past_roi_untouched<T>(actual.data(), input.data(), dstDesc, slots,
                                           roiBefore.data(), roiType));
    EXPECT_EQ(0, std::memcmp(roi.data(), roiBefore.data(), slots * sizeof(RpptROI)))
        << "the caller's ROI buffer was modified";
}

template <typename P>
std::vector<WithParams<P>> join(std::initializer_list<std::vector<WithParams<P>>> sets) {
    std::vector<WithParams<P>> out;
    for (const auto& s : sets) out.insert(out.end(), s.begin(), s.end());
    return out;
}

}  // namespace

// Image_Color/BrightnessContractTest.Contract/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Case>
// The one-channel NHWC cases are gridded under the PLN1 layout token; the case suffix names the
// actual layouts. The 48-wide size keeps HIP's full-vector row-tail store inside the row padding.
class BrightnessContractTest : public SkipListTest<WithParams<BrightnessContractParams>> {};

TEST_P(BrightnessContractTest, Contract) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(p.cfg.dtype, [&](auto tag) {
        run_brightness_contract<Element<decltype(tag)>>(p.cfg, p.op.kind);
    });
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, BrightnessContractTest,
    ::testing::ValuesIn(join<BrightnessContractParams>({
        with_params<BrightnessContractParams>(make_configs(presets::kDefaultDTypes,
                                                           presets::kLayoutsFull, {Roi::Full},
                                                           {presets::kDefaultSize}),
                                              {{Contract::HandleBatchLarger}}),
        with_params<BrightnessContractParams>(
            make_configs(presets::kDefaultDTypes, std::vector<Layout>{Layout::PLN1},
                         {Roi::Full, Roi::Partial}, {presets::kDefaultSize}),
            {{Contract::Nhwc1Ch}, {Contract::Nchw1ChToNhwc1Ch}}),
        with_params<BrightnessContractParams>(make_configs(presets::kDefaultDTypes,
                                                           presets::kLayoutsFull, {Roi::Partial},
                                                           {presets::kDefaultSize}),
                                              {{Contract::LtrbRoi}}),
    })),
    op_config_name<BrightnessContractParams>);

// ---- negative cases ----------------------------------------------------------------------------

namespace {

struct BrightnessNegativeParams {
    Rpp32u channels;
    std::string name() const {
        return std::to_string(channels) + "ch";
    }
};

template <typename T>
void run_brightness_negative(const TestConfig& cfg, Rpp32u channels) {
    const TensorShape s{cfg.size.n, channels, cfg.size.h, cfg.size.w};
    RpptDesc srcDesc = make_descriptor(s, cfg.dtype, cfg.layoutIn);
    RpptDesc dstDesc = make_descriptor(s, cfg.dtype, cfg.layoutOut);
    const std::size_t bytes = byte_size(srcDesc, cfg.dtype);

    PinnedArray<Rpp32f> alpha(cfg.backend, cfg.size.n);
    PinnedArray<Rpp32f> beta(cfg.backend, cfg.size.n);
    PinnedArray<RpptROI> roi(cfg.backend, cfg.size.n);
    const std::vector<RpptROI> roiVec = make_roi(srcDesc, Roi::Full);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) {
        alpha[i] = 1.0f;
        beta[i] = 0.0f;
        roi[i] = roiVec[i];
    }

    std::vector<T> input(byte_size(srcDesc, cfg.dtype) / sizeof(T));
    fill_input<T>(input.data(), input.size(), cfg.dtype);
    DeviceTensor src(cfg.backend, bytes), dst(cfg.backend, bytes);
    src.write(input.data(), bytes);

    RppHandle handle(cfg.backend, cfg.size.n);
    const RppStatus status =
        rppt_brightness(src.ptr(), &srcDesc, dst.ptr(), &dstDesc, alpha.data(), beta.data(),
                        roi.data(), XYWH, handle.get(), cfg.backend);
    handle.sync();
    EXPECT_EQ(status, RPP_ERROR_INVALID_SRC_CHANNELS);
}

}  // namespace

// Image_Color/BrightnessNegativeTest.Negative/<Backend>_<DType>to<DType>_<Layout>_FullRoi_<Size>_<C>ch
// The layout token picks NHWC (PKD3) or NCHW (PLN3); the channel count comes from the suffix.
class BrightnessNegativeTest : public SkipListTest<WithParams<BrightnessNegativeParams>> {};

TEST_P(BrightnessNegativeTest, Negative) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(p.cfg.dtype, [&](auto tag) {
        run_brightness_negative<Element<decltype(tag)>>(p.cfg, p.op.channels);
    });
}

INSTANTIATE_TEST_SUITE_P(
    Image_Color, BrightnessNegativeTest,
    ::testing::ValuesIn(with_params<BrightnessNegativeParams>(
        make_configs(presets::kDefaultDTypes, presets::kLayouts3Ch, {Roi::Full}), {{2}, {4}})),
    op_config_name<BrightnessNegativeParams>);
