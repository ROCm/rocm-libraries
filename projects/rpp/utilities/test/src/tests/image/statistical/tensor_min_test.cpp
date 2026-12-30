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

#include <algorithm>
#include <string>
#include <vector>

#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/dtype.hpp"
#include "framework/reduction.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"
#include "reference/tensor_min_ref.hpp"

using namespace rpptest;

namespace {

// Default: the framework fill. OneSided: varied values all positive, so a result slot left at 0
// beats the true min. LastRow: the min sits in the last ROI row, so a stage that ignores the lower
// rows of a large image returns the wrong value.
enum class Fill { Default, OneSided, LastRow };

// Tin is the source element type; Tout is the op's output element type.
template <typename Tin, typename Tout>
void run_tensor_min(const TestConfig& cfg, Fill fill = Fill::Default) {
    RpptDesc desc = make_src_descriptor(cfg);  // RPP takes a non-const ptr
    const std::size_t count = element_count(desc);
    const std::size_t bytes = byte_size(desc, cfg.dtype);
    const std::size_t outLen = reduction_length(desc);

    PinnedArray<RpptROI> roi(cfg.backend, cfg.size.n);
    const std::vector<RpptROI> roiVec = make_roi(desc, cfg.roi);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) roi[i] = roiVec[i];

    std::vector<Tin> filled(count);
    fill_input<Tin>(filled.data(), count, cfg.dtype);
    RoiValueRange range = roi_value_range(cfg.dtype);
    if (fill == Fill::OneSided) {
        make_one_sided(filled, cfg.dtype, 1);
        range = one_sided_range(cfg.dtype, 1);
    }
    // Everything outside the ROI, row padding included, is more extreme than anything inside it, so
    // a read that leaks out of the ROI changes the result.
    std::vector<Tin> input =
        poison_outside_roi(filled, desc, roi.data(), XYWH, outside_low(cfg.dtype), range);
    if (fill == Fill::LastRow) make_row_gradient(input, desc, roi.data(), XYWH, range, false);
    const std::vector<double> golden =
        tensor_min_reference<Tin>(input.data(), desc, roi.data(), XYWH);

    DeviceTensor src(cfg.backend, bytes);
    src.write(input.data(), bytes);
    PinnedArray<Tout> out(cfg.backend, outLen);
    // A sentinel that differs from the expected result, so an output that is never written fails.
    for (std::size_t i = 0; i < outLen; ++i) out[i] = static_cast<Tout>(golden[i] == 0.0 ? 1 : 0);

    RppHandle handle(cfg.backend, cfg.size.n);
    ASSERT_EQ(rppt_tensor_min(src.ptr(), &desc, out.data(), static_cast<Rpp32u>(outLen), roi.data(),
                              XYWH, handle.get(), cfg.backend),
              RPP_SUCCESS);

    handle.sync();  // pinned output is then directly readable on the host

    // Selects an existing element, so bit-exact.
    EXPECT_TRUE(compare_reduction<Tout>(out.data(), golden, kExact(cfg.dtype)));
}

}  // namespace

// Full name:
// Image_Statistical/TensorMinTest.Correctness/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>
class TensorMinTest : public SkipListTest<TestConfig> {};

TEST_P(TensorMinTest, Correctness) {
    const TestConfig cfg = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(cfg.dtype, [&](auto tag) {
        run_tensor_min<Element<decltype(tag)>, Element<decltype(tag)>>(cfg);
    });
}

// The framework maps PKD3 to three channels, so NHWC with c == 1 (PKD1) is its own layout. Only the
// HIP kernel is covered: HOST tensor_min does not support NHWC c == 1 yet.
static std::vector<TestConfig> hip_only(std::vector<TestConfig> configs) {
    configs.erase(std::remove_if(configs.begin(), configs.end(),
                                 [](const TestConfig& c) { return c.backend != RPP_HIP_BACKEND; }),
                  configs.end());
    return configs;
}

INSTANTIATE_TEST_SUITE_P(
    Image_Statistical, TensorMinTest,
    ::testing::ValuesIn(concat_configs({
        make_configs({DType::U8, DType::F16, DType::F32, DType::I8},
                     {Layout::PKD3, Layout::PLN3, Layout::PLN1}, {Roi::Full, Roi::Partial},
                     // Small shapes give fewer than 8 stage-1 blocks per image and,
                     // at 2x2 and 5x7, an ROI narrower than one 8-pixel vector.
                     {{2, 160, 160}, {2, 137, 167}, {2, 36, 48}, {2, 5, 7}, {2, 2, 2}}),
        hip_only(make_configs({DType::U8, DType::F16, DType::F32, DType::I8}, {Layout::PKD1},
                              {Roi::Full, Roi::Partial},
                              {{2, 160, 160}, {2, 137, 167}, {2, 36, 48}, {2, 5, 7}, {2, 2, 2}})),
    })),
    config_param_name);

struct TensorMinFillParams {
    Fill fill;
    std::string name() const {
        return fill == Fill::OneSided ? "Positive" : "LastRow";
    }
};

// Full name:
// Image_Statistical/TensorMinFillTest.Correctness/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Fill>
class TensorMinFillTest : public SkipListTest<WithParams<TensorMinFillParams>> {};

TEST_P(TensorMinFillTest, Correctness) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(p.cfg.dtype, [&](auto tag) {
        run_tensor_min<Element<decltype(tag)>, Element<decltype(tag)>>(p.cfg, p.op.fill);
    });
}

namespace {

std::vector<WithParams<TensorMinFillParams>> tensor_min_fill_cases() {
    // One-sided data in a ROI smaller than the image, so whole 128x16 blocks lie outside it. U8 has
    // no negative values, so it only appears in the large-image cases.
    auto cases = with_params<TensorMinFillParams>(
        make_configs({DType::I8, DType::F16, DType::F32},
                     {Layout::PKD3, Layout::PLN3, Layout::PLN1}, {Roi::Partial},
                     {{2, 160, 160}, {2, 137, 167}}),
        {TensorMinFillParams{Fill::OneSided}});
    // 3840x2160 gives 30 x 135 = 4050 stage-1 partials, more than the 2048 stage 2 reads in one
    // pass.
    for (const auto& c : with_params<TensorMinFillParams>(
             make_configs({DType::U8, DType::F32}, {Layout::PKD3, Layout::PLN3, Layout::PLN1},
                          {Roi::Full}, {{1, 2160, 3840}}),
             {TensorMinFillParams{Fill::LastRow}}))
        cases.push_back(c);
    return cases;
}

}  // namespace

INSTANTIATE_TEST_SUITE_P(Image_Statistical, TensorMinFillTest,
                         ::testing::ValuesIn(tensor_min_fill_cases()),
                         op_config_name<TensorMinFillParams>);
