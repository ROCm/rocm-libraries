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
#include <vector>

#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/dtype.hpp"
#include "framework/reduction.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"
#include "reference/tensor_sum_ref.hpp"

using namespace rpptest;

namespace {

// Integer sums are exact (64-bit accumulator); floats allow accumulation-order differences.
constexpr Tolerance kTensorSumTolerance = tolerance(0.0, 1e-1, 1e-1);

// Tin is the source element type; Tout is the op's output type (U8->Rpp64u, I8->Rpp64s,
// F16/F32->Rpp32f).
template <typename Tin, typename Tout>
void run_tensor_sum(const TestConfig& cfg) {
    RpptDesc desc = make_src_descriptor(cfg);  // RPP takes a non-const ptr
    const std::size_t count = element_count(desc);
    const std::size_t bytes = byte_size(desc, cfg.dtype);
    const std::size_t outLen = reduction_length(desc);

    PinnedArray<RpptROI> roi(cfg.backend, cfg.size.n);
    const std::vector<RpptROI> roiVec = make_roi(desc, cfg.roi);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) roi[i] = roiVec[i];

    std::vector<Tin> input(count);
    fill_input<Tin>(input.data(), count, cfg.dtype);
    const std::vector<double> golden =
        tensor_sum_reference<Tin>(input.data(), desc, roi.data(), XYWH);

    DeviceTensor src(cfg.backend, bytes);
    src.write(input.data(), bytes);
    PinnedArray<Tout> out(cfg.backend, outLen);
    for (std::size_t i = 0; i < outLen; ++i) out[i] = static_cast<Tout>(0);

    RppHandle handle(cfg.backend, cfg.size.n);
    ASSERT_EQ(rppt_tensor_sum(src.ptr(), &desc, out.data(), static_cast<Rpp32u>(outLen), roi.data(),
                              XYWH, handle.get(), cfg.backend),
              RPP_SUCCESS);

    handle.sync();  // pinned output is then directly readable on the host

    EXPECT_TRUE(compare_reduction<Tout>(out.data(), golden, kTensorSumTolerance(cfg.dtype)));
}

}  // namespace

// Full name:
// Image_Statistical/TensorSumTest.Correctness/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>
class TensorSumTest : public SkipListTest<TestConfig> {};

TEST_P(TensorSumTest, Correctness) {
    const TestConfig cfg = GetParam();
    switch (cfg.dtype) {
        case DType::U8:
            run_tensor_sum<Rpp8u, Rpp64u>(cfg);
            break;
        case DType::F16:
            run_tensor_sum<Rpp16f, Rpp32f>(cfg);
            break;
        case DType::F32:
            run_tensor_sum<Rpp32f, Rpp32f>(cfg);
            break;
        case DType::I8:
            run_tensor_sum<Rpp8s, Rpp64s>(cfg);
            break;
        default:
            FAIL() << "unsupported dtype for tensor_sum";
    }
}

INSTANTIATE_TEST_SUITE_P(
    Image_Statistical, TensorSumTest,
    ::testing::ValuesIn(make_configs(
        {DType::U8, DType::F16, DType::F32, DType::I8}, {Layout::PKD3, Layout::PLN3, Layout::PLN1},
        {Roi::Full, Roi::Partial},
        // 137x167 spans several HIP blocks in x and y.
        {presets::kDefaultSize, presets::kTailWidthSize, presets::kSubVectorSize, {2, 137, 167}})),
    config_param_name);

// HOST float sums merge partials in a fixed order, so the thread count must not change a bit.
TEST(TensorSumThreadTest, HostF32IndependentOfThreadCount) {
    const TestConfig cfg{RPP_HOST_BACKEND, DType::F32, DType::F32,   Layout::PKD3,
                         Layout::PKD3,     Roi::Full,  {1, 240, 320}};
    RpptDesc desc = make_src_descriptor(cfg);
    const std::size_t outLen = reduction_length(desc);
    std::vector<RpptROI> roi = make_roi(desc, cfg.roi);
    std::vector<Rpp32f> input(element_count(desc));
    fill_input<Rpp32f>(input.data(), input.size(), cfg.dtype);

    auto sum = [&](Rpp32u threads) {
        std::vector<Rpp32f> out(outLen);
        RppHandle handle(cfg.backend, cfg.size.n, threads);
        EXPECT_EQ(rppt_tensor_sum(input.data(), &desc, out.data(), static_cast<Rpp32u>(outLen),
                                  roi.data(), XYWH, handle.get(), cfg.backend),
                  RPP_SUCCESS);
        return out;
    };
    const std::vector<Rpp32f> one = sum(1), many = sum(8);
    EXPECT_EQ(std::memcmp(one.data(), many.data(), outLen * sizeof(Rpp32f)), 0);
}
