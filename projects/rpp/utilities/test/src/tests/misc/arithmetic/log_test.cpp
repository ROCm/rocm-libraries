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
#include "framework/dtype.hpp"
#include "framework/nd_config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "reference/log_ref.hpp"

using namespace rpptest;

namespace {

template <typename Tin, typename Tout>
void run_log(const NdConfig& cfg, const UnaryNdParams& params) {
    const NdDims dims = nd_extents(cfg);
    const int pad = nd_pad_axis(dims, params.padded);
    GenericDescriptor srcDesc(cfg.backend, dims, cfg.dtypeIn, RpptLayout::NCHW, pad);
    GenericDescriptor dstDesc(cfg.backend, dims, cfg.dtypeOut, RpptLayout::NCHW, pad);

    // The output starts zeroed on both sides, so elements outside the ROI window must stay zero.
    std::vector<Tin> input(generic_element_count(*srcDesc));
    std::vector<Tout> golden(generic_element_count(*dstDesc)), actual(golden.size());
    fill_input_nd<Tin>(input.data(), *srcDesc, cfg.dtypeIn);

    const std::vector<Rpp32u> roiVec = make_nd_roi_tensor(dims, params.roi);
    log_reference<Tin, Tout>(input.data(), golden.data(), *srcDesc, *dstDesc, roiVec);
    PinnedArray<Rpp32u> roi(cfg.backend, roiVec.size());
    for (std::size_t i = 0; i < roiVec.size(); ++i) roi[i] = roiVec[i];

    const std::size_t srcBytes = generic_byte_size(*srcDesc, cfg.dtypeIn);
    const std::size_t dstBytes = generic_byte_size(*dstDesc, cfg.dtypeOut);
    DeviceTensor src(cfg.backend, srcBytes), dst(cfg.backend, dstBytes);
    src.write(input.data(), srcBytes);
    dst.write(actual.data(), dstBytes);

    RppHandle handle(cfg.backend, dims[0]);
    ASSERT_EQ(rppt_log(src.ptr(), srcDesc.get(), dst.ptr(), dstDesc.get(), roi.data(),
                       handle.get(), cfg.backend),
              RPP_SUCCESS);

    handle.sync();  // drain the op's stream before copying results back
    dst.read(actual.data(), dstBytes);

    EXPECT_TRUE(compare_nd<Tout>(actual.data(), golden.data(), *dstDesc,
                                 cfg.dtypeOut == DType::F16 ? Bound{8e-3, 2e-3} : Bound{1e-5, 1e-6}));
}

}  // namespace

// Full name:
// Misc_Arithmetic/LogTest.Correctness/<Backend>_<DTypeConv>_<Rank>_<Roi>[_Padded]_<Shape>
class LogTest : public SkipListTest<NdWithParams<UnaryNdParams>> {};

TEST_P(LogTest, Correctness) {
    const NdConfig cfg = GetParam().cfg;
    dispatch_dtype<DType::U8, DType::I8, DType::F16, DType::F32>(cfg.dtypeIn, [&](auto tag) {
        using Tin = Element<decltype(tag)>;
        using Tout = std::conditional_t<std::is_same_v<Tin, Rpp16f>, Rpp16f, Rpp32f>;
        run_log<Tin, Tout>(cfg, GetParam().op);
    });
}

INSTANTIATE_TEST_SUITE_P(Misc_Arithmetic, LogTest,
                         ::testing::ValuesIn(nd_with_params<UnaryNdParams>(
                             make_nd_configs({{DType::U8, DType::F32},
                                              {DType::I8, DType::F32},
                                              {DType::F16, DType::F16},
                                              {DType::F32, DType::F32}},
                                             {2, 3, 4}, {NdShape::VectorAligned, NdShape::Tail}),
                             unary_nd_params())),
                         nd_op_config_name<UnaryNdParams>);
