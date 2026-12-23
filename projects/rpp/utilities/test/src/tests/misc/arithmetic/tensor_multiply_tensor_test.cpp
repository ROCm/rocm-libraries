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
#include "reference/arithmetic_tensor_ref.hpp"

using namespace rpptest;

namespace {

// Full-range integer operands would saturate almost every product, so integer fills are folded to
// keep most products representable while some still saturate.
template <typename T>
void fill_operand(T* buf, const RpptGenericDesc& d, DType dt, int operand) {
    fill_input_nd<T>(buf, d, dt, operand - 1);
    if constexpr (std::is_integral_v<T>) {
        const int modulus = sizeof(T) == 1   ? (std::is_signed_v<T> ? 15 : 19)
                            : sizeof(T) == 2 ? 300
                                             : 70000;
        for_each_nd_coord(d, [&](const NdDims& coord) {
            T& v = buf[nd_offset(d, coord)];
            v = static_cast<T>(v % static_cast<T>(modulus));
        });
    }
}

// Integer results are exact.
Bound bound_for(DType dt) {
    if (dt == DType::F32) return {1e-5, 1e-6};
    if (dt == DType::F16) return {2e-3, 2e-3};
    return {};
}

template <typename T>
void run_tensor_multiply_tensor(const NdConfig& cfg, const BinaryNdParams& params) {
    const NdDims dims1 = nd_operand_dims(cfg, params.mode, 1);
    const NdDims dims2 = nd_operand_dims(cfg, params.mode, 2);
    const NdDims outDims = nd_broadcast_dims(dims1, dims2);

    GenericDescriptor desc1(cfg.backend, dims1, cfg.dtypeIn, RpptLayout::NCHW,
                            nd_pad_axis(dims1, params.padded));
    GenericDescriptor desc2(cfg.backend, dims2, cfg.dtypeIn, RpptLayout::NCHW,
                            nd_pad_axis(dims2, params.padded));
    GenericDescriptor descOut(cfg.backend, outDims, cfg.dtypeOut, RpptLayout::NCHW,
                              nd_pad_axis(outDims, params.padded));

    // The output starts zeroed on both sides, so elements outside the ROI window must stay zero.
    std::vector<T> input1(generic_element_count(*desc1)), input2(generic_element_count(*desc2));
    std::vector<T> golden(generic_element_count(*descOut)), actual(golden.size());
    fill_operand<T>(input1.data(), *desc1, cfg.dtypeIn, 1);
    fill_operand<T>(input2.data(), *desc2, cfg.dtypeIn, 2);

    const std::vector<Rpp32u> roiVec1 = make_nd_roi_tensor(dims1, params.roi);
    const std::vector<Rpp32u> roiVec2 = make_nd_roi_tensor(dims2, params.roi);
    arithmetic_tensor_reference(input1.data(), input2.data(), golden.data(), *descOut, *desc1,
                                *desc2, roiVec1, roiVec2, ArithmeticTensorOp::Multiply);

    PinnedArray<Rpp32u> roi1(cfg.backend, roiVec1.size()), roi2(cfg.backend, roiVec2.size());
    for (std::size_t i = 0; i < roiVec1.size(); ++i) roi1[i] = roiVec1[i];
    for (std::size_t i = 0; i < roiVec2.size(); ++i) roi2[i] = roiVec2[i];

    const std::size_t bytes1 = generic_byte_size(*desc1, cfg.dtypeIn);
    const std::size_t bytes2 = generic_byte_size(*desc2, cfg.dtypeIn);
    const std::size_t bytesOut = generic_byte_size(*descOut, cfg.dtypeOut);
    DeviceTensor src1(cfg.backend, bytes1), src2(cfg.backend, bytes2), dst(cfg.backend, bytesOut);
    src1.write(input1.data(), bytes1);
    src2.write(input2.data(), bytes2);
    dst.write(actual.data(), bytesOut);

    RppHandle handle(cfg.backend, outDims[0]);
    ASSERT_EQ(rppt_tensor_multiply_tensor(src1.ptr(), src2.ptr(), desc1.get(), desc2.get(), dst.ptr(),
                                          descOut.get(), to_rpp_broadcast(params.mode), roi1.data(),
                                          roi2.data(), handle.get(), cfg.backend),
              RPP_SUCCESS);

    handle.sync();  // drain the op's stream before copying results back
    dst.read(actual.data(), bytesOut);

    EXPECT_TRUE(compare_nd<T>(actual.data(), golden.data(), *descOut, bound_for(cfg.dtypeIn)));
}

}  // namespace

// Full name:
// Misc_Arithmetic/TensorMultiplyTensorTest.Correctness/<Backend>_<DTypeConv>_<Rank>_<Broadcast>_<Roi>[_Padded]_<Shape>
class TensorMultiplyTensorTest : public SkipListTest<NdWithParams<BinaryNdParams>> {};

TEST_P(TensorMultiplyTensorTest, Correctness) {
    const NdConfig cfg = GetParam().cfg;
    dispatch_dtype<DType::U8, DType::I8, DType::U16, DType::I16, DType::U32, DType::I32, DType::F16,
                   DType::F32>(cfg.dtypeIn, [&](auto tag) {
        run_tensor_multiply_tensor<Element<decltype(tag)>>(cfg, GetParam().op);
    });
}

INSTANTIATE_TEST_SUITE_P(Misc_Arithmetic, TensorMultiplyTensorTest,
                         ::testing::ValuesIn(nd_with_params<BinaryNdParams>(
                             make_nd_configs({DType::U8, DType::I8, DType::U16, DType::I16,
                                              DType::U32, DType::I32, DType::F16, DType::F32},
                                             {2, 3, 4}, {NdShape::VectorAligned, NdShape::Tail}),
                             binary_nd_params())),
                         nd_op_config_name<BinaryNdParams>);
