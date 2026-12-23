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

#include <string>
#include <vector>

#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/dtype.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"
#include "reference/resize_crop_mirror_ref.hpp"

using namespace rpptest;

namespace {

// The scale is derived from the source ROI, so the partial ROI gives a bigger upscale.
struct ResizeCropMirrorParams {
    Rpp32u dstW, dstH;
    RpptInterpolationType interp;
    Rpp32u mirror;
    std::string tag;
    std::string name() const {
        return tag + "_" + std::to_string(dstW) + "x" + std::to_string(dstH) + "_" +
               interp_token(interp) + "_m" + std::to_string(mirror);
    }
};

// NN copies texels verbatim; the others allow rounding error only.
double resize_crop_mirror_tolerance(DType dt, RpptInterpolationType interp) {
    if (interp == NEAREST_NEIGHBOR) return 0.0;
    return kRoundingTolerance(dt);
}

template <typename T>
void run_resize_crop_mirror(const TestConfig& cfg, const ResizeCropMirrorParams& op) {
    const TensorShape srcShape{cfg.size.n, static_cast<Rpp32u>(channels_of(cfg.layoutIn)),
                               cfg.size.h, cfg.size.w};
    const TensorShape dstShape{cfg.size.n, static_cast<Rpp32u>(channels_of(cfg.layoutOut)), op.dstH,
                               op.dstW};
    RpptDesc srcDesc = make_descriptor(srcShape, cfg.dtype, cfg.layoutIn);
    RpptDesc dstDesc = make_descriptor(dstShape, cfg.dtype, cfg.layoutOut);
    const std::size_t srcCount = element_count(srcDesc), dstCount = element_count(dstDesc);
    const std::size_t srcBytes = byte_size(srcDesc, cfg.dtype);
    const std::size_t dstBytes = byte_size(dstDesc, cfg.dtype);

    PinnedArray<RpptROI> roi(cfg.backend, srcShape.n);
    PinnedArray<RpptImagePatch> dstSizes(cfg.backend, srcShape.n);
    PinnedArray<Rpp32u> mirror(cfg.backend, srcShape.n);
    const std::vector<RpptROI> roiVec = make_roi(srcDesc, cfg.roi);
    for (Rpp32u i = 0; i < srcShape.n; ++i) {
        roi[i] = roiVec[i];
        dstSizes[i] = RpptImagePatch{op.dstW, op.dstH};
        mirror[i] = op.mirror;
    }

    std::vector<T> input(srcCount), dstInit(dstCount), golden(dstCount), actual(dstCount);
    fill_input<T>(input.data(), srcCount, cfg.dtype);
    if (op.interp == NEAREST_NEIGHBOR) widen_float_input(input, cfg.dtype);
    fill_input<T>(dstInit.data(), dstCount, cfg.dtype, /*salt=*/1);
    golden = dstInit;
    resize_crop_mirror_reference<T>(input.data(), srcDesc, golden.data(), dstDesc, cfg.dtype,
                                    roi.data(), XYWH, dstSizes.data(), mirror.data(), op.interp);

    DeviceTensor src(cfg.backend, srcBytes), dst(cfg.backend, dstBytes);
    src.write(input.data(), srcBytes);
    dst.write(dstInit.data(), dstBytes);

    RppHandle handle(cfg.backend, srcShape.n);
    ASSERT_EQ(rppt_resize_crop_mirror(src.ptr(), &srcDesc, dst.ptr(), &dstDesc, dstSizes.data(),
                                      op.interp, mirror.data(), roi.data(), XYWH, handle.get(),
                                      cfg.backend),
              RPP_SUCCESS);

    handle.sync();
    dst.read(actual.data(), dstBytes);

    std::vector<RpptROI> dstRoiVec = make_roi(dstDesc, Roi::Full);
    EXPECT_TRUE(compare_roi<T>(actual.data(), golden.data(), dstDesc, dstRoiVec.data(), XYWH,
                               resize_crop_mirror_tolerance(cfg.dtype, op.interp)));
}

}  // namespace

// Full name:
// Image_Geometric/ResizeCropMirrorTest.Correctness/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Tag>_<DstWxDstH>_<Interp>_<Mirror>
class ResizeCropMirrorTest : public SkipListTest<WithParams<ResizeCropMirrorParams>> {};

TEST_P(ResizeCropMirrorTest, Correctness) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(p.cfg.dtype, [&](auto tag) {
        run_resize_crop_mirror<Element<decltype(tag)>>(p.cfg, p.op);
    });
}

// Covers {mirror on/off} x {NN/bilinear} x {up/down}, and a mirrored filter of each kind.
INSTANTIATE_TEST_SUITE_P(Image_Geometric, ResizeCropMirrorTest,
                         ::testing::ValuesIn(with_params<ResizeCropMirrorParams>(
                             make_configs({DType::U8, DType::F16, DType::F32, DType::I8},
                                          {{Layout::PKD3, Layout::PKD3},
                                           {Layout::PLN3, Layout::PLN3},
                                           {Layout::PLN1, Layout::PLN1},
                                           {Layout::PKD3, Layout::PLN3},
                                           {Layout::PLN3, Layout::PKD3}},
                                          {Roi::Full, Roi::Partial},
                                          {presets::kDefaultSize, presets::kTailWidthSize}),
                             {ResizeCropMirrorParams{72, 54, NEAREST_NEIGHBOR, 0, "up"},
                              ResizeCropMirrorParams{72, 54, BILINEAR, 1, "upmir"},
                              ResizeCropMirrorParams{24, 18, NEAREST_NEIGHBOR, 1, "downmir"},
                              ResizeCropMirrorParams{24, 18, BILINEAR, 0, "down"},
                              ResizeCropMirrorParams{25, 17, BICUBIC, 1, "downmir"},
                              ResizeCropMirrorParams{25, 17, LANCZOS, 1, "downmir"}})),
                         op_config_name<ResizeCropMirrorParams>);
