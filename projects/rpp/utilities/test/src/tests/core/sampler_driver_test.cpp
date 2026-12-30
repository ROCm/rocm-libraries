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

// Sampler driver stand-ins: warp_affine with nearest and bilinear interpolation.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/driver_contract.hpp"
#include "framework/dtype.hpp"
#include "reference/warp_affine_ref.hpp"

using namespace rpptest;

namespace {

template <typename T>
void run_path(const TestConfig& cfg, int path) {
    const DType dt = cfg.dtype;
    const RpptInterpolationType interp = path == 0 ? NEAREST_NEIGHBOR : BILINEAR;
    // Scales, shears and shifts, so some samples fall outside the ROI. Sixteenths are exact in
    // float and double, so both round a nearest-neighbour tie the same way.
    const float m[6] = {0.875f, 0.125f, 1.3125f, -0.125f, 0.9375f, 0.6875f};
    PinnedArray<Rpp32f> affine(cfg.backend, cfg.size.n * 6);
    for (Rpp32u i = 0; i < cfg.size.n * 6; ++i) affine[i] = m[i % 6];
    run_image_contract<T>(
        cfg, kRoundingTolerance(dt),
        [&](const ImageCall& c) {
            return rppt_warp_affine(c.src, c.sd, c.dst, c.dd, affine.data(), interp, c.roi,
                                    c.roiType, c.handle, c.backend);
        },
        [&](const T* in, const RpptDesc& sd, T* out, const RpptDesc& dd, const RpptROI* roi,
            Extent) {
            warp_affine_reference<T>(in, sd, out, dd, dt, roi, XYWH, affine.data(), interp);
        });
}

}  // namespace

// Full name:
// Core_Driver/SamplerDriverTest.Contract/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Path>
class SamplerDriverTest : public SkipListTest<WithParams<PathParam>> {};

TEST_P(SamplerDriverTest, Contract) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_path<Element<decltype(tag)>>(p.cfg, p.op.path); });
}

INSTANTIATE_TEST_SUITE_P(Core_Driver, SamplerDriverTest,
                         ::testing::ValuesIn(with_params<PathParam>(
                             make_configs(presets::kDefaultDTypes, presets::kLayoutsFullConv,
                                          {Roi::Full, Roi::Partial}, kContractSizes),
                             {PathParam{0, "nearest"}, PathParam{1, "bilinear"}})),
                         op_config_name<PathParam>);
