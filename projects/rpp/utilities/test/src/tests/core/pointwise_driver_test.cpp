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

// Pointwise driver stand-ins: brightness (float), posterize (HostByteOp), gamma (HostByteLut and
// HipByteLut), blend (two sources).

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/driver_contract.hpp"
#include "framework/dtype.hpp"
#include "reference/blend_ref.hpp"
#include "reference/brightness_ref.hpp"
#include "reference/gamma_correction_ref.hpp"
#include "reference/posterize_ref.hpp"

using namespace rpptest;

namespace {

template <typename T>
void run_path(const TestConfig& cfg, int path) {
    const DType dt = cfg.dtype;
    Params<Rpp32f> alpha(cfg.backend, cfg.size.n, 1.75f), beta(cfg.backend, cfg.size.n, 50.0f);
    Params<Rpp32f> gamma(cfg.backend, cfg.size.n, 1.9f), mix(cfg.backend, cfg.size.n, 0.4f);
    Params<Rpp8u> bits(cfg.backend, cfg.size.n, 3);
    const auto op = [&](const ImageCall& c) {
        switch (path) {
            case 0:
                return rppt_brightness(c.src, c.sd, c.dst, c.dd, alpha.data(), beta.data(), c.roi,
                                       c.roiType, c.handle, c.backend);
            case 1:
                return rppt_posterize(c.src, c.sd, c.dst, c.dd, bits.data(), c.roi, c.roiType,
                                      c.handle, c.backend);
            case 2:
                return rppt_gamma_correction(c.src, c.sd, c.dst, c.dd, gamma.data(), c.roi,
                                             c.roiType, c.handle, c.backend);
            default:
                return rppt_blend(c.src, c.src2, c.sd, c.dst, c.dd, mix.data(), c.roi, c.roiType,
                                  c.handle, c.backend);
        }
    };
    run_image_contract<T>(
        cfg, kRoundingTolerance(dt), op,
        [&](const T* in, const RpptDesc& sd, T* out, const RpptDesc& dd, const RpptROI* roi,
            Extent) {
            if (path == 0)
                brightness_reference<T>(in, sd, out, dd, dt, roi, XYWH, 1.75f, 50.0f);
            else if (path == 1)
                posterize_reference<T>(in, sd, out, dd, dt, roi, XYWH, 3);
            else if (path == 2)
                gamma_correction_reference<T>(in, sd, out, dd, dt, roi, XYWH, 1.9f);
            else {
                std::vector<T> in2(element_count(sd));
                fill_input<T>(in2.data(), in2.size(), dt, /*salt=*/1);
                blend_reference<T>(in, in2.data(), sd, out, dd, dt, roi, XYWH, 0.4f);
            }
        });
}

}  // namespace

// Full name:
// Core_Driver/PointwiseDriverTest.Contract/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Path>
class PointwiseDriverTest : public SkipListTest<WithParams<PathParam>> {};

TEST_P(PointwiseDriverTest, Contract) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_path<Element<decltype(tag)>>(p.cfg, p.op.path); });
}

INSTANTIATE_TEST_SUITE_P(Core_Driver, PointwiseDriverTest,
                         ::testing::ValuesIn(with_params<PathParam>(
                             make_configs(presets::kDefaultDTypes, presets::kLayoutsFullConv,
                                          {Roi::Full, Roi::Partial}, kContractSizes),
                             {PathParam{0, "float"}, PathParam{1, "byte"}, PathParam{2, "lut"},
                              PathParam{3, "two_source"}})),
                         op_config_name<PathParam>);
