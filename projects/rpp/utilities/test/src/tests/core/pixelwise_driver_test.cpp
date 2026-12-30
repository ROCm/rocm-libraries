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

// Pixelwise driver stand-ins: hue (float), channel_dropout (byte planes and stored values).

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/driver_contract.hpp"
#include "framework/dtype.hpp"
#include "reference/channel_dropout_ref.hpp"
#include "reference/hue_ref.hpp"

using namespace rpptest;

namespace {

template <typename T>
void run_path(const TestConfig& cfg, int path) {
    const DType dt = cfg.dtype;
    Params<Rpp32f> hue(cfg.backend, cfg.size.n, 40.0f);
    Params<Rpp8u> dropout(cfg.backend, cfg.size.n * 3, 1);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) dropout.data()[i * 3 + 1] = 0;
    const auto op = [&](const ImageCall& c) {
        if (path == 0)
            return rppt_hue(c.src, c.sd, c.dst, c.dd, hue.data(), c.roi, c.roiType, c.handle,
                            c.backend);
        return rppt_channel_dropout(c.src, c.sd, c.dst, c.dd, dropout.data(), c.roi, c.roiType,
                                    c.handle, c.backend);
    };
    run_image_contract<T>(cfg, kRoundingTolerance(dt), op,
                          [&](const T* in, const RpptDesc& sd, T* out, const RpptDesc& dd,
                              const RpptROI* roi, Extent) {
                              if (path == 0)
                                  hue_reference<T>(in, sd, out, dd, dt, roi, XYWH, 40.0);
                              else
                                  channel_dropout_reference<T>(in, sd, out, dd, dt, roi, XYWH,
                                                               dropout.data());
                          });
}

}  // namespace

// Full name:
// Core_Driver/PixelwiseDriverTest.Contract/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Path>
class PixelwiseDriverTest : public SkipListTest<WithParams<PathParam>> {};

TEST_P(PixelwiseDriverTest, Contract) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_path<Element<decltype(tag)>>(p.cfg, p.op.path); });
}

INSTANTIATE_TEST_SUITE_P(Core_Driver, PixelwiseDriverTest,
                         ::testing::ValuesIn(with_params<PathParam>(
                             make_configs(presets::kDefaultDTypes, presets::kLayouts3ChConv,
                                          {Roi::Full, Roi::Partial}, kContractSizes),
                             {PathParam{0, "float"}, PathParam{1, "stored"}})),
                         op_config_name<PathParam>);
