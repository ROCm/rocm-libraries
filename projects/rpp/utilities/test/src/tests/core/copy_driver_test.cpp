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

// Copy driver stand-ins: crop (raw move), flip (mirrored), crop_mirror_normalize (value op), erase
// (fills that reach past the ROI).

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/driver_contract.hpp"
#include "framework/dtype.hpp"
#include "reference/crop_mirror_normalize_ref.hpp"
#include "reference/crop_ref.hpp"
#include "reference/erase_ref.hpp"
#include "reference/flip_ref.hpp"

using namespace rpptest;

namespace {

template <typename T>
void run_path(const TestConfig& cfg, int path) {
    const DType dt = cfg.dtype;
    const Rpp32u n = cfg.size.n, channels = static_cast<Rpp32u>(channels_of(cfg.layoutIn));
    const int x0 = cfg.roi == Roi::Partial ? kRoiX : 0, y0 = cfg.roi == Roi::Partial ? kRoiY : 0;
    Params<Rpp32u> one(cfg.backend, n, 1);
    Params<Rpp32f> offset(cfg.backend, n * channels, 10.0f);
    Params<Rpp32f> multiplier(cfg.backend, n * channels, 0.5f);
    Params<Rpp32u> boxCount(cfg.backend, n, 2);
    PinnedArray<RpptRoiLtrb> boxes(cfg.backend, n * 2);
    PinnedArray<T> colors(cfg.backend, n * 2 * channels);
    for (std::size_t i = 0; i < colors.size(); ++i)
        colors[i] = from_double<T>(from_unit(0.25 + 0.5 * (i / channels % 2), dt));

    const auto op = [&](const ImageCall& c) {
        switch (path) {
            case 0:
                return rppt_crop(c.src, c.sd, c.dst, c.dd, c.roi, c.roiType, c.handle, c.backend);
            case 1:
                return rppt_flip(c.src, c.sd, c.dst, c.dd, one.data(), one.data(), c.roi, c.roiType,
                                 c.handle, c.backend);
            case 2:
                return rppt_crop_mirror_normalize(c.src, c.sd, c.dst, c.dd, offset.data(),
                                                  multiplier.data(), one.data(), c.roi, c.roiType,
                                                  c.handle, c.backend);
            default: {
                const int w = static_cast<int>(c.out.w), h = static_cast<int>(c.out.h);
                for (Rpp32u i = 0; i < n; ++i) {
                    boxes[i * 2] = {{x0, y0}, {x0 + w / 2, y0 + h / 2}};
                    boxes[i * 2 + 1] = {{x0 + w - 1, y0}, {x0 + w + 5, y0 + 1}};
                }
                return rppt_erase(c.src, c.sd, c.dst, c.dd, boxes.data(), colors.data(),
                                  boxCount.data(), c.roi, c.roiType, c.handle, c.backend);
            }
        }
    };
    run_image_contract<T>(cfg, kRoundingTolerance(dt), op,
                          [&](const T* in, const RpptDesc& sd, T* out, const RpptDesc& dd,
                              const RpptROI* roi, Extent e) {
                              if (path == 0) {
                                  crop_reference<T>(in, sd, out, dd, roi, XYWH);
                              } else if (path == 1) {
                                  flip_reference<T>(in, sd, out, dd, roi, XYWH, 1, 1);
                              } else if (path == 2) {
                                  crop_mirror_normalize_reference<T, T>(
                                      in, sd, out, dd, dt, dt, roi, XYWH, offset.data(),
                                      multiplier.data(), one.data());
                              } else {
                                  // The same boxes the op is given; the reference runs before the
                                  // call.
                                  const int w = static_cast<int>(e.w), h = static_cast<int>(e.h);
                                  for (Rpp32u i = 0; i < n; ++i) {
                                      boxes[i * 2] = {{x0, y0}, {x0 + w / 2, y0 + h / 2}};
                                      boxes[i * 2 + 1] = {{x0 + w - 1, y0}, {x0 + w + 5, y0 + 1}};
                                  }
                                  erase_reference<T>(in, sd, out, dd, dt, roi, XYWH, boxes.data(),
                                                     boxCount.data(), 2, colors.data());
                              }
                          });
}

}  // namespace

// Full name:
// Core_Driver/CopyDriverTest.Contract/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Path>
class CopyDriverTest : public SkipListTest<WithParams<PathParam>> {};

TEST_P(CopyDriverTest, Contract) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_path<Element<decltype(tag)>>(p.cfg, p.op.path); });
}

INSTANTIATE_TEST_SUITE_P(Core_Driver, CopyDriverTest,
                         ::testing::ValuesIn(with_params<PathParam>(
                             make_configs(presets::kDefaultDTypes, presets::kLayoutsFullConv,
                                          {Roi::Full, Roi::Partial}, kContractSizes),
                             {PathParam{0, "move"}, PathParam{1, "mirror"}, PathParam{2, "value"},
                              PathParam{3, "fill"}})),
                         op_config_name<PathParam>);
