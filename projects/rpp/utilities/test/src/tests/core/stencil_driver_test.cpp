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

// Stencil driver stand-ins: box (separable), median (window, byte rows on HOST), erode (separable,
// byte rows). Widths narrower than the kernel are part of the sweep.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/driver_contract.hpp"
#include "framework/dtype.hpp"
#include "reference/box_filter_ref.hpp"
#include "reference/erode_ref.hpp"
#include "reference/median_filter_ref.hpp"

using namespace rpptest;

namespace {

template <typename T>
void run_path(const TestConfig& cfg, int path) {
    const DType dt = cfg.dtype;
    constexpr Rpp32u kSizes[] = {3, 9, 3, 5, 3, 7};
    const Rpp32u k = kSizes[path];
    const auto op = [&](const ImageCall& c) {
        if (path < 2)
            return rppt_box_filter(c.src, c.sd, c.dst, c.dd, k, REPLICATE, c.roi, c.roiType,
                                   c.handle, c.backend);
        if (path < 4)
            return rppt_median_filter(c.src, c.sd, c.dst, c.dd, k, REPLICATE, c.roi, c.roiType,
                                      c.handle, c.backend);
        return rppt_erode(c.src, c.sd, c.dst, c.dd, k, c.roi, c.roiType, c.handle, c.backend);
    };
    run_image_contract<T>(cfg, kRoundingTolerance(dt), op,
                          [&](const T* in, const RpptDesc& sd, T* out, const RpptDesc& dd,
                              const RpptROI* roi, Extent) {
                              if (path < 2)
                                  box_filter_reference<T>(in, sd, out, dd, dt, roi, XYWH, k);
                              else if (path < 4)
                                  median_filter_reference<T>(in, out, sd, dt, roi, XYWH, k);
                              else
                                  erode_reference<T>(in, sd, out, dd, dt, roi, XYWH, k);
                          });
}

}  // namespace

// Full name:
// Core_Driver/StencilDriverTest.Contract/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Path>
class StencilDriverTest : public SkipListTest<WithParams<PathParam>> {};

TEST_P(StencilDriverTest, Contract) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_path<Element<decltype(tag)>>(p.cfg, p.op.path); });
}

INSTANTIATE_TEST_SUITE_P(Core_Driver, StencilDriverTest,
                         ::testing::ValuesIn(with_params<PathParam>(
                             make_configs(presets::kDefaultDTypes, presets::kLayoutsFull,
                                          {Roi::Full, Roi::Partial}, kContractSizes),
                             {PathParam{0, "box3"}, PathParam{1, "box9"}, PathParam{2, "median3"},
                              PathParam{3, "median5"}, PathParam{4, "erode3"},
                              PathParam{5, "erode7"}})),
                         op_config_name<PathParam>);
