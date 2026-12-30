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

// Resample driver stand-ins: resize up and down. Nearest picks texels, bilinear is separable, and
// Lanczos is the two-pass form on HIP.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/driver_contract.hpp"
#include "framework/dtype.hpp"
#include "reference/resize_ref.hpp"

using namespace rpptest;

namespace {

template <typename T>
void run_path(const TestConfig& cfg, int path) {
    const DType dt = cfg.dtype;
    const RpptInterpolationType interps[] = {NEAREST_NEIGHBOR, BILINEAR, LANCZOS};
    const RpptInterpolationType interp = interps[path % 3];
    const bool up = path < 3;
    PinnedArray<RpptImagePatch> sizes(cfg.backend, cfg.size.n);
    const auto extent = [&](Rpp32u w, Rpp32u h) {
        // A size divisible by the input's power of two puts no nearest sample on a tie, where
        // float and double coordinates may round apart.
        const auto tie_free = [](Rpp32u in, Rpp32u atLeast) {
            const Rpp32u step = in & (~in + 1u);
            return (atLeast + step - 1) / step * step;
        };
        const Extent out = up ? Extent{tie_free(w, w + w / 2 + 1), tie_free(h, h + h / 2 + 1)}
                              : Extent{(w + 1) / 2, (h + 1) / 2};
        for (Rpp32u i = 0; i < cfg.size.n; ++i) sizes[i] = {out.w, out.h};
        return out;
    };
    run_image_contract<T>(
        cfg, kRoundingTolerance(dt),
        [&](const ImageCall& c) {
            return rppt_resize(c.src, c.sd, c.dst, c.dd, sizes.data(), interp, c.roi, c.roiType,
                               c.handle, c.backend);
        },
        [&](const T* in, const RpptDesc& sd, T* out, const RpptDesc& dd, const RpptROI* roi,
            Extent) { resize_reference<T>(in, sd, out, dd, dt, roi, XYWH, sizes.data(), interp); },
        extent);
}

}  // namespace

// Full name:
// Core_Driver/ResampleDriverTest.Contract/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Path>
class ResampleDriverTest : public SkipListTest<WithParams<PathParam>> {};

TEST_P(ResampleDriverTest, Contract) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_path<Element<decltype(tag)>>(p.cfg, p.op.path); });
}

INSTANTIATE_TEST_SUITE_P(Core_Driver, ResampleDriverTest,
                         ::testing::ValuesIn(with_params<PathParam>(
                             make_configs(presets::kDefaultDTypes, presets::kLayoutsFullConv,
                                          {Roi::Full, Roi::Partial}, kContractSizes),
                             {PathParam{0, "up_nearest"}, PathParam{1, "up_bilinear"},
                              PathParam{2, "up_lanczos"}, PathParam{3, "down_nearest"},
                              PathParam{4, "down_bilinear"}, PathParam{5, "down_lanczos"}})),
                         op_config_name<PathParam>);
