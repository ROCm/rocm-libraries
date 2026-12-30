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

// Spatial driver stand-ins: vignette (position dependent), and the noise ops at zero noise, where
// they copy: gaussian_noise (float) and salt_and_pepper_noise (HostSpatialByteOp).

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/driver_contract.hpp"
#include "framework/dtype.hpp"
#include "reference/crop_ref.hpp"
#include "reference/vignette_ref.hpp"

using namespace rpptest;

namespace {

template <typename T>
void run_path(const TestConfig& cfg, int path) {
    const DType dt = cfg.dtype;
    Params<Rpp32f> intensity(cfg.backend, cfg.size.n, 2.0f), zero(cfg.backend, cfg.size.n, 0.0f);
    const auto op = [&](const ImageCall& c) {
        if (path == 0)
            return rppt_vignette(c.src, c.sd, c.dst, c.dd, intensity.data(), c.roi, c.roiType,
                                 c.handle, c.backend);
        if (path == 1)
            return rppt_gaussian_noise(c.src, c.sd, c.dst, c.dd, zero.data(), zero.data(), 7, c.roi,
                                       c.roiType, c.handle, c.backend);
        return rppt_salt_and_pepper_noise(c.src, c.sd, c.dst, c.dd, zero.data(), zero.data(),
                                          zero.data(), zero.data(), 7, c.roi, c.roiType, c.handle,
                                          c.backend);
    };
    run_image_contract<T>(cfg, kRoundingTolerance(dt), op,
                          [&](const T* in, const RpptDesc& sd, T* out, const RpptDesc& dd,
                              const RpptROI* roi, Extent) {
                              if (path == 0)
                                  vignette_reference<T>(in, sd, out, dd, dt, roi, XYWH,
                                                        intensity.data());
                              else
                                  crop_reference<T>(in, sd, out, dd, roi, XYWH);
                          });
}

}  // namespace

// Full name:
// Core_Driver/SpatialDriverTest.Contract/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Path>
class SpatialDriverTest : public SkipListTest<WithParams<PathParam>> {};

TEST_P(SpatialDriverTest, Contract) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_path<Element<decltype(tag)>>(p.cfg, p.op.path); });
}

INSTANTIATE_TEST_SUITE_P(Core_Driver, SpatialDriverTest,
                         ::testing::ValuesIn(with_params<PathParam>(
                             make_configs(presets::kDefaultDTypes, presets::kLayoutsFullConv,
                                          {Roi::Full, Roi::Partial}, kContractSizes),
                             {PathParam{0, "position"}, PathParam{1, "noise_float"},
                              PathParam{2, "noise_byte"}})),
                         op_config_name<PathParam>);
