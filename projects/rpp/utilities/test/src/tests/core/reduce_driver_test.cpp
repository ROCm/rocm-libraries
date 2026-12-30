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

// Reduce driver stand-ins: tensor_sum (sum terms) and tensor_min (min terms, byte rows on HOST).
#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/driver_contract.hpp"
#include "framework/dtype.hpp"
#include "framework/reduction.hpp"
#include "reference/tensor_min_ref.hpp"
#include "reference/tensor_sum_ref.hpp"

using namespace rpptest;

namespace {

template <typename T, typename Out>
void run_reduce(const TestConfig& cfg, int path) {
    const bool partial = cfg.roi == Roi::Partial;
    const Rpp32u x0 = partial ? kRoiX : 0, y0 = partial ? kRoiY : 0;
    const Bound bound = path == 0 ? tolerance(0.0, 1e-1, 1e-1)(cfg.dtype) : Bound{};
    RppHandle handle(cfg.backend, cfg.size.n, 4);
    PinnedArray<RpptROI> roi(cfg.backend, cfg.size.n);

    for (Rpp32u roiW : contract_widths()) {
        for (bool pad : {false, true}) {
            SCOPED_TRACE("width " + std::to_string(roiW) + (pad ? ", padded" : ", dense"));
            RpptDesc desc =
                make_descriptor({cfg.size.n, static_cast<Rpp32u>(channels_of(cfg.layoutIn)),
                                 cfg.size.h + y0, roiW + x0},
                                cfg.dtype, cfg.layoutIn, pad);
            std::vector<RpptROI> xywh(cfg.size.n);
            for (Rpp32u i = 0; i < cfg.size.n; ++i) {
                xywh[i].xywhROI = {{static_cast<int>(x0), static_cast<int>(y0)},
                                   static_cast<int>(roiW),
                                   static_cast<int>(cfg.size.h)};
                roi[i] = partial ? to_ltrb(xywh[i]) : xywh[i];
            }
            std::vector<T> input(element_count(desc));
            fill_input<T>(input.data(), input.size(), cfg.dtype);
            const std::vector<double> golden =
                path == 0 ? tensor_sum_reference<T>(input.data(), desc, xywh.data(), XYWH)
                          : tensor_min_reference<T>(input.data(), desc, xywh.data(), XYWH);

            DeviceTensor src(cfg.backend, byte_size(desc, cfg.dtype));
            src.write(input.data(), byte_size(desc, cfg.dtype));
            const Rpp32u length = static_cast<Rpp32u>(reduction_length(desc));
            const RpptRoiType type = partial ? LTRB : XYWH;
            if (path == 0) {
                PinnedArray<Out> out(cfg.backend, length);
                ASSERT_EQ(rppt_tensor_sum(src.ptr(), &desc, out.data(), length, roi.data(), type,
                                          handle.get(), cfg.backend),
                          RPP_SUCCESS);
                handle.sync();
                ASSERT_TRUE(compare_reduction<Out>(out.data(), golden, bound));
            } else {
                PinnedArray<T> out(cfg.backend, length);
                ASSERT_EQ(rppt_tensor_min(src.ptr(), &desc, out.data(), length, roi.data(), type,
                                          handle.get(), cfg.backend),
                          RPP_SUCCESS);
                handle.sync();
                ASSERT_TRUE(compare_reduction<T>(out.data(), golden, bound));
            }
        }
    }
}

}  // namespace

// Full name:
// Core_Driver/ReduceDriverTest.Contract/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Path>
class ReduceDriverTest : public SkipListTest<WithParams<PathParam>> {};

TEST_P(ReduceDriverTest, Contract) {
    const auto& p = GetParam();
    switch (p.cfg.dtype) {
        case DType::U8:
            return run_reduce<Rpp8u, Rpp64u>(p.cfg, p.op.path);
        case DType::I8:
            return run_reduce<Rpp8s, Rpp64s>(p.cfg, p.op.path);
        case DType::F16:
            return run_reduce<Rpp16f, Rpp32f>(p.cfg, p.op.path);
        case DType::F32:
            return run_reduce<Rpp32f, Rpp32f>(p.cfg, p.op.path);
        default:
            FAIL() << "unsupported dtype";
    }
}

INSTANTIATE_TEST_SUITE_P(Core_Driver, ReduceDriverTest,
                         ::testing::ValuesIn(with_params<PathParam>(
                             make_configs(presets::kDefaultDTypes, presets::kLayoutsFull,
                                          {Roi::Full, Roi::Partial}, kContractSizes),
                             {PathParam{0, "sum"}, PathParam{1, "min"}})),
                         op_config_name<PathParam>);
