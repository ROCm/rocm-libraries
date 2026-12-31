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
*/

// ND reduce driver stand-in: normalize with computed mean and stddev, over every row shape the
// driver folds into (one slot, one slot per element, repeating channels) and a packed to planar
// toggle.
#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <cmath>
#include <type_traits>
#include <vector>

#include "framework/driver_contract.hpp"
#include "framework/dtype.hpp"
#include "framework/intensity.hpp"
#include "framework/nd_config_param.hpp"

using namespace rpptest;

namespace {

struct ReduceParam {
    Rpp32u mask;  // over (H, W, C)
    bool toggle;  // NHWC in, NCHW out
    std::string name() const {
        return "axis" + std::to_string(mask) + (toggle ? "_toggle" : "");
    }
};

constexpr Rpp32u kChannels = 3;
constexpr Rpp32f kScale = 40.0f, kShift = 100.0f;

template <typename S, typename D>
void run_nd_reduce(const TestConfig& cfg, DType outType, const ReduceParam& p) {
    const bool partial = cfg.roi == Roi::Partial;
    const Rpp32u n = cfg.size.n, h = cfg.size.h;
    const Rpp32u x0 = partial ? kRoiX : 0, y0 = partial ? kRoiY : 0;
    RppHandle handle(cfg.backend, n, 4);

    for (Rpp32u len : contract_widths()) {
        for (bool pad : {false, true}) {
            SCOPED_TRACE("width " + std::to_string(len) + (pad ? ", padded" : ", dense"));
            const NdDims dims{n, h + y0, len + x0, kChannels};
            const NdDims dstDims = p.toggle ? NdDims{n, kChannels, h + y0, len + x0} : NdDims{dims};
            const RpptLayout srcLayout = p.toggle ? RpptLayout::NHWC : RpptLayout::NCHW;
            GenericDescriptor srcDesc(cfg.backend, dims, cfg.dtype, srcLayout,
                                      nd_pad_axis(dims, pad));
            GenericDescriptor dstDesc(cfg.backend, dstDims, outType, RpptLayout::NCHW,
                                      nd_pad_axis(dstDims, pad));

            // Per sample: the three starts, then the three lengths.
            PinnedArray<Rpp32u> roi(cfg.backend, static_cast<std::size_t>(n) * 6);
            for (Rpp32u i = 0; i < n; ++i) {
                const Rpp32u values[6] = {y0, x0, 0, h, len, kChannels};
                for (int k = 0; k < 6; ++k) roi[i * 6 + k] = values[k];
            }

            const Rpp32u extent[3] = {h, len, kChannels};
            std::size_t slots = 1;
            for (int a = 0; a < 3; ++a)
                if (!((p.mask >> a) & 1u)) slots *= extent[a];
            const double count = static_cast<double>(h) * len * kChannels / slots;

            std::vector<S> input(generic_element_count(*srcDesc));
            fill_input_nd<S>(input.data(), *srcDesc, cfg.dtype);

            std::vector<double> mean(n * slots, 0.0), stdDev(n * slots, 0.0);
            const auto for_each_element = [&](const auto& fn) {
                for (Rpp32u i = 0; i < n; ++i)
                    for (Rpp32u y = 0; y < h; ++y)
                        for (Rpp32u x = 0; x < len; ++x)
                            for (Rpp32u c = 0; c < kChannels; ++c) {
                                const Rpp32u at[3] = {y, x, c};
                                std::size_t s = 0;
                                for (int a = 0; a < 3; ++a)
                                    if (!((p.mask >> a) & 1u)) s = s * extent[a] + at[a];
                                const NdDims in{i, y0 + y, x0 + x, c};
                                const NdDims out =
                                    p.toggle ? NdDims{i, c, y, x} : NdDims{i, y, x, c};
                                fn(i * slots + s, nd_offset(*srcDesc, in),
                                   nd_offset(*dstDesc, out));
                            }
            };
            for_each_element([&](std::size_t s, std::size_t in, std::size_t) {
                mean[s] += to_double(input[in]) / count;
            });
            for_each_element([&](std::size_t s, std::size_t in, std::size_t) {
                const double d = to_double(input[in]) - mean[s];
                stdDev[s] += d * d / count;
            });
            for (double& v : stdDev) v = std::sqrt(v);

            const std::size_t total = generic_element_count(*dstDesc);
            const auto reference = [&](D* out) {
                for_each_element([&](std::size_t s, std::size_t in, std::size_t dst) {
                    const double mul = stdDev[s] > 1e-6 ? kScale / stdDev[s] : 0.0;
                    const double v = (to_double(input[in]) - mean[s]) * mul + kShift;
                    out[dst] =
                        from_double<D>(std::is_integral_v<D> ? quantize_stored(v, outType) : v);
                });
            };
            std::vector<D> golden = sentinel_buffer<D>(total);
            std::vector<D> other = sentinel_buffer<D>(total, 0x5A);
            reference(golden.data());
            reference(other.data());

            const std::size_t srcBytes = generic_byte_size(*srcDesc, cfg.dtype);
            const std::size_t dstBytes = generic_byte_size(*dstDesc, outType);
            DeviceTensor src(cfg.backend, srcBytes), dst(cfg.backend, dstBytes);
            src.write(input.data(), srcBytes);
            std::vector<D> actual = sentinel_buffer<D>(total);
            dst.write(actual.data(), dstBytes);

            PinnedArray<Rpp32f> meanOut(cfg.backend, n * slots), stdDevOut(cfg.backend, n * slots);
            ASSERT_EQ(rppt_normalize(src.ptr(), srcDesc.get(), dst.ptr(), dstDesc.get(), p.mask,
                                     meanOut.data(), stdDevOut.data(), 3, kScale, kShift,
                                     roi.data(), handle.get(), cfg.backend),
                      RPP_SUCCESS);
            handle.sync();
            dst.read(actual.data(), dstBytes);

            Mismatches statistics(Bound{2e-3, 1e-4});
            for (std::size_t s = 0; s < n * slots; ++s) {
                statistics.check(meanOut[s], mean[s], [&] { return "mean " + std::to_string(s); });
                statistics.check(stdDevOut[s], stdDev[s],
                                 [&] { return "stddev " + std::to_string(s); });
            }
            ASSERT_TRUE(statistics.result());
            // Integer outputs may round the other way when a value lands next to a half.
            const Bound bound = std::is_integral_v<D> ? Bound{1.0} : Bound{5e-2, 1e-3};
            ASSERT_TRUE(check_contract(actual, golden, other, bound));
        }
    }
}

}  // namespace

// Full name:
// Core_Driver/NdReduceDriverTest.Contract/<Backend>_<DType>to<DType>_PLN1_<Roi>_<Size>_<Axes>
class NdReduceDriverTest : public SkipListTest<WithParams<ReduceParam>> {};

TEST_P(NdReduceDriverTest, Contract) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F32, DType::I8>(p.cfg.dtype, [&](auto tag) {
        using T = Element<decltype(tag)>;
        run_nd_reduce<T, T>(p.cfg, p.cfg.dtype, p.op);
        if (p.cfg.dtype != DType::F32) run_nd_reduce<T, Rpp32f>(p.cfg, DType::F32, p.op);
    });
}

// The layout token is unused. Partial offsets the ROI into each source sample.
INSTANTIATE_TEST_SUITE_P(Core_Driver, NdReduceDriverTest,
                         ::testing::ValuesIn(with_params<ReduceParam>(
                             make_configs({DType::U8, DType::F32, DType::I8}, {Layout::PLN1},
                                          {Roi::Full, Roi::Partial}, kContractSizes),
                             {ReduceParam{1, false}, ReduceParam{2, false}, ReduceParam{3, false},
                              ReduceParam{4, false}, ReduceParam{6, false}, ReduceParam{7, false},
                              ReduceParam{3, true}, ReduceParam{4, true}})),
                         op_config_name<ReduceParam>);
