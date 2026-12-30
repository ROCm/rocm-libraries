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

// ND pointwise driver stand-ins: tensor_add_tensor (two sources, with and without an innermost
// broadcast) and log (one source, widening type).
#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <type_traits>
#include <vector>

#include "framework/driver_contract.hpp"
#include "framework/dtype.hpp"
#include "framework/nd_config_param.hpp"
#include "reference/arithmetic_tensor_ref.hpp"
#include "reference/log_ref.hpp"

using namespace rpptest;

namespace {

template <typename T>
void run_nd(const TestConfig& cfg, int path) {
    using LogOut = std::conditional_t<std::is_same_v<T, Rpp16f>, Rpp16f, Rpp32f>;
    const DType logType = cfg.dtype == DType::F16 ? DType::F16 : DType::F32;
    const bool partial = cfg.roi == Roi::Partial;
    const Rpp32u n = cfg.size.n, x0 = partial ? kRoiX : 0, y0 = partial ? kRoiY : 0;
    RppHandle handle(cfg.backend, n, 4);

    for (Rpp32u len : contract_widths()) {
        for (bool pad : {false, true}) {
            SCOPED_TRACE("width " + std::to_string(len) + (pad ? ", padded" : ", dense"));
            const NdDims dims{n, cfg.size.h + y0, len + x0};
            NdDims dims2 = dims;
            if (path == 1) dims2.back() = 1;
            // Per sample: the two starts, then the two lengths.
            std::vector<Rpp32u> roiVec, roiVec2;
            for (Rpp32u i = 0; i < n; ++i) {
                roiVec.insert(roiVec.end(), {y0, x0, cfg.size.h, len});
                roiVec2.insert(roiVec2.end(),
                               {y0, path == 1 ? 0 : x0, cfg.size.h, path == 1 ? 1 : len});
            }
            PinnedArray<Rpp32u> roi(cfg.backend, roiVec.size()), roi2(cfg.backend, roiVec.size());
            for (std::size_t i = 0; i < roiVec.size(); ++i) {
                roi[i] = roiVec[i];
                roi2[i] = roiVec2[i];
            }

            GenericDescriptor src1(cfg.backend, dims, cfg.dtype, RpptLayout::NCHW,
                                   nd_pad_axis(dims, pad));
            GenericDescriptor src2(cfg.backend, dims2, cfg.dtype, RpptLayout::NCHW,
                                   nd_pad_axis(dims2, pad));
            std::vector<T> in1(generic_element_count(*src1)), in2(generic_element_count(*src2));
            fill_input_nd<T>(in1.data(), *src1, cfg.dtype, 0);
            fill_input_nd<T>(in2.data(), *src2, cfg.dtype, 1);
            const std::size_t bytes1 = generic_byte_size(*src1, cfg.dtype);
            const std::size_t bytes2 = generic_byte_size(*src2, cfg.dtype);
            DeviceTensor a(cfg.backend, bytes1), b(cfg.backend, bytes2);
            a.write(in1.data(), bytes1);
            b.write(in2.data(), bytes2);

            const auto check = [&](auto tag, DType outType, const auto& reference, const auto& op,
                                   Bound bound) {
                using Out = decltype(tag);
                GenericDescriptor dstDesc(cfg.backend, dims, outType, RpptLayout::NCHW,
                                          nd_pad_axis(dims, pad));
                const std::size_t count = generic_element_count(*dstDesc);
                const std::size_t bytes = generic_byte_size(*dstDesc, outType);
                std::vector<Out> golden = sentinel_buffer<Out>(count);
                std::vector<Out> other = sentinel_buffer<Out>(count, 0x5A);
                reference(golden.data(), *dstDesc);
                reference(other.data(), *dstDesc);
                std::vector<Out> actual = sentinel_buffer<Out>(count);
                DeviceTensor dst(cfg.backend, bytes);
                dst.write(actual.data(), bytes);
                ASSERT_EQ(op(dst.ptr(), dstDesc.get()), RPP_SUCCESS);
                handle.sync();
                dst.read(actual.data(), bytes);
                ASSERT_TRUE(check_contract(actual, golden, other, bound));
            };

            if (path < 2) {
                check(
                    T{}, cfg.dtype,
                    [&](T* out, const RpptGenericDesc& d) {
                        arithmetic_tensor_reference(in1.data(), in2.data(), out, d, *src1, *src2,
                                                    roiVec, roiVec2, ArithmeticTensorOp::Add);
                    },
                    [&](void* dst, RpptGenericDesc* d) {
                        return rppt_tensor_add_tensor(
                            a.ptr(), b.ptr(), src1.get(), src2.get(), dst, d,
                            to_rpp_broadcast(path == 1 ? Broadcast::Src2 : Broadcast::None),
                            roi.data(), roi2.data(), handle.get(), cfg.backend);
                    },
                    kRoundingTolerance(cfg.dtype));
            } else {
                check(
                    LogOut{}, logType,
                    [&](LogOut* out, const RpptGenericDesc& d) {
                        log_reference<T, LogOut>(in1.data(), out, *src1, d, roiVec);
                    },
                    [&](void* dst, RpptGenericDesc* d) {
                        return rppt_log(a.ptr(), src1.get(), dst, d, roi.data(), handle.get(),
                                        cfg.backend);
                    },
                    logType == DType::F16 ? Bound{8e-3, 2e-3} : Bound{1e-5, 1e-6});
            }
        }
    }
}

}  // namespace

// Full name:
// Core_Driver/NdPointwiseDriverTest.Contract/<Backend>_<DType>to<DType>_PLN1_<Roi>_<Size>_<Path>
class NdPointwiseDriverTest : public SkipListTest<WithParams<PathParam>> {};

TEST_P(NdPointwiseDriverTest, Contract) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_nd<Element<decltype(tag)>>(p.cfg, p.op.path); });
}

// The layout token is unused: each sample is a plane of rows.
INSTANTIATE_TEST_SUITE_P(Core_Driver, NdPointwiseDriverTest,
                         ::testing::ValuesIn(with_params<PathParam>(
                             make_configs(presets::kDefaultDTypes, {Layout::PLN1},
                                          {Roi::Full, Roi::Partial}, kContractSizes),
                             {PathParam{0, "add"}, PathParam{1, "add_broadcast"},
                              PathParam{2, "log"}})),
                         op_config_name<PathParam>);
