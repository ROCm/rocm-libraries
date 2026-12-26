// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <vector>

#include "ck/library/tensor_operation_instance/gpu/grouped_convolution_forward.hpp"
#include "ck/host_utility/device_prop.hpp"
#include "ck/library/utility/device_memory.hpp"

namespace {

using namespace ck::tensor_layout::convolution;
using Pass = ck::tensor_operation::element_wise::PassThrough;
using Op   = ck::tensor_operation::device::DeviceGroupedConvFwdMultipleABD<2,
                                                                           GNHWC,
                                                                           GKYXC,
                                                                           ck::Tuple<>,
                                                                           GNHWK,
                                                                           float,
                                                                           float,
                                                                           ck::Tuple<>,
                                                                           float,
                                                                           Pass,
                                                                           Pass,
                                                                           Pass>;

bool check_width(Op& op, ck::index_t width)
{
    using Shape                  = std::array<ck::index_t, 5>;
    constexpr ck::index_t groups = 7;
    const auto input_width       = width + 6;
    std::vector<float> x(input_width * groups), w(groups * 7), y(width * groups);
    // Small integer inputs give exactly representable FP32 products and sums.
    for(ck::index_t i = 0; i < input_width * groups; ++i)
        x[i] = static_cast<float>(i % 13 - 6);
    for(ck::index_t i = 0; i < groups * 7; ++i)
        w[i] = static_cast<float>(i % 11 - 5);

    ck::DeviceMem a(x.size() * sizeof(float));
    ck::DeviceMem b(w.size() * sizeof(float));
    ck::DeviceMem c(y.size() * sizeof(float));
    a.ToDevice(x.data());
    b.ToDevice(w.data());
    c.SetZero();

    // GNHWC input and GNHWK output, with one channel per group.
    auto arg = op.MakeArgumentPointer(a.GetDeviceBuffer(),
                                      b.GetDeviceBuffer(),
                                      {},
                                      c.GetDeviceBuffer(),
                                      Shape{groups, 1, 1, 1, input_width},
                                      Shape{input_width, input_width, 1, input_width, 1},
                                      Shape{groups, 1, 1, 1, 7},
                                      Shape{7, 7, 1, 7, 1},
                                      {},
                                      {},
                                      Shape{groups, 1, 1, 1, width},
                                      Shape{width, width, 1, width, 1},
                                      {1, 1},
                                      {1, 1},
                                      {0, 0},
                                      {0, 0},
                                      {},
                                      {},
                                      {});
    if(!op.IsSupportedArgument(arg.get()))
        return false;
    op.MakeInvokerPointer()->Run(arg.get(), StreamConfig{nullptr, false});
    c.FromDevice(y.data());

    std::vector<float> expected(y.size());
    for(ck::index_t i = 0; i < width * groups; ++i)
        for(ck::index_t k = 0; k < 7; ++k)
            expected[i] += x[(i / width) * input_width + i % width + k] * w[(i / width) * 7 + k];
    return y == expected;
}

} // namespace

int main()
{
    std::vector<std::unique_ptr<Op>> ops;
    ck::tensor_operation::device::instance::
        add_device_grouped_conv2d_fwd_dl_gnhwc_gkyxc_gnhwk_f32_instances(ops);
    const auto it = std::find_if(ops.begin(), ops.end(), [](const auto& op) {
        return op->GetTypeString() ==
               "DeviceGroupedConvFwdDlMultipleD_NHWC_KYXC_NHWK<32, 64, 4, 8, Default, 1>";
    });
    if(ck::get_device_name() != "gfx1035")
        return it == ops.end() ? 0 : 1;
    if(it == ops.end())
    {
        std::cerr << "Missing gfx1035 FP32 DL instance\n";
        return 1;
    }
    for(auto width : {63, 64, 65})
    {
        if(!check_width(**it, width))
        {
            std::cerr << "FP32 1x7 depthwise convolution failed at output width " << width << '\n';
            return 1;
        }
    }
    return 0;
}
