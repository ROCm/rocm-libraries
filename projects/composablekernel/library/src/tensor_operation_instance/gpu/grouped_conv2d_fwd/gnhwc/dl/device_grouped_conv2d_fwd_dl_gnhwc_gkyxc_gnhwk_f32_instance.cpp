// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ck/library/tensor_operation_instance/add_device_operation_instance.hpp"
#include "ck/library/tensor_operation_instance/gpu/grouped_conv_fwd/device_grouped_conv_fwd_dl_instance.hpp"
#include "ck/host_utility/device_prop.hpp"

namespace ck {
namespace tensor_operation {
namespace device {
namespace instance {

void add_device_grouped_conv2d_fwd_dl_gnhwc_gkyxc_gnhwk_f32_instances(
    std::vector<std::unique_ptr<DeviceGroupedConvFwdMultipleABD<2,
                                                                GNHWC,
                                                                GKYXC,
                                                                Empty_Tuple,
                                                                GNHWK,
                                                                F32,
                                                                F32,
                                                                Empty_Tuple,
                                                                F32,
                                                                PassThrough,
                                                                PassThrough,
                                                                PassThrough>>>& instances)
{
    add_device_operation_instances(instances,
                                   device_grouped_conv2d_fwd_dl_f32_instances<GNHWC,
                                                                              GKYXC,
                                                                              Empty_Tuple,
                                                                              GNHWK,
                                                                              Empty_Tuple,
                                                                              PassThrough,
                                                                              ConvFwdDefault>{});

    add_device_operation_instances(instances,
                                   device_grouped_conv2d_fwd_dl_f32_instances<GNHWC,
                                                                              GKYXC,
                                                                              Empty_Tuple,
                                                                              GNHWK,
                                                                              Empty_Tuple,
                                                                              PassThrough,
                                                                              ConvFwd1x1P0>{});

    add_device_operation_instances(instances,
                                   device_grouped_conv2d_fwd_dl_f32_instances<GNHWC,
                                                                              GKYXC,
                                                                              Empty_Tuple,
                                                                              GNHWK,
                                                                              Empty_Tuple,
                                                                              PassThrough,
                                                                              ConvFwd1x1S1P0>{});

#ifdef CK_GFX1030_SUPPORT
    // One wave handles 64 positions. A reduction tile of eight accommodates
    // a seven-tap filter with one channel per group in a single iteration.
    // clang-format off
    using Wave32 = DeviceGroupedConvFwdDlMultipleD_NHWC_KYXC_NHWK<
        2, F32, F32, Empty_Tuple, F32, F32, GNHWC, GKYXC, Empty_Tuple, GNHWK,
        PassThrough, PassThrough, PassThrough, ConvFwdDefault, GemmMNKPadding,
        32, 64, 4, 8, 1, 1, 2, 1, S<16, 2>, S<1, 1>,
        S<8, 1, 2, 1>, S<1, 1, 32, 1>, S<1, 2, 0, 3>, S<1, 2, 0, 3>,
        S<1, 1, 1, 1>, S<1, 2, 0, 3>, S<1, 1, 1, 1>,
        S<1, 1, 1, 1>, S<8, 1, 4, 1>, S<1, 2, 0, 3>, S<1, 2, 0, 3>,
        S<1, 1, 1, 1>, S<1, 2, 0, 3>, S<1, 1, 1, 1>, S<0, 1, 2, 3, 4, 5>, 5, 1>;
    // clang-format on
    if(ck::get_device_name() == "gfx1035")
        add_device_operation_instances(instances, std::tuple<Wave32>{});
#endif
}

} // namespace instance
} // namespace device
} // namespace tensor_operation
} // namespace ck
