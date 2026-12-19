# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_narrow_wrw ships JIT descriptors only (compiled at plan build), for every arch; it
# carries conv_narrow_wrw_reduce as its auxiliary kernel.
hkp_jitkc_engine(
    NAME conv_narrow_wrw
    DESCRIPTOR conv_narrow_wrw.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionWrw
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
