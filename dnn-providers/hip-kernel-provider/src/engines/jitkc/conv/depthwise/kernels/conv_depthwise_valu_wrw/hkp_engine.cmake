# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_depthwise_valu_wrw ships JIT descriptors only (compiled at plan build), for every arch; its fold
# (conv_depthwise_valu_wrw_fold) ships beside them as the engine's auxiliary kernel.
hkp_jitkc_engine(
    NAME conv_depthwise_valu_wrw
    DESCRIPTOR conv_depthwise_valu_wrw.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionWrw
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
