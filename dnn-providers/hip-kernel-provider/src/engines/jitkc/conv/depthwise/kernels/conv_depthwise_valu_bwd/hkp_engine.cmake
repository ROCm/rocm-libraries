# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_depthwise_valu_bwd ships JIT descriptors only (compiled at plan build), for every arch.
hkp_jitkc_engine(
    NAME conv_depthwise_valu_bwd
    DESCRIPTOR conv_depthwise_valu_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
