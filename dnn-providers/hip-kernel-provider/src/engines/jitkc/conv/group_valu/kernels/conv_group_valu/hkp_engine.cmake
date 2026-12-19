# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_group_valu_fwd and jitkc:conv_group_valu_bwd ship JIT descriptors only (compiled at
# plan build), for every arch; each plan runs the descriptor's prepare stage, then its main stage.
# The forward engine takes fused pointwise epilogues.
hkp_jitkc_engine(
    NAME conv_group_valu_fwd
    DESCRIPTOR conv_group_valu_fwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_group_valu_bwd
    DESCRIPTOR conv_group_valu_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
