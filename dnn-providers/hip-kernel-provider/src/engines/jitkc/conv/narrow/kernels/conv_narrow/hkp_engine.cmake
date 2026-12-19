# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_narrow_fwd and jitkc:conv_narrow_bwd ship JIT descriptors only (compiled at plan
# build), for every arch; each carries conv_narrow_prepare as its auxiliary kernel. The forward engine takes
# fused pointwise epilogues.
hkp_jitkc_engine(
    NAME conv_narrow_fwd
    DESCRIPTOR conv_narrow_fwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_narrow_bwd
    DESCRIPTOR conv_narrow_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
