# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_group_{fwd,bwd} and their _tf32 siblings ship JIT descriptors only (compiled at plan build), for
# every arch; each descriptor names its auxiliary kernels (the filter expansion, the staging copies, the TF32
# split). The forward engines take fused pointwise epilogues.
# The TF32 siblings ship only where their bf16 matrix atoms run (as the original: gfx90a, gfx942, gfx950, gfx11,
# gfx12); elsewhere their catalog is empty, and the packer refuses an empty KDP.
set(_conv_group_tf32_archs gfx90a gfx942 gfx950 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153
    gfx1200 gfx1201)
hkp_jitkc_engine(
    NAME conv_group_fwd
    DESCRIPTOR conv_group_fwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_group_bwd
    DESCRIPTOR conv_group_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_group_fwd_tf32
    DESCRIPTOR conv_group_fwd_tf32.jitkcd.json
    AOT_SELECT none
    ARCHS ${_conv_group_tf32_archs}
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_group_bwd_tf32
    DESCRIPTOR conv_group_bwd_tf32.jitkcd.json
    AOT_SELECT none
    ARCHS ${_conv_group_tf32_archs}
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
