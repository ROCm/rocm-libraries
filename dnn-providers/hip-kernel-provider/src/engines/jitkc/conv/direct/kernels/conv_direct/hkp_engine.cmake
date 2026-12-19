# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_direct_{fwd,bwd} and the three-bf16 siblings jitkc:conv_direct_{fwd,bwd}_tf32 ship JIT
# descriptors only (compiled at plan build), for every arch; each config's own constraints (the HIP ship list
# as the `ship` knob, the atom on the target) decide where it runs. Their auxiliary kernels (weight format,
# the K2_LARGE build, the shared conv_common pre- and post-passes) ship in each engine's tree (hipdnn.auxiliaries).
# The forward engines take fused pointwise epilogues, so their lanes also run the fused forward bundles.
# The TF32 siblings ship only where their bf16 matrix atoms run (gfx908, gfx90a, gfx942, gfx950, gfx11, gfx12);
# elsewhere their catalog is empty, and the packer refuses an empty KDP.
set(_conv_direct_tf32_archs gfx908 gfx90a gfx942 gfx950 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153
    gfx1200 gfx1201 gfx1250)
hkp_jitkc_engine(
    NAME conv_direct_fwd
    DESCRIPTOR conv_direct_fwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_direct_bwd
    DESCRIPTOR conv_direct_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_direct_fwd_tf32
    DESCRIPTOR conv_direct_fwd_tf32.jitkcd.json
    AOT_SELECT none
    ARCHS ${_conv_direct_tf32_archs}
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_direct_bwd_tf32
    DESCRIPTOR conv_direct_bwd_tf32.jitkcd.json
    AOT_SELECT none
    ARCHS ${_conv_direct_tf32_archs}
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
