# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_igemm_fwd and jitkc:conv_igemm_bwd ship JIT descriptors only (compiled at plan build), for
# every arch (FMA configs serve every target). The forward engine takes fused pointwise epilogues.
hkp_jitkc_engine(
    NAME conv_igemm_fwd
    DESCRIPTOR conv_igemm_fwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_igemm_bwd
    DESCRIPTOR conv_igemm_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
# The TF32-class siblings, one form an engine (f32 graphs; numerical note tensor_core, as cuDNN states TF32):
# jitkc:conv_igemm_{fwd,bwd}_tf32 (bf16x3 on bf16 atoms) and jitkc:conv_igemm_{fwd,bwd}_xf32 (xf32, gfx942; opt-in:
# they decline unless HIP_KERNEL_PROVIDER_JITKC_CONV_XF32 is set). Each ships only where its atoms run; elsewhere its
# catalog is empty, and the packer refuses an empty KDP.
set(_conv_igemm_tf32_archs gfx90a gfx942 gfx950 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153
    gfx1200 gfx1201 gfx1250)
hkp_jitkc_engine(
    NAME conv_igemm_fwd_tf32
    DESCRIPTOR conv_igemm_fwd_tf32.jitkcd.json
    AOT_SELECT none
    ARCHS ${_conv_igemm_tf32_archs}
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_igemm_bwd_tf32
    DESCRIPTOR conv_igemm_bwd_tf32.jitkcd.json
    AOT_SELECT none
    ARCHS ${_conv_igemm_tf32_archs}
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_igemm_fwd_xf32
    DESCRIPTOR conv_igemm_fwd_xf32.jitkcd.json
    AOT_SELECT none
    ARCHS gfx942
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml
    LANE_ENVIRONMENT HIP_KERNEL_PROVIDER_JITKC_CONV_XF32=1)
hkp_jitkc_engine(
    NAME conv_igemm_bwd_xf32
    DESCRIPTOR conv_igemm_bwd_xf32.jitkcd.json
    AOT_SELECT none
    ARCHS gfx942
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml
    LANE_ENVIRONMENT HIP_KERNEL_PROVIDER_JITKC_CONV_XF32=1)
