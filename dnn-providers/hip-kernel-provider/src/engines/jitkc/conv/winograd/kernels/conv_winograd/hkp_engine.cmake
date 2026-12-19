# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_winograd_{fwd,bwd} (f32, f16), their bf16 and F(4,3) (f32) siblings and jitkc:conv_winograd_wrw ship JIT
# descriptors only (compiled at plan build), for every arch: the multipass variant runs everywhere. Each UKD's
# stages (filter, input, output passes) are its own descriptor under the `stage` knob; the shared staging copies
# (conv_common) ship as auxiliaries. The forward engines take fused pointwise epilogues, so their lanes also run
# the fused forward bundles.
hkp_jitkc_engine(
    NAME conv_winograd_fwd
    DESCRIPTOR conv_winograd_fwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_winograd_bwd
    DESCRIPTOR conv_winograd_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_winograd_fwd_bf16
    DESCRIPTOR conv_winograd_fwd_bf16.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_winograd_bwd_bf16
    DESCRIPTOR conv_winograd_bwd_bf16.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_winograd_fwd_f43
    DESCRIPTOR conv_winograd_fwd_f43.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
hkp_jitkc_engine(
    NAME conv_winograd_bwd_f43
    DESCRIPTOR conv_winograd_bwd_f43.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
# Backward weights F(3,r): FMA thread tiles on every arch, matrix atoms (MFMA, WMMA) where they run.
hkp_jitkc_engine(
    NAME conv_winograd_wrw
    DESCRIPTOR conv_winograd_wrw.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionWrw
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
