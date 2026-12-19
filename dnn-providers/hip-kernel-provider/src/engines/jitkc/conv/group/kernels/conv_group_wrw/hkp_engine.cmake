# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_group_wrw ships JIT descriptors only (compiled at plan build), for every arch, with the shared
# fixed-order reduce as its auxiliary.
hkp_jitkc_engine(
    NAME conv_group_wrw
    DESCRIPTOR conv_group_wrw.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionWrw
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
# jitkc:conv_group_wrw_tf32, the TF32-class sibling (fp32 graphs, wide groups; numerical note tensor_core):
# conv_group_wrw's kernel on three bf16 parts of x and dy (conv_tf32_split). It ships where its wide tiles run on
# the bf16 MFMA atom, as the forward and backward-data TF32 siblings (gfx90a, gfx942, gfx950; conv_group_wrw's wide
# form is MFMA only, so there is no gfx11 / gfx12 config); elsewhere its catalog is empty, and the packer refuses an
# empty KDP.
hkp_jitkc_engine(
    NAME conv_group_wrw_tf32
    DESCRIPTOR conv_group_wrw_tf32.jitkcd.json
    AOT_SELECT none
    ARCHS gfx90a gfx942 gfx950
    BUNDLES ConvolutionWrw
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
