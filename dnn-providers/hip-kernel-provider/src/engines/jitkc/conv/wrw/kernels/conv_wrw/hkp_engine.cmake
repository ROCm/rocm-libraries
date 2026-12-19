# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_wrw ships JIT descriptors only (compiled at plan build); its auxiliaries (hipdnn.auxiliaries)
# ship beside it. It ships on every arch whose catalog has configs: the matrix
# atoms on gfx908 (bf16 on its 32x32x4 atom), gfx90a, gfx942, gfx950, gfx11 and gfx12, and the FMA
# loops on gfx906, gfx10 and gfx1250. The packer refuses an empty KDP.
hkp_jitkc_engine(
    NAME conv_wrw
    DESCRIPTOR conv_wrw.jitkcd.json
    AOT_SELECT none
    ARCHS gfx906 gfx908 gfx90a gfx942 gfx950 gfx9-4-generic
          gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036
          gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx11-generic
          gfx1200 gfx1201 gfx1250 gfx12-generic
    BUNDLES ConvolutionWrw
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
# jitkc:conv_wrw_tf32, the TF32-class sibling (f32 graphs; numerical note tensor_core, as cuDNN states TF32): the
# original's three-bf16 configs of loops 0, 1 and 6 on conv_wrw's bf16 atoms, behind conv_tf32_split. It ships where
# the original admits them (its threeBf16Pays: gfx942, gfx950, gfx11, gfx12, gfx1250); elsewhere its catalog is
# empty, and the packer refuses an empty KDP.
hkp_jitkc_engine(
    NAME conv_wrw_tf32
    DESCRIPTOR conv_wrw_tf32.jitkcd.json
    AOT_SELECT none
    ARCHS gfx942 gfx950
          gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx11-generic
          gfx1200 gfx1201 gfx1250 gfx12-generic
    BUNDLES ConvolutionWrw
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
