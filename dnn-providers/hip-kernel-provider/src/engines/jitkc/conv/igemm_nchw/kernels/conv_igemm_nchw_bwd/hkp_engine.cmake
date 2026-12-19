# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_igemm_nchw_bwd ships JIT descriptors only (compiled at plan build), for every arch: the
# FMA kernel runs everywhere, the matrix-core configs where the descriptor's constraints admit them.
hkp_jitkc_engine(
    NAME conv_igemm_nchw_bwd
    DESCRIPTOR conv_igemm_nchw_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
# The three-bf16 TF32 sibling jitkc:conv_igemm_nchw_bwd_tf32 (f32 graphs; numerical note tensor_core, as cuDNN
# states TF32) ships the original's f32x3 configs on the WMMA targets: gfx11, gfx12 and gfx1250. The engine admits
# graphs only where the original measured three-bf16 paying (JitkcConvIgemmNchw.cpp, igemmNchwTf32Admits): on
# gfx90a, gfx942 and gfx950 it ran at 0.05-0.74x of the best exact config, so the engine is not registered there
# (it would admit nothing, and its integration lanes would run no case).
hkp_jitkc_engine(
    NAME conv_igemm_nchw_bwd_tf32
    DESCRIPTOR conv_igemm_nchw_bwd_tf32.jitkcd.json
    AOT_SELECT none
    ARCHS gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201 gfx1250
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
