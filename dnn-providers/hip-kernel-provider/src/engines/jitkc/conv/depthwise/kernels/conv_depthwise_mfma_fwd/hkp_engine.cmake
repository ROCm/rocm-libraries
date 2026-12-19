# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_depthwise_mfma_fwd ships JIT descriptors only (compiled at plan build), for the MFMA archs. It
# takes fused pointwise epilogues.
hkp_jitkc_engine(
    NAME conv_depthwise_mfma_fwd
    DESCRIPTOR conv_depthwise_mfma_fwd.jitkcd.json
    AOT_SELECT none
    ARCHS gfx908 gfx90a gfx942 gfx950
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
