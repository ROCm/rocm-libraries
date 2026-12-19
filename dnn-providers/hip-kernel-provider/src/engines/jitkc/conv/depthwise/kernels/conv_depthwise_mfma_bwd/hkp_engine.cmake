# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_depthwise_mfma_bwd ships JIT descriptors only (compiled at plan build), for the MFMA archs.
hkp_jitkc_engine(
    NAME conv_depthwise_mfma_bwd
    DESCRIPTOR conv_depthwise_mfma_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS gfx908 gfx90a gfx942 gfx950
    BUNDLES ConvolutionBwd
    CATEGORIES ../../../common/jitkc_conv_test_categories_integration.yaml
    LANE_TOML ../../../common/jitkc_conv_lane.toml)
