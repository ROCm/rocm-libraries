# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_depthwise_mfma_bwd ships JIT descriptors only (compiled at plan build), for the MFMA archs.
hkp_jitkc_engine(
    NAME conv_depthwise_mfma_bwd
    DESCRIPTOR ${HKP_JITKC_CONV_DIR}/depthwise/kernels/conv_depthwise_mfma_bwd/conv_depthwise_mfma_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS gfx908 gfx90a gfx942 gfx950
    BUNDLES ConvolutionBwd)
