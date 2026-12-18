# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_depthwise_valu_fwd ships JIT descriptors only (compiled at plan build), for every arch. It takes
# fused pointwise epilogues.
hkp_jitkc_engine(
    NAME conv_depthwise_valu_fwd
    DESCRIPTOR ${HKP_JITKC_CONV_DIR}/depthwise/kernels/conv_depthwise_valu_fwd/conv_depthwise_valu_fwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise)
