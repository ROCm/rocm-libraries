# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_depthwise_valu_wrw ships JIT descriptors only (compiled at plan build), for every arch; its fold
# (conv_depthwise_valu_wrw_fold) ships beside them as the engine's auxiliary kernel.
hkp_jitkc_engine(
    NAME conv_depthwise_valu_wrw
    DESCRIPTOR ${HKP_JITKC_CONV_DIR}/depthwise/kernels/conv_depthwise_valu_wrw/conv_depthwise_valu_wrw.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionWrw)
