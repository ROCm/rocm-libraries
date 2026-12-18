# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_depthwise_rows_bwd ships JIT descriptors only (compiled at plan build), for every arch.
hkp_jitkc_engine(
    NAME conv_depthwise_rows_bwd
    DESCRIPTOR ${HKP_JITKC_CONV_DIR}/depthwise/kernels/conv_depthwise_rows_bwd/conv_depthwise_rows_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd)
