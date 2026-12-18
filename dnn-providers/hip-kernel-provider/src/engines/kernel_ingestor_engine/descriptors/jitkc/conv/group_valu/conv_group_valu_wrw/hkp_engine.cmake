# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_group_valu_wrw ships JIT descriptors only (compiled at plan build), for every arch.
hkp_jitkc_engine(
    NAME conv_group_valu_wrw
    DESCRIPTOR ${HKP_JITKC_CONV_DIR}/group_valu/kernels/conv_group_valu_wrw/conv_group_valu_wrw.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionWrw)
