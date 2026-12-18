# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_naive_fwd ships JIT descriptors only (compiled at plan build), for every arch. It takes
# fused pointwise epilogues, so its lane also runs the fused forward bundles.
hkp_jitkc_engine(
    NAME conv_naive_fwd
    DESCRIPTOR ${HKP_JITKC_CONV_DIR}/naive/kernels/conv_naive_fwd/conv_naive_fwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise)
