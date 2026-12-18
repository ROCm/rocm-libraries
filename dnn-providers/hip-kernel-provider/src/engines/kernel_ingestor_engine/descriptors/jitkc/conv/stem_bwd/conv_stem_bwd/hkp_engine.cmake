# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_stem_bwd ships JIT descriptors only (compiled at plan build), for every arch.
hkp_jitkc_engine(
    NAME conv_stem_bwd
    DESCRIPTOR ${HKP_JITKC_CONV_DIR}/stem_bwd/kernels/conv_stem_bwd/conv_stem_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd)
