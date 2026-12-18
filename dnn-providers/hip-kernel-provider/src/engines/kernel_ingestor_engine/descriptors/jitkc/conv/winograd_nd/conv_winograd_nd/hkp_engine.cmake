# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_winograd_nd_fwd ships JIT descriptors only (compiled at plan build), for gfx1250 only: its GEMM is
# gfx1250's exact-fp32 16x16x4 WMMA. It takes fused pointwise epilogues.
hkp_jitkc_engine(
    NAME conv_winograd_nd_fwd
    DESCRIPTOR ${HKP_JITKC_CONV_DIR}/winograd_nd/kernels/conv_winograd_nd/conv_winograd_nd_fwd.jitkcd.json
    AOT_SELECT none
    ARCHS gfx1250
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise)
