# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:conv_fft_{fwd,bwd,wrw} ship JIT descriptors only (compiled at plan build), for every arch: the
# kernels are VALU only. Each plan launches several stages of its own descriptor (filter / data /
# product / output, or the depthwise and backward-weights forms). The forward engine takes fused
# pointwise epilogues, so its lane also runs the fused forward bundles.
hkp_jitkc_engine(
    NAME conv_fft_fwd
    DESCRIPTOR ${HKP_JITKC_CONV_DIR}/fft/kernels/conv_fft/conv_fft_fwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionFwd ConvolutionFwdPointwise)
hkp_jitkc_engine(
    NAME conv_fft_bwd
    DESCRIPTOR ${HKP_JITKC_CONV_DIR}/fft/kernels/conv_fft/conv_fft_bwd.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionBwd)
hkp_jitkc_engine(
    NAME conv_fft_wrw
    DESCRIPTOR ${HKP_JITKC_CONV_DIR}/fft/kernels/conv_fft/conv_fft_wrw.jitkcd.json
    AOT_SELECT none
    ARCHS ALL
    BUNDLES ConvolutionWrw)
