// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// The argument block of the generic depthwise forward kernel (ConvDepthwiseGeneric.cpp). The host
// fills it and the kernel reads it. HIPRTC compiles the kernel with this file as an embedded
// include, so it uses builtin types only and no standard headers.

#pragma once

/// One 2-D depthwise forward convolution of packed NCHW tensors. `planes` is n * c. The tile
/// fields are used by the LDS variant, `strips` by the direct variant; the host zeroes the
/// fields its variant does not read.
struct ConvDepthwiseGenericArgs
{
    const void* in;
    const void* filter;
    void* out;
    int channels;
    int planes;
    int inH;
    int inW;
    int outH;
    int outW;
    int padH;
    int padW;
    int tileH;
    int tileW;
    int tilePlanes;
    int ldsPitch;
    int tilesW;
    int tilesH;
    int strips;
    int padding0; // keeps the struct size a multiple of 8 on host and device alike
};
