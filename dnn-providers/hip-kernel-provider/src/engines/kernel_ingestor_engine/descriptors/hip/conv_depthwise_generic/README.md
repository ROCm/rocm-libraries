# Generic 2D depthwise forward convolution

`hipkernel:CONV_DEPTHWISE_GENERIC_FWD` is a HIP ingestor pack for one
`ConvolutionFwdAttributes` node that is a 2D depthwise convolution. The kernel
comes from the MIOpen solver `ConvGenericDepthwiseFwd2D`
(ROCm/rocm-libraries#13683). The native half is
`packs/ConvDepthwiseGenericNative.cpp`.

## Supported contract

- gfx950 only. Other architectures decline at graph match.
- Cross-correlation, 2D. x is packed NCHW, w is packed C x 1 x KH x KW and y is
  packed NCHW. One filter per channel. Channel multipliers and grouped
  convolutions with more than one channel per group decline.
- x, w and y share one storage type, `HALF` or `BFLOAT16`.
- Filter extents 1 to 15, strides 1 to 8, dilations 1 to 8. Padding is
  non-negative and symmetric (pre equals post on each axis).
- y must have the output shape the geometry implies. Each plane's input and
  output element counts and `N * C` fit in 32 bits.
- All operands are device buffers. Virtual and pass-by-value tensors decline.

## Variants and ranking

The bundle has four kernels: `direct` and `lds` for each of `HALF` and
`BFLOAT16`. `direct` reads the input through the cache. `lds` stages an input
tile in LDS. The launch rules and the variant choice are the solver's, so the
default ranking scores the variant the solver's heuristic picks at 1 and the
other at 0. A variant that cannot launch the shape declines at kernel match.

## Compilation and persistence

The kernel is compiled with HIPRTC from the embedded source. The filter size,
stride, dilation and outputs per thread are compile-time constants, so each
geometry gets its own compile. The kernel needs no workspace. Plans are not
saved.

## Testing

Matcher, binding and ranking tests:

```sh
build/bin/hip_kernel_provider_tests --gtest_filter='TestConvDepthwiseGeneric*.*'
```

Graph correctness runs the `ConvolutionFwd` `Default` bundles pinned to this
engine. The engine declines every case outside the contract above, and those
cases skip.

```sh
build/bin/hipdnn_integration_tests \
  --test-article build/lib/hipdnn_plugins/engines/libhip_kernel_provider.so \
  --test-engine hipkernel:CONV_DEPTHWISE_GENERIC_FWD \
  --test-config dnn-providers/hip-kernel-provider/config/hipkernel_CONV_DEPTHWISE_GENERIC_FWD.toml \
  --golden-data-dir dnn-providers/integration-tests/integration-test-bundles \
  --gtest_filter='standard_ConvolutionFwd_Default.*'
```
