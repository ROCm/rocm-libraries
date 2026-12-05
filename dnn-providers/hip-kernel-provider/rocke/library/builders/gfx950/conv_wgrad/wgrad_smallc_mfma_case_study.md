<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# Small-C stem wgrad on gfx950 MFMA (fp32 / TF32)

Measured numbers are deliberately absent — see `platform/AGENTS.md` §Compliance.

Companion to the dgrad study
[`../conv_dgrad/dgrad_smallc_mfma_case_study.md`](../conv_dgrad/dgrad_smallc_mfma_case_study.md).

## Problem

The weight gradient of a stem convolution (3 input channels; the 7x7 stride-2
stem of the detection backbones, the 3x3 stride-1 stem of the SSD backbone)
ran on implicit GEMM, which gathers the im2col X operand from memory once per
filter tap and pads the reduction to its tile. On gfx950 no direct wgrad
kernel served fp32 storage for these shapes (the gather kernel reads 16-bit
data with transpose reads).

## Mechanism

`build_wgrad_smallc_mfma` (variant `direct_wgrad_smallc_mfma`):

1. The GEMM is `dW[k, (r, s, c)]`: rows are the dY channels, columns the
   flattened filter (147 for 7x7x3), the reduction every output pixel.
2. A block stages the input window of a `tile_h x 32` output tile in LDS once.
   One reduction step is one output row of the tile: lane `(l16, lgrp)` holds
   pixels `lgrp*8 .. +7`. The X fragment is gathered from the window at a
   stride of `S*C` from a lane base fixed for the kernel; the dY fragment is 8
   scalar loads of one channel (16 lanes read a contiguous 64-byte run).
3. Every wave owns whole dY-channel tiles and every column tile, so no wave
   reduces with another; the accumulators stay in registers over the
   `tiles_per_block` tiles a block walks and are added into dW with one
   atomic per element.

## Levers (keep / revert)

| Lever | Outcome |
| --- | --- |
| Direct fp32 / emulated TF32 MMAs on fp32 fragments | kept for fp32 |
| TF32: the window stored pre-split (bf16 `big` / `small` side by side in a dword, split once per element at staging), the dY fragment split in registers, physical BF16 MMAs issued directly | kept: without it the per-wave split of every gathered X fragment made the TF32 kernel slower than the fp32 one |
| `tiles_per_block` (persistent walk) | kept as a knob: large batches want long walks (fewer atomics), small ones short walks (enough blocks) |
| Two waves of two dY-channel tiles each | kept as a grid point, rarely best |

## Correctness

`library/tests/test_wgrad_smallc_mfma.py` checks dW against
`torch.nn.grad.conv2d_weight` (fp64 reference; fp32 and TF32 bounds) on every
stem, non-tile-multiple extents and partial channel tiles; the pre-split split
is the implicit-GEMM helper's (the BF16x3 lowering's values). Every timed
kernel passed the sweep's `--verify`. The atomics make the summation order
hardware-dependent, as for the other atomic direct wgrad kernels.

## Replay

```bash
# from library/, PYTHONPATH=$(pwd)/../platform/python:$(pwd)
python3 -m benchmarks.common.benchmark_direct_conv --compile-all \
    --direction wgrad --dtype tf32 --cache-dir <cache> --jobs 0
python3 -m benchmarks.common.benchmark_direct_conv --run-from-cache <cache> \
    --direction wgrad --variants direct_wgrad_smallc_mfma --verify --timing staged \
    --N 16 --C 3 --K 64 --Hi 800 --Wi 800 --Y 7 --X 7 --sH 2 --sW 2 --pH 3 --pW 3 \
    --dtype tf32
```
