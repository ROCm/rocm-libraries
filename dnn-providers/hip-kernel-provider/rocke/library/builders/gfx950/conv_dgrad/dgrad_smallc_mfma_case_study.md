<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# Small-C stem dgrad on gfx950 MFMA (fp32 / TF32)

Measured numbers are deliberately absent — see `platform/AGENTS.md` §Compliance.

## Problem

The backward-data pass of a stem convolution (3 dX channels; the 7x7
stride-2 stem of the detection backbones, the 3x3 stride-1 stem of the SSD
backbone) ran on implicit GEMM, the tilde (stride-phase) binary for the
strided stem. Two things made it the slowest dgrad class per flop:

* the GEMM's N dimension is the dX channel count, so a 16-wide MMA tile
  carries 3 real columns;
* every GEMM row gathers its im2col dY operand straight from memory, once
  per filter tap, and with only 3 columns there is no reuse of that operand
  across N: the kernel streams many times the dY tensor through L2.

Counters on the implicit binary show MFMA busy far below the other dgrad
classes and L2 traffic many times the dY size.

## Mechanism

`build_dgrad_smallc_mfma` (variant `direct_dgrad_smallc_mfma`) is the MFMA
form of the gfx1250 `build_dgrad_smallc_wmma` (see
`library/kernels/common/conv_dgrad_smallc_mfma.py`):

1. A block owns an `out_h x out_w` dX tile and the dY window that reaches it
   (footprint plus halo; neighbours recompute the halo pixels).
2. `Z[q, (r, s, c)] = sum_k dY[q, k] W[k, r, s, c]`: the columns are the
   flattened filter (147 for 7x7x3), so the MMA tiles are full; the dY
   operand is each window pixel's channel row, read once per column pass with
   16-byte loads.
3. Each column pass is staged in LDS (fp32) and overlap-added phase by phase
   into the dX outputs each thread owns (compile-time tap lists), then stored.

## Levers tried (keep / revert)

| Lever | Outcome |
| --- | --- |
| One column pass, all accumulators resident (8 waves, 2 waves/SIMD) | kept as a grid point (fp32 7x7) |
| Column passes (`waves_c * tiles_c` < column tiles) to shrink the accumulators and the LDS copy | kept: the best TF32 7x7 point is two passes |
| Larger dX tiles (32x64, 64x64) to cut the halo recompute | reverted: more passes re-read the dY window, and the accumulator footprint caps occupancy |
| Register prefetch of the next K step / next tile | reverted: no gain (the K loop is two steps for K=64); removed from the kernel |
| Persistent blocks walking several tiles | reverted: no gain; removed |
| Splitting columns across waves (`waves_c = 2`) | kept in the grid, never the best point |

With the epilogue removed (an experiment only), the GEMM part alone takes
most of the kernel time: what is left on fp32 is the halo recompute (a 32x32
dX tile of the 7x7 stride-2 stem computes Z for a 19x19 window, 1.4x the
dY pixels it owns) and the column padding to whole tiles.

## Correctness

Verified with `--verify` on every stem shape of the corpus in fp32 and TF32,
and by `library/tests/test_dgrad_smallc_mfma.py` against
`torch.nn.grad.conv2d_input` (fp64 reference; fp32 and TF32 bounds) over
non-tile-multiple extents, several column passes and both wave splits. The
overlap-add sums in a fixed order, so the kernel is deterministic.

## Replay

```bash
# from library/, PYTHONPATH=$(pwd)/../platform/python:$(pwd)
python3 -m benchmarks.common.benchmark_direct_conv --compile-all \
    --direction dgrad --dtype fp32 --cache-dir <cache> --jobs 0
python3 -m benchmarks.common.benchmark_direct_conv --run-from-cache <cache> \
    --direction dgrad --variants direct_dgrad_smallc_mfma --verify --timing staged \
    --N 16 --C 3 --K 64 --Hi 800 --Wi 800 --Y 7 --X 7 --sH 2 --sW 2 --pH 3 --pW 3 \
    --dtype fp32
```

Compare against the implicit-GEMM tilde binary of the same problem
(`benchmark_implicit_gemm_conv --run-from-cache ... --direction dgrad`).
