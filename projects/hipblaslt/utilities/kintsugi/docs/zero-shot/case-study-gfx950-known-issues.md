# TensileLite known issues found by the gfx950 evaluation

This page belongs to the [gfx950 case study](case-study-gfx950.md). It records the kernels of the
frozen zero-shot library that return a wrong result or fault on the device, as known issues of
TensileLite, and it restates the three known gfx950 buffer-load bugs. It also records the 244
kernels of the frozen library that do not assemble. They were removed from the published logic
files, so that the gfx950 device library builds. Read it before you ship or reuse one of these
kernels, and when you work on the generator.

TensileLite's generator derived each of these kernels as legal, and its loader and logic check
accepted them. Kintsugi takes a configuration that TensileLite accepts as valid. A kernel that
computes a wrong result is a TensileLite code generation or validation bug, to be fixed there.
Nothing is fixed here, and nothing was withdrawn from the frozen library.

## How a kernel gets on this list

The verification pass of the [GPU evaluation](case-study-gfx950-evaluation.md) ran each row once
more on each side with `--verify_strict`, one cold call and one timed call, `trig_float` data, alpha
1 and beta 0. The bench compares the GPU result with its CPU reference. A row counts against the
zero-shot kernel only when develop's kernel passes the same row. Rows that fail on both sides are
not held against either side. They are almost all rows of the TF32 types, where the strict check
compares a reduced precision compute type with a full precision reference.

| Kind of issue | Kernels | Rows |
|---|---:|---:|
| The kernel returns a wrong result (norm error above 0.01, or no norm at all) | 82 | 167 |
| The kernel faults with an illegal memory access | 1 | 5 |
| The kernel only misses the tolerance of the strict check (norm error at most 0.01) | 9 | 10 |

The pass verified 1,580 zero-shot kernels on 3,575 rows. Rows above 2e12 floating point operations
were not verified, so a kernel that only serves such rows has no verdict. The failing rows are on
both MI350X nodes.

## The kernel that faults

The kernel with SolutionUID `0ucxsC9TaHxR` of FP16 TT ends every bench process with an illegal
memory access (HIP error 700) before a result is printed. It serves 5 rows of the main list, and
develop's kernel runs all of them. In the timing pass on MI355X it faults on 4 of the same rows.

| Parameter | Value |
|---|---|
| Macro tile and DepthU | 16x64x32 |
| MatrixInstruction | 16x16x1 |
| MIWaveTile | 1_1 |
| DirectToLdsA | 1 |
| DirectToLdsB | 1 |
| PrefetchGlobalRead | 8 |
| PrefetchLocalRead | 1 |
| TransposeLDS | 1 |
| GlobalReadVectorWidthA | 2 |
| GlobalReadVectorWidthB | 8 |
| LocalReadVectorWidth | -1 |
| VectorWidthA | 1 |
| VectorWidthB | 1 |
| StoreVectorWidth | 1 |
| NumLoadsCoalescedA | 1 |
| NumLoadsCoalescedB | 1 |
| LdsPadA | 16 |
| LdsPadB | 16 |

| Row | M | N | K | Node |
|---|---:|---:|---:|---|
| v9-2433 | 256 | 224 | 144 | Node B |
| v9-2434 | 576 | 208 | 736 | Node B |
| v9-2435 | 608 | 432 | 32 | Node A |
| v9-2436 | 656 | 112 | 32 | Node B |
| v9-2751 | 16 | 64 | 659520 | Node B |

## The kernels that return a wrong result

One line per kernel, with the most failing rows first. The norm error is the worst over the failing
rows. The column for MI355X gives the record of the same kernel in the part of the verification that
ran there. The full kernel names and every failing row are in
[known-issues.tsv](case-study-gfx950/data/known-issues.tsv).

| SolutionUID | Data type | Transpose | Macro tile and DepthU | MatrixInstruction | Wave tile | DirectToLds A, B | PrefetchGlobalRead | PrefetchLocalRead | Rows verified | Rows failing | Worst norm error | Example rows | MI355X |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `0ucxsAn8K3XN` | TF32X1 | TT | 64x768x8 | 32x32x1 | 2x6 | 0, 0 | 2 | 0 | 9 | 9 | 1.1e+05 | epi-v9-2233-act_gelu, epi-v9-2233-act_relu | fails 9 of 9 |
| `0ucxs8kbMKCX` | FP16 | TN | 352x256x64 | 16x16x1 | 11x8 | 0, 0 | 2 | 1 | 8 | 8 | 13 | epi-v9-3060-act_gelu, epi-v9-3060-act_relu | fails 5 of 5 |
| `0ucxs8kaVyGI` | FP16 | TN | 128x128x96 | 16x16x1 | 4x4 | 0, 0 | 2 | 1 | 7 | 7 | none | epi-v9-2460-act_gelu, epi-v9-2460-act_relu | fails 4 of 4 |
| `0ucxs8O1mZUK` | BF16 | TN | 224x160x64 | 16x16x1 | 7x5 | 0, 0 | 2 | 1 | 5 | 5 | 1.07e+03 | v9-3266, v9-3268 | fails 2 of 2 |
| `0ucxs9RA0HBI` | BF16 | TT | 96x512x8 | 32x32x1 | 3x4 | 0, 0 | 2 | 0 | 5 | 5 | 3.79e+04 | ptr-v9-3991, v9-3835 | fails 3 of 3 |
| `0ucxsC9TmBtw` | FP16 | TT | 384x160x48 | 32x32x1 | 3x5 | 1, 1 | 3 | 1 | 5 | 5 | 1.67 | v9-2477, v9-2513 | fails 4 of 4 |
| `0ucxrge6W9UC` | MXFP4S | TN | 128x256x256 | 16x16x1 | 8x4 | 0, 0 | 2 | 1 | 22 | 5 | 0.696 | v9-4679, v9-4700 | fails 2 of 5 |
| `0ucxsA8sKAar` | FP16 | NN | 128x160x48 | 32x32x1 | 1x5 | 1, 1 | 5 | 1 | 4 | 4 | 3.67e+03 | v9-2440, v9-2445 | fails 3 of 3 |
| `0ucxs2dgFFXg` | FP16 | NT | 16x384x48 | 16x16x1 | 1x6 | 0, 0 | 2 | 0 | 4 | 4 | 69.8 | v9-2931, v9-2936 | fails 1 of 1 |
| `0ucxs8ka6iqa` | FP16 | TN | 352x288x64 | 16x16x1 | 11x9 | 0, 0 | 2 | 1 | 4 | 4 | 1 | v9-2501, v9-2506 | fails 3 of 3 |
| `0ucxs8kb7Gyk` | FP16 | TN | 224x160x64 | 16x16x1 | 7x5 | 0, 0 | 2 | 1 | 4 | 4 | 2.15e+03 | v9-2466, v9-2468 | not verified there |
| `0ucxs9zrhC5O` | BF16 | NN | 1408x32x8 | 32x32x1 | 11x1 | 0, 0 | 2 | 0 | 3 | 3 | 2.49e+05 | v9-3763, v9-3968 | fails 2 of 2 |
| `0ucxs9zrsFZ6` | BF16 | NN | 192x256x8 | 32x32x1 | 6x2 | 0, 0 | 2 | 0 | 3 | 3 | 3.62e+03 | v9-3801, v9-3846 | fails 2 of 2 |
| `0ucxs9zrsSQM` | BF16 | NN | 16x512x48 | 16x16x1 | 1x8 | 0, 0 | 2 | 0 | 3 | 3 | 0.333 | v9-3724, v9-3725 | fails 2 of 2 |
| `0ucxs9zsan1G` | BF16 | NN | 192x16x192 | 16x16x1 | 3x1 | 0, 0 | 2 | 1 | 3 | 3 | none | v9-3766, v9-3767 | fails 2 of 2 |
| `0ucxsCV0V180` | BF16 | NT | 16x384x96 | 16x16x1 | 1x6 | 0, 0 | 2 | 0 | 3 | 3 | 69.3 | v9-3737, v9-3738 | fails 2 of 2 |
| `0ucxs8O1bRZY` | BF16 | TN | 192x192x64 | 16x16x1 | 6x6 | 0, 0 | 2 | 1 | 3 | 3 | 4.74e+03 | v9-3420, v9-3423 | fails 1 of 1 |
| `0ucxs9RAaEvt` | BF16 | TT | 768x32x48 | 32x32x1 | 6x1 | 0, 0 | 2 | 0 | 4 | 3 | 0.333 | v9-3795, v9-3797 | fails 3 of 3 |
| `0ucxsC9UOIZ8` | FP16 | TT | 128x256x48 | 32x32x1 | 2x4 | 1, 1 | 4 | 1 | 3 | 3 | 3.42 | v9-2511, v9-2515 | not verified there |
| `0ucxs9x2PYgk` | TF32X1 | NT | 256x192x8 | 32x32x1 | 2x3 | 0, 0 | 2 | 0 | 3 | 3 | 9.97e+03 | v9-2216, v9-2256 | fails 3 of 3 |
| `0ucxs9zs0lH1` | BF16 | NN | 64x640x8 | 32x32x1 | 2x5 | 0, 0 | 2 | 0 | 2 | 2 | 1.31e+21 | ptr-v9-3961, v9-3961 | fails 2 of 2 |
| `0ucxsCUzot6i` | BF16 | NT | 160x192x96 | 16x16x1 | 5x6 | 0, 0 | 2 | 0 | 2 | 2 | 1.02 | v9-3250, v9-3491 | not verified there |
| `0ucxsCV0970Y` | BF16 | NT | 16x512x48 | 16x16x1 | 1x8 | 0, 0 | 2 | 0 | 2 | 2 | 2.41 | v9-3734, v9-3735 | fails 1 of 1 |
| `0ucxphLN30LG` | F8 | NT | 128x128x96 | 32x32x1 | 1x4 | 0, 0 | 2 | 0 | 2 | 2 | 0.4 | v9-4050, v9-4051 | fails 1 of 1 |
| `0ucxs8kaGUTY` | FP16 | TN | 224x320x64 | 16x16x1 | 7x5 | 0, 0 | 2 | 1 | 2 | 2 | 1 | v9-2502, v9-2625 | fails 2 of 2 |
| `0ucxs8kaVg4x` | FP16 | TN | 288x320x64 | 16x16x1 | 9x10 | 0, 0 | 2 | 1 | 2 | 2 | 355 | v9-2507, v9-3101 | fails 2 of 2 |
| `0ucxs8kbdhBq` | FP16 | TN | 192x160x64 | 16x16x1 | 6x5 | 0, 0 | 2 | 1 | 2 | 2 | 9.76e+03 | v9-3143, v9-3183 | fails 1 of 1 |
| `0ucxsC9TVt3P` | FP16 | TT | 16x576x64 | 16x16x1 | 1x9 | 0, 0 | 2 | 1 | 2 | 2 | 1.25e+04 | v9-2952, v9-2954 | fails 2 of 2 |
| `0ucxsC9TlgYB` | FP16 | TT | 256x160x8 | 32x32x1 | 2x5 | 0, 0 | 2 | 0 | 2 | 2 | 6.86e+03 | v9-3039, v9-3156 | fails 1 of 1 |
| `0ucxrfZ29TRs` | MXFP4B | TN | 128x192x256 | 16x16x1 | 4x6 | 0, 0 | 2 | 1 | 4 | 2 | 0.654 | v9-4830, v9-4833 | fails 2 of 2 |
| `0ucxrfZ2u7mX` | MXFP4B | TN | 192x128x256 | 16x16x1 | 6x4 | 0, 0 | 2 | 1 | 5 | 2 | 0.676 | v9-4796, v9-4798 | fails 2 of 2 |
| `0ucxrge68OLC` | MXFP4S | TN | 64x32x768 | 16x16x1 | 2x2 | 0, 0 | 2 | 1 | 2 | 2 | 0.473 | v9-4732, v9-4733 | fails 1 of 1 |
| `0ucxrge6Arn7` | MXFP4S | TN | 256x128x256 | 16x16x1 | 4x8 | 0, 0 | 2 | 1 | 9 | 2 | 0.707 | v9-4667, v9-4701 | fails 1 of 2 |
| `0ucxrge6kKVd` | MXFP4S | TN | 128x64x768 | 16x16x1 | 2x4 | 0, 0 | 2 | 1 | 2 | 2 | 0.592 | v9-4738, v9-4739 | not verified there |
| `0ucxs9x2FfIw` | TF32X1 | NT | 192x384x24 | 32x32x1 | 3x3 | 0, 0 | 2 | 0 | 4 | 2 | 7.38e+03 | v9-1813, v9-2375 | fails 2 of 2 |
| `0ucxs8QPqlGB` | TF32X1 | TN | 16x16x144 | 16x16x1 | 1x1 | 0, 0 | 2 | 0 | 2 | 2 | 0.167 | v9-1621, v9-1623 | fails 2 of 2 |
| `0ucxsAn85Xyp` | TF32X1 | TT | 1024x48x16 | 16x16x1 | 16x3 | 0, 0 | 2 | 0 | 2 | 2 | 1.35 | v9-2194, v9-2195 | fails 2 of 2 |
| `0ucxsAn8gVlR` | TF32X1 | TT | 16x576x16 | 16x16x1 | 1x18 | 0, 0 | 2 | 0 | 3 | 2 | 7.33e+04 | v9-1873, v9-2150 | fails 1 of 1 |
| `0ucxsCUzhynb` | BF16 | NT | 64x32x72 | 16x16x1 | 2x1 | 0, 0 | 2 | 1 | 1 | 1 | 3.37 | v9-3218 | not verified there |
| `0ucxsCV07mul` | BF16 | NT | 32x128x8 | 32x32x1 | 1x1 | 0, 0 | 2 | 0 | 1 | 1 | 1.09 | v9-3219 | fails 1 of 1 |
| `0ucxsCV0AabJ` | BF16 | NT | 832x32x16 | 16x16x1 | 13x2 | 0, 0 | 2 | 0 | 1 | 1 | 21.1 | v9-3378 | not verified there |
| `0ucxsCV0AbOs` | BF16 | NT | 832x16x16 | 16x16x1 | 13x1 | 0, 0 | 2 | 0 | 1 | 1 | 1.74e+05 | v9-3979 | fails 1 of 1 |
| `0ucxsCV0EKOp` | BF16 | NT | 16x32x128 | 16x16x1 | 1x1 | 0, 0 | 2 | 1 | 2 | 1 | 0.325 | v9-3212 | fails 1 of 2 |
| `0ucxsCV0EWcT` | BF16 | NT | 1664x16x16 | 16x16x1 | 26x1 | 0, 0 | 2 | 0 | 1 | 1 | none | v9-3773 | not verified there |
| `0ucxsCV0PU8s` | BF16 | NT | 256x16x48 | 16x16x1 | 4x1 | 0, 0 | 2 | 1 | 1 | 1 | none | v9-3771 | fails 1 of 1 |
| `0ucxs8O1Lu2v` | BF16 | TN | 96x256x64 | 16x16x1 | 6x4 | 0, 0 | 2 | 1 | 1 | 1 | 175 | v9-3900 | not verified there |
| `0ucxs9R9yDUQ` | BF16 | TT | 512x32x48 | 32x32x1 | 4x1 | 0, 0 | 2 | 0 | 1 | 1 | 0.333 | v9-3792 | fails 1 of 1 |
| `0ucxs9RAJzq3` | BF16 | TT | 16x16x72 | 16x16x1 | 1x1 | 0, 0 | 2 | 0 | 1 | 1 | 2.03 | v9-3233 | fails 1 of 1 |
| `0ucxs9RAkgR8` | BF16 | TT | 1920x16x16 | 16x16x1 | 30x1 | 0, 0 | 2 | 0 | 1 | 1 | 1.04 | v9-3793 | fails 1 of 1 |
| `0ucxsA8sK0Hh` | FP16 | NN | 576x16x64 | 16x16x1 | 9x1 | 0, 0 | 2 | 1 | 1 | 1 | none | v9-2969 | fails 1 of 1 |
| `0ucxsA8sswQN` | FP16 | NN | 1216x16x16 | 16x16x1 | 19x1 | 0, 0 | 2 | 0 | 1 | 1 | 4.15e+03 | v9-2963 | not verified there |
| `0ucxsA8tE2l6` | FP16 | NN | 32x16x192 | 16x16x1 | 1x1 | 0, 0 | 2 | 0 | 1 | 1 | 5.93 | v9-2404 | not verified there |
| `0ucxs2deUkZ1` | FP16 | NT | 16x576x16 | 16x16x1 | 1x9 | 0, 0 | 2 | 0 | 1 | 1 | 6.27 | v9-2653 | fails 1 of 1 |
| `0ucxs2dfTFT8` | FP16 | NT | 1664x16x16 | 16x16x1 | 26x1 | 0, 0 | 2 | 0 | 1 | 1 | 4.52e+03 | v9-2973 | not verified there |
| `0ucxs2dft5pF` | FP16 | NT | 832x32x16 | 16x16x1 | 13x2 | 0, 0 | 2 | 0 | 1 | 1 | 20.5 | v9-2578 | not verified there |
| `0ucxs8kaIgxH` | FP16 | TN | 160x128x128 | 16x16x1 | 5x4 | 0, 0 | 2 | 1 | 1 | 1 | 1 | v9-2465 | fails 1 of 1 |
| `0ucxs8kaaAjZ` | FP16 | TN | 16x16x48 | 16x16x1 | 1x1 | 0, 0 | 2 | 1 | 1 | 1 | 0.119 | v9-2423 | fails 1 of 1 |
| `0ucxs8katNv2` | FP16 | TN | 16x128x128 | 16x16x1 | 1x2 | 0, 1 | 2 | 1 | 1 | 1 | 1 | v9-2746 | fails 1 of 1 |
| `0ucxs8kbTQPK` | FP16 | TN | 256x320x64 | 16x16x1 | 8x10 | 0, 0 | 2 | 1 | 1 | 1 | 1 | v9-2509 | fails 1 of 1 |
| `0ucxsC9TefvE` | FP16 | TT | 128x128x48 | 32x32x1 | 2x2 | 1, 1 | 6 | 1 | 1 | 1 | none | v9-2470 | fails 1 of 1 |
| `0ucxsC9UQQiY` | FP16 | TT | 64x32x192 | 16x16x1 | 2x1 | 1, 1 | 3 | 1 | 1 | 1 | 52.5 | v9-2755 | not verified there |
| `0ucxsC9UYaLu` | FP16 | TT | 32x16x128 | 16x16x1 | 1x1 | 0, 0 | 2 | 1 | 1 | 1 | 0.222 | v9-2432 | fails 1 of 1 |
| `0ucxs1j7Fevq` | FP32 | TT | 192x48x64 | 16x16x1 | 6x3 | 0, 0 | 2 | 1 | 3 | 1 | 0.0626 | v9-0753 | fails 1 of 2 |
| `0ucxrfZ28p6a` | MXFP4B | TN | 64x32x512 | 16x16x1 | 2x2 | 0, 0 | 1 | 1 | 1 | 1 | 0.627 | v9-4787 | not verified there |
| `0ucxrfZ2miIJ` | MXFP4B | TN | 128x512x256 | 16x16x1 | 8x8 | 0, 0 | 2 | 1 | 1 | 1 | 0.547 | v9-4880 | fails 1 of 1 |
| `0ucxrge6McSZ` | MXFP4S | TN | 160x128x512 | 16x16x1 | 10x2 | 0, 0 | 2 | 1 | 1 | 1 | 0.626 | v9-4662 | not verified there |
| `0ucxrge6dZyN` | MXFP4S | TN | 128x32x768 | 16x16x1 | 2x2 | 0, 0 | 2 | 1 | 1 | 1 | 0.532 | v9-4735 | fails 1 of 1 |
| `0ucxrge6gxy4` | MXFP4S | TN | 128x192x256 | 16x16x1 | 2x12 | 0, 0 | 2 | 1 | 3 | 1 | 0.575 | v9-4666 | fails 0 of 1 |
| `0ucxrge6q6hm` | MXFP4S | TN | 32x32x768 | 16x16x1 | 2x2 | 0, 0 | 1 | 1 | 1 | 1 | 0.721 | v9-4655 | not verified there |
| `0ucxpxWTsQJ2` | MXFP8 | TN | 384x192x128 | 16x16x1 | 6x12 | 0, 0 | 2 | 1 | 1 | 1 | 0.856 | v9-4572 | not verified there |
| `0ucxs4gVaFap` | TF32X1 | NN | 448x32x16 | 16x16x1 | 7x1 | 0, 0 | 2 | 0 | 1 | 1 | none | v9-1764 | not verified there |
| `0ucxs4gW3hSq` | TF32X1 | NN | 48x32x64 | 16x16x1 | 3x1 | 0, 0 | 2 | 1 | 1 | 1 | none | v9-1608 | fails 1 of 1 |
| `0ucxs9x0Xm3u` | TF32X1 | NT | 16x32x192 | 16x16x1 | 1x1 | 0, 0 | 2 | 0 | 1 | 1 | 0.844 | v9-1614 | not verified there |
| `0ucxs9x0u2r4` | TF32X1 | NT | 160x128x8 | 32x32x1 | 5x1 | 0, 0 | 2 | 0 | 1 | 1 | 1.15e+04 | v9-2331 | fails 1 of 1 |
| `0ucxs9x0xnju` | TF32X1 | NT | 16x64x144 | 16x16x1 | 1x2 | 0, 0 | 2 | 1 | 2 | 1 | 1.75 | v9-2139 | fails 1 of 1 |
| `0ucxs9x1J71s` | TF32X1 | NT | 16x16x48 | 16x16x1 | 1x1 | 0, 0 | 2 | 0 | 1 | 1 | 1.07 | v9-1613 | fails 1 of 1 |
| `0ucxs9x1up6X` | TF32X1 | NT | 48x96x96 | 16x16x1 | 3x3 | 0, 0 | 2 | 0 | 1 | 1 | 0.333 | v9-1936 | fails 1 of 1 |
| `0ucxs8QPXDS0` | TF32X1 | TN | 256x32x24 | 32x32x1 | 2x1 | 0, 0 | 2 | 0 | 1 | 1 | 2.71e+03 | v9-2388 | fails 1 of 1 |
| `0ucxsAn83wsJ` | TF32X1 | TT | 256x32x96 | 16x16x1 | 4x1 | 0, 0 | 2 | 0 | 2 | 1 | 0.333 | v9-2197 | fails 1 of 1 |
| `0ucxsAn8YNRS` | TF32X1 | TT | 32x16x48 | 16x16x1 | 1x1 | 0, 0 | 2 | 0 | 1 | 1 | 0.958 | v9-1633 | fails 1 of 1 |
| `0ucxs5xQQbXG` | TF32X3 | NT | 32x80x96 | 16x16x1 | 1x5 | 0, 0 | 2 | 0 | 2 | 1 | 12.7 | v9-1136 | fails 1 of 2 |
| `0ucxs63a1cMg` | TF32X3 | TN | 256x32x24 | 32x32x1 | 2x1 | 1, 1 | 2 | 0 | 1 | 1 | 5.27e+03 | v9-1588 | fails 1 of 1 |

69 of the 82 kernels fail on every row they were verified on. The others pass some rows and fail
others, so the failure depends on the size. By pair of data type and transpose the kernels are FP16
TN 11, BF16 NT 10, MXFP4S TN 8, FP16 TT 7, TF32X1 NT 7, BF16 NN 5, BF16 TT 5, TF32X1 TT 5, FP16 NN
4, FP16 NT 4, MXFP4B TN 4, BF16 TN 3, TF32X1 NN 2, TF32X1 TN 2, F8 NT 1, FP32 TT 1, MXFP8 TN 1,
TF32X3 NT 1, TF32X3 TN 1.

## The kernels that only miss the tolerance

These kernels are close to the reference and are not wrong results. They are listed for
completeness.

| SolutionUID | Data type and transpose | Macro tile and DepthU | Rows | Worst norm error | Norm error of develop on the same rows |
|---|---|---|---|---:|---|
| `0ucxs5ru9zZu` | FP32 NN | 32x96x128 | v9-0044, v9-0403 | 4.1e-05 | 4.63e-06, 4.83e-06 |
| `0ucxs5rsnpVF` | FP32 NN | 32x80x64 | v9-0326 | 0.000158 | 5.32e-06 |
| `0ucxs5ruLZr4` | FP32 NN | 32x64x192 | v9-0041 | 2.32e-05 | 7.46e-06 |
| `0ucxs5ruecKJ` | FP32 NN | 64x64x144 | v9-0083 | 1.36e-05 | 7.05e-06 |
| `0ucxs5ruxr72` | FP32 NN | 16x32x256 | epi-v9-0323-bias_f32 | 7.34e-05 | 4.53e-06 |
| `0ucxrze1DaTB` | FP32 NT | 16x128x32 | v9-0538 | 5.42e-05 | 7.18e-06 |
| `0ucxs1j68i8F` | FP32 TT | 16x96x128 | v9-0356 | 0.000111 | 5.28e-06 |
| `0ucxs1j6DZib` | FP32 TT | 16x32x256 | epi-v9-0353-bias_f32 | 5.98e-05 | 4.73e-06 |
| `0ucxs1j6ZNnn` | FP32 TT | 96x32x128 | v9-0358 | 0.000178 | 9.92e-06 |

## Faults seen once on node B

3 kernels faulted on one row each on node B and pass their other rows. The same node stalls and
faults on develop's kernels too, as the [evaluation page](case-study-gfx950-evaluation.md)
describes. These faults are not recorded as kernel issues.

## Kernels that do not assemble

244 of the 80,873 kernels of the frozen library do not assemble. They are in 67 of the 377 frozen
libraries. The assembler rejects the code that TensileLite's generator writes for them. The build of
the device library stops at the first kernel that the assembler rejects, so the gfx950 device
library of hipBLASLt does not build while these kernels are in the logic tree. They were therefore
removed from the published logic files, as the end of this section describes.

TensileLite's generator derived each of these kernels as legal. Its logic check (`tensilelite logic
--check-all`) keeps all 96,530 solutions of the tree and rejects 0. The logic check does not
assemble a kernel, and before the freeze the frozen files were checked by the logic check only, so
these kernels were not seen. The GPU evaluation built only the 27 libraries of the test set. None of
them holds such a kernel: all 6,434 kernels of the test set assemble.

### How they were found

The check built the whole gfx950 logic tree with the frozen files, with develop's TensileLite and the
assembler of ROCm 7.2.3. The tree has 493 logic files: the 377 frozen files and the 116 shipped
files that stay. The plain build stopped at the first rejected kernel. The build was then repeated
with a launcher in front of the assembler, through TensileLite's own environment variable
`Tensile_ASM_COMPILER_LAUNCHER`. The launcher runs each assembler command unchanged. When the
assembler rejects a kernel, the launcher records the errors and writes an object without code in
place of the kernel, so that the build goes on and every kernel is assembled once. TensileLite was
not changed. The library of that build lacks the rejected kernels. It was only measured and then
removed.

| What the check counted | Count |
|---|---:|
| Logic files in the tree | 493 |
| Solutions that the logic check keeps | 96,530 |
| Solutions that the logic check rejects | 0 |
| Kernels given to the assembler (two solutions with the same kernel are assembled once) | 96,509 |
| Kernels that the assembler rejects | 244 |
| Kernels of the frozen library | 80,873 |
| Frozen kernels that assemble | 80,629 |
| Frozen kernels that do not assemble | 244 |
| Frozen libraries with a kernel that does not assemble | 67 of 377 |
| Kernels of the test set that do not assemble | 0 of 6,434 |
| Kernels of the shipped files that do not assemble | 0 |

### The errors

| First error that the assembler reports for the kernel | Kernels | Libraries | First rejected instruction | Error lines in one kernel |
|---|---:|---:|---|---|
| `expected a 16-bit unsigned offset` | 194 | 56 | `ds_read_b128`, `ds_read_b64_tr_b4` | 8 to 256 |
| `expected absolute expression` | 36 | 3 | `v_perm_b32` | 192 to 960 |
| `invalid register class: vgpr tuples must be 64 bit aligned` | 12 | 6 | `buffer_store_dwordx2` | 2 to 16 |
| `literal operands are not supported` | 2 | 2 | `v_cmp_eq_u32` | 15 |

No kernel has two kinds of error. The last column counts the error lines that the assembler reports
for one kernel.

`expected a 16-bit unsigned offset`, 194 kernels. The most frequent first rejected instruction is
`ds_read_b128 v[84:87], v3 offset:65536`. It is a local read with a constant offset. The assembler
expects an unsigned offset of 16 bits, so at most 65,535, and the first rejected offset of these
kernels is 65,536 to 98,880. Every one of these kernels has a 4-bit input type (fp4). Every one
states more than 65,536 bytes of LDS, from 73,728 to 163,840. The size alone does not mark them:
35,475 kernels of the frozen library state more than 65,536 bytes. By data type combination the
kernels are fp4xf8->f32/f32 33, fp4xf8->bf16/f32 32, fp4xf8->f16/f32 27, f8xfp4->f32/f32 25,
f8xfp4->bf16/f32 24, f8xfp4->f16/f32 16, fp4->f16/f32 15, fp4->f8/f32 8, fp4->bf16/f32 7,
fp4->f32/f32 7. By transpose they are TN 157, NT 14, TT 12, NN 11.

`expected absolute expression`, 36 kernels. The most frequent first rejected instruction is
`v_perm_b32 v[vgprValuB_X0_I0+0], v[vgprValuB_X0_I0_D1+0], v[vgprValuB_X0_I0_D0+0],
s[sgprPackKForV0]`. The error is at the register name `sgprPackKForV0`, which the assembler cannot
evaluate. By data type combination the kernels are fp4xf8->f16/f32 15, fp4xf8->bf16/f32 13,
fp4xf8->f32/f32 8. By transpose they are TT 36. They state 30,208 to 152,576 bytes of LDS.

`invalid register class: vgpr tuples must be 64 bit aligned`, 12 kernels. The most frequent first
rejected instruction is `buffer_store_dwordx2 v[5:6], v7, s[sgprSrdD:sgprSrdD+3], 0 offen
offset:16`. The store names the register pair `v[5:6]`, and the assembler requires that such a pair
is 64 bit aligned. By data type combination the kernels are
bf16->bf16/f32+DataTypeA=f32+DataTypeB=f32 6, bf16->f16/f32+DataTypeA=f32+DataTypeB=f32 6. By
transpose they are NT 8, NN 2, TN 2. They state 56,064 to 131,072 bytes of LDS.

`literal operands are not supported`, 2 kernels. The most frequent first rejected instruction is
`v_cmp_eq_u32 vcc, v15, 0x41`. The instruction carries a constant, and the assembler takes no
literal operand there. By data type combination the kernels are b8->f8/f32 1, f8->b8/f32 1. By
transpose they are NT 2. They state 107,520 bytes of LDS.

The kernel that stopped the plain build has SolutionUID `0ucxrsKpXRr4`. It is a kernel of
fp4xf8->bf16/f32 TN with BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column. Its macro tile
is 32x512, its DepthU 256, its MatrixInstruction 16x16x1 and its wave tile 2x8, and it states
143,360 bytes of LDS. The assembler reports `expected a 16-bit unsigned offset` on `ds_read_b128
v[100:103], v8 offset:65536` and on 175 more lines.

### The libraries

One line per library with such a kernel, with the most kernels first. The last column names the
error by a short word: 16-bit offset, absolute expression, register pair and literal operand stand
for the four errors of the table above.

| Data type combination | Transpose | MX case | Kernels | Do not assemble | Error |
|---|---|---|---:|---:|---|
| fp4xf8->f16/f32 | TT | none | 207 | 15 | absolute expression |
| fp4xf8->bf16/f32 | TT | none | 199 | 13 | absolute expression |
| fp4xf8->f32/f32 | TN | none+none swizzled/swizzled | 306 | 11 | 16-bit offset |
| f8xfp4->bf16/f32 | TN | none+none swizzled/swizzled | 264 | 9 | 16-bit offset |
| fp4xf8->f32/f32 | TT | none | 191 | 8 | absolute expression |
| fp4xf8->bf16/f32 | TN | none+none swizzled/swizzled | 264 | 7 | 16-bit offset |
| fp4xf8->f16/f32 | TN | none+none swizzled/column | 304 | 7 | 16-bit offset |
| fp4xf8->f32/f32 | TN | none+none column/swizzled | 283 | 7 | 16-bit offset |
| f8xfp4->f16/f32 | TN | none+none swizzled/swizzled | 263 | 6 | 16-bit offset |
| fp4xf8->bf16/f32 | TN | none+none column/swizzled | 329 | 6 | 16-bit offset |
| fp4xf8->f16/f32 | TN | none+none swizzled/swizzled | 296 | 6 | 16-bit offset |
| f8xfp4->f32/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 103 | 5 | 16-bit offset |
| f8xfp4->f32/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 103 | 5 | 16-bit offset |
| fp4->f16/f32 | NT | none | 232 | 5 | 16-bit offset |
| fp4xf8->bf16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 115 | 5 | 16-bit offset |
| bf16->bf16/f32+DataTypeA=f32+DataTypeB=f32 | NT | none | 225 | 4 | register pair |
| bf16->f16/f32+DataTypeA=f32+DataTypeB=f32 | NT | none | 226 | 4 | register pair |
| f8xfp4->bf16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 103 | 4 | 16-bit offset |
| f8xfp4->f32/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 122 | 4 | 16-bit offset |
| f8xfp4->f32/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 104 | 4 | 16-bit offset |
| f8xfp4->f32/f32 | TN | none+none swizzled/swizzled | 268 | 4 | 16-bit offset |
| fp4->f16/f32 | TT | none+none swizzled/column | 245 | 4 | 16-bit offset |
| fp4->f8/f32 | NN | none | 302 | 4 | 16-bit offset |
| fp4xf8->bf16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 124 | 4 | 16-bit offset |
| fp4xf8->bf16/f32 | TN | none+none swizzled/column | 325 | 4 | 16-bit offset |
| fp4xf8->f16/f32 | TN | none+none column/swizzled | 287 | 4 | 16-bit offset |
| fp4xf8->f32/f32 | TN | none+none swizzled/column | 297 | 4 | 16-bit offset |
| f8xfp4->bf16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 109 | 3 | 16-bit offset |
| f8xfp4->bf16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 82 | 3 | 16-bit offset |
| f8xfp4->bf16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 82 | 3 | 16-bit offset |
| f8xfp4->f16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 65 | 3 | 16-bit offset |
| f8xfp4->f32/f32 | TN | none+none swizzled/column | 265 | 3 | 16-bit offset |
| fp4->bf16/f32 | NN | none | 133 | 3 | 16-bit offset |
| fp4->f16/f32 | TT | none | 281 | 3 | 16-bit offset |
| fp4->f8/f32 | TT | none+none swizzled/column | 254 | 3 | 16-bit offset |
| fp4xf8->bf16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 96 | 3 | 16-bit offset |
| fp4xf8->bf16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 99 | 3 | 16-bit offset |
| fp4xf8->f16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 104 | 3 | 16-bit offset |
| fp4xf8->f16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 95 | 3 | 16-bit offset |
| fp4xf8->f32/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 125 | 3 | 16-bit offset |
| fp4xf8->f32/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 85 | 3 | 16-bit offset |
| fp4xf8->f32/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 85 | 3 | 16-bit offset |
| f8xfp4->f16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 72 | 2 | 16-bit offset |
| f8xfp4->f16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 72 | 2 | 16-bit offset |
| f8xfp4->f16/f32 | TN | none+none swizzled/column | 265 | 2 | 16-bit offset |
| fp4->bf16/f32 | NT | none | 126 | 2 | 16-bit offset |
| fp4->bf16/f32 | NT | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 126 | 2 | 16-bit offset |
| fp4->f16/f32 | NN | none | 270 | 2 | 16-bit offset |
| fp4->f32/f32 | NN | none | 281 | 2 | 16-bit offset |
| fp4->f32/f32 | NT | none | 244 | 2 | 16-bit offset |
| fp4xf8->f16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled | 62 | 2 | 16-bit offset |
| fp4xf8->f16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled | 62 | 2 | 16-bit offset |
| fp4xf8->f32/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column | 114 | 2 | 16-bit offset |
| b8->f8/f32 | NT | none | 266 | 1 | literal operand |
| bf16->bf16/f32+DataTypeA=f32+DataTypeB=f32 | NN | none | 204 | 1 | register pair |
| bf16->bf16/f32+DataTypeA=f32+DataTypeB=f32 | TN | none | 242 | 1 | register pair |
| bf16->f16/f32+DataTypeA=f32+DataTypeB=f32 | NN | none | 212 | 1 | register pair |
| bf16->f16/f32+DataTypeA=f32+DataTypeB=f32 | TN | none | 231 | 1 | register pair |
| f8->b8/f32 | NT | none | 255 | 1 | literal operand |
| f8xfp4->bf16/f32 | TN | none+none column/swizzled | 264 | 1 | 16-bit offset |
| f8xfp4->bf16/f32 | TN | none+none swizzled/column | 264 | 1 | 16-bit offset |
| f8xfp4->f16/f32 | TN | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 73 | 1 | 16-bit offset |
| fp4->f16/f32 | NT | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 117 | 1 | 16-bit offset |
| fp4->f32/f32 | NT | BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column | 140 | 1 | 16-bit offset |
| fp4->f32/f32 | TT | none | 248 | 1 | 16-bit offset |
| fp4->f32/f32 | TT | none+none swizzled/column | 240 | 1 | 16-bit offset |
| fp4->f8/f32 | NT | none | 230 | 1 | 16-bit offset |

By MX case the 244 kernels are none 75, none+none swizzled/swizzled 43, none+none swizzled/column
29, BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/column 22,
BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/column 20,
BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT column/swizzled 19,
BLK32_UE8M0_32_8_EXT+BLK32_UE8M0_32_8_EXT swizzled/swizzled 18, none+none column/swizzled 18. By
DepthU the 244 kernels are 256 196, 128 24, 512 8, 192 5, 96 4, 32 2, 384 2, 64 2, 768 1. By
MatrixInstruction the 244 kernels are 16x16x1 240, 32x32x1 4. By macro tile the 244 kernels are
512x32 16, 32x512 15, 128x512 12, 512x128 10, 16x512 7, 512x64 7, 512x96 7, 224x352 6 and 90 more.

### The files

- [kernels-that-do-not-assemble.tsv](case-study-gfx950/data/kernels-that-do-not-assemble.tsv) has
  one line per kernel that does not assemble: the cell, the logic file, the solution index and the
  SolutionUID, the kernel name, the macro tile, DepthU, MatrixInstruction and wave tile,
  LdsNumBytes, the first error with its line and column in the generated source, the first rejected
  instruction and the number of error lines.
- [library-size-all.tsv](case-study-gfx950/data/library-size-all.tsv) has one line per frozen
  library: its kernels, the kernels that assemble, the kernels that do not, and the bytes of its
  code object on disk, which holds the kernels that assemble. Every library has a size, 531,183,516
  bytes in all.

### What was removed

The 244 kernels were removed from the published logic files. Only these solutions were taken out of
the 67 files, and the solutions that stay are unchanged and keep their order. The other 310
libraries are byte for byte as frozen. No library is left empty. The published set has 80,629
kernels, each with Stream-K mode 5, and TensileLite's logic check accepts every changed file.

The 67 changed libraries serve the same sizes of their validation sample as before. The runtime's
selection changes on 542 of their 89,039 validation sizes, where it now takes the next kernel of its
ranking. One changed library has reference problems, and their predicted kernels and latencies are
the same as before. No library of the test set changed.
[The page of these kernels](case-study-gfx950-kernels-that-do-not-assemble.md) lists each of the 244
with its SolutionUID, data types, transpose, key parameters and assembler error.

A plain build of the whole tree then confirmed that the gfx950 device library builds. It ran on CPUs
with develop's TensileLite. Its logic check kept all 96,286 solutions and rejected 0, it assembled
96,265 kernels without an error, and it wrote 421 library files with 607,483,949 bytes of code
objects, of which 531,183,516 bytes belong to the 377 zero-shot libraries.

## The three known gfx950 buffer-load bugs

Three defects of TensileLite on gfx950 were known before this run. None is fixed on the base of the
run, and the run does not fix them.

| Bug | What happens | How the run avoided it | How the evaluation flagged it |
|---|---|---|---|
| A fault close to the 32-bit offset limit | A buffer-load kernel faults when the byte extent of A or B of one matrix is within about 4 KiB below 2^32. It is not tied to one kernel, and the shipped library faults there too. | It cannot be avoided by the choice of a kernel. | Rows in the region are flagged in the problem list. The test set has 0 such rows. |
| Wrong results of one fp32 TN kernel | The kernel with MatrixInstruction 4x4x1, macro tile 4x64 and DepthU 16 returns wrong results at every K. It is reachable when M or N is below 4. | The search refuses this kernel as a candidate, and no kept fp32 TN library holds it. | The 40 rows of fp32 TN with M or N below 4 ran last, in their own jobs, and are reported apart. Neither side launched a kernel of that shape. |
| A 32-bit wrap of the load step with a split | The product of the split, DepthU, the element size and the stride wraps at 2^32. | Every kernel of the run has Stream-K mode 5, which takes no split, so the zero-shot library cannot reach the wrap. develop's kernels can. | The 118 rows whose leading stride could wrap ran last, in their own jobs, and are reported apart. |

The 158 flagged rows were measured. 149 of them have a ratio, and their geomean is 0.910 on MI350X.

## Related pages

- [The case study](case-study-gfx950.md) says what was built.
- [The GPU evaluation](case-study-gfx950-evaluation.md) describes the verification pass and its
  results.
- [The evaluation tables](case-study-gfx950-evaluation-tables.md) hold the per-axis results.
- [The search](case-study-gfx950-search.md) describes how the kernels were selected.
- [The kernels that do not assemble](case-study-gfx950-kernels-that-do-not-assemble.md) lists each
  kernel that was removed from the published logic files.
