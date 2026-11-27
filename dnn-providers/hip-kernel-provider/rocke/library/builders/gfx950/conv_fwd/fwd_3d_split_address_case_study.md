<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# 3-D (NDHWC) implicit-GEMM forward: split A/B addressing — gfx950 case study

Measured numbers are deliberately absent — see `platform/AGENTS.md` §Compliance.

Scope: the 3-D forward implicit-GEMM kernel (`ImplicitGemmConvSpec` with
`problem.is_3d`), every dtype; the TF32 3-D layers (volumetric segmentation
encoders/decoders: 3x3x3, stride 1 and 2, 32..320 channels) are where it was
found. The 3-D wgrad experiment it prompted is recorded under
[Not taken](#not-taken).

## Symptom

On the 3-D TF32 forward layers where the reference library led, the best rocke
kernels were VALU-bound, not MFMA- or LDS-bound: `rocprofv3` on the best cached
kernel of the largest-loss layer counted far more VALU than MFMA instructions
per K tile, and the K loop carried several times the quarter-rate
`v_mul_lo_u32` of the 2-D kernel at the same tile.

Two causes share that VALU budget. The larger one is generic to TF32 -- the
BF16x3 operand split between the LDS read and the MFMAs -- and is handled
outside this change (packed split, pre-split LDS tiles). The 3-D-specific one is
the address math.

## Root cause: the 3-D kernel never took the split address form

The 2-D forward kernel distributes the conv strides over the A offset
(`split_ab` in `conv_implicit_gemm.py`): a row part (the `m -> (n, ho, wo)`
magic divisions, the `(hi, wi)` origin, the base offset) that LLVM hoists out
of the K loop, and a k part of one stride step per filter axis with 24-bit
products. The 3-D kernel was excluded and stayed on the descriptor DAG, where
every stride multiplies a sum of an output-position and a filter-position term,
so nothing in the A offset is loop-invariant: the full product chain, plus the
`m` decode, re-ran per loaded vector per K tile.

## The change

`split_ab` now covers 3-D. The row part decodes `m -> (n, do, ho, wo)` and
forms `(di, hi, wi)` and the base once; the k part decodes `k -> (z, y, x, c)`
(one more magic step than 2-D) and adds `z * dD * stride_di`. A K tail past
the reduction appears as `z >= Z`, which gates A and B; B takes
`z * stride_z` through a 24-bit multiply like `y` and `x` (the host bound on
the reduction extent already includes `Z`). Python emitter and C++ mirror
(`conv_a_offset_split_3d` / `conv_b_offset_split_3d`); 2-D emission unchanged.
The K loop of the same kernel loses most of its `v_mul_lo_u32` and a third of
its SALU.

## The bounds checks

With the products gone, the per-load bounds checks were the next VALU item of
the 3-D K loop: `0 <= di < Di` and the same for `hi` and `wi`, two signed
compares each plus the mask combines, for every loaded vector. Each pair is now
one unsigned compare (`di <u Di`; the extents are non-negative), which drops
three compares per loaded vector and most of the scalar mask arithmetic. The
2-D split form takes the same unsigned compare for `hi` and `wi` (every dtype;
the representative IR goldens of the 2-D forward cases and the differential
golden of the 2-D forward parity configs moved with it).

## Kernel selection: the seeded 3-D list

The 3-D cache is the 2-D grid lifted to NDHWC; a sweep over a *seeded* list
(3-D copies of tile geometries that won in 2-D) missed geometries that win only
in 3-D -- notably `tile_k = 16` and one- or two-wave `128x32` / `64x32` tiles
for the 32-channel layers. Sweeping the whole 3-D forward grid at the widest
vector width per layer is affordable with `--fast-rank` and found faster kernels on most of the top-loss
layers with the old code; it is the recommended setting for 3-D forward.

Re-measure baselines in the same session: two sweeps of the same kernel list on
different days can differ by more than the change under test, because `--fast-rank` picks its finalists from a single
probe launch.

## Not taken

| Lever | Outcome |
| --- | --- |
| 3-D wgrad: decode `k_wg = k0 + col` as a mixed-radix add (scalar `k0` digits, hoisted column digits, one compare per carry) and form the dY / X offsets linearly, leaving no vector multiply in the K loop | Verified exact, but the hoisted per-row state raised VGPRs and spilled SGPRs on the wide (`tile_n = 256`) kernels that win the 64-channel layers, which ran slower; the small-tile kernels gained within noise. The 3-D wgrad layers are bound elsewhere once the TF32 split is packed. Kept on a side branch, not merged. |
| 3-D forward split-K | Not needed: after the change and full-grid selection no small-M 3-D forward layer was left behind the reference. |

## Replay

```bash
# from rocke/library, with PYTHONPATH=<rocke>/platform/python:<rocke>/library
# 1. build the 3-D forward grid into a private cache (no GPU)
python -m benchmarks.common.benchmark_implicit_gemm_conv --compile-all \
    --arch gfx950 --dtype tf32 --directions fwd --spatial-dims 3 \
    --cache-dir <cache> --jobs <n>
# 2. sweep the 3-D forward layers over the whole grid
python benchmarks/common/run_conv_shards.py --script implicit \
    --miopen-file <ndhwc fwd cases> --devices <ids> --log-dir <dir> -- \
    --run-from-cache <cache> --arch gfx950 --fast-rank --verify --timing staged
# 3. counters on one kernel
rocprofv3 --kernel-include-regex conv_igemm --pmc SQ_INSTS_VALU SQ_INSTS_MFMA \
    SQ_INSTS_SALU SQ_WAVES -- python -m benchmarks.common.benchmark_implicit_gemm_conv \
    --run-from-cache <cache> --arch gfx950 --miopen-file <one case> \
    --kernels-file <file with one label> --timing staged
```
