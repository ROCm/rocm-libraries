<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# 3-D (NDHWC) and 2-D implicit-GEMM forward / dgrad: W-axis halo K loop — gfx950 case study

Measured numbers are deliberately absent — see `platform/AGENTS.md` §Compliance.

Scope: the 3-D forward implicit-GEMM kernel on gfx950 (MFMA, wave64), fp32
and TF32 compute. Found on the volumetric segmentation layers (3x3x3, stride 1,
same padding, 32..64 output channels) that carry most of the 3-D forward time.
Companions: [`fwd_3d_split_address_case_study.md`](fwd_3d_split_address_case_study.md),
[`fwd_tf32_presplit_case_study.md`](fwd_tf32_presplit_case_study.md).

## Symptom

`rocprofv3` (`SQ_INSTS_VALU`, `SQ_INSTS_MFMA`, `SQ_VALU_MFMA_BUSY_CYCLES`,
`GRBM_GUI_ACTIVE`) on the best cached TF32 kernels of the largest layers: the
MFMA pipe was busy a small fraction of the time and the VALU pipe most of it,
with the K loop issuing an order of magnitude more VALU instructions than
MFMAs even after the split addressing and the pre-split tiles. The fp32
kernels of the same layers were close to MFMA-bound, with the remaining time
in the global-to-LDS phase.

## Root cause: the A tile is gathered and split once per tap

With 32 or 64 output channels the N tile is narrow, so every A element feeds
only a few MFMAs. Per K tile a thread loads its share of the A tile (bounds and
address arithmetic per loaded vector) and, for TF32, splits every element into
its BF16x3 halves. The implicit GEMM gathers the A tile of every filter tap on
its own, so an input element is loaded and split once per tap that reads it.

## The change

At stride 1 with an output the size of the input, the A rows of tap
`(z, y, x)` for output pixels `m` are the input pixels `m + S(z, y) + x - pW`
(linear NDHWC pixels, `S(z, y) = (z*dD - pD)*Hi*Wi + (y*dH - pH)*Wi`): one
contiguous run per `(z, y)`, shifted by one row per `x`. `_emit_whalo_loop`
(C++ `rocke_conv_emit_kloop_whalo`) runs `(z, y)` outer, channel chunk, then
`x` inner: per `(z, y)` and chunk it stages `tile_m + X - 1` rows of A once
(split once for TF32), and every `x` tap loads only its B tile and reads A
fragment row `i + x`. A fragment row whose tap pixel leaves the image (depth,
height or width edge, or a batch edge) reads a trailing zero row instead: one
select per fragment row and tap, from bounds computed once per row. The staged
run itself is only bounded by the tensor.

The loop is built next to the plain K loop (`fwd_whalo_applies`: 3-D, gfx950,
the register-staged mem / compv3 / compv4 loops, no split-K or group merge,
`tile_n <= 64`, and the taller A tile still fits the LDS, so validity never
depends on it). The choice is made at run time: the halo loop runs when the
problem allows it (stride 1 and `Do == Di` etc. in every axis, W dilation 1,
packed input, `cpg % tile_k == 0`, `1 < X <= 3`, `kpg <= tile_n`) and then
covers the whole reduction; otherwise it runs no iteration and the plain loop
covers everything. Cached names are unchanged.

The narrow-N and one-N-tile conditions keep the loop off the layers where B
dominates the K tile (wide output channels), where it was slower than the
plain loop with its register prefetch; `X > 1` keeps it off pointwise layers.

## Correctness

* `TestConvFwdWHalo` (`tests/test_conv_fwd_correctness.py`, GPU, gfx950):
  three tiles that carry the loop, fp32 and TF32, mem and compv4, on shapes
  with several channel chunks, an odd W, image and batch edges inside one M
  tile, depth and height dilation and a partial N tile; fp64 reference.
  `TestConvFwdFp32Tf32Correctness` keeps covering the 3-D shapes that take the
  plain loop at run time (stride 2, 1x1x1, grouped with `cpg < tile_k`).
* Byte identity: parity config 58 (TF32 3-D, pre-split tiles) takes the loop;
  configs 102 (fp32 K-packed) and 103 (with the register-prefetch plain loop)
  are new.
* Every timed kernel passed the sweep's `--verify`.

## The same loop in the 3-D dgrad kernel

At stride 1 the tilde decomposition has one sub-GEMM whose M index is the
linear dX pixel, and tap `(z, y, x)` reads dY pixel `m + S(z, y) + pW - x`,
`S(z, y) = (pD - z*dD)*Ho*Wo + (pH - y*dH)*Wo`: the same run per `(z, y)`,
shifted the other way. `_emit_whalo_loop` in `conv_implicit_gemm_dgrad.py`
(C++ in `conv_implicit_gemm_dgrad.cpp`) stages it per `(z, y)` and
output-channel chunk, loads each tap's K-outer (or M-outer) W tile, and reads
A fragment row `i + X - 1 - x`. Static gate `dgrad_whalo_applies` (3-D,
gfx950, the register-staged plain and `uniform_k_decode` loops, `tile_n <=
64`, the taller A tile fits even without aliasing the C tile); run-time gate
as the forward one with `kpg % tile_k == 0` and `cpg <= tile_n`. It runs
before the existing K loops, which then start at the end of the reduction.
The TF32 dgrad layers gain most (the dY split is the larger part of their
VALU); the fp32 ones, close to MFMA-bound, a little. `TestConvDgrad3dWHalo`
covers the plain, fp32-storage K-outer and pre-split TF32 tiles; parity
configs 71-75 carry the loop, 91 and 92 add the K-outer forms, and the
differential golden of 71-75 is re-blessed.

## 2-D: the same loops, fp32 storage

The 2-D problem is the 3-D one with `z = 0`: the outer loop runs over the `Y`
tap rows alone, the run of tap row `y` starts at `m0 + (y*dH - pH)*Wi - pW`
(forward) or `m0 + (pH - y*dH)*Wo + pW - (X - 1)` (dgrad), and the fragment
rows check height and width only. Both builders take it for 2-D problems
with fp32 storage (fp32 and TF32, the dtypes measured); 3-D keeps every
dtype. The 2-D split A address of the plain forward loop also takes the
unsigned bounds compare of the 3-D one (every dtype).

In the dgrad kernel the 2-D stride-1 binaries run the tap-outer K loop
(`tap_outer_k`); the halo loop is built in front of it as well and, when it
ran, the tap loop runs no tap. The `dy_halo` binaries (the whole `(Y-1)*Wo +
X - 1` halo, baked filter) keep their own loop.

**Wide N tiles.** The many-channel 2-D layers (256 input and output channels,
3x3, stride 1) are served by 128- and 256-wide N tiles, where the narrow-N
gate keeps the loop off. Building the loop on every N tile, without the
one-N-tile runtime condition, and timing the best kernel per layer against
the plain build (same session, same candidate list): the TF32 forward layers
were faster on every top layer -- the BF16x3 split of the A tile is a large
part of the K-loop VALU even next to a wide B tile, and the halo kernels won
without the register prefetch; the fp32 forward layers were slower (the plain
loop's register prefetch hides the extra A loads there); fp32 and TF32 dgrad
were mixed and within noise (the tap-outer loop is already close to its
bound on those layers). So 2-D TF32 forward takes the loop on any N tile and
any number of N tiles per group (`_fwd_whalo_any_n`), except in the kernels
that ask for the register-prefetch loop (`prefetch_global_regs`): those keep
their plain loop on the wide tiles, so the same geometry stays available
without the halo loop for the smaller images where the prefetch won.
Everything else keeps the narrow-N gate. A register prefetch of the next
tap's B tile inside the halo loop measured neutral on the wide TF32 tiles too.

Correctness: `TestConvFwdWHalo` adds 2-D shapes (batch edges, height
dilation, a 1x3 filter) and `test_whalo_tf32_wide_n` (128-wide N tiles over
several N tiles per group); `TestConvDgrad2dWHalo` covers the flat and
tap-outer loops, plain and K-outer fp32 and pre-split TF32 tiles, grouped.
The 2-D gfx950 fp32 / TF32 parity configs already carry the loops (forward
54, 55, 86-88, 93-96, 99-101; dgrad 77-79, 84-88, 90), so no new configs;
the differential golden of the blessed 2-D forward configs (unsigned compare)
and dgrad configs 77-79 (halo loop), and the representative IR golden of the
2-D forward cases and the TF32 stride-1 dgrad case, are re-blessed.

## Not taken / next

* A register prefetch of the next tap's B tile inside the halo loop (the
  register-prefetch loop's form, LDS-only barriers) measured neutral on the
  TF32 layers and slightly slower on the fp32 ones; not kept. A B double
  buffer (as the 2-D dgrad `dy_halo=2`) is untried.
* Extending the run along H (`tile_m + (Y-1)*Wi + X - 1` rows, the 2-D dgrad
  halo) trades LDS for fewer staged rows per tap; on the 160-wide layers the
  row count grows faster than the reuse.

## Replay

```bash
# from rocke/library, with PYTHONPATH=<rocke>/platform/python:<rocke>/library
python -m benchmarks.common.benchmark_implicit_gemm_conv --compile-all \
    --arch gfx950 --dtype tf32 --directions fwd --spatial-dims 3 \
    --cache-dir <cache> --jobs <n>
python benchmarks/common/run_conv_shards.py --script implicit \
    --miopen-file <ndhwc fwd cases> --devices <ids> --log-dir <dir> -- \
    --run-from-cache <cache> --arch gfx950 --fast-rank --verify --timing staged
python -m pytest tests/test_conv_fwd_correctness.py -k "WHalo or 3d"
cd ../platform && python tools/check_byte_identity.py --only conv_implicit_gemm
```
