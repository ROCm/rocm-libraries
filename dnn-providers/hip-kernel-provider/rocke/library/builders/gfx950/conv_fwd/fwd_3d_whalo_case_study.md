<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# 3-D (NDHWC) implicit-GEMM forward: W-axis halo K loop — gfx950 case study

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

## Not taken / next

* The halo loop has no register prefetch; each tap's B load and the staged
  run's load are exposed. A B double buffer with the next tap's load in flight
  (as the 2-D dgrad `dy_halo=2`) is the next step.
* Extending the run along H (`tile_m + (Y-1)*Wi + X - 1` rows, the 2-D dgrad
  halo) trades LDS for fewer staged rows per tap; on the 160-wide layers the
  row count grows faster than the reuse.
* The 3-D dgrad (tilde kernel) has the same structure at stride 1 and would
  take the same loop.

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
