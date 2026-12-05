<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# TF32 implicit-GEMM dgrad: the BF16x3 split, the pre-split tile and the fp32 K-outer B tile — gfx950 case study

Measured numbers are deliberately absent — see `platform/AGENTS.md` §Compliance.

Companion to [`dgrad_fp32_k_pack_case_study.md`](dgrad_fp32_k_pack_case_study.md)
(fp32 data on the native fp32 atoms) and
[`dgrad_lds_layout_case_study.md`](dgrad_lds_layout_case_study.md) (the 16-bit
K-outer B tile). TF32 here is fp32 storage with `mma_dtype="tf32"`; on gfx950
each TF32 atom is emulated by three BF16 MFMAs (BF16x3,
`platform/dsl_docs/architecture/xf32_bf16x3_emulation.md`). The forward
kernel's pre-split tile is in
[`../conv_fwd/fwd_tf32_presplit_case_study.md`](../conv_fwd/fwd_tf32_presplit_case_study.md);
this study reuses its helpers.

## Symptom

On the dense 3x3 and 1x1 dgrad layers of the conv corpus the TF32 kernels
trailed the reference library on small and mid-sized problems, and on about
half of the dgrad layers the same cache's fp32 kernel (native fp32 MFMAs,
strictly more accurate) was faster than its TF32 kernel. A cheaper atom that
loses to the dearer one points at work around the MFMAs, not at them.

## Root cause 1: the split, not the MFMAs and not LDS

`rocprofv3` on the best cached TF32 kernels: `SQ_INSTS_VALU` several times the
fp32 kernel of the same geometry while `SQ_VALU_MFMA_BUSY_CYCLES` was a fraction
of it. LDS bank conflicts were present (`SQ_LDS_BANK_CONFLICT /
SQ_LDS_IDX_ACTIVE` well above zero on every TF32 kernel) but sweeping the row
pad alone moved the small-tile kernels by little. An A/B that replaced the
split by a bare narrowing (numerically wrong, timing only) removed a large part
of the kernel time: the BF16x3 split was the bound.

The split ran once per fragment read, i.e. once per wave that reads an element,
inside the MFMA dependency chain, and it was badly selected: the ISA showed one
single-element `v_cvt_pk_bf16_f32` (second operand a constant), a 16-bit
`v_bitop3` and a `v_perm` repack per element for the saturating cap.

## Change 1: keep the split packed (all TF32 kernels)

`_split_f32_to_bf16` (`platform/python/rocke/core/lower_llvm.py`,
`platform/cpp/core/lower_llvm/mma.cpp`):

* `big` is narrowed one element pair at a time (`<2 x float>` to
  `<2 x bfloat>`, viewed as one `i32` lane), so every narrowing stays a packed
  `v_cvt_pk_bf16_f32`;
* the cap is two constant clamps on the bit pattern — unsigned against
  `0xff7f`, then signed against `0x7f7f` — which equal the old sign-carrying
  cap on all 2^16 patterns and select as `v_pk_min_u16` / `v_pk_min_i16`.

The split values and the term order are unchanged, so every TF32 result is
unchanged bit for bit; the VALU per element drops to roughly half. It applies
to every kernel that issues an emulated TF32 atom.

## Change 2: the pre-split tile (TF32 dgrad)

With the split cheap, it still runs once per reading wave. The pre-split tile
(`_dgrad_tf32_presplit`) splits every element once, on the way into LDS, with
the forward kernel's shared helpers (`_tf32_presplit_store` /
`_tf32_presplit_frag` / `_emit_tf32_presplit_mma`, C++
`rocke_conv_tf32_presplit_*`), and the MFMA phase issues the three physical
BF16 MFMAs on bf16 fragments:

* A (dY) stays M-outer as in the forward kernel: `big` at columns `[0, S)`,
  `small` at `[S, 2 S)` of each row (`S` the fp32 row stride, a multiple of 8
  so every 8-element bf16 fragment is one aligned `ds_read_b128`);
* B (W) runs along the GEMM free axis, so its M-outer tile scatters every
  element; the pre-split B tile is K-outer — `big` and `small` side by side in
  each K row, each half `tile_n + 8` wide — and both halves are read with the
  existing 16-bit transpose read (`ConvKOuterFragmentReader`), the same read the
  bf16 dgrad kernels use.

It is a pure function of the configuration (TF32, K-outer B tile, wave64,
register-staged K loops: plain, tap-outer and uniform-decode; not wavelet,
async or the dY halo), so cached names are unchanged. Results equal the
emulated kernel bit for bit (`test_tf32_presplit_matches_the_emulated_kernel_bit_for_bit`).

## Change 3: the fp32-storage K-outer B tile (TF32 without pre-split, fp32)

Before this, `lds_k_outer` was 16-bit only (its fetch is the transpose read).
With fp32 storage the K-outer fragment needs no transpose: it is read in place
down k at the lane's column, one single-element read per element (TF32: eight;
fp32 on the K-packed phase: `k_pack`), as the wgrad K-outer tile does. The
store becomes one wide write per vector instead of the M-outer scatter. A TF32
K-outer tile whose A row stride is not a multiple of 8 takes this path.

## Policy

* `DgradConvSpec.default_lds_k_outer`: K-outer for both TF32 atoms (the
  pre-split tile) and for the fp32 16x16x4 atom on B tiles at least 32 wide.
  The fp32 32x32x2 atom and 16-wide fp32 tiles stay M-outer: on the swept
  layers the in-place read was slower there (short rows for the wide store).
* `DgradConvSpec.default_lds_k_pad`: a row pad of 4 for TF32 under an M-outer
  B tile (odd channel runs), which puts the sixteen rows of a `ds_read_b128`
  phase in distinct bank groups; the K-outer (pre-split) kernel keeps the
  default pad, whose stride is a multiple of 8.

## Kept / reverted

| Lever | Outcome |
| --- | --- |
| Packed split (Change 1) | Kept: large on small warp tiles, smaller on wide ones |
| Pre-split tile (Change 2) | Kept: removes the split from the MFMA phase |
| TF32 in-place K-outer read, 32x32x16 | Kept as the fallback of the pre-split tile |
| TF32 in-place K-outer read, 16x16x32 | Slower than M-outer on most tiles (two K rows per read phase, 2-way); superseded by the pre-split tile |
| TF32 M-outer pad 4 | Kept for the M-outer (odd channel) kernels |
| fp32 K-outer, 16x16x4, `tile_n >= 32` | Kept |
| fp32 K-outer, 32x32x2 or `tile_n == 16` | Not built (slower) |
| Truncating split, one or two BF16 terms | Not taken: changes numerics (the TF32 policy keeps BF16x3 RNE) |

## Correctness

* `TestConvDgradF32StorageKOuter` (`tests/test_conv_dgrad_correctness.py`,
  gfx950): both TF32 atoms (pre-split and in place), both fp32 atoms, the
  tap-outer and tilde loops, a K that is not a tile multiple, split-K, dX
  poisoned, against the torch reference, and the pre-split kernel against the
  emulated one bit for bit. A mutation that shifts the in-place read by one row
  fails every case.
* `TestTf32KOuter` (`tests/test_conv_dgrad_tf32.py`), `TestF32StorageKOuter`
  (`tests/test_conv_dgrad_spec_policy.py`): the reads each path emits, the row
  pads and LDS charge, the policy and the AOT jobs.
* Lowering: `tests/core/test_xf32_bf16x3_lowering.{py,cpp}` pin the split lines
  in both engines and check the clamps on every bf16 pattern;
  `tests/core/test_xf32_comgr_compile.py` checks that every narrowing stays
  packed; the device harness `examples/gfx950/xf32/bf16x3_parity.py` passes.
* Byte identity: parity configs 65 and 81-90 of
  `tests/parity/conv_implicit_gemm_dgrad_emit.{py,c}`.

## Replay

From `library/` with `PYTHONPATH=$(pwd)/../platform/python:$(pwd)`:

```bash
CMD="./MIOpenDriver conv -n 2 -c 256 -H 50 -W 50 -k 256 -y 3 -x 3 -p 1 -q 1 \
    -u 1 -v 1 -l 1 -j 1 -g 1 -F 2 -in_layout=NHWC"
# The kernel the cache builds (pre-split), verified against fp64 torch.
python3 benchmarks/gfx950/conv_dgrad/run_one_dgrad.py --dtype tf32 --miopen-cmd "$CMD" \
    --tile-m 64 --tile-n 64 --tile-k 32 --warp-m 2 --warp-n 2 --warp-tile-mn 32 \
    --pipeline compv4 --epilogue cshuffle --verify
# The M-outer emulated kernel of the same geometry, and the in-place K-outer one.
python3 benchmarks/gfx950/conv_dgrad/run_one_dgrad.py <same> --kouter off
python3 benchmarks/gfx950/conv_dgrad/run_one_dgrad.py <same> --kouter on --lds-k-pad 4
# Counters.
rocprofv3 --pmc SQ_INSTS_VALU SQ_VALU_MFMA_BUSY_CYCLES SQ_LDS_BANK_CONFLICT \
    SQ_LDS_IDX_ACTIVE -d prof -o run -- python3 benchmarks/gfx950/conv_dgrad/run_one_dgrad.py <same> --iters 5
# The cached grid on a case file, verified.
python3 -m benchmarks.common.benchmark_implicit_gemm_conv --compile-all \
    --directions dgrad --dtype tf32 --spatial-dims 2,3 --cache-dir <cache> --jobs 0
python3 -m benchmarks.common.benchmark_implicit_gemm_conv --run-from-cache <cache> \
    --miopen-file <cases.txt> --fast-rank --verify
```

## Still open

* The pre-split tile is not built for the dY halo, wavelet or async K loops.
* The A-tile `ds_read_b128` phase of the pre-split tile is 2-way on every row
  stride that is a multiple of 8; a small-half offset decoupled from the row
  stride would lift that.
* TF32 wgrad takes the same pre-split K-outer tiles (see the wgrad K-outer case study).
* Selection: for TF32 problems where an fp32 kernel is faster, serving it is
  strictly more accurate (a dispatch policy, not built here).
