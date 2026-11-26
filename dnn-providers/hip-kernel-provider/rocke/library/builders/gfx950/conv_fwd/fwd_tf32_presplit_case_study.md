<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# TF32 implicit-GEMM forward: pre-split LDS tiles — gfx950 case study

Measured numbers are deliberately absent — see `platform/AGENTS.md` §Compliance.

Scope: TF32 compute (fp32 storage, `mma_dtype="tf32"`) of the forward
implicit-GEMM kernel on gfx950, where each TF32 MMA is emulated by three BF16
MFMAs ([`xf32_bf16x3_emulation.md`](../../../../platform/dsl_docs/architecture/xf32_bf16x3_emulation.md)).
Companion to the fp32 study [`fwd_fp32_k_pack_case_study.md`](fwd_fp32_k_pack_case_study.md).

## Symptom

On the forward layers where the reference library led, the best TF32 kernels
issued their MFMAs at a small fraction of the rate the BF16 atoms sustain. A
conflict-free LDS row pad for the `32x32x16` fragment read (the lever that
helped fp32) changed nothing.

## Root cause: the BF16x3 split is VALU work done once per fragment read

`rocprofv3` (`SQ_VALU_MFMA_BUSY_CYCLES`, `SQ_ACTIVE_INST_VALU`) and the ISA of
the cached binaries: inside the K loop the VALU instructions outnumbered the
MFMAs by more than an order of magnitude. The emulated MMA splits each fp32
operand into a bf16 `big` and `small` part in its lowering, i.e. on every
fragment read: an element of the A tile is split again by every wave of the
warp row that reads it, and the same for B. Two levers follow:

1. Make each split cheaper. The BF16x3 lowering now keeps the narrowing and the
   saturation on packed instructions (a separate platform change, bit-for-bit
   the same values).
2. Split each element once. That is this change.

A probe that replaced the split by a cheaper, non-equivalent one confirmed the
diagnosis before either change: the kernels sped up in proportion to the VALU
removed.

## The change: pre-split tiles

`_tf32_presplit_applies` (builder) / `rocke_conv_tf32_presplit_applies` (C++):
TF32 compute on a BF16x3-emulated atom, the register-staged loads (not async
DMA, not wavelet, no A override), an unswizzled layout whose fp32 row stride
`S` is a multiple of 8. Then:

- The A and B tiles are bf16 tiles of at most the fp32 tiles' bytes, `big`
  and `small` side by side in each row (`_tf32_presplit_layout`). The 16-wide
  atoms keep the fp32 row (`small` at column `S`). The 32-wide atoms read 32
  rows per `ds_read_b128` phase group, 2-way bank-conflicted on the fp32 row
  of `tile_k + 8`, so they take the longest row of 4 (mod 8) dwords that
  holds both halves; the conflict counter of the fragment reads drops and the
  remaining conflicts are the 8-byte split stores.
- The load phase issues every global read of the tile first
  (`CoalescedTileLoader.load_global`), then splits each element once and
  stores both halves (`_tf32_presplit_store`). The split computes the
  lowering's values: round to nearest even, then the saturation as two clamps
  on the widened word (unsigned at `0xff7f0000`, signed at `0x7f7f0000`), equal
  to the lowering's sign-carrying cap on every bf16 pattern.
- The MFMA phase reads the two 8-element bf16 fragments (one `ds_read_b128`
  each, the same bytes as the two fp32 reads it replaces) and issues the three
  physical BF16 MFMAs in the lowering's order (`small*big`, `big*small`,
  `big*big`), so the result is bit-for-bit the emulated kernel's.

A pure function of the configuration: cached names are unchanged. Per K tile a
thread now splits `(tile_m + tile_n) * tile_k / threads` elements instead of
`(warp tile m + warp tile n) * tile_k / 64`, half as many on the common 2x2
warp grids.

### The split itself on packed instructions

On the 3-D layers with 32 output channels (`tile_n = 32`) every A element feeds
few MFMAs, so even split once per element the split stayed the largest VALU
item of the K loop: the per-element form (`_tf32_presplit_elem`) compiled to a
one-lane `v_cvt_pk_bf16_f32` per element, the two caps as 32-bit `v_min` on
the widened word, and a `v_perm_b32` to pack the rounded halves again.
`_tf32_presplit_vec` (C++ `conv_tf32_presplit_vec`) splits a vector chunk in
the packed form of the BF16x3 lowering: one convert per lane pair (kept as its
own 32-bit word so the backend does not scalarise it), the two caps as packed
16-bit clamps on the bf16 lanes (`v_pk_min_u16` / `v_pk_min_i16`; the same caps
shifted down 16 bits), and `small` from the capped `big` widened back. The
values are unchanged lane for lane; the split costs about a third fewer VALU
instructions per element. It serves every pre-split loader (forward, dgrad,
wgrad); a scalar chunk keeps the per-element form.

## Correctness

* `TestConvFwdTf32Presplit` (`tests/test_conv_fwd_tf32.py`, CPU): the clamps
  against the lowering's cap on all 2^16 bf16 patterns; which configurations
  take the pre-split tiles. `TestConvFwdTf32Build` checks the pre-split kernels
  issue only physical BF16 MFMAs, three per logical MMA, from bf16 LDS reads.
* `TestConvFwdTf32PresplitBitExact` (GPU, gfx950): a pre-split kernel and the
  same kernel on the emulated path (row pad 4) agree bit for bit, on inputs
  that include values whose bf16 rounding overflows.
* `TestConvFwdFp32Tf32Correctness` (GPU) runs every pipeline, 2-D and 3-D,
  against an fp64 reference of the TF32-rounded inputs.
* Byte identity: the gfx950 TF32 parity configs (54, 55, 58, 62, 82) take the
  pre-split path; configs 92-94 add unroll_k, 1-wide loads and a row stride
  that keeps the emulated path. The conv representative IR golden's gfx950
  TF32 case is re-blessed (again for the packed split).
* Every timed kernel passed the sweep's `--verify`.

## Memory-bound pointwise layers: input refetch and output stores

On large pointwise layers (fp32 output several times the input) the best
kernels were memory-bound, behind the reference library. `rocprofv3`
`FETCH_SIZE` / `WRITE_SIZE` against the reference kernel on the same layer:

- The write volume matched (the output once, 16-byte `buffer_store_dwordx4`
  from the cshuffle epilogue).
- The fetch volume was several times the input: the N tiles of one M tile are
  dispatched round-robin to different XCDs, so each re-reads the input tile
  through its own L2. The existing `chiplet_swizzle` grid remap brings the
  fetch volume down to the input size, but measured no faster once the stores
  were fixed, so it stays out of the grid.
- Marking the fp32 output stores non-temporal (`CACHE_STREAM`) was the lever:
  `nontemporal_store` (spec knob, name tag `nts`, both engines; the platform
  `buffer_store_vN_f32` gained a `cachepolicy`) made those layers
  substantially faster. It slowed compute-bound 3x3 layers, so the AOT grid
  builds it as a variant next to the 16-byte cshuffle fp32-storage kernels
  (with and without the register-prefetch loop) and the sweep picks.

## Not taken

- A row pad of 4 (conflict-free `32x32x16` fragment reads): no gain.
- Async DMA kernels keep the emulated path: the tile lands in LDS without a
  register stop to split it in.

## Replay

From `library/` with `PYTHONPATH=$(pwd)/../platform/python:$(pwd)`:

```bash
python3 -m benchmarks.common.benchmark_implicit_gemm_conv --compile-all \
    --directions fwd --dtype tf32 --cache-dir <cache> --jobs 0
python3 -m benchmarks.common.benchmark_implicit_gemm_conv --run-from-cache <cache> \
    --arch gfx950 --dtype tf32 --miopen-file <cases.txt> --fast-rank --verify --timing staged
rocprofv3 --pmc SQ_VALU_MFMA_BUSY_CYCLES SQ_ACTIVE_INST_VALU SQ_WAVE_CYCLES -d prof -o run -- \
    python3 -m benchmarks.common.benchmark_implicit_gemm_conv --run-from-cache <cache> \
    --arch gfx950 --dtype tf32 --miopen-file one_case.txt --kernels-file one_kernel.txt
python3 -m pytest tests/test_conv_fwd_tf32.py
cd ../platform && python3 tools/check_byte_identity.py --only conv_implicit_gemm
```
