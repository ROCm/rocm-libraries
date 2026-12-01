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

## Large layers: the split overlapped with the MFMAs

On the large 3x3 layers (256 channels, large spatial extent) the best
pre-split kernels still left the MFMA pipe idle about half the time.
`rocprofv3` on the register-prefetch kernel: the MFMA busy and the active VALU
cycles summed to about the kernel's cycles, i.e. they did not overlap. The
loop stored (split) the carried tile, crossed a barrier, ran the MFMAs and
crossed another: within a wave the split VALU and the MFMAs were always
separated by a barrier, so only the two workgroups of a CU could overlap
them, and mostly did not.

`prefetch_global_regs` together with `unroll_k` builds an overlapped loop on
two LDS buffers. The phase of tile t issues tile t+2's global reads into VGPRs,
then runs tile t's MFMAs out of one buffer while it splits and stores the
tile t+1 it carries into the other; the stores are emitted between the MFMA
K steps (the MFMA phase's between-steps hook), so the backend interleaves the
split with the MFMAs. One LDS-only barrier per phase publishes the stored
buffer and orders the phase's fragment reads ahead of the stores that reuse
its buffer two tiles later. The body is unrolled twice to bind each phase to a
build-time buffer; reads past the last tile address `k >= K_gemm` and read
zero, so an odd tile count needs no guard. Not under split-K (a slice's
trailing reads would not read zero). Both engines; parity configs 98 (fp32,
plain stores), 104 (TF32 pre-split) and 105 (split-K, rejected).

Two buffers of a 32-deep pre-split tile fit next to the cshuffle tile only
on the 128 x 256 / 256 x 128 tiles, which are also the ones that gain: the
AOT grid builds the variant there, for TF32 (`_fwd_pgr_unroll`), and the
sweep's fast rank picks it on the large layers. fp32 (no split) and the 3-D
layers (served by the W-axis halo loop) do not gain.

Probes on the overlapped kernel (timing only, not correct outputs), to place
what is left:

- No global reads at all (values synthesised in VGPRs): the largest gain by
  far. Replacing them by LDS reads of the same bytes keeps a part of it.
- Confining A to a small, L2-resident footprint, a remapped (chiplet) tile
  order, issuing the reads two tiles ahead, pinning them at the phase start:
  no gain. The cost is the read path in the CU, not latency or L2 misses.
- No split VALU: a smaller gain than no global reads.
- Uniform (scalar) k decode in the A/B addresses: within noise.

## Splitting once in global memory: the filter image

The pre-split store still splits an element once per load: a filter element
once per M tile, an input element once per filter tap and N tile. A kernel
built with `tf32_global_presplit_b` (`gpsb`) reads the filter's pre-split
image instead, written by the `conv_tf32_presplit` pre-pass: per chunk of the
loader's vector width, the bf16 `big` halves then the `small` halves, in the
fp32 chunk's own bytes. The loader's addressing, bounds and buffer sizes are
the fp32 ones; the store takes the loaded vector apart (two bitcasts) instead
of splitting it. The halves are the same values and the MFMA order is
unchanged, so the result is bit-for-bit the in-kernel split's.

- The pre-pass is one 16-byte load and one 16-byte store per thread, at the
  copy rate of the tensor. For the filter that is small and, in real use,
  cacheable across calls; the benchmark runs and times it on every launch and
  `--verify` checks the whole sequence.
- Pre-splitting the input as well (`gpsa`) removes the rest of the split, but
  its pre-pass moves the whole activation tensor once more: on the large
  layers it costs about what the kernel saves, so the AOT grid builds the
  filter-only twin (next to every 16-byte register-staged TF32 kernel and
  variant, split-K included). The spec and identity still take both.
- On the smallest layers the extra launch is visible; the ranking keeps the
  plain kernel there.
- The 256 x 256 tiles have no cshuffle form (the C tile does not fit the
  LDS), so their default-epilogue kernels had no twins at all. Their filter
  pre-split twins (plain loop, the register-prefetch loop and, on the
  `unroll_k` kernels, the overlapped loop, each with and without the uniform
  reduction decode, `_fwd_wide_default`) beat the
  128-wide cshuffle tiles on the largest 3x3 and pointwise layers, where the
  tile count fills the GPU evenly; elsewhere the ranking keeps the narrower
  tiles. Parity configs 122-124 cover the default epilogue with the
  register-prefetch loop, the uniform decode and the overlapped loop on a
  pre-split filter. The
  from-cache sweep keeps these default-epilogue kernels now (its widest-vector
  pruning used to drop every default-epilogue kernel wherever a cshuffle one
  stored wider); the packaged forward selection still drops them.

## The reference library's TF32 forward kernel

The reference library reaches its TF32 forward kernels only inside a tuning
process (its tuned configuration carries no compute type, so a later process
resolves the fp32 kernel). Run there on fresh tuning databases and checked
against an fp64 reference on its own inputs:

- It computes the same BF16x3 recipe: each fp32 operand fragment is split into
  a rounded bf16 `big` and a `small` remainder and three BF16 MFMAs
  (`small*big`, `big*small`, `big*big`) share one fp32 accumulator; the
  `32x32x16` / `16x16x32` BF16 atoms stand in for the XF32 instruction gfx950
  lacks. Its error matches a three-pass emulation of the same inputs and is
  far inside the TF32 verify bound. It is not faster by computing less.
- The split is done per fragment read (the emulated-lowering form), with
  256-thread workgroups and 16-deep K tiles.
- Against the pre-split kernels it is slower on the large 3x3 and 3-D layers
  and ahead only on large memory-bound pointwise layers, where its block-to-tile
  map keeps the N tiles of one M tile on one XCD (the input refetch of the
  section above). There the `chiplet_swizzle` twin of the best kernels removes
  the refetch but gains little and only on some kernels: see below.

Fewer passes: dropping either cross term leaves an error of the order of a
single bf16 pass (the dropped term is as large as the rounding of a bf16
operand), so only three passes meet the TF32 bound and two passes are not a
useful middle point. A one-pass mode would be plain BF16 accuracy.

## Not taken

- A row pad of 4 (conflict-free `32x32x16` fragment reads): no gain.
- Async DMA staging of the raw fp32 tile (`buffer_load ... lds`) read back
  per lane and split into the pre-split buffer: slower. LLVM waits for the
  outstanding LDS DMA (`vmcnt(0)`) before every LDS read it cannot prove
  disjoint from it, so the fragment reads of the current tile serialise
  behind the next tile's DMA; issuing the DMA after the phase's reads exposes
  its latency instead. It needs alias information on the LDS DMA and the
  fragment reads to be worth retrying.
- The overlapped loop on the dgrad tap-outer loop: it needs a 32-deep tile
  for its two buffers, and the single-buffer 64-deep kernel stayed faster.
- 16-deep and 256 x 256 overlapped tiles; explicit MFMA/VALU
  `sched_group_barrier` patterns: no gain.
- Async DMA kernels keep the emulated path: the tile lands in LDS without a
  register stop to split it in.
- The both-operand global pre-split twin in the AOT grid (see above).
- Splitting by truncation (`big` = the top half of the fp32 word, `small` the
  exact remainder rounded): drops the two saturation clamps per lane pair and
  costs one bit of the remainder; no gain on the large layers (slower on one),
  so the split stays the lowering's.
- Channel-chunk-outer, tap-inner K order (consecutive K tiles of a 3x3 layer
  read shifted copies of the same input rows): slower.
- LDS alias scopes (`lds_alias_scopes`) on the async-DMA kernels: no change;
  those kernels are held back by the emulated split, not by the DMA waits.
- `chiplet_swizzle` and the pointwise fast path (`is_pointwise`) as twins of
  the best pointwise kernels: small gains on some layers, losses on others;
  not built.
- On the large pointwise layers the K loop, not only the memory traffic, sets
  the time: probes with the output stores removed, and with the global reads
  replaced by synthesised values, both stay far above the MFMA and memory
  bounds. A short K (a few tiles per output tile) leaves the per-tile
  prologue, the barriers and one exposed load latency per tile unhidden; a
  kernel that streams several output tiles per workgroup (prefetching the next
  tile's operands under the current tile's MFMAs and stores) is the lever
  left there.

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
python3 -m pytest tests/test_conv_fwd_tf32.py tests/test_conv_tf32_presplit.py
python3 -m pytest tests/test_conv_fwd_correctness.py -k GlobalPresplit
cd ../platform && python3 tools/check_byte_identity.py --only conv_implicit_gemm
```
