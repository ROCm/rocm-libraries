<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# fp32 / TF32 implicit-GEMM wgrad: the K-outer LDS tile — gfx950 case study

Why the fp32 implicit-GEMM wgrad kernels from the AOT cache ran well below the
MFMA rate on long-reduction layers (pointwise and 3x3, `N*Ho*Wo` in the
hundreds of thousands), and what changed. Per
[`platform/AGENTS.md`](../../../../platform/AGENTS.md) §Compliance this document
records methodology, levers and qualitative outcomes only: no latency,
throughput or bandwidth figures appear here.

## Table of contents

- [What was investigated](#what-was-investigated)
- [The instrument](#the-instrument)
- [Finding 1: the fp32 M-outer tile scatters and bank-conflicts](#finding-1-the-fp32-m-outer-tile-scatters-and-bank-conflicts)
- [Finding 2: fp32 needs no transpose read](#finding-2-fp32-needs-no-transpose-read)
- [Finding 3: the register-prefetch loop helps once LDS is clean](#finding-3-the-register-prefetch-loop-helps-once-lds-is-clean)
- [Finding 4: TF32 takes the same tile](#finding-4-tf32-takes-the-same-tile)
- [Finding 5: short-reduction pointwise layers pay for the decode and the workspace](#finding-5-short-reduction-pointwise-layers-pay-for-the-decode-and-the-workspace)
- [Register prefetch for the small-batch split-K kernels](#register-prefetch-for-the-small-batch-split-k-kernels)
- [Not taken](#not-taken)
- [Correctness gate](#correctness-gate)
- [Replay](#replay)
- [Keep / revert / defer decisions](#keep--revert--defer-decisions)

## What was investigated

On gfx950 the fp32 wgrad layers that split a very long reduction (two-stage
split-K into the f32 workspace) were selected from the cached grid at their
best tile and split degree, and still issued their MFMAs at a fraction of the
rate the fp32 atoms sustain. Kernel traces showed the workspace clear and the
Stage 2 fold to be a negligible share of the launch: the main K loop was the
whole cost.

## The instrument

- `rocprofv3 --kernel-trace` over `--run-from-cache` with `--kernels-file`
  naming one cached kernel, to split the launch into its kernels.
- `rocprofv3 --pmc` on the same run: `SQ_LDS_BANK_CONFLICT` against
  `SQ_LDS_IDX_ACTIVE`, `SQ_INSTS_LDS_{LOAD,STORE}`, `SQ_INSTS_VALU`,
  `SQ_VALU_MFMA_BUSY_CYCLES`, `SQ_WAVES`, `FETCH_SIZE`.
- The ISA of the cached binary (`reproduce_kernel` + `llvm-objdump`).
- A reference vendor kernel for the same layers, profiled the same way.

## Finding 1: the fp32 M-outer tile scatters and bank-conflicts

`default_lds_k_outer` returned `False` for fp32, so every fp32 wgrad binary
stored its tiles M-outer, `(tile_mn, tile_k + 8)`. Both operands are
contiguous along the free axis (dY along K, X along C), so each global vector
is transposed on store: the ISA shows `ds_write2_b32` pairs, one dword per
`k` row, 24 dwords apart. That stride puts the lanes of one store on a handful
of banks, and the counters showed bank-conflict cycles as the large majority of
the LDS-active cycles in the K loop. The 16-bit pad derivation
(`default_lds_k_pad`) does not cover fp32 or gfx950, so nothing tuned it.

## Finding 2: fp32 needs no transpose read

The 16-bit K-outer tile exists to replace that scatter, but it relies on the
gfx950 transpose read. The fp32 MFMA atoms (16x16x4, 32x32x2) take **one
element per lane**: lane `l` reads `(m = l % MN, k = l // MN)`. On a K-outer
tile, `(tile_k, tile_mn + pad)`, that is a plain `ds_read_b32` at `(k, m)` --
no transpose, no new instruction -- while the store side becomes the wide
`ds_write_b128` of the global vector.

The row pad follows from the gfx950 `ds_read_b32` rule (32-lane phases,
conflicts modulo 32 dwords; see
[`lds-bank-conflict-expert/references/gfx950.md`](../../../../platform/dsl_docs/optimization/utilities/skills/lds-bank-conflict-expert/references/gfx950.md)):

- 32x32x2: a phase is 32 consecutive `m` of one `k` row -- conflict-free at
  any stride, so no pad.
- 16x16x4: a phase is two `k` rows of 16 `m` -- conflict-free when the row
  stride is 16 modulo 32. `_kouter_fp32_pad` takes the smallest such pad (a
  multiple of 4, so each row stays 16-byte aligned for the wide store).

With the K-outer tile the bank-conflict counter dropped to zero, LDS-active
cycles fell several-fold, and the same geometry ran substantially faster on
every long-reduction layer measured. The gain held across the tile ladder,
so the policy switches every fp32 wgrad atom on gfx950 rather than adding an
axis to the cache.

## Finding 3: the register-prefetch loop helps once LDS is clean

With the scatter gone, the K loop waits on its global loads. The
register-prefetch loop (`prefetch_global_regs`, built so far only for the
16-bit 8 / 8 cover) issues tile `k + 1`'s loads before tile `k`'s MFMAs. On
fp32 the MFMA phase per tile is long, so the loads have room to hide; the
cache now builds it next to every fp32 K-outer 4 / 4 two-stage and cshuffle
kernel, and the `compv3` / `compv4` hints place the loads earlier in the MFMA
stream than `mem`. It carried the fastest kernel on most of the pointwise
layers measured.

## Finding 4: TF32 takes the same tile

TF32 on gfx950 emulates each atom with three BF16 MFMAs and keeps fp32 tiles
in LDS, so it had the same M-outer scatter on store. Its fragment is eight
fp32 along `k` per lane (32x32x16, 16x16x32). On the K-outer tile that is
eight single-element `ds_read_b32` down `k` at the lane's free-axis column
instead of two `ds_read_b128` along a row -- more read instructions, but the
32-lane phases of the 32-wide atom stay conflict-free and the store side
becomes the wide write. Measured on the same layers, the K-outer TF32 kernel
was substantially faster than the M-outer one of the same geometry, so the
policy turns it on for the TF32 atoms as well (no row pad: the 16-wide
atom's two rows per phase sit eight rows apart, which no 16-byte-aligned
stride separates). The shared TF32 gate still refuses `lds_k_outer` for
dgrad, whose K-outer read is the 16-bit transpose.

**Superseded by the pre-split tile.** With the reads in place the kernel was
still VALU-bound: the BF16x3 lowering splits every fp32 fragment into its bf16
`big` / `small` parts on each read, once per reading wave and in front of the
MFMAs. `_wgrad_tf32_presplit` now stages both K-outer tiles pre-split with the
forward kernel's shared helpers (`_tf32_presplit_store`,
`_emit_tf32_presplit_mma`; C++ `rocke_conv_tf32_presplit_*`): each element is
split once on the LDS store, every K row holds `big` at columns `[0, S)` and
`small` at `[S, 2 S)` (`S` = tile width + 16: a row stride of 64 modulo 128
bytes puts the four K rows of one transpose-read phase of the 32-wide atom on
distinct banks, which the earlier pad of 8 left two-way conflicted; see
`_PRESPLIT_KOUTER_PAD`), both halves are read with the 16-bit transpose read
the bf16 kernels use, and the MFMA phase issues the three physical BF16 MFMAs in the
lowering's order -- results equal the emulated kernel bit for bit
(`test_presplit_matches_the_emulated_kernel_bit_for_bit`). It covers the plain,
carried-offset (`prefetch_addr`, with and without `register_prefetch`),
split-K, two-stage and stream-K loops; not the async direct load nor the
register-prefetch loop (fp32 only in the cache). Parity configs 87 and 115-119.
See also [`../conv_dgrad/dgrad_tf32_case_study.md`](../conv_dgrad/dgrad_tf32_case_study.md).

**The overlapped register-prefetch loop.** On the large 3x3 layers the
pre-split kernels still issued their MFMAs at a fraction of the atom rate:
`rocprofv3` showed no LDS bank conflicts left (after the row pad of 16) and
the ISA of the plain loop waits for each tile's global reads, splits and
stores the tile, and only then runs its MFMAs between two barriers -- the
read latency and the split VALU both sit outside the MFMA stream.
`prefetch_global_regs` together with `unroll_k` (previously rejected) now
builds the forward kernel's overlapped loop on two LDS buffers: the phase of
tile t issues tile t+2's reads into VGPRs, then runs tile t's MFMAs out of one
buffer while it splits and stores the tile t+1 it carries into the other, the
stores placed between the MFMA steps (`emit_mfma_phase(between_steps=...)`,
the C++ build context's `between_steps`); one LDS-only barrier per phase.
Unlike the forward loop it runs under split-K: as in the `unroll_k` loop, a
read past the slice end is sent to the zero-filled `wg_K`. The MFMA order is
the plain loop's, so the result is the same bits on the deterministic paths
(`test_lds_k_outer_overlapped_loop`). The AOT grid builds it next to every
gfx950 TF32 (4, 4) K-outer kernel (`_wgrad_tf32_overlap`); on the large 3x3
layers the 256 x 256 tile with it was the fastest kernel measured, while the
pointwise layers kept the single-buffer kernels. Parity configs 97 (fp16,
now built) and 128-131.

## Finding 5: short-reduction pointwise layers pay for the decode and the workspace

Once the LDS was clean, the remaining gap to the reference kernel was on 1x1
layers with a large output (`K x C` in the hundreds of thousands to millions)
and a reduction of only a few thousand (small batch or small spatial). Two
costs showed in the counters and the kernel trace:

- **The generic decode.** The grouped binary decodes every loaded dY / X row
  of a slice from the GEMM-K index with magic divisions. With the K loop
  otherwise only MFMAs and `ds_read`, that decode was most of the non-MFMA
  VALU of the loop (several `v_mul_lo/hi_u32` per row per tile); the
  reference kernel issued a fraction of rocke's VALU instructions for the same
  MFMA work. The ungrouped pointwise binary (`is_pointwise`) addresses both
  operands flat (`k * K + k_out`, `k * C + c`), which removes it. On these
  layers it is a clear win, unlike the long-reduction layers tried earlier,
  where the MFMA phase hid it.
- **The workspace.** The fastest cached kernels were two-stage: Stage 1
  accumulates into eight f32 replicas of dW, which must be cleared before and
  folded after. On a short reduction those two passes are a large share of
  the launch. The single-launch alternative -- fp32 atomic adds straight into
  a zeroed dW, the shape of the reference kernel's global split -- was cached
  with both epilogues, but the from-cache sweep dropped every default-epilogue
  kernel whose cshuffle twin stores wider. An fp32 atomic add is one dword
  whatever the epilogue, so the cshuffle store bought nothing there and the
  LDS round trip cost a little; the default-epilogue atomic kernels now stay
  in the candidate set, and they rank first on most of these layers.

The cache now builds the pointwise twin of each fp32-storage K-outer,
widest-vector (4 / 4), default-epilogue split-K kernel (atomic and two-stage),
for fp32 and TF32 math on gfx950. The split degree is unchanged: a sweep of
every cached kernel over 2..32 slices picked the planner's degree or one of
equal time on the layer tried.

## Register prefetch for the small-batch split-K kernels

The 1x1 layers with a small batch (N = 2, 40..200 spatial, 64..1024
channels) pick the default epilogue's atomic split-K kernels, mostly their
pointwise copies, at eight or so slices: each slice is a dozen K tiles, so
the time a K tile's loads take to arrive after the barrier is a large share of
the slice, and the carried-offset loop (`prefetch_addr`) only shortens the
address arithmetic in front of them. Counters against the tuned asm kernel on
such a layer showed the same memory traffic and MFMA count but about twice
the wait cycles per wave. The register-prefetch loop issues the next tile's
loads before the current tile's MFMAs, and on these layers it is ahead of the
carried-offset loop, pointwise copy and grouped kernel alike; on the larger
3x3 layers it is within the spread. The fp32 grid therefore builds it next to
every K-outer 4 / 4 default-epilogue atomic split-K kernel too
(`_wgrad_prefetch_global_regs_fp32_stage`), which adds under two percent to
the fp32 wgrad grid; the sweep ranks the two loops per layer.

TF32 already built its overlapped register-prefetch twin (`unroll_k` +
`prefetch_global_regs`) on every split-K stage, but only as a grouped
kernel: the pointwise copy was limited to the single-buffer loops. On the
same small-batch 1x1 layers the TF32 sweep picked either the grouped
overlapped kernel or the pointwise single-buffer one, i.e. one of the two
savings. The pointwise copy of the overlapped kernel
(`_wgrad_tf32_overlap_kernel`) takes both and ranks ahead of either; it adds
under two percent to the TF32 wgrad grid.

## Not taken

- **Pointwise (1x1) binaries off the split-K cover.** Non-split and cshuffle
  pointwise copies are not built: the 1x1 layers that lose pick split-K, and a
  grid-wide copy would roughly double the wgrad cache.
- **The register-prefetch loop for the atomic kernels** (cshuffle epilogue).
  Within the run-to-run spread of the plain loop on the layers tried. The
  default epilogue's atomic split-K kernels did take it later (see
  [Register prefetch for the small-batch split-K kernels](#register-prefetch-for-the-small-batch-split-k-kernels)).
- **Pinning the prefetched loads before the MFMA phase** (`sched_barrier`
  after the register-prefetch loads, which LLVM sinks to the end of the
  iteration). No measurable change: enough waves are resident to cover the
  exposed latency.
- **Fewer workspace replicas** (two instead of eight) for small outputs. It
  shortens the clear and the fold, but the atomic kernel without a workspace
  does better still, so the replica count stays fixed.
- **unroll_k on the K-outer tile.** Slower than the single-buffer loop on the
  layers tried.
- **The register-prefetch loop for TF32.** It did not separate from the
  plain loop on the layers tried; the cache builds it for fp32 math only.

## Correctness gate

Every timed kernel passed the sweep's `--verify` against the torch reference.
`TestConvWgradTf32.test_lds_k_outer` covers the TF32 K-outer tile on both
gfx950 atoms; `TestConvWgradFp32KOuter` (GPU) covers both fp32 atoms on the default and
cshuffle epilogues, split-K atomic, two-stage, the register-prefetch,
prefetch_addr and unroll_k loops, and a 144-wide tile (pad 0 next to pad 16);
`TestWgradKOuterFp32Pad` and `TestWgradDefaultLdsKOuter` pin the pad and the
policy on CPU; `test_aot_wgrad_fp32_kouter_and_register_prefetch` pins the
cached grid and its job count. Parity configs 87 and 109-115 hold both engines
byte-identical on the new path (and both reject an explicit `lds_k_pad`).
The pointwise twins and the candidate-set rule change no emitted code (the
pointwise path already had both engines); `test_aot_wgrad_fp32_pointwise_copies`,
`test_aot_wgrad_pointwise_job_rebuilds_from_its_identity` and
`test_widest_vector_pruning_keeps_the_fp32_atomic_default_epilogue` pin the
grid, its rebuild by name and the sweep rule.

## Replay

From `library/`:

```bash
export PYTHONPATH=.:../platform/python
python -m benchmarks.common.benchmark_implicit_gemm_conv --compile-all \
    --arch gfx950 --dtype fp32 --direction wgrad --cache-dir kernel_cache --jobs 64
python benchmarks/common/run_conv_shards.py --miopen-file wgrad_fp32_cases.txt \
    --script implicit -- --run-from-cache kernel_cache --arch gfx950 \
    --fast-rank --verify --timing staged
# Counters for one cached kernel:
rocprofv3 --pmc SQ_LDS_BANK_CONFLICT SQ_LDS_IDX_ACTIVE SQ_INSTS_LDS -- \
    python -m benchmarks.common.benchmark_implicit_gemm_conv --run-from-cache kernel_cache \
    --arch gfx950 --miopen-file one_case.txt --kernels-file one_kernel.txt
```

## Keep / revert / defer decisions

- **Keep:** the fp32-storage K-outer tile on gfx950 for fp32 and TF32 math
  (policy, both engines), its pads, and the fp32 register-prefetch kernels in
  the cache.
- **Keep:** the pointwise twins of the fp32-storage split-K kernels, and the
  default-epilogue fp32 atomic kernels in the from-cache candidate set.
- **Defer:** refitting the split-K planner on fp32 curves (it reuses the
  16-bit constants; the degree it picks was already the best measured on the
  layers above); a wider TF32 K-outer read; the remaining main-loop gap to the
  reference kernel on the largest pointwise layers.
