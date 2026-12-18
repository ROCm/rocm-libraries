# Convolution family notes

Policy for this file: `kb/policy/notes.md`. Process: `kb/playbooks/optimization-loop.md`. No customer shapes:
shape classes only.

## Scope and members

- Operation: forward convolution, 1-D/2-D/3-D, grouped and depthwise, NHWC, fp32/fp16/bf16 (the members); the
  techniques and journal also cover data- and weight-gradient work. Only filter geometry is baked; problem sizes
  are runtime arguments.
- Member kernels:
  - `kernels/conv/direct`: direct, one thread per output; correctness and fusion baseline.
  - conv_igemm (hip kernel provider): implicit GEMM forward and backward data on MFMA, WMMA or FMA atoms, a port of the hip
    kernel provider's HIP CONV_IGEMM_FWD / CONV_IGEMM_BWD unsplit core. hipDNN engines `jitkc:conv_igemm_fwd`,
    `jitkc:conv_igemm_bwd`.
  - `kernels/conv/grouped`: block-diagonal grouped convolution for small C/G.
  - `kernels/conv/zring`: 3-D forward with a depth ring in the accumulators (conv3d_fwd_zring) and its filter
    pre-pack (conv3d_wpack).
  - conv_depthwise_valu_fwd, conv_depthwise_valu_bwd (hip kernel provider): depthwise, the VALU cores (floor,
    microtile, fused, lds, rowtile; backward data also gather and phase), a port of the hip kernel provider's
    CONV_DEPTHWISE_VALU. hipDNN engines `jitkc:conv_depthwise_valu_fwd` / `_bwd`. Notes: the depthwise engines'
    NOTES.md in the hip kernel provider.
  - conv_naive_fwd (hip kernel provider): the naive direct convolution, the coverage floor (any layout, rank, groups, padding,
    stride, dilation and conv mode; nothing baked, 64-bit indices), a port of the hip kernel provider's HIP ConvNaiveFwd.
    hipDNN engine `jitkc:conv_naive_fwd` (JIT only).
  - conv_naive_bwd, conv_naive_wrw (hip kernel provider): its backward data (a gather, one thread per dx
    element) and backward weights (one 256-lane workgroup per dw element, fixed-order LDS tree), ports of
    ConvNaiveBwd and ConvNaiveWrw. hipDNN engines `jitkc:conv_naive_bwd`, `jitkc:conv_naive_wrw` (JIT only).
- Targets: gfx11 and gfx12 (WMMA), gfx942 and gfx950 (MFMA), per kernel descriptor.
- KB pages relied on: `kb/playbooks/conv.md` (algorithm catalogue, ground rules, gfx1151 evidence),
  `kb/playbooks/gemm-wmma.md`, `kb/gpu/gfx1151.md`, `kb/gpu/gfx942.md`, `kb/gpu/cdna-profiling.md`.

## Findings

- Winograd F(2,3) does 2.25x fewer multiplies than any GEMM formulation; on compute-bound 3x3 stride-1 shapes an
  implicit GEMM at equal efficiency cannot tie it, so that gap needs a Winograd kernel, not tuning. Scope:
  gfx1151, fp16/bf16, 3x3 stride 1, compute-bound class. VERIFIED(log: MIOpen's pick). Evidence:
  `kb/playbooks/conv.md` "Measuring against MIOpen"; A. Lavin, S. Gray, CVPR 2016, doi:10.1109/CVPR.2016.435.
- For small groups (C/G = K/G ≤ 16), packing 16/(C/G) groups per matrix atom against a block-diagonal filter
  beats a per-group implicit GEMM, which fills a fraction of each atom. Scope: gfx1151 WMMA. VERIFIED(timing).
  Evidence: `kb/playbooks/conv.md` "Small groups".
- Implicit GEMM carries ~15-20 VGPRs of coordinate math; do not push register budgets below that floor.
  Scope: CDNA and gfx11. SOURCED(internal runbook, via `kb/playbooks/conv.md`).
- On MI300A (gfx942), matrix-heavy bf16 implicit-GEMM convolution runs at the 550 W socket limit with the gfx
  clock at ~1.35 GHz, while a register-only bf16 MFMA loop under the same cap holds ~1.71 GHz (~784 TFLOP/s).
  The kernel is power-capped: its ceiling is set by the energy it spends per MFMA on data movement, and issue
  tuning helps only through the energy it saves. Scope: gfx942 MI300A, bf16, matrix-heavy shape classes.
  VERIFIED(timing + power/clock sampling). Evidence: `kb/gpu/gfx942.md` "Power and clocks".
- With x-halo input staging, each input row is read once per (z, y) filter tap pair that touches it: T·R times
  for a T x R x S filter (9 for 3x3x3) before L2 hits. On a power-capped part every one of those L2 requests
  costs clock even when it hits. Scope: any target. UNVERIFIED as the dominant term (model reasoning, see the
  journal entry below).

- An accumulator depth ring (live output planes in registers, one input-plane chunk in LDS) keeps input reads at
  ~1.3 per element with a 256-position tile. With the filter pre-packed chunk-major it needs 0.35 L2 read requests
  per MFMA, against 1.18 for x-halo staging. Under the power cap that is worth ~1.10x on gfx942 (MI300A and MI325X)
  and ~1.18x on gfx950 (MI355X), where it also beats the fastest direct-convolution engine by ~5%. Scope: bf16, 3-D
  conv, large spatial extent, 3x3x3 filter. VERIFIED(timing + counters + power). Evidence: the 2026-11-21 and
  2026-11-22 z-ring journal entries.
- Running a stride-1 data gradient through the forward kernel (pre-packed flipped filter, padding f-1-pad) is correct
  but loses on gfx942 when output widths are not multiples of 16: 16-wide tiles add ~20% padded MFMA work, and a
  y-ring dgrad baseline already reads each input row ~3 times. On gfx950 the same path wins against an x-halo dgrad
  baseline. Scope: bf16, 3x3x3, outputs 2 mod 16. VERIFIED(timing + counters).
- On power-capped parts (MI300A, MI325X) about 60% of a cycle reduction becomes time, because the clock falls as MFMA
  density rises; removing an L2 read request saves ~1.4 nJ including the idle time it causes (MI300A). Scope: gfx942
  matrix-heavy conv. VERIFIED(timing + counters + power, two experiments).

## Techniques and algorithms

Generic profiles (arithmetic, input reads, workspace, applicability, references) are in `kb/playbooks/conv.md`
"Algorithm catalogue". This table adds the status in this tree.

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Direct | catalogue row "Direct" | tiny C·F or K, large dilation | `kernels/conv/direct` | shipped (baseline) | catalogue |
| Implicit GEMM | catalogue row "Implicit GEMM" | large C·F and K | `jitkc:conv_igemm_fwd`, `jitkc:conv_igemm_bwd` (hip kernel provider) | shipped | catalogue |
| Implicit GEMM, x-halo staging | input row reads per input row: T·R; LDS: one widened row segment per tap pair | 2-D and 3-D, any filter | not in this tree | baseline for comparison | `kb/playbooks/conv.md` "Implicit GEMM variants" |
| Implicit GEMM, y-ring | reads: T per input row; LDS: R rows x segment x channel chunk | consecutive output rows per block | not implemented | not started | as above |
| Implicit GEMM, z-ring | reads: approaching 1 per input row plus the strip's (R-1)-row halo; LDS or registers: T planes of the block's strip | 3-D, large spatial extent, 3x3x3 filter | `kernels/conv/zring` (conv3d_fwd_zring, conv3d_wpack) | experimental: fwd 1.09-1.10x (gfx942 MI300A, MI325X), 1.18-1.20x (gfx950); dgrad via conv3d_wpack flip 1: 0.85-0.89x gfx942, 1.14-1.21x gfx950 (journal 2026-11-22) | as above; Micikevicius, GPGPU-2 2009, doi:10.1145/1513895.1513905 |
| Split-K with deterministic fold | catalogue "Split-K and stream-K" | few output tiles, large C·F | not implemented | not started | catalogue; Osama et al., PPoPP 2023 |
| Tap-outer shifted 1x1 GEMMs | catalogue "Implicit GEMM variants" | large dilation | not implemented | not started | catalogue |
| Winograd | catalogue row "Winograd" | 3x3 stride 1, compute-bound | not implemented | not started | catalogue; Lavin and Gray, CVPR 2016 |
| FFT | catalogue row "FFT" | large filters | not implemented | not started | catalogue; Mathieu et al. 2014; Vasilache et al. 2015 |
| Channel-blocked depthwise | catalogue row "Channel-blocked depthwise" | C = G | `jitkc:conv_depthwise_valu_fwd` (rowtile; hip kernel provider) | shipped | catalogue |
| Block-diagonal grouped | catalogue row "Block-diagonal grouped" | C/G = K/G ≤ 16 | `kernels/conv/grouped` | shipped | `kb/playbooks/conv.md` "Small groups" |

## Decision journal

All convolution work is journaled here, whatever the algorithm: techniques found in one algorithm often carry
over to others, so the evidence stays together.

### 2026-11-21  Family notes established  [keep]
- Hypothesis: a per-family journal, findings list and technique catalogue lets later sessions start from what
  was learned instead of re-deriving it.
- Source: `kb/policy/notes.md`; `B/docs/optimization-process.md`.
- Bound: not a performance change.
- Scope: the convolution family.
- Before: knowledge split between `kb/playbooks/conv.md` and session reports.
- Change: this file; algorithm catalogue in `kb/playbooks/conv.md`.
- After: n/a.
- Decision: keep.
- Follow-ups: move kernel-specific evidence from `kb/playbooks/conv.md` (gfx1151 fused-conv case study, small
  groups) into this file when the kernel tree is reorganized; add a dgrad/wgrad catalogue.
- KB used: `kb/playbooks/conv.md`, `kb/gpu/gfx942.md`.

### 2026-11-21  z-ring input reuse for 3x3x3 implicit GEMM on power-capped gfx942  [keep, experimental]
- Hypothesis: replacing x-halo input staging with a z-ring (stream along z, keep the last T input planes of the
  block's strip on chip) cuts L2 read requests per MFMA by up to ~T·R / (1 + halo) for a 3x3x3 filter, which
  lowers energy per MFMA and lets the gfx clock rise from ~1.35 GHz toward the ~1.71 GHz the register-only loop
  holds at the same power cap.
- Source: model reasoning (read counts per input row: x-halo T·R, y-ring T, z-ring ≈ 1; under a power cap,
  on-chip traffic sets the clock); P. Micikevicius, "3D finite difference computation on GPUs using CUDA",
  GPGPU-2 2009, doi:10.1145/1513895.1513905 (streaming along z with a ring of planes); energy argument:
  `kb/gpu/cdna-profiling.md` (Horowitz, ISSCC 2014; Choi et al., IPDPS 2013).
- Bound: power-capped. Kernel clock ~1.35 GHz at the 550 W cap vs ~1.71 GHz for the register-only loop
  (`kb/gpu/gfx942.md` "Power and clocks"): up to ~1.27x from clock alone if data-movement energy fell to the
  loop's level.
- Scope: gfx942 MI300A, bf16, 3-D conv, large spatial extent, 3x3x3 filter.
- Before: gfx clock and socket power at steady state recorded for matrix-heavy implicit-GEMM conv kernels (the
  power-capped finding above). Still to collect, on the x-halo baseline itself: time vs the power-capped
  ceiling, L2 read requests, LDS instructions and VALU per MFMA, TCC hit rate, VGPR and LDS budget; and the LDS
  a z-ring needs for the strip widths that keep occupancy.
- Change: a new forward kernel, conv3d_fwd_zring (`kernels/conv/zring`). It uses an accumulator ring rather than an LDS input ring: a workgroup owns a 256-position
  x 64-channel output tile and walks along z, holding the T live output planes in registers. Each input-plane
  channel chunk is loaded once into LDS (chunk-major layout, conflict-free 128-bit reads) and accumulated into the
  live planes; a finished plane is stored and its slot restarts. Weight loads are prefetched across stages; work
  is split into balanced linear (tile, z) ranges; 8 waves (2x4). An LDS ring of input planes was rejected: with
  all channels resident it fits only ~32-position tiles in 64 KB, and a measurement in that regime was 2.6x slower
  (weights re-read per tiny tile, ~4 L2 reads per MFMA).
- After: against the x-halo baseline in the same session (staged replay, 3 x 20 interleaved, both pin orders), on
  two instances of the shape class: 1.058-1.067x faster. Per MFMA: L2 read requests -48% to -59% (1.18 to
  0.49-0.62), LDS instructions -33%, VALU -65% to -70%, SALU -55% to -63%, no bank conflicts. Both kernels run at
  the 550 W cap; gfx clock +1-2% at two waves per SIMD (+5% at one). Energy per MFMA -5.7% to -6.0% (about 64% of
  the register-only loop's rate, against about 60%). Making the input and weight streams cache-resident (a probe
  with deliberately wrong results) recovers only ~10% more. Correct (under 0.03% of outputs differ by 1 bf16 ulp
  from the baseline) and bit-deterministic across runs and processes; also checked on padding, tails, batch 2,
  several output-channel tiles and 1x1x1 to 5x5x5 filters.
- Decision: keep, experimental. The mechanism is confirmed, but under the power cap halving L2 requests per MFMA is
  worth about 6%: time is energy over the cap, and most of the remaining energy above the register-only loop is
  idle-issue cycles (matrix units busy ~77%), operand traffic and fixed SoC power, not L2 traffic.
- Follow-ups: resolved in the 2026-11-22 entry.
- KB used: `kb/playbooks/optimization-loop.md` (baseline first, ISA before GPU, probes, candidate records),
  `kb/gpu/cdna-profiling.md` (counter ratios, power-capped framing), `kb/gpu/gfx942.md`, `kb/gpu/matrix-instructions.md`.
  Gaps: vector loads complete in order, so a wait for a prefetched weight also waits for older plane loads (this
  decides where prefetches can sit); which lanes share a bank cycle for 128-bit LDS reads; the 128-byte L1 line and
  its effect on request counts; per-wave duplicated loads are not absorbed by L1 (4 waves loading the same weights
  cost 4x the L2 requests); no measured energy per L2 request or LDS instruction under the cap; no conv table of
  data movement and LDS capacity per input-reuse scheme.

### 2026-11-22  z-ring round 2: LLVM 23 spills, packed weights, dgrad, gfx950, gfx942 products  [keep, experimental]
- Hypothesis: (1) the LLVM 23-only spill is structural, not marginal register pressure; (2) half-used 128-byte weight
  lines (32-channel slices of a K, taps, C filter) double the weight stream's L2 requests; (3) dgrad runs on the
  forward kernel with a pre-packed flipped filter; (4) the kernel ports to gfx950 with the K-packed atom; (5) one
  code object serves every gfx942 product if the work split takes the launch's workgroup count.
- Source: compiler evidence (ISA, MIR after instruction selection, cross-back-end compiles); the round-1 follow-ups;
  regime probes (`kb/playbooks/optimization-loop.md` §3); `kb/gpu/gfx950.md` (atoms, LDS); the standard dgrad identity
  (Chetlur et al., arXiv:1410.0759).
- Bound: power-capped on MI300A (550 W), MI325X (1000 W) and MI355X (1400 W).
- Scope: gfx942 (MI300A, MI325X), gfx950 (MI355X); bf16 3-D conv, large spatial extent, 3x3x3 filter.
- Before: LLVM 23 spilled 212 VGPRs; forward 1.06x vs the x-halo baseline (MI300A); L2 reads 0.62 per MFMA.
- Change: three step loops instead of a structurized steady/edge if/else; MFMA results pinned by an empty
  side-effecting asm; unsigned tile division via opaque counts; conv3d_wpack (chunk-major
  C/32, taps, K, 32 filter; flip 1 for dgrad); a `groups` workgroup-count parameter with in-kernel balanced ranges;
  atom, LDS sub-plane period and weight prefetch depth from std.target.
- After: no spills on either LLVM or target. Per MFMA (MI300A): L2 reads 0.35, LDS 0.18, VALU 0.18, MFMA busy ~81%;
  energy per MFMA -9% vs the x-halo baseline. Forward 1.09-1.10x vs the x-halo baseline (MI300A, MI325X), 1.18-1.20x on
  MI355X and ~1.05x vs the fastest direct engine there. Packed weights alone: L2 requests -44%, time -2.8%. On gfx950,
  128-bit reads of this layout conflict unless the chunk sub-plane stride is a multiple of 256 bytes. dgrad 0.85-0.89x
  on gfx942 (16-wide tiles on outputs 2 mod 16: +23% MFMAs), 1.14-1.21x on gfx950. Probes: both streams cache-resident
  recover 12%; the stage barrier is not a cost; ~60% of a cycle cut becomes time.
- Decision: keep, experimental. Packed weights and the target-derived atom, period and depth are defaults; dgrad
  parked on gfx942 for ragged outputs.
- Follow-ups: ragged output widths (tiles whose M blocks follow the row, or 4x4 / 2x8 blocks once the 128-bit lane
  grouping is measured; an attempt conflicted 11% on gfx942); cache the packed filter for constant weights; MI300X; an
  std.sched helper that pins MFMAs (fences order memory operations only).
- KB used: `kb/playbooks/optimization-loop.md`, `kb/gpu/gfx942.md`, `kb/gpu/gfx950.md`, `kb/gpu/cdna-profiling.md`,
  std.target. Gaps: scheduling barriers do not order pure instructions in instruction selection; a structurized
  uniform if/else doubles live accumulators; LLVM 23 vs 24 tied/untied MFMA forms; the gfx950 conflict rule for
  multi-chunk 128-bit reads; MI325X power facts; the fraction of cycle savings that becomes time at the cap; a
  half-used 128-byte line is fetched twice when its other half is reused beyond the L1.

### 2026-12-02  Naive direct convolution forward ported (coverage floor)  [keep]
- Hypothesis: jitkc can host the hip kernel provider's naive convolution unchanged in behaviour: every shape, layout,
  group count, padding, stride, dilation and conv mode a runtime value, one code object per dtype, f32 accumulation in
  the original's order, 64-bit offsets.
- Source: the provider's `ConvNaive.cpp` (ConvNaiveFwd) and its engine's gates; `kb/playbooks/conv.md` (ground rules).
- Bound: not a performance change; correctness and coverage.
- Scope: forward, fp32/fp16/bf16, 1-D/2-D/3-D (padded to 3-D), any strides; every jitkc target.
- Before: no jitkc conv kernel served NCHW, convolution mode, asymmetric padding or arbitrary strides.
- Change: `conv_naive_fwd`: forty runtime `i64` params (extents, padding, strides, tensor strides) plus `flip`; a
  grid-strided i64 index; nested `jitkc.for_` with iter_args over c, t, r, s and `jitkc.if_` results to skip padding
  taps; `jitkc.fma` per tap (HIPRTC contracts `acc += x * w` the same way); the epilogue hook `y` declared.
  Filter geometry stays runtime although the ground rules allow baking it: a bucket knob's domain is enumerated into
  the hipDNN catalog, and the coverage floor must take any filter.
- After: compiles for gfx90a, gfx942, gfx950, gfx1151 with no scratch and no VGPR spills; 7-48 SGPRs spill to VGPR
  lanes (the uniform i64 arguments), budgeted in `conv_naive_fwd.test.json`. GPU validation: pending.
- Decision: keep.
- Follow-ups: dgrad and wgrad; the fused epilogue in the provider engine; performance against the HIP naive engine and
  MIOpen (i64 division in the index decode dominates the instruction count: ~1.5k instructions).
- KB used: `kb/language/*`, `kb/playbooks/conv.md`, `kb/policy/testing.md`, `kb/policy/notes.md`. Gaps: no
  open-domain specialization knob; i64 params undocumented (now documented); no JIT-only build path for provider
  descriptors (now `AOT_SELECT none`).

### 2026-12-02  Naive backward data and backward weights ported  [keep]
- Hypothesis: the forward port's shape (runtime i64 geometry and strides, one code object per dtype) carries to
  the other two directions with the HIP originals' numerics.
- Source: the provider's `ConvNaive.cpp` (ConvNaiveBwd, ConvNaiveWrw); `ops/conv3d_bwd_data.json`,
  `ops/conv3d_bwd_weights.json` (new, with adjoint-checked f64 references).
- Bound: not a performance change.
- Scope: fp32/fp16/bf16, 1-D/2-D/3-D, any strides, groups, padding, stride, dilation, conv mode.
- Change: bwd gathers per dx element (k in the group, then t, r, s; a tap counts when i + pad - tap * dil is
  >= 0, a multiple of the stride and inside the output), so every dx element is written once, no atomics. wrw:
  one 256-lane workgroup per dw element, grid-strided; lane j fma-accumulates positions j, j + 256, ...; then a
  fixed binary tree in a 1 KiB `jitkc.lds` array (plain adds, `jitkc.barrier("lds")` per level), lane 0 stores.
  The tree is unrolled by the generator (8 levels).
- After: both compile for gfx90a, gfx942, gfx950, gfx1151 with no scratch or VGPR spills (bwd 53 VGPRs, wrw 33);
  31-96 SGPRs spill to VGPR lanes (uniform i64 arguments), budgeted per kernel. GPU validation: pending.
- Decision: keep.
- Follow-ups: performance against the HIP naive engines and MIOpen.
- KB used: `kb/language/reference.md` (lds, barrier, for_ iter_args, if_ results), `kb/policy/testing.md`.

### 2026-12-02  Naive kernels bound to the full-domain conv operations  [keep]
- Hypothesis: binding the naive kernels to `conv_fprop`, `conv_dgrad` and `conv_wgrad` lets `jitkc-tools run` check
  every option they serve, not only channels-last cross-correlation with symmetric padding.
- Source: the operations in `ops/conv_fprop.json`, `ops/conv_dgrad.json`, `ops/conv_wgrad.json`.
- Bound: no kernel change; coverage of the checks only.
- Scope: the three naive kernels, fp32/fp16/bf16, every jitkc target.
- Before: the run cases covered NHWC, symmetric padding and cross-correlation; the other layouts, views, asymmetric
  padding, convolution mode and 1-D were checked only by the C++ kernel test.
- Change: the kernels read the operations' stride roles by name (dgrad and wgrad map `dx`/`dy`/`dw` onto their
  `x`/`y`/`w` params), bind `pad_*` to `pre_pad_*` and `flip` to `conv_mode`, and require FLOAT compute, or HALF on
  f16. Each kernel's `.cases.json` runs 9 cases: NHWC; NCHW/KCRS grouped strided dilated; asymmetric padding with
  convolution mode and mixed layouts; 1-D NWC with HALF compute; 1-D NCW/KCS; 3-D NDHWC with asymmetric depth
  padding; 3-D NCDHW/KCTRS convolution mode; depthwise with a channel multiplier; explicit padded strides.
- After: every case validates, compiles and binds on gfx942 and gfx90a. GPU runs: pending (GPU cluster).
- Decision: keep.
- Follow-ups: narrow the size params to `i32` (SGPR budget).
- KB used: `kb/language/descriptor.md` (op), the operation format in `tools/jitkc_run/ops.py`.
