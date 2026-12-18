# conv_fft notes

Design of the engines: [DESIGN.md](DESIGN.md). This file is the dated journal.

Policy for this file: `kb/policy/notes.md`. No customer shapes: shape classes only.

## Scope and members

- Operation: convolution forward, backward data and backward weights by overlap-save tiled FFT, f32 / f16 / bf16
  tensors, fp32 transforms and per-bin complex products, one rounding at the store. 1-D and 2-D, unit stride, any
  layout (element strides), groups, padding, dilation and both conv modes. Large filters: the engines admit a
  config only above the original's admission floor.
- Members: `src/engines/jitkc/conv/fft/kernels/conv_fft/conv_fft.jitkc`, shared by `conv_fft_fwd.jitkcd.json`,
  `conv_fft_bwd.jitkcd.json` and `conv_fft_wrw.jitkcd.json` (one hipDNN engine each; generated together by the lane's
  generator so the three stay in sync). The `stage` knob is the original's entry point: filter, data, product,
  output, dw (fwd / bwd); data, wgrad, wgrad_out, dw_wgrad, dw_fold (wrw). Port of the hip kernel provider's
  CONV_FFT_FWD / _BWD / _WRW (`ConvFft.cpp`, `ConvFftCore.h`, conv branch 59049d015af).
  Test: `src/tests/engines/jitkc/conv/fft/kernels/test_conv_fft.cpp`. Provider engines `jitkc:conv_fft_{fwd,bwd,wrw}` (the hip kernel
  provider's `src/engines/jitkc/conv/fft/JitkcConvFft.cpp`, which plans the launches).
- Targets: every jitkc target (VALU only; LDS kept within 64 KiB on every target, as the original).
- KB pages relied on: `kb/language/reference.md` (`jitkc.buffer`, iter_args, if results, `jitkc.lds`),
  `kb/language/pitfalls.md` (1, 4, 29), `kb/language/descriptor.md` (lets, `hipdnn.catalog`, `metadata_knobs`,
  host-only params), `kb/language/fusion.md` (the `y` epilogue hook).

## Findings

- The original's 512-entry twiddle table is not needed: every twiddle index is a compile-time constant inside the
  fully unrolled register FFT, so the kernel computes cos / sin of 2 pi k / 1024 in double at generation time
  (exact operations only: octant reduction and a 12-term Taylor series, not the C library's sin / cos, whose last
  bit differs between platforms; within 3e-16, every f32 rounding correct for all 1024 angles) and emits f32
  immediates (`jitkc.const` rounds once). The emitted constants of a 64-point transform equal the
  table's bits for every used entry (the table's k = 256 slot is never read: both special-case the quarter turn).
  Scope: any jkl kernel with compile-time twiddles or small constant tables. VERIFIED(compiler): LLVM IR of
  `stage data, th = tw = 64` on gfx942.
- Registers (LLVM 24, COMPILED, gfx942): 16 x 16 transforms 54-56 VGPRs (the original 54-56), 32 x 32 pb 8
  109-114, 64 x 64 236-248 (the original is VGPR-bound there too, FFT.md); product gn 64 / tm 4 134 VGPRs (the
  original 156); wgrad gn 64 81 (the original 90). No scratch on any compiled vector.
- One code object a stage is shared by every config that agrees on the knobs the stage reads: the engine overlays
  the product tile on transform launches and the transform on product launches, so the whole catalog needs four
  product code objects (gn, tm), three wgrad ones, and one transform object per (transform config, dtype).

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Overlap-save tiling | each th x tw input window transformed once per channel, oh x ow outputs kept; filter spectra once | unit stride, filter span within the transform | `stage data / output`, engine plan | shipped | hip kernel provider `conv/docs/engines/FFT.md`; Highlander & Rodriguez 2016 |
| Two real rows per complex FFT (Hermitian split) | half the row FFTs; 1-D transforms pair two tiles | every transform | `fft2d_forward` / `fft2d_inverse` | shipped | same |
| Register FFT of compile-time length, columns through LDS | rows in registers (one thread a row pair), columns as complex FFTs after an LDS transpose | th, tw powers of two up to 64 | `fft_reg`, `fft_columns` | shipped | same |
| Per-bin complex GEMM over channels | 256 threads, gn x (256/(gn/4)) tm tile, next channels prefetched into registers | dense and grouped fwd / bwd | `stage product` | shipped | same |
| Fused depthwise transform-multiply-inverse | one launch per pb tiles of a channel after the filter transform | depthwise fwd / bwd | `stage dw` | shipped | same |
| Partitioned register sums + ordered fold | per (channel, partition) sums of conj(DY) X per bin, folded in partition order | depthwise wrw | `stage dw_wgrad`, `dw_fold` | shipped | same |

## Decision journal

### 2026-12-03  port structure  [decided]
- Hypothesis: one kernel file with a `stage` knob reproduces the original's nine entry points; the engine launches
  stages of the UKD's own descriptor (knob overlays), as conv_group_valu does for its prepare stage.
- Source: model reasoning; `src/engines/jitkc/conv/group_valu/NOTES.md`.
- Result: the three descriptors and the kernel generate BIR for every stage (gfx942, gfx1201).

### 2026-12-03  twiddles as generation-time constants  [decided]
- Hypothesis: the table can go, because all twiddle reads use compile-time indices.
- Source: the original's `fftReg` (`fft_tw[j * (1024 / len)]` in fully unrolled loops).
- Result: bit-identical constants (Findings).

### 2026-12-04  non-finite fallback (knob nanfix)  [built, off by default; cost A/B pending]
- Hypothesis: PyTorch's non-finite outputs can be matched by marking the tiles whose windows hold a non-finite
  value and computing only those directly; finite inputs then pay a test per loaded element and a mark read per
  tile (backward weights: a clear launch, a per-chunk launch that exits at once, and an accumulator read).
- Source: model reasoning; measured over-poisoning in the lane's notes (tile model vs PyTorch CPU f64).
- Design: forward / backward data recompute marked output tiles by direct correlation in the output (or dw) stage;
  backward weights leaves marked tiles out of the products (both spectra read as 0) and adds their direct sums
  (`wfix`) before the inverse's rounding; `nf_clear` clears marks and accumulator once a plan. Marks are
  `p0 + 1` per chunk, written by every block that sees one (same value, no atomics).
- Result: COMPILED gfx942 / gfx1201, no spills; VGPRs +0-4, SGPRs +10-30 on the stages that read marks. Tree-test
  twins: finite inputs bitwise equal to the plain engine; injected +inf / NaN graded class by class.

### 2026-12-04  FMA contraction parity  [decided]
- Hypothesis: the original's HIPRTC compile contracts multiply-adds (-ffp-contract=fast-honor-pragmas); jitkc
  contracts only under `jitkc.fast_math("contract", ...)`, so the transforms lost every FMA.
- Source: LANE-RULES (FMA contraction parity); ISA counts, gfx942, 32 x 32 pb 4 f32.
- Result: without the flag the data / filter / output stages had 0 v_fma (267 v_mul, 708 add-type); the original
  115 / 174 / 544. Every stage is now built under `contract`: 110 / 183 / 590 (data), output 105 / 110 / 627 vs
  102 / 107 / 526. The products already used explicit fma (1024, as the original's 900 + packed forms).

### 2026-12-04  twiddles without the C library's sin / cos  [decided]
- Hypothesis: the tree check's exact generation-time math rule (`kb/policy/portability.md`) is met by summing the
  sin / cos series with exact operations after symmetry reduction, without changing any emitted constant.
- Source: `kb/policy/portability.md`; model reasoning.
- Result: for all 1024 angles the f32 rounding is correct against a 60-digit reference. It differs from the
  libm-derived f32 only at k = 256 / 512 / 768 (exact 0 instead of libm's 6e-17 / 1.2e-16 / -1.8e-16), which the
  kernel never emits (k < 512, quarter turn special-cased): code objects unchanged.

### 2026-12-11  fusion on multi-chunk plans  [decided]
- A forward plan with several chunks used to decline fused graphs, so whether a fused graph was served depended on
  the workspace cap. The chunks partition y's tiles and each tile is summed over every channel in one output
  launch, whose hook coordinates are absolute (the tile list holds image and origin). So every chunk's output
  launch is now an epilogue launch (`ConvPlan::epilogueLaunches`), and the decline is gone.
- Tests: the host plan test checks one epilogue launch a chunk; the fused device test runs a chain with a
  per-element residual on the SeveralChunks shape under a 1 MiB cap.

### 2026-12-13  Product stage: the A tile's 16-byte chunks XOR-swizzled  [done: static; speed pending A/B; occupancy note]
- Cause (static LDS audit of 14f65095679): a thread reads its TM complex values of a row as TM / 2 16-byte chunks;
  lanes are TM / 2 chunks apart, so each read pass hits half (tm 4, 2-way) or a quarter (tm 8, 4-way) of the banks,
  on CDNA, gfx950 and RDNA alike.
- Change: chunk c of an A row sits at c ^ (((c >> 3) ^ (c >> 4)) & 3) (a permutation inside each 64-byte group;
  shifts of 128 chunks leave it unchanged, so every store is one swizzled base + 256 j). Floor on every modelled
  target and tm (sim over gn 16 / 32 / 64, tm 4 / 8, gfx942 / gfx950 / gfx1151 / gfx1201). A single-base form (key
  above the lane's own chunks) cannot reach it: the conflict is the lanes' common chunk parity.
- Model (loop LDS cycles before -> after = floor): tm 4 gfx90a / gfx942 390 -> 262, gfx950 198 -> 134, gfx1151 /
  gfx1201 194 -> 130; tm 8 gn 64 gfx942 2304 -> 768, gfx950 1152 -> 384. Stores keep their write2st64 pairs.
- Cost: two read bases a lane; VGPRs tm 4 gfx950 62 -> 67 (8 -> 7 waves a SIMD by VGPRs; the LDS allows 9),
  gfx942 76 -> 82 (LDS-bound at 3 either way), tm 8 gfx950 108 -> 116 (4 either way), gfx1201 86 -> 84. The gfx950
  tm 4 wave is the open trade-off: the port-vs-port A/B on gfx950 decides it (keep, or a waves-per-EU floor).
