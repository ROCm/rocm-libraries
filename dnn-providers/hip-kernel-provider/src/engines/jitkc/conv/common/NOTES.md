# Conv shared helper kernels: notes

Engine design docs: [ENGINES.md](ENGINES.md) indexes every family's DESIGN.md and describes the shared plumbing.
Policy for this file: `kb/policy/notes.md`. This lane journals here; the integrator promotes general findings to
jitKC's conv playbook (`kb/playbooks/conv.md`) at merge. No customer shapes: shape classes only.

## Scope and members

- Operation: the pre-passes and post-passes the hip kernel provider's conv engines launch around their main
  kernels, as jitkc kernels the ported engines call instead. Every size is a runtime `i64`; fp32, fp16 and bf16;
  64-bit offsets throughout; no workspace of their own (the engine carves their buffers from hipDNN's).
- Member kernels:
  - `src/engines/jitkc/conv/common/kernels/conv_copy_strided`: rank-6 strided copy, any element strides (negative too), bits
    unchanged. Port of `k1StridedCopy` (ConvIgemmCopy, ConvDirectCopy, ConvGroupCopy). Operation `copy_nd`.
  - `src/engines/jitkc/conv/common/kernels/conv_transpose`: batched 2-D transpose through an LDS tile, the engines'
    ...C <-> C... permutes (NCHW <-> NHWC, NCDHW <-> NDHWC, KCRS <-> KRSC, per-group filter transposes), with
    strided views. Port of `k1Transpose` (ConvIgemmTranspose, ConvDirectTranspose, ConvGroupTranspose).
    Operation `transpose`.
  - `src/engines/jitkc/conv/common/kernels/conv_split_reduce`: fixed-order reduce of f32 partial slabs into any strided
    output view, alpha / beta blend, an epilogue hook, one rounding. Port of `k1ReduceSplits`, `k2SplitReduce` and
    the wrw reduces (`k3Reduce`, `k3ReduceDeep`, `k3ReduceTile`, `k3ReduceRows`). Operation `split_reduce`.
  - `src/engines/jitkc/conv/common/kernels/conv_tf32_split`: three-bf16 split of an f32 operand pair (the TF32 forms'
    pre-pass). Port of `ConvTf32Split` (K1Split3Args); `ConvWrwSplit` and the direct engine's input split are
    special cases. Operation `bf16x3_split`.
  - Tree-local modules (`module_paths: ["../modules"]`): `convc.bf16` (hi / lo / finite parts, bit-identical to
    `k1FloatToBf` / `k1BfLo` / `k1BfFinite`) and `convc.rows` (the rows-of-the-innermost-extent walk the copy and
    the reduce share).
  - Not ported here: `k2FormatWeights` / `k2FormatWeightsSplit` (ConvDirectFormat) write the direct engine's MMA
    fragment order (`wf[tap][c / KA][n][c % KA]`, padded), which is that engine's own layout; a plain KCRS <-> KRSC
    permute is `conv_transpose`. The direct lane ports the format pass with the engine.
- Targets: every jitkc target (plain loads, stores, LDS and integer ops).
- KB pages relied on: `kb/language/reference.md`, `kb/language/pitfalls.md`, `kb/language/fusion.md`,
  `kb/language/modules.md` (std.index divisors), `kb/policy/testing.md`, `kb/policy/tolerances.md`.

## Findings

- jkl cannot read a descriptor `let` (GAPS.md gap 7), so a kernel whose grid is an estimate (the copy and the
  reduce compute their lanes-per-row split from the row length) recomputes the decomposition in the kernel and
  grid-strides over it; the descriptor's grid only has to be within a small factor. Scope: these kernels.
  VERIFIED(compile; the tests cover grids short of the work).

- Parameter widths and registers (LLVM 24, descriptor defaults; VERIFIED(compile, `.golden.json`)). Sizes are `i32`
  (extents, split counts, batch counts, the split's outer / groups / cg / inner); `i64` stays only on strides, the
  slab stride and the transpose's rows / cols (a D H W product can pass 2^31); products and offsets are formed in
  64 bits in the kernel.

  | kernel | gfx942 / gfx950 SGPR, spills | gfx942 VGPR, waves | gfx1151 SGPR, VGPR |
  |---|---|---|---|
  | `conv_copy_strided` | 106, 0 (f16 at unroll 2: 14 to VGPR lanes; budget in its `.test.json`) | 36, 6 (SGPR-bound) | 102, 40 |
  | `conv_transpose` | 61 / 63, 0 | 98, 3 (LDS 16.6 KB at tile 64, f32) | 56, 90 |
  | `conv_split_reduce` | 106, 6 (to VGPR lanes; budget in its `.test.json`) | 81, 5 | 106, 78 |
  | `conv_tf32_split` | 79, 0 | 47, 8 | 64, 49 |

  Each kernel holds its vector and element forms in one code object, so its VGPR count is the larger of the two.
  The reduce's SGPRs come from the output view's six 64-bit strides, the slab stride and the row walk's divisors;
  carrying the slab offset through the split loop took 4 of its 10 spills away (gfx942, f32).
- gfx908 (and gfx906) do not compile: `jitkc.num_groups` needs `llvm.amdgcn.implicitarg.ptr`, which the intrinsic
  table does not list there (GAPS.md, W0-kernels). Every other jitkc target compiles all knob vectors.

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Rows of the innermost extent, power-of-two lanes per row | 1 read + 1 write per element; row coordinates once per lane and unit (32-bit magic divisors below 2^31 rows) | strided copy and reduce, any innermost length | `convc.rows`; `conv_copy_strided`, `conv_split_reduce` | under evaluation | model reasoning: a flat per-element decode costs 5 64-bit divisions per element, far over a bandwidth kernel's instruction budget |
| 16-byte vectors with a uniform form test | 16 B per access where both views are contiguous and aligned along the innermost axis, else elements interleaved lane to lane | every kernel here | all four (`whole` / `vin` / `vec_in` tests) | under evaluation | hip kernel provider `k1TransposeTile` (vecIn / vecOut), conv branch 59049d015af |
| LDS-tiled transpose, pitch TT + 1 (32-bit) or TT + 2 (16-bit) | one global read and write per element, one LDS write and read | ...C <-> C... permutes | `conv_transpose` (`tile` 32 / 64) | under evaluation | `k1TransposeTile`, conv branch 59049d015af |
| Split loop with loads ahead of adds | `depth` slabs' loads in flight per lane, adds in the fixed order | reduce with many splits | `conv_split_reduce` (`depth`) | under evaluation | model reasoning: the order fixes the adds, not the loads |
| Four interleaved split groups across lanes | 4 lanes per element, combined in LDS in group order | few output elements, many splits (small dw) | `conv_split_reduce` (`groups` 4) | under evaluation | `k3Reduce`, conv branch 59049d015af |

## Decision journal

### 2026-12-02  Port the shared staging, reduce and split kernels as four descriptors  [open]
- Hypothesis: four descriptors with runtime sizes cover every pre/post-pass the conv engines share: the strided
  copy (rank 6, as the original's backward-data filter staging needs), the batched transpose, the fixed-order
  reduce (both associations the originals use: splits in order, and four interleaved split groups), and the
  three-bf16 split, at copy-class bandwidth.
- Source: hip kernel provider, conv branch 59049d015af: `ConvIgemmCore.h` (`k1StridedCopy`, `k1Transpose`,
  `k1ReduceSplits`, `k1Split3`, `k1FloatToBf`, `k1BfLo`, `k1BfFinite`), `ConvDirectCore.h` (`k2SplitReduce`,
  `k2SplitInput`), `ConvWrwCore.h` (`k3Reduce` and variants), `ConvWrw.cpp` (`ConvWrwSplit`), `ConvTf32Split.hpp`.
- Bound: memory bandwidth (every kernel moves each byte once, a few integer ops per element).
- Scope: every target; fp32, fp16, bf16; any layout the originals stage.
- Before: the originals are HIPRTC sources inside each engine's descriptor tree.
- Change: `conv_copy_strided`, `conv_transpose`, `conv_split_reduce`, `conv_tf32_split`, modules `convc.bf16`,
  `convc.rows`; tests `src/engines/jitkc/conv/tests/test_conv_{copy_strided,transpose,split_reduce,tf32_split}.cpp`;
  operations `copy_nd`, `transpose`, `split_reduce`, `bf16x3_split`.
- After: (pending the gfx942 run: correctness, the 2^31 cases, bandwidth against peak.)
- Decision: open.
- Follow-ups: ablate `unroll` (copy), `tile` (transpose), `depth` (reduce) on hardware and make the winners the
  defaults; the 64-bit window helper ENGINE-MAP lists with the bf16 module waits for its first user (direct
  K2_LARGE).
- KB used: `kb/language/reference.md` (for_ iter_args, if results, num_groups), `kb/language/fusion.md` (hook
  coordinates are i64 here, so operand offsets are 64-bit), `kb/policy/testing.md` (operations, budgets).

### 2026-12-03  First gfx942 run: transpose tile 32 lost its 16-bit vector path; copy bandwidth  [keep]
- Hypothesis: the four kernels pass their device tests on gfx942 MI325X, and the copy's vector form runs near the
  device-to-device copy rate.
- Source: the 2026-12-02 entry.
- Bound: memory bandwidth.
- Scope: gfx942 MI325X; f32, f16, bf16.
- Before: c2ad35b86a4. copy 223 runs and tf32 split 9 runs pass, and so does the reduce; transpose 14 of 96 runs fail,
  all f16 / bf16 at tile 32, every output element wrong, some not repeatable.
- Change: root cause: a 32 x 32 tile of 16-bit elements holds 128 16-byte vectors for 256 lanes, so the vectors per
  lane `TT * RV // LANES` was 0 and the vector form loaded and stored nothing (the output kept its poison; the HIP
  original rules the case out with a static_assert, the port dropped it). Vectors per lane now round up, the lanes
  past the tile's vectors are guarded, and `jitkc.require` fails the compile if the lanes ever stop covering a tile.
  The bandwidth report takes the specification peak from JITKC_PEAK_GBS (hipDeviceProp_t gave 3072 GB/s on MI325X,
  about half the 6 TB/s specification), and the transpose bench scales its batch to at least 1 GiB a tensor (the
  first run's 100-400 MB tensors stayed in the last-level cache and timed faster than memory).
- After: copy, 1 GiB packed (2 GiB moved; hipEvent median of 5 x 20 launches): f32 4.25 TB/s at unroll 2 and
  4.43 TB/s at unroll 4, f16 4.29 / 4.32 TB/s, against 4.93 TB/s for hipMemcpy D2D (86-90%; 71-74% of the 6 TB/s
  specification). A channels-last view (C 64 of 72) runs 3.9-4.0 TB/s at unroll 2 and slower at 4. The element
  form with 3-element rows (lane per row) runs 1.0-2.6 TB/s and falls with unroll. Transpose and the fixed tile 32
  path: the next run.
- Decision: keep; unroll stays 2 (best across packed and view rows). The element form's lane-per-row case is the
  copy's weak spot (follow-up).
- Follow-ups: let short rows share lanes across rows in the element form (several rows per lane chunk); ablate the
  transpose tile on the fixed kernel; the reduce's `depth`.
- KB used: none beyond the 2026-12-02 entry.

### 2026-12-03  Copy element form with 3-element rows (stem-layer input class)  [open]
- Hypothesis: rows of 3 channels (a channels-last stem input padded to 4) run at 0.66-1.3 TB/s in f16, falling with
  `unroll`, because a lane issues every load of its pieces whether or not the row reaches them.
- Source: gfx942 MI325X run of 8520e73a109 (bench, 1 GiB source): f16 "C 3 of 4 (element)" 1.29 / 0.99 / 0.66 TB/s
  at unroll 1 / 2 / 4, f32 2.56 / 2.28 / 1.76 TB/s; hipMemcpy D2D 4.93 TB/s. Model reasoning from the kernel: a row of
  3 gives one lane chunk, so one lane per row (tpr = 1) and 256 rows per unit; the element form then walks V x U
  pieces per lane (8 x 2 = 16 in f16 at unroll 2), each a clamped load of the row's last element plus a guarded
  store that is skipped. 13 of 16 loads are wasted, the waste grows with V (f16 worse than f32) and with U, and every
  lane also pays a row decode (four magic divisions, ten 64-bit multiply-adds) for 3 elements.
- Bound: instruction issue and load requests, not bandwidth.
- Scope: element form, rows shorter than V x U (short innermost extent), every dtype; worst in 16-bit.
- Before: as above.
- Change: the element form skips a piece no lane of the row reaches (`tile0 + tpr (k V + m) >= e5`, wave-uniform)
  with a uniform branch, so a 3-element row issues 3 loads at any unroll.
- After: compile (LLVM 24, gfx942, f32 unroll 2): VGPRs 50 -> 36, SGPRs 93 -> 106 (the uniform piece offsets),
  waves 7 -> 6 (SGPR-bound); f16 unroll 2 spills 14 SGPRs to VGPR lanes. Timed (aa4f28211b6, f16 unroll 2, hipEvent
  median, 1 GiB source): gfx942 MI325X short rows 0.99 -> 1.10 TB/s (22% of hipMemcpy D2D), packed copy 4.17 TB/s
  (85%), so the lost wave did not cost the vector form; gfx90a short rows 0.26 TB/s (20%), packed 1.34 TB/s (105% of
  its D2D memcpy, which runs below the copy kernel there). Every device test passes on both (copy 124 runs, reduce
  223, split 9, transpose 96).
- Decision: keep the piece skip (fewer loads, no bandwidth loss), but it is not the fix: the class stays
  instruction-bound at about a fifth of the copy rate. What remains per 3 elements is one lane, one row decode (four
  magic divisions, ten 64-bit multiply-adds) and three 2-byte loads and stores 8 bytes apart.
- Follow-ups (not done: each is a new form, not a quick change): (a) a short-row form where a lane takes a run of
  whole rows (flat index over e4 x e5 with one magic division by e5 a row, and one coordinate decode for the run),
  so lanes are dense and decode cost is per run; (b) for a constant source pitch and a packed destination, a
  gather-pack form: 16-byte source loads holding several rows, the padding dropped in registers, 16-byte stores.
  (b) is the stem-input staging case; do it when an engine stages stem inputs, measured against (a).
- KB used: none (model reasoning).

### 2026-12-03  Transpose tile size by element width  [keep]
- Hypothesis: the 64 x 64 tile beats 32 x 32 for every dtype on CDNA: a 32-tile workgroup of 256 lanes moves half a
  vector per lane in 16-bit (128 vectors) and pays the same tile decode and two barriers for a quarter of the data.
- Source: model reasoning; the 2026-12-03 first-run entry (the tile-32 16-bit path).
- Bound: memory bandwidth, with per-tile overhead.
- Scope: gfx942 MI325X, gfx90a; f16 (bench, >= 1 GiB tensors, NCHW <-> NHWC activation classes).
- Before / After (aa4f28211b6): gfx942 tile 32 54-75% of hipMemcpy D2D, tile 64 up to 92%; gfx90a tile 32 51-87%.
- Decision: keep 64 as the default (it is) and as the planner's choice for 16-bit; offer 32 only to autotune. f32
  tile 64 runs at 3 waves on gfx942 (16.6 KB LDS a workgroup) and still reached 76-92% of D2D in the first valid run,
  so 64 stays the f32 default too until a sweep says otherwise.
- Follow-ups: time tile 32 vs 64 for f32 on small planes (C 1024 x 14 x 14 class), where tile 64 wastes the most
  edge; gfx90a tile 64.
- KB used: none.

### 2026-12-04  Fused epilogue activations: jitkc's forms against the HIP epilogue's  [keep]
- Hypothesis: with the fused chain now contracted (FMA, as HIP's HIPRTC compile does), the remaining numeric
  difference between a jitkc fused conv and the HIP original is the activation formulas. jitkc's fusion lowering
  (jitkc/src/core/fusion.cpp) builds them from llvm.exp / llvm.log / IEEE division; the HIP epilogue builds them from
  the hardware exp2 / log2 / reciprocal with correction terms and cancellation-free forms.
- Source: offline fp32 model of both against a double reference, 0.96 M inputs over [-100, 100] (dense near 0) plus
  [-8, 8] uniform; every primitive modelled as one correct rounding (the hardware ones are within 1 ulp, so HIP's real
  numbers are slightly worse); jitkc's chain uncontracted (contraction removes roundings, not cancellations). Error in
  fp32 ulp of the reference for references of magnitude 2^-122 and up, and as a share of the fp32 pointwise tolerance
  (1e-5 + 1e-5 |ref|).
- Differences, worst over |x| <= 8 (jitkc / HIP, ulp; share of tolerance over the whole range):
  - erf: Abramowitz-Stegun 7.1.26, absolute error 1.5e-7, so the result is relative-inaccurate near 0 (1.7e7 ulp at
    x = -2e-16; 5.2% of tolerance). The HIP epilogue has no standalone erf.
  - gelu_erf: 0.5 x (1 + erf(x / sqrt 2)) cancels in the negative tail (1.7e7 / 7.0 ulp; 2.6% / 0.7%). HIP uses
    0.5 erfc(|x| / sqrt 2) as a gate with a Chebyshev erfc and a double-float exponent.
  - gelu_tanh: 0.5 x (1 + tanh u) cancels in the negative tail (1.7e7 / 81 ulp; both 0.95%). HIP uses x sigmoid(2u).
  - tanh: 2 sigmoid(2v) - 1 cancels near 0 (2.1e7 / 1.3 ulp; 1.2% / 0.5%). HIP uses a minimax polynomial below 0.625.
  - elu: e^v - 1 cancels near 0 (1.7e7 / 1.6 ulp; 0.30% / 0.38%). HIP uses a polynomial above -0.5.
  - softplus: log(1 + e) loses e once 1 + e rounds to 1 (2.0e3 / 3.9 ulp; 0.63% / 0.80%). HIP corrects the rounding
    of 1 + e (Goldberg) and returns v where beta v > 20, as PyTorch does.
  - sigmoid, silu, swish: same formula; jitkc's IEEE division is a little tighter (sigmoid 2.0 / 2.3 ulp, silu
    2.3 / 2.7, swish beta 1.702 9.2 / 9.9). Both flush the gate below about -88 / beta.
  - Zero gate: HIP returns 0 where the gate is exactly 0 (silu, swish, both gelus at -inf); jitkc multiplies, so
    -inf gives NaN there. Which one PyTorch gives decides it; check before porting either way.
- Bound: accuracy only; no failure under the fp32 harness tolerance (worst 5.2%). The cost is in instruction count:
  llvm.exp and IEEE division expand to several times the hardware instructions HIP uses.
- Decision: ported (c41bc85fbda). The fusion lowering now uses the HIP forms on llvm.amdgcn.exp2 / log / rcp with
  correction terms, matched to PyTorch at the special values: gated forms multiply (NaN at -inf, as PyTorch's silu
  and gelu), tanh(-0) and elu(-0) are -0, softplus returns v where beta v > 20. erf uses an odd polynomial below 0.5
  and Abramowitz-Stegun above it (absolute 1.5e-7 against results of 0.52 and up). Model error after: erf 5.1 ulp,
  sigmoid 2.3, tanh 1.4, silu 2.7, gelu_erf 6.4, gelu_tanh 81 over |x| <= 8 (the formula's own), elu 1.6, softplus
  3.9. Instructions per output in a fused smallc_fwd f32 vector on gfx942, before / after: sigmoid 28.4 / 10.7, tanh
  30.5 / 18.8, silu 29.4 / 11.8, swish 30.7 / 12.8, gelu_tanh 35.4 / 15.8, gelu_erf 42.5 / 35.7, erf 39.2 / 22.3, elu
  20.3 / 14.2, softplus 37.4 / 22.8; VGPRs unchanged (direct conv with gelu_erf 254 / 255, no spills).
- Device check (gfx942, the same 0.96 M grid, against f64; three builds of one fused vector: the old forms, the
  ported forms as c41bc85fbda built them, and with 8e0c60e292d, contraction on by default and erfc's error-free steps
  kept uncontracted). Max ulp, last build: erf 5.3, sigmoid 2.7, tanh 1.4, gelu_erf 6.3, gelu_tanh 137 (81 over
  |x| <= 8; the formula's own rounding of u), elu 1.6, softplus 4.1; every result within 2.0% of the fp32 pointwise
  tolerance. The model held to within 0.6 ulp. The second build's gelu_erf reached 62 ulp (19 over |x| <= 8): the
  fused chain contracted erfc's rounded square into its Fast2Sum, which 8e0c60e292d keeps strict. The default
  contraction changed no other activation's worst case. Special values match PyTorch in the last two builds (NaN at
  -inf for the gated forms, -0 kept, softplus small tails).
- Remaining tails, harmless: silu and swish read 1.6e7 ulp where the result is below about 1e-36 (sigmoid's exp2
  flushes past 2^-126, so x * 0 = -0 where PyTorch's x / (1 + e^-x) keeps a subnormal); the absolute error is
  under 1e-36, far below any tolerance. gelu_tanh's 137 ulp at -9.7 is against the exact formula; PyTorch's own
  fp32 form 0.5 x (1 + tanh u) cancels to 0 there.
- Verdict: keep the ported forms and contraction by default (8e0c60e292d).
- KB used: none.
