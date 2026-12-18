# conv_wrw (backward weights, K3): notes

Design (current state): [DESIGN.md](DESIGN.md). This file is the dated journal.

Policy for this file: `kb/policy/notes.md`. No customer shapes: shape classes only.

## Scope and members

- Operation: convolution backward weights, dw[g][k][c][t][r][s] = sum over images and output positions of dy * x,
  as an implicit GEMM per filter tap reduced over output positions. f32 partials [split][g][tap][k][c] in the
  workspace (taps reflected for true convolution), then the shared fixed-order reduce
  `src/engines/jitkc/conv/common/kernels/conv_split_reduce` (groups 4: four interleaved split groups, then the groups in
  order) writes dw in its dtype and layout, rounding once. Deterministic, no atomics.
- Port of the hip kernel provider's CONV_WRW (K3; `ConvWrw.cpp`, `ConvWrwCore.h`, conv branch 59049d015af). One
  descriptor; the `loop` knob is the original's loop body, each in a module under `modules/k3/`.
- Members: `src/engines/jitkc/conv/wrw/kernels/conv_wrw/conv_wrw.jitkcd.json` (kernel `conv_wrw.jitkc`), loop modules
  `src/engines/jitkc/conv/wrw/kernels/conv_wrw/modules/k3/generic.lua` (loop 8, generic taps: runtime filter, strides, dilations) and
  `src/engines/jitkc/conv/wrw/kernels/conv_wrw/modules/k3/ring.lua` (loop 1, the matrix-core row ring: filter width, stride and dilation
  baked).
  Test: `src/tests/engines/jitkc/conv/wrw/kernels/test_conv_wrw.cpp`. Provider engine `jitkc:conv_wrw`
  (the hip kernel provider's src/engines/jitkc/conv/wrw/JitkcConvWrw.cpp).
- Targets: MFMA 32x32 on gfx90a / gfx942 / gfx950 (gfx950 32x32x16 too), WMMA 16x16x16 on gfx11 / gfx12, FMA thread
  tiles for f32 where no matrix atom takes it (RDNA, gfx1030, gfx906). gfx908 waits for S1's std.mfma atoms;
  gfx1250: `wmma125` on loops 0 / 1 / 6 / 8 / 12, the FMA loops 9 (small K) and 10 (the fp32 accuracy floor,
  f64 partials, auxiliary `conv_wrw_reduce_accurate`) (2026-12-08, compiled only).
- KB pages relied on: `kb/language/reference.md`, `kb/language/pitfalls.md`, `kb/language/modules.md` (std.mma,
  std.buffer, std.index), `kb/language/descriptor.md` (hipdnn.catalog, auxiliaries).

## Findings

- Registers and spills (LLVM 24, every catalog vector, COMPILED): 68-252 VGPRs, 0 scratch, 0 VGPR spills; SGPR
  spills to VGPR lanes 0-19 on CDNA and 0-6 on RDNA (budget in `conv_wrw.test.json`). The widest is gfx950's
  128 x 128 flat tile at 3 taps (252 VGPRs, 2 waves). Compile time 140-400 ms a vector.
- The descriptor's applicability carries the original's per-config gates, including its measured routing (stems,
  narrow groups, output rows under 4 positions, ASPP-class sparse filters off gfx11 / gfx12 matrix atoms, the FMA
  form's width strides >= 4), so the provider's admits() takes every well-formed graph.

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Row ring (loop 1) | one x window a step for every (r, s) tap; dy fragments of the last R rows in registers; tracks per height class, replayed rows at a split start | packed NCHW / NHWC, a filter-width class of the catalog | `modules/k3/ring.lua` | under evaluation | `k3WrwRing`, `K3Tiles`, `K3Track` |
| Generic taps (loop 8) | dy chunk once per step, x gathered per tap; `taps` taps a block share the chunk; double-buffered LDS, one barrier a step | any filter, stride, dilation, padding, strided views | `modules/k3/generic.lua` | under evaluation | hip kernel provider `k3WrwGeneric`, conv branch 59049d015af |
| Split over grid z + fixed-order reduce | f32 partials, reduce adds 4 interleaved groups | every config | `conv_wrw` + `conv_split_reduce` | under evaluation | `k3Reduce`, `splitsWanted` (ConvWrwProblem.cpp) |
| Channel-vector loads packed into 32-bit LDS words | 16-byte loads at two positions, two 16-bit lanes a word | layout 1 (unit channel strides, whole vectors) | `generic.lua` (`words16`) | under evaluation | `k3WrwGeneric` (`wordOf`) |
| Flattened positions (flat 1) | bq consecutive flattened positions a step, magic-divisor decode | output rows shorter than bq | `generic.lua` | under evaluation | `k3WrwGeneric` (CONV_K3_FLAT 1) |
| XCD-contiguous block order | logical blocks contiguous per XCD (8) | gfx942, gfx950 | `generic.lua` | under evaluation | `k1XcdOrder` |

## Decision journal

### 2026-12-03  Loop 8 (generic taps) first, one descriptor with a loop knob  [open]
- Hypothesis: the generic tier ported first gives coverage of every layout, stride and dilation on every matrix
  arch plus RDNA f32, with the engine's two-launch plan (main + shared reduce).
- Source: `k3WrwGeneric`, `wrwLaunchFor`, gen_conv_wrw.py GENERIC / GENERIC_FLAT / GENERIC_GFX11.
- Bound: compute (matrix atoms) at large channel counts; LDS / gather-bound at small ones.
- Scope: loop 8 without the shared width window (`win`), the block-based buffers (`pb`) and the gfx942 flattened
  ping-pong (`flat 2`); those follow.
- Before: none (new engine).
- Change: descriptor, kernel, module, tree test, provider engine.
- After: every one of the 84 catalog vectors compiles on its targets (gfx90a, gfx942, gfx950, gfx1100, gfx1151,
  gfx1201, gfx1030, gfx906) with no scratch; device results pending (GPU cluster).
- Decision: open.
- KB used: `kb/language/modules.md`, `kb/language/descriptor.md`.

### 2026-12-03  Row ring (loop 1), first form  [open]
- Hypothesis: the ring (k3WrwRing) in jkl, one x window a step for all taps and a register ring of dy fragments,
  serves the conv branch's 1,125 non-gfx1250 ring configs (align 0, one step a stage) at parity with the original.
- Source: `k3WrwRing`, `K3Tiles`, `K3Track`, `k3MultiplyRows`, `k3FragAt` (ConvWrwCore.h), `ringTrackOf`
  (ConvWrwProblem.cpp), conv branch 59049d015af.
- Bound: matrix-core issue at large channel counts; LDS / load latency on narrow rows.
- Scope: layouts 0 and 1, every width class of the catalog, height-stride phases; not yet align 1 / 2, `wq` stages,
  two register sets, the gfx942 ping-pong, layout 2.
- Change: `k3.ring`; descriptor loop 1 with bucket knobs s / sw / dw and params tlen / tlong; the tile code now
  holds bq up to 9999 (bk 10^9, bc 10^6, a 10^5, b 10^4); provider planner (wrwRingTrack, blocks a unit 1 at 512
  threads or more, else 2).
- Differences from the original, each to measure: the cursor is decoded per step by magic division (the original
  advances it by additions within a track); a channels-first edge step loads its runs element by element
  (the original loads them clamped and fixes them at the store); the ring always walks XCD order on gfx942 / gfx950 (the
  original's `xcd` copies of ring configs are dropped); f32 `vec 8` copies are merged into 16-byte units.
- After: first vector (gfx942 f16 64 x 64 3x3, layout 0) compiles: 213 VGPRs, 26 SGPR lane spills, no scratch.
  Device results pending.
- Decision: open.

### 2026-12-03  Ring registers: edge runs and the partial-row multiply  [keep]
- Hypothesis: the first ring form's spills (gfx1100 108 of 296 vectors with scratch; CDNA up to 390 VGPR+AGPR)
  come from the channels-first edge fix (per-element select chains for the clamp shift and the row mask, every
  pass) and from the second multiply path for partial ring rows.
- Source: register counts of the knob vectors below (model reasoning: each fixed run is ~70 selects whose results
  stay live to the store).
- Bound: registers (occupancy, scratch).
- Scope: loop 1, every ring vector.
- Before (LLVM 24): gfx942 f16 64 x 64 bq 72 3x3 dil 36: 390 (134 AGPR), no scratch; gfx1100 f16 WMMA 64 x 64 3x3:
  256 VGPRs, 7 spilled, 32 B scratch.
- Change: edge steps load each channels-first element alone (out-of-row elements read zero), no store-time fix.
  Ablations on the same vectors: no edge fix at all 281 / 249; one multiply path (full rows only) 313 / 256 with
  5 spilled; per-row branches only (no full-row path) 290 / 252, no better than both paths.
- After: 295 (39 AGPR) / 252, no scratch, on those two vectors; full sweep in sweep4 (pending).
- Decision: keep element-load edges and both multiply paths (the full-row path keeps one window read per (k-atom,
  tap, fragment) on interior steps).
- Follow-ups: measure the edge steps' extra load issue on narrow maps (every step is an edge when Q < bq); the
  original's 128-bit shift form would need an i128 or a funnel-shift helper in jitkc.

### 2026-12-03  Ring forms: align 2, align 1, stages, layout 2  [open]
- Change: align 2 (920398f7ce9; channels-last dy units at any element: dwords loaded one by one, v_alignbyte for odd
  16-bit starts, the image's last odd element by a 2-byte load), align 1 (945dade6855; row-aligned channels-first
  units stored by one unaligned ds_write_b128 / ds_store_b128, inline asm as the original), stages wq 2 / 4
  (a45562acae0; slots in order behind one barrier; the slots' thread rotation not ported), layout 2 (gfx950,
  16-bit: tiles kept channels-last at k3TrPitch, fragments by two ds_read_b64_tr_b16 a lane, the original's
  k3TrLane map).
- After (COMPILED, LLVM 24): every vector of each form compiles; scratch only on 4 + 6 gfx1100 align vectors
  (RDNA WMMA widest tiles, as the ring's) and 2 of 86 layout-2 vectors on gfx950 (128 x 64, bq 64, 3x3 dilation
  36: 2 VGPRs; the original's gfx950 census has no layout-2 spills, max 256 VGPRs).
- Device results pending (GPU cluster).

### 2026-12-03  FMA loops (3 ring, 4 output rows): registers  [keep]
- Port: `modules/k3/fma.lua`, the original's k3WrwRingFma / k3WrwRowsFma with its staging; 1,300 catalog entries
  (the shipped loop 3 / 4 configs, dws and bpu dropped).
- First form (COMPILED, LLVM 24): 500 of the gfx906 / gfx1030 / gfx1100 / gfx1201 vectors used scratch (VGPR
  spills to 862), SGPR spills to 365. The original spills on the same classes (gfx1101 census: 75 of its 544
  FMA kernels, to 868 VGPRs).
- Causes, from the ISA: (1) LLVM hoists each load unit's geometry (offset, mask, LDS address) out of the step loop:
  3 registers a unit, 60+ units on 32-thread tiles; (2) the next step's loads stay in registers across the
  multiply beside 144-256 accumulators; (3) 16 filter columns x 4 x 4 is 256 accumulators alone.
- Changes: unit geometry formed from `jitkc.opaque(tid)` at each use (recomputed per step, not held); past 160
  accumulators plus staged registers the step's loads go straight to the other LDS buffer before the multiply,
  in batches of at most 32 registers (16 past 144 accumulators), each batch with its own opaque thread id; past
  176 accumulators loop 4 takes the filter columns in groups (`sg4` / `sgroups`, more grid rows; the planner
  counts them); the FMA ring skips the products of rows of the previous track (r > m) instead of clearing its
  slots (a cleared row times an infinite x is NaN, where the reference has no product).
- After (COMPILED): gfx1100 and gfx1201, 428 vectors each: 0 scratch, 0 VGPR or SGPR spills.
- Budget by target: on gfx906 (wave64, one 256-register file a SIMD lane) a 512-thread tile has 128 VGPRs a lane;
  the thresholds scale with that budget (`fmab`): 17 gfx906 vectors (64 x 128, bq 4, 7 / 11 columns) spilled
  at the 256 thresholds and are clean at 128.

### 2026-12-03  Non-finite inputs: zero-padded products  [keep]
- Evidence (gfx942 acceptance 68741139): 14 graphs with another NaN / inf pattern than the base. PyTorch CPU f64
  (`torch.nn.grad.conv2d_weight`) on the same special inputs gives the zero-padded counts (a padding position is
  an x of 0, so a non-finite dy there makes NaN): loop 8 matched them exactly (588 / 214 / 216 NaN on cov_r2 /
  edge_gwrw_dil / edge_grp_wide24); the row ring had fewer (93 vs 130 on edge_prime, 124 vs 189 on edge_c3d), the
  original's ring the same as ours, its l6 / l4 tiers PyTorch's, its l7 more.
- Cause: the row ring skipped steps whose x row is outside the image (top and depth padding) and its tracks ended
  at the last x row in the image (bottom padding); the FMA ring the same.
- Change: padding rows multiply as zeros (only `n < N` gates the multiply) and a track is every class row plus
  R - 1 steps (provider `wrwRingTrack(ho, dh, R)`, tree test mirror). Free in registers (144-vector sample, mean
  -0.1 VGPR). The FMA loops also stop at the row's end (no product past it); the row ring still multiplies its
  last chunk past the row (GAPS K3-7: masking it costs 12 VGPRs on average).
- Tests: the f64 reference takes zero-padded products; each ring / FMA class and two loop 8 cases have a twin
  with dy -inf in the first output row, +inf at the last output position and x +inf at the start of the last
  input row.

### 2026-12-03  One split writes dw directly  [keep]
- Evidence (gfx942 acceptance 68741139; W0-core's look at the small layers): every plan ran main + conv_split_reduce,
  so a one-split problem paid an f32 partial round trip and a second dispatch (about +3.4 us a layer); 190 shapes
  below 0.95x are small-work shapes where the original stores dw itself at one split (its `dws`).
- Change: `direct` (a plan value, no knob): at one split the main kernel writes dw through its strides
  (`grad_w`, `w_s0..w_s5`), rounded once to dtype as the reduce of one split would (k3.out, shared by every loop);
  no workspace, one launch. More splits keep the partials and the reduce.
- Tests: the tree test runs the engine's plan (one split: main alone); the one-split cases, a grouped true-convolution
  K T R S C case and every class's non-finite twin take the direct path.
- Not yet: the original's tile / row / deep reducers for few-split K C R S filters.

### 2026-12-03  Loop 0: matrix-core output rows  [open]
- Evidence (gfx942 acceptance 68741139): the original's loop 0 (k3WrwRows) wins 74 shapes below 0.8x; loop 0 is the
  ring's tiles without the ring (any height stride).
- Change: k3.ring takes loop 0 (ROWS): `taps` flattened (t, r) filter rows a block (grid y groups x row groups),
  a step one output row's chunk (n, oz, oh) with one x window per filter row (A tile once, NW B tiles), the dy
  fragments multiplied against each window's taps, no ring and no replay; padding rows multiply as zeros. Catalog:
  the original's 605 loop 0 configs (xcd folded into the ring's block order on gfx942 / gfx950; block-based
  buffers and gfx1250 atoms not ported). The planner counts its blocks (row groups) and steps (rows x chunks).
- After (COMPILED, every loop 0 vector: gfx942 135, gfx950 311, gfx1100 146, gfx1201 144, gfx908 95, gfx90a 135):
  no scratch but two gfx950 vectors (3 VGPRs, 16 B); the 16-column stride-8 tiles put 16 VGPRs into AGPRs
  (gfx90a / gfx942 / gfx950); gfx908's tiles past 224 accumulators a lane are constrained off (they spilled to
  scratch). The ring's own vectors unchanged but one gfx950 vector (+67 VGPRs, same occupancy).
- Device results pending.

### 2026-12-03  Device round r2: non-finite twins at one split  [open]
- Evidence (r2 a8024ed003f, gfx90a 68754477 / gfx1201 68754478 / gfx908 68754479; hkp and e2e clean): the tree
  test's non-finite twins failed. (1) FMA ring (loop 3), every class on gfx1201, max err inf: its multiply skipped
  only previous-track rows, so the full tracks' steps past a class's dy rows multiplied zero dy by x (NaN where
  the reference has no product). (2) f32 dilated rings at one split, 1.5e-4 to 2.1e-4: one f32 running sum over
  every position of the problem, the long-sequential-sum error (the dot_seq row's derivation), beyond the dot
  row's sqrt scaling. (3) gfx90a only: "f16 ring NCHW 3x3 d12 non-finite", 4 mfma32 configs, max err inf (gfx908
  and bf16 pass the same class): root cause in the next entry.
- Changes: the FMA ring multiplies ring row r only when its dy row j = m - r exists (0 <= j < u, a per-step row
  mask); the case runs use the dot_seq tolerance; a failure prints its first non-finite mismatch (k c t r s, got,
  want) for (3); dw strides are 32-bit params (dw spans fewer than 2^31 elements; applicability) and the group
  stride is derived (K/G w_s4), which brought the gfx906 FMA ring back under its SGPR cap but for 13 vectors with
  an unused 20 B emergency slot (budget why).

### 2026-12-04  Loop 6: small-C output rows  [open]
- Evidence (gfx942 acceptance 68741139): 76 graphs the base serves and the port declined have C/G < 8 (stems with
  3 or 4 channels, patchify, small groups); the original serves them on loop 6 (k3WrwRowsSmallC), and wins 72
  shapes below 0.8x there.
- Change: k3.ring takes loop 6 on loop 0's rows: the GEMM's N axis is the (input channel, filter-width tap) pairs,
  lane column n of fragment y reading channel n / S's window row at tap n % S's stride phase and offset (a runtime,
  lane-dependent LDS offset; 16-bit odd offsets by v_alignbyte), columns past the tile's channels zero; one wave
  column. The x tile keeps the channels-first geometry for channels-last x too, loaded by elements (any channel
  count; k3SmallClTiles). Atoms mfma16k32 (gfx950 16x16x32) and mfma16k8 (gfx908 bf16 16x16x8) join for it.
  Catalog: the original's 429 loop 6 configs (gfx1250 atoms not ported).
- After (COMPILED, every loop 6 vector: gfx942 133, gfx950 237, gfx1100 72, gfx1201 72, gfx908 131, gfx90a 133):
  clean on CDNA; the RDNA 7x7 stride-2 tiles spill as the original's do (budget why); gfx908's two 64 x 16 7x7
  tiles are constrained off. The tree test runs a 5-channel case per loop 6 class.
- Device results pending.

### 2026-12-04  gfx90a f16 MFMA flushes subnormal inputs  [keep]
- Evidence (r4 gfx90a 68756611): the d12 f16 non-finite twin's first mismatch, (k 2, c 22, r 0, s 1), got NaN where
  the reference has -inf, on every loop 0 / 1 config; gfx908 and bf16 pass. A CPU replay of the case's inputs: the
  element's one infinite product is dy +inf times x = -5.98e-5, an f16 subnormal (below 2^-14). CDNA2's f16 MFMA
  flushes subnormal inputs to zero, so the product is 0 x inf = NaN on gfx90a (the original's kernels run the same
  instruction).
- Change: on gfx90a the tree test's f16 reference reads subnormal inputs as zero (finite results move by under
  1e-4 of the tolerance; the non-finite pattern then matches the device). A single-MFMA probe that would show
  the flush directly is staged (k3/mfma-inf) if wanted.

### 2026-12-04  Loop 7: packed output rows  [open]
- Evidence (gfx942 acceptance 68741139): the original's loop 7 (k3WrwRows with K3PackTiles) wins 5 shapes below
  0.8x: narrow outputs, whose output rows fill a small share of a bq-position step.
- Change: k3.ring takes loop 7 on loop 0's rows: a step holds segrows output rows of one (image, depth) plane, row r
  at positions r segs .. r segs + Q - 1 (segs = Q + (s - 1) dw / sw, the plan's), the x tile per filter row each
  step row's input row at window positions r segs sw + pw + iw, element units; channels-first only, a dy position a
  thread. The plan passes segs / segrows (0 for the other loops); applicability checks them and two rows a step.
  Catalog: the original's 40 loop 7 configs.
- After (COMPILED, every loop 7 vector on six arches, 50): no VGPR spills; the 128 x 64 bq 64 tiles carry SGPR lane
  spills (up to 68) and an unused 36 B emergency slot (budget why).
- Device results pending.

### 2026-12-04  Flat ping-pong (loop 8, flat 2)  [open]
- Evidence (RCA of the gfx942 acceptance gaps): after the tiers, the largest named generic gap is the original's
  k3WrwFlatPP, which the port had no form of: XCD order plus an 8-wave ping-pong over flattened positions, the
  gfx942 generic tier's fastest form on rows shorter than a step.
- Change: k3.flatpp (loop 8, flat 2). One tap a block, two four-wave groups (the bc / 2 input-channel halves) on one
  LDS stage, the second a phase behind; a step is [mem A] all fragments read, [compute A] the first half of the
  k-atoms and the next step's loads packed into 32-bit position-pair words, [mem B] the words written, [compute B]
  the second half and step j + 3 issued (two steps of loads in flight; s_setprio around the MFMAs). A thread keeps
  its two positions of every step and advances them by the step's fixed (n, oz, op, oq) digits with carries (no
  division in the loop). gfx942, 16-bit, channels-last, 32x32x8. Catalog: the original's three tiles
  (256 x 128 4x2, 128 x 256 2x4, 128 x 128 2x4, bq 32, XCD order); its b1 / b2 twins differ only in the plan.
- After (COMPILED, the 6 vectors on gfx942): VGPR 153 / 111, no VGPR spill or scratch; SGPR lane spills 16 / 17,
  outside the step loop (budget why). Moving the loop's invariants into VGPRs removed only 3 of them for 20
  VGPRs: not taken. Tree test: two NHWC flat cases (steps that span images; strided, dilated, padded taps).
- Device results pending.

### 2026-12-04  Ring stage-slot rotation (wq 2 / 4)  [open]
- Evidence (RCA of the gfx942 acceptance gaps): 17 shapes where the original's ring wins with stages of 2 / 4
  small steps (bq 8 / 16, 256 threads): each stage slot's units on threads rotated by THREADS / wq (K3 tidOf), so a
  stage's loads and stores spread over the waves; the port put every slot on the same threads, leaving most idle.
- Change: k3.ring builds slot i's units for thread (tid + i THREADS / wq) % THREADS where a slot's units leave
  threads idle (every shipped wq tile), on gfx942 / gfx950. A rotated slot's geometry is formed from an opaque
  thread id at its load and its store.
- After (COMPILED, every wq vector on gfx942 / gfx950 / gfx90a, 46): no VGPR spill or scratch. Held across the step
  loop, the rotated slots' lane masks took SGPR lane spills from 25 to 57 (wq 4); recomputed at use, 38 (gfx942 /
  gfx950). On gfx90a (100 SGPRs) recompute still reached 80, so gfx90a keeps the unrotated slots (32, as before).
  Every non-wq ring / rows vector's ISA is unchanged. Device results and the perf effect pending.

### 2026-12-04  Channels-first x units restored (regression from loop 6)  [keep]
- Evidence (r8 gfx90a 68758764 at cd64d4d6f67): every channels-first loop 0 / 1 vector (1378 runs) and the loop 6
  vectors gave wrong, unrepeatable dw; hkp NCHW cases and 69 e2e cases failed; loop 8 passed. r4 (135d43ad8f7)
  passed them.
- Root cause: the loop 6 change (691a9d445b8) put small-C channels-last x geometry (one element a unit) under
  `elseif CF` and dropped the channels-first run geometry, so channels-first x units were formed as elements while
  loaded and stored as 16-byte runs, and small-C channels-last units fell through to the channel-vector geometry.
  Both wrote the wrong LDS and left the rest unwritten.
- Change: the channels-first branch is the run geometry again; the element geometry is the SCL branch.
- After (COMPILED): channels-first loop 0 / 1 ISA identical to r4's on gfx90a / gfx942 (26 vectors sampled);
  loop 6 compiles in both layouts with no spill or scratch. Device results pending.

### 2026-12-04  Channels-first edge steps: whole-run loads  [open]
- Evidence (profile 68759270, gfx942): the channels-first ring's main kernel ran 2.1-2.6x the original's with
  8.9x / 8.0x / 2.4x its vector-memory reads; an edge step (a window reaching past its row: on narrow rows every
  step) loaded each element of a 16-byte run alone.
- Change: an edge step loads the run in one 16-byte load where it lies inside the resource and zeroes its
  elements outside the row in registers; a run the resource's start or end cuts (an image's first or last rows)
  still loads by elements. Measured against the alternative (aligned dword loads, 6 a 16-bit run): 1 load a run
  against 6, SGPR lane spills +11 against +28.
- After (COMPILED, channels-first loop 0 / 1 / 6 sampled on gfx942 / gfx90a / gfx1201 / gfx908): VGPRs within
  +1 (+2 on gfx908 loop 6), SGPR lane spills up to +12 (max 31), no VGPR spill or scratch. Device results and the
  perf effect pending.

### 2026-12-04  Packed rows: gap columns masked (non-finite twins)  [open]
- Evidence (r10 gfx950 / gfx90a / gfx942 / gfx1201): loop 7's non-finite twins return NaN where the reference is
  finite. A packed step's columns between rows (q mod segs >= Q) and past its rows are no output position: their
  dy is zero, but a tap there reads a real x (the row's tail, or the next packed row's head: tap 2 of column Q + 1
  reads the next row's first element), and 0 x inf is NaN where the zero-padded reference has no product. The
  x tile is shared by every tap, so no layout avoids it (the row loops' chunk tail is the same class, K3-7).
- Change: each lane keeps one bit per (k-atom, element): column kb + kk KA + i is an output position; every B
  fragment of a packed step is ANDed with its k-atom's mask, formed at its use from an opaque copy of the bits.
- After (COMPILED, every loop 7 vector on gfx942 / gfx950 / gfx90a, sampled gfx1201 / gfx908): 2 v_and a B
  fragment and the mask formation (gfx942 128 x 64: +48 v_and, +23 v_bfe for 24 MFMAs a step); VGPRs +27 (164 vs
  137, same waves a SIMD) and 271 + 15 AGPRs vs 251 on the 64 x 64 stride-2 tile; SGPR lane spills unchanged or
  lower and the 128 x 64 tile's 36 B scratch slot gone. Holding every k-atom's mask across the loop cost
  +48 VGPRs and +28 SGPR lane spills instead. Perf effect pending (device timing).

### 2026-12-04  The tile reduce (conv_wrw_reduce_tile)  [open]
- Evidence (profile 68759270, gfx942, sd15 32 x 32 NCHW bf16): the reduce took 332 us against the original's
  ReduceTile 56 us. A packed K C T R S dw keeps an input channel's taps contiguous and channels `taps` apart;
  conv_split_reduce walks the partials' order ([g][tap][k][c], c fastest) and writes dw through its strides, so
  neighbouring lanes store 16-bit elements `taps` apart.
- Change: `conv_wrw_reduce_tile` (an auxiliary of the engine, beside conv_split_reduce in hipdnn.auxiliaries), a
  port of k3ReduceTile: a block takes tileK output channels by tileC input channels of a group by every tap; a
  thread sums quads with conv_split_reduce's association at groups 4 (two quads at a time, four slabs' loads of
  each in flight), the sums go to LDS in dw's order, and each output channel's run of cn x taps elements is
  written contiguously, rounded once. The planner takes it for a packed K C T R S dw of two or more taps at up
  to 8 splits with the original's tiling (16-128 channels, up to 4 output channels, two blocks a unit). The tree
  test runs it wherever the planner would, with 304 or 4 dispatch units by the batch's parity (both tilings),
  and checks dw bit for bit against the fixed-order sum of the partials.
- After (COMPILED, f32 / f16 / bf16 on gfx906 / gfx908 / gfx90a / gfx942 / gfx950 / gfx1100 / gfx1201): about
  100 VGPRs, 16 KB LDS, no spill or scratch. Device results and the perf effect pending.

### 2026-12-04  The deep reduce (conv_wrw_reduce_deep)  [open]
- Evidence (the original's k3ReduceDeep and its rule): with many splits into few quads, conv_split_reduce's fixed
  256-lane blocks (64 quads) leave most units idle and each lane's split walk waits on load latency with 4 loads
  in flight; the original takes smaller blocks and 16 loads.
- Change: `conv_wrw_reduce_deep` (an auxiliary beside the tile reduce), a port of k3ReduceDeep: a block is
  `quads` quads (knob 16 / 32 / 64, the plan's) by the 4 split groups, a lane keeps 16 slabs' loads in flight and
  adds them in split order, groups combined through LDS in order (conv_split_reduce's association at groups 4,
  bitwise); dw through any strides (both filter layouts), taps reflected. The planner takes it at 32 or more
  splits when the split reduce's grid is within a third of the units, with the largest of 64 / 32 / 16 quads that
  still gives every unit two blocks. Plain loads: the original's are non-temporal below 64 splits and jitkc has no
  non-temporal hint (a jitkc core gap). The tree test runs it where the planner would and adds two many-split,
  few-quad cases (NCHW 12 channels: element loads; NHWC K T R S C: vector loads, true convolution).
- After (COMPILED, f32 / bf16 at 16 and 64 quads on gfx906 / gfx908 / gfx90a / gfx942 / gfx950 / gfx1100 /
  gfx1201): about 90 VGPRs, no spill or scratch. Device results and the perf effect pending.

### 2026-12-04  Tile and deep reduces: no second reflection  [keep]
- Evidence (r13, every arch): the kernel test failed only true-convolution cases that take the new reduces
  ("3-D 3x3x3 NHWC, true convolution": tile reduce; "many splits, few quads, NHWC, K T R S C": deep reduce), dW not
  the fixed-order sum of the partials.
- Root cause: conv_wrw's main kernel already writes each partial at its reflected tap (`k3.out`), as the shared
  split reduce expects; the two new reduces, ported from reduces whose partials were not reflected, reflected the
  taps again.
- Change: both reduces copy the partials' taps through; their `flip` parameter is removed (descriptors, planner
  bindings, tree test).
- After (COMPILED; host tests 195 pass locally): device results pending.

### 2026-12-04  FMA loops take fp32 on matrix-core targets  [open]
- Evidence (acceptance k3pp2, gfx942, at 604fecef088): the port declined 7 fp32 graphs the original serves, all of
  few or odd channels (3-7 in, 5-11 out, depthwise, 2 channels a group), 6 channels-last; the original runs them on
  its FMA output rows (loop 4, element loads) on gfx942. The port admitted the FMA atom only where no matrix core
  is, against the original's rule (the FMA loops take fp32 everywhere; 16-bit, and the generic FMA form, only
  where no matrix atom takes the element).
- Change: the atom constraint follows the original's rule. The tree test adds a channels-last 3 in / 5 out case.
- After (COMPILED, 14 FMA loop 3 / 4 vectors each on gfx942 / gfx90a: no VGPR spill or scratch; applicability on
  gfx942: the case admitted by an FMA rows vector, f16 FMA and the matrix generic tier declined). The rest of the
  coverage loss is the patchify class (16x16 / 4x4 stride = filter), the original's width fold (not ported).

### 2026-12-04  Parity: pointwise one-row view, channels-first loads and fragments, depthwise order  [open]
- Evidence (acceptance k3pp3 / k3pp7, gfx942; parity investigation): the usage-weighted loss sits in channels-first
  pointwise layers (rows of W positions against 32-64-position chunks, matched 0.16-0.40x), channels-first ring and
  rows (edge steps: a branch a load group, element loads where a run left the resource, zeroing right after the
  load, so every group waited on its loads before any MFMA; 3-4 LDS reads a shifted-tap fragment against the
  original's 2), and the unported gfx942 ring ping-pong and two register sets. k3pp7 (tile / deep reduces, 1 block
  a unit for the flat ping-pong) closed the flat and generic classes and left the channels-first classes unchanged.
- Source: `wrwLaunchFor`'s pointwise view (ConvWrwProblem.cpp), `K3Tiles::loadRs` / `fixOf` / `storeFixed` and
  `k3FragAt` (ConvWrwCore.h).
- Change: the planner's one-row view (`wrwLaunchProblem`); clamped 16-byte channels-first loads on every step with
  the shift and keep-mask at the LDS store; on CDNA one read of a phase's window dwords for all its taps; the
  depthwise backward-weights order per layout (registry rule with a graph condition).
- After (COMPILED, gfx942 bf16 64 x 128 x 64 3x3 ring, loop nest a step, shipped objects; original in brackets):
  VMEM loads 40 -> 4 (4), vmcnt(0) waits 10 -> 4, LDS reads 100 -> 68 (68), s_nop 42 -> 22, VGPR 239 -> 241, no
  VGPR spill or scratch. The widest catalog vectors of loops 0 / 1 / 6 / 7 on gfx942 and gfx90a keep 0 VGPR spills
  and scratch; on gfx1201 the already-spilling widest WMMA ring tiles spill about 15% more (RDNA keeps per-tap
  fragment reads). Host tests pass locally; GPU proof (matched pairs) staged.

### 2026-12-05  Parity: host-computed divisor magic numbers                                    [open]
- Evidence (proof 68772945, gfx942, four channels-first edge-step pairs at 0.83-0.94): main-kernel SALU 1.3-3.7x
  the original's per MFMA with the step loop's static SALU matching; the excess is per block.
- Source: the kernel's `std.index.divisor` setups (one 64-bit division each: Z, chunks, the ring plane, L, L - 1,
  dh; P, Q, segs on the other loops) ran in every workgroup.
- Change: magic numbers as descriptor lets (`udiv_magic32`, kernel i32), `std.index.divisor_from` with the shift
  computed in the kernel (ctlz); one helper `E.divisor(name, d)` in conv_wrw.jitkc, d the let's value.
- After (COMPILED, gfx942 shipped objects): the four edge-step configs lose 360-750 instructions (SALU -600 on the
  ring tiles), in-kernel 64-bit divisions 6 -> 0, step loop unchanged. Catalog sample (44 gfx942 vectors): SGPR
  spills -7..+6 except a loop 6 32 x 4 tile, 139 -> 259 with its step loop 291 instructions shorter. GPU proof
  staged (perf/stage/parity-resid).

### 2026-12-05  Parity: ring blocks a unit on short splits  [open]
- Evidence (proof 68781116, gfx942): host divisors in, the edge-step pairs at 0.95 / 0.88 / 0.79 / 0.88. The
  align-1 3x3 pair (one-block grid) ran 2380 waves against the original's 1180 (595 against 295 splits of an
  8320-step problem), 2x partial stores, VMEM reads 1.10x (split-start replays), reduce 20.2 against 12.6 us
  (2x reads). The other three: same grids; main kernel SALU 1.2-2.5x and VALU 1.04-1.15x executed with equal
  MFMA / LDS / VMEM, the per-step static counts close to the original's.
- Change: the ring takes 1 block a unit when 2 leaves fewer than `WRW_RING_MIN_STEPS_PER_REPLAY` (8) steps a
  split per replayed row; host test for both cases.
- Next: per-instruction traces of the three same-grid pairs (staged with the re-proof).

### 2026-12-05  Parity: the partials epilogue; the residual  [open]
- Evidence (68781507, gfx942, PC sampling of the four edge-step main kernels): realesrgan-class at the original's
  split count, 0.873 matched (kernels 66.2 + 12.9 against 61.6 + 13.5 us): the samples sat in the partials epilogue
  (per store a scalar 64-bit address re-formed, `s_lshl_b64` 12.9 %, and a branch on `direct`, 5.6 %).
- Change (k3.out): partials through one buffer resource over the block's slab (32-bit byte offsets), dw's pointer
  once a tap, the direct / partial branch once around the ring's store nest. Edge-step configs 150-770 fewer
  instructions, VGPRs unchanged.
- Residual (not fixed): on the long-split pairs (wan 3-D 0.94, hrnet n128 0.91, min/min 0.96) the extra executed
  SALU is the per-step decode (`s_mul_hi` / `s_mul` / `s_sub` / `s_cselect`: magic divisions and selects of the
  track position, once for the step loaded and once for the step multiplied); the original advances a cursor.
  Carrying the multiplied step's fields across the iteration instead did not shrink the code (LLVM keeps the
  decode for the loads) and raised SGPR spills 5-10, so it was dropped; a cursor (the original's `K3Track`)
  is the remaining change, medium effort.

### 2026-12-05  Parity: the step cursor (the original's K3Track)  [open]
- Evidence (parity-resid2 / 3, gfx942 PC sampling, long-split edge-step pairs 0.91-0.95): the extra executed SALU
  was the step decode (`s_mul_hi` / `s_mul` / `s_sub` / `s_cselect`), done twice a step (stage loaded, stage
  multiplied); the original decodes once and advances.
- Change: `modules/k3/cursor.lua`; ring.lua (loops 0, 1, 6, 7) and fma.lua (loops 3, 4) decode once a block and
  carry one cursor, advancing a copy to the loaded stage. Generic (one decode a step) and the flattened ping-pong
  (already a carry radix) are unchanged. Model check of advance against decode: exact, past the end too.
- After (COMPILED): edge-step configs -68 / -146 / -153 / 0 instructions, the hrnet ring step loop's SALU 257 -> 230
  (`s_mul_hi` 13 -> 3), SGPR spills -10 / -11 / -10 / 0. Catalog samples on six targets: SGPR spills median 0; five
  gfx950 loop 7 vectors and one gfx90a ring vector gain LLVM's unused emergency slot (20-36 B); two already-spilling
  RDNA ring tiles +24 / +35 VGPR spills. Two carried cursors (loaded and multiplied) cost more SGPRs (unused slots on
  gfx942 / gfx90a) and were dropped. The default-knob golden (loop 8) is unchanged. GPU proof staged
  (perf/stage/parity-resid4).

### 2026-12-08  gfx1250 native WMMA on loops 0 / 1 / 6 (`wmma125`)  [open]
- Source: hip kernel provider commit 4f0809f0ab9 (`conv_wrw_{f16,bf16,f32}_gfx1250` KDPs: loops 0, 1, 6 on
  `wmma125_*`).
- Change: atom `wmma125` (value, `dim` 16, `ka` 32 / 4, `kpl` 16 / 2, admission on gfx1250 for loops 0 / 1 / 6); the
  ring kernel takes the target's std.mma atom as for wmma11 / wmma12. The original's gfx1250 loop 0 / 1 / 6 configs
  transcribed with the K3 lane's rules (gen_desc.py: tile code, taps, s, sw, dw; align and wq on loop 1): 464 entries
  (two new tile codes, the 128- and 256-position pointwise ring chunks). Not transcribed: the 16 x 8 small-C tile (8
  configs; bc 8 is below the ring's 16-column atom), the 138 three-bf16 configs, loops 9-12 (DESIGN.md next steps).
  The FMA loops no longer take fp16 / bf16 on gfx1250 (a matrix atom takes them now), as on gfx11 / gfx12.
- After: `jitkc hipdnn --arch gfx1250` ships 901 UKDs (464 `wmma125`); gfx1201 unchanged at 1043. A 9-config sample
  (each loop x dtype) compiles; three spill 2-48 SGPRs to VGPR lanes, and the same vectors spill 0-44 on gfx1201
  (wmma12), so it is the tiles', with 2-4 more on gfx1250 (LLVM's gfx1250 SGPR reservations).

### 2026-12-08  gfx1250 loops 9, 11 and 12; the channels-first image-size rule  [open]
- Source: hip kernel provider commit 4f0809f0ab9 (ConvWrwSmallK.h loop 9, ConvWrwCore.h k3WrwNativeGeneric loop 11
  and k3WrwTapTiled loop 12; KDPs conv_wrw_{f16,bf16,f32}_{smallk,generic,taptiled}1250: 54 + 72 + 133 configs).
- Change:
  - loop 9 ported as `k3.smallk` (the original's 9 tiles a dtype; packed channels-last, K / G <= 4);
  - loop 11 runs as loop 8 with `taps 1` on `wmma125` (the original's 6 tiles in both layouts, flat 0 / 1, pb 1 past
    2 GiB images): loop 8 is the runtime-geometry GEMM over flattened positions already; its loads are buffer loads
    with 32-bit offsets within an image instead of the original's 64-bit scalar gathers;
  - loop 12 ported as `k3.taptiled` (11 tiles in both layouts plus the f16 64x64x32 tile; the original's `dws 2`
    needs no knob, k3.out writes dw through any strides);
  - applicability, every arch: the channels-first ring loops (0, 1, 6, 7) decline images smaller than one 16-byte
    vector (C D H W or K Z P Q < 16 / eb), as the original's ConvWrwProblem.cpp:1493. Their clamped 16-byte loads
    straddle the end of such an image; gfx1250 then reads the whole vector as zero (whole-vector range check).
  - Not ported: loop 10 (fp32 accuracy floor with fp64 partials and an fp64 reduce, 12 configs).
- After (COMPILED, LLVM 24): all 211 loop 8 / 9 / 12 gfx1250 vectors compile; no VGPR spills. SGPR spills to VGPR
  lanes on most (gfx1250's 106-SGPR budget); 9 loop-8 `wmma125` channels-first vectors (tiles 32x32x64 flat 0,
  32x64x128 and 64x128x64 flat 1) spill 21-24 SGPRs to memory (20 B scratch). Loop 12's largest LDS 170 KiB (f32
  bq 256), within gfx1250's 320 KiB (the planner clamps to the device's reported size). gfx1201 / gfx942 catalogs
  unchanged (1044 / 1130 KDP entries). Not run anywhere yet.

### 2026-12-08  E3: gfx1250 code objects against the original's  [open]
- Method (COMPILED): 11 `wmma125` configs from the original's `conv_wrw_{f16,bf16,f32}_gfx1250` KDPs (loops 0, 1, 6,
  both layouts, fr 1-7), main kernel, against the port at 76ec38686a9.
- Same in every config: WMMA kind and count a step, LDS size, `buffer_load_b128` count, dw and partial stores.
- The original's 16-bit channels-first loops 0 and 6 call an outlined `K3Tiles::store` once a step: 1328 / 608 B of
  scratch, 61 `scratch_store_b128` and 46 `scratch_load_b128` a step. The port inlines it and keeps everything in
  registers: loop 0 64x64 fr3 643 VGPRs against 417 (1 wave a SIMD against 2), 45 SGPR lane spills against 0, no scratch.
- Loop 1: the original runs two steps an iteration; the port one. On 16-bit rings the port reads the window per tap
  (`FR.shared` is CDNA-only in ring.lua), about twice the LDS bytes a step (fp16 channels-first 736 against 352 B, bf16
  channels-last 1344 against 704 B); the original shares one window read across a phase's taps on gfx1250 too. fp32
  equal a step. Next step: open the shared window read to gfx1250's 16-bit rings.
- fp32 loop 1 taps 7 align 1: 782 VGPRs against 870 (both 1 wave), VGPR spills 28 against 100, scratch 180 against
  212 B, SGPR memory spills 43 against 12. Other pairs within 30 VGPRs.
- fp32: the original merges the dw and partial stores into one site; the port keeps two (2x VMEM store count).
- Tool: the lane's E3 scripts (originals by amdclang++ with their pack's defines, the port by `jitkc compile`,
  objects compared with llvm-objdump and the code-object notes; hot loops by dominator analysis).

### 2026-12-08  gfx1250 loop 10: the fp32 accuracy floor  [open]
- Source: hip kernel provider commit 4f0809f0ab9 (ConvWrwAccurate.cpp: `ConvWrwAccurate`, `ConvWrwAccurateReduce`;
  ConvWrwProblem.cpp: admission, f64 partial sizing, the 1 GiB cap, always the reduce; KDP
  conv_wrw_f32_accurate: 3 tiles x 2 layouts x bpu 2 / 4, priorities -10000..-10011).
- Change:
  - `k3.accurate` (loop 10): a thread a (k, c) pair of one tap, f32 staged unrounded into LDS rows of bq + 1, an f64
    FMA chain in position order; a step's positions decoded once into an LDS cache; f64 partials through k3.out's
    new f64 slab (`opts.f64`), or dW rounded once at one split;
  - auxiliary `conv_wrw_reduce_accurate`: f64 partials in split order (runs of 8 loads), dW rounded once to f32,
    a thread an element in the partials' order;
  - planner: `partialBytes` 8 for loop 10 (the 1 GiB cap holds half the splits), the accurate reduce's launch,
    score below every other loop; catalog: the original's 3 tiles in both layouts (6 vectors; `bpu` not a knob, as
    for loop 9); constraint: f32, gfx1250, the original's tiles; applicability: packed x and dy of the layout;
  - tree test: compensated (Neumaier) f64 reference with per-weight sum |dy x|, the floor's bound
    (1 fp32 ulp + 2 (n + splits) 2^-53 sum |dy x|), the f64 split-order sum check, two cancelling-sum cases;
    host tests (plan, decline per field, rank, workspace) with gfx1250 as target.
- Decision (the original's validator): the tree test's f64 reference already covered the validator's relative
  check (DESIGN.md, Numerical precision); the floor's own contract was not covered by either and is now in the tree
  test's checker. The tool is not ported.
- After (COMPILED, LLVM 24, gfx1250): all 6 loop-10 vectors compile, 44-60 VGPRs, 96-106 SGPRs, no spills, no
  scratch, LDS 3008-10112 B; per step 32 / 64 `v_fmac_f64` and twice that `v_cvt_f64_f32`, 3 barriers; partials
  `buffer_store_b64`. `conv_wrw_reduce_accurate` compiles on gfx1250 / gfx942 / gfx950 / gfx1151 / gfx11-generic
  (23-38 VGPRs, no spills; goldens recorded). `jitkc hipdnn`: gfx1250 1103 -> 1109 UKDs (the 6 loop-10 vectors),
  gfx942 1129 and gfx1201 1043 unchanged. Not run anywhere yet; host gtests not built locally.

### 2026-12-08  gfx1250 the one-wave small-C tile (16 x 8)  [open]
- Source: hip kernel provider commit 4f0809f0ab9 (conv_wrw_{f16,bf16}_gfx1250: loop 6, 16 x 8 channels, one wave,
  32 positions, 3-wide filters at width stride 1 and 2, channels-first; 8 configs, bpu 2 / 4).
- Evidence: the 2026-12-08 transcription left it out as "bc 8 below the ring's 16-column atom". That was not what
  stops it: the small-C rows' N axis is the (input channel, width tap) pairs, 8 x 3 = 24 columns in two 16-column
  fragments, as on the four-wave 64 x 8 tiles the catalog already ships; the tile code 16008110032 was only missing
  from the `tile` domain. Its four vectors (f16 / bf16 x sw 1 / 2) compile on gfx1250 unchanged.
- Change: tile 16008110032 in the domain; catalog entry (f16 / bf16, loop 6, wmma125, layout 0, taps 3, s 3,
  sw 1 / 2, dw 1): the original's 8 configs as 4 vectors (bpu is the planner's: 2 blocks a unit below 512 threads).
  The tree test's small-C class cases (3-wide, width stride 1 and 2, channels-first) already admit it.
- After (COMPILED, LLVM 24, gfx1250): 153 / 180 VGPRs (sw 1 / 2), no VGPR spill or scratch, SGPR spills to VGPR
  lanes 2 / 9, LDS 7936 / 11776 B. `jitkc hipdnn`: gfx1250 1109 -> 1113 UKDs; gfx942 / gfx1201 unchanged.

### 2026-12-08  The TF32-class sibling jitkc:conv_wrw_tf32 (three-bf16)  [open]
- Source: hip kernel provider CONV_WRW_TF32 (conv_wrw_tf32.ued.json, numerical note tensor_core; KDPs
  conv_wrw_f32_x3{cdna,gfx950,gfx950b,rdna11,rdna12,gfx1250,direct}; ConvWrw.cpp ConvWrwSplit; ConvWrwProblem.cpp
  wrwLaunchFor's math 1 branch and threeBf16Pays).
- Change:
  - descriptor `conv_wrw_tf32.jitkcd.json` (same kernel): knobs dtype f32 + math bf16x3, x / y `ptr<bf16>` (the
    copies), lets / constraints / applicability conv_wrw's read as bf16 (generated; host test
    DescriptorFollowsConvWrw guards drift: no descriptor inheritance, GAPS K2-5) plus the original's admission
    (threeBf16Pays) and three constraints (loops 0 / 1 / 6; CDNA only gfx942 / gfx950; there no width-strided or
    small-C-rows vector, which that rule never admits);
  - catalog: the original's 868 three-bf16 configs of loops 0 / 1 / 6, each already a conv_wrw bf16 vector (bpu,
    xcd, dws dropped); its 16 gfx950 loop 5 configs wait for the direct loop;
  - kernel: `knob.math == "bf16x3"` gives the modules the bf16 element type and k3.out f32 dw (E.dw_dtype);
  - planner: conv_tf32_split first (x [hi | hi' | lo] pattern 24, dy [hi | lo | hi'] pattern 36, whole packed
    tensors into regions xs / ys), the main launch on 3N images, then conv_wrw's partials / reduces with f32 dw;
    at one split the main kernel writes f32 dw (the original always reduced: its direct store would have been bf16);
  - engine `jitkc:conv_wrw_tf32` registered after conv_wrw (hkp_engine.cmake: gfx942, gfx950, gfx11, gfx12,
    gfx1250); host tests (plan, one split, admission per family, drift, order); tree test runs the sibling's catalog
    on a wide and a small-C twin of each class (f32 tolerance + 3e-5 sum |dy x|).
- After (COMPILED, LLVM 24): `jitkc hipdnn` UKDs gfx942 107, gfx950 262, gfx11xx 179, gfx12 178, gfx1250 138,
  none on gfx90a / gfx908 / gfx906 / gfx10. All 138 gfx1250 vectors compile: no VGPR spill or scratch, up to 983
  VGPRs, SGPR lane spills on 41. Sample on other targets (4 a target, one per loop / layout): gfx942, gfx950,
  gfx1201, gfx1100 all compile, 45-162 VGPRs, no spills or scratch; the full set on those targets is not compiled
  here (a cluster sweep). Golden (descriptor default, gfx942 / gfx950): 208 VGPRs, 18 SGPR lane spills.
  JitkcConvWrw.cpp and the tree test pass clang -fsyntax-only. Not run on a device; host gtests not built locally.

### 2026-12-10  The width fold (patchify layers)  [open]
- Question: the gfx950 acceptance pilot lists 12 bf16 patchify backward-weights layers (4x4 stride 4 and 16x16
  stride 16 filters, 3 input channels, both layouts) that the original admits and this engine declines. Why?
- Finding: no vector serves a width stride of 4 or 16: the row loops bake the width class (`s`, `sw` in
  {0, 1, 2, 8}: applicability `S == s && stride_w == sw`) and the generic tier declines fewer than 8 input channels
  a group (`loop != 8 || cg >= 8`). The original serves them through its width fold (`widthFoldOf`): its accuracy
  runs show unit-width-stride row-loop configs (fr1s1sw1, loops 0 and 1, both layouts) on every one of the 12.
- Change: the fold ported: `wrwFoldOf` / `wrwFoldFor` (the view, on the main launch of every unit-width-stride
  row-loop vector), the staging kernel `conv_wrw_fold_x` (channels-first x into the region `folded_x`), the fold
  reduce `conv_wrw_reduce_fold` (folded partials to dw taps; true convolution reflected there), partials at every
  split count. No new knob; the catalog is unchanged (gfx950: 1,794 UKDs).
- After (COMPILED, LLVM 24): both new kernels compile for gfx1151, gfx11-generic, gfx942, gfx950 and gfx1250 with
  no spill or scratch (goldens recorded); the wrw budgets check passes (35 kernel x target). The planner, the host
  tests and the tree test pass clang -fsyntax-only. Not run on a device; host gtests not built locally.
- Coverage: channels-last 4x4 patchify (12 folded channels, not whole vectors) stays declined, as by the original
  (it serves that layer with its narrow engine).

### 2026-12-10  The direct loop (loop 5, gfx950)  [open]
- Question: the gfx950 acceptance pilot (port 261afd1a3fa) has the original's loop 5 as the autotune winner on 20 of
  117 conv_wrw graphs (16-bit channels-last 3x3, pointwise and 3-D layers, among them the worst grouped 3x3 layer
  at 0.35x); the port had no loop 5, so those graphs ran the ring or generic tiles (geomean 0.70x over the 20, 13 of
  the engine's 27 shapes below 0.8x). Port loop 5.
- Source: hip kernel provider ConvWrwDirect.h (k3WrwDirect), ConvWrwGeom.h (k3dRotation, k3dXCols, k3dLoads, the
  loop-5 LDS formula), ConvWrwProblem.cpp (directPlanFor, the LOOP_DIRECT gates), KDPs conv_wrw_{f16,bf16}_direct.
- Change:
  - kernel module `modules/k3/direct.lua` (dispatch `loop == 5` in conv_wrw.jitkc): 8 waves, rows of 16-byte DMA
    (`std.buffer` load_lds) into `ns` LDS slot arrays, XOR-rotated channel groups read by `std.lds.read_tr16`,
    16x16x32 MFMA, the filter height's dy fragments in a register ring, the 8-wave ping-pong (lds_nowait barriers,
    `sched.prio`), exact vmcnt waits, a persistent walk over (tile, item) units (cells or a stream, XCD order),
    waves_q item sums through LDS, results through k3.out (partials, or dw at one split), zeros into a stream
    tile's slots past its pieces;
  - descriptor: `loop` 5, `wq` 1, knob `ns` (0 / 3 / 4; 0 off loop 5); lets `l5cols`, `l5loads`, `l5lds`,
    `l5tiles`; threads 512, LDS, steps and the 1-D grid of loop 5; five constraints (the original's tiles, filter
    classes and ring slots, its load limits) and two applicability rows (packed channels-last, channel counts in
    whole 8-element vectors, filter width / dilation and rows baked, unit strides and height dilation, padding above
    within R - 1, 32-bit planes, the walk's params); the catalog adds the original's 40 configs a 16-bit type. The
    TF32-class descriptor follows (knob `ns` 0 only, its loops unchanged; host drift check);
  - planner: `wrwDirectPlan` (the original's directPlanFor, one workgroup a cell) and the loop-5 branch of
    wrwPlanShape; `segs` / `segrows` / `tlen` / `tlong` / `sps` carry the walk (no new kernel argument).
  - zero-padded products: x row h meets dy row h + ph - r only where the reference has that product (h in the
    segment or a padding row, the dy row inside the output; one uniform branch a filter row and step), dy is read
    where the depth tap is padding, and a plane's last segment walks its bottom padding rows. The original
    multiplies the segment's whole ring and stops at the last input row, so its non-finite pattern differs from
    PyTorch's at the row edges.
- After (COMPILED, LLVM 24, gfx950): all 80 catalog vectors compile with no VGPR spill and no scratch: 38-256
  VGPRs (3x3 wq 2 tiles 64 x 64 and 32 x 128: 256), no AGPRs, SGPR lane spills 90-114, all outside the step loop
  (new gfx950 budget row in conv_wrw.test.json), LDS 24-117 KiB. ISA of the 32 x 32 wq 2 3x3 vector's step loop
  (3 steps unrolled, lcm(ns, R)): 27 MFMAs, 24 ds_read_b64_tr_b16, 6 DMA loads, vmcnt waits at the ring's keep
  count only (no vmcnt(0) in the loop), no lane spill moves. `jitkc hipdnn`: gfx950 1874 UKDs (1794 before), gfx942
  1129, gfx1151 / gfx11-generic 1043, gfx1250 1113 unchanged; the TF32-class sibling unchanged. Goldens: only the
  knob listing in the unsupported targets' messages changes (the new `ns` knob). Provider sources pass clang
  -fsyntax-only. Not run on a device; host gtests not built locally.
- Decision: open until measured on gfx950 (matched pairs against the original on its loop-5 winners; ablate `ns`
  3 / 4 and the per-row multiply masks).
- Follow-ups: the original's x3direct (TF32-class loop 5) configs; the DMA ring (loop 2).

### 2026-12-10  Direct loop (5): one row-loop count for the waves_q items of a step  [open]
- Finding (integration run 12, gfx950): the tree test's width-fold case "3x4 s1x2 padding 1, NHWC" failed on the
  three `wq 2` 3x3 direct-loop vectors (errors 5.6-8.3; two not repeatable, dw not the fixed-order sum of the
  partials); the `wq 1` vectors passed. The folded problem is an ordinary unfolded one (16 / 32 channels, 8 rows, 6
  columns, 3x3, padding 1): one 32-column block, so the two items of a step are the plane's two row segments.
- Root cause: with waves_q the WQ items of a step run side by side and share every workgroup barrier, but each item
  took its own row-loop count ((h1 - h0) + R - 1, plus the bottom padding rows in the last segment): 6 and 7 here,
  2 and 3 trips of the 3-step unrolled loop, so the items' waves met different barriers. The original takes one count
  for all (segRows + R - 1). The catalog's class cases have two column blocks a row segment (equal counts), so only
  this shape showed it; a hipDNN graph of one column block, two segments of different trip counts and a `wq 2`
  vector reaches it (the width fold itself never runs the direct loop: `wrwFoldFor`).
- Fix: at WQ > 1 every item runs segRows + R - 1 + the bottom padding rows; iterations past an item's own rows add
  nothing (x rows outside the segment are not loaded; rows past the padding have no dy row in the output). One item
  a step keeps its own count. The count is formed once a workgroup (opaque): formed in the item loop it added 10 SGPR
  lane spills on the 32 x 128 tile.
- Tests: the fold test runs the planner's fold vectors (loop 5 left out, as `wrwFoldFor`); every direct-loop class
  gains "one column block, uneven segments" (16 / 32 channels, 6 columns, 8 rows at 3 filter rows, 13 at one).
- After (COMPILED, gfx950): all 80 direct-loop vectors, no VGPR spill or scratch, 38-256 VGPRs, SGPR lane spills
  90-116 (budget 120), none in the step loop; goldens unchanged. GPU: staged (the kernel tree test on gfx950).

### 2026-12-11  Partials epilogue: a scalar slab descriptor (no waterfall loops)  [keep]
- Question: in the gfx950 re-run (e467033c0cf) the TF32-class ring's matched pair ran 0.81 on a 40 x 40 layer and
  0.98 on a 200 x 200 layer of the same config, and several 16-bit channels-first ring shapes with short splits ran
  0.74-0.89. Why is the gap larger when the splits are shorter?
- Evidence (the run's own code objects, conv_wrw_tf32 128 x 64 x 64 align-1 ring, gfx950): each of the epilogue's
  144 partial stores sat in a `v_readfirstlane` waterfall loop (4 readfirstlanes, 2 64-bit compares, saveexec, store,
  xor, branch): 589 `v_readfirstlane`, 7,051 instructions. The original stores the same 144 with no loop. The
  epilogue runs once a block, so its weight grows as the splits get shorter: 31 steps a split on the 40 x 40 layer,
  606 on the 200 x 200 one.
- Root cause: k3.out's slab resource is built from `partial + outBase`, and `outBase` uses K / G and C / G. LLVM
  expands those 32-bit divisions into VALU code, so the base and the descriptor sat in VGPRs and LLVM wrapped every
  buffer store in a waterfall loop.
- Change: the slab's base pointer and size pass through `jitkc.uniform` (k3.out).
- After (COMPILED, LLVM 24): the gfx950 three-tap ring vectors drop to 16 `v_readfirstlane`. TF32-class 128 x 64 x 64
  align 1: 7,051 to 5,176 instructions; bf16 64 x 64 x 32 align 0 / 1: 7,644 to 5,769 and 6,997 to 5,122; f16
  128 x 64 x 32 dilation 12: 7,280 to 5,405; bf16 channels-last layout 2: 6,927 to 5,052. VGPRs and SGPR spills are
  unchanged and the step loop is identical. On gfx942 the 16-bit ring had no waterfall: its step loop is identical,
  with VGPRs 208 to 213 (2 waves either way) and SGPR lane spills 18 to 12. gfx1201 (wmma12 ring), the two-tap
  stride-2 ring and the loop 5 / 6 / 8 vectors are unchanged. Golden: only the TF32-class default vector changes
  (gfx942 / gfx950).
- Decision: keep. GPU proof staged (the TF32-class matched pair and the short-split ring shapes).
- KB: `kb/language/pitfalls.md` row 43.

### 2026-12-11  Small-C rows on two-wave tiles: 4 blocks a unit  [keep]
- Question: the gfx950 re-run's 7 worst conv_wrw shapes (0.53-0.76) are channels-first depthwise layers on the
  small-C rows (loop 6), 32 x 4 tile, 2 x 1 waves. Codegen or plan?
- Evidence: matched pairs of that config have equal resources on both sides (VGPRs 67 / 78, occupancy 6 both), and the
  base's winner is its `b4` copy on all 7. The one matched row whose base config is `b2` (same tile) runs 1.01. The
  planner gave these tiles 2 blocks a unit (`rowBlocksPerUnit`: 2 below 512 threads). The original ships loop 6 at 2
  and 4 and autotunes; on gfx950 it picked 4 on every graph whose winner was a two-wave tile, and on gfx942 4 on
  60 of 114. A depthwise grid is a few hundred blocks of 2 waves, so 2 a unit leaves 4 waves a CU and half the
  splits.
- Change: loop 6 on 64-lane tiles of at most 2 waves plans 4 blocks a unit (`WRW_SMALLC_SMALL_TILE_BLOCKS_PER_UNIT`).
  Four-wave tiles keep 2; wave32 targets (RDNA, gfx1250) keep the rule they had. Host test: the depthwise case
  plans 4 on the 2-wave tile and 2 on the 4-wave tile.
- Engine purpose (coverage-aware decision): depthwise layers belong to the VALU engines, which run these layers
  10-20x faster than either side here (gfx950: 138-454 us against 1,324-4,390 us), so the fix changes no served
  graph. It still matters for the grouped and 3-D depthwise classes with small C / G and for the matched
  comparison, and it costs no code.
- Not changed: the ring's two-wave tiles (one gfx950 shape, a stride-2 3x3 at 0.74, where the base's winner is
  its 4-block copy; the original ships the ring at 1 and 2 elsewhere, so the evidence is one graph).

### 2026-12-11  Direct loop (5): one branch for an interior step's multiplies  [open]
- Question: the gfx950 re-run has loop-5 shapes 0.81-0.95 on the same config both sides (a grouped 3x3 channels-last
  layer at 0.81, 3x3 and pointwise channels-last layers 0.87-0.95). What differs in the step loop?
- Evidence (COMPILED, LLVM 24, gfx950; f16 32 x 32 `wq 2` 3x3 vector against the original compiled with its pack's
  defines): the original's innermost loop (3 steps) has 27 MFMAs, 91 SALU and 7 branches; the port's has 153 SALU
  per 18 MFMAs of the loop body and 16 branches. Per step the port tests each filter row (`xOk` and the dy row in
  the output) with its own scalar compares and branch, so the 9 MFMAs of a 3x3 step come in three groups of three
  between compare-and-branch blocks; the original multiplies all rows of the ring unconditionally (it does not take
  PyTorch's zero-padded products at the row edges).
- Change: at R > 1, a step whose x row is in the segment and whose every dy row is inside the output (all but the
  first and last R - 1 rows of a segment) multiplies all R rows behind one uniform branch; other steps keep the
  per-row tests. R = 1 is unchanged. Same products, same NaN / Inf pattern.
- After (COMPILED, gfx950): interior path of the 3x3 step: one branch and 15 SALU, then the 9 MFMAs (LLVM shares
  the last row's 3 with the edge path through one `s_branch`), against 3 branches and about 26 SALU. All 12
  three-row loop-5 vectors: VGPRs unchanged, SGPR lane spills unchanged or lower (114 -> 107, 116 -> 111), no VGPR
  spill or scratch, 6-113 more instructions (the duplicated multiply). The 20-vector sample of one-row vectors:
  VGPRs and spills unchanged.
- Decision: open until measured (the staged gfx950 job's loop-5 shapes). Whether this is all of the loop-5 gap is
  not known; the row loop around the step also carries 13 SGPR lane reloads the original does not have (SGPR lane
  spills 90-116 on loop 5).

### 2026-12-11  The TF32-class sibling's direct-loop configs (loop 5)  [open]
- Question: conv_wrw_tf32 ran 0.962 (engine) and 0.90 (matched) in the gfx950 re-run; the original's 16
  `conv_wrw_f32_x3direct` configs were never ported (the sibling's catalog stopped at loops 0, 1 and 6).
- Source: hip kernel provider KDP `conv_wrw_f32_x3direct` (16 configs: 128 x 64 and 64 x 128 one item a step on
  3x3, 1x1 at `ns` 3 / 4, 1x7 at width dilation 1 / 3 / 5; 32 x 64 one item and 32 x 32 two items on 1x11 at
  width dilation 1 / 3 / 5; bpu 1), its build_x3 rule (the first two tiles of each bf16 class).
- Change: conv_wrw_tf32's knob domains take loop 5, `wq` 1 / 2, `ns` 3 / 4, `xcd` 1 and the two missing tiles;
  its loop constraint admits loop 5; the 16 configs join the catalog. The kernel needs nothing new: the sibling's
  modules already see bf16 elements and k3.out writes f32 dW (`E.dw_dtype`), and the planner's direct branch plans
  on the tripled batch. Budget row for gfx950 (SGPR lane spills, as conv_wrw's loop 5). The tree test's
  three-bf16 admission check takes the direct loop's own pieces (`sps`, as its launches do); its wide twins (256
  input channels, depth taps up to 9 or more) reach every class. Host test: a gfx950 channels-last f32 3x3 layer is
  served; channels-first, gfx942 and 64 input channels are not.
- After (COMPILED, LLVM 24, gfx950): all 16 vectors compile, 60-234 VGPRs, no VGPR spill or scratch, SGPR lane
  spills 93-110, LDS 27-95 KiB. `jitkc hipdnn` (gfx950, gfx942, gfx1201, gfx1250): 594 UKDs, 16 of them loop 5.
- Coverage: the admission (`threeBf16Pays`: 9 taps or more, 128 / 64 channels a group on gfx950) leaves the
  direct loop the 3x3 class and 3-D filters; the 1x1 / 1x7 / 1x11 configs serve only 3-D filters of 9 taps or more,
  as the original's.
- Decision: open until measured (the TF32-class NHWC 3x3 shapes of the staged gfx950 job). The base's winners on
  those shapes were its ring, not its direct loop, so the expected gain is the autotuner's wider choice.

### 2026-12-14  TF32-class ring on CDNA: one block a unit  [done: host; speed pending A/B]
- Question (gfx950 acceptance 4e216bfdee2): conv_wrw_tf32 runs 0.969 usage-weighted; its heaviest graph, a 16-image
  256-channel 3x3 layer on 40 x 40, 0.821 at engine level and 0.81-0.83 matched on the original's config.
- Evidence: the original's three-bf16 catalog (gen_conv_wrw.py build_x3) takes the first bf16 copy of each tile,
  which for the CDNA ring is `bpu 1` (with_bpu gives 1 then 2), so it ships and runs every three-bf16 ring at 1 block
  a unit. The port's ring rule gave 2: on that layer (3 x 16 images, 2016 steps, the 128 x 64 x 64 tile's 8 blocks,
  256 units) 63 splits of 32 steps against the original's 32 of 63. The 8-wave tile at 243 VGPRs holds one block a
  CU, so the second block a unit adds a round instead of resident waves: the same main-kernel step time with twice
  the partial slabs written and read back by the reduce (2.4 MB a split).
- Change (planner): the TF32-class sibling's row ring on mfma atoms plans `WRW_TF32_RING_BLOCKS_PER_UNIT` (1). WMMA
  targets keep the ring rule. Host test: MatrixCoreRingTakesOneBlockAUnit.
- After: the plan above is 32 splits of 63 steps. Speed pending the gfx950 port-vs-port A/B.

### 2026-12-14  Ring 3x3 rows: reading the next k-atom's window ahead  [rejected: measured neutral]
- Question (gfx950 acceptance 4e216bfdee2): the 16-bit channels-first ring on 64 x 64 x 32 tiles runs 0.83-0.95x on
  the same config both sides, 0.779 on a 1280-channel 96 x 96 layer. The step loops' static counts match.
- Hypothesis (the run's own code objects, job 68843343): the port's interior step read k-atom 1's x window after
  k-atom 0's 9 MFMAs, behind a second `lgkmcnt(0)`, where the original reads both windows and then issues its 18
  MFMAs.
- Tried (e5bf5cd6902): `k3.ring` read the next window before the current multiplies on the 3x3 one-fragment ring rows
  (accumulators 129-144 VGPRs, two windows a step); the ISA then matched the original's order, VGPRs +4..+14, no
  spills. Ungated it spilled or crossed occupancy steps on wider tiles.
- Measured (gfx950 port-vs-port A/B 68863129, same node, 5 s matched): 1280-channel 96 x 96 1.004x, 512-channel
  96 x 96 1.008x, 3-D 4 x 82 x 82 0.998x; engine level 0.997-1.009x on the class. Neutral: the exposed LDS wait is
  hidden by the second wave a SIMD, and the gap to the original is elsewhere.
- Decision: reverted (no gain for 8 VGPRs). The 16-bit ring gap stays open.

### 2026-12-14  TF32-class ring: one block a unit on 8-wave tiles only  [done: measured]
- Measured (gfx950 port-vs-port A/B 68863129 of e9c6ab0dc58, one block a unit on every CDNA TF32-class ring): the
  8-wave 128 x 64 x 64 tile gained 1.15x matched / 1.16x engine on the 40 x 40 layer, 1.05x on a 200 x 200 and a
  3-D 40^3 layer; the 4-wave 64 x 64 x 32 tile lost 0.73x on a 512-channel 19 x 19 layer and 0.71x on a 3-D 32^3
  layer (spreads under 1%). Those tiles hold two blocks a CU (213-227 VGPRs), so 1 a unit left half the slots empty.
- Change (planner): 1 a unit only on tiles of 512 threads or more (one block a CU); 4-wave tiles keep the ring rule
  of 2. The original ships 1 for both, so on the 4-wave tiles the port departs from it (it ran 1.2x the original's
  time on the 19 x 19 layer in the acceptance run with 2). Host test covers both tile sizes.

### 2026-12-15  gfx12 16-bit WMMA: the alternating accumulation sign (k3.alt)  [done: host + compiles; gfx1201 run staged]
- Found (gfx1201 wide acceptance at 2b6847bfef0): bf16 wrw failed 44 of 651 config runs (ratio 1.01-6.76), the
  three-bf16 sibling 28 of 126 (up to 20.3), a 2^26-position f16 layer 1.11; the original fails the same graphs.
  Every worst element over 0.6 of the bound lies below the exact sum (port 56/56 bf16, 39/39 three-bf16; original
  61/61, 38/38); at 2^18 positions or more, 100% of f16 / bf16 / three-bf16 worst elements lie below (gfx942: about
  half). Error grows linearly with the positions (a 3x3 layer, 8x the positions: 11.6x the error). Cause: gfx12's
  16-bit WMMA rounds toward -inf (the direct engine's DESIGN.md has the probe), not split or reduction order.
- Change: k3.alt in loops 0, 1, 6, 7 and 8 on gfx12 16-bit WMMA tiles (DESIGN.md, Numerical precision). Test: the
  three-bf16 sibling gains a long-reduction twin a class whose dw must lie below and above the reference about
  equally often (fails one-sided without the change on gfx12).
- Compiles (gfx1201, jitkc compile JSON and the shipped code object): the failing configs keep their VGPRs and stay
  spill-free; each accumulator's first WMMA a step carries the C negate (`neg_lo:[0,0,1]`). Shipped catalog sample
  (286 wmma12 vectors of both kernels, 12 a loop and dtype of conv_wrw, every three-bf16 one): no new VGPR spill or
  scratch on a spill-free vector; two already-spilling ring tiles +2 / +3 VGPR spills; VGPRs -20..+15 (VGPR-limited
  waves at 1536 VGPRs a SIMD: 22 up, 4 down; whether LDS keeps residency below both counts on those 4 is
  not yet measured). Flipping the x window
  fragments instead cost a spill on the widest ring tile and an occupancy step on 16-tap rows: rejected.
  gfx942 / gfx950 / gfx11 / gfx1250 goldens unchanged.

### 2026-12-15  Generic loop: channel vectors ignore the strides of unit axes  [done: host; speed pending A/B]
- Symptom (gfx942 acceptance, 2b6847bfef0): a 16-bit pointwise layer on 1 x 1 images (128 images, 64 -> 1536
  channels, channels-first) ran 0.64x of the original (21.2 against 13.5 us). The original's winner is its
  channels-last flat ping-pong tile (`flatpp`, 14.0 us forced); the port's twin of it was not admitted ("Engine id
  is not applicable"), so the port ran a channels-first 128 x 64 tile.
- Cause: the descriptor's channel-vector term for loop 8 required every stride of x and dy to be whole vectors,
  including the spatial strides of axes of extent 1. A channels-first tensor of 1 x 1 images has spatial strides 1,
  so it failed; in memory it is channels-last (unit channel stride, images C apart). The original's vector-channels
  test (`ConvWrwProblem.cpp`) skips axes of extent 1. The loop-8 kernels address every axis as coordinate x stride,
  so a unit axis's stride is never stepped.
- Change (`conv_wrw.jitkcd.json`, `conv_wrw_tf32.jitkcd.json`): each stride term of the loop-8 layout gate holds
  only where its axis is past 1 (`(H == 1 || x_sh % v16 == 0)` and so on). Code objects unchanged.
- Host test `ChannelVectorsIgnoreStridesOfUnitAxes`: the flat ping-pong tile serves the 1 x 1 channels-first graph
  on gfx942, not a channels-first 1 x 4 row (its width stride 1 is stepped), and serves the same row channels-last.
