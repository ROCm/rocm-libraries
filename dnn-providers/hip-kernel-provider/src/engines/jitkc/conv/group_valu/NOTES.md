# conv_group_valu notes

Design: [DESIGN.md](DESIGN.md) (the engine family's design doc; this file is the dated journal).

## Scope and members

- Operation: grouped convolution forward (`conv_group_valu_fwd`) and backward data (`conv_group_valu_bwd`), f32 /
  f16 / bf16, NCHW-family with the width packed or channels-last with the channels packed, 1-D to 3-D, any groups the
  tile divides, both conv modes. f32 sums, one rounding at the store.
- Member kernels: `src/engines/jitkc/conv/group_valu/kernels/conv_group_valu/conv_group_valu.jitkc`, shared by the two descriptors; two stages
  (`stage` knob): `prepare` writes the fp32 prepared filter into a workspace, `main` convolves. Port of the hip kernel
  provider's CONV_GROUP_VALU_FWD / _BWD (`ConvGroupValu.cpp`, conv branch 59049d015af).
- Targets: every jitkc target (VALU only). Wave64 gfx9 takes the halo through DPP `wave_shr:1` / `wave_shl:1`, wave32
  through `ds_bpermute`.
- KB pages relied on: `kb/language/reference.md` (intrinsics, `jitkc.buffer`, iter_args, if results),
  `kb/language/pitfalls.md` (29: locals named like params; 33: uniform if with accumulator results),
  `kb/language/descriptor.md` (lets, `hipdnn.catalog`, `metadata_knobs`).

## Findings

- Two descriptors can share one kernel file only without a `kernel:` header line: the loader requires the header to
  equal the descriptor's name. Scope: every jitkc kernel tree. VERIFIED(jitkc check). Evidence: journal 2026-12-02
  "one kernel file, two descriptors".

- Resources match the HIP original's on gfx942 (LLVM 24, TheRock 10.3.0a20261121): every shipped config compiles with
  no VGPR spill and no scratch on gfx942 and gfx1201 (408 vectors each); main stage 106 SGPRs with 0-91 SGPR spills to
  VGPR lanes (HIP: 106 SGPRs, 5-207 spills on the configs compared); VGPRs within 1 of HIP on the compared configs
  (f32 NCHW 3x3 k4c2p8: 72 vs 73; f16 NHWC 3x3 k8c2p4: 77 vs 78; f16 NHWC 3x3x3 s2 k4c2p4: 78 vs 78). Scope: gfx942,
  shipped tiles. VERIFIED(compiler). Evidence: journal 2026-12-03 "LICM of per-(row, column) offsets".
- A loop-invariant offset written per (filter row, column) gets hoisted by LICM into one register per pair: NHWC 3x3x3
  rose to 142 VGPRs until the offset was split into a per-row part (selected to out of range) plus a per-column part.
  Scope: any kernel with taps x columns of invariant addresses in its reduction loop. VERIFIED(compiler).
- The prepared filter's scalar loads merge into s_load_dwordx8 / x16 only from one base pointer with constant offsets;
  `wt[base + k]` with a device `base` sign-extends each index and leaves single-dword loads. Scope: every jitkc kernel
  reading uniform tables. VERIFIED(compiler).

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Lanes along the output row, neighbour-lane halo | each input element loaded once a row and channel; PL + RH halo values a lane per channel-row through DPP / bpermute; kb·p FMAs per input value and filter column | narrow groups (4 to 56 channels) where a GEMM tile stays mostly empty | `conv_group_valu.jitkc` (`p`, `kb`, `cb`) | shipped | hip kernel provider `ConvGroupValu.cpp`; `conv/docs/engines/GROUP_VALU.md` |
| Prepared fp32 filter, wave-uniform scalar loads | one prepare pass of G·ko·ci·taps floats; the main stage reads kb·fs floats a channel-row through `s_load` | always (both directions) | `stage = prepare`, param `wt` (`ptr<f32,constant>`) | shipped | same |
| Width upsampling at compile time (bwd) | taps that read inserted zeros are not emitted; p a multiple of the stride | bwd at width stride 2 | `sw` with `direction = bwd` | shipped | same |
| Height / depth phase order and wave-uniform row skip | rows of one phase together; a filter row no lane reads is skipped (ballot) | bwd, every height / depth stride (runtime check; the identity at stride 1) | `UPROWS` (always on in bwd) | shipped | same |

## Decision journal

### 2026-12-02  one kernel file, two descriptors  [decided]
- Hypothesis: fwd and bwd share every line but the roles, so one kernel file serves both descriptors; the prepare
  stage rides in the same descriptor (a `stage` knob) because an auxiliary descriptor does not ship with the engine's
  bundle yet.
- Source: model reasoning; the HIP original compiles both entry points from one source.
- Bound: n/a (structure).
- Scope: both directions, every target.
- Before: n/a.
- Change: `conv_group_valu.jitkc` without a `kernel:` header; `conv_group_valu_{fwd,bwd}.jitkcd.json` name it.
- After: `jitkc check` loads both; `jitkc hipdnn` bundles the kernel file and its std modules with each descriptor
  (210 + 198 UKDs, the shipped 408).
- Decision: keep, because it needs no shipping change and keeps one source.
- Follow-ups: drop the `stage` knob for an auxiliary descriptor once auxiliary descriptors ship with an engine.
- KB used: `kb/language/kernel-file.md`, `kb/language/descriptor.md` (§hipdnn).

### 2026-12-02  planner-derived knobs stay baked  [open]
- Hypothesis: the load/store widths (vbx, vby), the ragged-width variants (ragged, colmask) and height/depth
  upsampling (uprows) earn their bake: wide loads are the NCHW row's bandwidth; the ragged selects cost about OWN
  selects per channel-row against kb·p·fs FMAs.
- Source: the HIP original bakes all five per problem (HIPRTC defines).
- Bound: VALU FMA for the shipped tiles (memory per FMA is low: one load per kb·p·fs FMAs per element).
- Scope: every tile.
- Before: to measure (matched-config A/B against the forced-runtime forms on gfx942).
- Change: none yet.
- After: pending.
- Decision: open.
- Follow-ups: ablate ragged/colmask and uprows on the GPU cluster.
- KB used: none (ad hoc).

### 2026-12-03  LICM of per-(row, column) offsets  [decided]
- Hypothesis: the NHWC 3x3x3 vectors' 142 VGPRs (HIP: 78) come from loop-invariant per-(filter row, column) offsets and
  masks that LICM hoists out of the channel loop (9 rows x 8 columns).
- Source: model reasoning from the ISA (no spill, VGPRs grow with taps x columns, only in NHWC where each column has
  its own load).
- Bound: occupancy (142 VGPRs: 3 waves on gfx942).
- Scope: NHWC, every target.
- Before: f16 NHWC 3x3x3 s2 k4c2p4: 142 VGPRs, 220 SGPR spills (gfx942).
- Change: the load offset is select(row inside, channel offset + row base, out of range) + column offset; a column
  past the row is zeroed after the load. Also tried: no filter-row skip (206 VGPRs) and the HIP divergent branch around
  the FMAs (140 VGPRs): neither is the cause.
- After: 78 VGPRs, 91 SGPR spills; f32 54-66, every NHWC vector of the tile at or below HIP.
- Decision: keep, because the mechanism is confirmed by the change alone.
- Follow-ups: pitfalls.md candidate (loop-invariant address products in unrolled tap loops).
- KB used: `kb/language/pitfalls.md` (33, ruled out).

### 2026-12-03  ablation of the planner-derived knobs  [decided]
- Hypothesis: vbx / vby / ragged / colmask (wide loads and edge handling) earn their bake; uprows (bwd height/depth
  upsampling) might not, since its cost is a per-row division and test against kb·p·fs FMAs a channel-row.
- Source: the HIP original bakes all five; the earlier entry "planner-derived knobs stay baked".
- Bound: VALU FMA (shipped tiles).
- Scope: fwd and bwd, f32, gfx942 (MI325X); grouped 4 and 8 channels a group 3x3 (56x56, 28x28, stride 2), 3x3x3
  8x28x28, NHWC. Bench `hipdnn/tests/bench_conv_group_valu.cpp`: time against the planner's form, medians of 5 rounds of
  20 launches, variants interleaved.
- Before: the planner's form (1.00x).
- Change: none (measurement); each knob forced to its generic value.
- After: element loads (ragged + colmask on, vbx = vby = 0) cost fwd 1.56x / 1.23x / 1.25x (s2) / 1.12x (3-D);
  bwd 1.57x / 1.31x (s2) / 1.10x (3-D). NHWC all-on 1.00x. uprows on at stride 1: 0.97x (4 channels 56x56),
  1.04x (3-D), within noise.
- Decision: keep vbx / vby / ragged / colmask, because they are 10 to 57 percent. Drop the uprows knob, because its
  bake is within noise: bwd always takes the phase-ordered rows and the runtime stride check (the identity at
  stride 1). The stride-1 form uses 94 VGPRs against 104 with the old off form (gfx942 f32 NCHW kb8 p8 3x3), and
  the catalog UKDs serve strided bwd without a knob.
- Follow-ups: none.
- KB used: none (ad hoc).

### 2026-12-04  FMA contraction parity with the HIP original  [decided]
- Hypothesis: HIP compiles with `-ffp-contract=fast-honor-pragmas` and jitkc contracts only inside
  `jitkc.fast_math("contract", ...)`, so a product and sum written apart would round twice here.
- Source: LANE-RULES (FMA contraction parity, 2026-12-04).
- Bound: VALU FMA.
- Scope: fwd and bwd, gfx942, f32 NCHW kb4 cb2 p8 nw4 3x3 (bwd at the HIP original's UPROWS form).
- Before: the hot loop calls `jitkc.fma` explicitly, as the original calls `__builtin_fmaf`.
- Change: none.
- After: scalar-FMA equivalents (v_pk_fma_f32 counted as two): fwd 576 / 576, bwd 576 / 576 (HIP / jitkc);
  no v_mul_f32 or v_add_f32 in either side's loops.
- Decision: keep, because the FMA work matches and no product is left uncontracted.
- Follow-ups: none.
- KB used: none (ad hoc).

### 2026-12-04  gfx942 acceptance (68743223) and the NHWC slowdowns  [in progress]
- Hypothesis: the NHWC shapes below the HIP engine come from how the port issues its channel loads, not from the
  instruction stream (same buffer loads, FMAs and halo moves on the matched configs).
- Source: acceptance 68743223 (port c72fda4dcff), gfx942 MI325X; matched configs and code objects from the run.
- Bound: memory (strided per-lane channel loads, a pixel apart).
- Scope: fwd/bwd/wrw, every dtype, NHWC; internal real-model corpus.
- Before: NCHW 1.04-1.25x geomean; NHWC 0.71-1.02x fwd/bwd, 0.90-0.97x wrw (2-D). fwd/bwd NHWC by lanes inside
  the row: 60-80% of the lanes 0.77x (148 shapes), all lanes 1.06x (237). f32 fwd 3x3x3 matched 0.27-0.40x (the
  port's hot loop has no spills, the HIP engine's spills SGPRs to lanes in its loop).
- Correctness: the 383 "failing" config runs were knob tuples no UKD serving the graph has (plugin "no kernel
  satisfying the requested knob setting"); the current report counts them as not admitted. 0 wrong results, 0
  non-finite, every output deterministic.
- Change: (1) lanes past the row take the out-of-range row offset (83c3ff3e8e8). A per-column out-of-range
  offset made LLVM keep the buffer resource in VGPRs and wrap each load in a waterfall loop (seen in the ISA,
  80 s_and_saveexec); folding the lane mask into the row's select keeps the resource in SGPRs. (2) The gfx9
  buffer resource word is the HIP engine's 0x00020000 (27f0fc292dd); the K7 lane saw 10-33% more TCP->TCC read
  requests with the target's 0x00027000 on equal loads.
- After: pending the next acceptance run (staged with PROFILE=1).
- Decision: pending.
- Follow-ups: NHWC full-row dword-load shapes below 0.8x (16-bit 2-D fwd/bwd, some wrw) and NCHW/1x1 wrw below
  0.8x: counters on the matched configs.
- KB used: none (ad hoc).

### 2026-12-08  gfx1250: dot2 without v_dot2_f32_f16; no occupancy pad  [open]
- Source: hip kernel provider commit 4f0809f0ab9 (`ConvPackedMath.h` `k1Dot2`: two fp32 FMAs where gfx1250 lacks
  `v_dot2_f32_f16`; grouped VALU kept its tile families on gfx1250 with native buffer flags).
- Before: the WRW `dot2` configs (f16 NCHW) failed to compile on gfx1250 (jitkc refuses `llvm.amdgcn.fdot2` there);
  `occupancy_pad` (keyed on `is_cdna`) reserved up to 320 KiB a workgroup on gfx1250.
- Change: `fdot2` lowers to two fp32 FMAs in element order where `std.target` says `has_fdot2` is false (the
  original's form); `occupancy_pad` applies to wave64 CDNA only. Other targets' code objects are unchanged.
- After: a 6-config WRW sample (dot2 included) compiles for gfx1250 with no spills. Buffer flags: jitkc's gfx1250
  resource equals the original's (kb/gpu/gfx1250.md).

### 2026-12-09  packed f32 FMA pairs, no longer left to the SLP vectorizer  [in progress]
- Hypothesis: the second O3 jitkc dropped (pipeline o3x1) had packed more FMA pairs into `v_pk_fma_f32`; without it
  the gfx90a WRW timing fell 8% (A/B 68821814, 22 of 24 graphs with the same winner).
- Source: the o3x1 A/B and the code objects of its winners (llvm-objdump of the shipped objects, old and new pipeline).
- Bound: VALU issue (FMA) in the main loop.
- Scope: fwd, bwd, wrw (`pass`, `ring`); gfx90a, gfx942, gfx950, gfx1250 (`target.has_packed_fp32`).
- Before: gfx90a WRW bf16 NCHW cb4 kb4 p8 nw4 at its runtime overlay (vbx = vby = 16): o3x2 915 FMA instructions
  (237 packed), o3x1 1010 (142 packed), for 1152 FMAs; 1380 / 1440 loop VALU; 274+18 / 280+24 VGPR+AGPR.
- Change: neighbouring `k` accumulators share x, so each pair is one `vec<f32,2>` `jitkc.fma` on those targets.
- After: 576 `v_pk_fma_f32`, 876 loop VALU, 254 VGPRs and no AGPRs on gfx90a (gfx942 the same loop); gfx908,
  gfx1151 and the other targets byte-identical. Register sweep over the shipped `kb >= 2` tiles on gfx90a / gfx942 /
  gfx950 (3132 compiles): no VGPR spill or scratch; occupancy and SGPR-spill changes in DESIGN.md (Packed f32 FMA).
- Decision: pair everywhere; the gfx90a / gfx942 A/B decides whether the `ring` form keeps it.
- Follow-ups: the A/B, with the `ring` winners, the f32 NHWC cb4 kb4 p8 `pass` tiles and a bwd f16 NHWC kb4 cb4 p4
  tile whose SGPR spills rose.
- KB used: `kb/language/reference.md` (Targets: `has_packed_fp32`).

### 2026-12-11  fused epilogue valid predicate  [fixed]
- The forward main kernel called the epilogue hook with no valid predicate, so a column past the row or a row past
  the block's end (n may be N there) read the chain's tensor operands at unchecked offsets: the store was masked,
  the operand read was not. The hook now takes the store's predicate (`ok` and the column inside the row); a
  masked lane reads element 0.
- Unfused code objects unchanged. Fused (bias + strided residual + relu, f16 kb 4 p 8, gfx950): 75-77 to 99-101
  VGPRs (the per-lane guard), SGPR spills to VGPR lanes 1-32 to 7-22, none to memory.
- The engine had claimed fusion with no fused test of any kind; the kernel tree, a provider device test and the
  `ConvolutionFwdPointwise` integration bundle now cover it.

### 2026-12-15  16-bit c4k4p8 channels-last 3x3: one filter row's loads at a time  [open: gfx942 A/B]
- Symptom (gfx942 acceptance, 2b6847bfef0): bf16 channels-last 3x3 layers of 512 channels on 96^2 to 384^2 images
  (1-8 images) ran 0.53-0.77x of the original, the same tile (c4k4p8 nw4) on both sides; forced steady state
  46.3 against 24.3 ms (256^2, one image).
- Cause (the run's code objects): the port's pass hoists all 32 loads (dy and the three filter rows' x) to its
  top, then `vmcnt(0)` and 852 VALU; the original issues dy and filter row 0, waits, multiplies, then row 1's
  loads, then row 2's (waits countdown at each). Its loop has more VALU (1505 against 978 an iteration) and more
  waits (30 against 6), and runs 1.9x faster. Both plans are reserved to one wave a SIMD (channels-last, 8 or more
  rows a wave), so nothing hides the port's single wait, and with 2-4 rows a pass (images up to 256 wide)
  neighbouring output rows' filter rows read the same lines with all of them in flight together: the L1 misses
  side by side of the gfx950 40^2 profile (2026-12-14). The 192-VGPR rule left this 16-bit class at AHEAD 0 (220
  registers of accumulators and a pass's loads), the scheduler's order.
- Change (kernel): AHEAD 1 for 16-bit tiles of 4 or more input channels past 192 on gfx942 / gfx950 (each filter
  row's x at its row, behind the fence). The c2k8p8 16-bit tile is left as it was: AHEAD 1 took it to 258 VGPRs
  (2 -> 1 waves by registers).
- After (compile, gfx942 and gfx950, bf16 and f16, every shipped unit-stride 3x3 pass vector at its aligned
  overlay): c4k4p8 nw2 / nw4 245 -> 253 (bf16) / 255 (f16) VGPRs, two waves a SIMD by registers as before, SGPR
  spills 3 -> 1; loads go out a row at a time (16, then 8, 8). Other vectors byte-identical. Speed: gfx942 A/B
  staged.
