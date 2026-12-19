# CONV_DIRECT port: notes

Design and current status: [DESIGN.md](DESIGN.md). This file is the dated journal.

Policy for this file: `kb/policy/notes.md`. The integrator promotes general findings to jitKC's conv playbook (`kb/playbooks/conv.md`) at merge.
No customer shapes: shape classes only.

## Scope and members

- Operation: stride-1 direct convolution, forward and backward data (the forward form of dy with the filter rotated by
  the weight pre-pass), 2-D and 3-D, groups 1, dilation 1, filters 3x3, 5x5, 7x7, 1x7, 7x1, 3x3x3, 5x5x5; fp32, fp16,
  bf16 and a three-bf16 fp32 form. A port of the hip kernel provider's CONV_DIRECT engines (conv branch 59049d015af:
  `ConvDirect.cpp`, `ConvDirectCore.h`, `packs/ConvDirectNative.cpp`).
- Member kernels:
  - `conv_direct.jitkc`: the main kernel, shared by `conv_direct_fwd`, `conv_direct_bwd`, `conv_direct_fwd_tf32`,
    `conv_direct_bwd_tf32` (hipDNN engines `jitkc:conv_direct_*`) and `conv_direct_large` (the K2_LARGE build, an
    auxiliary). `knob.kind` picks the tree-local module: `k2.halo` (halo-tile matrix-core kernel: MFMA gfx90a-gfx950,
    WMMA gfx11/gfx12) or `k2.fma` (FMA micro-tiles, every target); `k2.common` holds the atoms, block decode, halo
    loader and the main-loop driver.
  - `conv_direct_format`: the weight pre-pass (fragment order, zero-padded; three-bf16 form).
  - Shared helpers used from `../conv_common`: `conv_transpose` and `conv_copy_strided` (staging),
    `conv_tf32_split` (three-bf16 input), `conv_split_reduce` (split-C).
- Not ported yet: `rows` ping-pong, batch unfold, split-C, 3-D and channels-first; `zring`; channels-first halo
  tiles (`cf`); gfx908 atoms. (gfx1250's `wmma125` configs: ported 2026-12-08, journal below.)
- Catalog (policy C): the HIP engine's shipped configs as `hipdnn.catalog` entries with every knob pinned; its per-config
  ship list is the `ship` bit-mask knob and one constraint.
- Targets: gfx90a, gfx942, gfx950 (MFMA), gfx11 / gfx12 (WMMA), FMA everywhere the catalog ships it.

## Findings

- Generating the depth taps of the tap-order 3-D drive at compile time makes every (tap, step) weight offset a loop
  invariant that LLVM hoists into SGPRs (116-120 SGPRs spilled to VGPR lanes on gfx950 3x3x3 / 5x5x5 tiles; the HIP
  original, which keeps the tap a runtime loop, spills none). A device loop over the taps brought them to 14 and 78.
  Scope: k2.halo ring 0, k2.fma. VERIFIED(compiler).
- Holding the tap stride as a kernel-wide value lets LLVM hoist one address per (tap, column) out of the channel-chunk
  loop: the FMA 7x7 tile reached 512 VGPRs + 256 AGPRs with 578 VGPRs spilled on gfx90a / gfx950 (the HIP original:
  256 + 256, 108 spilled on gfx942). An opaque per-chunk copy of the stride (`jitkc.opaque(tapStride, "s")`) forms the
  offsets per chunk instead. Scope: k2.halo bl 0, k2.fma. (After: the next journal entry.)
- A buffer resource whose base is uniform by construction can still come out divergent. The K2_LARGE window
  base is built from block ids, params and the depth tap. On the prefetched run-tile path the tap reaches the
  load through the drive's loop-carried cursor, LLVM did not prove it uniform, and every halo load ran in a
  readfirstlane waterfall loop (gfx942 16-bit 3x3x3 mfma16 run tiles: 6 `v_cmp_eq_u64` loops, no diagnostic).
  `jitkc.uniform` on the window pointer removes the loops (158 VGPRs, was 160). Scan every shipped vector,
  each dtype, for `v_cmp_eq_u64` (the waterfall_scan tool, one dtype per run). Scope: k2 windows (K2_LARGE).
  VERIFIED(compiler, gfx942; rescanned on gfx942, gfx950, gfx90a, gfx1201).
- A device boolean built from i1 logic (`or_`, `not_`, `select` over compares) is a lane mask to LLVM even when every
  input is uniform. An if / else on it is structurized into flow blocks, and the wait-count pass then sees a path
  past both branches: explicit `jitkc.wait`s in the branches stop counting, and LLVM adds its own per-use waits
  (the ping-pong step's MFMAs waited on each weight load). Round-trip the flag through `jitkc.uniform` as an i32
  (`jitkc.uniform(select(b, 1, 0)):ne(0)`) when a branch on it carries waits or barriers. Scope: any kernel with
  exact waits under a flag. VERIFIED(compiler, gfx950 / gfx90a rows pp 1).

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Halo tile | one LDS halo stage per channel chunk, every in-plane tap a GEMM step | dense stride-1 2-D / 3-D | `k2.halo` | ported, under validation | hip kernel provider ConvDirectCore.h (k2ConvMma) |
| Depth ring in accumulator sets | each input plane staged once for KD output planes | 3-D, ring 1 | `k2.common.drive` | ported | k2Drive |
| Cross-chunk weight prefetch | the weight ring carried across chunks | xpf 1 | `k2.halo` chunkX | ported | k2ConvMma chunkX |
| Run tiles | BM pixels of a 16-column strip raster | widths the 2-D tile fits badly | `k2.common.block_run`, loader | ported | K2Block::initRun |
| 64-bit window bases | 32-bit offsets within each halo window | images past 2 GiB | `k2.common.window`, `conv_direct_large` | ported | k2Window |
| FMA micro-tile | TM + S - 1 halo values slid over S taps | floor, exact fp32 on RDNA | `k2.fma` | ported | k2ConvFma |
| Filter-row reuse (rows) | weights as the M operand through L1; each input-row fragment serves R filter rows; LDS DMA halo (16 B gfx950, dword elsewhere) with rotated granules; persistent XCD-ordered tile walk with cross-tile prefetch | dense 16-bit / f32 2-D on CDNA | `k2.rows` | ported (2-D, pp 0, epi 0/1, dil, line), under validation | k2ConvRows; hipconv `direct` / `direct_l1` |

## Decision journal

### 2026-12-03  Halo-tile and FMA kernels, weight pre-pass  [open]
- Hypothesis: the HIP halo-tile and FMA kernels port to jkl with the same instruction mix (MFMAs, LDS reads, waits)
  and registers at or below the original's.
- Source: ConvDirectCore.h (k2ConvMma, k2ConvFma, k2Drive, K2HaloLoad), ConvDirectNative.cpp (planFor).
- Bound: per config, as the original.
- Scope: every target the shipped configs name, minus cf / gfx908 / gfx1250.
- Before: HIP original, offline compile of the same config (amdclang++ -O3, HIPRTC's flags): gfx942 f16 3x3 bm128 bn64
  bc32 2x2 waves: 238 VGPRs, 1563 instructions, 144 MFMAs, 28,800 B LDS.
- Change: `k2.common`, `k2.halo`, `k2.fma`, `conv_direct_format`; the drive's cursors in closed form (the valid planes
  and (plane, tap) pairs are contiguous ranges, so the original's skip loops need no device while loop).
- After: the same config: 222 VGPRs, 1642 instructions, 144 MFMAs, 28,800 B LDS. Catalog sweep: see the next entry.
- Decision: open (GPU validation pending).
- KB used: `kb/language/reference.md`, `kb/language/pitfalls.md` (33: separate loops, not a uniform if/else, where
  accumulators would double).

### 2026-12-03  3-D tap-order SGPR spills: the epilogue's bounds masks  [keep]
- Hypothesis: the SGPR spills left on the 3-D tap-order tiles (23-26, against HIP's 6-15) are not in the chunk loop.
- Source: the gfx942 3x3x3 ring-0 tile's ISA: 23 `v_writelane` all in the prologue, 46 `v_readlane` in the per-plane
  store, none in the chunk loop. The spilled SGPR pairs are the copy-out's lane masks (pixel in tile, channel < K,
  row and column inside the output): they do not depend on the output plane, so LLVM hoists every (fragment, pass)
  mask out of the plane loop.
- Bound: register pressure (occupancy and spill reloads per plane).
- Scope: k2.halo epilogue, every target.
- Before: catalog sweep (508 compiles, LLVM 24): 108 configs spill SGPRs, 1912 in total; gfx942 3x3x3 ring 0: 241
  VGPRs, 23 SGPR spills.
- Change: the sizes the bounds tests read (tw, th, ho, wo, k, dout, the tile's pixels) as opaque SGPR copies taken at
  each store (the z-ring kernel's form), so the masks are recomputed at the store.
- After: 26 configs spill SGPRs (612 in total, the rest in FMA tiles); gfx942 3x3x3 ring 0: 230 VGPRs, 78 SGPRs, no
  spill (HIP: 211 / 15 spills); gfx950 5x5x5-class: 26 -> 10; MFMA tiles −8 to −13 VGPRs on average per arch.
  The same change in k2.fma's store added 5-11 VGPRs on average: not taken there.
- Decision: keep (halo); FMA unchanged.
- KB used: the opaque sizes at the store of jitKC's former zring conv kernel (since removed), GAPS NAR2.

### 2026-12-03  rows, 2-D (pp 0)  [open]
- Hypothesis: the rows kernel's 2-D form ports with the original's instruction mix: R x FN x PW MFMAs a step, the same LDS
  layout and DMA, registers at or below the original's.
- Source: ConvDirectRows.h k2ConvRows, k2rFormatWeightsElementwise; ConvDirectNative.cpp planFor (rows).
- Bound: per config, as the original.
- Scope: 2-D channels-last rows configs: pp 0, epi 0 / 1, dilation 2-5, line tiles, bpu 1-3; gfx90a, gfx942, gfx950.
- Before: HIP original, offline compile: gfx942 f16 3x3 16x32x64 (epi 1): 118 VGPRs, 288 MFMAs, 5854 instructions;
  gfx950 16x32x128 bc 64: 242 VGPRs, 1152 MFMAs, 9105 instructions; gfx942 dilation 2: 218 / 576 / 8681; gfx942 line
  1 x 3: 86 / 96 / 5048; gfx90a 4 rows x 16 x 128: 110 / 576 / 6761. LDS equal to the port's in every case.
- Change: `k2.rows` (device-loop tile walk two chunks an iteration, the original's `while(step && step)` as a counted
  loop: tiles x chunks steps), the rows weight form in `conv_direct_format` (element form), knobs and catalog (172
  configs a direction), planner (fixed tile, min(tiles, units x bpu) grid, the gfx950 small-tile rule).
- After: 114 / 288 / 5956; 242 / 1152 / 8812; 222 / 576 / 8567; 86 / 96 / 5026; 110 / 576 / 7372; no spills.
- Decision: open (GPU validation pending). Follow-ups: the LDS-tiled weight pre-pass (the original's fast form);
  ping-pong with exact DMA waits and strip DMA; batch unfold; 3-D; channels-first.

### 2026-12-03  rows ping-pong, 2-D (pp 1)  [open]
- Hypothesis: the WK = 2 ping-pong form ports with the original's step shape: memory phase, an exact vmcnt that
  leaves the step's DMA in flight, barrier, MFMAs at priority 1, barrier; column-strip DMA on gfx950; the staged
  epilogue without barriers (slots past the step-0 rows) on gfx950, with two barriers on gfx90a.
- Source: ConvDirectRows.h k2ConvRows (PP 1, STRIP, EPINB, storeStagedNb).
- Bound: per config, as the original: no `vmcnt` wait in the priority-1 section beyond the original's.
- Scope: the HIP catalog's 2-D un 1 pp configs: gfx90a f16 / bf16 (epi 1), f32 (epi 0), three-bf16; gfx950 f16 / bf16
  (bc 64, epi 1); fwd and bwd.
- Before: HIP original, offline compile (VGPR / SGPR spill / MFMA / vmcnt waits in the MMA sections): gfx90a f16
  216 / 0 / 576 / 32, bf16 218 / 0 / 576 / 32, f32 108 / 0 / 576 / 32, three-bf16 216 / 0 / 576 / 32; gfx950 f16
  and bf16 245 / 26 / 1152 / 36.
- Change: `k2.rows` PP 1 (step barriers and `sched.prio`, exact waits, group lag barriers, `dmaPrep` / `dmaRows`,
  `storeStagedNb`); catalog +5 configs a direction, +1 three-bf16.
- Finding: the first form put 120 `vmcnt` waits into gfx950's priority-1 sections (each MFMA waited on its weight
  load). The prefetch flag `pf` came from a select over i1 values LLVM could not prove uniform, so it was a lane mask:
  the structurizer turned its if / else around the step's two waits into flow blocks, and the wait-count pass saw a
  path that skipped both. `jitkc.uniform` on `pf` (as an i32) gives a scalar branch and the original's waits.
  Pinning the weight loads with a compiler memory barrier and per-row DMA guards changed nothing and were dropped.
- After: gfx90a f16 220 / 0 / 576 / 32, bf16 220 / 0 / 576 / 32, f32 106 / 0 / 576 / 32, three-bf16 220 / 0 / 576 /
  32; gfx950 245 / 11 / 1152 / 36; no waterfalls.
- Decision: open (GPU validation pending).

### 2026-12-03  rows 3-D (KD > 1)  [open]
- Hypothesis: the 3-D rows form ports as the 2-D one plus the plane walk, at the original's instruction mix.
- Source: ConvDirectRows.h k2ConvRows3d (decode od / t0 / nv, chunkOf, srcOf, window, loadW with the tap, outPlane).
- Bound: per config, as the original.
- Scope: the HIP catalog's 3-D channels-last rows configs: 24 a direction (gfx90a pp 0 / 1, gfx942 pp 0 epi 1, gfx950
  pp 0 / 1; f16, bf16, f32); channels-first ones (14) stay out.
- Change: `k2.rows` with a tile's output plane, its in-image taps [t0, t0 + nv / nCh) and chunk v = (tap, channel
  chunk); the input buffer spans the image's planes (the large build's window starts at the plane's halo row); the
  weights take KD R rows; stores and the epilogue hook take plane img dout + od. The original walks tiles in a while
  loop. jkl has no do-while that carries values, so a scalar pass sums the block's chunk counts and the main walk stays
  a counted loop.
- After (forward, port / HIP): MFMAs equal on all 24; MMA-section vmcnt waits equal (0 for pp 0; 16 / 26 / 32 / 36 for
  pp 1); VGPRs within +-4 except gfx90a f32 pp 0 (60 / 48, both under the LDS-bound occupancy); SGPR spills at or
  below the original's on every config; no waterfalls.
- Decision: open (GPU validation pending).

### 2026-12-03  rows batch unfold (UN > 1, 2-D)  [open]
- Hypothesis: batch unfold ports as the original's: QI = 16 / UN columns of each of UN images in an MFMA's 16, a
  halo row holding the UN images' halo rows side by side, one buffer over the group's images in either build.
- Source: ConvDirectRows.h k2ConvRows (UN paths of dma, the input fragment column, store / storeStaged, epilogue);
  ConvDirectNative.cpp (the default build's buffer bound times un).
- Bound: per config, as the original.
- Scope: the HIP catalog's 2-D un 2 / 4 configs: 14 a direction (gfx90a, gfx942, gfx950; pp 0 and 1).
- Change: `k2.rows` UN > 1 (group buffer, per-lane image and column in the DMA offsets and stores, image mask for the
  last group); `bm` domain +10 (2 x 5 rows); planner: the default build's input bound times un (an un-image buffer
  past 2 GiB takes the large build, whose rows buffer still spans the group: the window bound decides).
- After (forward, port / HIP): MFMAs and MMA-section waits equal on all 16 compiles; VGPRs within 4; SGPR spills 0
  (HIP 0, one 2); no waterfalls.
- Decision: open (GPU validation pending).

### 2026-12-03  rows split-C (SPLIT 1, 2-D)  [open]
- Hypothesis: split-C rows ports as the original's: splits copies of every tile in the persistent walk, copy z over
  chunks [z cps, min((z + 1) cps, nCh)), f32 partials to ws[z] in the output's layout, conv_split_reduce after.
- Source: ConvDirectRows.h k2ConvRows (SPLIT: total = tiles x splits, decode z / cb / ce, store to ws); the planner's
  rows split rule (ConvDirectNative.cpp, as in JitkcConvDirect.cpp).
- Scope: the HIP catalog's two gfx950 rows split configs a direction (f16, bf16; pp 0, 2-D).
- Change: `k2.rows` SPLIT 1 (a tile's chunks are [c0, nv), the walk counts its steps with the scalar pass, the
  direct store writes f32 partials to ws[z]); the tree test gives split configs 7 chunks (3 + 3 + 1) and a rows grid of
  blocks x splits; host test of the planner's rows split rule (mutation-checked).
- After (forward, port / HIP): MFMAs 1152 / 1152, VGPRs 242 / 244, no spills, no waterfalls.
- Decision: open (GPU validation pending).

### 2026-12-03  rows channels-first (cf 1 / 2), 2-D and 3-D  [open]
- Hypothesis: the channels-first rows kernel ports as the original's: a raw stage of 8-column runs of each channel row
  filled by LDS DMA, a per-chunk transpose into k2.rows' channels-last stage (gfx950 cf 1: 16-byte DMA and
  `ds_read_b64_tr_b16`; elsewhere and cf 2: dword DMA and an 8-read gather), k2.rows' step loop, channels-first
  stores; activations read and written in place (no staging).
- Source: ConvDirectRows.h k2ConvRowsCf, k2ConvRowsCf3d; ConvDirectNative.cpp (cf rules, K2R_DMA16 0 for cf 2).
- Scope: the HIP catalog's channels-first rows configs: 268 a direction (198 line tiles; 2-D and 3-D; gfx90a,
  gfx942, gfx950; f16 / bf16).
- Change: `k2.rows_cf` (one module, KD / LINE / DIL as parameters); dispatch on cf in conv_direct.jitkc; cf knob
  0 / 1 / 2, an LDS let for the raw + channels-last stages, a constraint (16-bit, un 1, pp 0, epi 0, no split) and
  an applicability rule (dword rows; 16-byte rows for gfx950 cf 1); planner: packed channels-first activations
  required, no staging, the window bound bc x di x hi x wi; host test (mutation-checked: the decline, the staging
  rule); tree test: x uploaded channels-first and y read back, widths a multiple of 8, large images with smaller
  planes and 72+ channels (a chunk's window stays under 2 GiB); device test: a packed channels-first case and a
  `rows_cf` kind.
- After (forward, one config per form, port / HIP): MFMAs and transposing reads equal on all 17; LDS equal; VGPRs
  equal or within 6 (gfx90a / gfx942 2-D and 3-D 224 / 218, same occupancy); SGPR spills at or below the original's;
  no waterfalls.
- Decision: open (GPU validation pending).

### 2026-12-03  z-ring tile (kind zring)  [open]
- Hypothesis: the K2 z-ring tile ports with kernels/conv/zring's loop structure (three step loops, no accumulator
  if / else, weight prefetch carried across stages) and the original's specifics: K2's formatted weights (64-byte
  channel blocks), TY x 16 tiles over WM x WN waves, one block per unit, edge tiles, live-fragment MMA skipping,
  per-plane K2_LARGE windows, the fused epilogue.
- Source: ConvDirectZring.h k2ConvZring; ConvDirectNative.cpp zringTileFor / zringEdges / zringLdsBytes, the grid.
- Scope: the HIP catalog's 8 z-ring configs a direction (3x3x3, f16 / bf16, bm 256 / 128, gfx942 mfma16, gfx950
  mfma16x32).
- Change: `k2.zring`; knob kind zring, ring 2, `edges` (in conv_direct_large with `large`: the per-problem build
  variants, as the original compiles edge tiles only where a plane is not whole tiles); a z-ring constraint and LDS
  size; planner: the original's tile rule, edges, one block per unit (rows_grid), ka 32, minimum 6 units a dispatch
  unit; tree test: whole-tile and edge problems (rem 4: 4 rows a narrow fragment), the large image as 2900^2
  planes (large + edges together); host test (the edges rule mutation-checked).
- After (forward, code objects vs the HIP original's offline compile): MFMAs equal in the non-edge builds (1152 /
  576), LDS equal everywhere, VGPRs within 4; the port spills 10-19 SGPRs (reloads at step setup, none in the
  item stream; HIP none). Edge builds: gfx950 bm 256 spilled 8 VGPRs to scratch with the original's prefetch 4,
  so it takes 3 (no spill); all 32 builds (base, edges, large, both) have no VGPR spill or scratch and no
  waterfalls.
- Finding: `jitkc compile --emit isa` is a second codegen run and showed this kernel without the SGPR spills its
  code object has (GAPS K2-11): resource and instruction checks here use the disassembled object.
- Decision: open (GPU validation pending).

### 2026-12-03  channels-first halo tiles (kind mma, cf 1)  [open]
- Hypothesis: the halo tile's channels-first form ports as the original's: K2HaloLoadCf (a task is 2 columns of
  8 channel rows of one halo row, one dword per channel row, transposed in registers into the pixel-major stage),
  wide short tiles (at least 32 columns where the output is, whole 8-column runs, 3/2 of the halo bound), a
  column-major epilogue strip with channel-major stores of 8-pixel runs, activations in place.
- Source: ConvDirectCore.h K2HaloLoadCf, k2CfTasks, k2ConvMma (CF), ConvDirectArgs.h (k2CfHaloMax, K2_CF_MIN_TW);
  ConvDirectNative.cpp tileFor and the cf gates.
- Scope: the HIP catalog's 24 cf halo configs a direction (gfx11 / gfx12 WMMA, gfx90a-gfx950 MFMA; f16 / bf16).
- Change: `k2.common.loader_cf` (the loader interface of M.loader), `k2.halo` CF; descriptor constraint, halo and
  strip lets, applicability (even input rows); planner gates (packed channels-first, even rows, outputs 8 wide)
  and the tile rule; host test (decline mutation-checked); tree test tile rule; device test `mma_cf` kind.
- After (forward f16, code objects vs the original): MFMA / WMMA counts and LDS equal on all 16 compiles; no spills
  or waterfalls (32 compiles). VGPRs higher on the bn 128 tiles (gfx90a 174 vs 132, gfx1151 201 vs 158) while the
  channels-last twins match (140 vs 138, 162 vs 152): the excess is in the channels-first loader. Occupancy is
  LDS-bound on these configs either way. Making the loader's per-load offsets opaque (the original's large-build
  trick) changed nothing. Open.
- Decision: open (GPU validation pending; the loader's registers).

### 2026-12-04  flat weight-load addressing (halo and FMA tiles)  [open: GPU measurement]
- Hypothesis: the halo tiles' matched gap on gfx942 (0.967-0.972 on the 2-D 128x128 bf16 tile, 0.935-0.993 on the
  3-D run tiles) comes from the flat weight loads' address arithmetic: `P.w:load(elemOff + bCol[j])` is one `i32`
  sum, sign-extended after the add, so every load pays `v_add_u32` + `v_ashrrev_i32` + `v_lshl_add_u64` and no
  immediate offset; the original adds the lane column to a wave-uniform pointer once a step and uses `offset:`.
- Source: ConvDirectCore.h k2ConvMma loadBAt (`wq` pointer, `wt + bCol[j]`), ConvDirectFwd FMA weight reads.
- Change: `k2.halo` fragLoadW and `k2.fma` wvals / wraw (flat path only): `P.w:at(step):at(column):load(const)`;
  in `k2.halo` loadB, an opaque SGPR copy of the step offset where the depth tap is a device value (ring 0).
- After (code objects, `gfx942:sramecc+:xnack-`, against the original compiled with hipcc at 59049d015af):
  - 2-D bf16 128x128c32 w2x2 ring 1 xpf: MFMA span VALU 213 -> 25 (original 25), waits 83 -> 75 (71), VGPR 252.
  - 3-D bf16 128x128c16 w1x4 run264: VALU 64 -> 24 (24), waits 51 -> 49 (22; the extra waits are a countdown on
    reads issued earlier, DESIGN.md next steps), VGPR 178 (182).
  - FMA f16 3x3 128x64 t4x8: main-loop VALU 489 -> 453 (455); VGPR 202 (original 132, open, DESIGN.md).
  - Every catalog vector of kinds mma and fma, fwd / bwd / tf32 / large, on gfx942 (151 a direction), gfx90a (97)
    and gfx1201 (90): gfx1201 byte-identical (buffer path); no new spills on any target; VALU -17.3k (gfx942) and
    -9.3k (gfx90a) over the mma vectors. Effective occupancy (VGPR and LDS) is at or above the original's on every
    config that changed, except the 3-D 16-bit 128x192c16 ring-0 tile on gfx942 (130 VGPRs, occupancy 3; original
    122, 4).
  - Rejected forms: the lane column kept 32-bit (`P.w:at(step + column)`: 59 VALU, no register saving); an opaque
    step offset on every tap (SGPR spills on the 7x7 and 3x3x3 ring-1 fp32 tiles) or with side effects (LDS reads
    no longer pair, 32 -> 68); an opaque lane column (VALU back to 213, SGPR spills); an explicit one-step A
    lookahead on the single-set path (waits 49 -> 42, but reorders the weight loads; not adopted unmeasured).
- Decision: adopted; matched gfx942 measurement staged (2-D halo, 3-D run and FMA 3x3 configs).

### 2026-12-04  rows weight format: the original's LDS-tiled transpose  [open: GPU measurement]
- Symptom (gfx942 MI325X, matched, same config on both sides): channels-first `rows` backward data on 2560 -> 1280
  channel 3x3 layers ran 0.75x the original. The rows kernel was at parity (270 vs 276 us); `conv_direct_format`
  took 195 vs 85 us: 29.5 M work-items against 1.84 M, 5.6x the VALU, 5.1x the SALU, 11x the SMEM.
- Cause: the port's rows format was the original's element-wise fallback (`k2rFormatWeightsElementwise`, one element
  a thread with a full index decode, 2-byte stores), while the original runs `k2rFormatWeights` for every non-three-
  bf16 rows config: 16 FN x KA tiles through a 10 KiB LDS tile (4 tiles a block step, KPL-element stores).
- Change: `conv_direct_format` form rows with knobs `tfn` / `tkpl` (the config's fn and ka / 4, set by the planner)
  runs the tiled form; grid in the descriptor, max(ceil(tiles / 4), min(tiles, 256)) blocks as the original's
  pack. The three-bf16 values stay element-wise, as in the original.
- After (gfx942:sramecc+:xnack-, bf16 fn 4 ka 16, against the original compiled with amdclang at 59049d015af):
  LDS 10240 B both, VGPR 45 vs 43, occupancy 6 both; per tile 2 b128 + 16 b16 gathers, 16 LDS b16 stores, one
  b64 LDS read and one b64 store a piece in the store loop (12 instructions vs 19). gfx90a the same (45 vs 44).
  Grid on the 2560-channel layer: 7200 blocks, 1.84 M work-items, as the original. Budgets: all 48 vectors build on
  gfx908, gfx90a, gfx942, gfx950, gfx1201 with no scratch or spills.
- Decision: adopted; gfx942 trace staged (parity-direct2).

### 2026-12-04  split-C reduce into a channels-last output, full-lane rows  [open: GPU measurement]
- Symptom: a 384-channel 3-D channels-first split plan (run tile, split 1) ran 0.94x; the trace put the whole
  residual on the reduce (32.1 vs 13.4 us) with main kernel, format and transposes at parity or better.
- Cause: the port reduced straight into the NCHW output: each lane's 4 channels go to 4 stores a plane apart and
  neighbouring lanes are 4 planes apart, and rows of 384 channels leave a quarter of the lanes idle. The original's
  `ConvDirectReduce` writes the staged channels-last copy flat (one element a thread) and the transpose moves it out.
- Change: split plans stage an output that is not packed channels-last, as the original; the reduce writes the
  channels-last copy (packed strides) and, without a fused epilogue, takes the shared full-lane rows
  (`common/JitkcConvSplitReduce.hpp`, the rule the implicit GEMM planner introduced). Order unchanged (groups 1).
- Decision: adopted; gfx942 trace staged (parity-direct2).

### 2026-12-05  FMA chunk loop: {unroll = 1} measured, no change  [done]
- Question: K2-12 (a constant two-iteration chunk loop rewritten into two passes that spilled) proposed a
  jitkc.for_ option keeping the counted form; the option now exists.
- After: A/B of shipped catalog vectors, base jitkc_convs 4eb91236e7b against the change, one jitkc build, resources from the compile JSON and counts from `llvm-objdump` of the shipped code object; `conv_direct_fwd` `kind = fma`, 20 vectors over gfx942 / gfx90a / gfx950 / gfx1201 / gfx1151 with
  `{unroll = 1}` on the chunk loop: every code object byte-identical to the base's (LLVM keeps the loop as written
  on these vectors). Not applied.

### 2026-12-08  gfx1250 native WMMA (`wmma125`)  [open]
- Hypothesis: the halo-tile kernel runs gfx1250's atoms through the k2 atom table with no change past the atom entry.
- Source: hip kernel provider commit 4f0809f0ab9: `K1AtomWmma125*` in the K2 halo kernel, the gfx1250 configs of
  `conv_direct_{fwd,bwd}[_tf32]` (56 exact, 3 three-bf16 per direction).
- Bound: the original's gfx1250 configs (no gfx1250 hardware yet).
- Scope: gfx1250 (ship bit 128); other targets' configs unchanged.
- Before: FMA only on gfx1250 (42 UKDs a direction).
- Change: atom `wmma125` in `modules/k2/common.lua` (KA from the std atom: 32 / 4, a contiguous run of 16 / 2 a lane),
  descriptors (atom value, `wave`, `ka`, admission), the planner's atom step and wave size, the 59 catalog entries a
  direction transcribed with the K2 lane's `gen_descriptors.py` rules, TF32 engines registered on gfx1250. The weight
  buffer-load paths (`WBUF`, halo and FMA) follow the original's `K2_MMA_WBUF` / `K2_FMA_WBUF` (gfx950, gfx11,
  gfx12; FMA also gfx90a), so gfx1250 keeps flat weight loads as the original; the FMA one-channel rule (measured on
  gfx942) is limited to wave64.
- After: `jitkc hipdnn --arch gfx1250` ships 98 UKDs a direction (56 `wmma125`) and 3 three-bf16; gfx1201 and gfx942
  unchanged. An 8-config forward sample (3x3, 5x5, 7x7, 7x1, 3x3x3; f16, bf16, f32) compiles with no spills
  (COMPILED).
- Decision: pending the first emulator and hardware runs.
- KB used: `kb/gpu/gfx1250.md`.

### 2026-12-08  E3: gfx1250 code objects against the original's  [open]
- Method: five `wmma125` forward configs (fp16 3x3, bf16 5x5, fp32 7x7, fp16 1x7, fp16 3x3x3, 64x64 tiles); the
  original's `ConvDirect` compiled from the conv branch with its pack's defines for gfx1250 (amdclang++ -O3, device
  object), the port's `conv_direct_fwd` from `jitkc compile`; both disassembled, the original's restricted to its
  `ConvDirect` kernel (its object also holds the format, split, reduce, copy and transpose kernels).
- Same in every config: WMMA count (36 / 100 / 196 / 28 / 36), LDS size, buffer and global loads, barriers.
- VGPRs: port 115-129 against 121-141 (16-bit), 172 against 152 (fp32 7x7). SGPRs: port 68 against 68-103.
- Different: LDS reads. The port issues 32 `ds_load_u16` beside the 40 `ds_load_b128` of the original's fragment
  reads (fp16 3x3: 72 against 40), and about twice the `s_wait` count. The same config on gfx1201 (atom `wmma`) shows
  the same 32 `ds_load_u16_d16`, so it is the port's, not gfx1250's: an open item for the direct engine (where the
  16-bit element loads come from, likely the halo staging), not a gfx1250 port difference.
- Tool: the lane's E3 script (the originals compiled with clang `-x hip --offload-arch=gfx1250 --cuda-device-only
  -O3` and their pack's defines, the port with `jitkc compile`; code objects compared by `llvm-objdump`).

### 2026-12-10  FMA tile: packed FMAs and the iteration's weights in flight  [open: gfx950 measurement]
- Symptom (gfx950 acceptance pilot, 261afd1a3fa): a 1x3x3 16-bit backward-data layer (512 x 921 channels, 2x7x7
  output, two images) ran 0.27x of the original, the same FMA config forced on both (2731 against 739 us); the
  matched geomean of the engine was 0.63x. The grid is 16 blocks over a 921 x 9-tap reduction.
- Before (gfx950 code objects, f16 3x3 128x64 t4x8, pipe 0; the original compiled with amdclang at 59049d015af):
  port 71 VGPRs, 576 `v_fma_mix_f32`, each tap's 16-byte weight load issued just before its FMAs and waited at once
  (`vmcnt(0)` per tap: one load in flight); original 129 VGPRs, 288 `v_pk_fma_f32` + 150 conversions, the
  iteration's 18 weight loads issued at its top (`vmcnt(17)` countdown). gfx942 and gfx90a compile the port the
  same way (77 / 71 VGPRs, one load in flight).
- Cause: two code-generation differences. (1) Latency: LLVM's default schedule sinks each weight load to its tap;
  on an under-filled grid each of the 8289 tap steps a thread runs waits one memory latency. (2) Throughput: with
  SLP off (kept off for the 7x7 tiles' spills, GAPS DW1-6) the FMAs fold the f16 operand into `v_fma_mix_f32`, one
  FMA an issue, where the original's SLP pairs give `v_pk_fma_f32`, two.
- Rejected: SLP on for 3x3 (241 VGPRs: every conversion hoisted with its load, occupancy 2); SLP on plus a fence
  after the loads (237 VGPRs, same); `amdgpu-sched-strategy` max-ilp (165 VGPRs, 6 SGPR spills, still 576 FMAs);
  iterative-ilp (one load in flight); max-memory-clause (93 VGPRs, 1-4 loads in flight).
- Change (`modules/k2/fma.lua`): on CDNA2+ wave64 but gfx908, column pairs as one `vec<f32,2>` `jitkc.fma`
  (`v_pk_fma_f32`); and where an iteration's raw weights fit 72 VGPRs, all its weight loads ahead of the FMAs
  behind `sched.barrier(0)`. Products and order unchanged (bitwise).
- After (same config, gfx950): 139 VGPRs (occupancy 3, as the original), 288 `v_pk_fma_f32`, 150 conversions,
  18 loads in flight.
- Catalog sweep (every FMA catalog vector, forward and backward data, gfx950 / gfx942 / gfx90a, the shipped code
  objects; 252 compiles a side): no scratch, no VGPR spills, no new SGPR spills; every vector now packed
  (`v_pk_fma_f32` = half the FMA count), no `v_fma_mix_f32` left; 92 vectors take the fenced weight loads
  (17-24 loads in flight, 111-155 VGPRs; 1x5x5 / 1x7x7 / 5x5x5 two-vector tiles stay as they were). Against the
  original's gfx950 objects (42 forward vectors, amdclang at 59049d015af): occupancy equal on 15, higher on 25,
  lower on 2 (fp32 3x3 and 3x3x3 tm8 tn4: 153 VGPRs against 128, 3 waves against 4). Against the port before,
  occupancy is lower on most fenced vectors (it held one load in flight at 70-90 VGPRs). Default-knob goldens
  unchanged (`golden.py check`, 5 targets). gfx950 timing staged.

### 2026-12-10  fp32 3x3x3 halo tile forward: 0.81x, open  [open]
- Symptom (gfx950 pilot): a 32-channel fp32 3x3x3 forward layer at 128^3, two images, NCHW, ran 0.81x with the same
  config forced on both (mfma16 256x32 c16 w4x1, ring 0: 2825 against 2295 us); the shared FMA-tile cause does not
  apply (an MFMA halo tile).
- Evidence (gfx950 code objects, the original compiled with amdclang at 59049d015af): VGPRs 178 against 179, MFMAs
  288 per main-loop iteration both, global and LDS reads equal (78 / 72); the port's innermost loop is 700
  instructions against 609, with 73 `s_waitcnt` against 46, 55 VALU against 27 and 133 SALU against 97. The
  epilogue stores 32 `global_store_dword` + 8 x4 against the original's 4 x4 + 4.
- Next: the wait placement in the main loop (which loads the extra waits wait on), then the epilogue's vector width.


### 2026-12-11  Halo tile main loop: one scheduling region a step  [open: gfx950 measurement]
- Symptom (gfx950 pilot, e467033c0cf, same config forced on both): the fp32 3x3x3 forward tile (mfma16 256x32 c16
  w4x1, ring 0) ran 0.81x; the 2-D 16-bit 3x3 backward-data tile mfma32x16 128x128 c32 ran 0.67x.
- Cause: LLVM's machine scheduler, not the kernel's program order (which is the original's). The original's source
  and the port's IR were both compiled with the same local LLVM 24 (`clang -x hip` with the pack's defines; the
  port's `--emit llvm` through `clang -O3 -Xclang -disable-llvm-passes`); each reproduces its own code object, so
  the difference is in the IR, and two scheduler passes act on it:
  - fp32 3x3x3: the high-register-pressure reschedule stage (`-amdgpu-unclustered-high-rp-reschedule=0`: 73 ->
    44 waits) sank every weight load to its MMAs: one step in flight, `vmcnt(0)` / `(1)` on every step, against
    the original's 6-7 steps (`vmcnt(12)`). 178 VGPRs against 179.
  - 2-D 128x128 mfma32x16: memory-op clustering (`-misched-cluster=0`: 206 -> 128 VGPRs) pulled the next k-step's
    A reads (same base, immediate offset) up beside the current ones: 206 VGPRs, occupancy 2 (original 168, 3).
- Change (`modules/k2/halo.lua`, `chunk`, bl 0 / xpf 0): `sched.fence()` at the top of each step, so a step's weight
  loads for step q + PD, its A reads and its MMAs are one region; for dword A fragments (fp32 atoms) a tap's k-step
  pair is read at the first of the two, so it still merges into one `ds_read2_b32` as in the original. Products,
  order and bits unchanged.
- After (code objects, local jitkc at the branch): fp32 3x3x3 178 VGPRs, weights 4 steps in flight (`vmcnt(7-9)`);
  128x128 mfma32x16 142 VGPRs (occupancy 3); three-bf16 3x3x3 128x64 118 -> 108. Every catalog vector of kind mma,
  bl 0, xpf 0 (forward and three-bf16; backward data compiles the same kernel): gfx950 55 / gfx942 60 / gfx90a 47 /
  gfx1201 49 compiles, no new scratch or VGPR spills, no occupancy lower than before; occupancy higher on 36 / 8 / 8
  / 0 (the 128x128 mfma16 tiles 258-264 -> 150 VGPRs); VGPRs summed 8747 -> 6799, 9801 -> 7890, 7651 -> 5802,
  6513 -> 6557. SGPR spills: one more config spills more (gfx950 fp32 5x5x5 256x32, occupancy 1 either way, 15 ->
  41; 4 lane reloads in its main loop, which now holds 4 steps of weights in flight instead of 1). The static wait
  count rises (fp32 3x3x3 73 -> 126): the added waits count down on reads issued a step earlier.
- Rejected: one fence for every load (A reads unpaired, 144 LDS reads); a vmem-only fence (mask 1935: the fence
  still splits the ds_read2 pairs); A reads one step ahead (three-bf16 tile 140 VGPRs, past gfx950's 128-VGPR
  occupancy cliff); pairing 8-byte fragments too (gfx942 128x64 3x3x3 ring 1: 288 VGPRs, the pair's second half
  held for R x S steps); `amdgpu-waves-per-eu` from the LDS bound and `amdgpu-flat-work-group-size` 1,256 (no
  change); the `max-memory-clause` strategy (no change on the 128x128 tile).
- Decision: adopted; gfx950 matched timing staged.

### 2026-12-13  Rows kernel, dword DMA: 8-byte chunks XOR-permuted per pixel  [done: static; speed pending A/B]
- Cause (static LDS audit of 14f65095679): with dword DMA (gfx908 / gfx90a / gfx942) and 8-byte fragments (16-bit
  16x16x16), the halo's granule rotation (granule g of column x at slot (g + x) mod G, made for 16-byte reads) leaves
  the 16 consecutive columns a b64 read pass takes on 4 distinct bank pairs (G = 2: 4-way; 2-way at G = 4).
- Change (`k2.rows`, XOR8 = dword DMA, 8-byte fragments, G <= 4): a pixel's 2 G 8-byte chunks are XOR-permuted by
  key8(x) = (x / (8 / G)) mod 2 G (the pixel's 128-byte period index). The dword DMA places any dword, so its lane
  fetches the permuted chunk (the run-relative column gives the key: XPI is a multiple of the key's 16-column
  period); the fragment read applies the same key. gfx950's 16-byte DMA keeps the granule rotation; channels-first
  rows (`rows_cf`) unchanged.
- Model (loop LDS cycles before -> after, floor): gfx90a f16 un 1 fwd / bwd 1600 -> 880 (= floor); un 4 (batch
  unfold, non-consecutive columns) 1600 -> 1120; bf16 (TF32 math) 960 -> 240 (= floor). VGPRs unchanged, SGPRs +4..5.
- Speed: port-vs-port A/B staged (r3-lds).

### 2026-12-14  Halo tile: at least two steps of weights in flight on CDNA  [open: gfx950 measurement]
- Symptom (gfx950 acceptance, 4e216bfdee2, same config forced on both): the 16-bit 3x3x3 128x128 mfma16x32 tile
  (ring 0, c32, w2x2) ran 0.71x forward (150.7 against 107.5 us) and 0.77x backward data (63.0 against 48.5 us).
- Cause (the run's own code objects): the original's PD rule gives one step for this tile (16-byte fragments, FN 4:
  16 VGPRs a step), as the port's; LLVM, unfenced, hoists the original's loads for step q + 1 to the end of step
  q - 1, so they run two steps ahead (`vmcnt(7)` to `(4)` at each step, 162 VGPRs). The port's per-step fence (entry
  2026-12-11) keeps them exactly one step ahead: `vmcnt(3)` to `(0)` on every step, so each step waits out a weight
  load's full latency (146 VGPRs). MFMA, LDS and global load counts are equal.
- Change (`k2.halo` chunk): PD at least 2 on the wave64 MFMA atoms. Code objects: gfx950 3x3x3 128x128 mfma16x32
  (f16, bf16) 146 -> 162 VGPRs (the original's 162; occupancy 3 both), `vmcnt(7..4)` as the original's; gfx942
  3x3x3 ring 1 128x64 mfma16 (f16, bf16) 198 -> 210 (occupancy 2 both; original 217, `vmcnt(6..10)`). Every other
  catalog vector of kind mma, bl 0, xpf 0 on gfx950, gfx942, gfx90a, gfx1201 and gfx1100 compiles byte-identical in
  resources and waits (RDNA keeps the budget's PD); no spills. Default-knob goldens unchanged (5 targets).
- Decision: adopted; gfx950 port-vs-port A/B staged.

### 2026-12-15  FMA tile on RDNA: 16-bit weights ahead, in the original's staggered order  [done: static; speed pending A/B]
- Symptom (gfx1201 acceptance, 2b6847bfef0): the 1x3x3 16-bit backward-data layer of 2026-12-10 (512 x 921
  channels, 2x7x7, two images) ran 0.28x of the original with the same FMA config forced (1449 against 401 us);
  the engine's matched geomean on gfx1201 was 0.74x.
- Cause (the run's code objects, f16 3x3 128x64 c4 t4x8): the 2026-12-10 fence applies to the packed-FMA targets
  only, so on gfx1201 LLVM still issued each tap's 16-byte weight load just before its FMAs and waited at once (18
  `s_wait_loadcnt 0x0` an iteration, 74 VGPRs). The original issues 9 at the iteration's top, then 3-4 at a time
  (110 VGPRs). Same FMA count (576 `v_fma_mix_f32`) and LDS reads on both sides.
- Rejected: all 18 ahead at the top (134 VGPRs, occupancy 13 -> 11 against the original).
- Change (`modules/k2/fma.lua`): on gfx11 / gfx12 with 16-bit weights, the first channel's R x S loads go out
  behind the fence; each later channel's filter row r goes out (fenced on both sides) once the previous channel's
  row r is multiplied. fp32 weights keep LLVM's order: the original waits on each fp32 load on gfx1201 too, and
  ahead they took 121 VGPRs against its 84 (16 -> 12 waves). gfx1250 keeps LLVM's order (no original measured).
  Products and order unchanged (bitwise).
- After (compile, gfx1201): the layer's tile 111 VGPRs (original 110; occupancy 13 both), 9 loads at the first
  wait, then 3 a filter row (`s_wait_loadcnt` 7 / 6 countdowns). Catalog sweep: see the r6 lane's sweep record.
