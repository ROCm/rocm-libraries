# conv_winograd (Winograd 3x3, K5): notes

Design: [DESIGN.md](DESIGN.md) (what the engines do and why, as they are now). This file is the dated journal.

Policy for this file: `kb/policy/notes.md`. No customer shapes: shape classes only.

## Scope and members

- Operation: 2-D 3x3 convolution, dilation 1, by Winograd minimal filtering: F(2,3) and F(4,3) at stride 1, F(3,2)
  on the four 2x2 phase sub-filters at stride 2. Forward and backward data share one forward form (backward data
  runs on dy with the filter rotated 180 degrees and its K / C roles swapped in the filter pass); groups, any
  padding, both convolution modes, any activation and filter strides. Transforms in f32, operands rounded once to
  the I/O type, f32 accumulation; outputs whose window lies wholly in the padding are exactly 0. Deterministic.
- Port of the hip kernel provider's CONV_WINOGRAD (K5; `ConvWinograd.cpp`, `ConvWinogradCore.h` and the variant
  headers, conv branch 59049d015af). The six forward-form descriptors share `conv_winograd.jitkc`; the `variant`
  knob is the original's CONV_WINO_VARIANT and the `stage` knob one launch of it.
- Members: `src/engines/jitkc/conv/winograd/kernels/conv_winograd/conv_winograd_fwd.jitkcd.json`, `conv_winograd_bwd`, their `_bf16` and
  `_f43` siblings (engines of their own, as the original's numerical notes require), and
  `conv_winograd_wrw.jitkcd.json` (backward weights, F(3,r)). Modules under `modules/k5/`: `wino.lua` (transforms,
  filter gather, liveness), one module a variant: `multipass.lua`, `fused.lua`, `coop.lua`, `sreg.lua`, `wmma.lua`,
  `wreg.lua`, and `wrw.lua`. Tests: `src/tests/engines/jitkc/conv/winograd/kernels/test_conv_winograd.cpp`, `test_conv_winograd_wrw.cpp`.
  Provider engines in the hip kernel provider's src/engines/jitkc/conv/winograd/JitkcConvWinograd.cpp.
- Targets: multipass and fused on every jitkc target; sreg on wave64 gfx9; coop on CDNA (MFMA) and gfx11 / gfx12
  (WMMA); wmma and wreg on gfx11 / gfx12; backward weights by atom (FMA, MFMA, gfx950 16x16x32, WMMA).
- KB pages relied on: `kb/language/reference.md`, `kb/language/pitfalls.md`, `kb/language/descriptor.md`,
  `kb/language/fusion.md`.

## Findings

- The multipass transforms read and write the graph's tensors through their strides, so no layout is staged for
  this variant (the original stages anything but its config's packed layout); the layout knob keeps the
  original's thread mapping and its admission rule. COMPILED; tree test pending a device run.

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Multipass F(m,3) | filter -> U, input -> V, batched GEMM M = U V per Winograd position, output transform; the batch sliced so V and M stay under the workspace limit | every target, dtype and layout | `modules/k5/multipass.lua` | under evaluation | hip kernel provider `k5FilterTransform`, `k5InputTransform`, `k5Gemm`, `k5OutputTransform` |
| Fused VALU F(2,3) / F(3,2) | persistent; filter -> U once, then per item the input transform to LDS and an FMA micro-tile Hadamard over channel chunks, the output transform in the epilogue | every target | `modules/k5/fused.lua` | under evaluation | hip kernel provider `ConvWinogradFused.h` |
| Cooperative matrix core | persistent; one input transform a chunk shared across K wave groups, MFMA / WMMA 16x16x16 a bin | CDNA, gfx11 / gfx12; f16, bf16 | `modules/k5/coop.lua` | under evaluation | hip kernel provider `ConvWinogradWmmaCoop.h` |
| Cooperative 16-bin layout | a wave owns all 16 bins of 16 out channels by 16 tiles (K waves by tile waves), so the output transform runs in registers: no Z round trip through LDS, no epilogue barrier; gfx11's U fragments roll through 4 slots | gfx11 / gfx12, f16, F(2,3) | `modules/k5/coop.lua` (bins 16) | under evaluation | hip kernel provider `ConvWinogradWmmaCoop.h` (TW > 0) |
| Register-operand VALU | wave64; the lane's input transform stays in registers, U wave-uniform through the scalar cache | gfx9 wave64; f32, f16 | `modules/k5/sreg.lua` | under evaluation | hip kernel provider `ConvWinogradSreg.h` |
| Fused WMMA | persistent; U staged to LDS a chunk ahead, V double-buffered in LDS (a lane quad a patch, row pass by DPP), 16 bins over the waves | gfx11 / gfx12; f16, bf16 | `modules/k5/wmma.lua` | under evaluation | hip kernel provider `ConvWinogradWmma.h` |
| Register-operand WMMA | persistent; a wave a transform row, the input transform straight into B fragments (gfx11: v_permlanex16 for the other half's channels), U fragments straight from global, no LDS in the channel loop; even strides skip the half shifts | gfx11 / gfx12; f16, bf16 | `modules/k5/wreg.lua` | under evaluation | hip kernel provider `ConvWinogradWmmaReg.h` |
| Stride 2 by phases, F(3,2) | x phase-gathered on load (forward), dx phase-scattered on store (backward data), 4x the channels | stride 2 | `modules/k5/wino.lua` (`gather_filter`, `in_offset`), `modules/k5/multipass.lua` | under evaluation | hip kernel provider `k5GatherFilter`, `k5InOffset`, `k5StoreOut` |

## Decision journal

### 2026-12-03  Port the multipass variant first  [open]
- Hypothesis: the multipass form serves every engine of the family on every target (the F(4,3) engines entirely),
  so it is the correctness baseline the fused and matrix-core variants are checked against.
- Source: hip kernel provider, conv branch 59049d015af: `ConvWinogradCore.h`, `ConvWinogradNative.cpp` (planFor).
- Bound: memory bandwidth (transforms), FMA (GEMM).
- Scope: every target; f32, f16, bf16; NCHW, NHWC and views.
- Before: none (new port).
- Change: `modules/k5/wino.lua`, `modules/k5/multipass.lua`, six descriptors.
- After: (pending the first device run.)
- Decision: open.
- KB used: `kb/language/reference.md` (for_ iter_args, lds, if_), `kb/language/pitfalls.md`.

### 2026-12-04  Coop epilogue: per-tile output addressing  [open]
- Hypothesis: f16 NCHW coop configs on small-C / small-K layers run at 0.62-0.85 matched on gfx942 because every
  output goes through `store_out` (a 4-term 64-bit strided offset and a window test per element); the original
  forms one 64-bit tile address and its masks once and steps by constants.
- Source: hip kernel provider, conv branch 59049d015af: `ConvWinogradWmmaCoop.h` (k5CoopConvA epilogue: `eBase`,
  `eMask`, `ESTEP`, `ePair`).
- Bound: VALU issue in the per-item epilogue (the channel loop is shorter than the original's).
- Scope: coop, both layouts, modes 0 and 1 (in place); every target, f16 / bf16, any dst strides.
- Before: gfx942 `m4n2k1h` `pf 1` f16 fwd, whole kernel: 220 `v_mul_lo_u32`, 132 `v_mad_u64_u32`, 2243 VALU,
  3990 instructions (the original: 40, 14, 2117, 4515).
- Change: `modules/k5/multipass.lua` `out_tile`, `out_write`, `out_pair`; `modules/k5/coop.lua` epilogues.
- After: 28 `v_mul_lo_u32`, 8 `v_mad_u64_u32`, 1452 VALU, 3092 instructions; 16 dword pair stores as in the
  original; VGPRs 225 either way; SGPR lane spills 20 -> 44 (the original 46), written once before the persistent
  loop, read in the epilogue. Only the coop variants' code changes (every shipped vector, gfx942 / gfx90a / gfx1201).
  Matched device re-measurement pending.
- Decision: open (until the matched run).
- KB used: `kb/language/reference.md` (`p:at`, pointer `bitcast`, `p:store` align).

### 2026-12-04  Coop pf 1: the last chunk loads the next item  [open]
- Hypothesis: after the output-addressing change, gfx942 `pf 1` coop configs on layers with 1-2 input-channel
  chunks stay at 0.85-0.92 matched while the `pf 0` configs reach parity. The port's last chunk reloads itself and the
  next item's chunk 0 and U load after the channel loop; the original's last chunk step loads the next item instead.
- Source: `ConvWinogradWmmaCoop.h` k5CoopConvA `step` (PF 1: `ch == last && next < items`).
- Bound: memory traffic and exposed load latency per item (fixed per item, so it dominates at 1-2 chunks).
- Scope: coop `pf 1` (CDNA lists), every dtype and layout.
- Before (matched, 8df27a9c6f2): 3-channel stem fwd 0.89, 3-channel bwd 0.85, 32-channel bwd 0.91, grouped 16x16
  fwd / bwd 0.87 / 0.92; the `pf 0` 12-chunk and 4-chunk layers 1.05 and 1.02.
- Change: `modules/k5/coop.lua`: the channel loop runs chunks 0 .. nCh - 2 for `pf 1`, then a last-chunk step
  whose input and U loads are the next item's; `pf 0` keeps the single loop (peeling it cost registers there).
- After: static only so far (gfx942 `m4n2k1h` `pf 1`: VGPR 225 -> 227, SGPR lane spills 44 -> 53, occupancy
  unchanged; `pf 0` code unchanged in resources). Matched re-measurement pending.
- Decision: open.
- KB used: `kb/language/reference.md` (`for_` iter_args).

### 2026-12-05  Multipass GEMM epilogue under nsw: row pointer, constant columns  [done]
- Evidence: the nsw-by-default merge (c3d9ea9eddc) grew every forward-form descriptor's default build (multipass
  main stage) by 20 instructions on gfx942 (1043 -> 1063); building only the 16-store epilogue in
  `jitkc.ir_flags("wrap")` gave 1043 again.
- Source: `Cb[gm * ncols + gn]` with the column's constant 0..3 inside the i32 index. Under nsw LLVM moves the
  constant into the store's `offset:` field and rebuilds the rest of the index in 64 bits inside each guarded
  store (`v_mul_lo_u32`, two `v_ashrrev_i32`, `v_lshl_add_u64`; the shared column's sign extension is not reused
  across the per-element branches). Without nsw it was one 32-bit multiply-add and one extension a store.
- Change: `gemm_stage` stores through one row pointer per 4-run (`Cb:at(gm * ncols + gn0)`) with the columns as
  constant element offsets.
- After (COMPILED, gfx942 default knobs): 990 instructions (VALU 486 -> 420), VGPR 72, SGPR 48 -> 50. The coop
  variant (f16 `m2n4k2h`) also grew under nsw (+25: 14 `s_nop`, `v_lshl_add_u32` / `v_lshlrev` +12, `v_add` -4),
  with no 64-bit index rebuild; not changed here.
- KB: `kb/language/pitfalls.md` row 39 (a constant column in a per-store index).

### 2026-12-05  Rolled loops: {unroll = 1} measured, rejected  [done]
- Change tried: the fused Hadamard channel loop (`k5/fused.lua`) and the wmma V staging rounds (`k5/wmma.lua`) with
  constant counts and `{unroll = 1}` instead of opaque SGPR counts (their TODO(unroll) markers).
- A/B: `jitkc compile` of shipped catalog vectors (`jitkc hipdnn --arch`), base (jitkc_convs 4eb91236e7b) against this change, one jitkc build, resources from the compile JSON and counts from `llvm-objdump` of the shipped code object (the hints lane's A/B sweep script); gfx942, gfx90a, gfx950, gfx1201, gfx1151. 38 vectors (fwd, bwd), all changed: instructions up on 33 (median +27,
  +1.3%; the wmma variant about +100), VGPRs -3 to +4 (8 up, 7 down), no spills either way.
- Decision: the opaque counts stay; the TODO markers now record the measurement.

### 2026-12-05  sreg channel loop: the original's unroll 2 measured, rejected  [done]
- Change tried: `k5/sreg.lua`'s channel loop with `{unroll = 2}` (the original's K5_SREG_UNROLL 2; the port's loop
  is rolled).
- After: A/B of shipped catalog vectors, base jitkc_convs 4eb91236e7b against the change, one jitkc build, resources from the compile JSON and counts from `llvm-objdump` of the shipped code object; 9 sreg vectors on gfx942 / gfx90a / gfx950, all changed: VGPRs +9 to +16, spills +9 to +31,
  occupancy 4 -> 3 on 5, instructions +45% to +60%.
- Decision: the loop stays rolled.

### 2026-12-08  gfx1250 multipass GEMM on the exact-fp32 WMMA (`catom` `wmma125`)  [open]
- Source: hip kernel provider commit 4f0809f0ab9 (multipass atom 5: exact-fp32 WMMA GEMM, F(2,3), F(3,2), F(4,3),
  gemm 128x64x8 and 64x64x16, both layouts, llc 0 / 1).
- Change: `multipass.lua` `gemm_stage_wmma`: the same staged k-major U / V tiles and masking as the FMA tile, 8 wave32
  waves (WM = bm / 32), 16x16x4 atoms, a lane's two k at `A:k0`, accumulators stored by `c_row`. `catom` gains
  `wmma125` (multipass, fp32, gfx1250 only); 16 + 16 forward / backward-data and 8 + 8 F(4,3) catalog entries.
- After: `jitkc hipdnn --arch gfx1250`: fwd / bwd 162 UKDs (16 new), F(4,3) 40 (8 new); gfx1201 unchanged. A 6-config
  sample compiles (56-68 VGPRs, no spills), its code object holds `v_wmma_f32_16x16x4_f32`.

### 2026-12-08  gfx1250 native K32 / K4 forms: wmma, wreg, coop  [open]
- Source: hip kernel provider commit 4f0809f0ab9 (ConvWinogradWmma.h, ConvWinogradWmmaReg.h, ConvWinogradWmmaCoop.h
  native paths; the gfx1250 entries of conv_winograd_{fwd,bwd}[_bf16].kdp.json: wmma 2 per dtype incl. f32, wreg 4
  f16 / 2 bf16, coop 8 f16 / 5 bf16, all F(2,3) NCHW).
- Change: the chunk is the atom's K on gfx1250 (32 channels fp16 / bf16, 4 fp32); U rows pad to it (filter pass,
  planner `winogradMatrixChunk`, descriptor `wcc`). wmma loads A straight from U, no U in LDS (the original's 64 KiB);
  wreg's half-wave owns 16 channels, no exchange; coop's units are 16 x 32, V unswizzled, 4 waves a SIMD. Every
  fragment is a contiguous run from `A:k0` on both operands (the lane maps' K permutation shared by A and B), and the
  winograd wrw GEMM takes its run start from `A:k0` as well. coop's checked row loads split a 12-byte load that
  straddles the end of the input into dwords (gfx1250's whole-vector range check), and the fast path is off there, as
  the original. Catalog: gfx1250 coop admits exactly the original's list (new rows m4n1k1 and f16 m2n2k2f, which
  gfx11 / gfx12 keep out).
- After (COMPILED, LLVM 24): every gfx1250 wmma / wreg / coop vector and its filter pass compiles (fwd, bwd, bf16).
  wmma 177-184 VGPRs, no spills, 64 KiB LDS; wreg 343-353 VGPRs, 2-4 SGPR lane spills; coop spills VGPRs on 6 of 8
  f16 / 3 of 5 bf16 configs at its waves-per-eu-4 budget of 256 (m4n1k1 310, m2n2k2 96-120, m1n2k1 39-54,
  m2n2k4h 6; m1n2k8h 126 at 1024 threads' 128), clean m1n2k2 / m1n2k4. Whether the original spills the same is the
  E3 comparison's question (next). Not run anywhere yet (emulator lane next).

### 2026-12-08  gfx1250: fused and wrw fp16 dot2 without v_dot2_f32_f16  [done]
- Before: the E1 gfx1250 compile sweep (68818220, at b39ebf51983) failed 16 vectors, all fp16: the fused variant
  (fwd / bwd, 12) and the wrw FMA GEMM on fp16 operands (4) call `llvm.amdgcn.fdot2`, which gfx1250 lacks.
- Change: `dot2` lowers to two fp32 FMAs in element order where `std.target` has_fdot2 is false (the original's
  ConvPackedMath.h fallback; as group_valu 6fa9eac0a41).
- After: those 43 gfx1250 vectors (with filter passes) compile, no spills, at most 276 VGPRs (COMPILED). Other
  targets keep v_dot2. Host test: the gfx1250 U padding (32 channels) of wmma / wreg / coop.

### 2026-12-08  E3: gfx1250 code objects against the original's  [open]
- Method (COMPILED): multipass GEMM (atom 5; F(2,3), F(4,3); 128x64x8, 64x64x16; both layouts) at 76ec38686a9, and
  the native forward main stages (coop 8 fp16 / 5 bf16, wreg 32g1b4h / 64g1b2h, wmma fp16 / fp32 64w8) at 1c94a113188's
  content, against the original compiled with `CONV_WINO_GFX1250` 1.
- Multipass: same WMMA (8 `v_wmma_f32_16x16x4_f32` a k-step), loads, stores, barriers; A k-major in LDS in the port,
  row-major in the original (equal bytes); 56-68 VGPRs against 72-82; LDS 6400 / 8704 B against 8320 / 9472.
- coop: both at 256 VGPRs (waves-per-EU 4; 128 at 1024 threads). The original spills more on every config: VGPR spills
  0-311 against 0-514, scratch 0-508 against 0-952 B, SGPR spills 0-77 against 11-112 (m4n1k1h 310 / 508 B against
  514 / 948 B; m2n2k2h 120 against 257; m1n2k8h 126 against 198; the port's clean m1n2k2h / m1n2k4h are 64 / 0 in the
  original). Cause: the original's chunk loop runs two chunks an iteration with the V parity a template constant, and
  fp16 packed math peels two more steps (4 copies of the step against the port's 1). Per chunk LDS, VMEM and WMMA
  counts are equal; the port's chunk is 388-1730 instructions against 494-3590.
- wreg: 336 / 320 VGPRs against 316 / 293; SGPR lane spills 52 / 61 against 592 / 1056.
- wmma: k-loop 221 against 223 instructions (fp16), same WMMA and loads; the port unrolls the output stage (32 stores,
  72 LDS reads) where the original keeps two runtime loops; 184 / 177 VGPRs against 220 / 212.
- Tool: the lane's E3 scripts (originals by amdclang++ with their pack's defines, the port by `jitkc compile`,
  objects compared with llvm-objdump and the code-object notes; hot loops by dominator analysis).

### 2026-12-10  PyTorch's NaN / Inf: direct sum for non-finite outputs  [open]
- Finding (gfx950 acceptance pilot 261afd1a3fa): the Winograd engines' non-finite pattern differs from PyTorch's on
  every special-value graph (fwd cov graph: 74025 NaN / 816 +inf / 799 -inf against PyTorch 2413 / 36596 / 36631;
  wrw edge graphs e.g. 828 / 6 / 12 against 291 / 195 / 205), and from the HIP base's where the config differs (the
  port matches the base config for config: same masks for f3x2 / f3x4 twins). Cause: the transforms add and
  subtract a tile's inputs, so an infinity meets inf of opposite sign or a structural zero (NaN) and reaches tile
  neighbours; a filter infinity poisons its whole transformed filter.
- Change: a non-finite Winograd output is rewritten with the direct f32 sum in graph coordinates (`k5.wino` exact;
  forward multiplies the padding's zeros, backward data sums in-range dy, backward weights multiplies the padding's
  zeros over the whole batch). `store_out`: one class compare and branch an output; `out_write` (coop): a probe a
  tile and one rolled pass after the stores; wrw `out`: a probe over the nine taps, rolled pass. The wrw dW pass now
  takes the graph's N as `ni` (x and dy at image 0; tiles stay a slice's).
- Compile, gfx950, base 56e6ef6183b -> this change (VGPRs / SGPR lane spills / static instructions): fwd multipass
  output f32 29 -> 29 / 0 -> 0 / 343 -> 930; fused f32 144 -> 147 / 0 -> 34 / 2465 -> 6803; fused f16 132 -> 133 /
  0 -> 24 / 2526 -> 6730; coop f16 228 -> 230 / 53 -> 134 / 2993 -> 4583; sreg f32 106 -> 107 / 46 -> 78; sreg f16
  118 -> 119 / 53 -> 83; bwd coop m2 148 -> 150 / 36 -> 69, coop m3 117 -> 117 / 25 -> 45, fused m2 124 -> 125 /
  0 -> 25; wrw out 31-50 -> 32-50. No scratch, no VGPR spills; allocated VGPR occupancy unchanged on each. The
  element-wise writers' code grows most (fused 2.7x): one inline direct sum a store site. VERIFIED(compile).
- Open: GPU correctness (kernel-tree twins with source and filter infinities and a NaN) and matched timing (staged
  job); if the element-wise writers' extra SGPR lane spills cost time, move them to a probe per tile as `out_write`.

### 2026-12-10  Per-tile probe for the element-wise writers  [open]
- Measured (gfx950 matched, 68836388, against the pilot 261afd1a3fa on the same graph and config): the per-output
  compare and branch of the first form cost sreg fwd / bwd -5.4 to -6.5 % and coop's stride-2 backward scatter
  -9.4 %; coop's tile writer (one probe a tile) was +0.2 % (fwd stride 1). Rounds within 1 %.
- Change: `k5.multipass` `guard` (probe a tile, mark before the stores, one rolled pass after) for the multipass output
  stage, fused, sreg, wmma, wreg and coop's stride-2 scatter; `store_out` itself writes the plain value again.
- Compile, gfx950, base 56e6ef6183b -> this change (VGPRs / SGPR lane spills / static instructions): fused f32
  144 -> 149 / 0 -> 21 / 2465 -> 3412 (per-output form: 6803); fused f16 132 -> 135 / 0 -> 13; sreg f16 118 -> 118 /
  53 -> 80 / 5211 -> 6000; multipass output f32 29 -> 32 / 343 -> 552; bwd coop m3 117 -> 119 / 25 -> 45 / 2394 -> 2790
  (per-output form: 4622); bwd fused m2 124 -> 125 / 0 -> 17. No scratch, no VGPR spills. VERIFIED(compile).
- Open: the gfx950 matched rerun (same items, plus a fused item).

### 2026-12-10  Direct sum: fewer cold-only kernel arguments  [open]
- The direct sum's kernel arguments are loaded at the kernel's entry and, read on the cold path inside the
  persistent loop, stay live across it: a kernel whose sum needs no arguments is back at the base's SGPR lane spills
  (sreg f16 53, coop fwd 54; experiment), with them 80 / 134. At stride 1 (mode 0) the sum now uses the forward
  form's ph, pw, hi, wi (which the main loop holds) instead of xph, xpw, xh, xw: gfx950 SGPR lane spills (base /
  per-tile form / this) sreg f16 53 / 80 / 65, sreg f32 46 / 80 / 65, coop fwd f16 53 / 134 / 87, coop bwd m2 36 / 69
  / 71, fused f32 0 / 21 / 21; VGPRs and occupancy unchanged, no scratch. VERIFIED(compile).
- Tried and rejected: re-reading the arguments on the cold path from the kernarg segment (a `jitkc.reload` core
  builtin behind a side-effecting zero). It cut the counts (sreg 49) but the backend then spilled SGPRs to scratch
  (20 bytes, every config using it; also with a plain zero salt), which the no-scratch budget forbids. Dropping the
  filter strides as well (an experiment) did not lower sreg further (73): the allocator's choice moves the count
  more than the argument count does.
- Open: the gfx950 back-to-back A/B against the port before the fix (56e6ef6183b).

### 2026-12-10  Fix-up after the persistent loop (fused, sreg, coop CDNA)  [open]
- Same-node A/B, gfx950 68837090 (port 56e6ef6183b vs 3ab632d1a32, 4 rounds, spread <= 0.5 %): fused fwd maskrcnn f32
  0.881, sreg fwd 0.977 / 0.983, sreg bwd 0.985, coop bwd m2 0.980, coop fwd m2 0.991 (control).
- ISA (fused f32, gfx950): the channel loop was identical to the base's; the cost sat in the item loop: 23 SGPR
  lane reloads and the guard's branches and mask logic in every epilogue pass. The direct sum's kernel arguments
  (and sreg bwd's: lane reloads inside the channel loops) stay live across the loop because the fix-up reads them
  inside it.
- Change: `k5.multipass` `sticky_begin` / `sticky_end`: store_out and out_write fold into a per-lane probe carried
  through the loop; after it, a NaN probe re-walks the lane's outputs (the variant's own item order and epilogue
  mapping, rolled), reads them back and rewrites the non-finite ones. Forward stride 1 reads ph, pw, hi, wi for the
  sum (fwd sreg otherwise reloads in its channel loops); backward keeps xph, xpw (the 2 - ph form put reloads in
  sreg bwd's channel loops). RDNA forms keep the per-tile pass.
- Compile, gfx950, base 56e6ef6183b -> this (VGPRs / SGPR lane spills / channel-loop instructions): fused fwd f32
  144 -> 147 / 0 -> 10 / 130 -> 130; fused bwd m2 124 -> 127 / 0 -> 2 / 195 -> 195; sreg fwd f16 118 -> 120 /
  53 -> 55 / 228 -> 229 (+1 reload); sreg bwd 118 -> 120 / 53 -> 55 / 228 -> 229; coop fwd f16 228 -> 230 / 53 -> 67 /
  203 -> 208 (+4 reloads); coop bwd m2 148 -> 149 / 36 -> 63 / 171 -> 175 (+3); coop bwd m3 117 -> 117 / 25 -> 39 /
  175 -> 177. No scratch, no VGPR spills, same occupancy. VERIFIED(compile).
- Open: the same-node A/B rerun.

### 2026-12-10  Fused: the fix-up keeps no VGPR live across the loop  [open]
- Measured (gfx950 same-node A/B 68837451, port 56e6ef6183b vs 2c6c5570125): fused f32 0.893-0.895 on three items
  (fwd dense 200x200 and 14x14 at N 800, bwd dense 200x200); sreg 1.00, coop fwd 1.003, coop bwd m2 0.988.
- Root cause (gfx950 ISA, the measured config: f32 m 2 bk 64 bt 32 ccv 4 tm 8 tn 8): the base sits at exactly 128
  VGPRs (4 waves a SIMD); the probe and the thread id carried through the persistent loop, plus the VGPR holding 2
  SGPR lane spills, took it to 131, which allocates as 136: 3 waves a SIMD. The channel loop is unchanged (47
  instructions, no reloads); the spill writes and reads sit outside the loop (entry, loop exit). Under the tighter
  allocation the epilogue also recomputes its output addresses: the item loop grows from 1456 to 1582 instructions
  (+16 probe FMAs, +56 v_mul_lo_u32, +28 v_ashrrev, +16 v_subrev, 16 outputs a lane an item). The occupancy step
  is the 10 %.
- Change: `k5.multipass` `sticky_stores` wraps each item's stores: a probe local to that epilogue, then a ballot
  into the wave's flag (one SGPR carried through the loop); `sticky_end` runs the walk in flagged waves only, the
  thread id rebuilt from the wave index (an SGPR) and mbcnt (`thread_after`). fused's direct sum takes 32-bit
  source and filter offsets (`E.exact32`; without them 129 VGPRs: one VGPR for 3 lane spills); the fused plan
  declines a filter whose largest offset passes 2^31 elements (host test). coop keeps 64-bit offsets (with 32-bit
  ones the allocator put reloads in coop fwd's channel loop).
- Compile, gfx950, base / 2c6c5570125 / this (VGPRs / SGPR lane spills / item-loop instructions; occupancy):
  fused fwd f32 128 / 131 / 128, 0 / 2 / 0, 1456 / 1582 / 1482 (+16 FMAs, the ballot); 4 / 3 / 4 waves; fused bwd
  f32 the same. Channel loop 47 in all three. sreg fwd and bwd f16 118 / 120 / 118, 53 / 55 / 58, channel loops as
  2c6c5570125 (one reload each in three of eight), item loop 4730 / 4764 / 4776. coop fwd f16 228 / 230 / 229,
  53 / 67 / 68, channel loop 203 / 208 / 204 instructions with 0 / 4 / 0 reloads, item loop 2058 / 2123 / 2131;
  coop bwd f16 228 / 230 / 229, 53 / 76 / 78, channel loop 203 / 213 / 213 with 0 / 9 / 9 reloads, item loop
  2058 / 2125 / 2131. gfx942 fused f32 131 -> 128;
  gfx1151, gfx11-generic, gfx1250 fused f32 124-126 -> 122-125. No scratch, no VGPR spills. VERIFIED(compile).
- Open: the same-node A/B rerun.

### 2026-12-11  wrw fp32 F(3,4): two-level GEMM sum, 2048-product floor  [open]
- Evidence (gfx950 acceptance re-run, e467033c0cf): 4 fp32 F(3,4) config runs past the fp32 band and past 1.5x of
  the base's error, on a dense 512-channel 19x19 layer at N 16 (port 4.24e-5 against the base's 2.89e-6, c 4.39)
  and a dense 512-channel 20x20 layer at N 2 (8.91e-6 against 1.79e-6, c 4.28), both channels-last. The base's
  number there is its default pick, an F(3,2) config. Forced to F(3,4) on the channels-first twins, the original
  measures the same: 4.241e-5 at the same worst element and value (-0.046409 against -0.045904), and 8.908e-6 at
  the same element. The port is the original's F(3,4); the form is out of the fp32 band on these layers.
- Root cause (fp32 emulation of the four passes, uniform [-1, 1) data as the harness fills, 19x19 N 16, 448
  tiles): worst element 3.6e-4 as run (one fp32 chain over the split's 448 tiles), 6.5e-5 with exact
  accumulation, 3.3e-4 with exact transforms: the GEMM's chain is the largest term. The same layer's 128x128
  config, whose planner gives 4 splits of 128 tiles, measures c 1.92 on the device against 4.39 for 64x64 (one
  split). On 20x20 N 2 (50 tiles) the chain is short and the floor (operand and M rounding) dominates: emulated c
  4.4 as run, 3.0-4.2 with two levels.
- Change: `k5/wrw.lua` sums each GEMM step into fresh accumulators added to the running ones (fp32 graphs' F(3,4)
  only); the planner admits fp32 F(3,4) from 2048 products per dW element (was 512; emulated c at most 2.4 from
  2048 on, 3-5.7 from 400 to 1024). Tests: the host rule at 2046 / 2048 products; a kernel-tree case of 4608
  products so fp32 F(3,4) still runs on the device (several steps a split).
- Compile (VGPRs, base -> this; no spills, no scratch): gfx950 mfma16 64x64x32 2x2 48 -> 72, 128x64 104 -> 148,
  128x128 150 -> 216 (3 -> 2 waves a SIMD); gfx942 the same 48 -> 90, 104 -> 172, 150 -> 272 (LDS already holds
  these at 3 / 2 / 1 blocks a CU); fma gfx950 69-212 -> 78-252, gfx1201 90-176 -> 104-212. The step adds 16
  `v_add_f32` (2 of them packed) to 32 MFMAs (gfx950 64x64). VERIFIED(compile); the device accuracy and timing are
  in the staged job.

### 2026-12-11  wrw: packed channels-last x and dy transposed per slice  [open]
- Evidence (gfx950 re-run, e467033c0cf): conv_winograd_wrw engine level 0.948; the four layers below 0.8 are all
  packed channels-last (VAE-class 768x768 K 3 bf16 0.697 matched 0.722 on the same F(3,6) config, an
  efficientnet-class 120x120 fp16 0.725, VAE-class 768x768 K 128 bf16 0.739, a video-VAE-class 320x320 bf16 0.767),
  and 22 of the 25 below 0.95 are.
- Root cause: the x and dy transforms map lanes to consecutive tiles along W (64 tiles x 4 channels a block) and
  read x and dy through their strides. On packed channels-last a lane's patch element is r x C elements from its
  neighbour's, so every load of the r = 6 x transform's 64 touches 64 cache lines for 2-4 useful bytes each, and
  on the 768x768 layers (1.2 GB of x, past the 256 MB MALL) the lines come from DRAM. The original transposes
  packed channels-last x and dy to packed NCHW first (k5wTranspose) and reads them coalesced. The GEMM and dW
  passes are the same kernels on both sides.
- Change: the wrw plan transposes packed channels-last x and dy (C > 1, K > 1) a batch slice at a time with
  `conv_transpose` into workspace regions `xs` / `ys` of one slice (inside the workspace cap), and binds the
  transforms to them with packed NCHW strides. Other layouts read in place as before; the dW pass's fix-up keeps
  the graph's tensors. Descriptor: `conv_transpose` as an auxiliary. Host test: the staged plan.
- Kernel code unchanged (VERIFIED(compile): no kernel source change). Device timing: the staged job.

### 2026-12-11  coop stride-2 backward data: the original's row scatter  [open]
- Evidence (gfx950 re-run, e467033c0cf): conv_winograd_bwd's four slowest layers are stride-2 backward data on
  the coop F(3,2) form (`m 3`, MFMA, the original's `m2n2k1h` config on both sides): a hrnet-class 64x64 32-channel
  fp16 layer 0.772 (matched 0.775), a grouped regnet-class 128x128 layer 0.787, a 256x256 64-to-128-channel layer
  0.873 and a hrnet-class 14x14 layer 0.878.
- Root cause (the run's own code objects, gfx950): the port's epilogue scatters each virtual channel's 3x3 output
  through `store_out`: a 4-term 64-bit dx offset, a window test and the dx liveness test (W.live_bwd2) per element,
  a lane per virtual channel. The kernel: 223 `v_mul_lo_u32` and 240 `v_mad_u64_u32` (the original's 27 and 16),
  16 MFMAs to the original's 64 (2 channel chunks of 16), so on these 1-2-chunk layers the epilogue is most of the
  item. The original's thread owns one real channel's two column phases of a row parity and writes 3 rows of 6
  contiguous dx columns from one row offset, with the rows' and columns' masks formed once per tile.
- Change: `k5/coop.lua` mode 2 takes the original's mapping (`scatter2_tile`, `scatter2_rows`; the fix-up walk
  follows it). Each row's Z values are read from LDS a row at a time behind an opaque tile index (6 live values,
  not the tile's 18) and the column masks are opaque copies at the stores (hoisted, they became 64-bit lane masks
  that spilled and reloaded at every store: 339 `v_readlane`). Element stores: the original's paired dword stores
  took the 1024-thread `m1 n4 k4` configs from 6 to 20-36 VGPR spills (gfx950).
- Compile, base -> this (VGPRs / VGPR spills / scratch bytes / SGPR lane spills), every shipped mode-2 coop vector:
  - gfx950 f16 m2n2k1 145/0/0/44 -> 145/0/0/49; m1n2k1 117/0/0/42 -> 117/0/0/48; m2n2k2 145/0/0/48 -> 145/0/0/52;
    m1n4k4 128/6/28/52 -> 128/6/28/55. bf16 m2n2k1 153/0/0/47 -> 153/0/0/54; m1n2k1 113/0/0/47 -> 113/0/0/49;
    m1n4k4 128/12/52/54 -> 128/12/52/60.
  - gfx942 f16 m2n2k1 157 -> 157 (44 -> 49 lanes); m1n2k1 117 -> 117; m2n2k2 145 -> 145; m1n4k4 128/7/32/52 ->
    128/6/28/55. bf16 m2n2k1 154 -> 154; m1n2k1 114 -> 114; m1n4k4 128/10/44/56 -> 128/11/48/61 (the one growth, on
    a config that already spills).
  - gfx1201 (WMMA) f16 143 / 139 / 223 / 190 and bf16 136 / 135 / 183 VGPRs unchanged, no spills; SGPR lane spills
    +5 to +8.
  - gfx950 f16 m2n2k1 (the measured config): 4538 -> 3074 instructions, VALU 2999 -> 1791, SALU 1068 -> 845; the
    channel loop unchanged (isa_stats loop counters equal). Occupancy unchanged everywhere. VERIFIED(compile);
    correctness (kernel-tree stride-2 bwd vectors with their non-finite twins) and timing: the staged job.

### 2026-12-13  Backward-weights GEMM, mfma16: rows padded by 8 bytes, not 16  [done: static; speed pending A/B]
- Cause (static LDS audit of 14f65095679, Finding A): the GEMM stage's tiles were `BK + 16 bytes` apart. The mfma16
  fragments are 4 bytes a lane (f32 16x16x4) or 8 (16-bit 16x16x16); at a 16 x odd byte pitch two rows of a read pass
  share each bank (2-way).
- Change (`k5/wrw.lua`): pad 8 bytes on atom mfma16 (stores claim 8-byte alignment: `ds_write2_b64`); fma (16-byte
  reads), mfma16k32 (gfx950, 16-byte fragments) and wmma keep 16. The descriptor's LDS constraint stays (it now
  over-estimates by 8 bytes a row).
- Model (loop LDS cycles before -> after): f32 optype 128x128x32 232 -> 128 (= floor) on gfx90a / gfx942 / gfx950
  (the optype of the bf16 / f16 r 4 / 6 graphs' winners); f16 optype 128 -> 96; mfma16k32 and fma unchanged.
- Speed: port-vs-port A/B staged (r3-lds).

### 2026-12-14  coop stride-2 forward (mode 1), pf 0: the transform waited for the next chunk's U  [open: speed A/B]
- Evidence (gfx950 round-2 acceptance, 4e216bfdee2): stride-2 forward coop F(3,2) layers below 0.95: a dense 512-channel
  32x32 layer at N 8 0.858 (the port's pick m1n2k1h 166 us against the original's m2n2k1h 143 us; matched m2n2k1h
  0.85, m1n2k1h 0.99) and an N 1 14x14 layer 0.937 (m1n2k1h on both sides).
- Root cause (gfx950 ISA of `f16 coop m 3 m2n2k1h pf 0`, against the original's code object of the same config):
  per chunk both run 16 MFMAs, 100 VALU, 16 buffer loads, 8 LDS writes; the original's loop is unrolled by two with
  compile-time V parity, the port's is rolled, at the same per-chunk counts (184-188 instructions). The difference is
  the wait before the transform: the port's chunk step puts the next chunk's transform under `if more` (pf 0, the
  last chunk reloads itself), and the backend sank one of the eight input row loads (a dwordx2) into that block,
  behind the 8 U-fragment loads issued at the end of the MFMA section, so the transform starts with `vmcnt(0)`: every
  chunk waits for the next chunk's U. The original waits `vmcnt(9)` / `vmcnt(8)`: only the input rows. m1n2k1h has
  the same sunk load (4 U loads). Stride-1 (mode 0) and stride-2 backward data (mode 2) do not sink it (`vmcnt(8)`).
- Change (`k5/coop.lua`): mode 1 pf 0 with packed fp16 transforms runs the last chunk as a step of its own after
  the loop (no loads: the original's single loop reloads it), so every loop trip transforms unconditionally and the
  input loads stay ahead of the U loads. Excluded, by compile evidence: modes 0 / 2 (no sink; the extra step costs
  gfx950 m2n2k1 +2 VGPRs and +4 to +9 SGPR lane spills); bf16 / unpacked transforms (gfx942 bf16 m1n2k1 122 -> 165
  VGPRs, m2n2k1 163 -> 207, as the original found for its peeled chunk); configs with idle transform waves
  (JW < WAVES, m1n4k4: the transform keeps its per-wave branch, the load still sinks into it, and the step cost a
  VGPR spill).
- Compile (VGPRs / SGPR lane spills, base fa647d95389 -> this; no VGPR spills, no scratch on any):
  - gfx950 f16 m2n2k1 151 / 37 -> 157 / 36 (transform wait `vmcnt(0)` -> `vmcnt(8)`, loop 188 -> 184 instructions);
    m1n2k1 110 / 32 -> 116 / 31; m2n2k2 and m1n4k4 unchanged (idle transform waves: excluded). Occupancy unchanged
    (3 and 4 waves a SIMD).
  - gfx942 f16 m1n2k1 111 -> 118; m2n2k1 151 -> 155; m2n2k2 unchanged. bf16 unchanged (excluded).
  - gfx1201 (WMMA) f16 m1n2k1 177 -> 178, m1n2k2 135 -> 136, m1n2k4 135, m2n2k2 219 -> 220; same allocation
    granule. VERIFIED(compile); timing: the staged gfx950 A/B.

### 2026-12-14  coop pf 1 on 1-2 chunk layers: per-item accumulator zeroing  [reason recorded; not changed]
- The original's packed fp16 configs peel chunk 0 (PEEL): its MMAs start from zero (inline constant). The port's loop
  carries zeroed accumulators into every item: 64 `v_mov` a wave at m2n2 (137 zero moves in the gfx950 m2n2k1 pf 1
  item loop; the original's whole kernel has 30), a large part of a 2-chunk item (32-channel groups, 32 input
  channels).
- Tried: chunk 0 out of the loop from zero accumulators (items of two or more chunks). It removes the moves (16 MMAs
  from zero) but the third copy of the step raises SGPR pressure: gfx950 m2n2k1 pf 1 SGPR lane spills 49 -> 59 and
  3 `v_readlane` in the channel loop, m4n2k1 pf 1 68 -> 78 and 10 in the channel loop (the many-chunk layers'
  config). Not kept: those layers carry far more usage than the 1-2 chunk ones, and on the latter another jitkc
  engine is faster anyway (grouped: conv_group; 32-channel stride 2: conv_direct).

### 2026-12-14  coop stride-2 forward pf 0 last-chunk step: measured, scoped to MT >= 2  [done]
- gfx950 port-vs-port A/B 68863154 (base fa647d95389, port 0ce44e2dcd3; quartile spreads 0.3-2.3 %):
  - m2n2k1 matched 1.229 (dense 512-channel 32x32 layer at N 8: 164.5 -> 133.8 us, below the original's 139-143 us);
    engine level that layer 1.188 (157.5 -> 132.6 us, the port's pick moves from m1n2k1 to m2n2k1) and a 32-channel
    56x56 layer at N 64 1.151 (21.0 -> 18.3 us, same move).
  - m1n2k1 (MT 1, 4 U loads a chunk) slower: a 512-channel 8x8 layer at N 8 0.898 (135.9 -> 151.3 us, spreads
    0.5 / 0.9 %), others 0.967-0.990, matched 0.98-1.01. Not root-caused.
  - Controls unchanged within 1.3 % (excluded configs m2n2k2, m1n4k4; stride-1 coop pf 0 / pf 1).
- Change: the last-chunk step applies to MT >= 2 only. m1n2k1 compiles to the base's code again (gfx950 ISA
  identical: 110 VGPRs, 32 SGPR lane spills; gfx942 111 / 32); m2n2k1 stays at 157 / 36.

### 2026-12-15  Multipass GEMM: explicit packed FMAs on CDNA2+  [rejected: measured]
- Symptom (gfx942 acceptance, 2b6847bfef0): bf16 backward data at 2560 -> 1280 channels on 8x8 (8 images) ran
  0.62x of the original with the same multipass config forced (773 against 446 us); 12x12 (2 images) 0.64x.
- Tried: the GEMM stage's FMAs as explicit `vec<f32,2>` pairs (`v_pk_fma_f32`), since the SLP vectorizer paired only
  half of them (128 `v_fmac_f32` + 64 `v_pk_fma_f32` an inner loop against the original's 128 `v_pk_fma_f32`).
- Measured (gfx942 port-vs-port A/B 68880592): forced 128x64x8 on the 8x8 layer 775 -> 754 us (1.027x; the
  original 446 us); engine level 0.988x (8x8, the port's 64x64x8 pick) and 0.999x (12x12), within the spreads. The
  64x64 GEMM tiles lost a wave by registers (64 -> 67 VGPRs, 8 -> 7). Reverted.
- Finding: the FMA issue count is not this layer's bottleneck; the 1.7x gap against the original is elsewhere in the
  multipass chain (transform stages or the GEMM's memory side). Open.
