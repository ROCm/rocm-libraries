<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# conv_winograd — Winograd 3x3 convolution: multipass, fused, register and cooperative forms, all three directions

> Engine ids: `jitkc:conv_winograd_fwd`, `jitkc:conv_winograd_bwd`, `jitkc:conv_winograd_fwd_bf16`,
> `jitkc:conv_winograd_bwd_bf16`, `jitkc:conv_winograd_fwd_f43`, `jitkc:conv_winograd_bwd_f43`,
> `jitkc:conv_winograd_wrw` · Kernels: `conv_winograd.jitkc` (the six forward-form engines),
> `conv_winograd_wrw.jitkc`, modules `modules/k5/` (`wino`, `multipass`, `fused`, `coop`, `sreg`, `wmma`, `wreg`,
> `wrw`) · Descriptors: `conv_winograd_*.jitkcd.json` · Auxiliaries: `conv_common/conv_copy_strided`,
> `conv_common/conv_transpose` · Planner: the hip kernel provider's `src/engines/jitkc/conv/winograd/JitkcConvWinograd.{hpp,cpp}` ·
> Journal: [NOTES.md](NOTES.md)

This is the jitkc port of the hip kernel provider's `CONV_WINOGRAD` engine family (K5) at conv branch commit
59049d015af. The algorithms, variants, catalogs and plans are the original's. This document describes the port as it
is: where it follows the original, where it differs, and what is measured.

## At a glance
- **What:** Winograd minimal filtering for 3x3 filters.
  - Forward and backward data: F(2,3) for every dtype; F(4,3) for fp32 multipass only, in the `_f43` sibling
    engines; F(3,2) on the four 2x2 phase sub-filters for stride 2.
  - Backward weights: F(3,2), F(3,4) and F(3,6), by duality with F(r,3).
- **Covers:**
  - fwd/bwd: 2-D 3x3, stride 1 or 2 (the same on both axes), dilation 1, groups, any padding, both convolution
    modes, any layout and strides. fp32 and fp16; bf16 in the `_bf16` sibling engines.
  - wrw: stride 1, fp32 / fp16 / bf16 under per-dtype accuracy rules.
  - No 1-D or 3-D, no other filter sizes, no TF32 form.
- **Variants** (the `variant` knob of the six forward-form engines):
  - `multipass`: filter, input and output transforms around a batched GEMM; every target.
  - `fused`: one persistent VALU kernel; every target; `v_dot2_f32_f16` on fp16 channel pairs.
  - `sreg`: register-operand VALU, wave64 gfx9: the transformed input stays in the lane, U is a wave-uniform
    scalar-cache operand.
  - `wmma`: fused WMMA, gfx11 / gfx12, fp16 / bf16: U and V staged in LDS.
  - `wreg`: WMMA with register-built operands, gfx11 / gfx12, fp16 / bf16: the input transform lands in the B
    fragments, no LDS and no barrier in the channel loop.
  - `coop`: cooperative MFMA (CDNA) or WMMA (gfx11 / gfx12): the block transforms each input chunk once. The
    transform-row layout serves both families; the 16-bin layout (`bins 16`) serves RDNA fp16.
  - `conv_winograd_wrw`: an F(3,r) GEMM per Winograd position on FMA thread tiles, MFMA 16x16 (gfx9), MFMA
    16x16x32 (gfx950) or WMMA (gfx11 / gfx12).
- **gfx1250** (compiled, not yet run on gfx1250 hardware), the original's native forms:
  - multipass: the GEMM on the exact-fp32 16x16x4 WMMA (`catom` `wmma125`, the original's atom 5; F(2,3), F(3,2)
    and F(4,3), the original's 128x64x8 and 64x64x16 tiles);
  - `wmma`, `wreg` and `coop` on the native atoms (the original's atom 4): fp16 / bf16 on the 16x16x32 WMMA, a
    32-channel chunk a step; `wmma` also fp32 on the exact 16x16x4 WMMA, a 4-channel chunk. F(2,3) only, the
    original's gfx1250 lists (wmma 2 per dtype, wreg 4 fp16 / 2 bf16, coop 8 fp16 / 5 bf16).
  - Not ported: the dilated `CONV_WINOGRAD_ND_FWD` engine (a family of its own).
- **Precision:** every engine reports the `winograd` numerical note, with `winograd_tile_4x4` on the fwd/bwd and
  bf16 engines, `winograd_tile_6x6` on the F43 engines, and both on `conv_winograd_wrw` (F(3,2) and F(3,4); its
  F(3,6) has an 8x8 tile, which no note names). Transforms in fp32, 16-bit operands rounded once after
  their transform (except the input transform of `f16math` configs), fp32 accumulation, float multiply-adds
  contracted as in the original. An output whose window lies wholly in padding is exactly 0 (PyTorch's NaN there
  from a non-finite filter value). Non-finite outputs follow PyTorch (rewritten with the direct sum; "Numerical
  precision"). Deterministic.
- **Status:** correctness clean on gfx90a and gfx1201 for all seven engines (kernel tree tests, provider tests,
  engine-pinned integration lanes). Performance against the HIP engine measured on gfx942 (see "Measured status").

## Why it exists
- 3x3 stride-1 layers are the bulk of CNN and UNet-class FLOPs. F(2,3) cuts multiplies 2.25x, and on VALU-bound or
  fp32 paths (gfx906, RDNA fp32, NCHW fp16 on CDNA) that beats any direct or GEMM form.
- MIOpen's fast Winograd kernels are binary-only assembly, NCHW-only and fp16- or fp32-only per family, with no
  bf16. The HIP engine is one readable source with runtime shapes for every arch, layout and dtype; the jitkc port
  carries it to the jitkc kernel language, built from the tree with no prebuilt kernels.
- Backward weights by Winograd is a 4x-5x multiply reduction where exact direct backward weights runs FMA.

## How it works
**Forward form.** Every forward and backward-data launch is a forward problem: src → dst, a 3x3 correlation with
top/left padding (`ph`, `pw`, which may be negative).
- Backward data: src = dy, dst = dx, padding 2 - p. The filter pass rotates the filter 180 degrees and swaps its
  K/C roles in its address walk, and reflects it for true convolution.
- Stride 2 runs as F(3,2) on the phases. The four 2x2 phase sub-filters form one stride-1 convolution over 4x the
  channels. Forward gathers phase (ph, pw) of x as virtual channel 4c + 2ph + pw while loading; backward data
  scatters virtual output channel 4c + phase into dx while storing (`k5.wino` `gather_filter`, `in_offset`,
  `k5.multipass` `store_out`).

**F(m,3) per tile:** Y = Aᵀ [ (G g Gᵀ) ⊙ (Bᵀ d B) ] A. Each of the (m+2)² Winograd positions ("bins") is an
independent GEMM over input channels. `k5.wino` holds the 1-D transforms (Lavin's F(2,3) and F(4,3), F(2,3)'s Bᵀ for
F(3,2)) in the original's operation order: columns first, then rows.
- **multipass:** filter transform U[G][P][K][C]; input transform V[G][P][C][T]; batched GEMM M = U·V per (group,
  position), fp32 accumulate; output transform to dst. The batch is sliced to keep V and M under the workspace limit
  (2 GiB by default; `HIP_KERNEL_PROVIDER_CONV_WINOGRAD_WORKSPACE_MB` overrides). An `llc` config slices instead to
  fit the RDNA last-level cache (MALL size per chip; `HIP_KERNEL_PROVIDER_CONV_WINOGRAD_LLC_BYTES` overrides).
- **persistent variants (fused, sreg, wmma, wreg, coop):** one kernel loops over items (group, BK output
  channels, BT tiles). Per input-channel chunk it loads the patches, applies Bᵀ d B, multiplies against the
  pre-transformed U, and applies Aᵀ M A in the epilogue straight to dst. A filter pass writes U in the layout the
  variant reads.

**Backward weights F(3,r)** (`conv_winograd_wrw`): dW = Gᵀ [ Σ_tiles (A g Aᵀ)_dy ⊙ (Bᵀ d B)_x ] G, using F(r,3)'s
matrices. x patches go through F(r,3)'s data transform and r x r dy tiles through its transposed output transform; a
GEMM per position runs over all tiles, split over tiles into fp32 partials summed in launch order; then dW = Gᵀ M G
with the true-convolution reflection. r = 2, 4, 6 give 2.25x, 4x and 5.06x fewer multiplies.

## Implementation design
- **One descriptor per engine, one launch per `stage` knob.** The six forward-form descriptors share
  `conv_winograd.jitkc`; the `variant` knob is the original's `CONV_WINO_VARIANT` and the `stage` knob one launch
  of it (`main`, `filter`, `input`, `output`; wrw: `x`, `dy`, `main`, `out`). The planner runs every stage of a
  catalog entry through the own-kernel knob overlay, so the passes ship with the entry.
- **Layouts.** The multipass transforms, the fused kernel and the filter passes address the graph's tensors
  through their strides, so they stage nothing (the original stages anything but its config's packed layout). The
  `layout` knob keeps the original's multipass thread mapping and admission rule. The row-load variants (coop,
  sreg, wmma, wreg) need W-contiguous input rows; other layouts are staged to packed NCHW by the `conv_transpose`
  (packed channels-last) or `conv_copy_strided` auxiliaries. Backward weights transposes packed channels-last x
  and dy to packed NCHW a batch slice at a time (`conv_transpose`, workspace regions `xs` / `ys` of one slice, as
  the original's `k5wTranspose`): its transform lanes walk tiles along W, so read in place each lane's element
  sits a channel row from its neighbour's. Other wrw layouts are read in place through their strides; the dW
  pass's non-finite fix-up always reads the graph's x and dy.
- **fused (VALU):** the next chunk's patches and U load during the current Hadamard; Bᵀ d B goes to
  double-buffered LDS; the per-bin Hadamard is a register-blocked BK x BT GEMM (`tm` x `tn` micro-tiles). `pf 1`
  prefetches two chunks ahead; the RDNA 8x16 micro-tile reads 0.75 LDS bytes per FMA.
- **coop (cooperative matrix core):** the block transforms each 16-channel chunk once into LDS (swizzled against
  bank conflicts). Transform-row layout: wave w owns row w % 4 (4 bins) and a K slice; A fragments come from a
  fragment-major U, one contiguous run per fragment, a chunk ahead; the epilogue folds 4 bins to 2 values per row
  through LDS. One body serves `std.mma` atoms: wave64 MFMA 16x16x16 and wave32 WMMA 16x16x16, and gfx1250's
  16x16x32 WMMA with 32-channel chunks (transform-row layout, F(2,3); unswizzled V; 4 waves a SIMD). `sb 1` (CDNA)
  keeps one V buffer.
  - **gfx1250 row loads.** gfx1250 checks a buffer load's whole vector against the resource's size (the original,
    run on gfx1250 hardware): a 12-byte row load straddling the end of the input returns zero for its in-range
    dwords too. On gfx1250 every chunk takes the checked load path, which loads a straddling row dword by dword. With `pf 1` the last chunk is a step of its own after the channel loop, and its loads are the next
  item's jobs, first chunk and U, hidden behind that chunk's MMAs and the epilogue (the original's form); `pf 0`
  keeps one loop in which the last chunk reloads itself, as the original does, except the packed fp16 stride-2
  forward gather with two or more A rows a wave (where every transform wave has jobs): its last chunk is a step of its own, so the loop's transform
  is not under a branch the backend would sink an input load into (that load then waited behind the next chunk's
  U loads every chunk; NOTES 2026-12-14).
  - **Output addressing** (both layouts, written in place: F(2,3) and forward F(3,2)): a lane's output tile is
    fixed per item, so its 64-bit dst offset (image, rows, columns, and the lane's first channel) and one i32 mask
    (outputs inside and live, rows and columns inside) are formed once per item (`k5.multipass` `out_tile`). A
    lane's later channels sit at compile-time steps from its first (the original's `ESTEP` form; in the 16-bin
    layout the accumulator row of each slot), so every store is the lane's base plus a scalar offset and one mask
    test (`out_write`), at any dst strides. Where dst has W-contiguous rows of even width, even strides and a
    4-byte aligned base (packed NCHW, wave-uniform test `out_pair`), a 16-bit tile row is one dword store, as in
    the original. Backward-data F(3,2) (mode 2, `scatter2_tile` / `scatter2_rows`) takes the original's mapping: a
    thread owns one real channel's two column phases of one row parity, so a tile row is 6 contiguous dx columns
    written from one 64-bit row pointer; the rows' and columns' live and in-range masks are formed once per item,
    and a row's 6 values are read from LDS a row at a time (a row's Z reads behind an opaque tile index, so the
    rows' reads are not merged and only 6 values are live). Element stores: the original's paired dword stores took
    the 1024-thread `m1 n4 k4` configs from 6 to 20-36 VGPR spills on gfx950.
  - **16-bin layout** (`bins 16`, RDNA fp16 F(2,3)): a wave owns all 16 bins of 16 channels x 16 tiles, so the
    output transform runs in registers; gfx11's 16-element U fragments roll through 4 slots. Built for 6 waves a
    SIMD on gfx1100 / gfx1101 / gfx1151, 4 elsewhere, and the persistent grid counts on the same.
- **wmma:** U staged to LDS a chunk ahead in 16-byte pieces; V double-buffered in LDS by a lane quad a 4x4 patch
  with the row pass by DPP; 16 bins over the waves; the output transform through LDS 32 channels a pass.
  - gfx1250 (the original's native form): a chunk is the atom's K (32 channels fp16 / bf16, 4 fp32); U is not
    staged: each wave loads its A fragments straight from the filter pass's buffer (a lane's 16 or 2 channels as
    one run), so the two V buffers and the epilogue keep the original's 64 KiB.
- **wreg:** a wave owns one transform row (or half of one, `bins 2`) for 16 tiles; it builds its B fragments from
  the loaded input rows in registers (gfx11 trades the other half-wave's channels by `v_permlanex16`; gfx1250 takes
  32-channel chunks, a half-wave its own 16, no exchange), and its U fragments load straight from global. With every input stride even the column pass runs on the loaded dwords (one
  `v_perm` a column and channel pair). Input rows load as aligned dwords: the chunk's channel offset is the scalar
  offset and the lane carries the rest, biased by a padding-sized amount past the first chunk so it is never
  negative; chunks within reach of either end of the input read per element.
- **sreg (wave64 gfx9):** lane = tile, a wave per transform row; U through the scalar cache; items within reach of
  either end of the input read per element (two copies of the channel loop, chosen per item).
- **Planner.** `JitkcConvWinograd.cpp` gates the problem (2-D 3x3, dilation 1, equal stride 1 or 2, counts and
  extents within 32 bits), forms the forward problem, and builds the plan of each catalog entry: workspace regions
  carved from one allocation (no engine allocates), staging launches, the filter pass, then one launch (or pass
  sequence) per batch slice. Persistent grids: 2 blocks a unit for fused, sreg, wmma and wreg; coop about 1024
  resident threads a unit, capped on CDNA by the kernel's waves per SIMD and LDS (160 KiB a CU on gfx950, 64 KiB
  earlier), and the 16-bin layout's own budget. Items run K blocks fastest, or tile blocks fastest on RDNA when a
  group's U is ≥ 4 MiB. No GPU work happens at plan time.
- **Large tensors.** Persistent variants slice the batch so one slice's input and U stay under 2^30 - 2^20 bytes
  (their out-of-range buffer offset); multipass and wrw slice under the workspace limit. Offsets past 2^31 elements
  run through 64-bit image strides (the kernel tree tests run a case past 2^31).
- **Catalog.** Policy: the original's lists, limited by rules. Multipass GEMM tiles by rule (`bm`, `bn` 64 or 128,
  `bk` 8 or 16, 256 threads: 8 tiles, the original's 2 among them); fused, coop, sreg, wmma, wreg and wrw keep the
  original's lists; the original's per-chip CDNA coop lists (prefetch, single buffer) and gfx11-only 16-bin list
  are folded into one list per family. Constraints remove configs that spill on a target by rule: the fused 8x16
  micro-tile off non-RDNA, the 128x128x16 multipass tile and fused prefetch off gfx906, the 64-deep WMMA wrw tile.
  Ranking follows the original's declared order: coop, wreg, wmma, fused and sreg, multipass, the llc plan last;
  wrw matrix atoms ahead of FMA tiles.
- **Codegen notes.** Lane-derived epilogue offsets are taken from an opaque copy of the thread id, so they are
  recomputed per item instead of hoisted out of the persistent loop and kept live across the channel loop (that
  hoisting spilled the WMMA forms). Float ops are built with the contract flag (see "Numerical precision").
  The coop kernels run at the 106-SGPR limit: their loop-invariant scalars (the stores' stride multiples among
  them) spill to VGPR lanes once, before the persistent loop, and are read back in the epilogue (`v_readlane`),
  as in the original (gfx942 `m4n2k1h` `pf 1`: 44 lane spills, the original 46). The channel loop has none.

## Fusion
The forward engines (`conv_winograd_fwd`, `_fwd_bf16`, `_fwd_f43`) also serve a convolution followed by a chain of
pointwise nodes. The chain runs at hook `y` on (n, k, z, p, q) on the fp32 result before its single rounding, in
the launch that writes y:

| Variant | Where the epilogue runs |
|---|---|
| multipass | the output pass |
| fused, sreg, wmma, wreg | the in-kernel output transform |
| coop (transform-row and 16-bin layouts, F(2,3) and F(3,2)) | the in-kernel epilogue |

A plan that slices the batch applies the epilogue on every launch that writes y; the kernels add the slice's first
image to the hook's n. An output whose window lies wholly in padding is exactly 0 from the convolution and gets the
epilogue of 0. The filter, input and GEMM passes and the staging copies take no epilogue. Backward data and backward
weights decline fused graphs.

## Strengths and weaknesses
The port's measured standing against the HIP engine is under "Measured status". The HIP engine's measured
profile, which the port inherits by design:
- **Strong:** NCHW fp16 on gfx90a / gfx908; fp32 backward weights on detection-class layers; gfx906 backward
  weights.
- **Weak:** RDNA fp16 small-C layers against MIOpen's Fury / Rage kernels (VALU per WMMA); RDNA fp32 large layers
  where F(2,3) runs; gfx906 fused; CDNA small-C against Rage.

Port-specific register use: in the compile sweep of every catalog vector on its targets, the vectors with VGPR spills
number 17 fwd, 19 bwd, 4 + 4 bf16, 0 F43 and 0 wrw. The largest are coop configs: CDNA m1 n4 k4 (16 spills at the
1024-thread block's 128 VGPRs; the HIP engine spills 29 there), gfx1100 m2 n2, and bf16 F(3,2) m1 n4 k4 on CDNA.

## Numerical precision
- **Error model.** Winograd's rounding error scales with the magnitude of the whole tile it shares (Σ|products|
  over the neighbourhood), not with the output alone; the transforms' coefficients (up to 8 and 1/24 for F(4,3))
  grow it; that is what the `winograd` note declares.
- **inf / NaN: PyTorch's.** The transforms add and subtract every input of a tile, so an infinity meets another of
  opposite sign or a structural zero (inf - inf, 0 x inf: NaN) and reaches tile neighbours that the direct sum does
  not; a filter infinity makes every transformed filter value of its channel pair NaN. The direct sum is PyTorch's:
  forward multiplies the padding's zeros (PyTorch's padded convolution, 0 x inf = NaN), backward data sums only the
  dy elements whose window holds the output, and backward weights multiplies the padding's zeros. So every
  non-finite Winograd output is rewritten with the direct sum (`k5.wino` `exact`: f32, channels then taps, through
  the graph's strides), and a finite one is the Winograd value, unchanged (a non-finite input in an output's direct
  window always leaves the Winograd output non-finite).
  - Forward and backward data, persistent kernels (fused, sreg, coop's CDNA epilogue): each item's stores fold
    their values into a probe local to that epilogue (probe + y x 0: NaN once any output is an infinity or NaN;
    one FMA an output, no branch), and a ballot of the NaN probes sets the wave's flag, one SGPR carried through
    the loop. After the persistent loop, the lanes of a flagged wave re-walk their own outputs with the loop's
    mapping (rolled, no LDS; the thread id rebuilt from the wave index and the lane), read each back and rewrite a
    non-finite one with the direct sum. Nothing of the fix-up is in the loop body (there, its registers and
    branches cost fused 12 %, gfx950, same node), and no VGPR is live across the loop: a per-lane probe and thread
    id carried through it took fused f32 past 128 VGPRs, 4 to 3 waves a SIMD on CDNA, and 10 % (gfx950). fused's
    direct sum reads its source and filter through 32-bit offsets (its plan keeps the launch's input span and the
    filter's below 2^31 elements, declining a filter past it), which keeps its SGPR lane spills, and with them the
    VGPR that holds them, at 0.
  - The other writers (multipass output stage, wmma, wreg, coop's RDNA 16-bin epilogue) run their stores under
    `k5.multipass` `guard` / `out_write`: one probe a tile, the non-finite outputs marked before the stores, one
    rolled pass after them. An output whose window lies wholly in the padding gets the direct sum too when its
    Winograd value is non-finite (forward: NaN from a filter infinity times the padding, as PyTorch's).
  - Backward weights: the dW pass folds its nine taps into a probe; a NaN probe runs a rolled pass that sums each
    non-finite tap directly over the whole batch (the pass's `ni` is the graph's N, x and dy at image 0).
  - The direct sums cost nothing on finite data beyond the tests; on a poisoned tensor they are a direct convolution
    of the non-finite outputs (a fully NaN filter channel: that channel's outputs at direct-convolution cost).
- **Accumulation:** fp32 everywhere. Transforms are fp32, 16-bit operands are rounded once after their transform;
  `f16math` configs (fp16 `wreg`, `coop`, `sreg`) do the input transform in packed fp16 (two roundings).
  - Backward weights, fp32 graphs' F(3,4): the GEMM sums each step's tiles (BK) into fresh accumulators and adds
    them to the running ones (two levels), so a dW element's fp32 chain is a step plus the step count, not the
    split's tiles. The chain is that form's largest error term on long splits: on a dense 19x19 layer at N 16 (448
    tiles in one split) the original and the single-chain port both measure c 4.39 against the fp32 band's 4 (the
    same worst element); an fp32 emulation of the passes puts the worst element at 3.6e-4 with one chain, 1.2e-4
    with two levels and 6.5e-5 with exact accumulation. Cost: the configs' accumulators twice (gfx950 64x64 32
    `tm 2 tn 2` 48 -> 72 VGPRs; 128x128 `tm 4 tn 4` 150 -> 216, 3 -> 2 waves a SIMD; gfx942 the same tile 150 ->
    272, where its 36 KiB of LDS already holds it at one block a CU). F(3,2) and the 16-bit graphs keep one chain:
    their error sits inside their bands and equals the original's.
- **Contraction.** The HIP engine's kernels are compiled with HIP's default `-ffp-contract=fast-honor-pragmas`:
  every float multiply-add may fuse into an FMA, and the transforms compile to FMAs. The port builds every float op
  of both kernel files with LLVM's contract flag (`jitkc.fast_math("contract")`), so its transforms round as the
  original's; on gfx90a the F(4,3) input and output transforms compile to the original's instruction mix (input 72
  FMA / 27 mul / 120 add; output 30 FMA / 3 mul / 70 add). Without it every product rounded separately: on four
  depthwise F(4,3) fp32 graphs (same device inputs, gfx90a) the uncontracted port's worst elements were 3.30e-5 and
  2.97e-5 where the original's are 2.58e-5 and 2.73e-5 at the same coordinates, and equal on the other two.
- **Integration tolerance.** The hipDNN integration harness grades an engine that states `WINOGRAD` with an added
  term on its outputs. Backward weights: its own F(3,r) growths (F(3,2) 1.63, F(3,4) 6.96, F(3,6) 21.2), over the
  tiles, the larger of the smallest stated tile on operands of the I/O type (fp16 graphs' F(3,2) on fp16 operands)
  and the largest on float operands (fp32 graphs' F(3,4); the 16-bit graphs' F(3,4) and F(3,6)); the 13 fp16 cases
  that needed 1.27-1.67 eps sigma0 on gfx1201 get 6.54. Forward and backward data: one rounding of every transformed operand to the I/O type, the fp32
  channel sum in the transform domain, and the rounding inside the transforms in their contracted order, scaled by
  the form's growth (F(2,3) 1.36, F(3,2) 1.63, F(4,3) 25.7 for `winograd_tile_6x6`). The in-transform term matters
  where a group has few channels: on depthwise F(4,3) fp32 the HIP engine itself reaches 2.58e-5 / 2.73e-5 /
  2.72e-5 / 2.60e-5 (worst elements of 1.6-2.4M outputs), past the bound without it (2.52e-5). An fp32 emulation of
  the transforms shows why: over 2.4M outputs the maximum error is about 8 times the operand-rounding term's w·σ
  while its root mean square is 0.25 w·σ, a heavy tail the operand-rounding term alone does not cover.
- **Test tolerances** in the kernel tree and device tests (the original's, relative to the largest Σ|products| of
  the neighbourhood): fp32 1e-5 for F(2,3) / F(3,2) and 5e-5 for F(4,3), fp16 2e-3, bf16 1.6e-2.
- **wrw admission rules** keep each dtype inside its band: fp16 F(3,2) on fp16 operands (matrix atoms, or `v_dot2`
  FMA) and F(3,4) / F(3,6) on fp32 operands; bf16 on fp32 operands only; fp32 F(3,2), and F(3,4) from 2048 products
  per dW element (below it the form's error floor, the fp32 rounding of its transformed operands and of M grown by
  the transforms, passes the band: the original's 512 admitted a dense 512-channel 20x20 layer at N 2, 800
  products, where the original and the port both measure c 4.28; an fp32 emulation puts c at 3-5.7 from 400 to
  1024 products and at most 2.4 from 2048 on).
- **Lower-accuracy forms as sibling engines** (a caller excludes them by numerical note): bf16 fwd/bwd (matrix-core
  operands round the transformed tiles to bf16) and fp32 F(4,3) (`winograd_tile_6x6`).
- **TF32:** none.
- **Hardware effects.** The matrix forms accumulate in fp32 through the `std.mma` atoms (MFMA, WMMA). No
  architecture-specific rounding or subnormal effect has shown in these kernels' tests so far.
- **Determinism:** fixed-order sums, no atomics. The device tests relaunch every config over a re-filled workspace
  and require the same bits.

## Comparison with MIOpen
The HIP engine's comparison holds for the port's algorithms:
- `ConvBinWinograd3x3U`, `ConvBinWinogradRxS`, `ConvBinWinoRxS<2,3>/<3,2>`, `…RxSf2x3g1`: binary asm for gfx9 /
  gfx10 / gfx11 / gfx12, fp32 and fp16, NCHW; they also serve arbitrary RxS by decomposition and stride 2 by
  decimation.
- `ConvWinoFuryRxS` (gfx11 / gfx12) and `ConvWinoRageRxS` (gfx942 / gfx950 / gfx12): fp16 WMMA / MFMA fused kernels.
  Fury builds B fragments in registers; `wreg` and the 16-bin `coop` take that idea.
- `ConvMPBidirectWinograd` and `ConvWinograd3x3MultipassWrW<3-x>`: readable multipass sources, covered by multipass
  with its own GEMM and both layouts.
- MIOpen wraps NHWC in transposes (`Transposed*`) and has no bf16 Winograd.

## Prior art considered
- **The hip kernel provider's `CONV_WINOGRAD` (K5), conv branch 59049d015af:** the source of every algorithm,
  variant, catalog list and planning rule here, ported to jitkc.
- **MIOpen's asm Winograd families**, as the HIP engine studied them through solver contracts, perf models and
  instruction mixes: F(3,2) by stride phases; Fury's register-built B operands and its keep-U-resident idea;
  packed-fp16 input transforms as the opt-in `f16math` knob.
- **Public Winograd literature:** Lavin and Gray's F(m,r) construction and the standard interpolation-point sets;
  the F(3,4) points were chosen by an fp32 error simulation.

No code was copied from MIOpen.

## Measured status
- **gfx90a:** all seven engines clean: the kernel tree tests (every catalog vector against an fp64 reference,
  including a case past 2^31 elements), the provider's host and device tests, and the engine-pinned integration
  lanes.
- **gfx1201:** all seven engines clean on the same three levels, every RDNA form included (wmma, wreg, the 16-bin
  and transform-row coop layouts, the WMMA backward-weights GEMM).
- **gfx942, gfx950, gfx1100, gfx908, gfx906:** compile sweep clean (every catalog vector on its targets);
  device runs follow the acceptance plan.
- **Performance against the HIP engine, gfx942 (MI325X)** (HIP time / port time, usage-weighted over the internal
  real-model corpus; "matched" forces the same config on both sides):
  - engine level fwd 1.07x, bwd 0.98x, fwd / bwd bf16 2.00x / 1.69x, F43 1.25x / 1.16x, wrw 0.90x; matched 1.47x,
    1.12x, 2.75x / 1.76x, 1.12x / 1.06x and 0.66x.
  - f16 NCHW coop on small-C or small-K layers (stems, narrow heads, grouped 16x16 layers), where Winograd is the
    fastest hipDNN engine, ran at 0.62-0.85 matched in that run. The per-element output address (192
    `v_mul_lo_u32` and 114 `v_mad_u64_u32` in the item path; the original 18 and almost none) is now formed once
    per tile: the `m4n2k1h` `pf 1` kernel has 28 and 8 in the whole kernel (the original 40 and 14). Matched on
    gfx942 with that change (5 alternating rounds, median of 20): 1.05x / 1.05x on the 12-chunk layer (fwd / bwd,
    `m2n4k2h`), 1.02x on a 4-chunk bwd layer; the `pf 1` configs on layers of 1-2 input-channel chunks stayed at
    0.85-0.96 (3-channel stem fwd 0.89, 3-channel bwd 0.85, 32-channel bwd 0.91, grouped 16x16 fwd / bwd
    0.87 / 0.92, 12-chunk bwd `m4n2k1h` 0.96). There the last chunk reloaded itself and the next item's first
    chunk loaded after the channel loop: up to twice the input and U traffic of such an item, its latency exposed.
    The `pf 1` last chunk now loads the next item instead (above); its re-measurement is pending.
  - f32 fused control 1.08x. Channels-last f16 coop 2.1x: the HIP engine stages that layout more slowly than the
    port's `conv_transpose` (the same ratio before the change).
  - wrw on packed channels-last: x and dy staged to packed NCHW as the original does; the gfx950 measurement is
    pending. On every such layer the hipDNN `CONV_WRW` engine is 2-4x faster than both.

## Next steps and deferred ideas
1. Re-measure the coop `pf 1` configs on layers of 1-2 input-channel chunks matched on gfx942 (the last-chunk
   step), then gfx950 and gfx1201.
2. gfx1250: the first hardware run of the native forms (multipass `wmma125` GEMM; K32 / K4 `wmma`, K32 `wreg` and
   `coop`). Their fragments are contiguous runs from `A:k0` on both operands (std.mma's shared-permutation
   contract on gfx1250 16-bit), as in the original.
3. The HIP engine's open items carry over: channels-last backward weights and backward data against MIOpen's
   transpose-wrapped asm; RDNA fp16 small-C against Fury / Rage (VALU per WMMA, per-item job setup); CDNA small-C
   per-item overhead against Rage; gfx906 fused; F(4,3) with points 0, ±1, ±1/2 for less error; TF32 inside the
   cooperative kernel.
4. Register pressure of the remaining spilling coop configs (gfx1100 m2 n2; CDNA m1 n4 k4).
5. The fused, sreg, wmma and wreg kernels still store element by element
   (`store_out`); move them to `out_tile` / `out_write` where a measured gap points there.

## Tests
- `src/tests/engines/jitkc/conv/winograd/kernels/test_conv_winograd.cpp`, `test_conv_winograd_wrw.cpp` (kernel tree, device): every catalog
  vector of each engine, every stage of its variant, against an fp64 reference with the original's tolerances;
  NCHW, NHWC, padded views and rows interleaved by channel; groups, padding 0-2 and asymmetric, odd extents, deep
  channels, true convolution, stride 2; a few persistent blocks so every block walks several items; a case past
  2^31 elements; a relaunch that must reproduce its bits. Each vector's first admitted case runs again with
  infinities and a NaN in the source (one next to the padding) and in the filter (fwd / bwd) or in x and dy (wrw):
  each non-finite output's class against the reference's, which follows PyTorch (forward and backward weights
  multiply the padding's zeros, backward data sums in-range dy only).
- `src/tests/engines/jitkc/conv/winograd/TestJitkcConvWinograd.cpp` (host): the gate, one
  refusal per field; the forward form; multipass, persistent and wrw plans (workspace, slices, staging, grids, the
  F(2,3)-only rule of the register WMMA forms, per-slice epilogue launches, the dW pass's whole-batch `ni`).
- `TestGpuJitkcConvWinograd.cpp` (device): each variant's first admitted config (and the llc plan) through the
  engine's own match, workspace query, prepare and launch, against hipDNN's CPU reference.
  `TestGpuJitkcConvWinogradFused.cpp` (device): fused chains through the forward engines (`_bf16` and `_f43`
  included) on every variant, and on the sliced llc plan with a per-element operand; the kernel tree runs each
  transform class's first vector again with a fused chain.
- Engine-pinned integration lanes, one per engine (`jitkc-conv-winograd-*-<arch>-external-integration`).
