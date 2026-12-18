<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# conv_group_valu (fwd / bwd) and conv_group_valu_wrw: grouped convolution on vector ALU, lanes along the row

> Engine ids: `jitkc:conv_group_valu_fwd`, `jitkc:conv_group_valu_bwd`, `jitkc:conv_group_valu_wrw`.
> Kernels: `conv_group_valu/conv_group_valu.jitkc` (one jkl file, two descriptors: `conv_group_valu_fwd.jitkcd.json`, `conv_group_valu_bwd.jitkcd.json`); `conv_group_valu_wrw/conv_group_valu_wrw.jitkc` (`conv_group_valu_wrw.jitkcd.json`).
> Engines: `src/engines/jitkc/conv/group_valu/JitkcConvGroupValu.cpp` and `JitkcConvGroupValuWrw.cpp`.
> Journals: [`NOTES.md`](NOTES.md) and [`../conv_group_valu_wrw/NOTES.md`](NOTES.md).
> The design is ported from the hip kernel provider's `CONV_GROUP_VALU_FWD / BWD / WRW` (`conv/docs/engines/GROUP_VALU.md`, conv branch 59049d015af).

## At a glance
- **What:** direct convolution on the VALU.
  - A wave owns a small tile of one group's channels.
  - Its lanes lie along the output row.
  - The filter-column halo comes from neighbouring lanes, so each input element is loaded once a row.
  - WRW follows MIOpen's hand-written `ConvAsmBwdWrW3x3` (`conv3x3wrw.s`) design, generalized. FWD/BWD apply the same row layout to forward and backward data.
- **Covers:**
  - Directions: fwd, bwd-data and wrw.
  - Types: fp32, fp16 and bf16, with compute type unset or fp32. There is no TF32 sibling.
  - Layouts: NCHW-family (width packed) and channels-last (channels packed).
  - 1-D, 2-D and 3-D, both convolution modes.
  - Any group count, provided the tile divides the channels a group.
  - Padding, stride and dilation along height and depth are runtime and unrestricted. The descriptor's filter class fixes the width geometry.
  - Tensors past 2 GiB, as long as the images one pass spans stay under 2^31 bytes.
- **Filter classes:**
  - FWD/BWD: 3x3 and 3x3x3, width stride 1 or 2.
  - WRW: 3x3 (width stride 1 or 2), 1x1 and 5x5, plus depthwise-only 5x5 at stride 2 and 7x7.
  - 3-D WRW uses the 2-D tiles with the `d3` variant: one tile per depth tap, rows over the output depth.
- **Row width:** a whole row must fit in one wave (lanes x `p` output columns). Wider rows are declined.
- **Arches:** every jitkc target, VALU only.
  - The halo uses DPP `wave_shr:1` / `wave_shl:1` on wave64 gfx9 and `ds_bpermute` elsewhere.
  - `dot2` needs `fdot2`.
  - The engines keep the HIP engine's per-arch tile split. The `valu` tiles serve gfx906 and gfx908; the `mma` tiles serve every other arch; the WRW depthwise tiles serve every arch. The kernels themselves compile every tile on every target.
- **Instances (catalog policy C, the shipped tiles):** FWD 210 UKDs, BWD 198, WRW 293, each in every dtype and layout the HIP engine ships. Autotune picks among the tiles that serve a problem.
- **Wins when:** a per-group GEMM would leave the matrix tile mostly empty: groups of 4 to 56 channels, 3-D grouped layers, few-channel dense and pointwise wrw, 3-D depthwise wrw, and most wrw on gfx906 (no matrix cores).
- **Loses when:**
  - Channels per group are wide.
  - Pointwise wrw is large (a GEMM).
  - Channels-last grouped layers run on the matrix-core arches.
  - Rows are too wide for a wave.

## Why it exists
- On gfx906, MIOpen's only fast grouped wrw is a per-shape assembly kernel. An implicit GEMM leaves its tiles mostly empty at 4 to 32 channels a group.
- The assembly kernel's limits are too narrow to keep: 2-D, NCHW, 3x3, pad 1, no bf16, even batch for fp16, no 3-D, no large tensors, one code object per shape. The design keeps its schedule and drops those limits.
- 3-D grouped layers otherwise fall to a GEMM fallback. The lane-along-row design runs them an order of magnitude faster (HIP engine measurements, under Strengths).
- The jitkc port brings the design into the kernel compiler:
  - shapes are runtime;
  - only filter geometry and planner-derived access forms are compiled in;
  - the provider compiles each tile on demand for the device at hand.

## How it works
**WRW** (`conv_group_valu_wrw.jitkc`), for a tile of `cb` input by `kb` output channels of one group:

```
wave: acc[cb][kb][fr][fs] (fp32, in registers)
lanes: lane l owns output columns [l*p, l*p+p) of one row and the p*sw input columns under them
for each reduction row (image, output row) of this wave's share:
    load x window (one vector load per channel and filter row), dy (p columns per output channel)
    halo: left/right neighbour lanes' columns via DPP wave shift (wave64 gfx9) or ds_bpermute
    acc[c][k][r][s] += x[c][row*sh + r*dh - ph][col*sw + s*dw - pw] * dy[k][row][col]
end: halving butterfly over the lanes (ds_bpermute) -> LDS sum over the waves in wave order
     -> one split: write dw; several splits: write fp32 partials, which the shared reduce adds in split order
```

- Narrow rows put several rows side by side in one wave. Lanes per row is a power of two, so a row never straddles a lane group.
- **`pass` form:** each lane group of a wave takes its own row of a pass. This supports any height stride, dilation and padding in either layout.
- **`ring` form** (NCHW, unit height stride and dilation, 2-D):
  - A lane group walks a run of consecutive rows of one image.
  - The filter's input rows sit in a register ring unrolled by the filter height, so each input row is read once rather than once per filter row.
  - The next row's loads are issued before the current row's multiplies.
  - A ring pass spans images by items, not rows. The planner bounds its reach accordingly.
- **3-D (`d3`):** the depth tap is a grid axis. Reduction rows cover images x output depth x output rows, and a row whose depth slice falls in padding adds nothing.
- **Partials:** split partials are written in dw's packed logical order `[K][C/G][T][R][S]`, with the filter already reflected for convolution mode. The shared fixed-order reduce `conv_common/conv_split_reduce` (an auxiliary of the descriptor) sums them into dw.

**FWD/BWD** (`conv_group_valu.jitkc`, `stage` knob):

- **`prepare` stage:** writes the filter as fp32 `[group][kb block][ci][t][r][s][kb]` into the workspace.
- **`main` stage:**
  - A wave owns `kb` output channels of one group, and its lanes own `p` output columns each.
  - Per input channel and filter row, a lane loads its input window once, takes the halo from its neighbours, and multiplies every filter column and output channel from registers.
  - The prepared filter is read with wave-uniform scalar loads from one base pointer and constant offsets, so they merge into `s_load_dwordx8` / `x16`.
  - No sum crosses lanes, so there is no reduction step.
- **BWD** is the same kernel over dy:
  - The filter's roles are swapped and reflected, and padding is `span - 1 - pad`.
  - dy is read as if upsampled by the stride.
  - Along the width the upsampling is compile-time (`sw`, `p` a multiple of it), so taps that would read the inserted zeros are never emitted.
  - Along height and depth it is a runtime per-row check, which is the identity at stride 1. Rows are ordered by phase so that a pass's rows mostly agree, and a wave skips filter rows that none of its rows read (ballot).

## Implementation design
- **Modules:** `std.buffer` (buffer resources and loads), `std.shuffle` (`ds_bpermute`, ballot), `std.convert`. The wave-wide DPP shifts are raw `llvm.amdgcn.update.dpp` calls, because `std.shuffle` names only row-level DPP controls. WRW's `dot2` calls `llvm.amdgcn.fdot2` directly.
- **Loads:**
  - Buffer loads go through a wave-uniform resource; there are no waterfall loops, and the scan of every catalog vector flags none. Out-of-range offsets return zero.
  - The access width (16, 8, 4 bytes or one element) is the widest that the window, every stride and the declared pointer alignment all divide.
  - NCHW loads run along the width.
  - NHWC loads run along the channels, one column at a time.
- **Index math:**
  - Offsets are 32-bit within the images one pass spans, added to a 64-bit image base. The engines decline a plan whose pass reach exceeds 2^31 bytes.
  - Per-(filter row, column) offsets are split into a row part and a column part. Written per pair, loop-invariant code motion keeps one register per pair live.
- **Knobs:**
  - **Filter class** (baked): `fd`, `fr`, `fs`, `sw`, `dw`, `pw`.
  - **Tile:** `kb`, `cb`, `p`, `nw`.
  - **Semantic:** `dtype`, `layout`, `direction`, `stage`, and for WRW `ring` and `dot2`.
  - **Planner-derived** (set per problem by the engine's plan, pinned to safe values in the catalog): `vbx` and `vby` (access widths), `ragged` (NCHW, a lane's window can pass the row's end: element loads, elements past the row read zero) and `colmask` (output columns past the row are not stored, or in WRW contribute nothing). WRW adds `d3` (3-D), `split` (write partials) and `onerow` (a pass is one output row: the f32 two-row load lookahead).
  - Every planner-derived knob earns its bake by ablation on gfx942. Element loads in place of the vector forms cost 1.10-1.57x in fwd/bwd and 1.11-1.18x in wrw. Backward data's height/depth upsampling measured within noise as a compiled-in choice, so it is always the runtime check.
- **Ragged rows:**
  - WRW selects the updated sum for columns past the row rather than the x operand. An inf/NaN at a row end therefore cannot reach a tap the reference does not have, and the selected copies do not stay live across the ring.
  - FWD/BWD do not store those columns.
- **Barrier:** WRW's workgroup reduction is an LDS-only barrier.
- **Load order (WRW pass form, gfx942 / gfx950):** on the channels-last 3x3 unit-stride tiles with 64 or more
  accumulators a lane a pass issues dy and the x rows of its first `AHEAD` filter rows before the first multiply, then
  each later filter row's loads before the previous row's multiplies, behind a scheduling fence
  (`llvm.amdgcn.sched.barrier`), with the loaded values converted after the fence. The original issues every row's
  loads before its multiplies; left to itself the machine scheduler sank each filter row's loads to their first use,
  so a pass waited on one memory round trip a filter row. `AHEAD` is every filter row where the accumulators and a
  pass's loads fit 192 VGPRs (c1k8, 16-bit c2k8p4; gfx950 one-pass 8x8 layer 1.09x), else two rows for f32 tiles of 4
  or more input channels (c4k4p8), only where a pass is one output row (the row spans the wave; gfx950 300^2 layer
  1.45x, A/B 68863161), which the planner-derived bucket knob `onerow` (from the rows a pass; catalog default false)
  selects. With several rows a pass, neighbouring rows' filter rows read the same lines, and issued together they miss
  the L1 side by side: on a 40^2 layer (8 rows a pass) the two-row form ran 0.87x with TCP->TCC reads +29 %, L2 misses
  3.4x at equal load instructions and the loads stalled at issue (profiles 68863525 / 68863537), so those passes keep
  the scheduler's order in their own code object: with `onerow` false the object is byte-identical to the one without
  the lookahead (gfx942 / gfx950, compiled from both trees). A run-time branch holding both forms in one object cost
  those passes 0.90x (A/B 68864123: the shared object's registers rose 291 + 35 -> 300 + 44). Other tiles and targets
  keep the scheduler's order and the same code: a compile sweep of every shipped vector with 64 or more accumulators
  found the fence costing a wave on 16 of 83 gfx950 vectors outside these classes (f32 channels- first 1x1 c8k16p4 2
  -> 1 waves, 5x5 c2k2p8 3 -> 2, f32 channels-last c2k8p8 2 -> 1) and on gfx90a c1k8p4 (4 -> 3). The two-row c4k4p8
  objects take 264 + 8 VGPR + AGPR (one wave a SIMD, as the scheduler's 291 + 35).
- **Packed f32 FMA** (every hot loop, on targets with `target.has_packed_fp32`: gfx90a, gfx942, gfx950, gfx1250): the
  accumulators of neighbouring output channels `k`, `k + 1` share the x operand, so each pair is written as one
  `vec<f32,2>` `jitkc.fma` (`v_pk_fma_f32`; WRW's `fma_k` helper, in both forms, and the fwd/bwd loop). Each
  accumulator gets the same FMA in the same order as unpaired, so the results are bitwise the same. Left to LLVM's
  SLP vectorizer only some pairs were packed: gfx90a WRW `pass` bf16 cb4 kb4 p8, main loop 1010 FMA instructions for
  1152 FMAs and 1440 VALU, paired 576 and 876; `ring` 2004 -> 1181 VALU; fwd f16 NHWC kb8 cb2 p4 847 -> 581; bwd
  fully packed (288 `v_pk_fma_f32`, no scalar FMA). Other targets keep the scalar loop and their code objects.
  - Register cost, measured over every shipped tile with `kb >= 2` (no `dot2`) at the planner's aligned overlay on
    gfx90a / gfx942 / gfx950: no VGPR spill or scratch anywhere. WRW register totals rise past 256 on some `ring` and
    f32 NHWC `pass` tiles, which costs nothing on wave64 CDNA (WRW runs one wave a SIMD there, see Occupancy).
    FWD/BWD lose an occupancy step on 3-7 tiles per target (e.g. gfx90a fwd f16 NHWC sw2 kb8 cb1 p8: 4 -> 3 waves)
    and gain one on 6-13. SGPR spills to VGPR lanes (no memory) move both ways; the largest rises are bwd f16 NHWC
    3x3 kb4 cb4 p4 nw2 (gfx90a 31 -> 58, gfx942 / gfx950 29 -> 47), bwd f32 NCHW 3x3 s2 kb4 cb4 p8 nw4 (gfx90a 19 ->
    39), fwd f16 NHWC 3x3 kb4 cb4 p4 nw2 (gfx90a 19 -> 36, gfx942 / gfx950 17 -> 32) and the fd3 kb8 cb1 p2 tiles
    (fwd f32 21 -> 37, bwd 46 -> 56). The device effect is being measured (gfx90a / gfx942 A/B against the unpaired
    loop); NOTES.md 2026-12-09.
- **dot2** (WRW, fp16, NCHW, width stride 1, `p` even, whole-dword accesses): pairs of adjacent output columns multiply on `v_dot2_f32_f16`. The window is kept as dwords, and taps at odd offsets read one half-dword-shifted copy (`alignbyte(hi, lo, 2)`) shared by every output channel.
- **Engine gates** (`admits` / plan), each with a decline test:
  - filter class equals the UKD's;
  - layout matches, with the lane axis packed in both operands;
  - channels per group divisible by the tile (kernel roles, swapped for BWD);
  - wave 32 or 64, and the row fits in one wave;
  - rows and grid sizes fit 31 bits, and sizes fit 32 bits;
  - compute type unset or fp32;
  - `ring` needs unit height stride and dilation and a 2-D problem;
  - `dot2` needs whole-dword windows;
  - the tile ships for the device's arch.
- **Planner (FWD/BWD):**
  - About four workgroups per compute unit along the rows.
  - The plan has two launches: `{stage: prepare}`, then the main stage with the derived knobs overlaid on the UKD's vector.
  - The workspace is the prepared filter only.
- **Planner (WRW):**
  - Splits aim for twice as many workgroups as compute units, each wave doing at least four passes.
  - The fp32 partials are capped at 256 MiB by halving the splits.
  - Reserved plans (see Occupancy below) fill whole rounds where their waves are short: with the reservation `4 / nw`
    workgroups fit a compute unit, so a grid a little past a multiple of `units x 4 / nw` runs a last round on a few
    units. For an unsplit plan whose waves walk fewer than 128 rows, the planner takes the fewest splits whose grid
    fills its rounds to 90 % on average, keeping 8 or more rows a wave (so the reservation stays) and the partials
    cap. On gfx950 (A/B 68863161 against fa647d95389) a 1x1x1 bf16 channels-last layer of 576 tiles (512 resident, 80
    rows a wave) went from two rounds for 1.125 of work to 4 splits, 4.5 of 5 rounds: 1.45x; a 1x1 layer at 32 rows a
    wave 1.15x. Streaming plans lost with the same rule (256 rows a wave 0.81x, 240 rows 0.96x): the split's workgroups stream
    other row ranges side by side, so a line is gone from L2 before its other channel tiles read it (256-row layer:
    TCC misses 2.2x at equal TCP->TCC reads, profile 68863525). They keep one split. The planner mirrors the descriptor's reservation test (CDNA, wave64, channels-last, `wave_rows`); host test
    `ReservedPlansFillTheirRounds`.
  - One split writes dw directly. Several splits write partials to the workspace, followed by a `conv_split_reduce` launch (groups 1, alpha 1, beta 0). Where dw is packed K C/G T R S (indexed like the partials) the shared rule `splitReduceFullLaneRows` (`common/JitkcConvSplitReduce.hpp`) walks it in rows of up to 1024 elements, all 256 lanes busy, instead of rows of the S filter columns; the per-element order is unchanged.
  - The engine allocates nothing; every buffer is a region of the plan's workspace.
- **Occupancy (WRW, wave64 CDNA): one wave a SIMD where channels-last waves stream rows.** When the layout is
  channels-last and each wave walks 8 or more reduction rows (the let `wave_rows`: passes a wave times the ring's
  chunk, from the plan's rows or items a split, the waves a workgroup and the rows a pass, all derived), the
  descriptor reserves the rest of the compute unit's LDS at launch (`launch.dynamic_lds` = the let `occupancy_pad`:
  `target.lds_bytes x nw / 4` minus the reduction array `red_bytes`), so `4 / nw` workgroups share a compute unit.
  The code object does not change.
  - Why the reservation: in channels-last a lane reads one pixel's `cb` channels (4-16 bytes), so a 128-byte line
    serves several channel tiles, which are other workgroups. The line must stay in L2 until they read it. Each wave
    streams its own input rows, and at the two waves a SIMD the register use allows, the waves of a compute unit
    evict those lines: on gfx942 the f32 channels-last 3x3 tile ran with 12.6x the original's L2 misses at equal L1
    reads. Measured matched against the original on gfx942 (parity-gvprobe 68781330 / 68781403, two runs of one
    payload), on three channels-last layers whose waves walk 240-1,024 rows: f32 3x3 300^2 0.36 -> 0.83, f16
    depthwise 3x3 30^2 0.56 -> 1.03, f16 1x1 64^2 0.76 -> 1.26.
  - Why not channels-first: the lanes of a row read consecutive columns, so a wave's loads take whole lines and no
    other workgroup waits on a line it left. The reservation then only removes waves. On gfx950 (acceptance re-run,
    e467033c0cf, reservation on channels-first too) the reserved channels-first plans whose tile allows more than
    one wave a SIMD ran 0.52-0.83x of the original: the worst, a 1x1 `dot2` tile at 120 VGPRs (4 waves a SIMD; the
    original 136, 3 waves) on a grid of 2 waves a SIMD, ran at one wave a SIMD in two rounds, 2.05x the original's
    time at 62% of its board power (796 W against 1,288 W). On gfx942, before the reservation existed, the same
    channels-first 1x1 classes ran 0.83-0.93x or at parity. The non-`dot2` `ring` tiles (gfx950: 274-362 VGPR + AGPR)
    run one wave a SIMD by their registers alone, so the reservation never changed them.
  - Why not below 8 rows: a wave that walks a few rows reads each row about once, so there is no stream to evict,
    and one wave a SIMD leaves only latency (the tile's loads, the butterfly and the store) with nothing to hide it.
    On gfx950 (acceptance pilot, 261afd1a3fa, reservation on every plan) the layers whose waves walk fewer than 4 rows
    ran 0.36-0.89x of the original (the worst a wide dense 3x3 layer on small maps at small batch: hundreds of
    thousands of one-pass workgroups, at one wave a SIMD against the original's 7), those at 4-7 rows 0.88-1.33x,
    and from 8 rows on the reserved plans held 0.82-1.72x with most at parity.
  - On RDNA the pad is 0: a WGP shares its LDS between two compute units, so the same arithmetic would not cap a
    SIMD, and nothing there was measured. gfx1250 (wave32, though its target row says CDNA) gets no pad either until
    the rule is measured there: the rule is keyed on wave64 CDNA. The forward kernel keeps its occupancy: the same
    cap did not help it (0.58 -> 0.62, within noise).
  - A grid a little past a round of reserved workgroups lost a round to its tail (a 1x1x1 bf16 layer at 1.125
    rounds, 0.61x on gfx950); the planner now splits such plans into whole rounds (Planner (WRW)). Layers whose
    whole grid fits one unreserved round are open (Next steps 11).
- **Catalog:**
  - A UKD fixes the direction, dtype, layout, filter class, tile, and for WRW `ring` and `dot2`.
  - Every extent, channel count, group count, and the height/depth geometry stay runtime.
  - The tiles are the HIP engine's shipped set (policy C): the ones that won somewhere in its autotuned sweeps of grouped layers, plus one `kb = cb = 1` tile per class for channel counts no wider tile divides, plus WRW's 106 depthwise tiles (`cb = kb = 1`, 3x3 s1/s2, 5x5 s1/s2 and 7x7; `pass` in both layouts, `ring` channels-first).

## Fusion
- `jitkc:conv_group_valu_fwd` takes a forward convolution followed by a chain of pointwise nodes: the shared jitkc fused epilogue (`JitkcConvEpilogue.hpp`, scale, bias, the activation menu, per-channel, per-element and scalar operands).
- The main kernel's epilogue hook `y` sits on `(n, k, z, p, q)` in i32 and is applied to each fp32 sum before the single rounding at the store, in both layouts.
- The chain's pattern is part of the code object, and its values are by-value params, so one code object serves every graph of a pattern.
- The prepare stage is unchanged.
- Backward data and backward weights decline fused graphs.

## Strengths and weaknesses
The jitkc port matches the HIP engine's design, tile set and per-arch split. The HIP engine's measurements below are the reference the port is held to. They come from autotuned runs (fresh cache) compared with MIOpen in search mode, or with the provider's other engines where stated.
- **gfx906 wrw, fp16 NCHW (HIP engine):**

  | Layer | HIP engine | MIOpen | Speedup |
  |---|---|---|---|
  | ResNeXt-50 g32 c128 56² n128 | 0.36 ms | 1.98 ms | 5.5x |
  | same layer, n16 | 0.057 ms | 0.070 ms | 1.2x |
  | ResNeXt-50 g32 c256 56² stride 2 | 0.66 ms | 11.7 ms | 17.6x |
  | ResNeXt-101 g32 c512 64² | 3.4 ms | 32.7 ms | 9.7x |
  | ResNeXt-101 g32 c1024 16² n128 | 1.65 ms | 1.90 ms | 1.15x |
- **3-D grouped (HIP engine, gfx906):**
  - One ResNeXt3D wrw layer runs in 0.28 ms, against 17 ms on the provider's other engines and MIOpen's 9.3 ms.
  - 3-D depthwise wrw (ir-CSN) runs 6.5-10x faster than the depthwise VALU wrw engine.
- **Matrix-core arches (HIP engine):**
  - Grouped wrw runs 1.18-1.23x faster with this engine than without it, on MI325X, gfx1201 and gfx90a.
  - FWD/BWD gain 1.02-1.06x.
  - On MI325X another engine is faster on every grouped channels-last graph of the internal real-model corpus. This engine's NHWC time is a median 3.2x its NCHW time on the same layer.
- **jitkc port:**
  - Correctness is green on gfx90a and gfx1201: kernel tree tests, provider tests (456), and the engine-pinned integration lanes (fwd 550, bwd 15, wrw 52 cases, zero failures).
  - Resources are at or below the HIP engine's on the compared configs. FWD/BWD VGPRs are within one of HIP's. WRW f32 NCHW 3x3 c4k4p8 uses 257 VGPRs with no spill, against HIP's 297 with 2 spills.
  - Every catalog vector compiles on gfx942 with no VGPR spill or scratch.
  - On wave32 (gfx1201), the 144-accumulator 3x3 WRW tiles spill, each fewer VGPRs than HIP spills on the configs compared.
  - Timing against the HIP engine on gfx942 (MI325X), autotuned, internal real-model corpus in both packed layouts:
    usage-weighted 1.00x fwd, 1.03x bwd, 0.97x wrw. NCHW is at or above parity (geomean 1.04-1.25x by dtype and
    direction). NHWC trails: 0.71-1.02x fwd/bwd, 0.90-0.97x wrw (2-D).
  - Accuracy matches the HIP engine (bitwise on every fwd/bwd output; wrw within 1.02x of its error) and every
    output is deterministic.
  - Two NHWC causes are addressed and await re-measurement. Lanes past the row (a row's lanes are a power of two)
    loaded real pixels and zeroed them; they now load from out of range, as the HIP engine's do (shapes with
    60-80% of a row's lanes inside it measured 0.77x, full rows 1.06x). The buffer resource word on gfx9 now
    matches the HIP engine's (NUM_FORMAT 0), the one difference left on the f32 and wrw NHWC loads wider than a
    dword.
  - Coverage of the shapes below 0.95x: four in five are dense layers (one group). On half of those MIOpen's
    searched result is 15x or more faster than this engine, so another engine class serves them and this
    engine's gap costs nothing in practice; about one in ten is within 2x of MIOpen, where the gap matters.
    Grouped layers, the engine's own class, are the remaining fifth, and the fixes target them too. Depthwise and
    1x1 layers have their own engines; this one is a fallback there.
- **Weaknesses:**
  - Dense 3x3 wrw on gfx906 is about 1.3x behind MIOpen's assembly kernel (HIP engine measurement).
  - Large 1x1 wrw needs a GEMM-shaped kernel.
  - Channels-last is slow on the matrix-core arches.
  - Rows wider than one wave are declined.

## Numerical precision
- **Accumulation:**
  - fp32 throughout. 16-bit inputs are converted, and their products are exact in fp32.
  - fp32 inputs round once per FMA.
  - `dot2` adds two exact fp16 products to the fp32 sum per instruction.
  - There is one rounding to the output type, at the store (FWD/BWD, single-split WRW) or in the reduce.
- **Contraction:** the hot loops call `jitkc.fma` and `fdot2` explicitly, so jitkc's contraction default does not apply. On gfx942 the FMA work matches the HIP engine's (compiled with `-ffp-contract=fast-honor-pragmas`) exactly, counting a `v_pk_fma_f32` as two: fwd 576, bwd 576, wrw `pass` 1152, `ring` 1728, `dot2` 576 `v_dot2c_f32_f16`. No `v_mul_f32` / `v_add_f32` remains in either side's loops.
- **NaN/Inf:**
  - Propagation follows PyTorch. A NaN or inf in any input element a tap reads reaches the outputs (FWD/BWD) or taps (WRW) that read it, and no others.
  - Padding and columns past the row contribute exact zeros. They are never a product with a non-finite value.
  - Both families test an inf at a ragged row's last column in both layouts.
- **Determinism:**
  - FWD/BWD: every output element belongs to one lane and is summed in a fixed order (channel, depth tap, filter row, filter column).
  - WRW: lane butterfly, then the waves in order through LDS, then the splits in order in the reduce. There are no atomics.
  - `numerical_notes` is empty.
- **TF32:** none. The engines decline any compute type but unset or fp32, and there is no reduced-precision sibling.
- **Hardware effects:**
  - VALU only, so the gfx12 WMMA rounding and the gfx90a MFMA subnormal flush do not apply.
  - The kernels keep fp32 and fp16 denormals (`float_denorm_mode` 3, as the HIP engine).
- **Tolerance in tests:** against a CPU reference accumulated in double. The bound is a few units of fp32 rounding of the sum of term magnitudes, plus two units of the output type's rounding.

## Comparison with MIOpen
- **`ConvAsmBwdWrW3x3` (WRW).** Its limits:
  - gfx8 and gfx90x only;
  - 2-D NCHW, 3x3, pad 1, dilation 1, fp32/fp16;
  - even N for fp16;
  - output width at most 512;
  - C or K a multiple of 4 x groups;
  - sizes below 2^29 elements;
  - one code object per problem.
- **How this design differs from it:**
  - every lane holds the whole channel tile, so dy rotation is not needed;
  - `dot2` pairs adjacent columns, so batch parity does not matter;
  - the cross-lane reduction is a halving butterfly;
  - shapes are runtime;
  - it adds bf16, channels-last, 1x1/5x5/7x7, strided and dilated height, 3-D, ragged widths, deterministic splits and large tensors.
- **FWD/BWD:** MIOpen has no VALU grouped counterpart of this design. Grouped fwd/bwd go to its direct, Winograd or GEMM solvers.
- **3-D:** MIOpen's assembly wrw is 2-D only. 3-D grouped layers run on its generic solvers.

## Prior art considered
- **MIOpen `conv3x3wrw.s` / `ConvAsmBwdWrW3x3`**, studied for its schedule.
  - **Adopted:** the per-wave register tile of every tap, lanes along the width with a neighbour-lane halo, native groups, the batch split across waves with an LDS reduction, and the row ring with the next row in flight.
  - **Not adopted:** image pairing, per-problem assembly, and dy rotation by swizzle.
- **The hip kernel provider's `CONV_GROUP_VALU_FWD / BWD / WRW`** (`ConvGroupValu.cpp`, `ConvGroupValuWrw.cpp`, conv branch 59049d015af). The jitkc kernels port its algorithm, tile set, planner rules and tests. Its fold kernel is replaced by the shared `conv_split_reduce`.
- **Codegen practices from the hip kernel provider's engines:** wave-uniform buffer resources, branch-free predicates with out-of-range offsets, and 32-bit offsets on 64-bit bases.
- No code was copied. The kernels are jkl, compiled by jitkc.

## Next steps and deferred ideas
1. **Timing against the HIP engine:** re-measure gfx942 after the NHWC fixes, with counters on the worst matched
   configs; then gfx950, gfx1201 and gfx90a. NHWC shapes still below 0.8x with dword loads and full rows, and a
   few NCHW and 1x1 wrw shapes, have no located cause yet.
2. **Arch split:** the per-arch tile split is the HIP engine's sweep-winner rule, kept as shipped. Whether every tile should serve every arch, with autotune deciding, is an open decision.
3. **Prepare stage as an auxiliary descriptor**, once auxiliary descriptors ship in an engine's bundle. That removes the `stage` knob.
4. **Wave-wide DPP shifts in `std.shuffle`**, to replace the raw `update.dpp` calls.
5. **Dense 3x3 wrw on gfx906:** deeper ring pipelining (more than one row in flight).
6. **Large 1x1 wrw:** a GEMM-shaped VALU/`dot2` kernel, possibly in another engine.
7. **Rows wider than a wave:** split a row across passes, or let a lane own more columns.
8. **Workspace cap:** WRW's fixed 256 MiB partials cap does not consult a user workspace limit.
9. **Channels-last speed:** in NHWC each lane reads its columns one at a time, a few channels wide. Staging a channels-packed tile through LDS, or wider `cb` tiles for NHWC, could close part of the gap. This is unmeasured.
10. **Packed f32 FMA, measured:** the gfx90a / gfx942 A/B of the paired loops (ring-form winners and the tiles whose
   SGPR spills rose included). If `ring` shapes lose, pair the `pass` form and fwd/bwd only.
11. **Reserved plans: rounds against occupancy (WRW, channels-last):** the planner now fills reserved rounds
   (Planner (WRW)), pending its gfx950 A/B. Reserved layers whose whole grid fits one round at the registers'
   occupancy still run one wave a SIMD in more rounds: a depthwise f16 24^2 layer of 512 four-wave workgroups runs
   two reserved rounds where the original runs one at two waves a SIMD (gfx950 0.78x), while the same tile class
   gains 1.10-1.59x from the reservation on 30^2 layers of 960 workgroups. What separates them (grid, rows a wave,
   lines shared across XCDs) is not measured; a rule needs a gfx950 A/B of reserved against unreserved launches on
   both. The depthwise engines serve these layers (16x faster on the 24^2 one).

## Tests
- **Kernel trees** (`hipdnn/tests/test_conv_group_valu.cpp`, `test_conv_group_valu_wrw.cpp`, on the device). Every catalog tile that serves each case, fp32/fp16/bf16, against a double-accumulated CPU reference. FWD/BWD cover both stages. Cases:
  - groups of 4 and 8 with odd batch, both layouts, ragged widths, width stride 2;
  - 3x3x3 at stride 1 and 2, true convolution, height stride/dilation/padding;
  - WRW 1x1 (2-D and 1-D), 5x5 and every depthwise class;
  - multi-split partials, the inf-at-row-end parity cases, and offsets past 2^31 bytes;
  - FWD fused: a chain (bias, per-element residual, clipped relu, add 1) on one tile per load/store class, ragged
    widths and an odd-batch view, so masked lanes exercise the hook's valid predicate.
- **Per-descriptor files:** `*.test.json` (budgets: VGPR spill, scratch, SGPR spill) and `*.golden.json`.
- **Ablation bench:** `hipdnn/tests/bench_conv_group_valu.cpp`, timing the planner's form against the generic access forms.
- **Provider, device, fused** (`TestGpuJitkcConvGroupValuFused.cpp`): the forward engine with fused chains in both
  layouts, 2-D and 3-D, against the CPU convolution and an f64 chain, with a bitwise relaunch. The engine-pinned
  forward integration lane also runs the `ConvolutionFwdPointwise` bundle.
- **Provider, host-only** (`TestJitkcConvGroupValu.cpp`, `TestJitkcConvGroupValuWrw.cpp`):
  - graph match;
  - one decline test per gate;
  - the planner: load widths, alignment narrowing, splits and workspace, ring reach, BWD role swap and padding mirror, 3-D;
  - engine order.
- **Provider, on the device** (`TestGpuJitkcConvGroupValu.cpp`, `TestGpuJitkcConvGroupValuWrw.cpp`): match, prepare and launch against hipDNN's CPU reference.
- **Integration:** the engine-pinned `ConvolutionFwd`, `ConvolutionBwd` and `ConvolutionWrw` lanes of `hipdnn_integration_tests`, including the grouped and depthwise sweeps.
