<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# conv_igemm_nchw_bwd: channels-first backward data with the col2im fused, in place

> Engines: `jitkc:conv_igemm_nchw_bwd` and its TF32 sibling `jitkc:conv_igemm_nchw_bwd_tf32` · Kernel:
> `conv_igemm_nchw_bwd.jitkc` with the descriptors `conv_igemm_nchw_bwd.jitkcd.json` and
> `conv_igemm_nchw_bwd_tf32.jitkcd.json` · Provider spec: `src/engines/jitkc/conv/igemm_nchw/JitkcConvIgemmNchw.cpp`
> · Journal: `NOTES.md` · Port of the hip kernel provider's CONV_IGEMM_NCHW_BWD and CONV_IGEMM_NCHW_BWD_TF32.

## At a glance

- **What:** backward data as an implicit GEMM along the width with the col2im fused. A block owns a run of dx
  positions covering every stride phase, so each product lands in its own accumulator. dy, the filter and dx are
  read and written in place.
- **Covers:** backward data only; fp32, fp16 and bf16; packed NCHW / NCDHW dy and dx with a packed K C T R S filter;
  1-D, 2-D and 3-D; one group; cross-correlation; width strides 1, 2, 3, 4, 5, 6 and 8 with the filter widths the
  catalog's classes carry; any padding; depth and height at any stride, with a dilation only where that axis's
  stride is 1.
- **Arches:** MFMA 16x16 and 32x32 on gfx90a, gfx942 and gfx950; WMMA 16x16 on gfx11 and gfx12 (fp16 and bf16);
  gfx1250's native WMMA (`mma` 16: 16x16x32 fp16 / bf16 and the exact-fp32 16x16x4; compiled, not yet run on
  gfx1250 hardware); an FMA kernel on every target (the fp32 path on RDNA). gfx908 matrix configs are not in the
  catalog yet.
- **Wins when:** strided NCHW backward data and transposed convolution: 1-D upsampling and dilated residual blocks
  in audio models, strided 1x1, patchify, and 2x2x2 and 3x3x3 stride-2 3-D layers.
- **Loses when:** large compute-bound GEMMs (wide channels, unit-stride 2-D). The implicit-GEMM and Winograd engines
  serve those.
- **Precision:** fp32 accumulation; every dx element is written once by one block; no split, no atomics;
  deterministic. Non-finite values follow PyTorch. No numerical notes. The TF32 sibling (three-bf16, section
  "TF32 sibling") reports `tensor_core`.
- **Catalog:** 2,833 knob vectors on CDNA targets, 1,775 on gfx11 / gfx12, the FMA forms elsewhere; compiled at plan
  build (JIT); about 30-60 admitted per graph.

## Why it exists

- Channels-last implicit-GEMM backward data stages NCHW dy and dx through transposes, and its per-phase GEMMs are
  thin for strided problems.
- Strided NCHW backward data (transposed convolution at strides 2-8 with long, narrow rows; 3-D segmentation networks)
  is otherwise served by a GEMM into a column buffer followed by a col2im pass that sums the overlapping columns into
  dx.
- Fusing the col2im by stride phase removes the staging, the workspace and the scatter. The engine is a narrow
  specialist; compute-bound NCHW stays with the implicit-GEMM engine.

## How it works

The convolution runs along the width; depth and height are rows. A dx row `(d, h)` reduces, one pair after another in
the k loop, over every (dy row, filter row) pair that reaches it; a dx row no pair reaches is written as zeros.

Along the width, with `x + pad = stride * q + phase`:

```
dx[c][x] = sum over row pairs, k, j of  w[k][c][td][th][phase + stride*j] * dy[k][row'][q - j]
```

A block owns `bmq` channels-tile positions `q` (all `stride` phases) and `bn` channels. Per k-step it stages the
contiguous filter run `w[k][c0 .. c0+bn][0 .. S)` and the dy row window `dy[k][q0 - (taps-1) .. q0 + bmq)`; phase
`p` takes tap `p + stride*j` as the A rows shifted by `j`. Every product is accumulated where it lands, and each dx
element is stored once.

At stride 1 (1-D convolutions, dilated residual blocks) there is one phase and the taps shift by the width dilation;
the dy window's halo covers the farthest tap.

**Flat form:** when nothing pads, every filter extent is at most its stride, and dx is exactly the strides times dy on
every axis (strided 1x1, patchify, 2x2x2 stride 2), each dy position owns a disjoint dx block. `flat` configs then run
one GEMM per (depth, height) filter class over the dy positions of all images, computing only the phases a tap
reaches (the rest are zero), so narrow planes fill whole tiles.

## Implementation design

One descriptor and one kernel file hold both of the original's kernels; the knob `mma` selects one.

**Matrix-core kernel (`mma` 16 or 32):** `wm x wn x wp` waves over phase indices, channels and phase groups, on the
target's atom through `std.mma` (MFMA 16x16 / 32x32 on CDNA, WMMA 16x16 on gfx11 and gfx12). A rows are `q`, B rows
are channels, the reduction is `k`. LDS tiles are row-major in k, filled by transposing stores (16-bit: two k rows per
32-bit word); fp32 MFMA (one k per lane) keeps the FMA kernel's k-major tiles. Each (shift, phase) pair is a
wave-uniform guard around its MMAs. The output tile is staged in LDS and stored as dx-row vectors.

**FMA kernel (`mma` 0):** 16 x TY threads, each computing TQ phase indices of TC channels for every phase. Its main
loop is specialised per `pad mod stride` and per "S == stride x taps", so every phase's register shift is compile time
and the FMAs of different phases interleave. One or two LDS stages.

**Loads:** branch-free buffer loads where a block's window and filter run lie inside the tensors (an offset with bit
31 set reads zero through the range check); edge blocks take element-checked loads, and filters with T or R > 1 read
their run in pieces that never straddle a channel. On gfx9 the buffer resources carry the original's DWORD3.

**Non-finite fix-up:** after its stores, a block whose dy window leaves the row checks each thread's outputs for
non-finite values. If any are found, those outputs are recomputed one at a time by an exact gather (pairs, taps, k)
through the block's buffer resources. Its loop indices come from the device, so the gather is emitted once per
kernel. Nothing the fix-up needs is held in SGPRs through the k loop: the edge test, the pair stepping (first dy row
and filter-row offset, steps per depth and height pair) and the gather's shape values are written one per lane into a
VGPR before the loop (`v_writelane`, hidden from the optimizer) and read back after it (`v_readlane`), in
wave-uniform control flow only. The FMA kernel on wave32 targets keeps them in SGPRs instead: it is VGPR-bound there
(16 waves at 64 VGPRs) and has SGPRs to spare. The matrix-core epilogue emits its store loop twice, with the fix-up
for edge blocks and without it for the rest. The FMA kernel tests its accumulators before the stores with one running
fused multiply-add (`v * 0 + z` is NaN exactly when some `v` is infinite or NaN), so each accumulator still dies at its
store.

**Knobs:** `dtype`; `mma`; the problem class `stride`, `taps`, `flat` and `hdil` (the dilation the window halo is sized
for); `vec` (16 bytes, or one element on flat planes); `tile`, one integer code for the block tile and its wave or
thread layout and k-step (`bmq*10^7 + bn*10^4 + a*1000 + b*100 + c*10 + d`). The tile is one code because `jitkc
hipdnn` enumerates the full product of knob domains; separate tile knobs would make that product 10^8 or larger.

**Catalog:** the original generator's legality rules are descriptor constraints (fragments per lane, LDS, threads,
halo reach, vector divisibility, atom on target), applied to a 66-tile vocabulary (the generator's grids and per-stride
tiles) on every class and atom. Constraints also exclude the fp16 FMA forms at stride 1 with 7 or 9 taps (an LLVM
instruction-selection failure the original also excluded), and, on wave32 targets, matrix-core configs over a
register budget plus a named set that spills more than 8 VGPRs (measured by compiling the whole catalog).

**Provider:** the spec gates the graph (backward data, one group, cross-correlation, packed channels-first operands,
dilation only on unit-stride axes, 32-bit extents, one dy image and the filter under 2^31 bytes, images x rows within
the grid's third axis); everything a config decides is the descriptor's applicability, evaluated per UKD without
compiling. The score prefers matrix-core configs, then flat ones, then the tile that wastes least of the channels and
row. Shapes and strides are runtime `i32`; dy and dx image bases are 64-bit.

**Workspace:** none.

## gfx1250

- **Atom:** `mma` 16 takes `std.mma`'s gfx1250 atom: 16x16x32 for fp16 / bf16 (`ka` 32) and the exact-fp32 16x16x4
  (`ka` 4, two k a lane). Fragments are one contiguous run a half-wave, the original's `K1Wmma125` order (a K
  permutation A and B share). Because the fp32 atom holds two k a lane, fp32 tiles on gfx1250 are row-major like the
  16-bit ones: `KMAJOR` is the FMA kernel and MFMA fp32 only (the original's `KMAJOR = Atom::KPL == 1`), and the
  `lds` let follows it.
- **Register bound:** the wave32 rule `frags * 4 + 2 * staged <= 112` was set for gfx11 / gfx12, where a wave has at
  most 256 VGPRs. gfx1250's per-wave budget follows the workgroup size (LLVM's model, measured in kb/gpu/gfx1250.md:
  1024 VGPRs at up to 4 waves, 512 at up to 8, 341 at up to 12), so the same estimate scales by budget / 256:
  `448 / ceil_div(threads, 128)` (448 at 128 threads, 224 at 256, 149 at 320). The original's gfx1250 catalog needs
  at most 272 at 128 threads, 144 at 256, 80 at 320 and 64 at 160, inside it; gfx11 / gfx12 keep 112.
- **Exclude list:** the configs the wave32 matrix-core exclude list names were measured spilling on gfx12; gfx1250 is
  exempt (its budget is larger and the original ships them there). The FMA exclude list applies unchanged.
- **Catalog:** the engine ships every valid vector; 682 + 4 = all 686 of the original's non-TF32 gfx1250 configs
  (fp16 255, bf16 255, fp32 176) pass the constraints. A 12-config sample of the configs the gfx12 bound would have
  refused (including the heaviest, at 272) compiles for gfx1250 with no VGPR spills and no scratch (247-570 VGPRs),
  but with 12-327 SGPRs spilled to VGPR lanes. SGPR lane spills are this kernel's on gfx12 as well (configs both
  targets admit spill 32-81 SGPRs on gfx1201 and 32-70 on gfx1250); the heaviest gfx1250-only tiles are the worst.
  Whether the original's code objects spill the same is the E3 ISA comparison's question; until then the original's
  catalog (hardware-qualified) stands.

## TF32 sibling (`jitkc:conv_igemm_nchw_bwd_tf32`)

- **What:** fp32 backward data on the bf16 matrix atoms, three-bf16 (bf16x3). A separate engine with the
  `tensor_core` numerical note (cuDNN's note for TF32 engines), so a caller that requires exact fp32 excludes it
  by note; the exact engine never lowers precision.
- **Plan (two launches, workspace only):**
  1. `conv_tf32_split` (common/kernels) writes dy as N x 3K x (Z P Q) bf16 with k blocks `[hi | hi' | lo]`
     (pattern 24) and the filter as 3K x (C T R S) with `[hi | lo | hi']` (pattern 36) into the workspace
     regions `ysplit` (6 N K Z P Q bytes) and `wsplit` (6 K C T R S bytes). `hi` is the round-to-nearest-even bf16,
     `lo` the bf16 of the remainder, `hi'` is `hi` with infinities zeroed.
  2. The same kernel file with `math bf16x3`: the bf16 matrix-core kernel on the problem with 3K reduction
     channels, reading the splits and writing dx in f32 in place. Its k loop therefore accumulates `hi x hi` over
     the first K channels, `hi' x lo` over the next K and `lo x hi'` over the last, in f32: the original's operand
     split and product order (its ConvTf32Split pre-pass and CONV_K7_TO float). `lo x lo` is dropped (about
     2^-16 relative per product).
- **Kernel change:** the operand type (bf16) and dx's type (f32) are separate (`DTY` / `OTY`); the output tile is
  staged in f32 through a reinterpretation of the operand LDS array, sized for the larger of the two. The exact
  descriptor's code objects are byte-identical to the kernel before the change (5 vectors on gfx942, gfx1201 and
  gfx1250).
- **Catalog:** the original's f32x3 configs, 28 per atom family, listed exactly by two descriptor constraints:
  MFMA 16x16x16 bf16 on wave64 targets (gfx90a, gfx942, gfx950; gfx908 has no such atom) and WMMA on wave32 ones
  (gfx11, gfx12 at 16x16x16, gfx1250 at 16x16x32). All 28 ship on gfx1250 and on the MFMA targets. On gfx11 and
  gfx12 the exact engine's wave32 register bound removes 5 (stride 1 with 9 or 11 taps on the 64 x 32 tiles, and
  the 128 x 16 stride-3 tile): compiled without the bound for gfx1201 they use 230-256 VGPRs, and four of them
  spill 41-77 VGPRs with 168-312 bytes of scratch. gfx1250 keeps them (its bound scales with its register file).
- **Gate (the original's threeBf16Pays):** fp32 graphs the exact engine serves, on wave32 bf16 WMMA targets
  (gfx11, gfx12, gfx1250), 3-D, stride at least 2 along every axis, at least 27 filter taps. The original measured
  three-bf16 at 0.05-0.74x of the best exact config on gfx90a, gfx942 and gfx950, and 1.07x and 1.46x on gfx1201
  (fp32 on FMA there) for 3-D 3x3x3 stride-2 layers only. The MFMA configs therefore ship (as the original's KDP)
  but the engine declines every graph on those targets. The gfx1250 timing is unmeasured: there fp32 has an exact
  matrix atom (16x16x4), so the gate is the original's and is to be re-measured on hardware.
- **Size gates:** the exact engine's, plus the descriptor's applicability on the tripled problem (one split dy
  image and the split filter within 2^31 bytes: 1.5 times the f32 bytes).
- **Status:** COMPILED, not yet run: every catalog vector compiles for gfx1250, gfx942 and gfx1201 (and a sample
  for gfx90a, gfx950, gfx1100, gfx1151, gfx1153, gfx1200) with no VGPR spills and no scratch; SGPR lane spills
  10-194 (the kernel's trait, see "gfx1250").

## Fusion

None: the engine serves a single backward-data node.

## Strengths and weaknesses

Measured on gfx942 (MI325X) against the hip kernel provider's engine, both autotuned over their own catalogs, on the
backward-data graphs of an internal real-model corpus:

- Engine level: usage-weighted geomean 0.998x, 361 graphs timed on both sides (0.997x to 1.006x in earlier runs). The
  deficit is concentrated in two high-usage fp16 3x3 stride-1 2-D upsampler layers (0.91x and 0.93x; 0.98x and
  0.99x by each side's autotune best).
- Matched configs (the same config forced on both): 0.971x geomean. The provider compiles for the device's target
  id (`gfx942:sramecc+:xnack-`, as HIPRTC compiles the original). Compiled for the bare processor (xnack "any"), LLVM
  broke every load clause whose destination overlaps another load's address, and the port made 10-35% more L1-to-L2
  read requests than the original on 3-D layers (matched 0.931x). With whole clauses the request counts match the
  original's (0.98-1.00x), the fp32 3x3x3 stride-2 3-D layers run at 0.99-1.00x (from 0.87x), and the bf16 3-D
  layers at 0.96-0.98x (from 0.92-0.94x).
- Remaining matched gap: small fp32 3x3 stride-1 2-D layers on the 64x32 tile. Small images and 128-wide rows run
  only edge blocks. The non-finite fix-up no longer holds its values in SGPRs through their element-load k loop
  (gfx942 fp32 64x32: 26 spill reloads / 96 VALU per iteration, against 24 / 92 without a fix-up and 36 / 104 with
  its first form). Matched on gfx942, 3 rounds, 5 s steady state: 64x32 `.h12` 0.869x and plain 0.911x on a 7x7
  fp32 layer (0.851x and 0.904x with the first form), 0.918x on a 19x19 fp32 layer; the fp16 128x64 `.h16` tile on
  the two upsampler layers 0.980x and 0.989x. The fix-up moved the 64x32 tile by 1-2% only, so it was not the main
  cause. The residual tracks 6-14% more executed VALU instructions than the original (profile counters). Static
  per-loop counts do not show it: the port's edge loop is shorter than the original's (441 against up to 537
  instructions, 96 against up to 121 VALU), so the excess comes from the path taken per iteration, not from the
  loop body's size. Correctness and accuracy are unchanged (81 config runs on the non-finite edge set, 0 failing).
- Coverage: the engine exists for strided and transposed NCHW backward data. The slow classes (fp16/bf16 3x3
  stride-1 layers on the 128x64 tile, fp32 3x3x3 stride-2 3-D layers, 2x2 stride-2 fp16 layers) are real layer
  classes of the internal real-model corpus, and the original engine serves them faster today, so the gap is
  real. The fix is cheap (one provider function and one core fact), so it is fixed rather than trimmed.
- PyTorch non-finite semantics: the fix-up runs only in edge blocks that stored a non-finite value, so its cost is
  code and registers. SGPR spills match the code without a fix-up within 2 (8 at the default config on gfx942 and
  gfx950), occupancy holds on every target (16 waves at the default config on gfx11, 63 VGPRs), and no config spills
  VGPRs or uses scratch. Every block pays a `v_readlane` for the edge test after its k loop; edge blocks also pay the
  17 `v_writelane` before it.
- Where it is not best: compute-bound large GEMMs, as the original. Its MMA loop waits on each tap's LDS reads before
  the tap's MMAs, which caps it well below peak there.
- Correctness and coverage: every admitted config passes on gfx90a and gfx1201 against an fp64 reference, including
  a case with dx past element 2^31.

## Numerical precision

- fp32 accumulation; fp16 and bf16 on MFMA and WMMA accumulate in fp32; one rounding at the store. One block writes
  each dx element once; no split-K, no atomics; relaunches are bitwise identical.
- FMA contraction: the FMA kernel's multiply-accumulates are explicit fused operations, at the same points as the
  original; the non-finite fix-up's gather uses explicit fused operations too, and the epilogue only converts.
- Non-finite values follow PyTorch, whose backward data sums only the dy positions that exist. Rows no pair reaches,
  taps past the filter and phases a tap does not reach are skipped exactly. Along the width, blocks whose dy window
  leaves the row load zeros for the missing positions and multiply them by real taps, which turns an infinite or NaN
  filter value into NaN (the original's behaviour). Those blocks check the outputs they stored and recompute each
  non-finite one with an exact gather over the dy that exists. A finite output needs no fix-up, because every extra
  term was a zero. Interior and flat blocks never load such zeros. The tree test checks the result class against an
  fp64 gather using infinities on filter taps that reach edge outputs and a NaN in dy.
- Hardware: gfx90a MFMA flushes fp16 and bf16 subnormal inputs; gfx12 WMMA accumulates in a hardware-defined order,
  so its results can differ in the last bits from MFMA and FMA results.
- TF32 sibling: three-bf16 products with f32 accumulation (section "TF32 sibling"), numerical note
  `tensor_core`. Non-finite values: an infinity reaches dx through `hi x hi` alone (`hi'` is zeroed, `lo` of an
  infinity is 0); NaN through `hi`; the non-finite fix-up's gather sums the three blocks over the dy that
  exists, so PyTorch's semantics hold as in the exact engine. Deterministic: the split and the kernel are
  fixed-order.

## Comparison with MIOpen

| MIOpen solver | Approach | The original's measurements on the graphs it wins |
|---|---|---|
| `GemmBwdRest` | GEMM into a column buffer, then a col2im scatter | 1.4-4.4x faster (3-D fp32, 1-D fp16) |
| `GemmBwd1x1_stride2` | 1x1 GEMM plus strided scatter | 1.6-3.0x faster |
| `ConvHipImplicitGemmGroupBwdXdlops` | grouped implicit GEMM, NCHW by transposes | 1.5-2.6x faster |
| `ConvAsmImplicitGemmGTCDynamicBwdXdlops` | asm implicit GEMM (gfx908) | 1.5x faster |
| `ConvWinoRageRxS`, `ConvWinoFuryRxS` | asm Winograd | 2.0-2.7x faster |

The port is measured against the original, not against MIOpen; at engine-level parity these ratios carry over.

## Prior art considered

- MIOpen's backward-data GEMM path (GEMM then col2im) as the baseline whose scatter is fused here.
- The stride-phase (sub-pixel) decomposition of transposed convolution, the same idea the channels-last implicit-GEMM
  engine uses for strided backward data and the depthwise rows engine uses for strided transposed 1-D convolution.
- The original reused the channels-last implicit-GEMM engine's matrix-core atoms and buffer-load helpers; the port
  uses jitkc-std's `std.mma` atoms and `std.buffer` resources for the same roles. No code was copied from elsewhere.

## Next steps and deferred ideas

1. Close the remaining 64x32 fp32 gap (0.87-0.92x matched): count executed instructions per wave (rocprofv3
   SQ_INSTS_VALU / SALU / SQ_WAIT_INST_ANY, then a thread trace) on the 7x7 `.h12` config, both sides, to find which
   edge-path branches the port executes more often than the original.
2. TF32 sibling: run the kernel-tree test and the engine on gfx1250 (emulator, then hardware); time it against
   the exact engine (which has the exact-fp32 16x16x4 atom on gfx1250) to re-decide the gate there.
3. gfx908 matrix configs (16x16x8 and 32x32x4 bf16 atoms).
4. Reach parity on wave32 without the register budget: the spilling WMMA configs come from staged operand registers;
   fewer passes or a narrower B stage would bring them back.
5. As the original: a high-throughput NCHW matrix-core loop (reading LDS ahead of the guarded MMAs, A fragments
   reused across taps) to compete on compute-bound NCHW; groups and true convolution; lifting the
   images x rows <= 65535 grid limit.

## Tests

- `src/tests/engines/jitkc/conv/igemm_nchw/kernels/test_conv_igemm_nchw_bwd.cpp` (C API, device): every catalog vector the GPU admits runs at
  least once over cases covering every class (all strides and taps, flat 1x1 / patchify / 2x2x2, both halos, height
  and depth strides, unreached rows, height dilation, channel and k tails, output extent 1) in fp32, fp16 and bf16,
  against an fp64 gather; poisoned output, bitwise relaunch; a dx-past-2^31 case with dy past 2 GiB.
- `src/tests/engines/jitkc/conv/igemm_nchw/TestJitkcConvIgemmNchw.cpp` (host): accepted graphs,
  one refusal per gated field, the size gates, direction, the kernel matcher against the real descriptor (each config
  field that must fit), score order, engine order.
- `src/tests/engines/jitkc/conv/igemm_nchw/TestGpuJitkcConvIgemmNchw.cpp` (device): the best-scored
  and best FMA config per case through the engine's match, prepare and launch against hipDNN's CPU reference.
- `src/tests/engines/jitkc/conv/igemm_nchw/kernels/test_conv_igemm_nchw_bwd_tf32.cpp` (C API, device): the TF32
  sibling as the engine plans it (the split, then the kernel on 3K channels) against an fp64 gather of the f32
  inputs; every catalog vector the target admits runs over cases of every (stride, taps, flat) class, 1-D to 3-D,
  with non-finite twins, poisoned output and a bitwise relaunch.
- `TestJitkcConvIgemmNchw.cpp` also checks the TF32 sibling on gfx1250: the graphs it serves, one refusal per
  field its gate adds, its two-launch plan (patterns, workspace, the tripled arguments), its kernel matcher
  against its descriptor (the original's list, the split-image size gate) and its order.
- The engine-pinned backward-data integration lane.
