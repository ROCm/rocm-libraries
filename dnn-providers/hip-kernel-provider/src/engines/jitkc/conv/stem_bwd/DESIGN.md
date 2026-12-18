<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# STEM_BWD (jitkc) — backward data for stems (at most 4 input channels) by stride-phase super-pixels

> Engine id: `jitkc:conv_stem_bwd` · Kernels: `src/engines/jitkc/conv/stem_bwd/kernels/conv_stem_bwd/` (main), auxiliary
> `conv_stem_bwd_transform/` · Provider: `src/engines/jitkc/conv/stem_bwd/JitkcConvStemBwd.{hpp,cpp}` ·
> Journal: [NOTES.md](NOTES.md) · Port of the hip kernel provider's `CONV_STEM_BWD` (`ConvStemBwdCore.h`).

## At a glance

- **What:** dx as one GEMM per block of super-pixels (the `sh x sw` dx pixels of one stride-phase group).
  - M is the super-pixels.
  - N is the input channels times the phases.
  - The reduction is the output channels times the window offsets of one phase (times the depth taps in 3-D).
  - A pre-pass rearranges the filter into that operand.
- **Covers:**
  - Backward data with C <= 4 and one group; fp32, fp16, bf16.
  - Layouts: dy packed NCHW or NHWC, read in place; dx packed either way, written through its strides; filter K C R S or K R S C.
  - Rank: 1-D, 2-D, and 3-D with unit depth stride and up to 8 depth taps.
  - Unit H/W dilation; H/W strides, filters and padding up to 64; both conv modes.
  - The `geom` knob bakes 16 (stride, window) classes: stride 2 with windows 1-4, stride 1 with windows 1, 3, 5, 7, stride 4 with windows 1 and 4, 3-D stride (1, 2, 2) with 1 or 3 depth taps, 3-D 3x3x3 stride 1, and stride-1 problems on a 2x2 space-to-depth view of dy (windows 2-4).
- **Arches:**
  - MFMA 16x16 on gfx908-gfx950: 16x16x32 for 16-bit on gfx950; 16x16x8 bf16 on gfx908.
  - WMMA on gfx11 and gfx12.
  - gfx1250's native WMMA (`wmma125`): 16x16x32 fp16 / bf16 and the exact-fp32 16x16x4, fragments a contiguous run a
    half-wave (the original's `K1Wmma125`); LDS up to 320 KiB a block there (`ldslim`), as the original's gfx1250
    limit. Compiled, not yet run on gfx1250 hardware.
  - An FMA loop for fp32 on every architecture, and for 16-bit where no matrix atom exists.
- **Status (gfx942, MI325X, against the HIP engine):**
  - 1.021x engine level and 1.004x matched (acceptance run 68762415, d16d0a1d1c8).
  - Correctness is clean on gfx942, gfx90a, gfx908 and gfx1201.
- **Precision:** fp32 accumulation, the whole reduction in one block, every dx element written once. Deterministic.
  inf / NaN follow PyTorch.

## Why it exists

- **The matrix columns sit idle.** With C <= 4, dx has 1-4 channels, so any GEMM whose N axis is the input channels leaves 12-15 of 16 matrix-core columns idle.
- **MIOpen's col2im is costly here.** It materializes a column buffer and sums the overlapping columns into dx.
- **It is a recurring cost.** Stem backward data runs at full input resolution once per training step.
- **Folding the stride phases into N fixes both:** it fills the matrix columns (12 of 16 for an RGB stem at stride 2) and makes every dx element a single accumulator.

## How it works

For a super-pixel `(i, j)` standing for dx pixels `(sh*i + p, sw*j + q)`:

```
D[(i, j)][(c, p, q)] = sum over (u, v, k) of  dy[k][i + OH - u][j + OW - v] * B[(u, v, k)][(c, p, q)]
```

**The B operand:**
- B holds `w[k][c][r][s]` for the filter row and column that pair phase `(p, q)` with window offset `(u, v)`, where `r = sh*(u - OH) + p + ph`.
- B is zero where the pair falls outside the filter.

**The window of one axis** (stride `s`, filter extent `f`, padding `pad`):
- Its offset is `floor((s - 1 + pad) / s)`.
- Its extent is `offset - ceil((pad - f + 1) / s) + 1`.
- Examples: 7x7 s2 p3 is a 4x4 window, 3x3 s2 p1 a 2x2 window, patchify a 1x1 window.
- A config fixes the strides and the window, so it serves every (filter, padding) pair that yields that window.

**Variants:**
- **3-D:** the dx planes go to the grid's z, and the depth taps go into the reduction (`k' = (tap, k)`).
- **Space-to-depth** (`sd2u*`, stride 1): the problem runs on 2x2 super-pixels over a space-to-depth view of dy. The 4 sub-pixel phases fill N and the sub-pixels join the reduction. Matrix atoms only.

## Implementation design

- **Two launches:**
  - The auxiliary `conv_stem_bwd_transform` builds B (`nb x u x u x kp`, k padded per chunk) in the workspace region `b`, reflecting the filter for true convolution.
  - The main kernel stages a dy window and a chunk of `kc` output channels in LDS per step and multiplies. The next chunk's global loads travel in registers during the multiplies.
  - It writes each dx element once through dx's strides.
  - The provider's plan (`JitkcConvStemBwd.cpp`) mirrors the descriptor's lets for the transform's runtime values (`kp`, `kpr`, window offsets, space-to-depth shifts). It binds `dy`, `b`, `w` and `dx` to the main launch; `w` is read only by an exact recompute.
- **dy loads:**
  - channels-last: 16-byte channel vectors (`vec` 8 / 4) or single channels;
  - channels-first: 16-byte vectors of aligned columns or single elements;
  - space-to-depth: column vectors hold both sub-columns.
- **Knobs:**
  - Semantic: `dtype`, `atom`, `layout`, `vec`.
  - Bucket: `geom`.
  - Tuning: `nb` (N columns), `kc` (chunk), `th` (super-rows, one wave each on a matrix atom), `fm` (fragments of 16 super-columns).
  - Grid: (super-columns, super-rows, images x dx planes).
- **FMA path:** threads compute super-pixels over all NB columns in fp32. Its window loops stay rolled through SGPR trip counts (`jitkc.opaque(v, "s")`), so the loops branch on scc and the inner loop matches the original's.
- **Prologue:** chunk 0's three global loads are all issued before its LDS stores (a scheduling fence), as in the original, so short blocks do not expose a load latency.
- **Catalog (policy A):** the full universe of the original's generator: 2426 knob vectors on gfx950, 1834 on gfx942 and gfx908, 1244 on gfx11 / gfx12, 1158 on gfx906, each compiled at plan build (JIT). About 40-85 are admitted per graph.
- **Applicability (descriptor, every field):**
  - groups 1, C <= 4, unit H/W dilation;
  - depth trivial, or unit stride and dilation with the config's taps;
  - strides, window and space-to-depth edge equal to the config's;
  - dy packed in the config's layout with the vector rules; dx and the filter packed either way;
  - `nb >= C x phases`;
  - one dy image under 2^31 bytes, grid limits, and the transformed filter within 2^31 bytes.

## Strengths and weaknesses

Measured on gfx942 (MI325X) against the HIP engine, real-model graphs of an internal real-model corpus, each engine
autotuned on a fresh cache:

| Run | Engine level (usage-weighted) | Matched (same config both sides) |
|---|---|---|
| 68762415 (d16d0a1d1c8) | 1.021x | 1.004x |

- Resources are at parity or better: VGPRs -2 to -22 on the matched configs, and fewer SGPRs.
- **f32 FMA path:** inner loop instruction for instruction the original's (96 `v_fmac`, 20 `ds_read_b128` on the 3x3x3 config).
- **Patchify 4x4 s4 bf16 channels-last:** 0.98x at engine level, on the same config as the original's winner.
  - The prologue fence keeps chunk 0's three global loads in flight together. Without it, the scheduler sinks the filter load below the dy stores; a kernel trace then shows the main kernel at 77.4 against 69.8 us with SQ_WAIT_ANY +31%, the transforms equal.
- **Below 0.95x at engine level with matched parity:** two causes, both outside the kernel.
  - Several graphs keep the original's winning config but time bimodally in the engine phase: p25 at the original's time, median 7-15% above.
  - One graph (3x3 stride-1 channels-last f16) keeps a slower config of its 10 candidates.
  - A host-mode trace shows no port-side host gaps between the two launches.
- **Inherited from the HIP engine:** stride-1 3x3 RGB stems trail MIOpen's asm Winograd (0.8-0.9x).

## Numerical precision

- **Accumulation:** fp32. fp16 and bf16 products are exact on the 16-bit atoms; fp32 uses fp32 MFMA or FMA. The whole reduction over (window, output channels, depth taps) runs inside one block in a fixed order, with one rounding at the store. No split, no atomics. The tree test relaunches every config over a scrambled workspace and compares bits.
- **inf / NaN follow PyTorch's backward data:** only existing dy times real taps.
  - The GEMM also multiplies dy's zero padding with real taps, and the transform's zero taps with real dy. Those products can only turn an output non-finite.
  - So the block tests its f32 accumulators (exponent field) after the chunk loop: a ballot, an LDS word in the staged-window buffer, and two barriers.
  - A block with any inf or NaN computes each of its outputs exactly on the VALU from dy and the filter.
  - The measured cost is within run-to-run spread.
  - The tree test runs an inf / -inf / NaN twin of every case, checked by class against the f64 reference.
- **Contraction:** the FMA path uses explicit fused multiply-adds, the same count as the original. There is no epilogue hook.
- **No TF32 form:** the original measured a three-bf16 form at 0.25-0.70x of exact.

## Comparison with MIOpen

The port matches the HIP engine config for config, so its standing against MIOpen follows the HIP engine's (see the
hip kernel provider's `conv/docs/engines/STEM_BWD.md`): 1.4-2.3x call-weighted on every GPU against `GemmBwdRest`,
the stride-2 Winograd and CK grouped backward data, up to 4-8x on channels-last stems, and 0.8-0.9x against the
stride-1 asm Winograd.

## Prior art considered

- The sub-pixel (stride-phase) decomposition of transposed convolution and the space-to-depth (pixel-shuffle) view, both standard reformulations.
- MIOpen's col2im backward data and direct kernels as baselines.
- The HIP engine (`ConvStemBwdCore.h`) is the direct source of this port. The jitkc kernels reuse jitkc-std's atoms (`std.mfma`, `std.wmma`), buffer resources (`std.buffer`) and scheduling barriers (`std.sched`). No code was copied.

## Next steps and deferred ideas

1. **Engine-phase timing spread:** find why the selected plan of some graphs times bimodally (same config as the original's, p25 at its time), and the stride-1 space-to-depth f16 channels-first config (0.96x matched: LLVM waits for all three LDS reads before the first MFMA, the original for one).
2. **Loop unroll control:** the FMA window loops stay rolled through opaque SGPR trip counts. `jitkc.for_`'s `{unroll = 1}` with the counts known was measured and spilled on RDNA where a count is 1 (NOTES 2026-12-05), so the opaque counts stay.
3. **Catalog size and selection:** policy A keeps the full universe (40-85 candidates per graph against the original's 10-40). Use the harness's recorded selection to measure whether selection noise costs speed.
4. **Stride-1 3x3 RGB stems against Winograd** (inherited): a Winograd-domain or larger space-to-depth variant.
5. **gfx950 measurement:** acceptance on gfx950 is not yet run.
6. **3-D at depth stride 2** is declined; folding depth phases into N would extend the engine.

## Tests

- **Tree test** `src/tests/engines/jitkc/conv/stem_bwd/kernels/test_conv_stem_bwd.cpp`:
  - Coverage: every admitted knob vector per target (parallel compiles, `JITKC_TEST_SHARD=k/n`), transform plus main kernel against an f64 reference (only existing dy times real taps).
  - Case mix: the config's own layout, then the other dx layout with fewer channels, convolution mode and one-sided padding, many tiles, and 3-D depth padding.
  - Checks: a non-finite twin of every case, a bitwise relaunch, and images past element 2^31.
- **Provider host test** `src/tests/.../jitkc_conv/TestJitkcConvStemBwd.cpp`: transform-plan mirror against the descriptor's lets through the C API, admission and order rules, and one decline per applicability field.
- **Provider device test** `TestGpuJitkcConvStemBwd.cpp`: the engine's own match, prepare and launch against hipDNN's CPU reference on 7x7 s2 (both layouts, odd K), 3x3 s2 convolution mode, 3x3 s1 (direct and space-to-depth), patchify and a 3-D video stem; one config per (geometry, atom, vector form).
- **Integration bundles:** `jitkc:conv_stem_bwd` (ConvolutionBwd, including the narrow-output backward-data cases).
