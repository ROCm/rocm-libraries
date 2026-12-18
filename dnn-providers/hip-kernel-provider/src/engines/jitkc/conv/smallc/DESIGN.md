<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# SMALLC (jitkc) — few-channel stems forward, and stride-1 backward data into few channels

> Engine ids: `jitkc:conv_smallc_fwd`, `jitkc:conv_smallc_bwd` · Kernels: `src/engines/jitkc/conv/smallc/kernels/smallc/core.lua` (shared),
> `conv_smallc_fwd/`, `conv_smallc_bwd/` (thin kernel files and descriptors), auxiliary `conv_smallc_format/` ·
> Provider: `src/engines/jitkc/conv/smallc/JitkcConvSmallc.{hpp,cpp}` · Journal:
> [NOTES.md](NOTES.md) · Port of the hip kernel provider's `CONV_SMALLC_FWD` / `CONV_SMALLC_BWD` (`ConvSmallcCore.h`).

## At a glance

- **What:** a block stages its input window and its formatted weights in LDS once and runs the whole flattened
  (channel, depth, row, column) reduction as a handful of 16x16 matrix-core steps, with no channel loop.
- **Covers:**
  - Forward with at most 4 input channels (`cmax` 1, 3 or 4).
  - Backward data at unit stride with at most 4 dy channels (8 for 1x1), run as the forward kernel over dy.
  - fp32, fp16, bf16; any activation strides (NCHW, NHWC, views); 2-D and 3-D; groups 1; any padding; both conv modes; dilation 1.
  - Forward geometries (the `kd`, `r`, `sd`, `sh` knobs): 7x7 s2, 3x3 s2, 3x3 s1, 4x4 s4 (patchify), 3x7x7 at stride (1, 2, 2), 3x3x3 s1 and s2.
  - Backward geometries: 3x3 and 3x3x3 at stride 1, and 1x1 from up to 8 dy channels.
- **Arches:**
  - MFMA 16x16: gfx908 (bf16 on the 16x16x8 atom), gfx90a, gfx942, gfx950 (`mfma_x32`: 16x16x32 for 16-bit).
  - WMMA on gfx11 and gfx12 (fp16, bf16).
  - gfx1250's native WMMA (`wmma125`): 16x16x32 fp16 / bf16 and the exact-fp32 16x16x4 (compiled, not yet run on
    gfx1250 hardware). Fragments are one contiguous run of 16 (fp32: 2) a half-wave, the original's `K1Wmma125`
    order; the kernel's per-half K groups are gfx12's.
  - An FMA kernel for fp32 on every architecture.
- **Status (gfx942, MI325X, acceptance run against the HIP engine):**

  | Engine | Engine level | Matched config |
  |---|---|---|
  | Forward | 1.29x | 1.31x |
  | Backward data | 1.09x | 1.03x |

  Correctness is clean on gfx942, gfx90a, gfx908 and gfx1201.
- **Precision:** fp32 accumulation, the whole reduction in one block, one rounding at the store. Deterministic.
  inf / NaN follow PyTorch.
- **Fusion:** the forward engine takes a chain of pointwise nodes through the `y` epilogue hook.

## Why it exists

- **Implicit GEMM wastes work at C <= 4.** It fills only C x taps of each reduction step and gathers one scalar per reduction element, so the implicit-GEMM and BLAS engines spend their time on gathers and padding.
- **Stems are a fixed cost.** They run once per image at full resolution, so they are a fixed share of every CNN forward pass.
- **The same shape appears in backward data.** The output layers of generative decoders (dx of c96-c320 from 3 or 4 channels) are that shape.
- **One small kernel covers both.** It works over an LDS-staged window, and the whole reduction (C x KD x R x S, rounded up to whole MMA steps) fits in a few MMA steps.

## How it works

GEMM view per block: `D[pixel][n] = sum_k A[pixel][k] B[k][n]`. The reduction is flattened as `k = rho * SP + s`,
where `rho = (c, t, r)` is a filter row and `s < SP` is a column tap. `SP` is S rounded up to a power of two; the
extra taps carry zero weights.

```
block: stage the input window [c][t][row][col] (zeros outside the image and for c >= C)
       stage the BN x KP formatted weights
       each wave: FM rows x 16 columns x 16*FN output channels, KP / ka MMA steps from LDS
       epilogue: through a per-wave LDS slot in the output's layout (ep 0),
                 or straight from registers for channels-fastest output (ep 1)
```

With the window staged as `[c][t][row][col]`, the A element of (pixel, k) sits at the pixel's window base plus
`rowOff(rho) + s`, so a lane's consecutive k are runs of adjacent window columns.

Backward data at unit stride is the forward convolution over dy that writes dx:
- the input channels are K and the output channels C;
- the extents are swapped;
- the padding is `(filter - 1) - prePadding`, negative where the graph pads past the filter;
- the filter is transposed (k <-> c) and reflected by the weight pre-pass.

## Implementation design

- **Kernel code:**
  - `smallc/core.lua` holds both kernels (`conv_mma`, `conv_fma`).
  - The conv_smallc_fwd and conv_smallc_bwd kernels call `core.conv{...}` with their roles mapped. Backward data passes `dir = "bwd"`.
  - Matrix atoms come from `std.mfma` (16x16x16 / 16x16x4 / 16x16x32, and 16x16x8 bf16 on gfx908) and `std.wmma`.
- **Two launches:**
  - The auxiliary `conv_smallc_format` writes the formatted weights `wf[n][kp]` into the workspace region `wf`. It reflects the filter for true convolution, transposes it for backward data, and pads with zeros past C, the filter and K.
  - The main kernel runs the convolution.
  - The provider's plan (`JitkcConvSmallc.cpp`) lists both launches, the workspace region and the per-launch integers, including the backward stride swap and `flipf`.
- **Knobs:**
  - Semantic: `dtype`, `atom`.
  - Bucket (geometry, baked): `kd`, `r`, `sd`, `sh`, `cmax`.
  - Tuning: `fm`, `fn`, `wm`, `wq`, `wn`, `ep`.
  - Tile: `WM x WQ x WN` waves; output tile `TH = WM * FM` rows x `TW = 16 * WQ` columns x `BN = 16 * FN * WN` channels.
  - Grid: x walks (column tiles, row tiles, output planes, images); y walks the output-channel blocks.
- **FMA kernel:** 256 threads and `BN / FN` channel groups x runs of `FM` adjacent columns. Weights are staged transposed `[kp][n]` in f32, and window rows load in aligned 8-byte pairs.
- **Catalog (policy B):**
  - Matrix configs are limited to 4 or 8 waves with `fm * fn <= 16` (the occupancy rule). FMA configs come from the original's tile list.
  - 6943 forward and 1773 backward knob vectors over all architectures, each compiled at plan build (JIT).
  - The descriptor's constraints state every rule, including LDS per atom (160 KiB on gfx950's 16x16x32 configs).
- **Applicability (descriptor, every field):**
  - groups 1; dilation 1; geometry equal to the config's.
  - Channel bound; `ep` 1 only for channels-fastest output.
  - One input image (its strided span) under 2^31 bytes; activation strides within 32 bits.
  - Grid within 2^31 - 1 work items (y within 65535); formatted weights within 2^31 elements.
  - The fused forward engine also declines an operand whose largest offset passes 2^31.
- **Addressing:** 64-bit image bases and 32-bit buffer offsets within an image; window loads read zeros out of range.

## Fusion

`jitkc:conv_smallc_fwd` claims a forward convolution followed by a chain of pointwise nodes through the kernel's
`y` epilogue hook (coordinates n, k, z, p, q; i32). The chain runs on the fp32 accumulator before the single
rounding at every store: the LDS-slot epilogue (ep 0) before the slot, and the register epilogue (ep 1) and the FMA
kernel's vector and scalar stores directly. The weight pre-pass compiles unfused. The backward-data engine declines
fused graphs.

## Strengths and weaknesses

Measured on gfx942 (MI325X) against the HIP engine, real-model graphs of an internal real-model corpus, each engine
autotuned on a fresh cache (acceptance run 68762415):

| Engine | Engine level (usage-weighted) | Matched (same config both sides) | Graphs timed |
|---|---|---|---|
| Forward | 1.292x | 1.308x | 104 (accuracy), real-model subset for speed |
| Backward data | 1.087x | 1.029x | 70 |

- **Faster than the original:** the port issues fewer VALU instructions in the epilogues and the window staging, with the same MFMA and LDS instruction counts in the reduction.
- **Below 0.95x at engine level:** only shapes whose matched result is at parity. Their selected config matches or beats the original's winner in autotune, but the engine phase times bimodally (p25 at the original's time, median 8-15% above); see the STEM lane notes.
- **The one kernel-level gap found** was the f32 FMA 3-D one-channel config: 0.944x matched, caused by window rows loading as `ds_read_b96 + ds_read2_b32`. It is fixed with paired loads and measures 1.025x matched.
- **Inherited from the HIP engine** (the port tracks it config for config):
  - gfx90a and gfx908 stems trail MIOpen's stride-2 Winograd and CK, because the kernel is LDS-bound there.
  - Large-K NHWC 16-bit stems trail CK.

## Numerical precision

- **Accumulation:** fp32. fp16 and bf16 products are exact in fp32 on the 16x16 atoms; fp32 uses the 16x16x4 atom or FMA. The whole reduction runs inside one block in a fixed order, with one rounding at the store. No split, no atomics. The tree test relaunches every config over a scrambled workspace and compares bits.
- **inf / NaN follow PyTorch.** Forward multiplies the zero padding (0 x inf = NaN); backward data sums only the products of existing dy.
  - Both kernels also multiply zeros that PyTorch never multiplies: the window's zeros (outside the image, c >= C) and the format's zero taps (s >= S).
  - Those products can only turn an output non-finite, so each MMA wave tests its own f32 accumulators (exponent field) and ballots, and each FMA thread tests its own. Only the owner of an inf or NaN output recomputes its outputs exactly from the staged window and weights.
  - There is no barrier and no LDS. The measured cost is within run-to-run spread.
  - The tree test runs an inf / -inf / NaN twin of every case and checks each element's class.
- **Contraction:** the reduction uses explicit fused multiply-adds, the same count as the original. The fusion lowering of the epilogue chain (scale, bias, the gelu_tanh polynomials) emits multiply then add without contraction, while the original compiles with `-ffp-contract=fast-honor-pragmas`. The fix belongs to the shared fusion emitter.
- **gfx90a / gfx908 fp16 MFMA** flush denormal inputs. The provider's device tests carry a per-tap allowance for it.
- **No TF32 form:** the original measured a three-bf16 form at 0.27-0.75x of exact.

## Comparison with MIOpen

The port matches the HIP engine config for config, so its standing against MIOpen follows the HIP engine's (see the
hip kernel provider's `conv/docs/engines/SMALLC.md`). In short:
- 1.0-1.3x against the Winograd stems and 1.8-3.0x against CK 3-D on gfx950, gfx942 and RDNA.
- 0.5-0.6x on gfx90a and gfx908.
- 3-5x against `GemmFwdRest` on single-channel 3-D inputs.

## Prior art considered

- hipconv's patch-embed family solves the related case of filters no larger than the stride with one MFMA GEMM over a gathered input. SMALLC stages an overlapping window once instead, so one structure serves 7x7 s2, 3x3 s1 and patchify.
- The implicit-GEMM view of the hip kernel provider's K1, with the reduction flattened across channels and taps so that a few channels still fill the MMA steps.
- The HIP engine (`ConvSmallcCore.h`) is the direct source of this port. The jitkc kernels reuse jitkc-std's atoms (`std.mfma`, `std.wmma`) and buffer resources (`std.buffer`). No code was copied.

## Next steps and deferred ideas

1. **Epilogue contraction parity:** pick up the shared fusion emitter's contraction fix, then compare fused ISA against the original.
2. **gfx950 measurement:** acceptance on gfx950 (matched and engine level) is not yet run.
3. **gfx90a and gfx908 stems** (inherited from the original): the kernel is LDS-bound; a register-staged window or a stride-2 Winograd-style form would be needed.
4. **Large-K NHWC 16-bit stems:** more output channels per block or a wider register epilogue.
5. **Catalog size and selection:**
   - About 80 candidates per graph against the original's 10-40.
   - Autotune occasionally keeps a slower config by noise.
   - The acceptance harness now records the selected config. Use it to check whether the policy-B catalog should shrink.
6. **Long-tail geometries:** filters and strides are baked per config, so a stem outside the list goes to other engines.

## Tests

- **Tree test** `src/tests/engines/jitkc/conv/smallc/kernels/test_conv_smallc.cpp`:
  - Coverage: every admitted knob vector per target (compiled in parallel, `JITKC_TEST_SHARD=k/n` to split), against an f64 reference.
  - Case mix: NCHW, channels-last with fewer channels, convolution mode and one-sided padding, a sliced view, and many tiles; backward data adds padding past the filter.
  - Checks: the non-finite twin of every case, a bitwise relaunch over a scrambled workspace, and images past element 2^31.
- **Provider host test** `src/tests/.../jitkc_conv/TestJitkcConvSmallc.cpp`: format-plan mirror against the descriptor's lets through the C API, admission and order rules, and one decline per applicability field.
- **Provider device tests:**
  - `TestGpuJitkcConvSmallc.cpp`: the engine's own match, prepare and launch against hipDNN's CPU reference, one config per (atom, epilogue).
  - `TestGpuJitkcConvSmallcFused.cpp`: fused bias, scale, residual, scalars and activations in every dtype and layout.
- **Integration bundles:** `jitkc:conv_smallc_fwd` (ConvolutionFwd, ConvolutionFwdPointwise) and `jitkc:conv_smallc_bwd` (ConvolutionBwd).
