<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# jitkc:conv_narrow_fwd / bwd / wrw — convolutions with at most 8 channels on one side

> Engine ids: `jitkc:conv_narrow_fwd`, `jitkc:conv_narrow_bwd`, `jitkc:conv_narrow_wrw` · Port of the HIP kernel
> provider's `hipkernel:CONV_NARROW_*` (design doc `conv/docs/engines/NARROW.md` at 59049d015af) · Kernels:
> `src/engines/jitkc/conv/narrow/kernels/conv_narrow/` (`conv_narrow_main.lua`, `conv_narrow_fwd.jitkc`, `conv_narrow_bwd.jitkc`,
> `conv_narrow_prepare.jitkc`) and `src/engines/jitkc/conv/narrow/kernels/conv_narrow_wrw/` (`conv_narrow_wrw.jitkc`,
> `conv_narrow_wrw_reduce.jitkc`) · Provider: `src/engines/jitkc/conv/narrow/JitkcConvNarrow.cpp`
> · Journal: [NOTES.md](NOTES.md)

## At a glance

- **What:** the taps go on the GEMM's N axis. Each pixel of the wide operand is multiplied once by every
  (narrow channel, tap) column of the filter, and each output element gathers its taps' products. The wide tensor
  is read once, with a band and strip halo, so the kernels run at the bandwidth roofline's shape instead of a GEMM
  tile that is mostly padding. The algorithm is the HIP engine's; the jitkc port keeps it and its precision.
- **Covers:**
  - **Forward:** network output layers, C wide into K <= 8 (RGB heads 3x3 and 3x3x3, 1x1 heads, 1x7 1-D outputs).
  - **Backward data:** stem input gradients, K wide into C <= 8 (7x7 s2, 3x7x7, 3x3 s2, 3x3 and 3x3x3 s1, 1x1).
    The 7x7 and 3x7x7 classes with C 2-4 need more than 64 KiB of LDS, so only gfx950 serves them, as in the
    original.
  - **Backward weights:** both sides. Output layers take 3x3x3, 3x3, 1x1(x1) and 1x7 filters; stems take 7x7,
    3x7x7, 3x3, 4x4 and 3x3x3.
  - **Common to all three:** fp32, fp16 and bf16; NCHW, NHWC and strided views read in place; 1-D to 3-D; groups 1;
    any padding and dilation. Extents, channel counts and strides are runtime arguments, except the width stride
    for forward and backward data, which each config fixes (the filter class). No TF32 form.
- **Arches:** the vector-ALU form on every target; MFMA 16x16 on gfx90a / gfx942 / gfx950, 16x16x32 on gfx950;
  WMMA on gfx11 and gfx12; on gfx1250 WMMA 16x16x32 (fp16, bf16) and the exact-fp32 16x16x4. The gfx1250 matrix
  forms are new work, not a port: the original ships no gfx1250 narrow configs (see "gfx1250 matrix forms"
  below). gfx908's MFMA configs wait for std.mfma's gfx908 forms (GAPS NAR5).
- **Status (gfx942, MI325X, acceptance harness, job 68761791 at 15472fd8245):** forward 1.138x usage-weighted
  (matched configs 1.018x), backward data 1.086x (PASS), backward weights 1.082x (PASS, matched 1.120x).
  Correctness: every admitted config on gfx90a (kernel tree tests, provider host and device tests, end-to-end
  bundles) clean at 15472fd8245. Remaining gaps and their causes are under "Strengths and weaknesses".
- **Precision:** fp32 accumulation; forward and backward data sum every output element in one thread in a fixed
  order and round once; backward weights adds fp32 partials in split order. Deterministic, no atomics.

## Why it exists

As in the original: an output layer such as a VAE's c128 → RGB 3x3 head is memory-bound (it reads 128 channels per
pixel and writes 3). As an implicit GEMM its N axis fills 3 of 16 matrix-core columns; the explicit-GEMM engines
also write an im2col buffer. The transposed form is a GEMM whose N is narrow channels x taps (27 columns for a 3x3
RGB head, two 16-wide tiles), whose reduction is the wide channel axis, and whose output is a gather of products.

## How it works

Forward and backward data compute, for in pixel p (an x pixel forward, a dy pixel backward), narrow channel j and
tap (t, r, s):

```
P[p][j, t, r, s] = sum_c in[p][c] w'[c][j, t, r, s]
forward:        y[o][j]  = sum_{t,r,s} P[o * stride - pad + (t, r, s) * dilation][j, t, r, s]
backward data:  dx[i][j] = sum_{t,r,s} P[(i + pad - (t, r, s) * dilation) / stride][j, t, r, s]
```

(backward: only where the division is exact and the dy pixel exists). A block owns a segment of output planes, a
band of output rows and a strip of output columns of one image, and streams the in rows its band reads, `rb` rows
of `wr` pixels a step: the lanes' channel runs `pd` steps ahead in registers, the step's products through LDS (two
buffers, one barrier a step), then each thread adds its `op` output pixels' taps. A first launch prepares the
filter as the products' B operand. 3-D filters stream depth (`ds` 1, a ring of `fd` output planes) or take one pass
per depth tap (`ds` 0).

Backward weights is a GEMM over M = wide channels, N = narrow channels x taps, reduction = the wide operand's
pixels. An output layer's wide operand is x and its narrow window maps as in backward data; a stem's wide operand is
dy and its window maps as in forward. A step stages the narrow window one step ahead in registers, expands it into
the B operand in LDS, and multiplies it against the lanes' wide pixel runs; the steps split across blocks into fp32
partials, which a second launch adds in split order.

## Implementation design (jitkc)

- **Kernels and modules:**
  - `conv_narrow_main.lua` is one jkl module shared by the forward and backward-data kernel files (a kernel file
    must be named for its descriptor, GAPS NAR3); each file maps its roles (in, out, prepared filter) and calls
    `build{...}`.
  - `conv_narrow_wrw.jitkc` is the backward-weights kernel; `conv_narrow_wrw_reduce.jitkc` adds the partials
    (64-bit indexing).
  - Auxiliaries (`hipdnn.auxiliaries`, by descriptor name): `conv_narrow_prepare` for forward and backward data,
    `conv_narrow_wrw_reduce` for backward weights.
- **Launch plan (provider, `JitkcConvNarrow.cpp`, the W0-core `ConvPlan`):** `planNarrow` and `planNarrowWrw` are
  the original's `planFor` / `planWrw`: strips as wide as the product row covers with every tap; bands and segments
  halved until the grid has four blocks a dispatch unit (the axis whose halo grows less); splits for about two
  blocks a dispatch unit with partials within 256 MiB. Workspace regions: the prepared filter (`wp`) or the partials
  (`part`). The planner is host-only.
- **Catalog as knob domains and constraints (policy B):** the original's generator rules are descriptor knobs and
  constraints, widened by "every atom on every arch that runs it".
  - Forward / backward data knobs: `dtype`, `atom` (valu, mfma16_*, mfma16x32_*, wmma11_*, wmma12_*, wmma125_*),
    `av` (vector loads where channels are packed; replaces the original's layout field, which its kernel never
    read), `ko`
    (narrow channels 1 / 3 / 4 / 8), `filt` (filter class and width stride, an enum), `cm` (reduction tier) and
    `tile` (an enum over the original's named sweep tiles: wr, rb, nw, op, pd, ds).
  - Backward-weights knobs: `dtype`, `side` (k: output layer, c: stem), `atom`, `av`, `ko`, `filt`, `xs` (the
    stem's width-stride class, which sizes the window pitch at compile time, GAPS NAR1) and `tile`.
  - Constraints: atom / dtype pairing, atom on target, wave legality, A registers <= 128, LDS within the target,
    accumulators <= 128 (wrw), and the gfx11 channels-first groups that always spill dropped.
  - Per-arch vectors on gfx942: forward 1210, backward data 1272; on gfx1250 forward 1184, backward data 1650,
    backward weights 2454 (of which wmma125: 800, 1104, 1458). JIT catalog scale (GAPS N6): about 12k UKDs over
    the three engines, 2-4 MB KDPs, 12-13 ms parse, 12-24 us of matching per UKD.
- **Gates (provider `admits()` and descriptor applicability, one decline test per field):** the narrow side 1-8 and
  narrower than the wide side, groups 1, compute fp32 or unset, one image of each tensor under 2^31 bytes, filter
  and width stride equal to the config's, channel tier, unit depth stride for streaming, vector loads only where
  the strides and alignment allow.
- **Addressing:** buffer resources per image (64-bit image base, 32-bit offsets); out-of-range reads return zero.
- **Register and code-size techniques the port needed** (each measured; details in NOTES.md and GAPS):
  - Per-lane invariants stay in the step (opaque copies of the lane base, stride and thread id); constant-trip
    device loops stay rolled with `jitkc.for_`'s `{unroll = 1}` (the wrw expand loops; an opaque trip count before,
    NOTES 2026-12-05); a uniform decode goes through a device function (reach mask) — LLVM otherwise hoisted them
    into live registers and spilled (GAPS NAR2, NAR7, NAR8).
  - The VALU filter row is wave-uniform: read through the constant address space in wide pieces from one opaque,
    uniform row address (one s_load_dword a value made the channels-last VALU heads 0.21-0.26x).
  - On gfx1250 the VALU vector-load path (`av` 1) runs a channel iteration's VE filter rows (8 for 16-bit, 4 for
    fp32) as a rolled loop, one row of CPT wave-uniform values live at a time. Unrolled, LLVM issued all VE x CPT
    scalar loads together; gfx1250's large LDS admits VALU tiles of up to 294 columns a thread (other targets: at
    most 74), and that set (up to 2352 values) went through VGPR lanes and scratch (NOTES 2026-12-08). Other
    targets keep the unrolled rows.
  - The wrw B expand keeps its step-invariant part in registers: tables built once a block (window index, and for
    up to 8 elements also the B index and pixel; up to 40 elements when the workgroup covers whole B rows); a step
    checks the pixel edge and moves each value with one LDS read and one write (GAPS NAR10).
  - **Code size:** the wrw step loop runs one step body an iteration and swaps the two A buffers by register moves.
    Three copies of the step (a pair for the compile-time buffer names, as the original's step<0>/step<1>, plus a
    tail) with their cold non-finite paths made 46.6 KB of text against the original's 24.6 KB; once the steps were
    cheap, instruction fetch bound the kernel (SQ_WAIT_INST_ANY 9.8x, L2 hits 5.6x, 0.40x matched). One copy: 22 KB
    (GAPS NAR11). Lesson: compile-time buffer naming multiplies code; compare `.text` with the original's.
  - The product gather skips rows past the band's last row under a uniform condition, as the original's break.
  - **The matrix-atom step loop** (forward and backward data) has the original's LDS and scalar instruction forms on
    gfx942 (`llvm-objdump` of both code objects, per 4-step round):
    - The step walk advances incrementally: the next step is the next RB rows, or the next plane's first rows past
      the band (the original's `Walk::next`). Dividing the step number by the steps a plane every turn cost a
      runtime-divisor division (8 `s_mul_hi_u32` a round on the 1x7 layer); there are none now.
    - The products are stored from one lane address with compile-time offsets (slot rows from the atom's lane-0
      layout), so LLVM pairs them: 8 `ds_write2_b32` a round, as the original, instead of 16 `ds_write_b32` (the
      constants inside an i32 index sum blocked it, kb pitfall 39).
    - B fragments read from LDS take a run of U k-steps in one aligned 16-byte read: 8 `ds_read_b128` a round on
      the 3-D f32 backward-data layer, as the original, instead of 16 `ds_read2_b32`.
    - The loop runs ceil(steps / NB) rounds, and every turn after a round's first sits behind a uniform branch on
      the step count, as the original's `turn()`; the last round is the tail. The skipped path hands on zeros for
      the A buffer the turn would have reloaded, so the consumed fragments do not stay live across the turn. With
      the NB turns of a round in one straight-line block, the scheduler interleaved the next turn's address and
      gather work with this turn's: 88-119 VGPRs and SGPR spills on the 1x7 layer, 70 now in both layouts (the
      original: 74 channels-first, 60 channels-last; both 7 waves a SIMD, LDS-bound), 66 on the 3-D
      backward-data layer (the original: 70). Over sampled catalog vectors on five targets VGPRs drop by a median
      of 8-13 and most spilling tiles stop spilling. The branches also replace the separate tail copies of the
      step.

### gfx1250 matrix forms (new work, not a port)

The original has no gfx1250 narrow matrix configs (its NARROW.md lists gfx1250 matrix cores as a next step), so
these forms are this port's own. They follow the gfx12 forms (`wmma12_*`) with gfx1250's atoms through std.wmma:

- **Atoms (`atom` knob):** `wmma125_f16`, `wmma125_bf16` (16x16x32, a lane holds a run of 16 reduction elements)
  and `wmma125_f32` (exact fp32 16x16x4, a run of 2; no TF32 rounding). Descriptor lets: `ka` 32 / 4, `kpl` 16 /
  2; the reduction step (`cstep`, the cm tiers' padding) is 32 channels (16-bit) or 8 (fp32: two k-steps a
  16-byte run, as `mfma16_f32` takes four). The planner reads the same values (`atomOf`).
- **Lane maps:** every A and B fragment is a contiguous run from `A:k0(ln)`, on both operands (forward and backward
  data: the wide pixel's channels and the prepared filter's column; backward weights: a wide channel's pixels and
  the expanded B row). On gfx1250 16-bit a run is a fixed permutation of the hardware K order (std.wmma
  `run_is_hw` false), applied to A and B alike, so the products are unchanged. No kernel takes a lane's K from
  `a_coord` / `b_coord`; the C/D slots use std.wmma's gfx12 row-block layout (`c_row`), as on gfx12.
- **Vector loads (`av` 1)** take whole runs: 16-bit pixels need channels in multiples of 16 (two 16-byte loads a
  fragment), fp32 in multiples of 4. A run lies inside one pixel's channels and is wholly in range or wholly out,
  so gfx1250's whole-vector buffer range check never sees a straddling load.
- **Constraints:** atom on target (`wmma_layout == "gfx1250"`); the A-register (<= 128), accumulator (<= 128,
  wrw) and LDS bounds as on the other targets. With 320 KiB of LDS, gfx1250 admits the 7x7 and 3x7x7 stem
  classes with 2-4 channels that only gfx950 served before. Other targets' catalogs are unchanged.
- **Status:** compiled only (no gfx1250 hardware has run it). Catalog compile results are in NOTES.md.

## Fusion

`jitkc:conv_narrow_fwd` takes a forward convolution followed by a chain of pointwise nodes (the shared conv epilogue:
bias, scale, residual, the activation menu; output heads are usually followed by a bias and a sigmoid or tanh). The
main kernel applies it at hook `y` on (n, k, z, p, q), in i64, to each output's fp32 sum before its single
rounding, inside the store's guard; one thread writes each output, so the chain runs once an element. With no
fusion request the hook emits nothing and the code objects are unchanged. The main kernel is the plan's last launch,
so the shared plumbing compiles it with the request. The original takes no fused epilogue. Backward data and
backward weights decline fused graphs.

## Strengths and weaknesses

gfx942 (MI325X), acceptance harness at 15472fd8245 (job 68761791): engine level = each engine autotuned on a
fresh cache over captured-layout real-model graphs, usage-weighted; matched = the same config forced on both.

| Direction | Engine level | Matched | Below 0.95x | Below 0.8x |
|---|---|---|---|---|
| forward | 1.138x | 1.018x | 9 shapes | 0 |
| backward data | 1.086x | 1.006x | 5 shapes | 0 |
| backward weights | 1.082x | 1.120x | 8 shapes | 0 |

- **Ahead of the original:** 3x3x3 forward output layers (1.17-1.34x matched), 3x3 output layers (1.03-1.24x),
  3x3 s2 stem input gradients at large batch (1.02-1.16x), 3-D input gradients (1.03-1.12x), 3-D output-layer
  backward weights (3x3x3 c96 k3: 322 vs 425 us on the profiled config).
- **Behind:**
  - VALU channels-last output heads, forward (0.81-0.84x): VALU, VMEM and LDS instruction counts now equal the
    original's (the gather's extra LDS reads are gone); the port still issues 1.18-1.23x its SALU and waits
    1.30-1.63x longer (SQ_WAIT_ANY). The wait's source is not yet isolated.
  - Backward weights at 0.88-0.95x: 1x1 output heads (c256 k3, c64 k2) and single-channel 3-D stems (c1 k32
    3x3x3): not yet profiled.
  - 1x7 1-D dense forward (0.88-0.91x matched channels-first, 0.84-0.88x channels-last) and the single-channel 3-D
    input gradient (c1 k32 3x3x3 f32, 0.86x; narrow is the cross-engine winner on both) were measured before the
    step-loop changes above, which give the loop the original's LDS and scalar instruction forms and fewer VGPRs.
    The matched re-measure is pending.
  - 3x3 s2 stem input gradients at small batch (0.91-0.95x): noise-level after the target-string fix; covered by
    STEM_BWD.

## Numerical precision

- **Accumulation:** fp32; one thread per output element in a fixed order (forward, backward data); fp32 partials
  added in split order (backward weights). Bitwise relaunch-deterministic (the device suites compare bits).
- **Contraction:** the VALU products are explicit `jitkc.fma` (36 `v_pk_fma_f32` in the channels-last f32 loop,
  as the original under `-ffp-contract=fast-honor-pragmas`); the matrix atoms multiply-add in hardware.
- **NaN and Inf follow PyTorch** (the original's semantics, kept): products of pixels outside the input are never
  gathered; backward weights gives the explicitly padded GEMM's result (a stem's infinite dy meets x's padding as
  inf x 0 = NaN; an output layer's non-finite x pixel meets only the taps that reach a dy pixel, by a wave vote on
  the loaded fragments and a lane-by-lane add of their products). The acceptance harness grades a pattern that
  differs from the HIP base against PyTorch f64 on the same inputs.
- **TF32:** none; fp32 graphs use fp32 VALU or MFMA 16x16x4 f32.
- **Hardware effects:** the matrix-atom configs inherit the atoms' rounding and subnormal handling (gfx90a MFMA
  subnormal flush, gfx12 WMMA rounding), as the original's do; the VALU form is IEEE fp32 throughout.
  gfx1250's atoms accumulate in fp32 in the hardware's own order; `wmma125_f32` multiplies exact fp32 operands
  (no TF32). Their rounding and subnormal behavior on hardware is not yet measured.

## Prior art considered

- The "taps on N" transposition is the standard way to turn a narrow-output correlation into a GEMM with a wide
  reduction, as in the col2im formulation of transposed convolution run forward (as credited in the original).
- The original HIP kernels (`ConvNarrow.cpp`, `ConvNarrowWrw.cpp`, `ConvNarrowPlan.cpp`) are the algorithm source;
  the port is a re-implementation in jkl, with no code copied. The matrix atoms are jitkc's `std.mfma` /
  `std.wmma`, the buffer loads `std.buffer`, the divisions by uniform extents `std.index`.

## Next steps and deferred ideas

1. VALU channels-last heads: isolate the remaining scalar work and waits (profile shows equal VALU, VMEM, LDS).
2. Profile the remaining backward-weights classes at 0.88-0.95x with the harness's profile phase.
3. Re-measure the 1x7 forward and 3-D c1 input-gradient layers matched after the step-loop changes; if the
   3-D layer stays behind, compare executed counters (memory and wait groups) against the original.
4. From the original's list: a depth-tap-folded reduction for 3-D heads (bandwidth), tile re-sweeps on gfx942 /
   gfx90a / gfx12 / gfx906, gfx908 MFMA once std.mfma's gfx908 forms land (S1).
5. gfx1250: run the matrix forms (and the VALU form) on hardware or the emulator; until then they are compiled
   only. Then tune: the A-register and accumulator bounds (128) are the other targets' and leave most of
   gfx1250's register file unused.

## Tests

- `src/tests/engines/jitkc/conv/narrow/kernels/test_conv_narrow.cpp`, `test_conv_narrow_wrw.cpp` (device, kernel tree): every
  catalog config against a reference over the case classes (output-layer heads, stems, 1x7, 3-D streaming and
  per-tap, odd extents, padding, dilation, strides, both wrw sides) in three dtypes and both layouts; planted inf
  and NaN; bitwise relaunch; a backward-weights tensor past 2 GiB; a fused forward chain (bias, per-element residual,
  clipped relu, add 1) on one config of each atom and vector form.
- Per-kernel budgets `*.test.json`: no scratch or VGPR spills; SGPR spills to VGPR lanes within 320.
- `src/tests/engines/jitkc/conv/narrow/TestJitkcConvNarrow.cpp` (host): graph gates, one decline per field, tier
  uniqueness, workspace sizes, launch order, kernel-match cost.
- `TestGpuJitkcConvNarrow.cpp` (device): every admitted candidate on the case classes through the provider.
  `TestGpuJitkcConvNarrowFused.cpp` (device): fused chains through the forward engine.
- Integration bundles (comprehensive suite): forward and fused forward (`ConvolutionFwdPointwise`), backward-data stem cases (fp32 / fp16 / bf16, NCHW and NHWC,
  7x7 s2, 3x3 s2, 3x3 s1, 1x1, 3x3x3) and backward weights.
