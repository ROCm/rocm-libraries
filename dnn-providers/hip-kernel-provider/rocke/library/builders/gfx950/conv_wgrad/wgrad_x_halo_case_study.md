<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# Implicit-GEMM wgrad: zero-halo X image for the uniform-decode loader — gfx950 case study

Why the 3-D 3x3x3 wgrad kernels on gfx950 can read X from a zero-padded copy,
what that removes from the K loop and where it pays
(`WgradConvSpec.x_halo_image`, tag `hlo`). Per
[`platform/AGENTS.md`](../../../../platform/AGENTS.md) §Compliance this
document records methodology, levers and qualitative outcomes only: no
latency, throughput or bandwidth figures appear here.

## Table of contents

- [What was investigated](#what-was-investigated)
- [The lever](#the-lever)
- [Finding 1: the loop is not instruction-bound once the masks are gone](#finding-1-the-loop-is-not-instruction-bound-once-the-masks-are-gone)
- [Finding 2: TF32 gains, fp32 mostly does not](#finding-2-tf32-gains-fp32-mostly-does-not)
- [Finding 3: the image must fit the kernels' i32 operand range](#finding-3-the-image-must-fit-the-kernels-i32-operand-range)
- [What the grid builds](#what-the-grid-builds)
- [Correctness gate](#correctness-gate)
- [Replay](#replay)

## What was investigated

The K loop of the 3-D 3x3x3 wgrad kernels (`uniform_k_decode`, 32-64 channel
layers) carried an instruction mix far from its matrix work: per iteration the
TF32 tile issued a dozen MFMAs next to roughly ten times as many vector ALU
instructions (the `cndmask` / `cmp` pairs of the per-element bounds mask of the
X loads: one in-range test per spatial axis per loaded vector, plus the
past-the-filter column test) and more scalar instructions than that (the
per-tile row decode: three magic divisions and two dot products of
(n, do, ho, wo) with the strides of dY and of X).

## The lever

`conv_halo_pad` (`kernels/common/conv_tf32_presplit.py`, next to the TF32
pre-split pre-pass) writes X once per launch into the interior of a zero-filled
`[N, D + 2 pD, H + 2 pH, W + 2 pW, C]` image: one block per haloed row, so no
index division, and the BF16x3 pre-split of the pre-split twins happens on the
way (the image is then the pre-split image of the haloed tensor in chunks of
the loader width). A kernel built with `x_halo_image` is launched on the haloed
problem (`halo_problem`: input extents grown by the pads, pads 0; the output
extents are unchanged) and reads the image where it read X:

- every tap read of a valid output row is inside the image, so the loader
  needs no mask: rows past the reduction range read past the end of the
  buffer (zero), and columns past the N tile are never stored;
- dY is dense NHWK, so its offset is linear in the reduction index (one
  multiply per tile instead of a two-row pick);
- the X offset of the next output row is the current one plus one of a few
  loop-invariant steps (one per carry into `ho`, `do`), so the per-tile dot
  products and the per-axis uniforms of the pad checks disappear.

## Finding 1: the loop is not instruction-bound once the masks are gone

On the TF32 tile the vector ALU work per iteration falls to a small multiple
of the MFMA count and the scalar work to well under half; kernel time falls
by less than the instruction count does. Counters on the layer where the
tile was dissected show the matrix unit still mostly idle and the waves
spending a large share of their cycles in `s_waitcnt`: the loop is bound by
the L2 traffic of the im2col reads (each X element is loaded once per filter
tap), not by issue slots. A carried row decode across K steps (the other
planned lever) would take a further slice of the scalar work; it was not built
because a probe build bounds its value: with the per-tile decode replaced by
two multiplies (wrong results, same load footprint) the kernel ran no faster
than the halo kernel within run-to-run noise.

## Finding 2: TF32 gains, fp32 mostly does not

Ranked same-session, `--fast-rank --verify --timing staged`, pre-pass inside
every timed launch, base / new / base interleaved on one GPU:

- TF32 (X pre-split already needs a pre-pass, so the halo adds only the
  padding writes): the halo twins lead on nearly every 3-D 3x3x3 layer of the
  corpus, by single-digit to low-double-digit percentages on the
  count-weighted top layers.
- fp32: the copy is an extra pass over a tensor the plain kernel reads
  directly, and the fp32 loop is less VALU-bound (a 16x16x4 fp32 atom takes
  four times the matrix time of the 16-bit atoms), so the gain is a few
  percent on the large layers and none on the small ones.

## Finding 3: the image must fit the kernels' i32 operand range

AOT kernels take operand byte sizes as i32 and address them through buffer
resources, so no operand may exceed 2^31 - 1 bytes. The padded image is a few
percent larger than X: the largest layers of the corpus (X just under the
limit) no longer fit as a whole. The benchmark binder slices such a launch over
the batch, which only a kernel that accumulates into dW can serve (the
packed-atomic split-K family, dW zeroed once before the first slice); the
two-stage twins are skipped there, and a halo twin that also reads a pre-split
dY is skipped.

## What the grid builds

On gfx950, next to every 3-D uniform-decode wgrad kernel at (4, 4) loads that
reads a pre-split X (TF32: X alone and X with dY) or, for fp32, the
register-prefetch loop: a copy with `x_halo_image`. Offered by the same
taps-per-element rule as the pre-split twins. The sweep ranks each against its
plain sibling per problem and split-K degree (the TF32 accuracy floor of the
minimum split-K degree applies unchanged, the identity being otherwise the
same).

## Correctness gate

- GPU: `tests/test_conv_wgrad_x_halo.py` checks the pre-pass against a host
  pad (plain and pre-split, every group width) and dW of the halo kernels
  bit for bit against the plain kernels on 2-D and 3-D, fp32 and TF32, over
  the carried-offset, plain, overlapped and two-stage loops, strided problems
  and the XCD tile walk.
- Every timed kernel in the sweeps passed `--verify` with the pre-pass in the
  launch.
- Parity configs 146-152 of `conv_implicit_gemm_wgrad` and 9-15 of
  `conv_tf32_presplit`; byte identity on all four LLVM flavors.

## Replay

```bash
python3 -m pytest tests/test_conv_wgrad_x_halo.py
python3 -m benchmarks.common.benchmark_implicit_gemm_conv --run-from-cache <cache> \
    --arch gfx950 --miopen-file <cases> --kernels-file <labels with hlo twins> \
    --verify --timing staged --fast-rank
```
