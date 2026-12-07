<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# Implicit-GEMM wgrad: TF32 operands pre-split in global memory — gfx950 case study

Why the TF32 (BF16x3) implicit-GEMM wgrad kernels on gfx950 can read their
operands as pre-split images, where that pays, and what the AOT grid builds
(`WgradConvSpec.tf32_global_presplit_a` / `_b`, tags `gpsa` / `gpsb`). Per
[`platform/AGENTS.md`](../../../../platform/AGENTS.md) §Compliance this
document records methodology, levers and qualitative outcomes only: no
latency, throughput or bandwidth figures appear here.

## Table of contents

- [What was investigated](#what-was-investigated)
- [The lever](#the-lever)
- [Finding 1: the image width is the loader's, not the recorded width](#finding-1-the-image-width-is-the-loaders-not-the-recorded-width)
- [Finding 2: 27 taps pay for the pre-pass, 9 do not](#finding-2-27-taps-pay-for-the-pre-pass-9-do-not)
- [What the grid builds](#what-the-grid-builds)
- [Correctness gate](#correctness-gate)
- [Replay](#replay)

## What was investigated

A TF32 wgrad on gfx950 stages its K-outer tiles pre-split
(`_wgrad_tf32_presplit`): the LDS store splits each loaded fp32 element into
its bf16 `big` / `small` halves once, and the MFMA phase reads both halves.
The store still splits an element once per load, and a wgrad loads each X
element once per filter tap and M tile and each dY element once per N tile.
On the 3-D 3x3x3 layers with 32-64 channels (a short M, `N = 27*C`) the split
is most of the K loop's VALU work and the matrix core idles behind it.

## The lever

`conv_tf32_presplit` (see the forward case study,
[`conv_fwd/fwd_tf32_presplit_case_study.md`](../conv_fwd/fwd_tf32_presplit_case_study.md))
writes an operand's pre-split image once per launch: per chunk of the
consuming loader's width, the bf16 `big` halves then the `small` halves, in
the fp32 chunk's own bytes. A wgrad binary built with `gpsa` (dY) or `gpsb`
(X) takes the image in the operand's kernarg slot with the fp32 addressing and
bounds; its pre-split store takes the loaded vector apart instead of
splitting it. Same halves, same MFMA order: dW is bit-for-bit the in-kernel
split's. Both wgrad operands are activations, so each pre-pass moves the whole
tensor once more (a read and a write of its bytes).

## Finding 1: the image width is the loader's, not the recorded width

The K-outer loader picks the widest vector the tile spreads evenly over the
block, capped by `vector_size_a` / `_b`. On the narrow-M tiles the 3-D layers
use (`t32x256`, `t32x192` over 512 threads) the dY tile holds two elements
per thread, so it loads 2-wide under a 4-wide cap. An image written in 4-wide
chunks then reads as garbage; `--verify` caught every dY-image kernel on
those tiles. `tf32_global_presplit_identity_groups` derives the width from the
identity exactly as the builder does; the benchmark binder and the dispatch
launch plan use it, and a test pins it against the builder's choice across
the AOT twins.

## Finding 2: 27 taps pay for the pre-pass, 9 do not

Ranked same-session with `--fast-rank --verify --timing staged`, the pre-pass
inside every timed launch, on the top count-weighted TF32 wgrad layers of the
corpus:

- 3-D 3x3x3: a pre-split twin ranks first on nearly every layer. X alone
  (`gpsb`) leads on the 32-64 channel layers, where X is re-split 27 times per
  M tile and the M tile covers all of `K`; both operands lead on the 128-256
  channel layers, where dY is re-split across many N tiles too. dY alone was
  never ahead by more than run-to-run noise.
- 3-D stride-2 layers (3x3x3 and 2x2x2): the plain kernel ranks first, the
  pre-split twins far behind. A stride-2 filter reads each input element from
  a few taps at most (2x2x2 from exactly one), so the pre-pass is nearly pure
  overhead.
- 2-D 3x3 and 1x1: the plain kernel ranks first everywhere; the pre-pass costs
  about what skipping the split saves (9 taps, or 1), and on the 1x1 layers
  clearly more.

The model behind the selection: the kernel splits an X element once per tap
that reads it, `Z*Y*X / (sD*sH*sW)` on average, and once more per M tile; the
pre-pass splits it once at the cost of one more pass over the tensor. Only
the 27-tap stride-1 filters clear that, so `identity_supports_problem` offers
a wgrad pre-split binary only where a filter reads each input element from at
least `WGRAD_GPS_MIN_TAPS_PER_ELEMENT` (16) taps; the ranking still decides
between the twins and the plain kernel on the problems that pass.
- The fast-rank probe used to keep every probed kernel's images alive until
  the case ended; on 3-D activations that ran the device out of memory. It now
  frees them with the rest of the chunk's scratch.

## What the grid builds

On gfx950 TF32, next to every (4 / 4) pre-split K-outer wgrad kernel of the
3-D grid (the plain or carried-offset loop and its overlapped
register-prefetch twin, every split-K stage, each with its uniform-decode
twin): an X-only and a both-operand twin, offered to problems that pass the
taps-per-element rule above. No 2-D, pointwise or stream-K twins. The spec and
identity take dY alone as well.

## Correctness gate

- GPU: `TestConvWgradTf32GlobalPresplitBitExact` builds each loop with and
  without the flags, writes the images with the device pre-pass and compares
  dW bit for bit (2-D / 3-D, 1-, 2- and 4-wide loads, two-stage split-K).
- Every timed kernel in the sweeps passed `--verify` with the pre-pass in the
  launch.
- Parity configs 132-141 of `conv_implicit_gemm_wgrad`; byte identity on all
  four LLVM flavors.

## Replay

```bash
python3 -m pytest tests/test_conv_wgrad_tf32.py -k GlobalPresplit
python3 -m pytest tests/test_conv_wgrad_correctness.py -k GlobalPresplit
python3 -m benchmarks.common.benchmark_implicit_gemm_conv --run-from-cache <cache> \
    --arch gfx950 --miopen-file <cases> --kernels-file <labels with gpsb twins> \
    --verify --timing staged --fast-rank
```
