<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# In-kernel dW clear for the atomic split-K wgrad (gfx950, fp32 / TF32)

Measured numbers are deliberately absent — see `platform/AGENTS.md` §Compliance.

## Problem

Weight gradients with few output channels (detection heads: K of 2 to a few
dozen, mostly 1x1, some 3x3 on small images) are a skinny GEMM: M = K is one
narrow tile, N = Y*X*C is a few tiles, and the reduction N*Ho*Wo is long. The
atomic split-K kernel covers the device by splitting the reduction, which
means dW has to be zeroed first. A whole call was therefore two dispatches,
a memset of dW and the kernel, and on these layers each dispatch costs about
as much as the kernel's own work: the trace showed the memset as long as most
of the kernel, plus the gap between the two.

## Root cause, measured with a kernel trace

* The fill dispatch of a few-kilobyte dW costs about the same as an empty
  kernel; a hand-written zero kernel instead of the runtime fill costs the
  same.
* The split-K kernel's work above the empty-kernel floor is a small part of
  its time on these shapes. So the second dispatch, not the GEMM, is the gap.
* A no-MFMA (VALU dot-product) prototype that streams X with wide loads and
  reduces K <= 8 outputs per lane was not faster than the MFMA tile: the
  reduction and the atomics dominate, not the math.

## Mechanism (`WgradConvSpec.zero_flag`, tag `zf`)

1. K slice 0 of each output tile stores zeros over its in-bounds tile, issues
   an agent-scope release fence, and after a workgroup barrier thread 0 writes
   the launch token into the tile's two ready words in `zf_flags` (high word,
   then the releasing low word).
2. Every other slice, before its atomics, has one wave poll both words until
   they hold the token, then a workgroup barrier. The polls are relaxed
   (`global_flag_wait_eq(..., ordering="monotonic")`): what follows the wait
   is agent-scope atomics, performed past the per-XCD L2 where the released
   zeros already are, so no acquire is needed.
3. The words are never cleared. Each launch passes a token (`zf_tok_lo`,
   `zf_tok_hi`) that differs from the previous launch's on the same buffer
   (`zero_flag_tokens`: a process counter and a per-process random high word),
   so stale words never match.
4. Slice 0 waits on nothing and precedes the other slices of its tile in
   launch order (z is the slowest grid axis), so every wait completes. The
   tile remaps (XCD order, chiplet swizzle) are rejected for that reason.

## Levers (keep / revert)

| Lever | Outcome |
|---|---|
| Waiters poll with an acquire load (`global_flag_wait_eq` default) | Revert: every poll invalidates the XCD's L2 (`buffer_inv sc1`); with every wave of every waiting workgroup polling, the kernel lost most of the dispatch it saved. |
| One polling wave per workgroup, acquire | Better, still slower than relaxed polls: one invalidate per workgroup is still on each workgroup's tail. |
| Relaxed polls (new `ordering="monotonic"`) | Keep: the clear and the wait together cost a small fraction of the saved dispatch. |
| Wait at the start of the kernel instead of before the epilogue | Revert: the waiters then spin while slice 0 is still clearing. |
| No-MFMA dot-product kernel for K <= 8 (HIP prototype) | Not built: not faster than the MFMA split-K tile; the extra dispatch is the gap, not the math. |

## AOT grid

A `zero_flag` twin of every atomic split-K wgrad kernel with tile_m in
`CACHE_WGRAD_ZERO_FLAG_TILE_M` (16, 32, 64), pointwise copies included, fp32
and TF32, gfx950; the benchmark ranks it next to the memset + kernel pair.
A cached twin launches without the memset, two pre-packed launches
alternating tokens.

## Correctness gate

`tests/test_conv_wgrad_zero_flag.py`: dW and the ready words start as
garbage, and a second launch (next token) finds the first launch's words and
a filled dW and must clear rather than add; ragged N, several M tiles, 3x3,
cshuffle and TF32. Every swept binary passes `--verify`.

## Replay

```
python -m benchmarks.common.benchmark_implicit_gemm_conv --run-from-cache <cache> \
  --arch gfx950 --miopen-file <cases> --fast-rank --verify --timing staged --split-k 0
```

Under `rocprofv3 --kernel-trace` the memset-free launch shows one dispatch per
call where the plain split-K kernel shows the fill and the kernel.
