<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# rmsnorm: RMSNorm forward inference with a fused unary epilogue

> Engine id: `jitkc:rmsnorm` · Kernel: `kernels/rmsnorm/` (one `.jitkc` and one `.jitkcd.json`) · Provider:
> `JitkcRmsNorm.cpp` in this directory · Kernel notes: [NOTES.md](NOTES.md)

## At a glance

- **What:** `y[r, :] = x[r, :] * gamma / sqrt(mean(x[r, :]^2) + eps)`. One workgroup per row; each thread
  accumulates the sum of squares over a strided slice of the row in fp32, a workgroup tree reduction in LDS
  combines them, and a second pass over the row normalizes, scales, applies the epilogue and stores.
- **Covers:**
  - Phase: forward inference. Training (an `inv_rms` output) and bias decline.
  - Types: fp32, fp16 and bf16, with x, gamma and y all of one type.
  - Layouts: packed row-major operands. Leading axes before the normalized run are the rows; the run is one
    contiguous row. Axes of extent 1 may carry any stride.
  - Fusion: one parameter-free unary pointwise node on y (relu, sigmoid, tanh, swish, gelu-tanh, neg, abs,
    exp). A pointwise mode with attributes or a second operand declines.
  - Limits: rows, columns and rows x columns each fit in int32.
- **Arches:** every jitkc target. RDNA arches are built for their generic target (`gfx11-generic`,
  `gfx12-generic`), so one object per vector serves every member; CDNA arches are built per arch. Unfused plans use
  the shipped AOT objects for the arches the build staged; fused plans and JIT entries compile at plan build, for
  the entry's own target (the generic target on an RDNA member).
- **Instances:** knobs `dtype`, `block` (threads per row: 64 to 1024, a multiple of the wave size) and `vec`
  (elements per load: 1, 2, 4 or 8; at most 4 for fp32). The descriptor's applicability requires
  `cols % vec == 0`.
- **Ranking:** jitKC engines' interim instance ranking ([jitkc-engines.md](../../../../../docs/jitkc-engines.md#instance-ranking)):
  the most specific entry first, which here is the widest `vec` whose divisibility requirement the row meets
  (`cols % vec == 0`). Among entries of one `vec`, this engine's tie-break picks the `block` that gives each thread
  about four row strides, then a shipped object before a JIT entry. A trained UHD model replaces the rule.
- **Precision:** fp32 accumulation and normalization, one rounding to the operand dtype at the store.

## Not yet covered

- Training (`inv_rms` output), bias, and the backward pass.
- Strided and padded rows (non-packed operands).
- Pointwise epilogues with attributes or a second operand.
