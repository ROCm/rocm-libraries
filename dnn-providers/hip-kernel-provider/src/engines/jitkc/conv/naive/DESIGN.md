<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# conv_naive_fwd / bwd / wrw: coverage-first convolution for any graph the faster engines do not serve

> Engine ids: `jitkc:conv_naive_fwd`, `jitkc:conv_naive_bwd`, `jitkc:conv_naive_wrw` · Kernels:
> `src/engines/jitkc/conv/conv_naive_{fwd,bwd,wrw}/` (one `.jitkc` and one `.jitkcd.json` each; this directory holds the
> family's design doc) · Provider: `src/engines/jitkc/conv/naive/JitkcConvNaive.cpp` on the
> shared conv plumbing ([ENGINES.md](../common/ENGINES.md)) · Port of the hip kernel provider's
> `CONV_NAIVE_FWD/BWD/WRW`

## At a glance

- **What:** direct convolution with one thread per output element (forward, backward data) or one 256-lane
  workgroup per dw element (backward weights). Accumulation is in fp32, and every shape is a runtime argument.
- **Covers:**
  - Directions: forward, backward data and backward weights.
  - Types: fp32, fp16 and bf16, with all three tensors of one type. fp16 also takes HALF compute.
  - Layouts: any element strides (NCHW, NHWC, sliced or padded views).
  - Shapes: 1-D, 2-D and 3-D; any groups, including depthwise; any padding (asymmetric), stride and dilation.
  - Convolution modes: both.
  - Offsets past 2^31 elements.
  - No TF32 sibling.
- **Admission:** within the workload budget only: at most 5000 multiply-accumulates per SIMD lane (about 1 ms
  at 1 GHz). The admitted size therefore scales with the device's compute units.
- **Arches:** every jitkc target. The kernels are plain VALU code with no matrix cores, compiled at plan build
  (JIT only, nothing shipped).
- **Wins when:** almost never on time. It is the best engine only for tiny reductions, such as 1x1 layers with
  few channels and small 3-D depthwise layers.
- **Loses when:** wherever a performance-first engine applies. It is a production engine built for coverage, not
  speed. It is not a test reference; hipDNN's GPU and CPU reference kernels cover that.
- **Precision:** fp32 sums in a fixed order and one rounding at the store; padding taps are skipped.
  Deterministic. No numerical notes.
- **Instances:** one knob (the dtype). That gives one code object per (direction, dtype), compiled once per
  process and shared by every shape.
- **vs MIOpen:** the counterpart of `ConvDirectNaiveConv{Fwd,Bwd,Wrw}`. MIOpen admits those everywhere and lets
  Find reject them; this engine declines poor fits at applicability.

## Why it exists

- **A floor for every graph.** Every convolution graph a caller can build needs at least one engine that runs
  it without the MIOpen provider. The naive engines are that floor for real workloads: they read every field of
  the graph and accept any shape the convolution defines, as long as it fits the workload budget.
- **Coverage first, performance second.** The other engines are designed around performance and cover the
  shapes where that pays. The naive engines make sure the remaining shapes still run, at a predictable cost.
- **Correct with minimal code.** About 90 lines of kernel per direction, no workspace, no configuration space,
  nothing to tune.
- **Poor fits are refused, not ranked down.** MIOpen's naive solvers apply to almost everything, so its
  selection has to keep them out of slow picks. Here the workload budget declines poor fits inside applicability
  instead, and hipDNN selection is unchanged.

## How it works

Forward and backward data: thread `t` owns output element `t` (grid-strided, 64-bit index). It decodes its
coordinates and loops over the reduction channels of its group and every filter tap:

```
y[n,k,o]  = sum over c in group(k), taps f with in-range input of  x[n,c,o*s - pad + f*dil] * w[k,c,f]
dx[n,c,i] = sum over k in group(c), taps f with (i + pad - f*dil) divisible by s of  dy[n,k,(i + pad - f*dil)/s] * w[k,c,f]
```

Backward data is a gather, not a scatter. Each dx element is written exactly once, including elements no output
reaches (they get 0). There is no zero upsampling and there are no atomics.

Backward weights uses one 256-lane workgroup per dw element:
- Lane `j` sums the (image, output position) pairs whose flat index is `j` mod 256.
- The workgroup then adds the 256 partial sums in a fixed binary tree in LDS: lane `j` adds lane `j + half`, for
  `half` = 128 down to 1, with a barrier after each level.
- The reduction is spread over the workgroup without atomics or workspace, and the result is bitwise repeatable.

Convolution mode reflects the filter index (`flip` = 1), so both modes run the same loops.

## Implementation design

**Kernels** (`conv_naive_fwd.jitkc`, `conv_naive_bwd.jitkc`, `conv_naive_wrw.jitkc`, written in jkl):
- **Descriptor params:** every extent, padding, stride, dilation and the three tensors' element strides are
  runtime `i64`, as are `N`, `C`, `K`, `G` and `D/H/W`. The output extents `Z/P/Q` are params too, because pre
  and post padding may differ. So one code object per dtype serves every problem of its direction.
- **Directions in forward roles:** all three descriptors use the same parameter names. Backward data takes dx as
  `x` and dy as `y`; backward weights takes dw as `w` and dy as `y`.
- **Rank:** 1-D and 2-D problems are padded to 3-D on the host: leading extents 1, padding 0, stride and dilation
  1, tensor stride 0. That changes no index computation.
- **Element conversion:** loads widen to fp32, and the store narrows once to the element type.
- **Address facts:** the tensor loads and the store are built in `jitkc.ir_flags("inbounds")`. Every offset is an
  element of its tensor: an input is read only after its coordinates passed the range check, and the output offset
  is a decoded coordinate. On LLVM 24 the code objects are byte-identical to those without the flag (gfx942, gfx90a,
  gfx950, gfx1201, gfx1151), so it states a fact for later compilers and costs nothing.
- **Skipped taps:** taps outside the image are skipped with nested `jitkc.if_` results, which carry the
  accumulator through the loop (jkl has no `continue`).
- **Launch:** 256-lane workgroups, at most 2^20 workgroups; the kernels stride over the rest. One launch, no
  workspace.
- **SGPR budget:** the 40 wave-uniform `i64` arguments (80 SGPRs) are live across the tap loops. LLVM spills some
  of them to VGPR lanes (`v_writelane`), never to scratch. The kernels' `.test.json` budgets record this, with
  the reason.

**Provider** (`JitkcConvNaive.cpp`, spec structs on `JitkcConvEngine.hpp`):
- **Parse:** the shared `JitkcConvProblem` parse reads and gates every field of the graph, the node and the three
  operands, in all three directions:
  - node and operands: one convolution node; conv mode CROSS_CORRELATION or CONVOLUTION; three distinct,
    non-virtual tensors of one type among fp32, fp16 and bf16;
  - compute type and shape: compute type UNSET or FLOAT (HALF also for fp16); rank 3 to 5; positive extents;
    non-negative strides; a written tensor with distinct addresses for distinct elements;
  - convolution parameters: padding, stride and dilation of the spatial rank; groups implied by the filter;
    output extents exactly as the convolution produces;
  - overflow: every product checked for 64-bit overflow.
- **Admission:** the engines add only the workload budget (`withinNaiveWorkloadBudget`):

```
lanes        = compute units x 64            (two CUs per WGP where HIP reports WGPs;
                                              16 CUs assumed when the device reports none)
outputLanes  = written elements              (fwd, bwd)  |  dw elements x 256  (wrw)
perLane      = ceil(MACs / min(lanes, outputLanes))
admitted    <=> perLane <= NAIVE_MACS_PER_LANE_BUDGET (5000)
```

  5000 MACs per lane is about 1 ms at a conservative 1 GHz and 0.005 MACs per lane-cycle. That is the low end of
  what MIOpen's naive kernels measured on gfx950 and gfx1151 when their own work gate was calibrated. On a 304-CU
  MI325X it admits roughly 97 M MACs once the output fills the device; on a 60-CU MI50, about 19 M.
- **Order and score:** each engine is its direction's coverage floor (`COVERAGE_FLOOR`) and ranks after every
  other conv engine of that direction. Its score is constant: one variant per dtype leaves nothing to rank.
- **Compilation and loading:**
  - The provider compiles the descriptor at plan build through the jitkc worker, and memoizes the result by
    compile key.
  - It persists the result in hipDNN's cache directory, so a later process reuses it.
  - The code object is loaded once per process and device; plans share the module.
  - The hipDNN descriptors (UED, KDP) are generated by `jitkc hipdnn` at build time (`AOT_SELECT none`), so
    nothing is checked in.

## Fusion

`jitkc:conv_naive_fwd` applies a fused pointwise epilogue at its single store. The epilogue runs at the kernel's
hook `y`, on the fp32 accumulator, with all five output coordinates in scope:
- **Operands:** bias, scale, residual (per-element, any layout), device and constant scalars.
- **Activations:** clipped relu and the smooth activations.
- **Lowering:** the epilogue lowering contracts multiply-add pairs into FMAs. The activations use the hardware
  exp2, log2 and reciprocal with correction terms ([conv_common/NOTES.md](../common/NOTES.md), "Fused
  epilogue activations").
- **Coverage:** the engine claims a fused graph exactly when it claims the convolution alone, so fusion never
  widens its coverage.
- **Other directions:** backward data and backward weights take no epilogue.

## Strengths and weaknesses

- **Admission is a property of the device.** The same graph can be admitted on a large part and declined on a
  smaller part of the same architecture. For example, a 14x14 3x3 layer with C = 512 and K = 64 fits on MI325X
  (304 CUs) at about 4.6 k MACs per lane. On gfx1201 (64 CUs) it needs about 14 k and is declined.
- **Shared gate, shared admission.** The workload gate is the HIP engine's, so the jitkc engines admit the same
  graphs as `CONV_NAIVE_*` on the same device.
- **Where naive is the best engine,** the graphs take 8-130 µs: 1x1 layers with 1-4 output channels, and 3-D
  depthwise layers at batch 2. Those times are at noise level in absolute terms.
- **No graph depends on it.** On every graph of the 1,998-shape subset of the internal real-model corpus, some
  other engine is also admitted.

## Numerical precision

- **Accumulation:**
  - fp16 and bf16 operands convert to fp32 exactly; one FMA per term.
  - The order is fixed: reduction channel, then depth, row and column taps. Backward weights uses the lane sums
    and the fixed tree.
  - One rounding to the output type.
- **NaN and infinity:**
  - Padding taps are skipped rather than multiplied by zero, so a NaN or infinity in the input reaches exactly
    the outputs whose real taps read it. That matches hipDNN's CPU reference.
  - With an infinite filter value, a reference that multiplies zero padding (PyTorch's im2col forward) gives NaN
    at border outputs where this engine gives ±inf. No test covers infinite filters.
- **Determinism:** forward and backward data have one writer per element and a sequential loop. Backward weights
  adds the lane partial sums in a fixed tree. The device tests relaunch every case and compare bits.
- **Contraction:** the kernels build each term as an explicit FMA, so their numerics do not depend on LLVM
  contraction. A fused epilogue contracts its own multiply-add pairs, as the HIP epilogue does.
- **TF32 and numerical notes:** none. The engine stays exact and has no TF32 sibling. No matrix cores are used,
  so gfx12 WMMA rounding does not apply. The kernels set no denormal mode, so fp32 denormals are kept on every target
  (the AMDGPU default).
- **Tolerance:** graded with the plain convolution tolerance. Its terms cover the reduction length and the
  output rounding; no numerical-note term applies.

## Comparison with MIOpen

- **Types and layouts:** MIOpen's `ConvDirectNaiveConvFwd/Bwd/Wrw` cover more types: int8, fp8, bf8, and mixed
  types where two of the three tensors share a type. But they cover only packed NCHW/NCDHW and NHWC/NDHWC
  layouts, and only tensors whose lengths fit 32 bits.
- **Work decomposition:** MIOpen's forward naive kernel launches a workgroup per (image, output channel) for
  NCHW, or per (image, output row) for NHWC, and loops over the plane inside. This engine launches one thread per
  output element (one workgroup per dw element), with any strides.
- **Applicability:** MIOpen admits its naive solvers on almost every problem and relies on Find timing to reject
  them, so a slow naive pick is possible with immediate mode or a missing find-db entry. Here the budget declines
  poor fits at applicability, so neither autotune nor the heuristic sees them.
- **Mixed types:** MIOpen serves mixed-type convolution only through its naive kernels. This engine requires one
  type, which is the family's documented gap.

## Prior art considered

- MIOpen's naive kernels (`naive_conv_*`) and their applicability rules. The per-lane workload idea comes from
  the calibration of a work gate for those kernels.
- The hip kernel provider's `CONV_NAIVE_FWD/BWD/WRW`: this is a port of their algorithm, gates and workload
  budget into jitkc's kernel language.
- No code was copied from MIOpen. The kernels were written for hipDNN's strided-tensor model.

## Current status against the HIP engine

The port has no correctness failures:
- The kernel-tree, provider and end-to-end tests pass on gfx942, gfx90a, gfx950 and gfx1201.
- The end-to-end lanes run the ConvolutionFwd (plus fused), ConvolutionBwd and ConvolutionWrw bundles, with zero
  failed cases.

**Performance** is measured as HIP engine time divided by jitkc time, autotuned, usage-weighted geomean over the
real-model shapes each engine admits. Matched-config figures are in parentheses. These runs measured kernels that
add three changes, not yet integrated here, to the ones in this tree:
- magic-divisor index decoding;
- tap offsets carried across the loops instead of multiplied per tap;
- a unit-filter forward path that skips the tap loops when T = R = S = 1.

| GPU | fwd | bwd | wrw |
|---|---|---|---|
| gfx942 (MI325X) | 1.263x (1.122x) | 1.888x (1.542x) | 1.592x (1.383x) |
| gfx90a | 1.142x (1.096x) | 1.633x (1.398x) | 1.630x (1.362x) |
| gfx1201 | 2.307x (2.218x) | 1.825x (1.420x) | 1.599x (1.390x) |

- No shape is below 0.8x. Each shape below 0.95x has a recorded reason: per-channel loop overhead on unit-filter
  layers, or timing transients on short kernels.

## Next steps and deferred ideas

1. **Integrate the measured kernel improvements.** Magic-divisor decoding, carried tap offsets and the
   unit-filter forward path are what the performance table measures.
2. **Calibrate the budget per architecture.** 5000 is a single starting value. Cross-architecture timing of the
   three kernels would let the budget follow measured lane throughput: VALU rate differs between CDNA and RDNA,
   and wrw differs from fwd. Payoff: fewer slow admissions on small parts, more coverage on large ones.
3. **Make the device dependence explicit in coverage tooling.** Record each architecture's coverage map on its
   smallest part.
4. **Cheap speedups that keep the coverage-first design.** Vectorized loads along the contiguous dimension, and
   per-thread register blocking over a few output channels, without adding a configuration space. Raising lane
   throughput lets the budget admit more shapes.
5. **Fewer live 64-bit arguments.** i32 sizes where the problem allows them, which would remove the SGPR spills.
6. **Mixed and integer types.** If hipDNN takes on mixed-type convolution, the naive kernels are the natural
   first engine for it, with separate element types for x, w and y.
7. **Infinite filter values at borders.** Decide whether the engine should multiply zero padding, as PyTorch's
   forward does, and add the test.

## Tests

- **Kernel tree** (`src/tests/engines/jitkc/conv/naive/kernels/test_conv_naive.cpp`): every direction in f32, f16 and bf16 through the C
  API JIT, against an f64 scatter reference. Cases:
  - layouts: NCHW, NHWC and a sliced view;
  - shapes: 1-D, 2-D and 3-D; groups and a depthwise multiplier; asymmetric padding with stride and dilation;
  - convolution mode, output extent 1, and a long reduction;
  - a batch placed past element 2^31.

  The written tensor is poisoned first and must be written everywhere, and a relaunch must reproduce the bits.
  Each kernel's `.cases.json` and `.golden.json` add run cases and resource budgets.
- **Host** (`src/tests/.../jitkc_conv/TestJitkcConvNaive.cpp`):
  - the shared parse in every direction;
  - what the engines accept and the problem they derive;
  - one refusal per gated field;
  - the workload gate;
  - each kernel matcher against its real descriptor;
  - the order after the provider's other conv engines.
- **Device** (`TestGpuJitkcConvNaive.cpp`, `TestGpuJitkcConvNaiveFused.cpp`): each engine's own match, JIT
  prepare and launch, against hipDNN's CPU reference in every dtype and both layouts. The fused cases cover every
  epilogue operand and activation against an f64 chain. Each case is relaunched and must reproduce its bits.
- **End to end:** the engine-pinned lanes `jitkc-conv-naive-{fwd,bwd,wrw}-<arch>` run hipDNN's integration
  bundles through the provider.
