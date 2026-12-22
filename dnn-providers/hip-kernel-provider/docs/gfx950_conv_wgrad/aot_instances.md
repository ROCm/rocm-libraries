# Shape-generic AOT instances: hipkernel:Gfx950ConvWgradAot

`hipkernel:Gfx950ConvWgradAot` packages rocKE's backward-weight (wgrad) convolution
binaries on gfx950 as shape-generic **instances**, in fp16 and bf16, and matches them to
a graph by capability. The instance model is the one of
[`hipkernel:Gfx950ConvFwdAot`](../gfx950_conv_fwd/aot_instances.md) (an instance is a
rocKE `KernelIdentity` holding configuration and capability fields and no problem
extents); this page records what is specific to wgrad and where its catalog and ranker
come from.

## Where the catalog comes from

The source list is rocKE's registered wgrad list,
`rocke/library/dispatch/grouped_convolution_instances/gfx950_wgrad.json`, a baked sweep
result at the `llvm24` flavor (`stable_hash()` covers `llvm_flavor`, so the packaged
identities are valid for that flavor only). Edit it with
`rocke/library/benchmarks/common/grouped_conv/instance_list.py`.

`projects/hipdnn/tools/IngestorGenerator/tools/enumerate_conv_wgrad_aot_instances.py`
reads that list, adds the helper each instance launches (the fold of a folded direct
family, the Stage 2 reduce of a two-stage or cast-through-workspace instance) and writes
`configs/gfx950_conv_wgrad_aot_{fp16,bf16}.instances.json`. The KDPs are generated from
those lists by `make_conv_wgrad_aot_config.py` (see its docstring for the flow) and live
in the bundle's DVC output `artifacts/` (`dvc add artifacts` after regenerating them). The
shipped KDPs are not 1:1 with the registered list, by design: rocKE's
`PROVIDER_HELD_DIRECT_VARIANTS` (`direct_wgrad_dw_cols` and the fold helper only it
needs) is kept out of the KDPs until a ranker trained on a shape it serves codes it, while
rocKE's own dispatcher still serves it. A test in
`rocke/library/tests/test_convolution_backward_filter_aot_packaging.py` pins the
divergence.

## What the pack serves

- fp16 or bf16 only, each of dY, X and dW packed NHWC or packed NCHW (dW as KCYX). An NCHW
  operand runs through an NHWC copy in the caller's workspace, after the plan's own regions
  (the bundle's `ConvNchwTranspose.cpp` kernels, as in the fwd and dgrad engines): dY and X
  are transposed in before the first step, dW out after the last.
- Implicit-GEMM instances: single-stage (split-K through the packed 16-bit atomic, which
  `atomic_16bit_split_k` pins off) and two-stage (an fp32 workspace and a reduce helper).
  `async_dma` is not modelled by the native plan. A single-stage split-K instance rounds
  its 16-bit dW once per split, so it serves only all-NHWC graphs that run unsliced; NCHW
  graphs and batch slices take the instances that round once. On a long reduction the
  resolver runs it at its degree cap (`WGRAD_ATOMIC_16BIT_MAX_SPLIT_K`, 64), where its dW
  misses `torch.testing.assert_close`'s default 16-bit tolerance on any layout while a plan
  that rounds once meets it (the device case `TwoStageSplitKRoundsDwOnceOnLongReductions`
  measures the two-stage side). All-NHWC graphs keep it as the staging base serves them;
  `atomic_16bit_split_k=0` drops it on every layout. The gfx950 catalog currently ships no
  single-stage split-K instance (they run as two-stage instances); the host tests pin
  their handling on hand-built descriptors.
- Direct families, with their fold and reduce helpers.
- Batch slices: on an all-NHWC graph whose dY or X passes the i32 kernel ABI while one
  image fits, an instance whose compute steps add into one zeroed workspace runs its
  compute steps once per balanced batch slice (over windows of dY and X) and its helper
  steps once. A plan that stores dW (a `one_split` tiled instance, a fold) is not sliced.
- A filter covering its whole unpadded NCHW X is planned as a 1x1 conv on C * H * W
  channels over the same bytes (dense convs only).
- bf16 3x3 stride-1 problems (NHWC or NCHW) drop the kernel ids
  `ConvWgradNumericsRefusalIds.inc` lists for their shape, even the last candidate (the
  problem then goes to another engine); the list ships empty.

The launch plan (zeroing, steps, workspace regions) is `gfx950_conv_wgrad_aot_plan`; the
host geometry and the golden vectors that pin the native plan to it are described in the
header of `ConvWgradAotGeometry.hpp`.

## The ranker

The UED binds a trained `sort_kernel_catalog` ranker under the gfx950 key
(`descriptors/rocKE/gfx950_conv_wgrad_aot/heuristics/<id>/sort_kernel_catalog/gfx950/tflops/`,
`model.bin` in DVC). It is a gradient-boosted tree ranker on measured TFLOPS, trained on
graphs measured on gfx950 with the catalog's flavor and validated on held-out graphs
before it was bound (`heuristic.uhd.json` records its feature signature and the
descriptor revisions it was trained against). When the model does not load, the pack's
registered score symbol (`hipkernel.gfx950_conv_wgrad_aot.score`) gives the
deterministic fallback order.

To retrain: regenerate the heuristic for engine `hipkernel:Gfx950ConvWgradAot`, role
`sort_kernel_catalog`, on gfx950 hardware, at a commit whose catalog and descriptors are
the ones to ship; replace `model.bin` (through DVC) and the UED's heuristic binding with
the generated ones, and keep the document ids of the other descriptors. Retrain after any
change to the catalog's families or knobs: the model codes each categorical value it was
trained on, and one it has not seen fails the census's scoring test
(`TheBoundL2KernelRankerScoresEveryShippedKernel`).

## Known follow-ups

- `direct_wgrad_dw_cols` stays out of the KDPs until a ranker trained on a shape it
  serves codes it.
- Plain `direct_wgrad` has no cast-through-workspace plan yet.
- GPU runs of the packed pack (census against a packed product pack, numerics) need
  gfx950 hardware.
