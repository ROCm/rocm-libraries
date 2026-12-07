# Packaged gfx950 batch normalization

Three engines run rocKE's batch normalization kernels through the HIP Kernel
Provider on gfx950, one engine per operation:

| Engine | hipDNN node | Computes |
|---|---|---|
| `hipkernel:Gfx950BatchnormInferAot` | `BatchnormInferenceAttributes` and `BatchnormInferenceAttributesVarianceExt` | `Y` from `X`, mean, inverse std or variance plus epsilon, scale, bias |
| `hipkernel:Gfx950BatchnormFwdTrainAot` | `BatchnormAttributes` | `Y` from batch statistics; optional running-statistic update and optional saved mean / inverse std |
| `hipkernel:Gfx950BatchnormBwdAot` | `BatchnormBackwardAttributes` | `dX`, `dScale`, `dBias`, with or without saved statistics |

The kernels are rocKE's own batchnorm family
(`rocke.instances.common.batchnorm2d` and `batchnorm2d_ro`), used as they are:
their arguments already follow the hipDNN contract, so the engines only map
graph tensors to kernel arguments, fold the tensor rank, choose a launch plan and
size the workspace. The Python side of that mapping is
`rocke/library/builders/common/batchnorm.py`; the native packs
(`src/engines/kernel_ingestor_engine/packs/BatchnormAot*.{hpp,cpp}`) port it and
are held to it plan by plan (see [Tests](#tests)).

## What a graph must look like

- One batchnorm node of the engine's operation and nothing else; compute type f32 or
  unset; no execute-time override shapes.
- `X` packed channel-first (`NCHW`, `NCDHW`, `NCL`) or channel-last (`NHWC`,
  `NDHWC`, `NLC`) of rank 3, 4 or 5. Spatial extents fold into `(h, w)`: the
  leading ones into `h`, the last into `w`.
- `X` fp16, bf16 or fp32. `Y` (forward) or `dY` (backward) has `X`'s dtype, or is
  f32 beside a 16-bit `X`. `dX` has `X`'s dtype.
- Every per-channel operand (scale, bias, mean, variance, inverse std, running and
  saved statistics, `dScale`, `dBias`) is f32 with shape `[1, C, 1, ...]`.
- Epsilon and momentum are one-element scalar operands with finite values;
  epsilon is non-negative.
- Forward training: the running statistics are all present (momentum, both
  inputs, both outputs) or all absent; the saved mean / inverse std pair is two
  device tensors (requested), both virtual or both absent (not requested).
- Backward: when both saved statistics are present the kernels read them. When
  either is absent both are recomputed from `X` by a statistics pre-pass. The
  backward node has no epsilon operand, so the pre-pass uses `1e-5`.
- Every bound tensor is a distinct graph tensor (a kernel reads `X` more than
  once, so no output may be `X`), not ragged, and declared 16-byte aligned (a
  multiple of 16 bytes). At execute time every device pointer and the workspace
  must be 16-byte aligned too, or the execute fails with `BAD_PARAM`.

Refusals the engines state on purpose:

- `N*C*H*W >= 2**31`: the kernels index elements with 32-bit integers.
- Forward training with one value per channel (`N * spatial == 1`): there is no
  batch variance.
- fp32 `X` with a narrower `Y` / `dY`, and anything not listed above.

## Kernel families and plans

Each packaged kernel is a shape-generic AOT instance. The problem reaches it as
kernel arguments, so one instance serves every problem its build-time
capabilities admit. Families (the `kernel_family` knob):

- `dyn`: one block per channel group, any `N`, `H`, `W`. The training forward also has
  register-cached single-pass kernels (`reg_chunks` > 0): each thread keeps its chunks of the
  channel in registers, so `X` is read once and the statistics need one reduction round. They
  serve a channel that fits the register cache. The `ragged` ones also serve an `H*W` that is
  not a multiple of the vector width (the last chunk of a row is loaded end-aligned).
- `flat`: element-wise inference.
- `split`: cross-block reduction, a `reduce` launch then an `apply` launch, with
  f32 partials in the workspace.
- `nhwc`: channel-last kernels: `infer`, `fused` (one launch), or `reduce` plus
  `apply`.
- `mcw`: several channels per wave, for small tensors.
- `ro`: read-once persistent grid that exchanges partial results through the
  workspace. The engine checks at run time that the grid fits the device's
  co-resident block capacity, using the occupancy of the loaded code object.
- `bwd`: single-launch backward. This includes a fused variant that computes the
  statistics itself and a register-cached variant that reads `X` once (a `ragged` fused
  variant serves an `H*W` that is not a multiple of the vector width).

A plan runs one to four launches: an optional statistics pre-pass (backward
without saved statistics), then the instance's own one or two launches.
Kernels that only another instance's plan launches are catalog instances marked
`helper`: the `reduce` halves and the backward pre-pass kernels. They never match
a graph on their own.

A `split`, non-fused `nhwc` or `ro` kernel is offered three times (`geom_rank`
0, 1, 2): the same compiled code run with its best, second-best and third-best
launch geometry for the problem.

## Workspace

The plan lays out the workspace:

- `stats_mean`, `stats_inv_variance`: f32 per channel, packed at offsets 0 and
  `4 * C`. Only a backward plan without saved statistics has them; the pre-pass
  writes them.
- `scratch`: f32 partials of `split`, two-launch `nhwc` and `ro` plans, at a
  256-byte boundary.
- `sync`, `err` (and `sync_stats`, `err_stats` for an `ro` pre-pass): the
  read-once exchange counters and error flag, each at a 256-byte boundary.

The exchange and error regions are the only regions the kernels read before
they write them. The executor zero-fills them before the first launch. Adjacent
regions are merged, so an `ro` plan costs one fill. Every other region is fully
written before it is read, so a workspace poisoned between executions gives the
same result. The engines keep no state across executions.

## Which instance runs

- Static default order (all three engines): each serving instance scores its
  priority plus a boosted-tree prediction of its time relative to the best
  instance. The prediction is computed from the problem, the instance and its
  plan. Ties break by catalog order. The model is data in rocKE
  (`rocke/library/dispatch/batchnorm_default_order/`).
  `tools/make_bn_default_order.py` flattens it into `packs/BatchnormAotOrderModel.hpp`.
- No engine binds a trained L2 ranker. The forward-training and backward order models were
  refitted on the measured times of every catalog instance of the swept graphs (100 trees,
  depth 8; the graphs the register-cached and ragged kernels serve were swept again with them
  in the catalog); the forward-training one replaces the earlier bound `tflops` ranker. The
  inference engine keeps its static order, which a retrained model did not beat on held-out
  graphs.
- Autotuning (`BenchmarkPlan`) times every serving instance and replaces both.

## Catalog and regeneration

The catalog is rocKE's registered instance list per operation
(`rocke/library/dispatch/batchnorm_instances/gfx950_batchnorm_<op>.json`), turned
into per-dtype lists in `projects/hipdnn/tools/IngestorGenerator/configs/` by
`tools/enumerate_bn_aot_instances.py`. Instances per engine (fp16 / bf16 / fp32,
including helpers and geometry ranks): inference 51 / 51 / 29, forward training
227 / 227 / 64, backward 272 / 272 / 75.

Regenerate in this order after a catalog or adapter change:
`enumerate_bn_aot_instances.py`, then `make_bn_aot_config.py`, `generate.py` and
`make_bn_aot_config.py --stabilize-ids` (descriptor bundles; the KDPs go to the
`artifacts/` DVC folder, remote `ingestor`), `make_bn_aot_test_vectors.py` (golden plan vectors), and
`make_bn_default_order.py` (after a default-order model change). Each tool's
docstring gives the command line.

## Tests

- Host: `TestGfx950Batchnorm{Infer,FwdTrain,Bwd}AotPacks` and
  `TestGfx950BatchnormAotMatchers` compare every native plan with the adapter's
  golden vectors (`Gfx950Batchnorm*TestVectors.hpp`, by digest).
  `TestGfx950BatchnormAotGeometry` covers the header-only plan port.
  `TestGfx950BatchnormAotCensus` and `TestGfx950BatchnormAotModelBinding` check
  the loaded descriptor sets and that no trained ranker is bound. `test_batchnorm_aot_packaging.py`
  and the IngestorGenerator tests cover the adapter and the tools.
- GPU: `IntegrationGpuGfx950Batchnorm{Infer,FwdTrain,Bwd}` run each engine's
  default pick and a plan pinned to every kernel family (and geometry rank)
  against the CPU reference.
- Cross-provider lanes:
  `hipkernel_Gfx950Batchnorm{Infer,FwdTrain,Bwd}Aot_test_categories_integration.yaml`
  pin each engine to its batchnorm bundles. Support claims live in the bundles'
  `support.json`. The engine TOMLs (`config/hipkernel_Gfx950Batchnorm*Aot.toml`)
  carry no skips or tolerance overrides.

## Known limits

- Every launch is a separate kernel; nothing is fused with a neighbouring node
  (no batchnorm + activation matchers).
- Read-once plans need the device's co-resident capacity. When the occupancy
  query fails, the engine refuses those plans and another instance serves the
  problem.
- The default order is a model fitted on one gfx950 corpus. It can pick a slower
  instance than autotuning, mostly on small and mid-size NCHW tensors.
- The hipDNN CPU reference sums in f32. On fp32 tensors with a large mean
  (around `1e4`) and many elements per channel, it is less accurate than the
  kernels, so CPU-reference verification of those cases can fail for any
  provider. The lanes verify against the GPU reference.
