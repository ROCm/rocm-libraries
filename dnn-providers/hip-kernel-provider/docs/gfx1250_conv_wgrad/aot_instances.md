# Shape-generic AOT instances: hipkernel:Gfx1250ConvWgradAot

`hipkernel:Gfx1250ConvWgradAot` packages rocKE's backward-weight (wgrad) convolution
binaries on gfx1250 (wave32) as shape-generic **instances**, in fp16 and bf16, matched to
a graph by capability. It is the gfx1250 engine of the wgrad adapter
(`rocke/library/builders/common/convolution_backward_filter.py`, `TARGETS["gfx1250"]`) and
of the native pack (`packs/ConvWgradAotNative.cpp`, templated over both engines), so the
[gfx950 page](../gfx950_conv_wgrad/aot_instances.md) holds for it except where this page
says otherwise.

## The catalog

The catalog is rocKE's gfx1250 wgrad dispatcher list,
`rocke/library/dispatch/grouped_convolution_instances/gfx1250_wgrad.json`, at the gfx1250
default LLVM flavor. It was selected from gfx1250 timings of every cached wgrad kernel on
a corpus of 1102 fp16 and bf16 wgrad convolution graphs: on every graph its fastest
instance runs at 95% or more of the speed of the fastest kernel measured there (geomean
0.997), and each instance's fp16/bf16 twin is in the set too. The fp16 implicit-GEMM
kernels were re-timed at the fp16 split-K cap below on every graph whose single-stage
degree the cap changes, and the 6 kernels (with their bf16 twins) that restore the 95%
floor there were added to the set. The direct kernels were timed
as the engine runs them: the zero-fill of their fp32 workspace and the fold or cast into
the 16-bit dW are part of each call.

Instances per dtype (the same in fp16 and bf16; helpers not counted):

| Family | Instances |
| --- | ---: |
| `implicit_gemm` (10 of them `async_dma`) | 43 |
| `direct_wgrad` | 21 |
| `direct_wgrad_small_c` | 13 |
| `direct_depthwise_wgrad` | 12 |
| `direct_wgrad_wmma` | 5 |
| `direct_wgrad_grouped_wmma` | 5 |
| `direct_depthwise_wgrad_wmma` | 4 |
| `direct_wgrad_small_k` | 4 |
| `direct_wgrad_dw_cols` | 1 |
| **Total** | **108** |

The enumerate tool adds 9 fold and reduce helpers per dtype, 117 kernels per KDP.

Unlike gfx950, `async_dma` implicit-GEMM instances are packaged: their A/B loaders have
no vector width (the identity's `vector_size_a`/`_b` are null, carried as 0 in the KDP),
and the `async_chunk_a`/`async_chunk_b` fields state the copy's chunk, which the native
plan checks against the group's channel counts.

## What differs from gfx950

- **Implicit GEMM** is the WMMA `WgradConvSpec`. Its default epilogue forms each packed
  16-bit atomic pair itself, so a single-stage split-K instance needs neither the
  cshuffle epilogue nor a stated store width, only an even dW row.
- **Split-K degree.** gfx1250 has no fitted split-K cost model; the degree comes from its
  fitted `WgradSplitPolicy` (`kernels/common/conv_split_k.py`): fill to a target CTA
  count with K slices no shallower than a floor, capped by the packed 16-bit atomic's
  rounding (12 for bf16, `atomic_rounding_degree_cap`; 16 for fp16,
  `WGRAD_GFX1250_FP16_ATOMIC_MAX_SPLIT_K`: of the degrees tried on the wgrad corpus
  (97, 64, 32 and 16), the only one whose results pass hipdnn_bench's per-element
  cross-check on every shape; a two-stage instance
  accumulates in fp32 and is capped at 128). The native port is
  `resolveWgradSplitKPolicy` in `ConvWgradAotGeometry.hpp`, its constants held equal to
  the Python ones by `test_make_conv_wgrad_aot_config_gfx1250.py`.
- **Direct families** write fp32. `direct_wgrad_dw_cols` and `direct_wgrad_grouped_wmma`
  store partial slots that `direct_wgrad_fold` (at the native dtype, and at its own block
  shape for the grouped WMMA family) sums into dW. Every other family adds into a zeroed
  fp32 workspace of `ws_replicas` copies of dW (one for `direct_wgrad_wmma`), laid out as
  rocKE's two-stage scratch, and the reduce helper at that replica count folds it into the
  native-width dW. The rocKE dispatcher instead binds an fp32 dW (as the AOT sweep's run
  path does), by design.
- **Packs.** One KDP per dtype (`--sharding dtype`): the direct families share reduce
  helpers with the two-stage implicit-GEMM instances, and a helper is looked up in its
  caller's own pack.

## Regenerating the bundle

From `projects/hipdnn/tools/IngestorGenerator`, with `ROCKE_LLVM_FLAVOR` set to the list's
flavor if comgr resolves to another:

```bash
python tools/enumerate_conv_wgrad_aot_instances.py --arch gfx1250 --rocke-root "$ROCKE" --output-dir configs
python tools/make_conv_wgrad_aot_config.py --arch gfx1250 --rocke-root "$ROCKE" \
    --instances configs/gfx1250_conv_wgrad_aot_{fp16,bf16}.instances.json \
    --output "$WORK"/wgrad_aot.yaml
python generate.py --config "$WORK"/wgrad_aot.yaml --output-dir "$GEN" --force
# copy the KDPs into descriptors/rocKE/gfx1250_conv_wgrad_aot/artifacts/ (keep the
# bundle's other documents and their ids), then:
python tools/make_conv_wgrad_aot_config.py --arch gfx1250 --stabilize-ids "$DEST"/artifacts/*.kdp.json
(cd "$DEST" && dvc add artifacts)
python tools/make_conv_wgrad_aot_test_vectors.py --arch gfx1250 --rocke-root "$ROCKE" \
    --instances configs/gfx1250_conv_wgrad_aot_{fp16,bf16}.instances.json \
    --output <provider>/src/tests/engines/kernel_ingestor_engine/packs/Gfx1250ConvWgradAotTestVectors.hpp
```

The instance lists are in DVC (`configs/gfx1250_conv_wgrad_aot_*.instances.json.dvc`).
To change the catalog, edit `gfx1250_wgrad.json` with
`rocke/library/benchmarks/common/grouped_conv/instance_list.py` and rerun the flow.

## Tests

- `tests/test_make_conv_wgrad_aot_config_gfx1250.py` and
  `tests/test_make_conv_wgrad_aot_test_vectors.py` (IngestorGenerator, parametrized by
  arch): the lists, the KDP round trip, the golden header, the native pack's hand copies of
  the split-K policy, fold shape and knob fields, and the bound ranker's training catalog
  and model.
- rocKE's `library/tests/test_convolution_backward_filter_aot_packaging_gfx1250.py`: the
  adapter's gfx1250 target (packageable specs, helpers, signatures, the dispatcher and
  the adapter admitting the same instances, the fp32-dW plans).
- `TestGfx1250ConvWgradKernelMatcher` (host): the kernel matcher serves exactly the
  adapter's instances over the catalog, and each direct instance finds the helper its plan
  names.
- `TestGfx1250ConvWgradGeometry` (host): every shipped instance's plan on every golden
  problem against the adapter's, by digest. `TestGfx1250ConvWgradGraphMatcher` (host): the
  graph matcher, declines included.
- `TestGfx1250ConvWgradAotPacks` (census): the packs, kernels, knobs, behavior notes and
  matchers the product ships.
- `IntegrationGpuGfx1250ConvWgrad.cpp`: the implicit-GEMM plan shapes and every shipped
  direct family against the CPU reference, over guarded and poisoned buffers, a graph
  capture replay, and an unpinned plan whose pick the trained ranker decides.
- `TestGfx1250ConvWgradAotModelBinding` (census): the bound ranker loads and scores every
  shipped kernel.

## The ranker

The UED binds a trained `sort_kernel_catalog` ranker under the `default` key, after the
pack's native score (`heuristics/<ued id>/sort_kernel_catalog/default/tflops/`, `model.bin`
in DVC through `heuristics.dvc`). It is a gradient-boosted tree ranker on measured TFLOPS,
trained on gfx1250 measurements of every instance each graph admits (`uhd_gen generate
--collect-only`) over the 1102-shape selection corpus, a `hipdnn_corpus_gen` set of the engine's served
shapes and a set of grouped shapes, with a fixed fifth of the first two and a tenth of the grouped
set held out, and validated on the device before it was bound. Retrain it after any change to the catalog's families or knobs, or to
the split-K policy (the degree changes what a kernel's timing means), as the gfx950 page
describes.

## Current limits

- Packed NHWC operands only. What the gfx950 engine serves beyond that (packed NCHW
  operands, and batches past the i32 kernel ABI through batch slices) is off here
  (`operandPaths` in `ConvWgradAotNative.cpp`): such graphs are declined.
- Graphs with a tensor of 2 GiB or more are declined (i32 byte sizes and offsets).
