# cuDNN frontend compatibility shim

Header-only layer that exposes the NVIDIA cuDNN frontend (FE) v9 graph API and the v0.x builders (the cuDNN v8 API) on top of hipDNN. Source written against cuDNN FE v1.24.0 compiles against it after an include swap and a namespace alias.

- Source compatible, not ABI compatible. Consumers recompile.
- v9 graph API and v0.x builders. The raw cuDNN backend descriptor C API is not provided; `cudnnBackendExecute` is.
- C++ only. For `cudnn.pygraph` code, see the [cuDNN-style Python API](../../../bindings/python/hipdnn-frontend/README.md#cudnn-style-api).

NVIDIA, CUDA, and cuDNN are trademarks of NVIDIA Corporation. hipDNN is not affiliated with or endorsed by NVIDIA.

## Contents

- [Install](#install)
- [Hipify a cuDNN FE program](#hipify-a-cudnn-fe-program)
- [Known divergences](#known-divergences)
- [Unsupported nodes and APIs](#unsupported-nodes-and-apis)
- [Troubleshooting](#troubleshooting)

## Install

Build hipDNN with the shim enabled:

```bash
cmake -DHIPDNN_ENABLE_CUDNN_COMPATIBILITY=ON ...
```

The headers install to `<prefix>/include/hipdnn/frontend/hipdnn_compatibility/cudnn/`. There is no separate library; link `hipdnn_frontend`:

```cmake
find_package(hipdnn_frontend 0.5 CONFIG REQUIRED COMPONENTS cudnn_compatibility)
target_link_libraries(my_app PRIVATE hipdnn_frontend)
```

`COMPONENTS cudnn_compatibility` fails configuration if hipDNN was built without the compatibility layer. The v0.x builders were introduced in `hipdnn_frontend` 0.5; code that uses only the v9 graph API can request an earlier version.

`Graph::sdpa` and `Graph::sdpa_backward` exist only when hipDNN is also built with `-DHIPDNN_ENABLE_SDPA=ON`. The `hipdnn_frontend` target propagates that define.

## Hipify a cuDNN FE program

1. Replace the cuDNN FE include and alias the namespace once per translation unit:

   ```cpp
   // #include <cudnn_frontend.h>
   #include <hipdnn_compatibility/cudnn/cudnn_frontend.h>
   namespace cudnn_frontend = hipdnn_frontend::compatibility::cudnn_frontend;
   ```

   All other cuDNN FE code stays as written: `cudnn_frontend::graph::Graph`, `namespace fe = cudnn_frontend;`, `cudnnHandle_t`, `cudnnCreate`, `cudnnDestroy`, `cudnnSetStream`, `create_cudnn_handle()`.

2. Convert CUDA runtime calls to HIP (`cudaMalloc` → `hipMalloc`, `cudaStream_t` → `hipStream_t`, `<cuda_runtime.h>` → `<hip/hip_runtime.h>`, ...). The shim does not map CUDA runtime symbols. Keep cuDNN identifiers unchanged; the shim expects cuDNN spellings.

   `hipify-perl` also rewrites cuDNN identifiers (`cudnnCreate` → `hipdnnCreate`, `cudnnHandle_t` → `hipdnnHandle_t`, `CUDNN_STATUS_*` → `HIPDNN_STATUS_*`, `<cudnn.h>` → `<hipDNN.h>`) and has no option to skip them. Either convert the CUDA calls by hand, or after running `hipify-perl` revert every `cudnn*` → `hipdnn*` and `CUDNN_*` → `HIPDNN_*` rename and remove any `<hipDNN.h>` include, which hipDNN does not ship. A renamed `hipdnnCreate` bypasses the shim's `cudnnCreate`, so `CUDNN_FRONTEND_LOG_*` variables are not mapped.

3. Link `hipdnn_frontend` (see [Install](#install)).

`cudnnSetStream` takes a `hipStream_t`.

Single-source builds select the header with their own platform macro. Code that must differ can test `HIPDNN_COMPATIBILITY_CUDNN_FRONTEND`, which the shim headers define:

```cpp
#if defined(USE_ROCM)
#include <hipdnn_compatibility/cudnn/cudnn_frontend.h>
namespace cudnn_frontend = hipdnn_frontend::compatibility::cudnn_frontend;
#else
#include <cudnn_frontend.h>
#endif
```

Do not include NVIDIA's `cudnn.h` or `cudnn_frontend.h` in the same translation unit, and drop your own declarations of cuDNN names (for example a cuDNN stub layer) from compatibility layer builds. Through `cudnn.h` the compatibility layer itself declares `cudnnHandle_t`, `cudnnStatus_t`, the `cudnn*` entry points, the cuDNN backend C enums and types (`cudnnDataType_t`, `cudnnBackendDescriptor_t`, `cudnnFraction_t`, ... with their `CUDNN_*` enumerators), the macro `CUDNN_DIM_MAX`, and `cudnnBackendExecute` and `cudnnGetLastErrorString`. This holds for v9-only code too.

As with NVIDIA's header, `cudnn_frontend.h` also declares the v0.x classes in `cudnn_frontend` (`Tensor`, `Operation`, `OperationGraph`, `Engine`, `EngineConfig`, `ExecutionPlan`, `VariantPack`, `ConvDesc`, ... with their `*Builder` and `*_v8` forms), the global constant `MAX_OPGRAPH_OPS`, and the macros `CUDNN_FRONTEND_UNUSED`, `NV_CUDNN_FE_DYNAMIC_CHECK_BACKEND_DESCRIPTOR` and `NV_CUDNN_FE_DYNAMIC_CHECK_CUDNN_BACKEND_VERSION`, in v9-only code too. Drop your own global `MAX_OPGRAPH_OPS` and macros of these names. With `using namespace cudnn_frontend;` in scope, an unqualified global `Engine` or `Tensor` of your own is ambiguous; name it as `::Engine`.

Upstream declares a global `json` alias for `nlohmann::json`; the compatibility layer declares it as `cudnn_frontend::json`. Code that names a bare `json` adds `using json = nlohmann::json;`, which compiles against both NVIDIA's header and the compatibility layer. `cudnn_frontend::json` exists only in the compatibility layer, so an alias to it belongs inside the `USE_ROCM` branch. With `using namespace cudnn_frontend;` in scope, a global `json` alias of another type (for example `nlohmann::ordered_json`) is ambiguous; name it as `::json`.

[`samples/cudnn_shim/HipifyConvFprop.cpp`](../samples/cudnn_shim/HipifyConvFprop.cpp) is a complete hipified convolution program. Each line changed from the cuDNN original is marked `// cuDNN: <original line>`. The other v9 samples in [`samples/cudnn_shim/`](../samples/cudnn_shim/) build and validate one node each on the host. The `*V8.cpp` samples use the v0.x builders and run on a GPU: most build one operation, and `ConvBiasReluV8.cpp` and `MatmulBiasActV8.cpp` a three-node fusion. See the [samples README](../samples/README.md#cudnn-compatibility-shim-samples).

## Known divergences

Details: [KNOWN_DIVERGENCES.md](./KNOWN_DIVERGENCES.md).

| Area | Shim behavior |
|---|---|
| Heuristic modes | Every `HeurMode_t` is accepted. In the v9 graph API, `A` and `B` select hipDNN's prediction policies (backend modes `HIPDNN_HEUR_MODE_A` and `_B`), `FALLBACK` is hipDNN's model-free static order, and `OPENSOURCE` logs a warning once per process and runs the same fallback engine selection. The default mode list is `{A}`, a hipDNN convenience: upstream has no default. The v0.x builders rank by the same policies for `A`, `B` and `INSTANT` (as `A`), but return the engines fallback selection finds, each with its default configuration. |
| Numerical-note filters | Mostly ignored with a warning. `select_numeric_notes(NONDETERMINISTIC)` and `deselect_numeric_notes(NONDETERMINISTIC)` filter engines by their reported numerical notes; deselect keeps only engines that claim determinism. `deselect_numeric_notes` with `DOWN_CONVERT_INPUTS` or `REDUCED_PRECISION_REDUCTION`, and `select_numeric_notes(STRICT_NAN_PROP)`, record `GRAPH_NOT_SUPPORTED`. |
| Behavior-note filters | hipDNN notes filter engines. cuDNN-only notes: `deselect` is ignored with a warning, `select` records `GRAPH_NOT_SUPPORTED`. |
| Engine filters | Applied after plan creation. `build_plans(HEURISTICS_CHOICE)` builds the first plan the filters leave; if the shim's filters bar every plan, plan creation, `check_support()`, and plan builds return `GRAPH_NOT_SUPPORTED`. A repeat `build_plans` after a successful build returns OK even when every plan is now barred. When only the workspace limit leaves no plan, `check_support()` and plan builds return `GRAPH_EXECUTION_PLAN_CREATION_FAILED`. |
| Plan build fallback | `build_plans(HEURISTICS_CHOICE)` falls back on any plan-build failure and on a plan a filter removes: it logs a WARN for each failed plan and tries the other ranked plans, scanning the ranked list from the top. The workspace limit is judged on each plan's engine-config workspace before it is finalized; a plan that finalizes over the limit despite its config is rejected with a WARN and the walk moves on. If no plan builds, it returns `GRAPH_EXECUTION_PLAN_CREATION_FAILED` listing each skipped or failed engine and its reason. The shim's filters reach the native `Graph` as `deselect_engines`, and `build_plans` calls the native `build_plans`, which walks past the plans they remove. |
| Engine indices | Dense graph-local indices mapped to hipDNN engines, in hipDNN's ranking order. |
| Knobs | Only integer hipDNN knobs that map to a `KnobType_t` are reported. A knob choice the target engine cannot take returns `INVALID_VALUE`. |
| `deselect_shared_mem_greater_than` | Non-zero limit records `GRAPH_NOT_SUPPORTED`. |
| `set_sm_count`, `set_sm_version`, `set_device_properties` | Record `INVALID_VALUE`, reported by the next `validate()` or build call. |
| `set_dynamic_shape_enabled`, `set_kernel_cache` | Logged and ignored. |
| `build_operation_graph()` without a handle | Fails for a non-empty graph. |
| `populate_cuda_graph`, `update_cuda_graph` | Return `GRAPH_NOT_SUPPORTED`. |
| `execute(handle, void**, int, void*)` | Returns `INVALID_VALUE`. Use the UID-map overload. |
| `warmup` | Takes the execute arguments and runs plan 0 once. cuDNN FE takes only the handle. |
| Runtime shape overrides | Workspace queries with non-empty overrides return `GRAPH_NOT_SUPPORTED`. `execute` with overrides requires an SDPA-enabled build. |
| `is_supported_ext` | hipDNN extension with no cuDNN FE counterpart. |
| Logging | `cudnnCreate` maps `CUDNN_FRONTEND_LOG_INFO` / `CUDNN_FRONTEND_LOG_FILE` to `HIPDNN_LOG_LEVEL` / `HIPDNN_LOG_FILE`. Any cuDNN FE logging variable overrides `HIPDNN_LOG_*`. |
| Versions | `CUDNN_FRONTEND_VERSION` is 12400 (v1.24.0). `CUDNN_VERSION` / `cudnnGetVersion()` report 92200. `cudnnGetCudartVersion()` reports 12000. |
| v0.x builders | See [cuDNN v8 API](./KNOWN_DIVERGENCES.md#cudnn-v8-api). |

## Unsupported nodes and APIs

These `Graph` node methods compile but record `GRAPH_NOT_SUPPORTED`, reported by the next `validate()` or `build_operation_graph()`. To request one, open an issue at https://github.com/ROCm/rocm-libraries/issues.

`adalayernorm`, `adalayernorm_backward`, `bn_finalize`, `concatenate`, `dbn_weight`, `diagonal_band_mask`, `genstats`, `instancenorm`, `instancenorm_backward`, `reshape`, `rng`, `rope`, `rope_backward`, `sdpa_fp8` (FP8 and MXFP8), `sdpa_fp8_backward` (FP8 and MXFP8), `slice`, `transpose`.

Their `*_attributes` classes exist so the code compiles. `Matmul_fp8_attributes`, `Softmax_attributes`, and `PagedCacheLoad_attributes` are declared for the same reason.

Supported nodes forward to hipDNN: `batchnorm`, `batchnorm_backward`, `batchnorm_inference`, `block_scale_dequantize`, `block_scale_quantize`, `conv_dgrad`, `conv_fprop`, `conv_wgrad`, `layernorm`, `layernorm_backward`, `matmul`, `moe_grouped_matmul`, `moe_grouped_matmul_bwd`, `pointwise`, `reduction`, `resample`, `rmsnorm`, `rmsnorm_backward`, `sdpa`, `sdpa_backward`. Whether a configuration runs depends on the loaded providers; see [Operation Support](./OperationSupport.md).

Not provided (compile error):

- cuDNN backend descriptor C API: `cudnnBackendCreateDescriptor`, `cudnnBackendSetAttribute`, `cudnnBackendGetAttribute`, `cudnnBackendFinalize`, `cudnnBackendDestroyDescriptor`, `CUDNN_ATTR_*`, `CUDNN_TYPE_*`.
- cuDNN C API beyond handle, stream, error-string and version functions, `cudnnBackendExecute` and `cudnnGetLastErrorString`.
- `Graph::scaled_dot_product_flash_attention` and `_backward` (deprecated upstream; use `sdpa` / `sdpa_backward`).
- `Graph::key`, `get_variant_pack_uids_sorted`, `prepare_variant_pack_template`, `apply_oss_slot_indices_to_plans`.
- `Graph::set_override_shape_enabled`, unless hipDNN is built with `HIPDNN_ENABLE_SDPA`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `cudnn_frontend` is not declared | Missing namespace alias. Add it after the include. |
| Redefinition of `cudnnHandle_t`, `cudnnCreate` or a `CUDNN_*` enumerator | NVIDIA cuDNN headers, or your own cuDNN declarations, are also included. Remove them from compatibility layer builds. |
| `json` is not declared | The compatibility layer declares upstream's global `json` alias as `cudnn_frontend::json`. Add `using json = nlohmann::json;`, which works with both NVIDIA's header and the compatibility layer. |
| `cudnnBackendCreateDescriptor`, `cudnnBackendSetAttribute` or `CUDNN_ATTR_*` does not compile | The raw backend descriptor API is not provided. Build descriptors with the v0.x builders or the v9 graph API. |
| `validate()` returns `cuDNN-shim node '<name>' has no hipDNN equivalent yet` | The graph uses an [unsupported node](#unsupported-nodes-and-apis). To request one, open an issue at https://github.com/ROCm/rocm-libraries/issues. |
| `validate()` returns `Duplicate tensor UID in graph` | Two tensors share a UID. Give each tensor a unique UID. |
| `Deviceless build is unsupported for non-empty graphs` | Call `build_operation_graph(handle)`. |
| `check_support` or `build_plans` returns `GRAPH_NOT_SUPPORTED` | No loaded hipDNN engine supports the graph. Check [Operation Support](./OperationSupport.md) and `HIPDNN_PLUGIN_DIR` ([Environment](./Environment.md)). |
| `validate()` fails with `... is unsupported by this shim` or a note-filter message | A setter or plan filter recorded the error earlier. See [Known divergences](#known-divergences). |
| Plan choice or performance differs from cuDNN | Expected: hipDNN engines and ranking differ. Set `HIPDNN_LOG_LEVEL=info` to see engine selection. |
| No log output | Set either `HIPDNN_LOG_LEVEL=info` with no `CUDNN_FRONTEND_LOG_*` or `NV_CUDNN_FRONTEND_DISABLE_LOGGING` variable in the environment, or `CUDNN_FRONTEND_LOG_INFO=1` and `CUDNN_FRONTEND_LOG_FILE=<path\|stdout\|stderr>` before the first `cudnnCreate`. Any cuDNN FE logging variable overrides `HIPDNN_LOG_*` at every `cudnnCreate`; `CUDNN_FRONTEND_LOG_INFO=0`, or a level without `CUDNN_FRONTEND_LOG_FILE`, turns logging off. See [Logging](./KNOWN_DIVERGENCES.md#logging). |
| `hipDNN.h` not found, or `CUDNN_FRONTEND_LOG_*` ignored after hipify | `hipify-perl` renamed cuDNN identifiers. Revert them; see [step 2](#hipify-a-cudnn-fe-program). |
