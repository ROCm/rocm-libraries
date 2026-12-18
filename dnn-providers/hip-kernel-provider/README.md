# HIP Kernel Provider Plugin

A hipDNN plugin that provides GPU kernel implementations using HIP and HIPRTC for runtime kernel compilation.

:construction: **This project is under active development** :construction:

## Overview

The HIP Kernel Provider is a hipDNN plugin that implements operations using custom HIP kernels compiled at runtime via HIPRTC.

## Architecture

The plugin follows the standard hipDNN plugin architecture:

```
HipKernelEngine
+-- PlanBuilder (IPlanBuilder)
|   +-- ApplicabilityChecks
|   +-- Plan (IPlan)
|       +-- execute() - Compile and launch kernel on GPU
+-- [Additional plan builders...]
```

### Key Components

- **Engines** (`src/engines/`): High-level operation orchestration
    - **HIP MLops operations**: served by the kernel ingestor, one engine per operation: `hipkernel:ResampleFwd`, `hipkernel:ResampleBwd`, `hipkernel:LayernormFwd`, `hipkernel:LayernormBwd`, `hipkernel:RmsNormFwd`, `hipkernel:RmsNormBwd`, `hipkernel:BatchnormInference`, `hipkernel:BatchnormTraining` and `hipkernel:BatchnormBackward` (descriptors under `src/engines/kernel_ingestor_engine/descriptors/HipMlops/`, pack and shared applicability checks, compile options and launches under `src/engines/kernel_ingestor_engine/packs/hip_mlops/`). Each has its own external integration lane (`hip-kernel-provider-mlops-<operation>-external-integration-check`) and `config/hipkernel_<engine>.toml`. They are built whenever `HIPDNN_ENABLE_KERNEL_INGESTOR` is on (the default); with it off the provider serves none of these operations
        - The hand-written HIP MLops engine (`HIP_MLOPS_ENGINE`) that served them was removed. Its name and id stay registered in `EngineNames.hpp`, but no engine is offered under them: pin the `hipkernel:<Op>` engine instead
    - **ASM SDPA engine** (`src/engines/asm_sdpa_engine/`): Assembly kernels to do scaled dot-product attention (SDPA). Enabled via `ENABLE_ASM_SDPA_ENGINE` (on by default). Data-type contract: [asm_kernels/README.md](src/engines/asm_sdpa_engine/asm/asm_kernels/README.md#data-type-contract)
    - **HIP Flash2 engine** (`src/engines/hip_flash2_engine/`): Flash-Attention 2 V7 SDPA kernel using precompiled `.co` files for gfx942/gfx950 (FP16). Enabled via `ENABLE_HIP_FLASH2_ENGINE` (off by default)
    - **Packaged gfx950 and gfx942 convolution** (`hipkernel:Gfx950ConvFwdAot`, `hipkernel:Gfx942ConvFwdAot`): rocKE forward convolution with FP16/BF16 channels-last storage. See the [integration guide](docs/gfx950_conv_fwd/README.md) for the gfx950 catalog scope, packaging, and tests; the gfx942 engine shares its native pack and packages rocKE's registered gfx942 forward instances.
    - **Packaged gfx1250 convolution** (`hipkernel:Gfx1250ConvFwdAot`): the gfx1250 sibling, rocKE's gfx1250 forward dispatcher list (WMMA direct, depthwise and implicit-GEMM kernels). See the [integration guide](docs/gfx1250_conv_fwd/README.md).
- **HIP Infrastructure** (`src/hip/`): HIPRTC wrapper classes for compilation and execution
- **Kernels** (`kernels/`): Device-side kernel source code embedded at build time
- **Plugin SDK Integration**: Implements `IPlan`, `IPlanBuilder`, `IEngine` interfaces

### Pointwise support by engine

| Engine | Graphs | Availability |
| --- | --- | --- |
| `hipkernel:StandalonePointwise` (`4178892485795623278`, `0x39fe68933a65b16e`) | Exactly one pointwise node: 25 unary, binary and select modes, including parameterized/leaky ReLU and scalar operands. Not normalization fusion. | `HIPDNN_ENABLE_KERNEL_INGESTOR=ON` (on by default), with the production standalone pack shipped for the target architecture. |

The [standalone pack contract](src/engines/kernel_ingestor_engine/descriptors/hip/standalone_pointwise/README.md)
lists exact modes, parameter defaults and accepted dtype signatures. It supports
rank 1-5, right-aligned input broadcasting and positive padded/permuted strides,
with FLOAT computation and supported FLOAT/HALF/BFLOAT16 storage combinations.
Comparison outputs and select masks use BOOLEAN; GEN_INDEX can output INT32.
Operands can be device buffers, baked scalars or runtime pass-by-value host
scalars. Runtime pass-by-value plans cannot be saved.

Support claims use the standalone engine's ID, `hipkernel:StandalonePointwise`.
On `gfx90a/linux`, the existing `Pointwise/{Default,Activation,Binary}` bundles
and 72 `StandalonePointwise` cases (27 `quick`, 45 `standard`) are CPU-reference
verified and claimed.
Other architectures/platforms require their own verification before adding
claims. See [running integration tests](../integration-tests/docs/running-tests.md)
and [rendering the current support matrix](../integration-tests/docs/support-matrix.md);
the committed overview is refreshed separately after claim changes merge.

Standalone pointwise support does not extend to normalization fusion. The
bundle set does not establish completion of the separate ALMIOPEN-2900
per-operation test plan.

### Native kernel-ingestor bindings

With `HIPDNN_ENABLE_KERNEL_INGESTOR=ON`, the pointwise and convolution reference
engines publish bindings through the plugin SDK's
[`BindingPublication.hpp`](../../projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/ingestor/BindingPublication.hpp),
which documents every published field. Pointwise tensor roots are `input_a`,
`input_b`, and `output`; convolution roots are `x`, `w`, and `y`. Node roots are
separate from tensor roots: `pointwise` exposes `operation`, `compute_data_type`,
and scalar pointwise attributes present on the node (including `axis_tensor_uid`,
an axis index); `conv` exposes `conv_mode` and `compute_data_type`. Compute types
come from the node, not graph defaults. Vector attributes and tensor-edge UIDs are
omitted. Both reference engines reject pass-by-value (stored or runtime) and
virtual operands, so their bindings never contain `.value_f32`.

Reference-engine limits:

- **Pointwise:** binary operations on single-element, rank-four or rank-five
    tensors, with channel-first or channel-last stride order. Graph matching requires
    uniform dtype; kernel criteria select the matching dtype.
- **Convolution:** rank-four FLOAT/HALF tensors, unit stride and dilation, no
    padding, cross-correlation, and exact row-major strides, including singletons.

Packedness does not relax these limits. Launch dimensions and grid sizes must
fit their kernel and HIP argument types.

Each engine's UED fills `graph_match` with one of two arms. The shipped UEDs use
`native`, which names the registered C++ match above. A UED may instead carry a
declarative `graph_match.nodes` pattern
([RFC 0020 §4.3](../../projects/hipdnn/docs/rfcs/0020_UniversalEngineDescriptor.md#43-the-nodes-pattern-normative))
and keep the native criteria and dispatch. The pattern checks topology only, so
these limits are enforced again by the criteria both arms run: the pointwise
operation criteria re-check the bound operands and their roles, and the
convolution kernel criterion re-checks the bound operands and reads stride,
dilation, and padding from the node. Use the node ids `pointwise` and `conv` and
the tensor roots above, or the criteria decline the graph.

Bindings own their data and are created once per engine reached during a catalog
build. Cached catalogs reuse them for criteria, ranking, workspace queries, and
plan construction. Operation and dtype criteria read published values; dispatch
uses bound UIDs and dimensions, accessing raw tensors only for compile options.
Prepared dispatch owns its launch state and can run after the graph and bindings
are destroyed. Eviction or an uncacheable graph requires a new catalog build.

### HIP MLops normalization fusion

The HIP MLops batch normalization and RMS normalization engines support
ReLU, clipped ReLU, and clamp (including lower-clip-only ReLU, mapped to
`CLAMP(lower_clip, std::numeric_limits<float>::max())`) with
`RELU_FWD` for forward plans or `RELU_BWD` for backward plans. Batch normalization
forward plans, including training, also accept a fused `IDENTITY` node.
RMS normalization accepts unary `IDENTITY` in either direction; backward
passthrough does not require ReLU's second input. Existing tensor/layout and
graph connectivity requirements still apply.

Leaky ReLU is **unsupported** in these normalization fusions. For batch
normalization, a `relu_lower_clip_slope` of `0.0` or `-0.0` has the same effect
as an unset slope, including when clip bounds are set. RMS normalization
requires the slope to be unset.

Batch normalization training and backward statistics recomputation use
Welford reductions for variance to avoid cancellation when inputs have a large
mean and a small spread.

Layer normalization supports only a single normalization node, not fused
pointwise graphs (including `IDENTITY`, ReLU, and leaky ReLU). These restrictions
describe the HIP MLops engines, not the kernel ingestor's other descriptor engines.

### HIP MLops PReLU

`hipkernel:PRelu` accepts standalone composed PReLU graphs as a whole, with
`HIPDNN_ENABLE_KERNEL_INGESTOR=ON`. It does not require graph splitting or add
a new public pointwise mode. The supported patterns are:

```text
positive = CMP_GT(x, zero)
y        = BINARY_SELECT(x, MUL(x, alpha), positive)
dx       = BINARY_SELECT(dy, MUL(dy, alpha), positive)
dalpha   = reduce_ADD(BINARY_SELECT(zero, MUL(dy, x), positive))
```

Submit the forward pattern (`positive`, multiply, `y`), the backward pattern
(`positive`, two multiplies, `dx`, alpha terms, reduction), or both with a shared
comparison. `BINARY_SELECT(a, b, condition)` chooses `a` when true. Multiply
operands may be swapped. Intermediate tensors must be virtual; `y`, `dx` and
`dalpha` must be nonvirtual. Backward includes both `dx` and `dalpha`.

- Compute is FLOAT; all floating tensors use matching FLOAT, HALF, or BFLOAT16
  storage. The comparison output is BOOLEAN. Multiplications retain the rounding
  of their intermediate storage type; alpha gradients accumulate in FLOAT.
- Logical dimensions have rank 1-5, with channels on axis 1 for rank 2-5.
  Alpha is either scalar (all singleton dimensions) or `[1,C,1,...]` with the
  input's rank; `dalpha` has alpha's shape. Rank 1 supports shared alpha.
- Positive, nonoverlapping strides support channels-first, channels-last,
  permuted and padded tensors. Floating pointwise intermediates and results
  have `x`'s dimensions. Empty, ragged, stride-zero, overflowing and
  override-shape tensors, aliased operand UIDs, extra graph nodes and observable
  intermediates decline.
- `zero` is a scalar device tensor of the same storage type, or a baked FLOAT
  zero. Supply zero for PReLU semantics: at `x == 0`, `dx = dy * alpha`.
  Alpha is always a device tensor, so updating it does not rebuild the plan.
- Execution uses one fused pointwise launch and, for backward, a deterministic
  alpha-reduction launch on the handle's stream, with no workspace or atomics.
  Sources are compiled at plan creation; plan serialization is unsupported.

Convolution followed by PReLU is not supported by this engine. Other algebraic
decompositions (such as MIN/MAX/ADD) and normalization+PReLU are outside its
pattern contract. This implements the standalone portion of
[issue #16698](https://github.com/ROCm/rocm-libraries/issues/16698).

Run the graph-contract and GPU correctness tests with:

```sh
build/bin/hip_kernel_provider_tests --gtest_filter='TestHipMlopsPrelu*'
```

The shared and per-channel FP32 forward/backward bundles also run through the
engine-pinned integration lane, including graph-capture replay and first execute:

```sh
ctest --test-dir build/dnn-providers/hip-kernel-provider \
  -R '^hip-kernel-provider-mlops-prelu-.*standard_suite$' -V
```

The two-case PReLU integration lane runs unsharded on each CI worker to avoid
empty shards. The provider test binary and shared graph-capture lanes retain
their normal sharding.

## Building

This plugin is built as a standalone project outside of the main hipDNN build. It depends on the hipDNN SDK packages (`hipdnn_data_sdk` and `hipdnn_plugin_sdk`), which must be available on the system before building.

The SDK packages can come from either:

- **Building hipDNN from source** (in the `projects/hipdnn` directory of this repository): build hipDNN and run `ninja install` to install the SDK packages. Note that the `CMAKE_INSTALL_PREFIX` may need to be set when configuring the hipDNN CMake project if ROCm was not installed to the default `/opt/rocm` on your system.
- **A ROCm or TheRock installation** that includes hipDNN: the SDK packages are installed as part of the install.

Either approach works as long as the installed SDK version is compatible with the plugin version being built.

The [hipDNN developer image](../../projects/hipdnn/dockerfiles/README.md) supplies the third-party libraries. The steps below need no dependency download, install, or fetch flag in that image; ROCm and the compatible hipDNN SDKs must still be available.

> **Avoiding header conflicts:** If you have hipDNN installed system-wide (e.g., from ROCm or TheRock) and also build hipDNN from source in the repository, the two sets of headers may conflict. To avoid this, use `CMAKE_PREFIX_PATH` to point at exactly the installation you intend to use:
>
> ```bash
> cmake -GNinja -DCMAKE_PREFIX_PATH=<path-to-hipdnn-install> -DCMAKE_CXX_COMPILER=<path-to-amdclang>/clang++ ..
> ```

### Steps

1. Navigate to the `dnn-providers/hip-kernel-provider` directory.
2. Make a build directory using `mkdir build && cd build`.
3. Configure the build using `cmake -GNinja -DCMAKE_CXX_COMPILER=<path to amdclang>/clang++ ..`.
    - The kernel ingestor is built by default and packs kernels for the architectures in `GPU_TARGETS`. On a machine without an AMD GPU for `find_package(hip)` to detect, add `-DGPU_TARGETS=<gfx arch>` (example: `-DGPU_TARGETS=gfx942`). See [Build Requirements](#build-requirements) for what else it needs, or add `-DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF` to build without it
    - If you would like to enable/disable a specific engine, add the argument `-DENABLE_<engine>=0` (example: `-DENABLE_ASM_SDPA_ENGINE=0`)
4. Finally, run `ninja` to build the plugin.

Outside the image, this provider resolves third-party libraries like every other hipDNN component; see [Third-Party Libraries](../../projects/hipdnn/docs/Building.md#third-party-libraries) for the installed-package and fetch options. Configure from this provider's build directory:

```bash
cmake -GNinja -DCMAKE_CXX_COMPILER=/path/to/amdclang/clang++ \
    -DCMAKE_PREFIX_PATH="/path/to/hipdnn-install;/path/to/rocm;/path/to/dependencies" ..
```

Beyond the shared third-party set, the prefixes must provide HIP/HIPRTC, `hipdnn_data_sdk`, `hipdnn_flatbuffers_sdk`, `hipdnn_plugin_sdk`, and their transitive dependencies. The fetch opt-in supplies none of those.

### Build Requirements

- hipDNN SDK packages installed (`hipdnn_data_sdk`, `hipdnn_flatbuffers_sdk`, `hipdnn_plugin_sdk`)
- ROCm with HIP and HIPRTC
- CMake 3.25+
- Ninja build system
- C++17 compatible compiler (amdclang++ recommended)
- GoogleTest including GoogleMock for tests (see [Third-Party Libraries](../../projects/hipdnn/docs/Building.md#third-party-libraries))

The kernel ingestor and its descriptor packaging (`HIPDNN_ENABLE_KERNEL_INGESTOR`, on by default) additionally require a hipDNN SDK built with `HIPDNN_ENABLE_KERNEL_INGESTOR=ON` (also its default) that provides the ingestor headers (`hipdnn_plugin_sdk/ingestor/BindingPublication.hpp` and the UED pattern matcher), at least one concrete gfx architecture in `GPU_TARGETS` (`find_package(hip)` sets it only when it detects a GPU), the `rocm-kpack` CMake package, a supplied `Python3_EXECUTABLE` with `msgpack` and `zstandard`, and a kpack source tree (`HIPKERNELPROVIDER_KPACK_PYTHON_DIR`, or `HIPKERNELPROVIDER_KPACK_ALLOW_FETCH=ON`). Configure fails naming whichever is missing; `-DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF` builds without all of them, but then the provider serves none of the HIP MLops operations. With `HIPKERNELPROVIDER_ENABLE_ROCKE=ON` it also requires pip in that interpreter and local rocKE wheels. The `hkp_rocke_wheel_python_interp` target installs those wheels only into build-owned storage with no index access or dependency resolution, then uses the supplied interpreter with a subprocess-scoped private import path. It does not install rocKE into the parent Python environment. With `HIPKERNELPROVIDER_ENABLE_ROCKE=OFF` no wheel is needed: the hip producer packs alone, the `rocKE/` family folder is excluded from every root and any other `rocke` UKD is pruned like an arch-pruned one. See [Kernel packing](../../projects/hipdnn/docs/Building.md#kernel-packing-rocm_kpack) for wheel supply modes and prerequisites.

Packaging probes pack descriptors with the real packer for one explicit architecture, independent of the build's `GPU_TARGETS`, and assert the output. Every architecture named by an explicit `arch` on a production KDP or UKD gets an automatic probe in each build that does not target it; wildcard descriptors (no `arch`) are excluded, since every build's own pack covers them. An automatic probe packs, per compile group, one UKD, or for rocKE enough UKDs that each value of each varying `spec` field is packed once (value combinations are not guaranteed). An integration that needs specific UKDs packed adds a named probe, `hkp_add_packaging_probe(ARCH <gfx> NAME <integration> UKDS <ukd-name>...)`, in `descriptor-packaging/probes/probes.cmake`. Probes are superbuild-only: the `HIPKERNELPROVIDER_ENABLE_PACKAGING_PROBES` option is `OFF` by default. They do not cover device behavior, install staging, or standalone-UKD references (probe derive fails configure on those). See the [descriptor-packaging README](descriptor-packaging/README.md#packaging-probes).

### rocKE and FlyDSL descriptors (DVC)

With `HIPKERNELPROVIDER_ENABLE_ROCKE=ON`, the shipped rocKE descriptor bundles keep their large files (the KDPs, kernel objects, and heuristic model files) in DVC, not git. Each trained model is its own output: `heuristics/<ued-id>/<role>/<arch>/<metric>/model.bin` with a `model.bin.dvc` pointer beside its `heuristic.uhd.json`. FlyDSL's prebuilt kernels (one folder per op and target, under `descriptors/FlyDSL/`) do the same when `HIPKERNELPROVIDER_ENABLE_FLYDSL` is ON with the kernel ingestor, and are checked the same way. Run `dvc pull -r ingestor <pointer>.dvc`, or let TheRock's `fetch_sources` do it, to get them. Without the pull, configure warns and the shipped bundle is not packed; builds and tests still run. A model that was not pulled is left out of an otherwise complete bundle: the pack warns, does not ship that model's UHD, and the engine runs with that role off. Release builds should set `-DHIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON` to make a missing file, a missing model included, an error. To skip the shipped bundles, set `-DHIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT` to another tree, such as `descriptor-packaging/examples/descriptors`. See [Large rocKE files live in DVC](src/engines/kernel_ingestor_engine/descriptors/README.md#large-rocke-files-live-in-dvc).

### Pure-HIP gfx1250 SDPA algorithms (`.kpack`)

When `HIPDNN_ENABLE_KERNEL_INGESTOR=ON` and `gfx1250` is in `GPU_TARGETS`, the
provider packages six pure-HIP SDPA helper kernels (`HipGfx1250Sdpa`) via
`HkpPackaging.cmake` (`kernel_source.kind: "hip"`) into the per-arch `.kpack`
archive and registers two native gfx1250 SDPA engines. These engines have no
`rocBLAS`, `hipBLASLt`, or embedded `.hip_fatbin` dependency and do not require
DVC artifacts.
- `hipkernel:gfx1250_sdpa_split_kv` serves dense BF16/FP16 D64/D128/D256
  short queries with optional Stats and diagonal windows. Its paged path is
  limited to equal Q/K/V widths of 64, 128, or 256 and at most 64 queries.
  It requires both device length tensors and both INT32 K/V page tables;
  it is not general paged prefill.
  The planner bounds the splits by the mask-visible key span and workspace
  cap. If only one split is useful or fits, it runs without scratch.
  Split outputs are normalized in FP32 before the merge, which combines
  them using their local softmax masses rather than summing numerators.
  The qualified B1/Hq32/Hkv8/Q1/KV2048/D128 BSHD decode schedule can use
  2, 4, or 8 splits when the cap excludes the preferred 16. Dense unmasked
  BF16 BSHD B1/Hq32/Hkv8/Q32/KV8192/D128 uses four splits at 2,129,920
  bytes, two at 1,064,960 bytes, and a single pass below that.
  It also serves the qualified D128 FP32 top-left causal prefill geometry
  (B1, Hq8/Hkv2, Q384/KV768, BSHD with Stats) with a full-precision
  prefix split and merge that stages the first partial in O. If the split
  workspace does not fit, a single online FP32 kernel uses zero scratch.
  On that geometry the two paths use 4,014,080 bytes and zero bytes,
  respectively, with split-prefix preferred when it fits.
- `hipkernel:gfx1250_sdpa_grouped_bwd` serves FP32 SDPA backward via pure-HIP
  wave32 kernels packaged in `.kpack` (no `rocBLAS` dependency). The general
  path caches one Delta per query row when workspace permits and can recompute
  that value with zero scratch. It supports padded and ragged sequences,
  independent K/V head groups and widths, diagonal windows, ALiBi, broadcast
  dBias, and both dropout forms. Scalar dBias can reuse one sum per dQ row when
  a second row-sized workspace buffer fits; other broadcasts and tighter caps
  use the existing reduction. Before a plan is built, the configured cap bounds
  its workspace and the built plan reports exact caller workspace.
  A zero-workspace BF16 path serves packed single-query top-left causal
  backward with D576 Q/K, D512 V/O, and one shared K/V head across 2–128
  query heads. It uses the saved O and FP32 LSE, reads only key/value token
  zero in each batch, and writes exact zeros to all invisible dK/dV tokens.
  It requires a static dense graph without bias, ALiBi, padding, ragged
  offsets, dropout, a finite left window, or a scale tensor.
  The same engine prefers a single-launch, zero-workspace route for padded
  BF16 D128 MHA with packed BSHD operands, B4/H9, Sq1/Sk147, and a top-left
  causal mask. It reads both device lengths, saved O, and FP32 LSE, and
  overwrites all inactive gradients with exact zeros. Other padded shapes
  keep their existing engine order.
  Plain BF16 D64 MHA at B1/H4,8,16,32 and Sq=Skv=16 uses a preferred
  single-launch, zero-workspace wave32 WMMA route: separate CTAs own dQ
  and dK/dV. All data operands must be packed BSHD and FP32 LSE must be
  contiguous BHSD. Mixed layouts, masks, dropout, and scale tensors decline
  this short route without changing the existing fallbacks.
  The same layout also supports a KV-owned route for plain B1 BF16 D64 MHA
  at `(Sq=Skv, H) = (32,16), (64,16), (128,16), (256,8)`. It writes FP32
  Delta and disjoint dQ partials to caller workspace, then sums the partials
  in key-tile order. The plan declines when the cap is below its exact
  requirement; the FlyDSL split path remains eligible.

Both honor `global.workspace_size_limit` with an internal 16 MiB ceiling.
Default gfx1250 engine ordering (`ENGINE_ORDER_RULES` in `IngestorPacks.hpp`):
- Forward: `hipkernel:flydsl_sdpa_rdna_decode` and
  `hipkernel:flydsl_sdpa_gfx1250_prefill` rank ahead of
  `hipkernel:flydsl_sdpa_gfx1250`, and all three FlyDSL forward engines rank
  ahead of `hipkernel:gfx1250_sdpa_split_kv`.
- Backward: `hipkernel:flydsl_sdpa_bwd_decode`,
  `hipkernel:flydsl_sdpa_bwd_direct`, and
  `hipkernel:flydsl_sdpa_bwd_selective` (with `direct` ahead of `selective`)
  rank ahead of `hipkernel:flydsl_sdpa_bwd_split`, and all four FlyDSL
  backward engines rank ahead of `hipkernel:gfx1250_sdpa_grouped_bwd`.
Explicit engine selection and workspace caps remain available for
qualification. When the concrete FlyDSL decode pack is installed, dense
unmasked BF16/FP16 decode with equal D64, D128, or D256 heads can use
`hipkernel:flydsl_sdpa_rdna_decode`, while `hipkernel:gfx1250_sdpa_split_kv`
remains available for its wider feature set and explicit selection.

Within the FlyDSL prefill engine, the single-KV-tile objects serve dense
top-left causal attention with no finite left window: BF16/FP16 D128 and
FP16 D64 MHA with Q up to 128, and BF16 D256 GQA8 with Q equal to 1.
They skip the streaming pipeline when only one KV tile can be visible,
regardless of the physical KV length. Other inputs retain the streaming objects.

The general FlyDSL engine uses FP32 WMMA for both attention products on
dense, unmasked FP32 forward graphs with exact equal Q/K and V widths of
16, 32, 64, or 128. It also uses FP32 WMMA without head padding on
short, unmasked packed BHSD or BSHD GQA with matched widths near 203.
Masked and other unsupported cases retain the existing FP32 kernels.

See [gfx1250 forward/backward pairs](flydsl/COVERAGE.md#104-forwardbackward-pairs-on-gfx1250)
for the training coverage and the combinations that remain forward-only.

### Testing

After building, run the test suites:

```bash
# Unit tests (CPU + basic GPU tests)
./bin/hip_kernel_plugin_tests

# Integration tests (full GPU pipeline tests)
./bin/hip_kernel_plugin_integration_tests
```

## Normalization Reductions

On gfx1250, layernorm backward reuses batchnorm's existing `warpSize`-aware
two-sum reduction: wave partials are combined through LDS rather than a full-block
tree at every level. Other targets retain their existing reduction association.
The change does not depend on enabling convolution. Forward Welford statistics,
saved/recomputed-statistics handling and affine-gradient paths are unchanged;
batchnorm and RMSNorm algorithms are unchanged.

## Kernel Embedding System

Kernel source files (`.cpp`, `.hpp`, `.h`) under `engines/` are embedded as C++ string literals at CMake configure time. *Use the CMake function `add_kernels_for_embedding` in any engine you define that implements HIP kernels.* This allows runtime compilation via HIPRTC while keeping kernel sources as regular C++ files (with syntax highlighting, IDE support, etc.).

The embedding is handled by the `embed_kernel_sources()` CMake function in `src/cmake/KernelEmbedding.cmake`.

## Environment Variables

| Variable | Effect |
|---|---|
| `HIP_KERNEL_PROVIDER_ENABLE_CONV` | Set to `1`, `true`, `on` or `yes`: a build with the conv engine group (`-DHIPKERNELPROVIDER_ENABLE_CONV=ON`, off by default) serves its `hipkernel:CONV_*` engines. Unset or any other value: the provider serves exactly what a build without the group serves. An opt-in preview; heuristics and default-on come later. Read once, when the provider loads its descriptors. See [the conv engine group](conv/README.md#opt-in-preview). |
| `HIP_KERNEL_PROVIDER_DISABLE_GENERIC_CODE_OBJECTS` | Set to `1`, `true`, `on` or `yes`: a kpack archive entry for an LLVM generic target (`gfx11-generic`, `gfx12-generic`) is never selected. Only an entry for the device's own architecture loads. A device that an archive serves only through a generic entry gets a miss (`ARCH_LOOKUP`, naming this variable), and the caller takes its normal miss path. Unset, an exact entry still wins over a generic one. Read at every archive lookup. |
| `HIP_KERNEL_PROVIDER_DISABLE_HIPRTC` | Set to `1`, `true`, `on` or `yes`: the provider never compiles with HIPRTC. A program already in the process or in the [HIPRTC code-object cache](#hiprtc-code-object-cache) still loads; a plan that needs any other program fails to build, so its engine declines at plan build and hipDNN tries the next engine. Execution never compiles. Read at every compile. |
| `HIP_KERNEL_PROVIDER_TEST_FAIL_COMPILE` | For tests. A program whose name contains this value (for example `kernels/ConvNaive.cpp`) fails to compile with a HIPRTC error and bypasses the disk cache, as a real compile error would. Read at every compile. |

### HIPRTC code-object cache

Kernels the provider compiles at run time with HIPRTC (every `hipkernel:CONV_*` engine, and the HIP_MLOPS engine) are kept on disk, so a later process loads them instead of compiling again.

- **Location.** `<cache root>/hip-kernel-provider/hiprtc/<key>.co`. The cache root is `HIPDNN_CACHE_DIR` when set, otherwise `~/.cache/hipdnn/` on Linux and `%USERPROFILE%\.hipdnn\cache\` on Windows. `HIPDNN_DISABLE_CACHE=1` turns the disk cache off; a root that cannot be created does the same. Without a disk cache each process compiles what it uses once and keeps it in memory.
- **Key.** A SHA-256 over the cache format version, the compiler identity, the program name and source, every embedded header (name and text) and every compile option (`--offload-arch=<gcnArchName>` among them; the `-D` defines in name order, so the key depends on the set of defines, not on the order a pack adds them). The compiler identity is the HIPRTC version, the HIP runtime version, the comgr version, and a build identity of the HIPRTC and comgr libraries: the ELF build id where the library has one, otherwise its versioned file name and size. Editing a kernel or a header, changing an option, or running under another toolchain build gives a new key, so a stale code object is never loaded. The key does not depend on where the toolchain is installed.
- **Integrity.** Each entry starts with a header recording the code object's length and its XXH64 checksum (a fast check for accidental damage; the SHA-256 key identifies the content). A truncated or damaged entry is reported once at WARN, recompiled and replaced.
- **Concurrency.** An entry is written to a temporary file and renamed into place, so processes sharing a cache directory never read a partial entry. Two processes that miss on the same key at the same time both compile it; the result is the same. Within one process each program and option set is compiled once and shared.
- **Size.** Nothing is evicted: entries for earlier toolchains, kernel edits or an earlier key or file format are never read again, and stay until removed.
- **Clearing.** Delete the directory at any time; a missing entry is compiled again on next use. On Linux: `rm -rf "${HIPDNN_CACHE_DIR:-$HOME/.cache/hipdnn}/hip-kernel-provider/hiprtc"`. On Windows (PowerShell, default root): `Remove-Item -Recurse "$env:USERPROFILE\.hipdnn\cache\hip-kernel-provider\hiprtc"`. When developing kernels, a per-worktree `HIPDNN_CACHE_DIR` keeps each tree's entries (and its autotune winners, under `ingestor-winners/`) apart.

### Seeing what ran

With `HIPDNN_LOG_LEVEL=info`:

- **Each plan build** logs one line: the engine, the config it chose (the kernel descriptor's name), and each program it needed with where its code object came from (`in-process`, `disk-cache`, `compiled`, or `store` for a precompiled store) and how long that took, then the total compile time:

  ```
  plan build: engine 'hipkernel:CONV_IGEMM_FWD', config 'conv_igemm_fwd.<config>', 2 program(s): kernels/ConvIgemm.cpp compiled 812.4 ms, kernels/ConvIgemm.cpp in-process 0.0 ms; compile 812.4 ms
  ```

  An engine without named configs logs `config -`.
- **With autotune** (`global.benchmarking`) the plan build logs `config chosen by autotune at first execution`; the first execution benchmarks the candidates and logs `ingestor: benchmarking selected kernel <id> in <ms> ms among <n> candidate(s), config '<name>'`.
- **When the last hipDNN handle using the provider is destroyed**, the provider logs its process totals: `hipRTC: <n> compiled (<s> s), <n> failed, <n> disk-cache hits, <n> corrupt entries replaced, <n> in-process hits, <n> store hits`.

## Saving and Loading Execution Plans

You can save a built execution plan to bytes and load it later, in the same process or in another one. A loaded plan runs without the plan build: the provider does not search descriptors, read a kpack archive, or compile a kernel.

### Supported Engines

Only kernel ingestor engines support saving and loading plans, and only when every launch of every kernel of the engine is a kpack code object. Every dispatch handler of the engine must also support saving. A handler for a kernel with several launches (RFC 0017 section 15.1), or one that launches a second kernel from the code object of a one-launch kernel, must also save and restore every launch (`supportsSavingAllLaunches()`, `restoreLaunches` and `SavedKernelCode::launchName`). A plan of an engine that declares slots (RFC 0021) is saved as a multi-kernel plan, one stage for each slot. See RFC 0009 for the opt-in contract and the payload. The kernel ingestor needs a build with `HIPDNN_ENABLE_KERNEL_INGESTOR=ON` (on by default). A supported engine reports the behavior note `SUPPORTS_EXECUTION_PLAN_SERIALIZATION`. To check the engine of a built plan:

```cpp
#include <algorithm>
#include <hipdnn_frontend.hpp>

int64_t engineId = 0;
std::vector<hipdnn_frontend::BehaviorNote> notes;
bool canSave = false;
if(graph.get_execution_plan_engine_id(engineId).is_good()
   && graph.get_behavior_notes_for_engine(engineId, notes).is_good())
{
    canSave = std::find(notes.begin(),
                        notes.end(),
                        hipdnn_frontend::BehaviorNote::SUPPORTS_EXECUTION_PLAN_SERIALIZATION)
              != notes.end();
}
if(canSave)
{
    // Save the plan with to_binary() or to_compiled_plan_binary().
}
```

The other engines of this provider do not report the note.

### Saving the Graph and the Plan Together

`to_binary()` writes the graph. When the engine of the built plan reports the note, it also writes the plan. `from_binary(handle, bytes)` loads both, and the loaded graph executes without a new build.

```cpp
// graph is built (for example with graph.build(handle)) and has executed once.
auto [bytes, error] = graph.to_binary();
if(error.is_bad())
{
    std::cerr << error.get_message() << '\n';
}

hipdnn_frontend::graph::Graph loaded;
auto loadError = loaded.from_binary(handle, bytes);
// loaded.execute(handle, variantPack, workspace);
```

When the engine does not report the note, `to_binary()` writes the graph only and logs a warning. A graph loaded from those bytes has no plan, so build its plans again before you execute it.

### Saving the Plan Only

`to_compiled_plan_binary()` writes the plan only. `from_compiled_plan_binary(handle, bytes)` loads it into a new graph. The loaded graph has no operation graph; execute it with a variant pack keyed by tensor UID.

```cpp
auto [planBytes, error] = graph.to_compiled_plan_binary();
if(error.is_bad())
{
    std::cerr << error.get_message() << '\n';
}

hipdnn_frontend::graph::Graph restored;
auto loadError = restored.from_compiled_plan_binary(handle, planBytes);

std::unordered_map<int64_t, void*> variantPack = {{xUid, xDevicePtr}, {yUid, yDevicePtr}};
auto executeError = restored.execute(handle, variantPack, workspace);
```

A plan-only save of a plan from any other engine of this provider fails. With `HIPDNN_ENABLE_KERNEL_INGESTOR=ON` the backend status is `HIPDNN_STATUS_PLUGIN_ERROR`; without the ingestor the provider has no save support and the status is `HIPDNN_STATUS_NOT_SUPPORTED`. In both cases the frontend returns `ErrorCode::HIPDNN_BACKEND_ERROR`, with the cause in the message.

### Rules

- **Benchmarking plans save only after they have chosen a kernel.** A plan built with `global.benchmarking=1` or with `HIPDNN_FORCE_BENCHMARKING=1` usually chooses its kernel at its first `execute()`. (When a stored benchmark result already covers every candidate kernel, the build makes a plain plan that saves at once.) Saving a plan that has not chosen a kernel fails with "the plan has not chosen a kernel yet; execute it once, or build it with benchmarking off, then save". Execute the plan once and then save it, or build it with benchmarking off. For an engine that reports the note, this also makes `to_binary()` fail; it does not fall back to the graph only.
- **Saving a loaded plan again writes the plan bytes it was loaded from.** Both `to_compiled_plan_binary()` of a loaded plan and `to_binary()` of a graph loaded with `from_binary(handle, bytes)` succeed. hipDNN returns the saved plan bytes without calling the provider, so the new save holds the same kernel, the same provider version and the same format versions as the first. If the input was a graph-and-plan container, `to_compiled_plan_binary()` returns only the plan part. To use a newer kernel, build the plan again from its graph and save it.
- **A loaded plan runs the code it was saved with.** Upgrading the provider does not change the kernel inside a saved plan, even when the upgrade fixes that kernel. To use the new kernel, build the plan again from its graph and save it.
- **The kpack archive must not change between the plan build and the save.** A save gets the kernel's code object from the kpack archive that the plan build used, and checks it against the kernel's SHA-256. The save can read the archive through the handle that the plan build opened. If the archive changes after the plan build, the save may fail. If the save cannot read the archive, or the bytes do not match, the save fails.
- **The loading machine must have the same engine.** hipDNN loads a plan only through a plugin that serves the saved engine ID, so the descriptor set that defines the engine must be installed and loaded. The GPU must be able to run the stored code object, and this provider must still recognize the stored dispatch name, kernel arguments and launch values. The format version must be one this provider reads. The provider version does not need to match.
- **Failures name their cause.** When the provider refuses a save or a load, the backend status is `HIPDNN_STATUS_PLUGIN_ERROR`. When no loaded plugin serves the saved engine ID at all, hipDNN refuses the load before the provider runs, with `HIPDNN_STATUS_INTERNAL_ERROR` and "Invalid engine ID". In every case the frontend returns `ErrorCode::HIPDNN_BACKEND_ERROR`. The error text holds hipDNN's own text first and then the provider's message. The provider's message starts with "ingestor plan data is damaged: " or "cannot save this plan: its kernel source does not match its descriptor: " when the data is damaged or the kernel no longer matches its descriptor, and with "ingestor plan is valid but cannot be saved or loaded here: " or "cannot save this plan here: " when the plan is valid but cannot be used here. Search the error text for these prefixes; do not expect it to start with them. A load checks everything, including that the GPU driver accepts the code object, so a bad plan fails at load and not at its first execute.

### Security

A saved plan contains executable GPU code, and executing a loaded plan runs that code. Load only plans from a source you trust. The SHA-256 checks detect accidental damage, not a crafted file. A load does not repeat the path checks the provider applies to its descriptor tree, and the code object goes to the GPU driver as it is.

The full format, the load checks and their order are in [RFC 0009](../../projects/hipdnn/docs/rfcs/0009_CompiledPlanSerialization.md#hip-kernel-provider-ingestor-implementation).

## Contributing

When adding new operations:

1. Add kernel sources to `kernels/<operation>/`
2. Implement plan class inheriting from `IPlan<HipKernelHandle>`
3. Implement plan builder inheriting from `IPlanBuilder<...>`
4. Add applicability checks
5. Register plan builder with engine
6. Add unit tests for plan builder and plan
7. Add integration tests for end-to-end verification

Follow the existing patterns from the codebase.

## Project policies

This plugin is part of the hipDNN project. Shared project documentation and
policies are maintained in hipDNN:

- [hipDNN Overview](../../projects/hipdnn/README.md)
- [Contributing Guidelines](../../projects/hipdnn/CONTRIBUTING.md)
- [Security Policy](../../projects/hipdnn/SECURITY.md)

## Acknowledgements

hip-kernel-provider uses kernels and code from the AITER, AOTriton and FlyDSL teams, and LekKit's SHA-256. See [ACKNOWLEDGEMENTS.md](./ACKNOWLEDGEMENTS.md).

## License

This project is licensed under the terms described in [LICENSE](./LICENSE).

It bundles third-party code and kernels from AITER, AOTriton, FlyDSL and LekKit; their license notices are in [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md), [flydsl/THIRD_PARTY_LICENSES.md](./flydsl/THIRD_PARTY_LICENSES.md) and [src/engines/asm_sdpa_engine/asm/asm_kernels/THIRD_PARTY_LICENSES.md](./src/engines/asm_sdpa_engine/asm/asm_kernels/THIRD_PARTY_LICENSES.md).
