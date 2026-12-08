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
    - **Packaged gfx950 convolution** (`hipkernel:Gfx950ConvFwdAot`): rocKE forward convolution with FP16/BF16 channels-last storage. See the [integration guide](docs/gfx950_conv_fwd/README.md) for catalog scope, packaging, and tests.
- **HIP Infrastructure** (`src/hip/`): HIPRTC wrapper classes for compilation and execution
- **Kernels** (`kernels/`): Device-side kernel source code embedded at build time
- **Plugin SDK Integration**: Implements `IPlan`, `IPlanBuilder`, `IEngine` interfaces

### HIP MLops normalization fusion

The HIP MLops batch normalization and RMS normalization engines support
ReLU, clipped ReLU, and clamp (including lower-clip-only ReLU, mapped to
`CLAMP(lower_clip, std::numeric_limits<float>::max())`) with
`RELU_FWD` for forward plans or `RELU_BWD` for backward plans. Batch normalization
forward plans, including training, also accept a fused `IDENTITY` node.
RMS normalization accepts unary `IDENTITY` in either direction; backward
passthrough does not require ReLU's second input. Existing tensor/layout and
graph connectivity requirements still apply.

Batch normalization and RMS normalization share the same activation-mode
validation for direction, passthrough and supported ReLU parameters.

Leaky ReLU is **unsupported** in these normalization fusions: any supplied
`relu_lower_clip_slope` on a ReLU node (including an explicit zero) is rejected.
Although the common activation enum names `LEAKY_RELU`, the shared scalar kernels
do not implement its forward function or gradient, so accepting the slope would
silently produce incorrect results.

Layer normalization supports only a single normalization node, not fused
pointwise graphs (including `IDENTITY`, ReLU, and leaky ReLU). These restrictions
describe the HIP MLops engines, not the kernel ingestor's other descriptor engines.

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

The kernel ingestor and its descriptor packaging (`HIPDNN_ENABLE_KERNEL_INGESTOR`, on by default) additionally require a hipDNN SDK built with `HIPDNN_ENABLE_KERNEL_INGESTOR=ON` (also its default), at least one concrete gfx architecture in `GPU_TARGETS` (`find_package(hip)` sets it only when it detects a GPU), the `rocm-kpack` CMake package, a supplied `Python3_EXECUTABLE` with `msgpack` and `zstandard`, and a kpack source tree (`HIPKERNELPROVIDER_KPACK_PYTHON_DIR`, or `HIPKERNELPROVIDER_KPACK_ALLOW_FETCH=ON`). Configure fails naming whichever is missing; `-DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF` builds without all of them, but then the provider serves none of the HIP MLops operations. With `HIPKERNELPROVIDER_ENABLE_ROCKE=ON` it also requires pip in that interpreter and local rocKE wheels. The `hkp_rocke_wheel_python_interp` target installs those wheels only into build-owned storage with no index access or dependency resolution, then uses the supplied interpreter with a subprocess-scoped private import path. It does not install rocKE into the parent Python environment. With `HIPKERNELPROVIDER_ENABLE_ROCKE=OFF` no wheel is needed: the hip producer packs alone, the `rocKE/` family folder is excluded from every root and any other `rocke` UKD is pruned like an arch-pruned one. See [Kernel packing](../../projects/hipdnn/docs/Building.md#kernel-packing-rocm_kpack) for wheel supply modes and prerequisites.

Packaging probes pack descriptors with the real packer for one explicit architecture, independent of the build's `GPU_TARGETS`, and assert the output. Every architecture named by an explicit `arch` on a production KDP or UKD gets an automatic probe in each build that does not target it; wildcard descriptors (no `arch`) are excluded, since every build's own pack covers them. An automatic probe packs, per compile group, one UKD, or for rocKE enough UKDs that each value of each varying `spec` field is packed once (value combinations are not guaranteed). An integration that needs specific UKDs packed adds a named probe, `hkp_add_packaging_probe(ARCH <gfx> NAME <integration> UKDS <ukd-name>...)`, in `descriptor-packaging/probes/probes.cmake`. Probes are superbuild-only: the `HIPKERNELPROVIDER_ENABLE_PACKAGING_PROBES` option is `OFF` by default. They do not cover device behavior, install staging, or standalone-UKD references (probe derive fails configure on those). See the [descriptor-packaging README](descriptor-packaging/README.md#packaging-probes).

### rocKE and FlyDSL descriptors (DVC)

With `HIPKERNELPROVIDER_ENABLE_ROCKE=ON`, the shipped rocKE descriptor bundles keep their large files (the KDPs, kernel objects, and heuristic model files) in DVC, not git. Each trained model is its own output: `heuristics/<ued-id>/<role>/<arch>/<metric>/model.bin` with a `model.bin.dvc` pointer beside its `heuristic.uhd.json`. FlyDSL's prebuilt kernels (one folder per op and target, under `descriptors/FlyDSL/`) do the same when `HIPKERNELPROVIDER_ENABLE_FLYDSL` is ON with the kernel ingestor, and are checked the same way. Run `dvc pull -r ingestor <pointer>.dvc`, or let TheRock's `fetch_sources` do it, to get them. Without the pull, configure warns and the shipped bundle is not packed; builds and tests still run. A model that was not pulled is left out of an otherwise complete bundle: the pack warns, does not ship that model's UHD, and the engine runs with that role off. Release builds should set `-DHIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON` to make a missing file, a missing model included, an error. To skip the shipped bundles, set `-DHIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT` to another tree, such as `descriptor-packaging/examples/descriptors`. See [Large rocKE files live in DVC](src/engines/kernel_ingestor_engine/descriptors/README.md#large-rocke-files-live-in-dvc).

### Source-built gfx1250 SDPA algorithms

`HIPKERNELPROVIDER_ENABLE_GFX1250_SDPA_ALGORITHMS=ON` adds two experimental
hipDNN engines on Linux. It requires the kernel ingestor (for its graph
matchers), rocBLAS, and a ROCm `hipcc` that targets `gfx1250`. It defaults
off and does not require DVC artifacts for these two engines.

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
  On that geometry the two paths used 4,014,080 bytes and zero bytes,
  respectively. Two same-input trials measured about 40 µs versus 90 µs
  per HIP graph replay, so split-prefix remains preferred when it fits.
- `hipkernel:gfx1250_sdpa_grouped_bwd` uses tiled default-math rocBLAS for
  compatible unmasked, unbiased dense FP32 graphs. When workspace permits,
  it groups batches and KV heads in the same contractions. Masked and bias
  graphs use mask-safe contractions. The general path caches one Delta per query
  row when workspace permits and can recompute that value with zero scratch.
  It supports padded and ragged sequences, independent K/V head groups and
  widths, diagonal windows, ALiBi, broadcast dBias, and both dropout forms.
  Scalar dBias can reuse one sum per dQ row when a second row-sized workspace
  buffer fits. Other broadcasts and tighter caps use the existing reduction.
  Discovery and ordering do not initialize or query rocBLAS. Before a grouped
  plan is built, the configured cap bounds its workspace; the built plan
  reports exact caller workspace, including the queried rocBLAS scratch.
  If no existing affine layout fits, the planner also tries 64- and
  32-query tiles before using the general fallback.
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
Default ordering prefers qualified fast routes and leaves the general
backward tier behind the eligible split packs. Explicit engine selection
and workspace caps remain available for qualification.
On gfx1250, when the FlyDSL prefill engine is applicable, it ranks ahead of
hosted AOTriton and general FlyDSL for packed BSHD BF16 MHA with D192 Q/K,
D128 V/O, equal query and KV lengths in [2048, 32768] divisible by 128, no
mask, and no Stats. Unmasked BF16 BSHD D256 MHA decode at H16 and
Q1/KV2048 uses eight native split-KV slices at B8 and four at B16 when the
workspace cap permits, with smaller split counts under tighter caps.
When the concrete FlyDSL decode pack is installed, dense unmasked BF16 Q1
with equal D128 or D256 heads can use `hipkernel:flydsl_sdpa_rdna_decode`.
It shares each KV tile across the query group and merges partials only
when more than one split is used. The native split-KV engine remains
available for its wider feature set and explicit selection.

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

See [gfx1250 forward/backward pairs](flydsl/COVERAGE.md#108-forwardbackward-pairs-on-gfx1250)
for the training coverage and the combinations that remain forward-only.

### AOTriton gfx1250 attention

`HIPKERNELPROVIDER_ENABLE_AOTRITON=ON` with the kernel ingestor enables
`hipkernel:aotriton_sdpa_gfx1250`. It hosts offline-compiled Triton objects
from AOTriton's gfx1250 forward source; the provider does not link to or load
Triton or the AOTriton runtime. The flag defaults off and is independent of
FlyDSL. The AOTriton engine covers dense FP16, BF16 and FP32 with equal or
unequal Q/K versus V widths up to 256, ordinary or grouped heads, optional
strided LSE, and either causal diagonal. Enable the FlyDSL companion for
other supported layouts and features such as bias, dropout, sinks, ragged
inputs and wider heads.

The optional `hipkernel:aotriton_sdpa_gfx1250_direct_tail` pack selects
offline-compiled direct-tail kernels for measured dense FP16/BF16 inference
geometries. It reads odd head widths without padding copies and uses the
original tensor layout. The ordinary AOTriton and FlyDSL paths remain
available for other geometries and features.

The same flag enables `hipkernel:aotriton_sdpa_bwd_gfx1250` when its separate
backward catalog is generated. Split backward uses three launches: pack Stats
and compute Delta, compute dK/dV, then compute dQ. It consumes natural-log FP32
Stats and covers dense FP16, BF16 and FP32 with independent Q/K and V widths up
to 256, shared K/V head mapping, and either causal diagonal. FP16 and BF16 also
support padded sequences with per-batch lengths; gradient rows outside those
lengths are zeroed. Packed odd head widths use the original strides and do not
require tensor padding or copies. Bias, dropout, ragged layouts and sliding
windows are not supported.
Causal stages bound the tile loops by the selected diagonal, mask partial
tiles, and still write zero gradients for wholly invisible output tiles.
The hosted FP16 contraction falls back to FP32 for tiles where narrowing
would overflow or turn a nonzero weight into zero.
For unmasked BF16 packed BHSD with B1, Hq4/Hkv2, S128, and D64,
the backward catalog adds AOTriton 0.15b gradient stages with independent
32-key dK/dV and 64-query dQ tiles. The provider uses this route ahead of
FlyDSL split when the specialized objects and source-built ordering are
enabled; other shapes and feature combinations keep their existing routes.
For unmasked FP32 packed BSHD with B64, Hq=Hkv=8, S64, and D128,
the catalog keeps the existing Stats/Delta stage and uses compact 32-bit
operand addressing in both gradient stages. The dQ tile covers 32 rows.
The catalog also uses compact addressing for unmasked FP32 packed BSHD
with B64 and Sq=Sk=512: Hq=Hkv=8 at D128 uses 16 output rows per
tile, with 32 query rows per dK/dV reduction step and 64 key rows per
dQ reduction step. Hq=Hkv=16 at D32 uses 32 output rows and 64 reduction rows
per tile. Other layouts and geometries retain the general schedules.

The reusable long dense BF16 D128/D256 candidates are **off by default in
generation**. `--include-long-dense` adds shared prep objects by width and
gradient pairs by width, diagonal, and addressing mode.
The unmasked D128 schedule is 128-row prep, four-wave 64x64 dK/dV and dQ.
Causal D128 dK/dV uses 32x32; causal D256 uses 16x16 dK/dV and 32x32 dQ.
Prep keeps natural-log Stats for the pinned AOTriton inner helpers, which
perform their own log2 conversion; O and Stats retain runtime strides.
Gradient row pitches are runtime signed-i32 values
under a bound on the complete padded byte extent. The native candidate has a
64 MiB workspace ceiling, and the engine honors `global.workspace_size_limit`.
With the opt-in payload installed, square B1 packed BF16 D128 MHA (H9 at S62208,
H32 at S13376–17556 or S30240–37632, H40 at S17160–75600) and square B2 GQA
(Hq64/Hkv8 at S16384–32768, unmasked or top-left causal) prefer the corresponding candidate
over FlyDSL split. Additional measured cohorts are B16/H64/Hkv8 at square
S8192 unmasked (64-bit batch pitch), top-left D256 B1/H64 MHA at square S32768
or B1/H32/Hkv2 at square S4096 or S32768, and bottom-right D256
B1/H32/Hkv2 at Q1024/KV131072. Two packed BF16 D128 B1/H9 MHA rows also
specialize Q985 or Q1024 at KV62208; they share prep but carry separate
gradient objects and IDs. The rectangular preference requires the matching
row; a missing row or a shape/stride mismatch preserves the incumbent.
Other geometries retain their engine ordering.

Use the pinned Triton 3.9.0 Python environment to regenerate the **whole**
backward catalog into a fresh producer root; do not merge the candidate into
a recovered or stale manifest. With `$PY` naming that Python, `$PROVIDER`
naming this provider source directory, and `$OUT` naming a fresh AOTriton
producer root:

```bash
ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= "$PY" -B \
  "$PROVIDER/aotriton/backward/gen_sdpa_bwd_gfx1250.py" \
  --arch gfx1250 --include-long-dense --out-dir "$OUT" --jobs 4
"$PY" -B "$PROVIDER/aotriton/backward/gen_sdpa_bwd_gfx1250.py" \
  --arch gfx1250 --include-long-dense --out-dir "$OUT" --check
```

The output is `$OUT/sdpa_bwd_gfx1250/gfx1250`; use the same opt-in flag when
auditing it. Ordinary generation omits this candidate and preserves the
incumbent catalog order. Qualification must check the selected kernel ID,
natural Stats, every gradient, eager/captured replay, workspace and fallback
on the actual clean-install provider, not only a private code-object replay.

For padded BF16 D111 qualification, add `--include-padded-direct-d111` to
both generation and `--check`. It emits the packed B4/H8, Sq=Sk=2048,
unmasked direct row without changing ordinary generation. The source-built
triplet passed GPU gradient checks but did not beat the retained package;
do not include the option in the default payload.

The optional `hipkernel:aotriton_sdpa_bwd_gfx1250_d59` pack specializes
the unmasked padded FP16 B1/Hq8/Hkv1 Q1023/KV1024 D59 BSHD rectangle
with contiguous FP32 Stats, contiguous device lengths and the measured
scale. It splits dK/dV by query head, then merges FP32 partials in fixed
order. The four-stage plan requires 4,227,072 bytes; a tighter cap falls
back to the incumbent. Other shapes, layouts and masks keep their
existing engines. Generate the separate payload with the pinned
Triton 3.9.0 environment:

```bash
ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= "$PY" -B \
  "$PROVIDER/aotriton/backward/padded_rect/generate.py" \
  --arch gfx1250 --out-dir "$OUT"
"$PY" -B "$PROVIDER/aotriton/backward/padded_rect/generate.py" \
  --arch gfx1250 --out-dir "$OUT" --check
```

Pack the generated `AOTriton/sdpa_bwd_gfx1250/padded_rect/gfx1250`
payload alongside the shared descriptors in the same `padded_rect` bundle.

The optional `hipkernel:aotriton_sdpa_bwd_gfx1250_decode` pack accelerates
measured unmasked, packed BSHD BF16 shapes with batch 1, one query token,
and equal Q/K and V widths of 128 or 256. Each workgroup computes dK/dV and partial dQ
for all query heads sharing a KV head; a second launch reduces the FP32
partials to dQ. The workspace limit can exclude this engine without excluding
either general backward engine. Generate its offline objects with
[`aotriton/backward/decode/generate.py`](aotriton/backward/decode/generate.py).
`--include-padded-mha` also adds the qualified padded B4/H9/Sq1/Sk147 BSHD
BF16/FP16 tuples at D59 and D111. The segment kernel writes zero inactive
dK/dV rows, including keys outside the top-left diagonal where applicable;
the reduction writes complete dQ. Both launches are timed, and the workspace
limit can exclude decode without removing the general backward candidates.

The generation commands, compiler and source pins are recorded for
[forward](src/engines/kernel_ingestor_engine/descriptors/AOTriton/sdpa_gfx1250/gfx1250.SOURCE.md)
and the [backward generator](aotriton/backward/gen_sdpa_bwd_gfx1250.py).
Both catalogs can be generated locally before their target directories are
published to the `ingestor` DVC remote.
Regenerate the affected gfx1250 FlyDSL backward and hosted AOTriton backward
objects when updating their kernel sources; existing installed objects do not
pick up source fixes. The hosted FP16 gradient range regression is in
`aotriton/backward/test_bwd_kernel.py` and requires ROCm PyTorch on gfx1250.
See [gfx1250 coverage and comparison](flydsl/COVERAGE.md#10-sdpa-forward-on-gfx1250).

### Testing

After building, run the test suites:

```bash
# Unit tests (CPU + basic GPU tests)
./bin/hip_kernel_plugin_tests

# Integration tests (full GPU pipeline tests)
./bin/hip_kernel_plugin_integration_tests
```

## Kernel Embedding System

Kernel source files (`.cpp`, `.hpp`, `.h`) under `engines/` are embedded as C++ string literals at CMake configure time. *Use the CMake function `add_kernels_for_embedding` in any engine you define that implements HIP kernels.* This allows runtime compilation via HIPRTC while keeping kernel sources as regular C++ files (with syntax highlighting, IDE support, etc.).

The embedding is handled by the `embed_kernel_sources()` CMake function in `src/cmake/KernelEmbedding.cmake`.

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
