<!--
Copyright (C) 2025-2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# Custom kernels

Each custom kernel `.s` file embeds its Tensile-side metadata directly inside
the `.amdgpu_metadata` YAML section, under a top-level `custom.config:` key.
Co-locating provenance and build instructions with the kernel they describe
makes kernels self-describing: the same file can be loaded through a logic
file, a benchmark `CustomKernels:` list, or a CI gate without consulting any
external manifest.

## Subdirectories

| Directory       | Origin                                            |
| --------------- | ------------------------------------------------- |
| `tensile/`      | Kernels emitted by Tensile's own assembly writer. |
| `aiter/`        | External: AITER-sourced GEMM kernels.             |
| `ck/`           | External: Composable Kernel-sourced kernels.      |
| `rocblas/`      | External: rocBLAS wvSpltK skinny-GEMM kernels.    |
| `vllm/`         | External: vLLM wvSplitK skinny-GEMM kernels.      |
| `skinny_mxfp8/` | External: skinny MXFP8 GEMM kernels.              |
| `rocroller/`    | External: rocRoller-sourced kernels.              |
| `wave/`         | External: Wave (handwritten) kernels.             |
| `triton/`       | External: Triton-compiled GEMM kernels.           |
| `rocke/`        | External: rocKE GEMM kernels.                     |

Loader behavior is the same in every subdirectory; the split is purely
organizational.

## Triton-sourced kernels

The `triton/` subdirectory holds GEMM kernels compiled from Triton
(`@triton.jit`). Only the `.s` file and its test YAML are committed.
The Triton kernel `.py` comes from aiter and is a local input
to the generation step; it is not maintained in this repository.

Triton-specific concerns for the compile step / YAML argument map:

- **Static LDS**: Triton emits *dynamic* LDS (`group_segment_fixed_size: 0` +
  `sharedMemBytes` at launch), but the custom-call path launches with
  `sharedMemBytes = 0`. Rewrite the kernel's LDS into a static group segment
  (size = Triton's `metadata.shared`) so the driver allocates it, exactly like
  the other custom kernels.
- **Trailing scratch pointers**: Triton appends `global_scratch` and
  `profile_scratch` kernarg pointers; when they are unused, represent their
  16-byte footprint as trailing `padding` on the last real Triton argument.
- **Layout**: for the `Cijk_Alik_Bljk` (TN) contraction both operands are
  K-contiguous; pass packed-byte leading strides via `StrideA0Bytes` /
  `StrideB0Bytes` for sub-byte (FP4) data.
- **Native aiter signatures**: use `ConstantOne` for fixed unit-stride Triton
  arguments in the constrained custom-kernel layout. Use a named semantic such
  as `StrideCK` when the value depends on split-K. For packed FP4 kernels that
  take the summation size in bytes, use `SizeSumDiv2`.
- Strip the `.amdgcn_target` / `.amdhsa_code_object_version` directives from the
  emitted assembly so Tensile's assembler flags drive target + COV.

## What `custom.config` looks like

Tensile-generated kernels (no `Source:` block) need only the runtime
requirement:

```yaml
custom.config:
  InternalSupportParams:
    KernArgsVersion: 0
```

Their `ProblemType`, `MatrixInstruction`, and tuning state come from the
consuming logic file or test YAML and are merged on top of `custom.config` at
load time. Most Tensile-generated kernels also embed those fields for
forensic value, but they are not required.

External kernels must additionally carry full provenance and the Tensile-side
interface, because Tensile cannot regenerate them and benchmark/test YAMLs
need a stable handle:

```yaml
custom.config:
  Source:
    Origin: aiter
    Repository: https://github.com/...
  Version: 1.0.0
  Features:
    SupportsUserArgs: false
    SupportsBias: false
    SupportsActivation: false
    SupportsScaleAlpha: false
    SupportsGSU: false
  InternalSupportParams:
    KernArgsVersion: 0
  ProblemType: { ... }
  CustomKernel:
    args: [ { type: address, semantic: AddressD, padding: 8 }, ... ]
    macrotile: [256, 256, 64]
    threads: [256, 1, 1]
    grid: [TilesX, TilesY, One]
  MatrixInstruction: [16, 16, 32, 1]
  EnableMatrixInstruction: True
  MIWaveTile: [8, 8]
  WavefrontSize: 64
```

`Source`, `Version`, and `Features` are presence-checked. `Source` and `Version` are
provenance only. `Features` `SupportsBias`, `SupportsActivation` and `SupportsScaleAlpha`
set to false make that solution reject bias, activation and scale-alpha-vector problems
(see "ProblemType restriction" below).

### Optional `CustomKernel` keys and predicates

- Predicates (each is a `custom.config` key; `custom.config` wins for every key it declares, and a logic file can
  only add predicates the config does not declare, which narrows what the solution accepts):
  - `AssertStrideAMultiple`, `AssertStrideBMultiple`: `{index: value}`, stride in elements.
  - `AssertTensorBytesLessThan`: for every non-empty A, B, C and D, both `totalAllocatedBytes()` and the leading stride in bytes must be below the value, for
    kernels whose 32-bit buffer sizes or out-of-range offsets would overflow.
  - `AssertAnySizeLessThan`: `{index: value}`, an `Or` of C++ `SizeLessThan` predicates; at least one listed size is
    below its value.
  - `AssertMXScalesPreSwizzled`: `true`, the problem's MX scales are not flagged packed by the caller. For kernels
    that read only the pre-swizzled layout. hipBLASLt flags every scale format except `Block_32_UE8M0_32_8_EXT` as
    packed; the TensileLite client leaves the flags false.
- ProblemType restriction: when `custom.config` `Features` sets `SupportsBias`, `SupportsActivation` or
  `SupportsScaleAlpha` to false, that solution gets its own `ProblemType` copy with `UseBias` 0, activation
  off (`ActivationType` none) or `UseScaleAlphaVec` 0 respectively, so it rejects bias, activation and
  scale-alpha-vector problems while the logic file's shared `ProblemType` and the other solutions are unchanged.
  A config without a `Features` block, or with the flag absent or true, is never restricted; the config's
  `ProblemType` flags are not consulted.
- Split-K kernels that reduce their K splits themselves: the `grid` term `TilesK` is `ceil(K / macrotile[2])`, and
  `workspaceType: TilesKPartials` with `workspaceSizePerElemC: <bytes>` declares that many bytes for each element of
  one macrotile per workgroup of a `TilesX` x `TilesY` x `TilesK` grid, per batch. hipBLASLt reports that size as
  the GEMM's workspace and does not select the kernel when the caller's workspace is smaller. The kernel gets the
  workspace through an `AddressWorkspace` argument. Its `AddressSynchronizer` argument gets the stream's
  32,768-int block of the handle's Stream-K flag table, which no other stream uses and which other kernels expect
  to find zero, so the kernel must leave it at zero. (Other kernels' `AddressSynchronizer` gets the handle's GSU
  Synchronizer, which every stream on the handle shares.)

Under uniform summation order, which hipBLASLt applies unless the caller turns
it off, hipBLASLt refuses an external kernel unless its `CustomKernel` block
sets `uniformSummationOrder: true` (default `false`). Set it only for a kernel
that reduces every row of D in the same order, so that identical rows of A give
bitwise-identical rows of D, and that has no compiled-in StaggerU, which
hipBLASLt still refuses. The declaration has to hold for every problem the
kernel's predicates admit, including partial tiles, any K, and padded leading
dimensions; hipBLASLt has no way to check it. A kernel that declares it also
needs a case in `clients/tests/src/row_uniformity_gtest.cpp` (see the
`SkinnyTn` cases): a shape library logic routes to it, checked row-uniform on
the device, with the kernel asserted as the default pick on its architecture.
`AddCustomConfig` copies the key from the kernel's `CustomKernel` entry in the
test YAML.

## Adding a new external kernel

The `tensilelite.AddCustomConfig` helper extracts the Tensile-side interface from
a benchmark test YAML and injects a `custom.config` block into the `.s` file:

```bash
python -m tensilelite.AddCustomConfig \
    tensilelite/CustomKernels/aiter/<kernel>.s \
    --yaml tensilelite/Tests/custom/<test>.yaml
```

Useful flags:

| Flag             | Purpose                                                              |
| ---------------- | -------------------------------------------------------------------- |
| `--yaml <path>`  | Tensile test YAML to pull `ProblemType` / `CustomKernel` / `MI` from |
| `--origin <s>`   | Override auto-detected origin (defaults to parent directory name)    |
| `--repository`   | Source repository URL                                                |
| `--version`      | Kernel version string (defaults to `1.0.0`)                          |
| `--dry-run`      | Print the block that would be inserted without modifying the file    |

Without `--yaml` the tool injects a provenance-only block; the kernel won't
be usable through the `CustomKernels:` list path until the interface is
filled in by hand.

The tool refuses to operate on a file that already contains a `custom.config`
block; if you need to regenerate one, delete the existing block first.

If library logic references the kernel, TensileCreateLibrary links it into the
same code object as Tensile's kernels, and `ld.lld` rejects mixed ABI versions.
The kernel must then be at code object version 4, the version hipBLASLt builds
its libraries at: either strip its `.amdhsa_code_object_version` directive so the
assembler's flag applies, or emit it with `-mcode-object-version=4`.

A kernel captured from rocRoller arrives carrying rocRoller's internal view of
the kernel, in three forms that nothing here reads:

- a dump of the kernel representation inside `.amdgpu_metadata`, under the keys
  `.kernel_graph`, `.kernel_graph_dot` and `.command`;
- the launch metadata rocRoller's own host side evaluates: `.workitem_count`,
  `.dynamic_sharedmemory_bytes`, `.kernel_dimensions` and `.workgroup_size` on
  the kernel entry, and `.expression` and `.variableType` on each `.args`
  entry. hipBLASLt launches from `custom.config` instead, and the GPU runtime
  ignores these keys. That holds only when `custom.config` declares a
  `CustomKernel` block: without one, the arguments are rebuilt from
  `.expression` and `.variableType`, so the strip refuses such a kernel;
- whole-line `//` comments narrating codegen -- register allocation, expression
  lowering, liveness -- which outnumber the instructions by better than ten to
  one.

They dominate the file, and the metadata also rides into the assembled object,
so remove them before committing the kernel:

```bash
python -m tensilelite.StripKernelGraphs tensilelite/CustomKernels/rocroller/<kernel>.s
```

The launch-metadata and comment strips run only where `custom.config` says
`Origin: rocroller`, and the comment strip keeps any comment carrying a licence
or an annotation marker (`TODO`, `FIXME`, `XXX`, `HACK`, `NOTE`, `WARNING`); the
hand-written kernels elsewhere in this tree are left alone. Instructions keep
their trailing `// (op N)` tags, so the assembled `.text` is unchanged -- only
the metadata note shrinks, by exactly the deleted keys.

Pass `--check` instead to report without writing; it exits non-zero when
provenance is still present, which suits a pre-commit or continuous-integration
gate.

## rocRoller `unroll` and `occupancy`

A rocRoller kernel's `custom.config` declares `unroll`, the K-loop unroll it was
generated with. The rocRoller-off selector matches that field to rocRoller's
ranked tile and does not serve a kernel that omits it. Non-rocRoller kernels
must not declare `unroll`. A rocRoller Stream-K kernel on gfx950 may also
declare `occupancy`, the workgroups it keeps resident on one CU. The selector
reads occupancy only for that grid; any other kernel leaves it unset.

## Validation

Two ways to validate:

1. **CI gate** (recommended for pull-request checks):

   ```bash
   python -m tensilelite.ValidateMetadata --strict
   ```

   Walks the `CustomKernels/` tree, validates every `.s` file, exits non-zero
   on any failure. Without `--strict`, failures are reported as warnings only
   and the exit code is `0`.

2. **Build-time** (off by default):

   Set the YAML toggle `GlobalParameters.ValidateMetadata: True` in your
   benchmark configuration, or pass `--validate-metadata` to `Tensile`. With
   the flag on, `buildAssemblyCodeObjectFiles` validates every kernel that
   participates in the build and prints `Tensile::WARNING: ...` for any
   missing or invalid `custom.config` while letting the build proceed.

### Validation rules

| Kind                 | Required in `custom.config`                                                                                          |
| -------------------- | -------------------------------------------------------------------------------------------------------------------- |
| Tensile-generated    | `InternalSupportParams.KernArgsVersion`                                                                              |
| External (`Source:`) | All of: `Source.Origin`, `Features` (mapping), `InternalSupportParams.KernArgsVersion`, `Version`, `ProblemType`, `MatrixInstruction`, `CustomKernel` with `args` / `macrotile` / `threads` / `grid` |

## Testing and tuning

A kernel's test YAML under `Tests/custom/` is a correctness test. CI builds its
kernels, runs each once per problem size and checks the result against the CPU
reference; nothing in CI reads timings or library logic from it. So the YAML
sets `SyncsPerBenchmark: 0`, leaves validation on (neither `NumElementsToValidate`
nor `ExitOnFails` is 0) and has no `LibraryLogic` or `LibraryClient` section.
`Tests/unit/test_custom_yaml_correctness_only.py` fails on a YAML that does not.

To tune, pass the same YAMLs to the tuning runner on a GPU of the target
architecture:

```bash
python -m tensilelite.TuneCustomKernels \
    tensilelite/Tests/custom/<test>.yaml <output-dir> --architecture gfx950
```

It writes `<output-dir>/tuning_config.yaml`, the YAMLs' `BenchmarkProblems` and
`GlobalParameters` plus a `LibraryLogic` section, and runs Tensile on it. On
top of the YAMLs' `GlobalParameters` it sets:

- `SyncsPerBenchmark: 1`, `NumWarmups: 20`, `EnqueuesPerSync: 20` and
  `RotatingBufferSize: 512`, the timing of the hipBLASLt tuning template
  (`Utilities/tensile_generator/tuning_template.yaml`). One cold launch per
  size, which is what the test YAMLs ran before they stopped timing, measured
  the skinny MXFP8 kernels at about half the speed recorded in their logic.
- `CSVExportWinner` and `CSVMergeSameProblemID`, so the results CSVs carry the
  winner columns LibraryLogic reads.
- `UseEffLike: False`, so the logic records GFLOP/s, as the skinny MXFP8 shard
  does. With it on, LibraryLogic compares a later YAML's GFLOP/s with the
  GFLOP/s per MHz stored for an earlier one, so the last YAML wins every size
  they share.

The logic lands in `<output-dir>/3_LibraryLogic/`, one file per `ProblemType`.
The kernels of YAMLs that share a `ProblemType` compete for each size in the
same file. The runner refuses YAMLs whose `GlobalParameters` differ, and YAMLs
whose distinct `ProblemType`s LibraryLogic would write to one file; tune those
separately.

Before it runs Tensile, the runner also refuses an `<output-dir>` that holds
`2_BenchmarkData` or `3_LibraryLogic` from an earlier run, because LibraryLogic
would read those results with the new ones, and an `--architecture` other than
the one Tensile would benchmark on. `--config-only` skips both checks and needs
no GPU.

| Flag                                | Purpose                                                                                          |
| ----------------------------------- | ------------------------------------------------------------------------------------------------ |
| `--architecture <gfx>`              | `ArchitectureName` of the logic (required)                                                       |
| `--schedule-name <s>`               | `ScheduleName` (defaults to the architecture's logic directory name, `aquavanjaram` for gfx942)  |
| `--device-names <name> ...`         | `DeviceNames`, for example `"Device 75a0"` (defaults to LibraryLogic's fallback)                 |
| `--library-type <t>`                | `LibraryType` (defaults to `GridBased`)                                                          |
| `--problem-sizes <file>`            | YAML list of `ProblemSizes` entries that replace every YAML's sizes                              |
| `--problem-sizes-from-logic <file>` | Tune the `ExactLogic` sizes of an existing logic file instead (not fused GEMM + all-to-all)      |
| `--config-only`                     | Write the tuning config and stop                                                                 |

Arguments after `--` go to Tensile, for example `--prebuilt-client <path>`, or
`--global-parameters SyncsPerBenchmark=5` to time each solution longer.
`skinny_mxfp8/README.md` uses the runner to regenerate that family's logic.

## Occupancy

A custom kernel skips code generation, so nothing derives its `CUOccupancy`,
which Origami uses to rank the kernels of a Prediction library. A logic entry
that uses a custom kernel can declare it: a positive `CUOccupancy` there is
kept on any architecture. Without one, gfx9 kernels get it computed from the
resources their `.s` declares, and other kernels keep `-1`, which the host
treats as 1. Every logic entry of a kernel must declare the same value.
