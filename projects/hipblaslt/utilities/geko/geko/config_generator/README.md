# `geko.config_generator`

Generates TensileLite tuning configs (and related artifacts) from a YAML GEMM specification and a local [hipBLASLt](https://github.com/ROCm/hipBLASLt) tree.

## How to run

### CLI

From the **GEKO package root** ([`scripts/config_generator.py`](../../scripts/config_generator.py)):

```bash
python3 scripts/config_generator.py [--hipblaslt PATH] [--config PATH] [--outputPath DIR] \
  [--verbose 0|1] [--arch ARCH] [--gemm-log-path PATH] [--no-shell-scripts]
```

- **`--hipblaslt` PATH:** hipBLASLt checkout root (must contain `tensilelite/`). Optional — auto-detected from the script location (and `$GEKO_HIPBLASLT_PATH`) when omitted.
- **`--config` / `-c`:** tuning YAML. Pass it, or omit it and pass **`--arch`** with **`--gemm-log-path`** (hipBLASLt-style workload / GEMM list YAML; parse-only, no benchmark run inside `load_prepared_config_from_yaml`).
- **`--arch` / `--gemm-log-path`:** workload-only mode or overrides when a tuning YAML is present (CLI sets `SIZE_OPTION` to 2 when `--gemm-log-path` is passed).
- **`--outputPath` / `-o`:** output directory (default `./`).
- **`--verbose` / `-v`:** `0` = WARNING, `1` = INFO (default `1`).
- **`--no-shell-scripts`:** emit YAML and config log only (skip per-entity `.sh` and `run_*_all.sh`).

The driver prepends `hipblaslt_path/tensilelite` to `sys.path`. When shell scripts are enabled (default), it may build the TensileLite client via `geko.utils.build_tensilelite_client` (optional YAML key `BUILD_DIR` overrides the build directory). YAML-only runs (`write_shell_scripts=False`) skip the client build.

### Python API

`run` takes an already-prepared config **dict** (not a path). Build it with
`load_prepared_config_from_yaml`, then call `run`:

```python
from geko.config_generator.config_generator import run
from geko.config_generator.load_input_config import load_prepared_config_from_yaml

config = load_prepared_config_from_yaml(config_path)  # or arch=..., gemm_log_path=...
run(config, hipblaslt_path, output_path)              # write_shell_scripts=True by default
```

### Tests

See [`tests/config_generator/README.md`](../../tests/config_generator/README.md).

### Extending hardware / fork parameters

See [`fork_params/README.md`](fork_params/README.md).

---

## Input YAML

[`config.yaml`](config.yaml) in this package is a commented template (valid type codes, example `ARCH` values, and optional keys).

### Required fields

| Key | Notes |
|-----|--------|
| `TRANSA`, `TRANSB` | `'T'` or `'N'` |
| `DataType`, `DestDataType`, `ComputeDataType` | See comments in `config.yaml` |
| `ARCH` | Must be a key of `HARDWARE_MAP` in [`constants.py`](constants.py). TensileLite `LibraryLogic` defaults (`ScheduleName`, `ArchitectureName`, `DeviceNames`) are stored per `ARCH` in `_ARCH_SPECS` and exposed as `HARDWARE_MAP[ARCH]['LibraryLogic']`. |

### Sizes and `SIZE_OPTION`

| `SIZE_OPTION` | Meaning |
|---------------|---------|
| `0` (default) | `Sizes` required: non-empty list of `[M, N, B, K]` |
| `1` | Grid-generated sizes; optional `GRID_DENSITY` (default `4`) |
| `2` | `GEMM_LOG_PATH` required: hipBLASLt-style workload YAML; `GemmProblems` built via [`parse`](../../geko/bench/log.py) in [`load_input_config`](load_input_config.py) (no `hipblaslt_path` on that API). For benchmark + `keep_thr` filtering, use [`scripts/configure.py`](../../scripts/configure.py) with `summarize`. |

### Log / workload YAML (`SIZE_OPTION` 2)

Set `GEMM_LOG_PATH` to a readable YAML (same shape as hipBLASLt log / workload entries) and `SIZE_OPTION: 2`. Only `ARCH` and `GEMM_LOG_PATH` are required in that mode (no `TRANSA` / dtype keys on the tuning dict). Optional tuning YAML can supply fork/CMS defaults; CLI `--gemm-log-path` forces `SIZE_OPTION` 2 and overrides the path.

### Hardware defaults (`ARCH`)

If the YAML omits them, these are filled from `HARDWARE_MAP[ARCH]` in [`load_input_config._apply_arch_hardware_defaults`](load_input_config.py): `CUs`, `XCC`, `DTYPE_MIs` (from the map’s `ONLY_INCLUDE_MIs` entry for `DataType`), and `WGMUnit` (defaults to `XCC`). You can override any of these in YAML.

**Supported generation today:** `HARDWARE_MAP` lists gfx-style arches (e.g. `gfx942_80cu`). **Fork-parameter profiles** map all listed `ARCH` values to their corresponding codepaths (e.g. `gfx950_128cu` to `gfx950`) in [`fork_params/__init__.py`](fork_params/__init__.py). Unknown `ARCH` raises during validation or registry lookup (see [`fork_params/README.md`](fork_params/README.md)).

### Optional fields (defaults from `CONFIG_DEFAULTS_BY_ARCH`)

- **Per-ARCH defaults:** [`constants.py`](constants.py) defines `CONFIG_DEFAULTS_BY_ARCH`: a full optional-field dict for **each** supported `ARCH` (same keys as `HARDWARE_MAP`). Notably, **`CMS` / `CMS_PRIORITY`** default to **on** for `gfx950` and **off** for gfx942-family ids (gfx942-class CMS not supported in the fork pipeline). To change defaults for an architecture, edit that dict in `constants.py`. Any key present in YAML overrides these via `setdefault` in [`_prepare_config`](load_input_config.py) after required fields and `ARCH` validation.

- **Programmatic use:** [`merged_config_defaults(arch)`](load_input_config.py) returns `dict(CONFIG_DEFAULTS_BY_ARCH[arch])` (used by `geko.optim.config` so CLI/program defaults match YAML prep).

| Key | Role |
|-----|------|
| `StreamK` | `True` adds persistent kernels (`TileProcessingStrategy` StreamK, plus DataParallel in the gfx1250 generic space). `False` keeps ordinary one-workgroup-per-tile kernels (`TileProcessingStrategy: None`) |
| `backend` | `"ductile"` or `"tensile"` (default: `"ductile"`; CLI `--backend` overrides). |
| `search_space` | `"heuristic"`, `"generic"`, or `"subtile"` (default: auto from `backend` — `generic` for ductile, `heuristic` for tensile — and `subtile` for MX GEMMs on gfx950). Subtile uses UseSubtileImpl=1 variants with MI16x16-base only, persistent kernels, CMS off (gfx950 only). Every StreamK/DataParallel x XCC -1/1/2/4/8 pair is searched as one `execution_policy` group (the XCC values of a strategy share a kernel). MX subtile also searches odd MIWaveTile (MXFP8 only; FP4/FP6 stay even) and LocalSplitU 1/2/4 (MX DepthU a multiple of 2*MatrixInstK*LSU, NumThreads divisible by MT0, MT0*MT1 divisible by NumThreads). Tiles over 256 fp32 accumulators per thread (MT0*MT1*LSU/NumThreads) are dropped, a heuristic guard against TL's fatal PostLoopStoreInNll VGPR-cap error. DepthU 1024 is searched for every LSU, and DepthU 128 only for the MXFP8 TN dual-period case (MI16x16, a wave tile of at least 3, LSU 1), which pins PrefetchGlobalRead 2 on its MI group. PrefetchLocalRead is searched as 1, 2 and 3 (0 repeats 1 in the subtile scheduler); an MI group TL cannot read ahead for (not MXFP8 TN, dual-period, multi-DU, i.e. a macro tile wider than half the DepthU) pins 1, and one with fewer than three loop iterations per LSU group is split into a PLR 1 group and a PLR 2 group (a list-valued group entry would expand in Ductile and no longer match the per-group cost weights). PrefetchGlobalRead 3 (three LDS buffers) is searched only as extra single-valued groups next to each eligible MI group, each keeping the cost weight of its base group: MXFP8 TN, not dual-period, not multi-DU, and `3*(MT0+MT1)*DepthU` bytes fit in the 160 KiB of LDS (a lower bound on TL's real usage, so never stricter than TL); the global PrefetchGlobalRead fork stays 0/1/2. With `DIRECT_STORE_EPILOGUE` each eligible MI group also gets a `DirectStoreEpilogue: true` twin (see that key), and with `DIRECT_TO_VGPR_A` a `DirectToVgprA: true` twin (see that key). The fork ranges cover the values used by the shipped gfx950 MXFP8 subtile logic (checked by a unit test; a shipped PrefetchLocalRead 0 counts as 1). DirectToLds is fixed to 1 and GlobalReadVectorWidth is auto. For full fork ranges with `backend: tensile`, set `search_space: generic`. |
| `MACROTILE_OPT` | Origami macro-tile tuning. Works with the Ductile backend, or with `backend: tensile` when `SIZE_OPTION: 0` (explicit `Sizes:` list); the tensile path emits `Backend: Tensile` and TensileLite enumerates the pinned fork space exhaustively. |
| `MT_DU` | Fixed `[MT0, MT1, DU]` when `MACROTILE_OPT` |
| `ONE_SIZE_PER_CONFIG` | One size per output config file |
| `CMS` / `CMS_PRIORITY` | CMS optimization / tile priority (defaults **on** for `gfx950`, **off** for gfx942 family) |
| `MI_FILTER` | MI filtering: `0` none, `1` moderate, `2` aggressive. The subtile search space skips the wave-count and `GlobalSplitU`-granularity rules (the ones that prune 1- and 2-wave groups, and the level-2 granularity filter), because subtile never uses `GlobalSplitU` |
| `EPILOGUES` | Include epilogues (default `True`). `False` comments out bias, activation, ScaleAlphaVec and ScaleAB in the ProblemType (`UseBeta` stays `True`) and benchmarks with beta 0. With `--tune` the merged libraries then keep the epilogue-off ProblemType and names, and sizes where the shipped kernel wins are left out of `full_libs`: use the tuned library together with the shipped one, since epilogue-off kernels are only selected by calls without bias, activation and scale-alpha vector. The family is additive: the reference is the shipped kernel timed on a plain launch (the benchmark file has no bias), and a size that does not beat it by `--up_thr`, or has no reference solution, is left out of `full_libs` and `final_libs` and falls through to the shipped library. Benchmark the reference on a library built from the shipped logic with `--custom-lib-src` (see `PLAIN_LAUNCH`) |
| `FINAL_RETIME` | Re-time each tuned subtile winner at every `TileProcessingStrategy` / `WorkGroupMappingXCC` pair and keep the fastest (default `True`). Only effective in the subtile search space; used by `geko --tune`, see the geko README |
| `GSU_PER_MI` | `True` gives each MI group the `GlobalSplitU` MIDesign picks for it (the smallest GSU that fills the CUs), with or without `StreamK`. `False` (default) leaves the gfx1250 generic space on one `GlobalSplitU: [-1]`, which Tensile resolves at run time |
| `DIRECT_STORE_EPILOGUE` | `True` adds a twin of every eligible MI group that is identical but sets `DirectStoreEpilogue: true` (the base group keeps TensileLite's default `False`), right after its base group and with its cost weight. Only effective in the subtile search space. Eligible groups are gfx950 (any variant) MXFP8 (F8 inputs with MX blocks) with a bf16 `DestDataType`, fp32 compute, LocalSplitU 1, and no `GlobalSplitU` in the group (a group carries one under `GSU_PER_MI`, or without `StreamK`). Everything else is left to TensileLite, including PostLoopStoreInNll and the epilogue options: it rejects what does not fit, for example a twin whose kernel keeps `PostLoopStoreInNll` (`PrefetchGlobalRead` 2 on a small tile), which costs build time only. This also covers the `StreamK` entries of the `execution_policy` group, which are crossed with the twins and rejected by TensileLite; the final re-time only builds `DataParallel` variants for a twin winner. Default `False`, which leaves the output unchanged |
| `PLAIN_LAUNCH` | `True` also sets `PlainLaunch: true` on every `DirectStoreEpilogue` twin (see `DIRECT_STORE_EPILOGUE`), in the same group, so the number of groups does not change; without `DIRECT_STORE_EPILOGUE` there is no twin and it has no effect. It is for an additive family of plain launches, tuned with `EPILOGUES: false`. `PlainLaunch` is only valid with a plain problem type, `UseSubtileImpl`, `DirectStoreEpilogue`, persistent `DataParallel` with a fused tile map, `GlobalSplitU` 0 and non-grouped `StridedBatched`; TensileLite rejects what does not fit. It derives `BatchSizeEqual=1`, so the config is rejected before any GPU work unless `EPILOGUES` is false, `DIRECT_STORE_EPILOGUE` is true and every size has batch 1. Default `False`, which leaves the output unchanged |
| `DIRECT_TO_VGPR_A` | `True` adds a twin of every eligible MI group that is identical but sets `DirectToVgprA: true` (the base group keeps TensileLite's default `False`), right after its base group (and after its `DirectStoreEpilogue` twin) and with its cost weight. Only effective in the subtile search space. Eligible groups are gfx950 (any variant) MXFP8 (F8 inputs with MX blocks) TN problems with a swizzled A (`SWIZZLE_A`), the 16x16x128 instruction, a power-of-two number of M waves, LocalSplitU 1, and a DepthU of 256, 512 or 1024 that is neither dual-period nor multi-DU. Everything else is left to TensileLite, which rejects what does not fit (PrefetchGlobalRead 0, StreamK work assignments other than the static grid, GlobalSplitU, PrefetchAcrossPersistent, AssertSummationElementMultiple); a candidate whose A register sets exceed the VGPR budget is dropped by the tuning build. The twins are independent of `DIRECT_STORE_EPILOGUE`: no group sets both, so with both keys on each group has up to two twins. The flat `DirectToVgprA` fork parameter is written (as `[False]`) only when at least one twin exists. Default `False`, which leaves the output unchanged |
| `DATA_INIT` | Map of Tensile `DataInitType*` / `DataInitSeed` overrides for the emitted `GlobalParameters`, e.g. `{DataInitTypeC: 3, DataInitTypeD: 2, DataInitSeed: 0}` to initialise buffers like a hand-written Tensile config. Default: none (A/B/C/D TrigSin/TrigCos, seed 1) |
| `ROTATING_BUFFER` | Size in MB of the TensileLite rotating buffer, an integer in 0..2047 (0 disables it). Default: automatic, 1024 MB, except that `search_space: subtile` uses 0 when a size's tensors (A, B, C, D, MX scales) do not fit in 1024 MB; set it to override |
| `MX` | `True` = MX block scaling on the arch's default block (32) with E8 scales. `F4` is always MX; only `F4` and `F8` take MX |
| `MX_BLOCK` | MX block size, 16 or 32; setting it turns MX on. `0` forces plain non-MX, which `F4` and `MX: True` reject. MXFP8 is `F8` with 32, NVFP4 is `F4` with 16 |
| `MX_SCALE_TYPE` | MX scale dtype: `E8` (E8M0, default), `F8` (E4M3, for NVFP4) or `E5M3` |
| `SWIZZLE_A` / `SWIZZLE_B` | `True` tunes a pre-shuffled (swizzled) A / B operand (`SwizzleTensorA` / `SwizzleTensorB`). MXFP8 on gfx950 only; `SWIZZLE_A` needs `TRANSA: T`, `SWIZZLE_B` needs `TRANSB: N`, and every size needs `K % 128 == 0` and `M % 16 == 0` (A) / `N % 16 == 0` (B). Swizzled GEMMs use `search_space: subtile`, the default for them (default: `False`) |
| `MX_A_2D` | `True` = A has one E8 scale per 32x32 block (hipBLASLt scale mode 1020, B stays 1001); emitted as `MXBlockA: [32, 32]`. gfx950 `F8` TN only; turns MX on. Output files are tagged `MXAE8B32x32_MXBE8B32` |
| `LIBRARY_TYPE` | gfx1250 only. `"OOB"` (default), with StreamK, hands WGM / StaggerU to origami; `"Equality"` searches them. For MX, OOB keeps `UseScaleAlphaVec` and Equality drops it, as the hipBLASLt MX libraries of each kind do |
| `CLUSTER` | `0` = all-in-one, `1` = cluster by top MI |
| `AUTO_POP_SIZE` | Ductile only. `False` emits `auto_pop_size: False`, keeping the GA from resizing `pop_size` from the search-space cardinalities. Default `True` (key not emitted) |

With `SIZE_OPTION: 2`, each log row's `scaleA` / `scaleB` gives its MX format. The MX keys apply to the log's `F4` / `F8` rows that carry none, and must agree with the rows that do. `SWIZZLE_A` / `SWIZZLE_B` do not apply there; a log row's `swizzleA` / `swizzleB` gives its swizzled operands. Output files of an MX format the data type does not imply are tagged with it, e.g. `F8BS_MXE8B32_TN_0.yaml` (MXFP8) or `F4BS_MXF8B16_TN_0.yaml` (NVFP4), and swizzled operands add `_STA` / `_STB`, e.g. `F8BS_MXE8B32_TN_STA_0.yaml`.

With `--tune` (the `geko` CLI), this file supplies the GEMM problems, each with its MX format (`MX`, `MX_BLOCK`, `MX_SCALE_TYPE`, `MX_A_2D`) and swizzled operands (`SWIZZLE_A`, `SWIZZLE_B`), and the keys in `LIST_FORWARDED_KEYS` in [`constants.py`](constants.py) (`StreamK`, `LIBRARY_TYPE`, `MACROTILE_OPT`, `MT_DU`, `ONE_SIZE_PER_CONFIG`, `MI_FILTER`, `EPILOGUES`, `FINAL_RETIME`, `GSU_PER_MI`, `DIRECT_STORE_EPILOGUE`, `PLAIN_LAUNCH`, `DIRECT_TO_VGPR_A`, `DATA_INIT`, `ROTATING_BUFFER`, `CLUSTER`, `DUCTILE_VALIDATION_PROFILE`, `AUTO_POP_SIZE`); architecture, backend and search space come from the command line, and other keys are ignored. `scripts/config_generator.py --config` applies every key.

### Environment variable override

Selected config values can be overridden from the shell environment at runtime.
The allowlist is defined by `ENV_UPDATABLE_KEYS` in [`constants.py`](constants.py),
and each environment variable name must match the config key exactly.

Current keys (from `ENV_UPDATABLE_KEYS`):

- `StreamK`
- `MI_FILTER`
- `DUCTILE_VALIDATION_PROFILE`
- `AUTO_POP_SIZE`

Example (force `MI_FILTER` to `0` for one run):

```bash
MI_FILTER=0 python3 scripts/config_generator.py --hipblaslt /path/to/hipBLASLt --config geko/config_generator/config.yaml
```

### Other behavior

- **`MAX_NUM_KERNELS_PER_CONFIG`:** With heuristic search space, caps merged kernels per file (default in `constants.py`; overridable in YAML). With generic search space it is set to effectively unlimited (`sys.maxsize`).
- **`load_prepared_config`** / **`_prepare_config`** ([`load_input_config.py`](load_input_config.py)): if `MACROTILE_OPT` is false, `MT_DU` is cleared to `None`. `MACROTILE_OPT` with a non-Ductile backend is supported for `SIZE_OPTION: 0` only (explicit `Sizes:` list); attempting it with `SIZE_OPTION: 1` raises `NotImplementedError`. The post-processor's `_apply_mt_du` runs regardless of backend.
- **`get_sizes`** ([`sizes.py`](sizes.py)): `SIZE_OPTION=1` (grid) with `MACROTILE_OPT` and the Ductile backend raises `NotImplementedError`.
- **`BUILD_DIR`:** Optional; passed to `geko.utils.build_tensilelite_client` from [`scripts/config_generator.py`](../../scripts/config_generator.py) when generating shell scripts.

---

## Pipeline (high level)

Order matches [`config_generator.run`](config_generator.py):

1. **`load_prepared_config`** — load YAML, `_prepare_config` (defaults, ARCH overrides, validate, arch hardware defaults).
2. **`get_sizes`** — resolve `[M, N, B, K]` list (deduplicated).
3. **`MIDesign`**, **`get_optimization_params`**, **`get_post_processor`** — per-run instances from config.
4. **Per size:** **`generate_fork_params`** — MI groups from `MIDesign`, non-MI params/groups from optimization profile, optional post-processing, then `Groups` assembled ([`fork_param_generator.py`](fork_param_generator.py)); build **`ConfigEntry`**.
5. **`do_cluster`** / **`do_merge`** — group sizes and merge fork params; respect kernel cap for heuristic search space.
6. **`geko.utils.build_tensilelite_client`** — when shell scripts are enabled, ensure prebuilt TensileLite client path for generated `.sh` files.
7. **`ConfigSectionGenerator.build_config`** + **`EntityOutputWriter.write_entity_files_only`** / **`append_aggregate_metadata`** — one output bundle per merged entry.

```mermaid
flowchart LR
  yaml[YAML] --> prep[_prepare_config]
  prep --> sizes[get_sizes]
  sizes --> fork[generate_fork_params]
  fork --> cluster[cluster_merge]
  cluster --> write[write_outputs]
```

---

## Design

### Module responsibilities

| Area | Role |
|------|------|
| [`load_input_config.py`](load_input_config.py) | Single place for loaded + normalized config dict |
| [`sizes.py`](sizes.py) | Size list vs grid sources |
| [`mi_designer.py`](mi_designer.py) | MI / macro-tile exploration for each size |
| [`fork_params/`](fork_params/) | Per-`ARCH` (and generic vs heuristic) parameter and post-process implementations |
| [`fork_param_generator.py`](fork_param_generator.py) | Combines MI design, optimization params, post-processor |
| [`cluster_sizes.py`](cluster_sizes.py), [`config_merger.py`](config_merger.py) | Clustering and merging fork params under kernel limits |
| [`config_sections_generator.py`](config_sections_generator.py), [`output_writer.py`](output_writer.py) | Final YAML / scripts / logs |

### Core types ([`shared_utils.py`](shared_utils.py))

- **`ForkParameter`** — Named fork axis: value list, optional comment, `active` flag.
- **`GroupDimension`** — List of MI/param bundles that vary together in TensileLite `Groups`.
- **`ConfigEntry`** — One logical output config: sizes, merged `fork_params`, kernel count, MI counts per size.

### Registries

[`fork_params/__init__.py`](fork_params/__init__.py) picks heuristic vs generic classes from `config['ARCH']` and `config['search_space']`. There is no generic fallback: an unregistered `ARCH` fails at optimization-param lookup (post-processor registry can return `None` only when the key is missing—generation still requires a registered optimization profile).
