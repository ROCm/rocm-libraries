# Environment Variable Reference

Environment variables read by the CK DSL, its C++ engine, the hipDNN provider,
and the tooling, plus external compiler-runtime settings that affect rocKE.
The **core** flags are the ones most users need; other sections cover build/CI,
integration, external runtime settings, and experimental kernel-development knobs.
For setup and the most common flags in context, see
[`../development/setup_guide.md`](../development/setup_guide.md).

> Set on Linux with `export NAME=value`; on Windows with `set NAME=value`.

## Core engine

| Variable | Values (default) | Purpose |
|---|---|---|
| `ROCKE_BACKEND` | `cpp` \| `python` \| `both` (**cpp**) | Which engine lowers Python-authored kernels. `cpp` = C++ engine (auto-falls back to Python if no shared `librocke` is found); `python` = native lowerer; `both` = run both and assert byte-identical (the differential check). |
| `ROCKE_LLVM_FLAVOR` | `llvm20` \| `llvm22` \| `llvm23` \| `llvm24` (auto) | Select a qualified compiler lane for emitted LLVM IR. AUTO loads COMGR, queries its compiler, and maps LLVM <=20 to `llvm20`, 21/22 to `llvm22`, 23 to `llvm23`, and 24 to `llvm24`. A newer compiler or unavailable evidence raises instead of silently inheriting the latest lane. Explicit selection supports offline emission but does not bypass runtime compiler validation. LLVM24 retains LLVM23's datalayout and target-op surface but uses addrspace(15) for named-barrier pointer declarations and calls. |
| `ROCKE_CPP_STRICT` | `1` (unset) | Make `cpp` backend **raise** instead of silently falling back to Python when the C++ engine cannot lower a kernel or is not found. |
| `ROCKE_ONLINE_LIB` | path \| `none` (unset) | The shared engine (`librocke`) the `cpp` backend and the portable-IR tooling load; a named path that does not exist is an error. Unset: the one installed beside the `rocke` package. `none`: no shared engine. The name is historical (it began as the portable-IR library). |
| `ROCKE_ARCH_DOMAIN` | `error` \| `warn` \| `off` (**warn**) | What both engines do when a kernel demands an intrinsic the committed arch-domain table (`python/rocke/core/arch/data/intrinsic_arch_domain.<flavor>.json`) says the target cannot lower. Each qualified lane has its own measured column; the LLVM24 column was produced by its matching compiler toolchain. `error` refuses the lowering with `ArchDomainError` unless the cell is waived in `arch_domain_waivers.json`; `warn` reports it as `ArchDomainWarning` and keeps lowering; `off` skips the lookup. Case and surrounding whitespace are ignored; any other value raises. The C++ engine reads it too, and refuses in `error` mode with the same message. See [`../../../TESTING.md`](../../../TESTING.md), the arch-domain gate. |
| `ROCKE_DEBUG` | `1` (unset) | Verbose engine diagnostics during build/lowering. |
| `ROCKE_DEBUG_LOC` | `1` (unset) | Record the Python call stack behind every op while the kernel builds, and lower it to DWARF inlining scopes, so an ATT trace maps instructions back to the source that authored them. Off by default for two reasons: it costs a stack walk per op (material on sweeps that build thousands of kernels), and populating `op.loc` **changes the emitted `.ll` bytes**, so the byte-identity gate and the IR goldens run without it. The added metadata does not change the generated ISA, so a trace captured with it on is still representative. `IRBuilder(capture_loc=True)` is the per-builder equivalent. Set it on the process that **builds** the kernel, not on the compiler; [`capture_wavescope_trace.py`](../optimization/utilities/tools/wavescope/capture_wavescope_trace.py) does that and the rest of the capture in one command. The same DWARF is what lets `rocgdb` name the authoring line behind a memory fault — see [`../development/debugging_rocgdb.md`](../development/debugging_rocgdb.md). |
| `ROCKE_TIME` | `1` (unset) | Print phase timings for the build/lower/compile pipeline. |
| `ROCKE_USE_SUDO` | `1` (unset) | Benchmark/sweep harness launches kernels via `sudo -n -E` (for boxes where the user lacks GPU device-group access). |

## GEMM dispatch

| Variable | Values (default) | Purpose |
|---|---|---|
| `ROCKE_GEMM_SPLIT_K` | `auto` \| `off` \| `<n>` (**auto**) | Split-K degree for CDNA UniversalGemm dispatch. `auto` runs the selection heuristic (engages split-K only for skinny / tall-N decode shapes whose grid leaves the CU-rich device idle; `1` for shapes that already fill it, keeping the default/square path byte-identical). `off` (or `0`/`1`) forces split-K disabled. `<n>` (>= 2) forces that degree, snapped down to the largest factor that evenly slices K. When engaged, the dispatcher launches a `(N_tiles, M_tiles, split_k)` grid and the caller must zero-init an f32 `[M, N]` workspace before launch and cast it back to the output dtype after. |
| `ROCKE_GEMM_DTL_ADMIT` | `auto` \| `rule` \| `cost_model` \| `fills_device` \| `always` \| `never` (**auto**) | Admission policy of the 256x256 DTL ping-pong GEMM dispatch candidate (`cdna_dtl_pingpong_256x256`, gfx942 / gfx950; on gfx950 it dispatches the alias-scoped two-stage ring body). `auto` uses the threshold rule calibrated for the (arch, dtype) where one exists (gfx950: admit iff `K >= k_hi` or `K >= k_lo` with at least `t_min` 256x256 output tiles) and the per-CU wave-efficiency cost model otherwise (gfx942); `rule` / `cost_model` force one of the two (`rule` rejects where no rule is calibrated); neither admits it where the default candidate would engage split-K. `fills_device` admits it when its 256x256 output-tile grid covers every CU; `always` / `never` force the choice. Operand-range guards (DTL buffer range, i32 element offsets) apply under every policy. An unknown value raises. |
| `ROCKE_GEMM_RILV_BODY` | `tuned` \| `asm_loop` \| `sia` \| `base` (**tuned**) | Row-interleave body the gfx950 GEMM dispatcher builds for the aligned / short-K / ragged row-interleave classes (`dispatch/gemm/common.py` `rilv_body`). `tuned` is the dispatched body (hb_sched slot schedule + its DTL-issue and instruction-economy levers); the others are retained alternatives (hand-ordered asm loop, the sia schedule on the long-K class for bf16, the base row-interleave body). Changes only which kernel is selected, never validity. An unknown value raises. |
| `ROCKE_GEMM_RILV_HB_LOOP` | `ir` \| `asm_loop` (**ir**) | K-tile emission of the `tuned` row-interleave body (`rilv_hb_loop`): `ir` through the IR scheduler, `asm_loop` as the hand-ordered Tensile-order loop table (retained alternative, default off). An unknown value raises. |
| `ROCKE_GEMM_SELECTOR` | `0` \| `1` (unset) | Learned GEMM selector (`dispatch/gemm/selector.py`): re-ranks the rule pick of an RCR request among the registered, neighbour, library and gemm_skinny candidates with the arch's `gemm_rcr_<arch>` model. `0` / `off` / `false` / `no` turns it off (the rule-based pick), and turns the native selector off too; `1` / `on` / `true` / `yes` turns it on wherever a model ships. Unset (or any other value): the model sidecar's `default_on` decides (on for gfx950, off for gfx942), and an arch without a model keeps the rule pick. Case and surrounding whitespace are ignored. |
| `ROCKE_GEMM_SELECTOR_NATIVE` | `0` \| `1` (unset) | The native (NN / TN / TT) selector, ranked by the `gemm_native_<arch>` model. Ignored when `ROCKE_GEMM_SELECTOR` turns the selector off; else `0` / `off` / `false` / `no` keeps the rule order for non-RCR requests and `1` / `on` / `true` / `yes` turns it on wherever a native model ships. Unset (or any other value): the native sidecar's `default_on` (on for gfx950, off for gfx942). |
| `ROCKE_GEMM_SELECTOR_MODEL_DIR` | path (unset) | Directory the selector loads its `gemm_rcr_<arch>` / `gemm_native_<arch>` models and guard bags from. Unset or empty: `python/rocke/dispatch/gemm/selector_models/`. The model files there are DVC-tracked: a missing one turns that selector off with a one-time warning naming the `dvc pull` command (see `ROCKE_REQUIRE_DVC_DATA`). |
| `ROCKE_GEMM_SKINNY_SELECT` | `0` \| `1` (unset) | Learned gemm_skinny configuration choice (`dispatch/gemm/skinny_select.py`): replaces the skinny table plan with a configuration the `skinny_cfg_<arch>` model and every guard bag predict faster by the margin. `0` / `off` / `false` / `no` keeps the table plan; `1` / `on` / `true` / `yes` forces it on. Unset (or any other value): `SKINNY_SELECT` (on). It applies on gfx950 and gfx942 only either way. |
| `ROCKE_GEMM_SKINNY_MODEL_DIR` | path (unset) | Directory the gemm_skinny configuration choice loads its `skinny_cfg_<arch>.meta.json` sidecar and the models it names from. Unset or empty: `python/rocke/dispatch/gemm/selector_models/`. A directory without the arch's sidecar means no model (the table plan); a model file the sidecar names that is not there keeps the table plan with a one-time warning naming the `dvc pull` command (see `ROCKE_REQUIRE_DVC_DATA`). |
| `ROCKE_REQUIRE_DVC_DATA` | `0` \| `1` (unset) | What the GEMM dispatcher does when DVC-tracked data was not pulled (`dvc pull`): the gemm_skinny configuration tables (`skinny_table.json`, `skinny_native_table.json`), the selector models, the gemm_skinny configuration models, gfx942's g5 plan and g5 native models. `1` / `on` / `true` / `yes`: raise the `FileNotFoundError` that names the `dvc pull` command. Unset (or `0` / `off` / `false` / `no`, or any other value): warn once per missing file (`RuntimeWarning`) and leave out what needs it -- every gemm_skinny candidate refuses without the tables, a selector without its model keeps the rule pick, gemm_skinny without its configuration model keeps the table plan, the g5 plans are ranked analytically without the plan model and the g5 native forms keep the rule order without theirs. The engine build's CMake option of the same name does the same for the C++ gemm_skinny tables. |

## Convolution benchmark

| Variable | Values (default) | Purpose |
|---|---|---|
| `ROCKE_CONV_SPLIT_K` | `auto` \| `off` \| `<n>` (**auto**) | Read by `library/benchmarks/common/benchmark_implicit_gemm_conv.py` only: forces the split-K degree of implicit-GEMM conv wgrad/dgrad combos that ask for auto (`--split-k -1`, and the resolver's degree in a sweep). The benchmark passes it to `kernels.common.conv_split_k.resolve_conv_split_k` as the explicit `override` argument; the resolver, dispatch and the kernel builders read no environment. `auto` uses the split-K cost model (`library/kernels/conv/split_k_planner.py`) on arches that have one and the CK-formula heuristic (`select_split_k_wgrad`, same module as the resolver) elsewhere. `off` (or `0`/`1`) forces no split. `<n>` (>= 2) forces that degree, held to what the kernel can build (gridDim.z budget, reduction availability, and at most 128 for the packed bf16/fp16 atomic -- wgrad moves above that to the f32 workspace when it can); any other value is an error. An explicit `--split-k` degree is never overridden. Forward conv has no split-K path. |

## hipDNN provider

| Variable | Values (default) | Purpose |
|---|---|---|
| `ROCKE_C_JIT` | `1` (unset) | Provider generates kernels from C source at runtime (C-JIT) instead of loading prebuilt HSACOs. |
| `ROCKE_PROVIDER_C_JIT` | CMake `ON`/`OFF` (**ON**) | Build-time switch compiling the provider's C-JIT path. Pair with `-DROCKE_LIB=<librocke_core.a>` (or build the engine fresh). Runtime use still requires `ROCKE_C_JIT=1`. |
| `HIPDNN_ENABLE_SDPA` | CMake `ON`/`OFF` (**OFF**) | Build-time hipDNN option. **REQUIRED (ON) for any SDPA/attention graph** — the SDPA frontend is `#ifdef`-compiled-out otherwise. The hipDNN SDK at `HIPDNN_ROOT` AND the provider must BOTH be built with it, or the SDPA plan silently DECLINEs. |
| `ROCKE_ALLOW_ENGINE_MISMATCH` | `1` (unset) | Downgrade the engine build-id freshness check from a hard error to a warning on a stale/mismatched kernel bundle (default: fail loudly). |
| `ROCKE_KERNEL_LIB_PATH` | path (unset) | Directory of the prebuilt HSACO kernel bundle the provider loads (Fast mode); leave empty to force C-JIT. |
| `ROCKE_ML_MODEL_DIR` | path (unset) | Directory of the ML heuristic models used for kernel selection. |
| `HIPDNN_PLUGIN_PATH` | path (unset) | Where hipDNN locates the rocke-provider plugin. |

## Tooling, CI & remote

| Variable | Purpose |
|---|---|
| `ROCKE_PARITY_BUILD` / `ROCKE_PARITY_EMIT` | The binding-parity harness's `.so` dir and prebuilt-emitter dir — **must be the same fresh build** (mixing reports false mismatches). |
| `ROCKE_PARITY_ALLOW_STALE` | Allow the parity harness to run with a build-id mismatch (debug only). |
| `ROCKE_CI_RUN_DIR` | Out-of-tree directory for local/cluster CI runs (keeps build products off the source tree). |
| `ROCKE_EXPLICIT_GATE_RUN` / `ROCKE_EXPLICIT_GATE_PARTIAL` | Internal explicit-gate launcher contract. The source runner and installed CTest entries set these to attest that a non-discovered gate was selected intentionally and whether it is a focused diagnostic rather than a complete verdict. Do not set them to make an ordinary pytest invocation report complete coverage. |
| `ROCKE_EXPLICIT_GATE_PREFLIGHT` / `ROCKE_EXPLICIT_GATE_SENTINEL` | Internal explicit-gate process contract. Preflight uses the first only in its isolated probe; the launcher supplies the second as a temporary pytest-session attestation path. They are not user-facing gate selectors. |
| `ROCKE_COUNTED_ISA_OPTIONAL` | Internal counted-compiler gate policy: `1` turns a preflight failure (a toolchain query that fails, a comgr without a gate arch, no `llvm-objdump`) into a skip (exit 77) that a developer run reports as `INCOMPLETE`; installed required coverage sets `0`. A compiler other than the gate's reference toolchain skips either way, until AICK-3320. |
| `ROCKE_ISA_INSPECT_PROBE` | Explicit path to the staged ISA inspection helper used by installed counted-compiler tests. CTest supplies it so relocated tests do not reach back into the source tree. |
| `ROCKE_ROOT` | Override the detected repository root. |
| `ROCKE_REMOTE_HOST` / `ROCKE_REMOTE_USER` / `ROCKE_REMOTE_KEY` / `ROCKE_REMOTE_STAGE` | Multi-arch remote-test orchestrator: SSH host/user/key and the staging dir. |
| `ROCKE_SLURM_EXTRA` | Extra SLURM flags appended by the multi-arch submitter. |
| `ROCKE_DOCKER_IMAGE` / `ROCKE_DOCKER_EXTRA_FLAGS` | Container image and extra flags for containerized runs. |
| `ROCM_PATH` | ROCm install prefix override (when not `/opt/rocm`). |
| `LLVM_OBJDUMP` / `LLVM_READELF` | Paths to the LLVM tools the ISA/resource probes shell out to. |

## Asset locators

`rocke.assets` finds the trees outside the `rocke` package through these
overrides. The installed test payload sets them
(`rocke.tests.staged_payload.point_locators_at_staged_payload`) because it has
no source checkout; a developer working in a checkout rarely needs them.

| Variable | Overrides (default) |
|---|---|
| `ROCKE_PLATFORM_ROOT` | `platform_root()`: the `rocke/platform` source root (the checkout's `platform/`). |
| `ROCKE_LIBRARY_ROOT` | `library_root()`: the `rocke/library` source root (`platform/../library`). |
| `ROCKE_DSL_DOCS` | `dsl_docs_dir()`: the `dsl_docs` tree (`platform/dsl_docs`). |
| `ROCKE_PLATFORM_TOOLS_DIR` | `platform_tools_dir()`: the platform `tools` tree (`platform/tools`). |
| `ROCKE_PLATFORM_INSTANCES_DIR` | `platform_instances_dir()`: the platform instance-test tree, home of the IR parity harness (`platform/tests/instances`). |
| `ROCKE_PLATFORM_PARITY_DIR` | `platform_parity_dir()`: the parity-emitter tree, home of `_emit_common.py` (the `parity` directory of `platform_instances_dir()`). |

## External compiler runtime

These settings are consumed by COMGR or supporting runtime components, rather
than parsed as rocKE options. Their defaults and availability are determined by
the loaded COMGR/toolchain version and the operating system.

| Variable | Values / purpose |
|---|---|
| `AMD_COMGR_CACHE_DIR` | Path to COMGR's persistent compilation cache. On clusters with NFS-backed home directories, select a writable node-local directory to avoid synchronous cache metadata access over NFS. |
| `AMD_COMGR_CACHE` | Set to `0` to disable COMGR caching for diagnosis. Repeated compilations then lose persistent cache hits; prefer relocating the cache to node-local storage for normal use. |
| `TMPDIR` | On Unix-like systems, selects the temporary-file directory for components that honor it. Use a writable node-local directory for compilation jobs. This does not relocate the persistent COMGR cache. |

Create the cache and temporary directories before launching the compilation
process, and set these variables in the environment inherited by its workers.
Workers on the same node can share the job's COMGR cache to retain cache reuse.
A fresh job-local cache starts without entries from previous jobs; choose its
lifetime according to the desired reuse and the site's scratch-storage policy.

COMGR also reads ROCm/HIP metadata and toolchain inputs. If those paths are on
NFS, relocating the cache alone may leave filesystem stalls. When using a
locally staged ROCm installation, point `ROCM_PATH` and `HIP_PATH` at that
installation and ensure the loaded COMGR library, compiler inputs, temporary
files, and outputs use the intended local paths. Disabling the COMGR cache does
not disable these other filesystem accesses.

## Case-study-specific flags

Some flags are specific to one example/case study and are documented there, not
here: the `ATOM_USE_DSL_GEMM` / `ATOM_USE_DSL_ATTENTION` / `ATOM_DSL_GEMM_MAX_M`
/ `ATOM_DSL_GEMM_DEBUG` torch.compile-routing flags live in
`examples/gfx950/qwen3_30b_a3b/README.md`, and `AITER_PATH` (an external-baseline
checkout) is documented in the example READMEs that use it (e.g.
`library/builders/gfx950/attention/README.md`, `examples/gfx950/moe/README.md`).

## Experimental kernel-development knobs (off by default)

These tune or diagnose specific kernel paths. **Leave unset** unless you are
working on that path; they are read at the relevant builder/instance and several
are diagnostics that intentionally change emission. None affect the default build.

| Family | Variables | Area |
|---|---|---|
| MoE / preshuffle | `ROCKE_PRESHUFFLE_W_DOWN`, `ROCKE_PRESHUFFLE_W_GATE_UP_PACKED`, `ROCKE_PRESHUFFLE_W_GATE_UP_INTERLEAVED`, `ROCKE_ACTIVE_TILE_SKIP_GEMMS` | MoE weight layout / active-tile-skip |
| FP8 MoE mega-kernel | `ROCKE_FP8_AGPR_MFMA_DOWN`, `ROCKE_FP8_MFMA_CLUSTER`, `ROCKE_FP8_MFMA_NOP`, `ROCKE_FP8_SCHED`, `ROCKE_FP8_XCD`, `ROCKE_FP8_X_DTLA` | FP8 MoE scheduling / MFMA experiments |
| matmul-nbits | `ROCKE_NBITS_DEBUG` | quantized-GEMM diagnostics |
| Warp-specialized pipeline | `CK_WSP3_ASYNC`, `CK_WSP3_DEPTH`, `CK_WSP3_DRAIN`, `CK_WSP3_SCHED` | producer/consumer GEMM pipeline params |
| Swizzle study | `CK_SWZ_L`, `CK_SWZ_R`, `CK_SWZ_W` | LDS swizzle levels (left/right/write) |
| Attention | `ROCKE_ATTENTION_COMPILE_BACKEND`, `ROCKE_ATTENTION_AGPR_ALLOC_ZERO` | attention compile backend / AGPR alloc |
| gfx942 attention tuning | `HIPDNN_GFX942_NUM_WARPS`, `HIPDNN_GFX942_WAVES_PER_EU`, `HIPDNN_GFX942_IGLP`, `HIPDNN_GFX942_Q_DIRECT`, `HIPDNN_GFX942_Q_MAJOR_GRID`, `HIPDNN_GFX942_K_LDSSEQ`, `HIPDNN_GFX942_K_SLICED_RING`, `HIPDNN_GFX942_KV_CACHE_POLICY`, `HIPDNN_GFX942_GLOBAL_LOAD_LDS_K`, `HIPDNN_GFX942_SWIZZLE_VLDS`, `HIPDNN_GFX942_FLASH_WIDE`, `HIPDNN_GFX942_3D_WKV` | experimental gfx942 FMHA levers; `HIPDNN_GFX942_3D_WKV` is the exception, an off switch for a default-on lever: `=0` turns off the gfx942 3D wide K/V feed (on by default for fp16/bf16 K/V up to head size 128, decode or not) and with it the default K/V LDS swizzle and wave page-id window at head size 64 and 128 |
| gfx942 V-transpose-store diagnostics | `HIPDNN_GFX942_CFV`, `HIPDNN_GFX942_CFV_CK_VLDS`, `HIPDNN_GFX942_CFV_SCALAR_READ`, `HIPDNN_GFX942_CFV_STORE`, `HIPDNN_GFX942_CFV_STORE_PREZERO`, `HIPDNN_GFX942_CFV_STORE_SCALAR_LOAD`, `HIPDNN_GFX942_CFV_STORE_SCATTER`, `HIPDNN_GFX942_CFV_STORE_SEPOFF`, `HIPDNN_GFX942_CFV_STORE_SPLIT` | gfx942 cfv-store debug toggles (some intentionally change emission) |

For an unlisted variable, check its reader and documentation before assuming its
default or stability. It may be an internal experimental knob or a setting owned
by an external library or tool.

### Compiler detection and provenance

Compiler version information comes from the loaded binary. Distribution layout
and release metadata describe packaging; they are not compiler-version inputs.
Existing discovery rules still locate candidate libraries.

```mermaid
flowchart TD
    A[Existing library discovery] --> B[Load COMGR]
    B --> C{LLVMGetVersion available?}
    C -->|Yes| D[Query LLVM version through the COMGR handle]
    C -->|No| E[Preprocess Clang version macros through COMGR]
    D --> F[Compiler version and provenance]
    E --> F
    F --> G[Map version to an emission flavor]
    F --> H[Check runtime IR compatibility]
```

The query uses `LLVMGetVersion` from COMGR or its loaded dependencies. When LLVM
symbols are hidden, it preprocesses Clang's built-in version macros through the
same COMGR. The latter supports static LLVM builds (see
[COMGR_STATIC_LLVM](https://github.com/ROCm/llvm-project/commit/772c38832056cb31d9fcbfdbe6c799af97f22d7f)).
Neither path launches a compiler executable or reads a ROCm release file.
Both are host-only queries and require no GPU.

Python exposes `rocke.runtime.comgr.loaded_compiler_info()`. Its immutable
`CompilerInfo` records `llvm_version`, `source`, `requested_comgr`, `comgr_path`,
and `query_library_path`; `describe()` formats those fields for diagnostics.
The paths are reported by the dynamic loader. A missing path remains unknown,
while `requested_comgr` preserves the original loader input. A null result means
COMGR could not be loaded; a result without a version means the loaded compiler
could not be queried. No release metadata is substituted in either case.

Python and native AUTO retain the first successfully loaded library and its query
result for the process lifetime, including a loaded compiler whose version cannot
be queried. Failed loads remain retryable if library availability changes. Configure
library selection before automatic lowering or compilation; changing a retained
compiler requires a new process.

Standalone C++ AUTO is a convenience adapter: it discovers and retains a native
COMGR candidate and queries that binary. Its diagnostics are implementation
details, not part of the public lowering ABI. A native caller that owns a
separate compilation stage must pass the flavor for its compiler explicitly;
the AUTO adapter does not share its private handle with that stage.

`ROCKE_LLVM_FLAVOR` and explicit API flavors support offline emission without
loading COMGR. The runtime's p8-generation guard still checks against detected
compiler evidence when compiling, even if emission used an override. If version
information is unavailable, AUTO raises instead of selecting a default flavor.
Replay and parity drivers also require compiler evidence for automatic selection;
their explicit argument/environment precedence is unchanged. Offline IR emission
requires an explicit flavor. COMGR compilation requires a known compiler version
even with an emission override or an unrecognised input datalayout.

The detected LLVM version selects a qualified compiler lane, which then selects
an emission profile. LLVM24 retains LLVM23's datalayout and target-op surface but
has a distinct named-barrier declaration and call ABI. That does not prove every
build of either major has an identical DataLayout or intrinsic catalog;
toolchain-specific compilation and drift tests remain necessary.

The detected LLVM version also decides which `-mllvm` backend options a compile
may pass. LLVM's option parser exits the whole process on an option it does not
know, so every one is checked against a measured table before COMGR is called,
and a kernel that needs an option the loaded compiler lacks raises
`CompilerOptionNotAccepted` (a `ValueError`, exported from `rocke.runtime`). The
contract and the table are in `rocke.runtime.compiler_options`;
`tools/gen_compiler_options.py` measures it, and the CTest
`rocke_compiler_options_reproducibility` re-measures the loaded compiler's column.

**Tests.** A test uses the compiler this discovery loads on the host it runs
on (`ROCKE_COMGR_LIB` when set, else the search in
[`BUILD.md`](../../BUILD.md#runtime-finding-rocm-libamd_comgr--libamdhip64);
the setup guide names the ROCm release,
[Recommended stack](../development/setup_guide.md#1-recommended-stack)), and
asks that compiler what it can do (`loaded_compiler_info()`,
`rocke.tests.comgr.require_comgr_target`). It pins no LLVM flavor and no ROCm
release and decides nothing on the comgr's ROCm release. It does not import
torch: once torch is imported, discovery follows torch's bundled libraries, so
a test that still imports torch (one on the no-torch allowlist, until its use
goes) may load torch's comgr. A test that cannot hold on some compilers has a
record in `rocke.tests.pending_lanes` (a measured budget or a quarantine names
the compilers), with a ticket and an expiry, and nowhere else.
`rocke_toolchain_pins_check` and `rocke_no_torch_check` hold the tree to this
(see the "No toolchain pins" and "No torch" properties in
[`TESTING.md`](../../../TESTING.md)).
