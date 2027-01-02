# rocKE tests

One by-layer, language-agnostic test tree for the rocKE engine. A layer dir
holds that layer's Python and C++/cross-language tests together. All paths are
derived relative to each file, so this tree is copy-able verbatim.

## Entry point

Install test dependencies from the platform directory with
`python -m pip install -r requirements.txt` or `python -m pip install -e '.[dev]'`.
Both include `ml_dtypes>=0.5.0`, which supplies independent FP4/FP6/FP8 reference
types. Host tests that need this optional runtime dependency use
`pytest.importorskip`; a minimal authoring installation can run the remaining
tests. Required gfx1250 numerical validation needs `ml_dtypes` installed and
`ROCKE_REQUIRE_GFX1250=1`; missing dependencies or the requested GPU must fail
that validation rather than count as successful coverage.

```
python tests/run_all.py              # complete developer pre-merge gate; see stages below
python tests/run_all.py --only gemm   # scopes byte identity only, not pytest/CTest
ROCKE_LLVM_FLAVOR=llvm20 python tools/check_byte_identity.py   # llvm20
ROCKE_LLVM_FLAVOR=llvm22 python tools/check_byte_identity.py   # llvm22
ROCKE_LLVM_FLAVOR=llvm23 python tools/check_byte_identity.py   # llvm23
```

The multi-layer suite can also run directly from the platform directory:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python:../library python tests/test_rocke.py
```

That command covers one test file. A default `python tests/run_all.py` additionally
runs the corpus validity/domain gates and the full pytest suite, including a
`ROCKE_BACKEND=both` pass when the extension is importable, and the backend
access-width gate, a compile check kept out of pytest discovery. Report the actual
command and any disabled or skipped stages; a runner invocation with
`--no-pytest` or `--no-gate` establishes only its enabled stages.

`conftest.py` puts `rocke/platform/python` on `sys.path` (so `import rocke` works);
`pytest.ini` uses `--import-mode=importlib` so same-named test modules coexist
across layers without `__init__.py`. That `sys.path` change belongs only to the
pytest process. Tests that launch a Python child which imports `rocke` use
`rocke.tests.subprocess_launcher.rocke_python_command()` together with
`rocke_subprocess_env()`. The launcher puts the package under test ahead of the
child's script and working directories, while the environment makes the same
package available to grandchildren in both source and installed layouts. A
Python grandchild that also requires package identity reuses the launcher; bare
`PYTHONPATH` does not outrank its working directory. Never let an editable
install or ambient `PYTHONPATH` choose the child's package accidentally.

On Linux, `test_compiler_detection_native.py` compiles its wrapper and fake COMGR
libraries from stdin and links the production `librocke_core.a`. Installed tests
carry that archive beside the test module, including in the test artifact. Source
runs build it in pytest's temporary directory, or use a matching fresh archive
specified by `ROCKE_TEST_ENGINE_ARCHIVE`. These fixtures require C/C++ compilers;
source builds also require CMake. They do not need a GPU or private source headers.

See [the pre-merge testing strategy](../../TESTING.md#51-before-merging-source-backends-and-installed-ci)
for the required source backend matrix and installed CI replay procedure.

## Layout / coverage matrix

This table is an **inventory** of what lives where. It does *not* imply every
entry runs in the default runner -- see [Execution categories](#execution-categories)
for what is actually exercised vs. manual/diagnostic/demo.

| Layer | Python (pytest-collected) | C++ / cross-language |
|---|---|---|
| `core/` | `test_ir_serialize.py`, `dsl_optimization/` (constant-fold, unroll, barrier) | `ir_serialize_roundtrip.cpp` (**CTest**); `test_gemm_spec_dict_binding_parity.py` (source-only: the GEMM spec dicts against the binding's key reads, run from the source tree as the `rocke_gemm_spec_dict_binding_parity` **CTest**); `smoke.cpp` (optional build-only target, **not** registered); `ir_lower_cli.cpp` (built as `rocke_ir_lower_cli`, not a test: the C++ HIP lowerer of the both-engine HIP checks where the binding is absent) |
| `helpers/` | (covered today via `test_rocke.py` TestHelpers; dedicated split is a follow-up) | - |
| `instances/` | `test_rocke_multiarch.py`, `test_gfx1250_*`, `test_moe_*`, `test_wmma_schedule.py` | `tiled_attention_2d_reentrancy.cpp` (**CTest**); `parity/` `*_emit.py`/`*_emit.c` pairs + `run_parity.py` (driven by the byte-identity gate, **not** pytest); `differential/` drivers `run_diff.py`, `fuzz_diff.py`, `ir_artifact_diff.py`, `numeric.py`; `jit_demo.cpp`, `gemm_jit_demo.cpp` (manual demos, **not** built/registered) |
| `runtime/` | (covered via `test_rocke.py`; dedicated split is a follow-up) | - |
| `dispatch/` | `dispatch_tests/{gemm,attention,conv,moe,norm}` | - |
| `numeric/` | `test_gfx1201_wmma_kloop_traits_numeric.py` (including one-workgroup LDS layouts), `test_gfx1201_gemm_dispatch_numeric.py` (real FP16 selections across output/reduction/alignment bands) | Matching-device reference checks through both engines; exact integer GEMM references and NaN-filled outputs. These are architecture-specific legacy/manual numeric tests, not independently qualified pinned-reference bundles. |
| `analysis/` | (covered via `test_rocke.py`) | - |
| `benchmark/` | `test_occupancy_targets.py` (the occupancy model on every target rocKE lowers for; gfx908 checked against llc) | - |
| `support/` | tests of the `rocke.tests` helpers: `test_gpu.py`, `test_ir_validity.py`, `test_arch_marks.py`, `test_universal_gemm.py`, `test_llc.py`, `test_engines.py` | - |
| `tools/` | `test_arch_domain_artifact.py` (source-only generator/probe units), `test_arch_domain_support.py` (source + installed column-structure and support-policy checks), `test_run_all.py`, tool-sidecar units | `rocke_arch_domain_reproducibility` (**CTest**, artifact reproduction through the host toolchain) |
| (root) | `test_rocke.py` (multi-layer monolith), `test_rocke_ci_static.py` | - |

> Notes: `instances/rocke_ir_parity_harness.py` supplies the representative corpus
> to `test_rocke_ci_static.py` and the corpus gates. It is not itself a
> `test_`-prefixed pytest module. `tools/check_byte_identity.py` drives a separate
> paired-emitter inventory. Representative cases lowered in strict `both` pytest
> mode compare Python/native bytes through the `rocke_engine` binding; cases
> registered only in that corpus are not included in the paired-emitter totals.
> See the [NVFP4 validation commands](../python/rocke/examples/gfx1250/gemm/NVFP4.md#validation-and-scope)
> for the four representative NVFP4 variants and their focused backend matrix.

### CMake registration ownership

Build-tree C++ registration is intentionally split by concern so unrelated PRs
do not all edit one central file:

| File | Ownership |
|---|---|
| `tests/CMakeLists.txt` | Stable orchestration only; includes the files below in dependency order |
| `tests/cmake/CoreTests.cmake` | Core native targets and the build-tree arch-domain reproduction CTest |
| `tests/cmake/PortableIrTests.cmake` | Portable-IR native tests and the replay CLI |
| `tests/cmake/InstanceTests.cmake` | Instance-layer native tests |
| `tests/cmake/TestCategoryLabels.cmake` | Provider YAML category application after every test is registered |
| `platform/CMakeLists.txt` | Installed Python CTest entries; includes `library/tests/ctest_lists.cmake`; not build-tree C++ ownership |
| `library/tests/ctest_lists.cmake` | Installed library CTest entries (each library suite enrols its own pytest files) |
| `library/cpp/tests/CMakeLists.txt` | Library C++ mirror host tests (`rocke_wgrad_streamk_host`, `rocke_conv_direct_dw_dgrad_host`) |

Add a native target to its concern-owned fragment. Do not put registration back
in the orchestrator, and do not create a generic catch-all fragment. Keep unusual
link libraries, include paths, installation rules, and artifact contracts explicit.
The source contract test
[`tools/test_cmake_test_registration.py`](tools/test_cmake_test_registration.py)
pins the include order and keeps registration out of the orchestrator.

The fragments use `include()`, not `add_subdirectory()`, deliberately. An include
executes in the caller's CMake directory scope. That preserves the directory that
called `add_test()`, which is required because the project's CMake minimum predates
3.28 and `set_property(TEST ...)` / `set_tests_properties()` cannot modify those
tests from a parent directory. `TestCategoryLabels.cmake` therefore remains the
last include.

For a registration-only refactor, prove that behavior did not change:

1. Configure clean before and after build trees with identical options.
2. Capture each inventory with
   `ctest --test-dir <build> --show-only=json-v1`.
3. Compare test names, commands, labels, timeouts, environments, skip properties,
   and working directories after normalizing build-root paths. Ignore
   `backtraceGraph` and each test's `backtrace`: extraction into includes changes
   source locations by design.
4. Compare target names from `cmake --build <build> --target help`.
5. Compare generated install statements or clean install manifests after
   normalizing build roots.
6. Build and run the complete configured CTest suite. Exercise a provider-style
   category-label configuration as well as standalone configuration whenever the
   full provider checkout is available.

A matching count alone is insufficient: a test can keep its name while silently
losing a label, timeout, environment, skip code, command argument, or installed
artifact path.

## Execution categories

Four platform-runner categories run here; don't conflate them. Installed
library CTests add the explicit host-gate category described below. To choose
the tier and CTest entry of a new test, see
[`TESTING.md` §5.0.3](../../TESTING.md#503-choosing-a-tier-and-an-entry-for-a-test).

1. **Default developer pre-merge runner** (`python tests/run_all.py`):
   relative-path guard -> byte-identity gate (`tools/check_byte_identity.py`) ->
   emitted-IR validity (`tools/check_ir_validity.py`) -> arch-domain warning gate
   (`tools/check_arch_domain.py`) -> platform pytest -> `ROCKE_BACKEND=both`
   differential pytest when `rocke_engine` is importable -> `ctest` when any
   registered native test executable is built in `--build-root` for the selected
   `--config`. CTest supplies executable
   paths, including configuration directories and platform suffixes. The entire
   registered suite runs, including the build-tree
   `rocke_arch_domain_reproducibility` toolchain gate, so a partial build exposes
   missing tests as failures. This is the complete pre-merge gate, not a fast
   smoke; the `standard` label controls installed CI selection and does not filter
   this local CTest phase. If `rocke_engine` is unavailable, the differential
   pytest stage reports a skip and GREEN does not imply that it ran. No configured
   test build or no built registered native tests is reported explicitly as a
   skipped stage.
2. **Diagnostics** (opt-in, not in the gate): `fuzz_diff.py`,
   `ir_artifact_diff.py`, and `run_diff.py --mode ir --canonical`, which
   separates structural IR drift from SSA-id renumbering. The serialized-IR
   byte comparison (`--mode ir`) is part of the gate: `check_byte_identity.py`
   runs it as a lane.
3. **GPU / manual numeric lanes** (need a HIP device; skipped/not-collected
   otherwise): `differential/numeric.py`, `instances/test_rocke_numeric.py`.
4. **Manual C++ demos / tools** (not built or registered by CMake/CTest --
   compile by hand against `librocke_core.a`): `instances/jit_demo.cpp`,
   `instances/gemm_jit_demo.cpp`, plus the build-only `core/smoke.cpp`.
   `core/ir_lower_cli.cpp` is built (`rocke_ir_lower_cli`) and installed but is
   not a test itself; the `rocke_hip_source_identity` and
   `rocke_hip_lowering_parity` CTests drive it.

### Arch-domain reproducibility CTest

`rocke_arch_domain_reproducibility` owns the full
`tools/gen_arch_domain.py --check` sweep. It is deliberately not collected by
pytest: the sweep starts external compiler/linker processes, has its own timeout
and resource contract, and is independent of `ROCKE_BACKEND`. The separate
`tools/test_arch_domain_support.py` units validate every imported package column's
records, provenance, wired architecture inventory, declaration coverage, and
single-line contract layout, including flavors this host cannot re-probe. They
also pin recorded probe witnesses and `global.load.lds` availability, and
exercise the comparison policy with synthetic records. These checks run without
real compiler processes in source pytest and installed `rocke_pytest_runtime_tools`,
using the source or staged generator respectively.

The same logical gate has two registrations: the build-tree entry invokes the
source tool and committed source column, while the installed entry invokes a
packaged test-only copy of the tool and the column in the relocated `rocke`
package. This matches the library-side CI model: CMake stages every input, CTest
owns execution, and no test reconstructs or reaches back into the source tree.

Reproduction uses the committed column only to schedule work, never as its
verdict. Declaration recognition is batched through `opt` and recursively split
on failure. Each compiler/architecture pair receives an intrinsic-free target
preflight. Calls for expected-positive cells are combined per architecture; a
failed module is recursively split until ordinary single-cell probes identify
every changed result. Expected-negative cells remain individual, and every
positive call still passes through compile, link, and target assembly. Special
integer and `immarg` operands come from explicit `ProbeSpec` witnesses rather
than speculative value sweeps. Target preflights, positive batches, and
negative singletons share a quota-aware worker pool capped at 32 by default;
`--jobs` is the explicit override for constrained or dedicated hosts. An
expected crash or timeout whose normalized evidence still matches is not rerun
serially; changed evidence, changed verdicts, unclassified results, and otherwise
transient-looking results are.

The artifact records the compiler build that measured it as provenance. The
check runs with a compatible LLVM flavor and probe method even when that compiler
identity differs. It requires monotonic support: every formerly working cell and
accepted processor name must still work. Gains and improved classifications are
reported, not failures. Remaining no-data cells and degraded negative measurements
are reported without claiming their qualification. Both documents must carry
complete processor answers and explicit matching per-cell `verified_on` values.
Both `ok` and `arch_absent` require accepted processors. Every key with an `ok`
cell carries a versioned `probe_contracts` record for the effective return and
operand types, sources, and constants. Retained positives require matching
contracts, including default immediate zero when `probe_imm` is absent. The
single/batch/split/retry routes share one operand-plan owner. Generation and
pruning also share the canonical column serializer: one named contract per line,
with ordinary measurements left pretty-printed. Host-only controls cover format
round-trips, ordering, legacy/empty records, and persistence through both writers.
Independent column assertions and appended-positive controls require contracts
for newly introduced keys as well as the existing set.

These comparison-only records do not change runtime v1 lookup. The
[historical positive-probe contract recovery policy](../../TESTING.md#historical-positive-probe-contract-recovery)
owns the evidence requirements and the distinction between metadata recovery and
support qualification.

| Condition | CTest result |
|---|---|
| Compatible flavor/method and baseline working support retained | Pass |
| Different compiler identity within the same flavor | Run the comparison; identity is not a pass/fail criterion |
| Support gain or unknown-to-unavailable classification improvement | Pass, report changes |
| Negative measurement degrades to unknown, or no-data remains | Report without qualifying those cells; not support loss |
| Previously working support or accepted processor name is lost | Fail |
| Missing/invalid comparison records, historical positive contracts, or incompatible scope/probe method | Fail |
| Retained positive uses different effective operand/signature constraints | Fail; the questions are not comparable |
| Live clang/opt identity is blank or `(unknown)` | Fail before probing |
| Generated column is invalid | Fail before writing or comparing |
| No clang | Skip |
| Clang flavor differs from rocKE's resolved flavor | Skip |
| No committed column for the host flavor | Skip |
| Clang exists but `opt` is absent | Fail |
| Clang and `opt` report different flavors | Fail |
| Flavor auto-detection fails, including unavailable COMGR evidence | Fail |
| Probe is unclassified (`probe_error`) | Fail |

Run it from a configured platform build with:

```bash
ctest --test-dir <build> -R '^rocke_arch_domain_reproducibility$' -V
```

#### When kernel authors need this gate

Ordinary kernel work should run the complete `tests/run_all.py` pre-merge gate;
when its native build is ready, that runner includes this CTest. Run the focused
command above during iteration when changing intrinsic declarations,
architecture-domain data or generation, LLVM discovery/classification, or this
test's CMake/install wiring. Inspect a named skip rather than counting it as
measurement validation.

The runner has independent selectors for the corpus gates and pytest. None
of them scopes CTest, and any selected run is an iteration aid rather than the
complete pre-merge gate:

| Change or intent | Focused route |
|---|---|
| One parity emitter family | `python tests/run_all.py --only <family>`; scopes byte identity only |
| One representative emitted-IR corpus case | `python tests/run_all.py --only-ir <family/arch/variant>`; scopes IR validity and the arch-domain warning gate only |
| One or more Python behaviors while retaining the other runner stages | `python tests/run_all.py --pytest-target <path-or-node-id>`; repeat the option as needed, with paths relative to `tests/` |
| The shortest Python-only inner loop | invoke its pytest module or node ID directly |
| Arch-domain artifact reproduction | use the focused `ctest -R` command above |
| Full pre-merge validation | run `python tests/run_all.py` with no selectors |

#### CI enrollment and known limitations

This move exposes the sweep as one independently schedulable CTest in both local
builds and installed provider CI.

- The installed test package carries only the generator and its test-time Python
  dependencies; they remain test assets rather than production `rocke` APIs.
- The installed gate reads the committed column through package resources, so it
  verifies the exact relocated data consumed by CI. The build-tree gate resolves
  the same resource from the source package.
- Standard-tier categorization keeps the external compiler sweep out of quick and
  FFM installed-CI lanes. The local developer runner invokes unfiltered CTest and
  therefore includes it. Registration itself is pinned by the source runner
  contract test; only a selected, non-skipped CI result supplies reproduction
  evidence.
- Exit code 77 is an orchestration adapter preserving the old pytest skip
  behavior, not yet a typed semantic outcome from the generator.
- Flavor auto-detection can fail before a skip result when COMGR evidence is
  unavailable; this preserves existing behavior for the migration.
- Probe batching, worker tuning, caching, and timeout/retry policy remain future
  efficiency work now that CI supplies execution evidence for the standalone gate.
### Library unit and explicit host gates

For new or migrated library cohorts, affordable `test_*.py` discovery is the
source-runner default; the CTest tier follows
[`TESTING.md` §5.0.3](../../TESTING.md#503-choosing-a-tier-and-an-entry-for-a-test).
Exhaustive or compiler-dependent matrices use non-discovered modules, explicit
stages in `library/tests/run_all.py`, and separately categorized installed
CTests. Legacy violations remain tracked as TESTING.md gap G9.

| CTest entry | Scope | Tier / resources |
|---|---|---|
| `rocke_library_attention_cpu_pytest` | Existing attention host units; new counted/resource contracts remain source-only until CI enrollment has capacity | standard and higher |
| `rocke_library_attention_bwd_cpu_pytest` | Attention backward host units (`-m "not gpu"`): the backward tuning registries and serving policy, the plan, tile and worklist models, the host checks and refusals, and the dense backward kernel's IR. Takes the compiler environment, so a missing `llvm-objdump` fails instead of skipping. The backward cases it does not run stay recorded in `rocke.tests.pending_lanes`: the slow and the GPU-only files, the device cases of the files it runs (no backward GPU entry exists yet), the files with cases that skip on every CI runner, and the compile-cache cases, whose cache roots assume the source tree (`test_attention_bwd_hsaco_cache.py`, and the one case of `test_attention_bwd_compile.py` the entry deselects). Not registered on Windows | standard and higher; four workers |
| `rocke_library_runner_contract_pytest` | Affordable-lane selection, resource defaults, and gate verdict policy | comprehensive and full; excluded from quick/standard pre-merge and post-merge runs |
| `rocke_library_worker_integration_pytest` | Real file-worker subprocess, timeout, signal, package-identity, and process-ownership lifecycle | comprehensive and full; excluded from quick/standard pre-merge and post-merge runs |
| `rocke_library_counted_structural_gate` | Exhaustive counted-wait IR model, LDS hazards, step equivalence, lowering and mirror-edge refusal coverage | comprehensive and full; host-only structural gate |
| `rocke_library_counted_compiler_gate` | Representative compile/final-ISA/resource subset and canonical full-barrier twins | comprehensive and full; compiler preflight required |
| `rocke_library_scalar_reduce_compiler_gate` | Compiled gfx950 3D split-KV scalarized reduce HSACO resource and unrolling checks | comprehensive and full; compiler and HSACO-tool preflight required |

Tests use the loaded compiler
([the test compiler rule](../dsl_docs/reference/env_flags.md#compiler-detection-and-provenance)).
The compiler gate's resource thresholds keep the toolchain they were calibrated on
until AICK-3320 unpins them: on any other LLVM flavor (requested or run by the
loaded compiler) or comgr its preflight skips
every row, naming the difference, as its `rocke.tests.pending_lanes` record says,
and the session ends with exit 77, which the installed entry reports as a skip; the
source runner reports `INCOMPLETE`, never plain `GREEN`, or a failure when passed
`--require-compiler-gate`. The two counted gates share the
`rocke_counted_sync_gate` CTest resource lock. A broken toolchain fails the gate
once at preflight, in the installed entry and the source runner alike: a toolchain
query that fails, a reference comgr without a gate arch, or a missing
`llvm-objdump`.
See [TESTING.md §5.0.1](../../TESTING.md#501-unit-discovery-versus-explicit-resource-gates)
for the reusable placement contract.

## Dense-attention host contracts

The shared dense spec and both concrete architecture specs have native tests:
admission, resolved layout knobs and launch geometry are not all visible in
emitted IR.

- `rocke_attention_dense_spec` checks the architecture-neutral spec. Its subclass
  hook fixtures supply recorded answers; they do not implement a gfx950 spec.
- `rocke_attention_dense_gfx950_spec` calculates the concrete gfx950 answers from
  raw spec fields: validation/support reasons, resolved knobs, runtime fields,
  names, LDS, grids, thread blocks, signatures and runtime scalar values.
- `rocke_attention_dense_gfx942_spec` checks concrete gfx942 verdicts, resolved
  knobs, LDS/stride calculations, decode choices, launch geometry, defaults,
  `tuned_waves_per_eu`, and `v_swizzle_width` from raw fields across the manual,
  seeded and boundary cases. Refusal wording and full runtime kernarg lists/values
  are additionally compared live in the optional gfx942 binding lane.
- `rocke_gfx942_attention_dense_builder_host` checks refusals, bounded native
  storage, arena lifetime and concurrent builds.
- `rocke_sha256` checks the digest used in tuned kernel names. For float values
  in those names, the spec uses the same formatter as the IR printer, serializer
  and HIP lowerer; `rocke_float_format` tests that formatter.

The Python drift guard and native tests consume the three fixtures
`golden/attention_dense_spec_vectors.json`,
`golden/attention_dense_gfx950_spec_vectors.json`, and
`golden/attention_dense_gfx942_spec_vectors.json`. After an intended Python
contract change, regenerate the affected vectors and update the native
implementation in the same change.
From `platform/`:

```bash
PYTHONPATH=python:../library python ../library/tests/test_attention_dense_spec_vectors.py --regenerate
python -m pytest -q ../library/tests/test_attention_dense_spec_vectors.py
cmake --build <build> --target rocke_attention_dense_spec rocke_attention_dense_gfx950_spec rocke_attention_dense_gfx942_spec rocke_gfx942_attention_dense_builder_host rocke_sha256 rocke_float_format
ctest --test-dir <build> -R '^(rocke_attention_dense_spec|rocke_attention_dense_gfx950_spec|rocke_attention_dense_gfx942_spec|rocke_gfx942_attention_dense_builder_host|rocke_sha256|rocke_float_format)$' --output-on-failure
```

The native contract binaries embed their vectors and run after relocation without
source-tree data paths or pybind. They are quick/ffm-quick checks of a shipped
kernel's identity and launch contract; they do not compile or run GPU kernels.
The Python drift guard runs in the sharded standard `rocke_library_attention_cpu_pytest`
entry. Provider installs that ship the shared engine run that entry in strict C++ mode.
The native gfx950 test also accepts `--vectors FILE` for live host comparisons.
The gfx950 fixture stores the common problem once and only the raw overrides in
each case. Expected signatures are shared by index; the native test builds its
own signature from the input spec rather than using that index to construct it.

The C spec uses the annotations' integer, boolean, double and optional-string
types, not arbitrary Python numeric coercions. In particular, preserve raw
optional presence: `None` and an explicit value can resolve identically but have
different codegen-name hashes. The host runtime-argument preparation separately
checks the persistent fast-division dividend limit; passing `supports` does not
imply that those values can be prepared.

With `kv_storage_dtype="fp8e4m3"`, only K and V are FP8. The signature adds
`k_scale` and `v_scale` (both `f32`) immediately after `scale`, before the shape
arguments. These scales are supplied by the caller, not by `runtime_args`.
The K/V address bound uses the stored element width; Q/O remain at the compute
dtype. The host cases include the one- versus two-byte limit and plain causal
D64 paging without a sliding window. For FP8 K/V with attention sinks, the
vectors also pin which rejection wins: an invalid KV segment count or an
incompatible tile is reported before the unsupported sinks.

## gfx950 dense builder parity

`rocke_gfx950_build_attention_dense_new` (in `ckc::rocke_library`, header
`rocke/instance_gfx950_attention_dense_builder.h`) emits the ordinary or
persistent kernel from the same spec, without Python. Its returned kernel is
arena-owned: free the supplied builder after use, even on refusal. The
optional `rocke_library_engine` exposes `gfx950_attention_dense_serialize_ir`,
`gfx950_attention_dense_lower_llvm` and `gfx950_attention_dense_verify`.
Both dense bindings require all integer fields to fit int32, even unused ones.
On gfx950, out-of-range integers and rejected specs now raise `ValueError` rather
than `RuntimeError`. The former name the field; the latter report the support
reason. When multiple fields are invalid, shared scalars precede arch strings.
The library test `test_attention_dense_gfx950_binding.py` compares all three
calls with Python on the indexed specs and checks strict input refusals. It
runs in `rocke_library_engine_parity_pytest` when the module is installed;
the independent C-emitter check below does not need the module.

The library's `attention_dense_gfx950_emit.{py,c}` pair feeds the same indexed
inputs to the two independent builders. The D64/BN256 cases compare the emitted
bytes with every score subtile in use, for both ordinary and persistent grids.
Run from `platform/`:

```bash
ROCKE_LLVM_FLAVOR=llvm22 python tools/check_byte_identity.py --only attention_dense_gfx950
```

The installed standard entry `rocke_library_gfx950_dense_builder_pytest` shards
the matrix **by config**, separately from the other attention CPU checks.
It compares native and Python serialized IR and all four LLVM flavors against
each other and checks the library differential hashes. The C emitter writes
the engine bytes unchanged, including line endings on Windows. The test build
compiles the `.c` emitter with a C11-capable C compiler and links the C++ library. CTest
supplies the installed executable via `ROCKE_GFX950_DENSE_EMITTER`; no compiler
or pybind is needed at test time. A missing executable fails. One additional
item checks that both emitters reject the first index outside the matrix.
The Python-only differential golden entries do not duplicate this matrix when
its native emitter is built. Regenerate intended output changes with
`python tools/golden.py rerecord differential --only attention_dense_gfx950`
from the rocKE root. `rocke_gfx950_attention_dense_builder_host` separately
checks refusal precedence and arena reuse/concurrent builds. After host-spec
admission, both native bodies guard their fixed storage before emission:
`block_n > 256` or `head_size > 128` is a `ROCKE_ERR_VALUE`. The host test
exercises that limit directly, independently of the current spec rules. These
are host tests of emitted code, not GPU numerical tests.

## gfx942 dense builder parity and paged launch contract

`rocke_library_gfx942_dense_builder_pytest` compares the paired C++/Python
emitters at every LLVM flavor and canonical IR. Its matrix includes unequal
query/KV lengths, bottom-right KV splits of 2, 4 and 8, and name-token-only
`lazy_rescale=False` cases (no gfx942 body change). With the optional binding,
`rocke_library_engine_parity_pytest` additionally
builds every gfx942 dense golden spec through `rocke_library_engine`, including
the specs derived from dispatch, and compares IR and every LLVM flavor with the
original Python golden builder. Neither is an on-silicon numerical check.

From `platform/`, run the independent emitter gate:

```bash
python tools/check_byte_identity.py --only attention_dense_gfx942
cmake --build <build> --target rocke_attention_dense_gfx942_spec rocke_gfx942_attention_dense_builder_host
ctest --test-dir <build> -R '^(rocke_attention_dense_gfx942_spec|rocke_gfx942_attention_dense_builder_host)$' --output-on-failure
```

From the rocKE root, re-record an intentional emitter change with
`python tools/golden.py rerecord differential --only attention_dense_gfx942`.
The builder-host program checks fixed-storage admission and arena reuse without
Python; the emitted-code checks do not substitute for numerical GPU validation.

For the launcher's responsibilities, see
[`rocke_attention_dense_validate_paged_launch`](../cpp/include/rocke/instance_attention_dense_spec.h)
and its Python counterpart
[`validate_paged_launch`](../../library/kernels/common/_attention_dense_paged.py).
The native `rocke_attention_dense_check_additive_bias_reach` uses normalized
element strides and the actual launch extents, not a cached tuning shape. It
rejects live indices at or above 2^31 and indices beyond the backing allocation.
The optional bindings expose
`<arch>_attention_dense_check_additive_bias_reach(spec, strides, backed_elements)`
for both architectures, returning `(ok, reason)` without compiling or launching a
kernel. `strides` is the normalized `(batch, head, row)` tuple; the key stride is
one, and `backed_elements` counts f32 elements from the tensor's starting offset.
Native callers remain responsible for Q/output shapes, strides and alignment,
and optional LSE layout. The C paged contract checks dtype, cache metadata,
device ordinals and optional host-visible page/length contents in Python order.
Both optional bindings expose `<arch>_attention_dense_validate_paged_launch`
through the same array-info protocol and call that native validator; no kernel
compilation or device launch occurs in the check.

`gfx942_attention_dense_describe` exposes the real native admission, resolved
layout/LDS policy, geometry, runtime field lists and runtime argument values for
live binding comparisons alongside the always-built `rocke_attention_dense_gfx942_spec`
vectors.

The [AMD architecture documentation index](https://gpuopen.com/amd-gpu-architecture-programming-documentation/)
links the CDNA3 ISA reference: section 9.1.5.1 defines raw-buffer OOB read zero-fill and a range check that
excludes the SGPR offset. The gfx942 paged body sets SRD NumRecords to
`num_kv_blocks * block_size * num_kv_heads * head_size * 2` bytes and uses a zero scalar offset.
Here `2` is bytes per bf16/fp16 element; gfx942 has no FP8 KV format.
Row/head offsets are in the vector offset. This does not replace page validation:
a corrupt page id can wrap its int32 vector offset into the valid range.

## Multi-arch coverage (don't be blindsided by gfx950)

Byte-identity is a property of a single `(spec, arch)`: for the same spec and
arch the Python and C++ engines must produce the same output, **including both
rejecting** an unsupported `(spec, arch)` (the harness counts "both reject" as
parity-faithful, SKIP). So arch coverage is just a matter of which `(spec, arch)`
pairs the emitters enumerate - there is no global arch override.

- Each arch-prefixed `*_emit` family (`gfx<N>_..._emit`) returns `(spec, arch)`
  from every config; the common families default to gfx950. The emitter
  configs are the inventory: list `*_emit.py` beside its `*_emit.c` to count
  them, as no total is kept here.
- The common families default to `gfx950`. To cover a common family on another
  arch, add a `(spec, arch="gfx942")` (etc.) config to that family's
  `*_emit.py` and `*_emit.c` - the normal gate (`run_diff` /
  `check_byte_identity.py`) then exercises it at that arch with no extra
  machinery. A config that is invalid on the chosen arch (e.g. a wave32 WMMA
  spec on CDNA gfx942) is rejected by **both** engines and counted SKIP.

(Earlier revisions had a `ROCKE_PARITY_ARCH` env that re-targeted common configs
onto another arch. It was removed: it is not needed for the parity contract and
it produced false mismatches when it forced an arch different from the one a
config pinned. The conv WMMA "finding" it surfaced was that artifact, not a real
divergence - the Python builder correctly rejects wave32 WMMA on gfx942.)

## Dedup / audit decisions

- REMOVED (duplicate of the differential gate): `run_gemm_parity.sh` and
  `run_ir_serialize_parity.sh` - the `gemm` and `ir_serialize` families are
  covered by `run_diff.py` (`--mode ll` / `--mode ir`) and
  `tools/check_byte_identity.py`. The micro-kernel harness was ported to
  `parity/run_parity.py` (cross-platform).
- NOT duplicates (kept): the matched `*_emit.py` / `*_emit.c` pairs are the two
  oracles of the differential gate; `core/test_ir_serialize.py` (Python) and
  `core/ir_serialize_roundtrip.cpp` (C++) each validate their own engine.
- OVERLAP (consolidation is a tracked follow-up, not done here because it needs
  GPU validation): `instances/test_rocke_numeric.py` and
  `instances/differential/numeric.py` are both Python-engine on-GPU numeric
  lanes. Canonical lane: `differential/numeric.py` (parametrized L6). Fold the
  unique cases from `test_rocke_numeric.py` (rdna core parity, wmma_gemm) in,
  then drop the wrapper, validated on a GPU node.
- MISSING in C++ (tracked follow-up): no C-engine on-GPU numeric lane - L6 runs
  the Python engine only. Add one (compile C-emitted `.ll` -> HSACO -> launch ->
  compare) or extend `numeric.py` via the `rocke_engine` binding.
- EXCLUDED from rocKE: `test_gen_instances.py` (imports `ck4inductor`, a separate
  package) and `test_rocke_examples.py` (drives the external `example/ck_tile/dsl`
  tree, not part of rocKE) stay in `composablekernel/python/test`.

### Native parity binaries in the default developer runner

`run_all.py --build-root <build>` builds all configured targets before pytest,
then obtains each native parity executable from CTest, as listed in
`NATIVE_PARITY_TESTS`: `rocke_storage` (`ROCKE_STORAGE_TEST`),
`rocke_ir_types` (`ROCKE_IR_TYPES_TEST`), `rocke_float_format`
(`ROCKE_FLOAT_FORMAT_TEST`), `rocke_nontemporal_hip`
(`ROCKE_NONTEMPORAL_HIP_TEST`) and `rocke_unsigned_int_ops`
(`ROCKE_UNSIGNED_INT_OPS_CLI`). Both pytest passes receive those paths, so the
storage IR/HIP parity, serialization, C++ builder type-rule parity, float repr
parity, nontemporal HIP-source parity and unsigned integer op C API parity
tests run automatically.
The installed `rocke_pytest_*` ctest entries set `ROCKE_UNSIGNED_INT_OPS_CLI` themselves.
`--config` selects the native test configuration (default `Release`). A build
or fixture-discovery failure stops the runner instead of silently skipping
coverage.

An explicit `ROCKE_STORAGE_TEST` / `ROCKE_IR_TYPES_TEST` /
`ROCKE_FLOAT_FORMAT_TEST` / `ROCKE_NONTEMPORAL_HIP_TEST` / `ROCKE_UNSIGNED_INT_OPS_CLI` overrides discovery
for that binary and must name an existing executable; it does not skip the
configured build. With no configured build or explicit override, the runner
reports that parity as skipped; direct pytest invocations can use the same
overrides.

### Optimization-barrier coverage

The standalone `rocke_optimization_barrier` CTest checks native scalar admission,
rejection, serialization round trips, and LLVM lowering. It is installed with the
other native tests and does not require a pytest executable-discovery fixture.

`core/test_optimization_barrier.py` checks the Python builder and serialized LLVM
output. The dedicated Python/C parity emitters cover LLVM, canonical IR, and
verification; committed golden entries anchor the existing configurations.
`instances/test_optimization_barrier_numeric.py` compiles through COMGR and
checks scalar payloads, lane predicates, and intermediate rounding on a GPU.
NVFP4 HIP compilation uses Python-generated source; complete native NVFP4 HIP
compilation is not claimed. Both HIP handlers lower single-output inline assembly.
`core/test_optimization_barrier.cpp` checks LLVM/HIP support for the isolated
BF16/FP16 tensor epilogue, directly and after serialization, on gfx950/gfx1250
with absent/empty clobbers, plus malformed-attribute rejection. The existing
`rocke_optimization_barrier` CTest runs those checks in build and installed trees.
`optimization_barrier_emit.{py,c}` provides seventeen `hip` configurations:
eight for this epilogue matrix, four for multiline void/single-output assembly
on gfx950/gfx1250 (including quotes and backslashes), four for `m0`/`memory`
clobbers on those targets, and the three-input gfx950 LDS-DMA assembly form.
Its LLVM/IR modes are unchanged. The `rocke_optimization_barrier_hip_pair` CTest
executes the prebuilt C emitter's `hip` mode and the selected Python emitter for
all seventeen configurations plus the range boundary, in build-tree and
installed layouts. Installed native paths include the CMake executable suffix;
configuration tests compare them with the actual target filename under both
host-default and explicitly nonempty suffixes, without substituting the host OS.
It checks C-builder evaluation order, unlike binding tests that consume
Python-serialized IR. The focused Python tests use `rocke.tests.engines` for exact
HIP text and rejection-message parity; the `ROCKE_BACKEND=both` LLVM gate alone
does not perform that HIP comparison. Both LLVM handlers reject non-boolean
`sideeffect` attributes for void, single-output, and multi-output assembly at every
supported flavor; absent, false, and true attributes retain their existing output.

Both HIP handlers validate constraint counts before emitting assembly. The
supported subset is ordered outputs (`=v`, `=s`, `=a`, including early-clobber
`=&` forms), inputs (`v`, `s`, `a`, `i`, `n`, or the sole output tie `0`), then
LLVM clobbers (`~{memory}`, `~{m0}`, `~{scc}`, `~{vcc}`, `~{exec}`). Constraint
suitability for operand types and the selected ISA still belongs to the compiler.
Clobbers are retained in GCC's clobber list and merged with the explicit/default
clobber without duplicates. Missing/extra operands or outputs, empty entries,
repeated/missing ties, read/write outputs, alternatives, unsupported numbered
registers, and malformed clobbers are refused rather than silently discarded.
Python-only admission tests and independent C-builder tests cover direct and
serialized IR; exact engine-parity tests check both source and rejection text.
Valid pure barriers and existing LLVM goldens are unchanged.

## Installed pinned-reference suites

These suites are registered by platform CMake for the installed provider, with
library tests staged under `tests/library/tests/`. They use NumPy and ROCm in an
environment without Torch; they do not invoke the offline CPU oracles.

| CTest entry | Scope | Registration |
|---|---|---|
| `rocke_reference_common_pytest` | Shared numerical budgets, artifact integrity, worker isolation, that each committed lock pins its adapter's cohort, and that each installed bundle records the enrolled cohort and its frozen runner accepts the current request | Host suite; skips the bundle checks for a bundle that is not installed |
| `rocke_sdpa_reference_unit_pytest` | SDPA numerical contract and qualification guards | Host suite; independent of bundles |
| `rocke_conv_reference_unit_pytest` | Convolution numerical contract and qualification guards | Host suite; independent of bundles |
| `rocke_sdpa_gpu_<arch>_pytest` | For each SDPA variant published for `<arch>`, its enrolled cases and three failure checks | For each published SDPA architecture, when its bundles are installed; CTest limit in the [GPU reference workflow](../../library/tests/reference_common/docs/gpu-reference-workflow.md#enroll-provider-test-selection) |
| `rocke_conv_gpu_<arch>_pytest` | For each forward convolution variant published for `<arch>`, its enrolled cases and three failure checks | For each published convolution architecture, when its bundles are installed; CTest limit in the [GPU reference workflow](../../library/tests/reference_common/docs/gpu-reference-workflow.md#enroll-provider-test-selection) |

`ROCKE_INSTALL_TEST_GPU_REFERENCES` controls installation of every published
variant and is on by default in provider builds.
`platform/cmake/PublishedGpuReferences.cmake`, relative to the rocKE root, lists
the published operation/architecture pairs; each installs every variant with a
committed lock, and `python library/tests/reference_common/artifact.py published`
lists them. From the rocKE root,
`python library/tests/run_<operation>_reference.py cases --arch <arch>` lists an
architecture's enrolled cases by variant, with their count, without a GPU.
CMake uses the standard archives and committed locks; verify replacement
candidates with the offline CLI using explicit `--bundle` and `--lock` paths.
Each variant retains a separate archive, lock, and installed payload.

For adding cases, replacing bundles, or enrolling targets, follow the
[authoritative reference workflow](../../library/tests/reference_common/docs/gpu-reference-workflow.md).
See [the installed reference procedure](../../TESTING.md#running-installed-reference-tests-without-torch)
and the [convolution guide](../../library/tests/conv_reference/docs/conv-test-reference.md) for commands,
publication requirements, and coverage limits.

The convolution gradient host contract joins `rocke_library_conv_pytest`.
The conv IR golden, platform-regression, split-K, `ceil_div` and conv
doc-example (`test_verify_dsl_docs_conv.py`) host tests run as their own entry,
`rocke_library_conv_ir_pytest`.
`rocke_library_gpu_pytest` also runs the dgrad and wgrad cases in
`conv_reference/gradient_cases.py` on each of gfx942/gfx950 against live NumPy
oracles, with three executions per case.
These gradients are not pinned-reference replay. Their buffers, auxiliary
tables, and workspaces have explicit initialization and integrity checks.
See the [coverage inventory](../../docs/conv-coverage-roadmap.md) for explicit
versus production-selected configurations.
