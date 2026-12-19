# Running the Integration Tests

This document shows how to run the cross-provider suite against an engine. It
also explains how tiers and filters decide what runs, and how to read the
output. It includes the ways a run can look green while it tests nothing. The
[index](README.md#terms) defines terms such as *lane*, *oracle* and *cell*.

- File formats named here are described in [File Formats](file-formats.md).
- To act on what a run reports (new bundles, stale claims), see
  [Adding Tests and Updating Claims](adding-tests.md).

Run the commands below from the repository root of a superbuild. The build
directory is `build/`. The suite's binaries are in `build/bin/`. The tests read
a copy of the bundle tree in `build/lib/integration-test-bundles/`
(see [The build reads a copy of the bundles](#the-build-reads-a-copy-of-the-bundles)).

## The binaries

| Binary | Tests | Engine loaded |
|---|---|---|
| `hipdnn_integration_tests` | The bundles (plus any C++ tests compiled in) against **one provider's engine** | yes |
| `hipdnn_golden_data_tests` | Our checked-in golden `.bin` data against the CPU/GPU reference executors | **no** |
| `hipdnn_gpu_ref_tests` | The GPU/CPU reference executors themselves | no |
| `hipdnn_integration_tests_unit_tests` | The harness (discovery, TOML, claims, verdicts) and the GPU reference plan builders and executors. The quick tier needs no device; the tests that need one carry the `Device` suite marker and run in standard | no |

`hipdnn_integration_tests` is built once in `dnn-providers/integration-tests/`
and run by **each provider** against its own plugin. That is how one bundle
tree validates every engine.

## Three ways to run it

### 1. CTest by tier (what CI does)

Each lane registers one CTest suite per tier from its provider's tier YAML
([format](file-formats.md#tier-yaml-files--test_categoriesyaml)). The suites
are in the **provider's** build directory:

```bash
ctest --test-dir build/dnn-providers/miopen-provider -L quick --output-on-failure
ctest --test-dir build/dnn-providers/miopen-provider -L quick -N          # list, do not run
ctest --test-dir build/dnn-providers/miopen-provider -R external-integration_quick -N -V  # print the exact command lines
```

From the superbuild root (`ctest --test-dir build`), this works only if you
configured the build with `-DROCM_LIBS_ENABLE_ROOT_CTEST=ON`. CI sets it. The
default is off. Without it, CTest finds nothing and exits 0.

Every lane's suites have the labels `integration_test`,
`external_integration_test`, `slow` and the engine name, plus the tier labels
from the YAML. If you use two `-L` flags, both must match:

```bash
ctest --test-dir build/dnn-providers/miopen-provider -L quick -L MIOPEN_ENGINE
```

Suite names are `<prefix>_<category>_suite`. The provider sets the prefix, for
example `miopen-provider-external-integration_quick_suite`. A YAML with
`exclude_gpu` entries adds per-arch variants named
`<prefix>_<category>_<arch>_suite`. See [layer 2](#what-decides-whether-a-test-runs).

`-L` is a regular expression matched against each label. It is not an exact
label. In a provider build directory, `-L quick` therefore also selects the
`ffm-quick` suites, the provider's own unit and integration suites (they have
tier labels too), and every per-arch variant. Some of the variants are
`DISABLED`. First list the suites with `-N`. To run exactly one lane's tier,
select the suite by name:

```bash
ctest --test-dir build/dnn-providers/miopen-provider -R '^miopen-provider-external-integration_quick_suite$' --output-on-failure
```

#### Seeing the output of a passing run

`--output-on-failure` prints the output of a test only if that test fails. A
green lane therefore shows neither the coverage summary nor the support-claim
summary. Also, `unclaimed_support` never fails a test. To read the summaries,
use one of these methods:

- Run with `-V` (`ctest ... -L quick -V`).
- Read `build/dnn-providers/<provider>/Testing/Temporary/LastTest.log` after the run.
- Use the check target or the binary directly (below). They always print the
  summaries.

### 2. The provider's check target (no tier filter)

```bash
cmake --build build --target miopen-provider-external-integration-check
```

This target runs the lane without a tier filter and always prints its output.
Use it to see the full picture of an engine. Do not use it to reproduce a tier.

| Provider | Target | Engine | Note |
|---|---|---|---|
| miopen-provider | `miopen-provider-external-integration-check` | `MIOPEN_ENGINE` | |
| hipblaslt-provider | `hipblaslt-provider-external-integration-check` | `HIPBLASLT_ENGINE` | runs with `--gtest_filter=*Matmul*` |
| hip-kernel-provider | `hip-kernel-provider-mlops-<operation>-external-integration-check` | `hipkernel:ResampleFwd`, `hipkernel:LayernormBwd`, … (one per HIP MLOps operation) | each runs only its operation's bundle folders; built with the kernel ingestor (the default) when its production descriptor root ships the HipMlops bundles |
| hip-kernel-provider | `hip-kernel-provider-asm-sdpa-external-integration-check` | `ASM_SDPA_ENGINE` | |
| hipblaslt-provider, hip-kernel-provider | `<lane stem>-graph-capture-external-integration-check` | each engine that reports `SUPPORTS_GRAPH_CAPTURE` | runs a few quick suites with `--graph-capture`; see [Check stream capture](#5-check-stream-capture---graph-capture) |
| hip-kernel-provider | `<lane stem>-graph-capture-first-execute-external-integration-check` | each hip-kernel-provider engine that has a graph-capture lane | runs a few quick suites with `--graph-capture-first-execute`; hipblaslt-provider has no such lane; see [First execute](#first-execute---graph-capture-first-execute) |
| hip-kernel-provider | `hip_kernel_provider_asm_sdpa_gpu_ref_integration_tests` | `ASM_SDPA_ENGINE` | GPU reference, C++ SDPA tests only, no tiers |

A lane registered without a tier YAML, like the last row, is a single CTest
test with no tier labels. The authoritative list is the set of
`add_external_integration_test_target()` calls under `dnn-providers/`. To add
one, see [Add an engine lane](adding-tests.md#add-an-engine-lane).

### 3. The binary directly (debugging one case)

Pass the plugin, pin the engine, and pass the TOML of that engine. The CTest
lanes pass the same arguments. To get the exact plugin path and arguments, run
`ctest -N -V` on the suite of the lane (above).

```bash
build/bin/hipdnn_integration_tests \
    --test-article <path to the provider plugin, e.g. libmiopen_plugin.so> \
    --test-engine  MIOPEN_ENGINE \
    --test-config  dnn-providers/miopen-provider/config/MIOPEN_ENGINE.toml \
    --gtest_filter='quick_RMSNorm_Default.*'
```

- Always pass `--test-engine` when you test one provider. Without it, the
  normal engine selection of hipDNN picks the winner. A "pass" can come from a
  different engine, and the run produces no support-claim summary.
- To read the source tree instead of the build copy, add
  `--golden-data-dir dnn-providers/integration-tests/integration-test-bundles`.
  Use this right after you edit bundles or sidecars.
- On Windows, put the ROCm `bin` directory and `build/bin` on `PATH`. Without
  them, the binary stops with `STATUS_DLL_NOT_FOUND` (`0xc0000135`) before it
  runs anything.
- Standard GTest sharding (`GTEST_TOTAL_SHARDS` / `GTEST_SHARD_INDEX`) works.

#### HIP headers for GPU reference kernel compilation

Block-scale GPU reference kernels need the HIP FP4/FP6/FP8 headers. The compiler
checks `HIP_PATH/include`, then `ROCM_PATH/include`, then `../include` relative
to the loaded hiprtc library's directory. On Windows, it identifies that DLL by
its `hiprtcCompileProgram` export, not by the imported function's address in
the test executable. No environment override is needed when the headers are
installed alongside hiprtc in the usual ROCm layout.

On Windows, environment lookups use the Win32 environment, matching the test
SDK's setters rather than the C runtime's potentially stale environment copy.
Module snapshots retry transient `ERROR_BAD_LENGTH` failures up to 10 attempts.
Module paths use the shared library-origin helper. HIPRTC include options still
use the native narrow encoding, so non-ANSI Windows install paths are not covered
by this fix. Multiple loaded modules exporting `hiprtcCompileProgram` remain an
error rather than selecting an arbitrary SDK.

The quick-tier regression
`TestGpuRefKernelCompiler.CompilesLowPrecisionKernelWithoutEnvironmentPaths`
unsets both variables and compiles an uncached block-scale kernel. To run it
alone (with a GPU available):

```bash
build/bin/hipdnn_gpu_ref_tests --gtest_filter=TestGpuRefKernelCompiler.CompilesLowPrecisionKernelWithoutEnvironmentPaths
```

### 4. Time the engine (`--benchmark`)

`--benchmark` adds a performance measurement to each test. The test first
verifies the engine output in the usual way. If the output passes, the harness
times the same engine on the same tensors with `Graph::autotune()`, limited to
that one engine. The C++ graph tests and the bundles both support it.

A test is not timed when it skips, fails, or passes without output
verification (a bundle at enforcement level APPLICABLE or BUILDABLE). Such a
test prints no `[ BENCHMARK ]` line. A filter that selects only such tests
gives a green run with no timings, so count the `[ BENCHMARK ]` lines.

```bash
build/bin/hipdnn_integration_tests \
    --test-article build/lib/hipdnn_plugins/engines/libmiopen_plugin.so \
    --test-engine  MIOPEN_ENGINE \
    --gtest_filter='quick_ConvolutionFwd_Default.*' \
    --benchmark \
    --gtest_output=json:benchmark.json
```

Each timed test prints one line:

```text
[ BENCHMARK ] quick_ConvolutionFwd_Default.8_16_16_16_bfp16_nhwc_dil1x1_postpad0x0_prepad0x0: engine=MIOPEN_ENGINE tuned=0 timing=DEVICE_ONLY samples=20 min=0.0181 ms robust=0.0184 ms mean=0.0184 ms stddev=0.0002 ms
```

- Autotune runs `--benchmark-warmup` untimed executions (default 30). Then it
  runs `--benchmark-iterations` timed executions (default 20), with the
  `FIXED_AVERAGE` strategy and the same stall gate, retry and statistics
  rules as any other autotune call.
- The GPU idles between tests, so each test starts cold. Too few warmup
  executions make the times read high: on MI210 the quick-tier bundles read
  4-60% slow with 1-10 warmups and settle after about 30. More timed
  iterations do not fix this; more warmup does. Raise `--benchmark-warmup`
  if `stddev` stays large compared with `mean`.
- `robust` is the mean after autotune drops the slow tail: what the engine
  usually costs. `min`, `mean` and `stddev` are over all timed samples.
- `tuned=0` means that the engine chose its solution with its heuristics. The
  harness sets no knobs, so this is the default. To time the solution that the
  engine picks by benchmarking its candidates, set
  `HIPDNN_FORCE_BENCHMARKING=1`. The line then shows `tuned=1` for engines
  that support the `global.benchmarking` knob (MIOpen, the hip-kernel
  ingestor). Engines without the knob, such as hipBLASLt, still show
  `tuned=0`. The selection runs during the verification execution, so its
  cost is not in the timed samples.
- `timing=DEVICE_ONLY` means that the stream was stalled, so the times exclude
  host submission overhead. `timing=UNSTALLED` means that autotune could not
  stall the stream and re-measured without the stall gate, so the times can
  include host time. Do not compare the two kinds.
- The test fails with `benchmark failed: …` when autotune cannot benchmark the
  engine, for example when an execution fails or too many timed executions
  return no measurement.
- `--gtest_output=json:<file>` or `xml:<file>` writes the same values as the
  test properties `benchmark_engine`, `benchmark_tuned`, `benchmark_timing`,
  `benchmark_samples`, `benchmark_min_ms`, `benchmark_robust_ms`,
  `benchmark_mean_ms` and `benchmark_stddev_ms`.
- `engine=` names the engine that ran. To compare engines, run once for each
  `--test-engine`. Without `--test-engine`, hipDNN selects the engine.
- To time your own graph, write it as a single-graph bundle
  (`<dir>/MyGraph/MyGraph.json`, [format](file-formats.md)). Then pass
  `--golden-data-dir <dir> --gtest_filter='MyGraph*'`. Without golden data, a
  reference executor verifies the output. To convert a C++ graph test into a
  bundle, use `--capture-bundles`.
- Verification runs before timing. For large shapes, the CPU reference can be
  slow. Use `--verification-mode gpu` when a GPU reference exists for the op.
- To see the kernels that the engine launched, run the same command after
  `rocprofv3 --kernel-trace --stats --output-format csv -d <dir> --`. In
  `<dir>/*/*_kernel_stats.csv`, an engine kernel of a single-kernel graph has
  1 + warmup + iterations calls. The other kernels fill the inputs or run the
  reference.

### 5. Check stream capture (`--graph-capture`)

`--graph-capture` checks that the engine can run inside HIP stream capture and
replay. The bundle test first verifies the engine output in the usual way. If
the output passes, the harness captures one more execution of the same plan
into a HIP graph on the handle's stream (`hipStreamBeginCapture` in global
mode). It instantiates the graph and replays it 3 times. Before each replay it
resets the output tensors to the sentinel, outside capture. After each replay it
verifies the outputs with the same oracle and tolerance as the eager run. C++
graph tests do not support it.

```bash
build/bin/hipdnn_integration_tests \
    --test-article build/lib/hipdnn_plugins/engines/libhip_kernel_provider.so \
    --test-engine  hipkernel:Gfx950AttentionDense \
    --gtest_filter='quick_*' \
    --graph-capture
```

- It needs a GPU.
- An engine that does not report the `SUPPORTS_GRAPH_CAPTURE` behavior note is
  **skipped**, not failed. The skip message names the note. A filter that
  selects only such engines gives an all-skipped run, so count the skips.
- The harness allocates the plan workspace before capture begins. The
  engine must not allocate or synchronize inside `execute`.
- The test fails with `graph capture failed: …` when a HIP step fails. The
  message names the step and the `hip` error. The harness ends the capture
  before it returns, so the stream is never left capturing.
- Under `--graph-capture`, a replay output that differs from the oracle fails
  the test. The failure is tagged `graph-capture replay`.
- Only a test that verifies its outputs and reaches the capture step prints a
  `[ CAPTURE ]` line. A pass at an enforcement-level rung (APPLICABLE or
  BUILDABLE) and a skip are not captured, so count the `[ CAPTURE ]` lines.
- Each captured test prints a `[ CAPTURE ]` line and records the `graph_capture`
  property (`replayed`, `declined`, `failed` or `mismatch`) in `--gtest_output`
  files. Under `--graph-capture-first-execute` a test whose `Global` capture passes
  at verified depth records `graph_capture_global`, `graph_capture_thread_local`
  and `graph_capture_relaxed` instead; any other test records
  `graph_capture_global` at most. Their value can also be `allocated` or
  `mismatch,allocated`. The coverage summary counts them on a
  `Graph capture:` line, which includes an `allocated` count. Only
  `--graph-capture-first-execute` can make that count non-zero.
- A run in which tests passed but no graph was replayed fails with
  `FATAL: <flag> is active ...`, where `<flag>` is the capture flag that you
  passed: every pass stopped short of the capture step, so the run checked
  nothing it was asked to. Expected-rejection passes do not count, because any
  engine passes them by declining the graph. A run in which every test skipped
  does not fail.
- Neither capture flag can be combined with `--benchmark`: autotune
  synchronizes and times with events, which a capturing stream forbids.
- Neither capture flag stages a bundle's [`start_offsets`](file-formats.md#tensors-that-start-past-an-aligned-address--start_offsets).
  A normal run moves those tensors past the aligned address before the engine
  runs. Under `--graph-capture` the eager run is staged in that way, but the
  captured execute and its replays use aligned (unstaged) buffers. Under
  `--graph-capture-first-execute` all three modes are captured on aligned
  buffers.

#### First execute (`--graph-capture-first-execute`)

`--graph-capture-first-execute` checks that the first `execute()` of a freshly
built plan can be captured, with no eager execute before it. For each bundle
test, the harness builds a plan and captures its first execute into a HIP graph
in `Global` stream capture mode. This capture is the verified run: the harness
instantiates the graph, replays it, resets the output tensors before each
replay, and verifies the replayed outputs with the same oracle and tolerance as
a normal run. The verdict of the test comes from that replay. Only when that
capture passes at verified depth, the harness builds two further fresh plans,
each in a session of its own, and captures and verifies the first execute of
each in `ThreadLocal` and in `Relaxed` mode.

```bash
build/bin/hipdnn_integration_tests \
    --test-article build/lib/hipdnn_plugins/engines/libhip_kernel_provider.so \
    --test-engine  hipkernel:Gfx950AttentionDense \
    --gtest_filter='quick_*' \
    --graph-capture-first-execute
```

- The bullets above apply to this flag as well: it needs a GPU, an engine
  without the `SUPPORTS_GRAPH_CAPTURE` behavior note is skipped, and the
  harness allocates the workspace before capture begins.
- Only this flag compares the free device memory (`hipMemGetInfo`) before and
  after each captured `execute()`; `--graph-capture` does not measure it. A
  change fails the test with `graph capture detected an allocation or free
  during execute(): free device memory changed by …` and the state
  `allocated`. The query covers the whole device, so another process on the
  same GPU can change the value and fail a capture that allocated nothing.
  Read such a failure as a candidate and run the test again on an otherwise
  idle GPU.
- `HIPBLASLT_ENGINE` loads its kernel code object on the first `execute()`,
  which allocates device memory, so it would fail the free-memory check. It is
  a known violation, pending a hipBLASLt API that loads the code object of the
  selected GEMM without running a GEMM. The engine has no first-execute lane.
- A test that passes at verified depth prints one `[ CAPTURE ]` line per mode,
  and the message names the mode, for example `[ CAPTURE ] <test>: replayed
  (first execute, Global)`. Any other test prints the `Global` line at most. A
  free-memory change prints `allocated (first execute, <mode>: free device
  memory changed by …)`.
- The three capture modes run in one process, so the free-memory check is
  meaningful for the first capture that loads each kernel code object in the
  process. The `ThreadLocal` and `Relaxed` captures verify capturability and
  replay.
- A replay output that differs from the oracle fails the test. A mismatch in
  the `Global`-mode capture, which is the verified run, fails as an ordinary
  verification mismatch, with no capture tag and no `[ CAPTURE ] …: mismatch`
  line. A mismatch in the `ThreadLocal` or `Relaxed` capture is tagged
  `graph-capture first-execute replay` and prints `[ CAPTURE ] …: mismatch`.
- It cannot be combined with `--graph-capture`: that flag replays an
  already-executed plan, this one captures a freshly built plan. Run the two
  lanes separately. The other conflicts are those of `--graph-capture`.

Every engine that reports the note and has a lane also has a
`--graph-capture` lane, in the `standard`, `comprehensive` and `full` tiers but
not in `quick` or `ffm-quick`:
`<lane stem>-graph-capture-external-integration-check`. Each hip-kernel-provider
engine that has a `--graph-capture` lane also has a first-execute lane,
`<lane stem>-graph-capture-first-execute-external-integration-check`, which
passes `--graph-capture-first-execute`. The hipblaslt-provider has only the
`--graph-capture` lane. Each lane runs a few quick bundle suites. The suites of
the `--graph-capture` lane are in
`GRAPH_CAPTURE_test_categories_integration.yaml` (hip-kernel-provider) and
`test_categories_graph_capture.yaml` (hipblaslt-provider); those of the
first-execute lane are in
`GRAPH_CAPTURE_FIRST_EXECUTE_test_categories_integration.yaml`. To add one, see
[Add a graph-capture lane](adding-tests.md#add-a-graph-capture-lane).

### 6. Time the reference (`--benchmark-reference`)

`--benchmark-reference` measures one normal reference invocation per bundle test,
without adding engine executions. The engine still runs once and its output is
still compared, so a mismatch fails the test as usual; only their cost is left
out of the reference timing. It works independently of `--benchmark`, which times
the engine. Both flags may be enabled together; engine warmup and timed
iterations do not contribute to reference timings.

The flag applies to bundle tests only. Tests built on the C++ graph harness are
not measured: the `BUILD_CPP_GRAPH_TESTS` suites, which are being retired in
favour of bundles, and the default-built `ConvForwardSerializeRoundTrip` and
`ResampleBackward` tests. They run their reference as normal and print no
`[ REFERENCE BENCHMARK ]` line. A bundle test whose engine declines or fails, or
whose support claim stops it, never reaches a reference and records nothing. With
bundle tests off (`--no-bundles` or `HIPDNN_TEST_ALLOW_BUNDLES=0`) there is
nothing to measure, so the binary refuses the flag.

The metric is the incremental wall-clock cost of obtaining comparison-ready
expected outputs:

| Field | Includes |
|---|---|
| `prepare_ms` | Executor creation and applicability checking, reference output allocation, variant-pack setup, and any input transfer the reference needs. Inputs are shared with the engine, so filling or loading them is not included. Zero for golden outputs. |
| `execute_ms` | CPU/GPU reference computation, or loading and constructing golden expected-output tensors from their blobs. |
| `materialize_ms` | Making expected outputs available on the selected validator's host/device, including any required transfers. |
| `total_ms` | Sum of the three phases. |

Engine discovery, plan construction, engine execution, shared input generation
and loading, engine-output transfers, and numerical comparison are excluded.
Outstanding engine work is synchronized before starting reference timing;
reference device work is synchronized before stopping each phase. Synchronization
errors fail the test rather than triggering reference fallback.

Timings retain the harness's normal input reuse: an input already resident where
the reference needs it incurs no additional transfer. They include first-use
reference initialization or compilation where it occurs, but are not a
cold-cache or repeated-kernel microbenchmark. Golden output files are loaded
separately from shared inputs when this flag is enabled; filesystem cache state
affects their loading time. With the flag, golden blobs are read only when the
golden outputs are the reference that verifies the test; there an unreadable
blob fails the test with the same `tensor data failed to load` message as without
the flag. Without the flag every golden blob is read with the inputs, so a
corrupt blob fails a `gpu` or `cpu` run that would not compare against it, and
the same run passes with the flag.

For example, compare batchnorm inference CPU and GPU references on MLOps with
the same CPU validator, including the GPU reference's output download:

```bash
for reference in cpu gpu; do
  ./bin/hipdnn_integration_tests \
    --test-article /path/to/libhip_kernel_provider.so \
    --test-engine hipkernel:BatchnormInference \
    --test-config /path/to/hipkernel_BatchnormInference.toml \
    --gtest_filter='*BatchnormForwardInference*:*BatchnormFwdInference*:*BatchnormInference*' \
    --verification-mode "$reference" \
    --validator cpu \
    --benchmark-reference \
    --gtest_output="json:reference-${reference}.json"
done
```

`--verification-mode` selects the reference. Use `--verification-mode golden`
for bundles with golden outputs. `auto` reports whichever oracle actually ran,
including declined or errored fallback attempts.

Each attempted reference prints `[ REFERENCE BENCHMARK ]` with `reference`,
`status`, and `validator`. Completed measurements include `samples=1` and the
four timing fields. GoogleTest XML/JSON stores the same values as
`reference_benchmark_<cpu|gpu|golden>_<field>` properties. Status is `verified`,
`mismatch`, `declined`, or `error`; declined/error attempts have no timing samples
and must not be interpreted as zero-cost references.

`[ REFERENCE BENCHMARK SUMMARY ]` reports verified-test counts and summed
milliseconds per reference, resetting for each GoogleTest iteration. A run with
no verified measurements explicitly reports `measured=0`. Compare matching,
verified test names only; skipped or failed tests do not establish a speedup.
Repeat separate CPU/GPU invocations with distinct output files to estimate
variance, and keep validator placement and input-fill settings identical.

Two CTest checks cover the flag. `hipdnn_integration_tests_benchmark_reference_refusal`
needs no plugin and checks a refused combination; it is in the build tree and in
the installed CTest file. A provider lane that passes
`BENCHMARK_REFERENCE_SMOKE_FILTER` to `add_external_integration_test_target()`
gets `<lane>-benchmark-reference-smoke`, which runs that filter with the flag on
and fails unless at least one reference is verified and measured and the output
has no `[  FAILED  ]`, `FATAL:`, `Fatal error:` or `Error: zero tests ran` line.
CTest ignores the exit code of a check with a pass pattern, so a non-zero exit
after the summary that prints none of these still passes; a crash on a signal
still fails. The MIOpen lane runs
`quick_BatchnormFwdInference_Inference.*` this way in the quick tier. On a runner
with no HIP device, `hipdnn_integration_tests_benchmark_reference_refusal` still
validates CLI refusal before the HIP device check, while the smoke target skips
itself after CLI parsing.

### The build reads a copy of the bundles

CMake copies `integration-test-bundles/` into `build/lib/integration-test-bundles/`
**at configure time only**. The lanes, check targets and
`hipdnn_golden_data_tests` read that copy. After you add or edit a bundle or
sidecar, or run `dvc pull`, re-run CMake before you run the tests.
Alternatively, pass `--golden-data-dir` with the path to the source tree.
Otherwise, you test the old tree.

## Command-line reference — `hipdnn_integration_tests`

| Flag | Env var | Default | Purpose |
|---|---|---|---|
| `--test-article`, `--ta` | | plugin discovery | Path to the engine plugin (`.so` / `.dll`). The binary loads only that plugin. |
| `--test-engine`, `--te` | | none | Pin the run to one engine. If the engine is not loaded, the binary exits 1 before any test: `Error: Engine '<name>' is not loaded. Check the plugin path.` |
| `--test-config`, `--tc` | | none | The engine's TOML ([format](file-formats.md#engine-test-config--configengine_nametoml)). A missing path or invalid TOML exits 1. |
| `--verification-mode`, `--vm` | `HIPDNN_TEST_VERIFICATION_MODE` | `auto` | How bundle output is checked; see [Verification modes](#verification-modes). |
| `--validator` | `HIPDNN_TEST_VALIDATOR` | `auto` | Where the comparison runs: `auto` (follow the reference), `cpu`, `gpu`. |
| `--reference-executor` | `HIPDNN_TEST_REFERENCE_EXECUTOR` | `cpu` | Reference for C++ graph tests only. |
| `--reference-compute` | `HIPDNN_TEST_REFERENCE_COMPUTE` | `float` | Precision both reference executors (CPU and GPU) compute in for a node whose compute type is a floating-point type narrower than float (half, bfloat16, fp8, fp6, fp4): `float` computes it in float, `graph` keeps the node's own compute type. Float, double, integer, boolean and unset compute types are never changed. Applies to bundle and C++ graph tests; `hipdnn_golden_data_tests` reads the env var. See [Compute precision](OperationSupport-GpuReferenceImpl.md#compute-precision). |
| `--golden-data-dir`, `--gd` | `HIPDNN_TEST_GOLDEN_DATA_DIR` | `<exe>/../lib/integration-test-bundles/` | Bundle root. The path in the flag must exist. The binary does not check the path in the env var up front. |
| `--no-bundles` | `HIPDNN_TEST_ALLOW_BUNDLES` | bundles on | Register only the C++ tests compiled into the binary. If the env var is set, it takes priority over the flag in either direction. |
| `--enforce-support-claims[=true\|false]` | | on | Fail a test whose claim the engine breaks. See [Support-claim summary](#support-claim-summary). |
| `--write-support-claims` | | off | Authoring run: record which graphs the engine accepts into sidecars. See [Adding Tests](adding-tests.md#record-claims-with---write-support-claims). |
| `--skip-graph-validation` | | off | Pass as soon as the engine accepts the graph, without executing it or comparing outputs. A bundle is taken only to its applicability rung, whatever its `enforcement_level`, and **skips** when the engine declines. Needs `--test-engine` for bundles. It does not cap an [expected-rejection bundle](#expected-rejection-bundles): its plans are compiled, never executed. Support claims are still enforced; a claim is left `accepted`, never `confirmed`, because nothing was verified. |
| `--fail-on-unsupported` | | off | Fail instead of skip when no engine supports a graph. **C++ graph tests only.** |
| `--generate-support-matrix[=file]` | | off | Write a markdown matrix. **C++ graph tests only**; on a default build it writes an empty table. |
| `--capture-bundles <dir>` | | off | Dump compiled-in C++ graph tests as bundle JSON (see [Adding Tests](adding-tests.md#from-an-existing-c-graph-test)). |
| `--functional-coverage-out <path>` | `HIPDNN_TEST_OUTPUT_DIR` | off | Also write the end-of-run functional coverage and support-claim summaries as JSON. See [Functional coverage JSON](#functional-coverage-json---functional-coverage-out). |
| `--benchmark` | | off | Time each verified test. See [Time the engine](#4-time-the-engine---benchmark). |
| `--benchmark-iterations` | | 20 | Timed executions per test. Requires `--benchmark`. |
| `--benchmark-warmup` | | 30 | Untimed executions before timing. Requires `--benchmark`. |
| `--graph-capture` | | off | Capture each verified bundle test into a HIP graph and replay it. See [Check stream capture](#5-check-stream-capture---graph-capture). |
| `--graph-capture-first-execute` | | off | Capture the first execute of a freshly built plan in the Global, ThreadLocal and Relaxed stream capture modes and replay it. Fails the test if free device memory changes across the captured `execute()`. See [First execute](#first-execute---graph-capture-first-execute). |
| `--require-verified-on-arch <arch>` | | off | On the named base GPU architecture, require at least one numerical bundle comparison (golden, GPU or CPU reference). With `--graph-capture` or `--graph-capture-first-execute`, also require a verified replay. Skips and expected rejections do not count. |
| `--benchmark-reference` | | off | Time reference preparation, compute or golden-output loading, and expected-output transfers. See [Time the reference](#6-time-the-reference---benchmark-reference). |
| `--gtest_*` | | | Passed through to GTest. |

The binary refuses these flag combinations (exit 1):

- `--enforce-support-claims` or `--enforce-support-claims=true` without
  `--test-engine`.
- `--write-support-claims` together with `--enforce-support-claims` or `=true`.
- `--write-support-claims` without `--test-article`, or without a bundle root
  (`--golden-data-dir` or `HIPDNN_TEST_GOLDEN_DATA_DIR`).
- `--benchmark-iterations` or `--benchmark-warmup` without `--benchmark`, or
  `--benchmark-iterations` less than 1, or `--benchmark-warmup` less than 0.
- `--benchmark` or `--benchmark-reference` together with
  `--skip-graph-validation`, `--capture-bundles` or `--write-support-claims`.
  These modes do not execute the graph or the reference.
- `--graph-capture` or `--graph-capture-first-execute` together with
  `--benchmark`, `--skip-graph-validation`, `--capture-bundles`,
  `--write-support-claims`, `--no-bundles` or `HIPDNN_TEST_ALLOW_BUNDLES=0`.
- `--graph-capture` together with `--graph-capture-first-execute`.
- `--benchmark-reference` with bundle tests off (`--no-bundles` or
  `HIPDNN_TEST_ALLOW_BUNDLES=0`). The flag measures bundle tests only.
- `--require-verified-on-arch` with an empty base architecture, or together with
  `--skip-graph-validation`, `--no-bundles` (`HIPDNN_TEST_ALLOW_BUNDLES=0`),
  `--capture-bundles`, or `--write-support-claims`.

`--enforce-support-claims=false` is accepted in every combination. If
enforcement is only inherited and there is no `--test-engine`, the run
enforces nothing and prints no claim summary.

If the machine has no HIP device, the binary prints
`No HIP devices available; skipping …` and exits 0 after CLI parsing and
argument validation.

Bundle inputs of at least 2^14 elements (float, half, bfloat16 and double) are
generated on the device with rocRAND. Smaller tensors, sub-byte types and fixed
fills use the host RNG. Device-filled values differ from the host fill's, so a
failure that you saw with them reproduces bit for bit only on the same path.
Set `HIPDNN_TEST_HOST_INPUT_FILL=1` to force the host fill for every input.
A build without rocRAND always uses the host fill.

## `hipdnn_golden_data_tests`

This binary recomputes every bundle that has golden data with a reference
executor. It compares the result with the checked-in `.bin` files. It uses no
plugin, no engine and no claims. It validates **our data**, not a provider.

```bash
build/bin/hipdnn_golden_data_tests                        # both references
build/bin/hipdnn_golden_data_tests --reference cpu        # host only, no GPU needed
build/bin/hipdnn_golden_data_tests --gtest_filter='quick_*'
```

| Flag | Default | Purpose |
|---|---|---|
| `--reference cpu\|gpu\|both` | `both` | Which reference suites to register (`…_CpuRef`, `…_GpuRef`). |
| `--golden-data-dir`, `--gd` | as above | Bundle root. |
| `--validator` | `auto` (host) | Where the comparison runs. `gpu` needs a device, even for the CPU suite. |
| `--test-config`, `--tc` | none | The binary accepts it, but the harness applies neither the skips nor the tolerances of the TOML. |

A registered test has no skip path in its body. The harness registers a test
only if the bundle has golden data **and** every node in its graph is in the
required-op set of that reference
(`src/harness/reference-validation/ReferenceOpCoverage.hpp`). Therefore, a
reference that cannot run a registered graph is a failure. Bundles outside the
set of a lane are absent from that lane. The harness prints the counts, and the
ops responsible, at registration. With both lanes selected (the default), a
bundle with golden data that neither lane registered a test for fails as
`<bundle>_Unvalidated`. A tree whose `.bin` files were never pulled registers
nothing and says so. It is registered once, not per provider.

A bundle can disable a reference lane with `no_cpu_reference` or
`no_gpu_reference` in its metadata. That lane then registers a visible **skip**
test for the bundle, and the skip message names the flag. The skip counts as
accounted for, so the bundle does not fail as `<bundle>_Unvalidated`. If the same
lane also lists the bundle in `knownReferenceGaps()`
(`ReferenceOpCoverage.cpp`), the lane registers a **failing** test that names
both the flag and the gap entry. Remove the gap entry: it would otherwise go
silently dead.

## Test tiers

Tiers limit how long a run takes. A bundle's tier is its top-level directory
(`quick/`, `standard/`, `comprehensive/`, `full/`), which becomes the prefix of
its GTest suite name. A C++ test's tier is its GTest instantiation prefix.

The table shows what each CTest tier selects in the provider lanes. It applies
to the miopen and hipblaslt files. The ASM_SDPA lane narrows the
bundle patterns to `*Sdpa*`, uses `Smoke/*Sdpa*` as its only tier-prefixed C++
pattern, and its `full` tier is `*Sdpa*`. The hip-kernel-provider gfx950
attention lanes and gfx942 unified 3D lane (see
[Tier YAML files](file-formats.md#tier-yaml-files--test_categoriesyaml)) select
only the `*_SdpaFwd_Default.*` and `*_SdpaFwdPlan_*` bundles in every tier,
`full` included. The gfx942 dense lane also selects the BSHD stats bundles
`*_SdpaFwd_bshd_*_stats_*`. The FlyDSL SDPA lanes select the `*_SdpaFwd_*` and
`*_SdpaFwdPlan_*` bundles. The miopen and hipblaslt files exclude
`*_SdpaFwdPlan_*` from every tier:

| CTest label | Bundle suites | C++ tests | Other labels on the suite |
|---|---|---|---|
| `quick` | `quick_*` | `Smoke/*`, `Quick/*` | `pre-commit`, `smoke` |
| `standard` | `quick_*`, `standard_*` | `Smoke/*`, `Quick/*`, `Standard/*` | `pr`, `precheckin` |
| `comprehensive` | `quick_*`, `standard_*`, `comprehensive_*` (not `full_*`) | the above, `Comprehensive/*`, and untiered `Integration*` | `nightly`, `extended` |
| `full` | everything (`*`) | everything | `all` |

Each lane YAML also defines an `ffm-quick` category (labels `ffm-quick`,
`ffm-full`). This is the fast-feedback tier. It is not a superset of `quick`.
It differs for each lane:

- miopen selects `quick_*`, `Smoke/*` and `Quick/*`, the same as its quick tier.
- ASM_SDPA selects the `*Sdpa*` subset of those.
- hipBLASLt selects only `Smoke/*`, `Quick/*` and `TestCpu*GoldenReference*`,
  so its `ffm-quick` runs no bundles.

Because `-L` is a regex, `-L quick` also selects these suites
([above](#1-ctest-by-tier-what-ci-does)).

The hip-kernel-provider FlyDSL lanes (`hipkernel_flydsl_*_test_categories_integration.yaml`)
define neither `quick` nor `ffm-quick`: no FlyDSL device test runs in those tiers, so
each lane registers `standard`, `comprehensive` and `full` only.

The timeouts come from `execution_settings.category_timeouts` in each YAML file.
They are different in each file.

### How tiers cascade

A higher tier includes the lower ones only because each YAML category **lists**
the patterns of the lower tiers. CTest labels do not inherit:

```
ctest -L quick           →  quick
ctest -L standard        →  quick + standard
ctest -L comprehensive   →  quick + standard + comprehensive bundles, plus untiered C++ tests (not full bundles)
ctest -L full            →  everything
```

If a category does not list the pattern of a lower tier, it silently drops that
tier. Check the file you use. Two consequences for C++ tests in the provider
lanes follow:

- To run in PR tiers, a test must be instantiated under `Smoke`, `Quick` or
  `Standard`.
- A test with **no** tier prefix runs only from `comprehensive` up.

### The project's own binaries

`dnn-providers/integration-tests/test_categories.yaml` (for the harness unit
tests and `hipdnn_golden_data_tests`) writes its quick tier as an exclusion: `*` minus
`Standard*`, `Comprehensive*` and `Full*`, minus the unit tests that need a device (suite
names with the marker `Device`, for example `TestGpuMatmulPlanPureDeviceFp32`), which
compile GPU kernels. Therefore any other test without a tier prefix goes into quick. If
the quick tier starts to time out, look for a large shape that has no prefix, or for a
device test whose suite lacks the marker. Standard takes the device tests except those
instantiated with a `Comprehensive` prefix, which run in the comprehensive tier.

`test_categories_gpu_ref.yaml` (for `hipdnn_gpu_ref_tests`) does the opposite: quick is
an opt-in list (`Quick/*` plus a short list of named tests, one fp32 case per kernel
family) and standard is the catch-all, so a new test runs in standard. The
`hipdnn_gpu_ref_tests_tier_partition` and `hipdnn_integration_tests_unit_tests_tier_partition`
CTest checks fail when a test of the binary runs in no tier or in two, or when a pattern of the
YAML breaks the shared parser's pattern rule. The unit-test check also runs the quick tier with
no visible device (`HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` set to -1) and fails when
that run exits non-zero or a test skips for lack of a device; as a control it fails when no
standard test skips in the same environment, because the device is then not hidden. They run
in the superbuild lane (they carry no tier label).
In GTest filter syntax, only the first `-` starts the negative list. A `:-`
between patterns does not negate.

## What decides whether a test runs

There are six independent layers, from outside to inside. A test runs only if
it passes all of them.

| # | Layer | Decided | Effect |
|---|---|---|---|
| 1 | Build options (`-DBUILD_CPP_GRAPH_TESTS`, op enables) | configure | A test not compiled cannot be selected. C++ graph tests are **off by default**. |
| 2 | `exclude_gpu` in the tier YAML | configure (suites) and `ctest` (selection) | Adds per-arch variant suites (`…_<category>_<arch>_suite`, label `ex_gpu_<arch>`) carrying that arch's negative patterns, or `DISABLED` for `"*"`. To pick the variant, use `-L ex_gpu_<arch>`. A plain `-L quick` also runs the unfiltered suite. See `shared/ctest/README.md`. |
| 3 | `ctest -L` / `-LE` / `-R` | ctest invocation | Selects suites by label or name. |
| 4 | `--gtest_filter` (from the YAML, or yours) | binary start | Selects cases by GTest name. Bundles that the filter excludes are dropped **before** they are loaded, which keeps startup fast. The harness applies the filter to each sweep folder by its suite name before it parses the `sweep.json`. It does not parse the `sweep.json` of a folder that the filter cannot select: it reads the file only to count its cases. With `--write-support-claims`, the harness parses every folder. The harness also parses a `sweep.json` when the case count cannot read its structure. |
| 5 | Metadata guards and TOML `test_skips` | `main()` (for `"*"`) or each test's `SetUp()` | Skip on VRAM, arch-locked golden data, or a recorded engine limitation. A matching `test_skips` entry with exact filter `"*"` exits `main()` with status `0` before plugin loading and bundle parsing (unless `--write-support-claims`, `--generate-support-matrix`, `--gtest_list_tests`, `--gtest_output`, or `--gtest_stream_result_to` is active). |
| 6 | The engine's ranked list | each test body | The engine declines the graph → the case is skipped (or fails if a claim promised support). |

A bundle that fails to load (bad JSON, a sweep case with a missing placeholder
or metadata block, a bad `golden.path`) never reaches these layers. The harness
drops it from registration with an `ERROR` log line, and the test count is
lower. Three kinds of failure are different. They fail as a registered test, with
the reason in the message: a malformed `.meta.json` or sweep-case `metadata`
block (a `BundleMetadataError`), and a tensor blob that is unreadable or has the
wrong size. The harness reads blobs when the test that needs them runs, not at
registration. The third is a bundle that sets `expected_rejection` and cannot
load: it is a red `Failed to load expected_rejection bundle …` test, because the
engine can reject only a bundle that loads
([details](#expected-rejection-bundles)). See [File Formats](file-formats.md#where-each-format-is-enforced).

## Verification modes

After an engine runs a bundle, the harness compares its output with an oracle.
`--verification-mode` chooses the oracle:

| Mode | Oracle |
|---|---|
| `auto` (default) | golden data → GPU reference → CPU reference, first available wins; **fails** if none can verify |
| `golden` | golden data only; **fails** a bundle with no golden data |
| `gpu` | the GPU reference executor (no DVC pull needed); **fails** if it cannot run the op |
| `cpu` | the CPU reference executor (no DVC pull needed); **fails** if it cannot run the op |

Which operations, datatypes and layouts each reference executor can run is documented in
[GPU Reference Implementation - Operation Support](OperationSupport-GpuReferenceImpl.md) and
[CPU Reference Implementation - Operation Support](../../../projects/hipdnn/docs/OperationSupport-ReferenceImpl.md).

The comparison runs where the expected values are: on the device for a GPU
reference, and on the host for a CPU reference or golden data.
`--validator cpu|gpu` overrides this for the whole run. With `gpu`, the run
needs a device even for golden or CPU-reference comparisons. Only the pass/fail
decision moves. The host always builds the failure reports. A
`[[validator_overrides]]` entry that uses `allclose_matching_infinities` has a
host validator only in a C++ graph test. A comparison that resolves to the
device therefore fails that tensor
([details](file-formats.md#engine-test-config--configengine_nametoml)). In a
bundle test, the `allclose` comparison of a floating-point output treats two
infinities of the same sign as equal on the host; on the device this applies
only to `FLOAT`, `HALF`, `BFLOAT16` and `DOUBLE` (an FP8 output is graded
host-only, same as a C++ graph test), and a `DOUBLE` output that fails the
device check only on double-precision drift is re-graded by the host's float
arithmetic, as it already is at the host site. The
comparison of a ragged output, or of an output with `live_rows`, runs on the
host under `auto` and `cpu`. The
`hipdnn_golden_data_tests` binary replaces the retired `golden-check` mode.

**SDPA Philox dropout.** No reference can reproduce an engine's random stream, so a
forward or backward graph with `dropout_probability` is verified through its `rng_dump` output
([SEM-015](../../../projects/hipdnn/docs/SdpaSemanticsRegister.md)). An engine that
claims Philox dropout must write its keep mask (FLOAT, 1 = keep, 0 = drop) to
`rng_dump`. The harness checks that every value is 0 or 1 and that the keep rate is
within a 6-sigma binomial bound of `1 − p`. It then copies the mask into the reference
run, which applies it as an explicit dropout mask (scale `1 / (1 − p)`; the backward also
scale_inv `1 − p`), and compares every output except
`rng_dump`. Without `rng_dump` the references decline the graph. Golden data cannot
verify Philox dropout.

The `enforcement_level` metadata of a bundle can stop verification early on
purpose. `applicability` passes after the engine accepts the graph. `buildable`
passes after its plans compile.

### Bundle-disabled references

A bundle can switch off a reference executor with `no_cpu_reference` or
`no_gpu_reference` in its metadata
([format](file-formats.md#disabling-a-reference-oracle--no_cpu_reference-and-no_gpu_reference)).
The harness then never creates or probes that reference.

| Mode | A reference is disabled | Both references are disabled |
|---|---|---|
| `auto` | The chain skips it. If nothing else verifies the bundle, the failure message lists it as `<CPU\|GPU> reference (disabled by bundle metadata)`. | Only golden data can verify. If the `.bin` files are not on disk, the test **skips** with `golden data not pulled; bundle disables both references`. |
| `cpu` or `gpu` naming the disabled reference | The test **skips** before the engine runs. The message names the flag. | Same skip. |
| `golden` | Unchanged. | Unchanged: a bundle with no golden data on disk still **fails**. |

A bundle that disables both references must declare golden data. If it does
not, the bundle fails to load.

### Expected-rejection bundles

A bundle with `expected_rejection: true` is an invalid graph on purpose
([format](file-formats.md#expected-rejection-bundles)). The test passes when the
engine under test **rejects** it. The harness never fills inputs, executes,
compares, or reads golden data for it. Every CI lane pins `--test-engine`, so each
lane checks its own engine.

| Outcome | When | Output |
|---|---|---|
| Pass, stage `ranked_list` | The ranked-engine query resolved (`OK` or `GRAPH_NOT_SUPPORTED`) and the engine is not in the ranked list. | `[ VERIFIER ] rejected(ranked_list): <bundle path>` |
| Pass, stage `plan_build_declined` | The engine is ranked, but plan build (`create_execution_plans`, `check_support`, `build_plans`) declines. | `[ VERIFIER ] rejected(plan_build_declined): <bundle path>` |
| Pass, stage `plan_build_failed` | The engine is ranked, but plan build fails. | `[ VERIFIER ] rejected(plan_build_failed): <bundle path>` |
| **Fail** | The plans build. | `Engine X accepted expected-rejection bundle <path>: it is ranked and its plans build` |
| **Fail** | The ranked query did not resolve. Acceptance is unknown, so the bundle cannot pass. | The test fails. |
| **Fail** | Graph deserialization (`from_binary`) failed. | `expected-rejection bundle never reached an engine` |
| **Fail** | The bundle cannot load. | `Failed to load expected_rejection bundle …` |
| **Fail** | A support claim names the bundle or case (an authoring error). | The test fails; the claim must go ([format](file-formats.md#expected-rejection-bundles)). |
| **Skip** | The run has no `--test-engine`. The result is unverifiable. | `expected_rejection requires --test-engine` |

The `[ VERIFIER ] rejected(<stage>): <bundle path>` line is printed on the
per-test line. The coverage summary counts it as `rejected` in the `Verified by:`
line ([Test coverage summary](#test-coverage-summary)). It is not unverifiable
and gets no shallow-pass complaint.

A lane whose engine has no support for the op **rejects vacuously**: the graph is
absent from its ranked list, so the lane passes at `ranked_list`. That is
expected. For the meaningful check, read the lane of the engine that supports the
op. The valid twin of the bundle, a claimed sweep case that passes in the same
lane, is the positive control.

To read a failing one:

- `Engine X accepted expected-rejection bundle …` — engine X ranked the graph
  and built its plans, so the invalid property is not one that X rejects. Either
  X now accepts it, or the bundle never described an invalid graph for X.
  Compare against the valid twin and pick a property that X checks
  ([Add an expected-rejection bundle](adding-tests.md#add-an-expected-rejection-bundle)).
- `expected-rejection bundle never reached an engine` — the graph does not
  deserialize, so no engine saw it. The invalidity is schema-level. Make it
  engine-visible.
- `Failed to load expected_rejection bundle …` — read the reason after it. The
  JSON or graph is malformed, or the metadata or golden declaration is wrong.

## Reading the output

A run of `hipdnn_integration_tests` ends with up to four blocks, in this order.
The first two go to **stdout**. The last two go to **stderr**. Capture both.

### Unverifiable bundles

```text
==== REFERENCE EXECUTOR ERRORS (n) ====
==== UNVERIFIABLE BUNDLES (n) ====
```

- **Unverifiable bundles** ran on the engine with no oracle available (no golden
  data, and no reference executor supports the op). **They fail** with an
  `Unverifiable: …; tried: …` message. It names each oracle that the harness
  tried and why it could not help. The engine's output was not checked, so the
  bundle is untested, not skipped. To quarantine such a bundle until it has golden
  data or a reference, exclude it in the provider's
  `test_categories_integration.yaml` with a comment that says why. Other
  `Unverifiable:` outcomes (inputs that cannot be filled, a bundle with no
  outputs) are not about the oracle and stay skips.
- **Reference executor errors** are bugs in a reference executor that should
  have handled the op. In `auto` mode, a GPU-reference error falls back to the
  CPU reference. An error in the last oracle tried fails the test. An error in
  an explicit `--verification-mode gpu|cpu` also fails the test. That failure
  shows the reference error, and the bundle is not listed under
  `UNVERIFIABLE BUNDLES`.

### Support-claim summary

```text
==== SUPPORT CLAIM SUMMARY (ENFORCING) ====
{ "support_claim_summary": { … } }
```

The run prints this block when it pinned an engine with `--test-engine` and
found at least one bundle with a sidecar (or recorded a verdict).
`--write-support-claims` runs do not print it. The header says `ENFORCING` or
`WARNING ONLY -- NOT ENFORCED`. The JSON is sorted, so two runs over the same
tree print the same document. These keys matter to a developer:

| Key | Meaning | What to do |
|---|---|---|
| `claim_failures` | `CLAIM_BROKEN`: a sidecar claims the engine accepts this graph on this arch and platform, and it no longer does. `QUERY_ERRORED`: the support query failed, so acceptance is unknown. When enforcing, these fail the test. | `CLAIM_BROKEN`: fix the engine. If you intend to drop support, [retract the claim](adding-tests.md#retract-a-claim). `QUERY_ERRORED`: investigate the error. Do not retract the claim because of it. |
| `failed_in_use` | A **claimed** cell: the engine accepted the graph, then the test failed (execution or comparison). The run is already red for the real reason. | Fix the engine, or retract the claim until it is fixed. |
| `unclaimed_support` | The engine accepts graphs that no sidecar claims — support that exists but is not written down. `reached` / `required` show how far each graph got. Only bundles that have a sidecar can appear here. This key does not fail the run. | **Update the sidecars**. See [Updating support claims](adding-tests.md#updating-support-claims). Be careful with entries whose `reached` is below `required`: the engine accepts them, but nothing verified the result. |
| `unenforced.no_applicable_claim` | Graphs with a sidecar that the run read but that claims nothing for this arch and platform (empty sidecars count here). | If `verdicts` are all zero, this run enforced nothing. This is expected on a new arch or where sidecars are still empty. |
| `unenforced.not_selected`, `skipped_before_run`, `not_opened` | Graphs with sidecars that this run did not check: filtered out, skipped in `SetUp()`, or failed to open. | Expected on a filtered lane. In other cases, investigate. |
| `harness_defects` | Anything above zero is a harness bug. | File an issue against the integration-test harness with the summary attached. |
| `verdicts.confirmed` / `verdicts.accepted` | Counts. `confirmed`: claims that held **and** reached the depth that the `enforcement_level` of their bundle requires. `accepted`: the engine accepted the graph but nothing verified the result (see `UNVERIFIABLE BUNDLES`). | Use `confirmed` for a published support matrix. |

`not_selected`, `skipped_before_run` and `harness_defects.missed_query` appear
only when `counters_consistent` is `true`. For the full key list, the coverage
ladder, and the harness lifecycle behind
the verdicts, see
[Support Claim Enforcement](support-claim-enforcement.md#reading-the-summary).

The harness checks claims only for the engine under test, only on the running
arch and platform, and only for bundles. C++ graph tests have no sidecars.

### Test coverage summary

```text
==== TEST COVERAGE SUMMARY ====
Passed:  2457 / 5638 (43.6%)
Skipped: 3181
Failed:  0
```

Each verification test body prints the oracle that graded it between its
`[ RUN ]` and result lines. The coverage summary totals them:

```text
[ VERIFIER ] gpu_ref: .../quick/SdpaFwd/bshd/fp16/hd64_nomask_mqa/Small.json
...
Verified by: golden 0, gpu_ref 9, cpu_ref 0, rejected 0, none 3
```

`golden`, `gpu_ref` and `cpu_ref` name what the harness compared the outputs
against, whether the comparison passed or failed. `rejected` counts
[expected-rejection bundles](#expected-rejection-bundles) that the engine
rejected; each prints `[ VERIFIER ] rejected(<stage>): <bundle path>` with the
stage `ranked_list`, `plan_build_declined` or `plan_build_failed`. `none` means the harness
compared nothing. Causes: a skip (the engine declined, or no reference could
run the op), a failure before the comparison, or a bundle whose
`enforcement_level` stops before the comparison. With `--gtest_repeat=N`, the
line counts the last iteration, as do the Passed, Skipped and Failed counts
above it.

**Check all three counts, not just the exit code.** A run that skips every case
is green. To tell an expected skip from a regression, read the skip reasons:

- `[arch <gcnArchName>] <reason>` — a TOML `test_skips` entry: a recorded,
  known limitation.
- `Engine could not execute bundle "<path>": Engine <NAME> does not support this
  graph (…)` — the engine declined the graph. If the cell has no claim, this
  is only a skip. If the cell has a claim, this is a `CLAIM_BROKEN` failure.
- `Bundle requires N MB VRAM …` / `Golden data generated on <arch> …` —
  metadata guards: this machine cannot host the case.
- `golden data not pulled; bundle disables both references` — the bundle
  disables both reference executors and declares golden data, but no `.bin`
  file is on disk (DVC not pulled). Nothing could verify the output, so the
  test skips before it fills inputs or runs the engine.
- `expected_rejection requires --test-engine` — the bundle sets
  `expected_rejection`, and an unpinned run cannot say which engine rejected it.
  It is unverifiable, so it skips. Pin an engine. See
  [Expected-rejection bundles](#expected-rejection-bundles).
- An explicit `--verification-mode=cpu|gpu` skip — the bundle disables the
  reference that you named, and the message names the flag. See
  [Bundle-disabled references](#bundle-disabled-references).

### Hard stops

| Message | Meaning |
|---|---|
| `Error: zero tests ran.` followed by `registered: N … discovered: N … selected: 0 …` | Nothing ran. `discovered: 0` is a discovery problem (wrong plugin, wrong bundle root). If bundles were discovered and the filter excluded them all, it is a filter problem: the line also says how many bundles `--gtest_filter` excluded before loading. The one expected cause is GTest sharding (`GTEST_TOTAL_SHARDS` / `GTEST_SHARD_INDEX`). If GTest printed `Note: This is test shard K of M.`, the shard can be empty because there are more shards than tests that the filter matched. In that case, the `selected:` line also reads `nothing matched --gtest_filter`, although the filter did match. In all other cases, this is a configuration bug. Exit 1. |
| `FATAL: --enforce-support-claims is active and N graph(s) carrying support` (continues over several lines) | Graphs with sidecars ran but the harness never queried any of them: enforcement verified nothing. Usually every one of them failed to open. Exit 1. |
| `support claims exist for X but were never queried` | A code path skipped the claim query: a harness bug, not a data problem. |
| `Error: --enforce-support-claims requires --test-engine …` | No engine named to check claims against. |

The zero-tests guard applies only when bundles are enabled **and** you gave
`--test-engine` or the bundle root exists.

### Functional coverage JSON (`--functional-coverage-out`)

With `--functional-coverage-out <path>` or `HIPDNN_TEST_OUTPUT_DIR=<dir>` (`--functional-coverage-out`
takes precedence), the run also writes the functional coverage and support-claim summaries above as JSON
(distinct from line/branch code coverage):

- **File path** (`--functional-coverage-out my_summary.json`): writes that exact file path directly.
- **Directory** (`--functional-coverage-out <dir>/`, an existing directory, or `HIPDNN_TEST_OUTPUT_DIR=<dir>`):
  atomically reserves a flat per-invocation file so multiple engines and retries in one job never overwrite
  each other:

```text
<dir>/functional_coverage-<engine>-<epoch-ms>-<n>.json
```

(or `functional_coverage-<epoch-ms>-<n>.json` when no `--test-engine` is pinned). TheRock's test jobs point
`HIPDNN_TEST_OUTPUT_DIR` at the directory they collect and upload to S3 after the tests, whether the tests
passed or failed; the collector job summary links to the uploaded files.

| Key | Content |
|---|---|
| `schema_version` | `1`. |
| `run` | `engine` (empty without `--test-engine`), `arch`, `platform`, `gtest_filter`. |
| `exit_code` | The binary's exit code. |
| `test_coverage` | `total`, `passed`, `skipped`, `failed`: the TEST COVERAGE SUMMARY counts. |
| `verified_by` | `golden`, `gpu_ref`, `cpu_ref`, `rejected`, `none`: the `Verified by` line. |
| `graph_capture` | `replayed`, `mismatch`, `declined`, `failed`, `allocated`. Only with `--graph-capture` or `--graph-capture-first-execute`. |
| `support_claim_summary` | The same object as the support-claim summary block. Only when that block printed. |

The run also writes the report when it stops at `Error: zero tests ran.`, with
`exit_code` 1 and zero counts. It writes none for the other hard stops, which exit
before any test runs. A report that cannot be written prints
`WARNING: could not write functional coverage report …` and does not change the exit code.

## Runs that look green but are not

| Symptom | Why it is not a pass |
|---|---|
| `No HIP devices available; skipping …`, exit 0 | No GPU: nothing ran, no claim was checked. |
| `ctest -L <label>` prints `No tests were found!!!`, exit 0 | This is the CTest default `--no-tests=ignore`. Possible causes: a misspelled label, the wrong build directory, or a tier whose only suites are `DISABLED`. When you write a script, add `--no-tests=error`. |
| A green `ctest --output-on-failure` run | The run did not print the summaries; see [Seeing the output of a passing run](#seeing-the-output-of-a-passing-run). |
| `WARNING: Bundle tests are enabled but …` / `WARNING: No bundles could be loaded from …` | No bundles registered; only compiled-in C++ tests ran. |
| Fewer tests than expected, with `ERROR` lines at registration | Bundles that failed to load were dropped, not failed. |
| `[  PASSED  ] 0 tests.` from GTest | A filter matched nothing. When bundles are enabled, `hipdnn_integration_tests` turns this into `Error: zero tests ran.` With `--no-bundles`, and in other binaries, the run stays green. |
| `Skipped` equals the total | The engine declined everything, or a TOML skip covers everything. Read the skip reasons. A claim-free graph that the engine silently stopped supporting looks the same. |
| `verdicts` all zero while `no_applicable_claim` > 0 | Sidecars exist but claim nothing for this arch/platform, so nothing was enforced. |
| Header says `WARNING ONLY -- NOT ENFORCED` | `--enforce-support-claims=false`: the run reported broken claims and did not fail them. |
| A run without `--test-engine` | No claim summary at all, and results can come from a different engine. |
| A C++ graph test "does not run" | Expected: C++ graph tests build only with `-DBUILD_CPP_GRAPH_TESTS=ON`. |
| New bundles or sidecars do not show up | The build reads a configure-time copy; re-run CMake. |
| `auto` mode, no `dvc pull` | The golden comparison silently fell back to a reference executor. To require golden data, use `--verification-mode golden`. |
| `expected_rejection requires --test-engine` skips | The run pinned no engine, so no expected-rejection bundle was checked. Pin `--test-engine`. |
| `golden data not pulled; bundle disables both references` skips | The bundle sets `no_cpu_reference` and `no_gpu_reference`, so only golden data can verify it, and the `.bin` files are not on disk. Nothing was verified. Run `dvc pull` and re-run CMake. |
| `hipdnn_golden_data_tests` registers nothing | Golden `.bin` blobs were not pulled (or were pulled after configure). |

## In CI

- `.github/workflows/hipdnn-superbuild-ci.yml` runs `dvc pull --recursive` on
  the bundle tree before configuring (Linux and Windows lanes) and fails the lane
  when the pull produces no golden blob. It then configures with
  `-DROCM_LIBS_ENABLE_ROOT_CTEST=ON` and runs `ctest --test-dir build
  --output-on-failure`, which runs every registered lane and enforces claims.
- TheRock Multi-Arch CI fetches the rocm-libraries DVC data while fetching
  sources (`--dvc-projects`), and the fetch fails when a blob is missing, so its
  test jobs run `hipdnn_golden_data_tests` with golden data.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Engine 'X' is not loaded. Check the plugin path.` | `--test-article` is wrong, or `--test-engine` is misspelled. |
| `Error: Article path does not exist` / `Config path does not exist` | Fix the path. The binary resolves both paths before it loads anything. |
| `WARNING: Bundle tests are enabled but the data directory does not exist: <dir>` | `--golden-data-dir` / `HIPDNN_TEST_GOLDEN_DATA_DIR` is wrong, or the build has no bundle copy (re-run CMake). |
| `WARNING: Bundle tests are enabled but no bundles were found in <dir>` / `WARNING: No bundles could be loaded from <dir>` | The root is empty, or every bundle failed to load. Look for `ERROR` lines above. |
| Bundles missing only in this run | `--no-bundles` or `HIPDNN_TEST_ALLOW_BUNDLES=0`. |
| `Bundle name collision: '…' produced by both:` | Two bundle paths sanitize to the same GTest name; rename one. |
| `verification-mode=golden was requested but this bundle has no golden data` | `dvc pull` the op and re-run CMake, or use `--verification-mode=auto`. |
| `verification-mode 'golden-check' has been retired` | Run `hipdnn_golden_data_tests`, and unset `HIPDNN_TEST_VERIFICATION_MODE`. |
| `STATUS_DLL_NOT_FOUND` / `0xc0000135` on Windows | Put the ROCm `bin` and `build/bin` directories on `PATH`. |
