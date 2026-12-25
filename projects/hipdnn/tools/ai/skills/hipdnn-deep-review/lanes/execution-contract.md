# Lane: execution contract (`EXEC`)

Find memory allocation, synchronization and graph-capture breakage that the change adds to hipDNN or a provider. The public
contract is the section *Execution contract for engines* of `projects/hipdnn/docs/PluginDevelopment.md` (engine authors) and
`projects/hipdnn/docs/user-guides/how-to/capture-hipgraph.rst` (users); cite it in `Expected:`.
The lane applies it as follows:

1. **No allocation, no sync.** hipDNN and providers allocate no device or pinned host memory outside the caller's variant pack
   and workspace, and do not synchronize, at any stage: applicability or support query, options or workspace query, plan build,
   execute, serialization or deserialization, plan destroy. *Synchronize* means device, stream or event sync, a blocking copy or
   memset, `hipFree` or `hipHostFree`, a host-consumed device-to-host readback, and `hipMemcpyAsync` from pageable host memory.
2. **Code objects.** Kernel code objects load at plan build or deserialization and may unload at plan destroy. Loading inside
   `execute()` is a violation.
3. **Host heap.** Host heap is allocated at build. `execute()` uses only small bounded temporaries freed before it returns: no
   growing cache, never pinned memory.
4. **Benchmarking is exempt.** Benchmarking only (the benchmark knob or `HIPDNN_FORCE_BENCHMARKING`, ingestor first-execute
   sampling with benchmarking on, `Graph::autotune()`, `execute_timed_ext`, `PROFILING_CONTROL_EXT`, the cuDNN shim's
   `time_sorted_plan`) may synchronize and allocate timing memory, except the benchmark-plan cases of *Method* step 12. Handle
   creation and destruction may allocate only persistent library state (for example hipBLASLt reduction synchronization flags),
   never scratch or workspace.
5. **Capture is the default.** Every engine supports capture of `execute()`, including the first execute, in Global,
   ThreadLocal and Relaxed modes with default settings, and reports `SUPPORTS_GRAPH_CAPTURE`. Where a provider integrates a
   library whose behavior hipDNN cannot control, the allocation, synchronization or capture behavior that library imposes is
   documented in `capture-hipgraph.rst` or the provider's docs, and its engines do not report the note unless they capture.
   Today the documented behaviors are MIOpen's and hipBLASLt's (*Delegated libraries*). Behavior not documented there is a
   violation. Only the documented behavior is covered, never other allocation or sync. The note concerns `execute()` only.
6. **By-value scalars.** A pass-by-value scalar frozen into a capture is documented behavior, not a finding. A by-value-only RNG
   seed or offset with no device-tensor form is.
7. **Lifetime.** Plans, the capturing handle, workspace and buffers outlive replays; replay-after-destroy is never an argument.
   Workspace arrives uninitialized; engines zero what they read on the stream. Plans own what their captured work references: a
   module, table or buffer lives as long as the plan. A provider or process cache, trim or reset that can evict or unload one
   while a plan holds it is reported; follow RAII unload guards (`HipModuleGuard`, `KpackModule`, `Program`) to their
   destructors and to what triggers them. Replay after the caller destroys a plan, handle, workspace or buffer stays out of
   scope: those objects are caller-owned.
8. **Cross-thread hazard.** An allocation, free or module unload on one thread, in default Global capture mode, during another
   thread's Global capture invalidates that capture. This is why build, destroy and handle create are in scope.

Inputs beyond the packet: Orient's **Options and guards** (the flags that ship the code, below) and the optional
`Contract knowledge:` field (*Contract knowledge* below).

## Stages

Classify every hit by the stage that reaches it. A call counts only when it is reachable from a public entry point.

| Stage | Entry points |
|---|---|
| Applicability | `is_supported_ext`, `create_execution_plans`, matchers, `isApplicable`, `graph_match` |
| Options | knob and workspace queries, `getMaxWorkspaceSize` |
| Build | `build*`, plan builders, pack `prepare()`, plan constructors |
| Execute | `execute`, pack `launch()`, everything they call, first-execute lazy paths |
| Serialize | `serialize_compiled_plan`, `deserialize_compiled_plan`, `restoreLaunch` |
| Destroy | plan, program and module-cache destructors; module-cache `clear`, evict, trim and capacity paths; RAII unload guard destructors (`HipModuleGuard`, `KpackModule`, `Program`) |
| Handle | handle create and destroy: `hipdnnCreate`, `hipdnnEnginePluginCreate`, provider handle constructors and destructors, delegated-library `*Create` and `*Destroy` (`hipblasLtCreate`, `rocblas_create_handle`, `miopenCreate`) |

Applicability and Options queries are shape-only: they read the graph, descriptors and device properties, and do not compile,
load code or construct a full plan. A query that does is `query-prep`. Plan build and explicit preparation (deserialization) may
load code (contract 2).

At Handle, contract 1 does not apply: persistent per-handle state is exempt (*Exempt*), and only the `cross-thread` items are
reported.

## Method

1. Inventory the runtime and library calls the change adds or makes reachable:
   `grep -noE '\b(hip[A-Z][A-Za-z0-9]*|hiprtc[A-Z][A-Za-z0-9]*|hipblasLt[A-Z][A-Za-z0-9]*|rocblas_[a-z0-9_]+|miopen[A-Z][A-Za-z0-9]*)\s*\(' <changed files>`.
   The pattern covers HIP runtime calls including `hipModule*` loads and unloads, HIPRTC (`hiprtc*`), hipBLASLt
   (`hipblasLt*`), rocBLAS (`rocblas_*`) and MIOpen (`miopen*`). Also list every plan construction (a plan builder, a `build*`
   call, a plan constructor) inside a function reached from an Applicability or Options entry point. Classify each by stage.
2. A pack or plan template reused for a new arch or engine carries its findings to that engine even when the diff adds no HIP
   call. Re-check the template.
3. Trace every sync to its gate. The gate is the benchmarking value at plan build (`benchmarkingEnabled`, a benchmark plan
   versus a plain plan) or `autotuneImpl`. A delegated library's own benchmark or find flag is not a gate.
4. On the execute path, check:
   - Every stream command uses `handle.getStream()`: no stream `0`, no `hipStreamLegacy`, no internal stream without an event
     fork and join.
   - No host read of device data.
   - No lazy first-call state: `std::call_once`, a function-local `static`, an `std::optional` behind a mutex, a grow-only
     pool, a module load, or a per-call module lookup that loads (`kernelFor`, `kernelForStream`).
   - No `hipStreamIsCapturing` or `hipStreamGetCaptureInfo` branch that changes behavior.
   - Host values frozen at capture: `resolveScalarOperand`, `readHostScalar`, RNG seed and offset, counters, `getenv`.
5. Check copy sources. `hipMemcpyAsync` host-to-device from a `std::vector`, the stack, `new` or a plan member is pageable. It
   is `sync`, settled from source: HIP documents that a copy with a non-pinned side runs synchronously (`hipMemcpyAsync` in
   `hip_runtime_api.h`), so the host waits for earlier work on the stream, on any stream, and again at every `hipGraphLaunch`
   of a captured copy, which also re-reads the host memory on replay.
6. Check plan-constant data routes. These are contract-clean; do not report them as `sync` or `alloc`:
   - kernel arguments;
   - a few on-stream `hipMemsetD32Async` words into the workspace (a fill kernel with the pattern in its arguments; no host
     wait);
   - a kernel that writes the data into the workspace from its kernel arguments.

   A table written with one memset per word or run costs about 1.7 µs of GPU time per call: at most `SUGGESTION`. A
   kernel-argument size below 256 KiB is not a finding: no compiler or HIP API check applies, and the runtime's argument pool
   chunk is 256 KiB. CUDA's 4 KiB parameter limit does not apply.
7. Check where a removed violation went. When the change removes a build- or destroy-stage allocation or sync, find the data's
   new route. Each of these moves the violation to another stage and is a finding in its own class:
   - a per-execute pageable copy (`sync`, step 5);
   - plan-owned pinned memory (`hipHostMalloc` or `hipHostRegister` at build: `alloc`);
   - a handle- or plan-level staging buffer outside the workspace that a later execute overwrites while the device or a
     captured graph still reads it (`alloc`).
8. Check workspace initialization. Atomics, split-K and two-stage reductions need an on-stream `hipMemsetAsync`; compare the
   `workspaceBytes()` regions with the zero fills.
9. Advertised capture. For every engine whose `getDetails()` or `.ued.json` `behavior_notes` gains or keeps
   `supports_graph_capture` (including `GRAPH_CAPTURE_OPS` in `flydsl/gen_descriptors.py`), walk its execute path through steps 4
   to 8. Check that the provider's integration-test capture categories cover it (hip-kernel-provider:
   `GRAPH_CAPTURE_test_categories_integration.yaml` and `GRAPH_CAPTURE_FIRST_EXECUTE_test_categories_integration.yaml`;
   hipblaslt-provider: `test_categories_graph_capture.yaml`). A provider with no capture category leaves the note untested:
   hand that to `TESTB`.
10. Capture docs. When the change adds `SUPPORTS_GRAPH_CAPTURE` to an engine, adds or changes a documented delegated-library
   behavior or a capture-relevant restore path (deserialization, `from_compiled_plan_binary`, `restoreLaunch`), changes
   `projects/hipdnn/docs/user-guides/how-to/capture-hipgraph.rst`, or changes an engine that reports the note (a changed engine,
   definition below), check that `capture-hipgraph.rst` states:
   - the resource lifetime: plans, the capturing handle, workspace and loaded modules outlive replays;
   - that workspace arrives uninitialized;
   - the restored-plan caveat: whether the first execute of a plan restored by deserialization can be captured, and what it
     needs first.

   Missing statements are `capture-support` findings, filed and tiered as *Severity* sets out; their wording goes to `DOCS`
   (*Handoffs*).
11. Missing note. For every changed engine (definition below), read its descriptor or `getDetails()` at the head, even when the
   diff does not touch the note. When it lacks `SUPPORTS_GRAPH_CAPTURE` and no documented delegated-library behavior
   (*Delegated libraries*) covers it, file one `capture-support` finding (tier in *Severity*), separate from and in addition
   to any other class the change draws. File it once per review, not per file.
12. Benchmark plans. For a plan that resolves its choice on the first `execute()` with benchmarking on (the benchmark knob or
   `HIPDNN_FORCE_BENCHMARKING`; the ingestor `BenchmarkPlan` resolves lazily in `resolveChosen`, sampling with `sampleRuns`),
   trace:
   - Whether the resolve can start inside a stream capture. It must check the capture status of the handle's stream and reject
     before it writes chosen-plan state (`_chosen`); that rejection is the required gate, not a step 4 branch finding. A
     resolve without it is `lazy-load`.
   - What the plan keeps and serializes after a timing pass in which every candidate failed or was unusable, including one a
     capture invalidated (`BenchmarkPlan` stores `best = 0` in `_chosen`, and `saveablePlan()` returns that candidate's plan).
     Keeping it as the permanent choice, or serializing it, with no signal that distinguishes it from completed tuning is
     `capture-bake`.

   The ordinary all-unusable fallback is not a finding: serving the first candidate, logged, without keeping it past the
   failure or presenting it as tuned.
13. Delegated libraries: see *Delegated libraries*.

An engine's descriptor is its own `.ued.json`; ranker and kernel-pack JSON do not count. A *changed engine* is a new engine, or a
change to that engine's own pack, plan, registration or descriptor; shared ingestor or SDK infrastructure does not count.

## Hazard classes

Closed set; name each finding's class in `Actual`.

| Class | Look for |
|---|---|
| `alloc` | `hipMalloc*`, `hipExtMallocWithFlags`, `hipHostMalloc`, `hipHostRegister`, `hipMallocManaged`, `hipMemPool*`, virtual memory management, delegated-library allocation, outside the variant pack and workspace |
| `host-heap` | Execute-time host heap beyond small bounded temporaries freed before return; a growing cache or pool |
| `sync` | Contract 1's definition: `hip{Device,Stream,Event}Synchronize`, `hipEventQuery`, `hipStreamQuery`, `hipEventElapsedTime`, blocking `hipMemcpy` or `hipMemset`, `hipFree` and `hipHostFree` (both documented to synchronize the device), `hipLaunchHostFunc`, device-to-host readback the host consumes, `hipMemcpyAsync` from pageable host memory |
| `lazy-load` | A code-object load, compile, Find or search inside `execute()`, including by a library call that does it on first use; a `hipModuleUnload` inside `execute()` belongs to the same finding. Also a benchmark plan's first-execute resolve that can start inside a capture without being rejected before it writes chosen-plan state (step 12), and a provider or process cache, trim or reset that can unload or free a module, table or buffer a live plan's captured work still references (contract 7; the plan must hold its own reference) |
| `query-prep` | Preparation reached from an Applicability or Options entry point (applicability, knob or workspace query): a compile (`hiprtc*`, comgr, a library compile such as MIOpen `compile=true`), a library Find, a code-object load (`hipModuleLoad*`), or construction of a full plan. A query that also allocates or syncs is one `query-prep` finding; name those calls in `Actual` |
| `off-stream` | Work on a stream or device other than the executing handle's, including an execution device resolved from build state (a stored device id or the build handle) instead of the executing handle |
| `capture-bake` | A by-value-only RNG seed or offset with no device-tensor form. Also a failed or all-unusable (including capture-invalidated) timing pass that a plan keeps as its permanent choice or serializes, with no signal that distinguishes it from completed tuning (step 12) |
| `uninit-workspace` | A read before write of a workspace region with no on-stream zero fill |
| `cross-thread` | `hipModuleUnload` at plan destroy (an unload is permitted but is capture-checked like `hipFree`). At handle create or destroy, in a provider or a delegated library: a sync on the legacy or null stream (`hipStreamLegacy`, stream `0`, a blocking `hipMemset` or `hipMemcpy`), per-handle scratch, and process termination (`exit`, `abort`). Nothing else |
| `capture-support` | The engine's `SUPPORTS_GRAPH_CAPTURE` note is missing where required (step 11), a document claims capture support or misstates a library's behavior, or `capture-hipgraph.rst` omits a required capture statement (step 10). The note is judged on `execute()` only: a build or destroy finding never makes it missing. An engine that reports the note while `execute()` breaks the contract draws the breaking class at `BLOCKING` (name the reported note in `Actual`), not a separate `capture-support` finding |

`alloc` and `sync` at build or destroy stay in their own classes; only the unload and the handle create or destroy items are
`cross-thread`.

## Severity

Per [../policy.md](../policy.md) tiers. Every EXEC finding is kind `source-claim`: it is confirmed by static analysis of the cited
`path:line` (the forbidden call at the stated stage, a pageable copy source, a missing note, a read of workspace before a write,
a library call that loads). The tiers below are this lane's contract, and `VER` judges findings against it. Kind `defect` only
when a claim cannot be proved from source at all.

| Situation | Tier | Derivation |
|---|---|---|
| `uninit-workspace` | `BLOCKING` | Wrong results; the policy's correctness rule |
| Any class on `execute()` of an engine that reports the note, including a delegated-library behavior the docs do not state for that op, engine and stage (except device-resolution `off-stream`, the benchmark-plan cases and eviction, below) | `BLOCKING` | The reported contract is false |
| New engine without the note and without a documented delegated-library behavior: `capture-support` | `BLOCKING` | A new engine must meet the default |
| Existing engine lacking the note, changed by this PR: `capture-support` | `IMPORTANT`, once per review | An existing gap; the policy forbids `BLOCKING` for unrelated changes |
| `alloc` or `sync` at any stage other than execute (applicability, options, build, serialize or deserialize, destroy) | `IMPORTANT` | Invalidates another thread's Global capture |
| `query-prep`, also on an engine that reports the note | `IMPORTANT` | A query is not `execute()`; preparation in a shape-only call invalidates another thread's Global capture |
| `alloc`, `sync`, `lazy-load`, `off-stream` or `capture-bake` on `execute()` of an engine without the note | `IMPORTANT` | Contract broken, no wrong result |
| `off-stream` by an execution device resolved from build state instead of the executing handle (*Exempt*), on any engine | `IMPORTANT` | Wrong only when the executing device differs from the build device |
| `cross-thread` | `IMPORTANT` | Same hazard; a permitted call, or handle create or destroy |
| Benchmark plan whose first-execute resolve can start inside a capture (step 12): `lazy-load` | `IMPORTANT`, whether or not the engine reports the note; `BLOCKING` when the change turns benchmarking on by default for an engine that reports the note | The note is promised for default settings, with benchmarking off; the `$BASE` reach row below applies |
| Failed or all-unusable timing pass kept or serialized as the choice (step 12): `capture-bake` | `IMPORTANT` | Tuning lost without a status; benchmarking is off by default, so the note stays true; results are correct |
| `lazy-load` by eviction of a module, table or buffer a live plan's captured work references (contract 7) | `BLOCKING` when the finding shows the eviction path and that the plan's captured work still reads the evicted resource; `IMPORTANT` when the eviction is reachable only under a non-default option or the plan's hold on the resource is not shown | Replay reads freed memory or an unloaded module; the policy's correctness rule |
| `host-heap` | `IMPORTANT`; `BLOCKING` when growth is unbounded | The policy's leak rule |
| Delegated library: allocation or sync the docs (*Delegated libraries*) do not state, on an engine without the note (on `execute()` of an engine that reports the note it is the `BLOCKING` row above) | `IMPORTANT` | Undocumented library behavior |
| Delegated library: an extension of a documented behavior to another op, engine or stage, or a new engine relying on one, on an engine without the note or at a stage other than `execute()` of an engine that reports it; the finding names the documented behavior it extends (onto `execute()` of an engine that reports the note it is the `BLOCKING` row above) | `IMPORTANT` | The documented behavior's reach grows; no reported note covers the extended reach, and results stay correct |
| Docs that misstate a library's behavior or claim capture support: `capture-support` | `IMPORTANT` | Docs must match the library |
| A required `capture-hipgraph.rst` statement missing (step 10) when the change adds the note to an engine, adds or changes a documented delegated-library behavior or a capture-relevant restore path, or changes `capture-hipgraph.rst`: `capture-support` | `IMPORTANT`, each missing statement its own finding | The change sets the capture contract the docs must state |
| Required `capture-hipgraph.rst` statements missing (step 10) when the change only keeps the note: it changes an engine that reports the note and none of the above | `SUGGESTION`: one `capture-support` finding per review, listing the missing statements | A pre-existing gap the change does not widen |
| A new engine, arch or registration that reaches an existing violation (template reuse, shared pack) | Full tier of the violation | Introduced by this change; put the new reach in `Actual` and cite the existing violation |
| The same violation's reach from engines that existed at `$BASE`; unreachable paths; code the change does not touch | `FUTURE WORK` | Not introduced by this change |
| Plan-constant table written with one memset per word or run (step 6) | `SUGGESTION` at most | Contract-clean; GPU cost only |

Build-flag-gated and default-OFF engines take the same tiers as default engines. The finding names the flag that ships the
engine: the one that installs its descriptor or registration, so the engine is selectable. When the code compiles under a
different flag, it names that flag too. An ingestor descriptor's family folder (the first folder under `descriptors/`) can
have its own packaging option, listed in `HKP_DESCRIPTOR_FAMILIES` (`descriptor-packaging/cmake/HkpPackaging.cmake`); it
is then packed only with that option ON. Both flags come from Orient's **Options and guards** (or by grepping CMake). A
finding at `IMPORTANT` or above carries in **Proof** the stage, the call path from the public entry point, the traced gate
and `path:line`.

## Exempt: do not report

- Benchmarking paths (contract 4), except the benchmark-plan cases of *Method* step 12.
- A test-only cache reset that plans survive through their own reference.
- Persistent state at handle create and destroy (*Stages*, Handle): allocating per-handle state there, and the free and
  initialization that go with it, are not findings. Report as `cross-thread` per-handle scratch or workspace (contract 4), a
  sync on the legacy or null stream, and process termination (`exit`, `abort`). Report a per-handle buffer that execute
  overwrites while the device or a captured graph still reads it as `alloc` (step 7).
- A code-object load at plan build or deserialization, reached from a Build or Serialize entry point. A load reached from an
  Applicability or Options query is `query-prep`.
- A by-value scalar frozen into a capture; replay-after-destroy arguments.
- The approved plan-constant data routes (step 6), and kernel-argument size below 256 KiB.
- The per-device module load in `kernelFor` and `kernelForStream` for a device other than the build device, which the backend
  rejects (`validateExecutionDevice`). At most `FUTURE WORK`, and only when the change touches it. Not exempt: resolving the
  execution device from build state (a stored device id or the build handle) instead of the executing handle is `off-stream`.
  When the files read under *Contract knowledge* record a known device-resolution defect, cite it in that finding.
- A documented delegated-library behavior (below).

## Delegated libraries

Checked, not exempted. A library call reached from `execute()` that can load, compile, Find or allocate on first use is a
`lazy-load` or `alloc` candidate unless plan build warms it: hipBLASLt solution and matrix-transform code-object loading, MIOpen
Find, compile and the default allocator, rocBLAS handle scratch that regrows above a size. A library compile or Find reached
from an Applicability or Options query that the docs below do not state is `query-prep`.

A library behavior is documented only when `capture-hipgraph.rst` or the provider's docs state it at `$BASE`. Today these are:

- MIOpen convolution plans run Find on the first `execute()`; the MIOpen engines do not report the note (`capture-hipgraph.rst`,
  *MIOpen provider*; `dnn-providers/miopen-provider/docs/Knobs.md`).
- MIOpen fused convolution, bias and activation plans can allocate and synchronize at the applicability query and at plan
  build: the fusion compile runs MIOpen's fusion Find fallback, with the default `MIOPEN_FIND_MODE_FUSION=FAST` only when no
  fusion solver applies to the problem. This is a build-stage behavior, not a first-execute one (`capture-hipgraph.rst`,
  *MIOpen provider* and *Plan build on another thread*; `Knobs.md`).
- `HIPBLASLT_ENGINE` reports the note, and its first `execute()` loads the kernel code object, which allocates device memory
  (`capture-hipgraph.rst`, *Engines that support capture*).

A documented behavior is neither re-filed nor a `capture-support` finding, whether or not the engine reports the note. A change
that extends one (another op, engine or stage) is reported (*Severity*): the documentation covers only the op, engine and stage
it states, so an extension onto `execute()` of an engine that reports the note makes the note false. Anything else the library
does, including MIOpen Find, compile or allocation at applicability, build or destroy outside the documented fusion case, is
reported. A behavior the change documents itself is not documented at `$BASE`, so it is reported the same way. Check the
provider docs for accuracy against the code.

## Device checks

Capture semantics the source cannot settle are `[INFERENCE]` in **Proof**: a module load inside a capture, implicit syncs in the
runtime. A pageable copy is settled from source (step 5), not an inference. Put a reproducer under **Approval requests**. A
reproducer strengthens a finding; it never holds closure.

The integration tests have two capture flags, and both skip engines without the note:

- `--graph-capture` captures an `execute()` of a plan that has already run eagerly. It fits a warm `execute()` finding.
- `--graph-capture-first-execute` captures the first `execute()` of a freshly built plan in Global mode, and in ThreadLocal and
  Relaxed only after the Global capture passes at verified depth. It fails the test when free device memory changes across
  the captured `execute()`. It is the route for a first-execute finding on an engine that reports the note and has a
  first-execute lane.

Mode ordering, the device-wide memory reading, warm code-object caches and which engines have a first-execute lane are in
`capture-hipgraph.rst`, *Test an engine with the integration tests*, and
`dnn-providers/integration-tests/docs/running-tests.md`, *Check stream capture*. For a finding the harness cannot reach,
propose a short program that shows `hipErrorStreamCaptureInvalidated`: capture the first `execute()` of a fresh plan of an
engine without the note, or of one that reports the note but has no first-execute lane (`HIPBLASLT_ENGINE`), or build or
destroy a plan on a second thread during a Global capture.

## Contract knowledge

When the `Contract knowledge:` field of `dispatch-context.md` (or the dispatch `Overrides:`) lists files or directories, read each
file, or a directory's README and the page for the changed provider. Cite matching known violations (issue and PR numbers) in
findings, and write `Contract knowledge: <paths read>` under **Coverage**. Otherwise run from this brief and write `Contract
knowledge: none supplied` under **Coverage** (a non-file line, free of `|`).

## Handoffs

- Missing capture tests: `TESTB` *Execution state* dimension (first-execute capture in each capture mode, a restored plan's
  first execute, a plan build or destroy on a second thread during a Global capture).
- Wording for a statement `capture-hipgraph.rst` omits (step 10): `DOCS`.
- Missing decline of a capture-unsafe configuration: `APPL`.
- Mutation proofs (remove the on-stream zero fill, move a load into `execute()`): `VER`.
- A test that poisons memory with `hipMemset` (null stream) and then runs the engine on a non-blocking stream: racy, because
  `hipMemset` on a device pointer is asynchronous and not ordered against non-blocking streams. `TESTQ`.
- Provider-contract faults that are not execution-contract: `CORR`.
