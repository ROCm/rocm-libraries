# hipDNN Environment Configuration

This document describes the environment variables and runtime configuration options for hipDNN.

## Table of Contents

- [Environment Variables](#environment-variables)
  - [Backend Library Discovery](#backend-library-discovery)
  - [Plugin Discovery](#plugin-discovery)
  - [Kernel Ingestor Descriptors](#kernel-ingestor-descriptors)
  - [Heuristic Policy Selection](#heuristic-policy-selection)
  - [Benchmarking](#benchmarking)
  - [Ingestor Shortlist Limit](#ingestor-shortlist-limit)
  - [Engine Applicability Threading](#engine-applicability-threading)
  - [Caching](#caching)
  - [Autotune Ranking Cache](#autotune-ranking-cache-autotune-rankings)
  - [Logging Variables](#logging-variables)
  - [MIOpen Plugin Logging](#miopen-plugin-logging)
  - [Test Configuration](#test-configuration)
- [Logging Configuration APIs](#logging-configuration-apis)
  - [User Log Callbacks](#user-log-callbacks)
  - [Log Level APIs](#log-level-apis)
- [Error Handling](#error-handling)

---

## Environment Variables

### Backend Library Discovery

A consumer that links `hipdnn_frontend_dynamic` resolves the backend shared library at first use rather than through a link-time dependency. hipDNN computes the path itself, in this order: the programmatic override, or this variable when the calling module set none, then the directory of the calling module (executable or shared library), then that directory's sibling `../lib` and `../lib64`, then the directory the HIP runtime was loaded from, and finally the bare library name left to the system loader.

#### HIPDNN_BACKEND_LIBRARY_PATH

Specifies the directory holding the hipDNN backend shared library. The filename is always hipDNN's own (`libhipdnn_backend.so` on Linux, `hipdnn_backend.dll` on Windows), so this variable selects a location, never a particular file.

| Value      | Description                                            |
|------------|--------------------------------------------------------|
| (unset)    | Resolve through the search order above                 |
| `<path>`   | Look for the backend in this directory first           |

The value must be a non-empty absolute directory; invalid values are reported on `stderr` and ignored. If the backend is absent or fails to load, resolution continues to the next location.

**Example:**
```bash
export HIPDNN_BACKEND_LIBRARY_PATH=/opt/rocm/lib
```

**Notes:**
- A consumer that links `hipdnn_frontend_dynamic` can call `hipdnn_frontend::setBackendLibraryPath_ext()`, declared in `<hipdnn_frontend/BackendLibraryPath.hpp>` and reachable through `<hipdnn_frontend.hpp>` in a runtime-load build. It applies to one calling module (executable or shared library) rather than the whole process, and takes precedence over this variable for that module.
- The setter's directory is validated exactly as this variable's value is: non-empty and absolute, with anything else reported on `stderr` and ignored. A stored value also suppresses this variable, which is read only when the calling module stored none -- so a module that stored an empty or relative directory gets neither its own override nor the variable's.
- Both are read once, at the calling module's first backend call. That call caches the outcome, failure included, and closes the setter before it starts searching: after a failed load, `setBackendLibraryPath_ext()` returns `false` and stores nothing, and trying a different directory requires a new process.
- On Windows, whichever location supplied the directory the backend is loaded from -- this variable, the setter, the calling module's directory, its sibling `../lib` or `../lib64`, or the HIP runtime's directory -- is searched for the backend's own first-level dependents ahead of `System32`, so it must not be writable by lower-privileged principals. The altered order does not apply transitively to those dependents' own dependencies, and KnownDLLs still resolve from the system directory.
- On Linux, secure execution (for example, a set-user-ID process) ignores this variable and skips module-relative and HIP-runtime locations. An explicit `setBackendLibraryPath_ext()` override is still honored before the system loader's hardened search.
- The module-relative locations are used only when hipDNN can establish the calling module's own directory. If the loader reports no origin for it, or reports one that cannot be trusted -- a relative name, which would be interpreted against whatever working directory the process happens to have -- those locations are skipped and resolution continues with the remaining ones.

### Plugin Discovery

hipDNN supports a plugin architecture for both execution engines and heuristic policies. Plugins are automatically discovered at runtime from configurable search paths.

#### HIPDNN_PLUGIN_DIR

Specifies the directory path where hipDNN will search for engine plugins (shared libraries that provide operation implementations).

| Value      | Description                                            |
|------------|--------------------------------------------------------|
| (unset)    | Uses default path: `hipdnn_plugins/engines/` (relative to the hipDNN backend library's directory) |
| `<path>`   | Search for engine plugins in the specified directory  |

When set, this variable completely overrides the default search path. The path can be absolute or relative. A relative path is resolved against the hipDNN backend library's directory, not the current working directory.

**Example:**
```bash
export HIPDNN_PLUGIN_DIR=/opt/rocm/lib/hipdnn/plugins/engines
```

**Notes:**
- Engine plugins must implement the Engine Plugin API (see `EnginePluginApi.h`)
- Plugin libraries are typically named `libhipdnn_provider_*.so` (Linux) or `hipdnn_provider_*.dll` (Windows)
- Only plugins whose API version major matches `HIPDNN_ENGINE_API_VERSION_MAJOR` (declared in `hipdnn_plugin_sdk/engine_api_version.h`) are loaded. A transitional exception also loads engine plugins that report major 0 (an info message is logged); it is removed at the next engine API major version.
- See the [Plugin Development Guide](PluginDevelopment.md) for details on creating engine plugins
- On Linux, ignored in a secure execution environment (a set-user-ID or set-group-ID process, or one that gained capabilities across `execve`), since it replaces the default search set and every shared library in the named directory is then loaded. Windows has no equivalent execution mode, so this variable is always honored there.

#### HIPDNN_HEURISTIC_PLUGIN_DIR

Specifies the directory path where hipDNN will search for heuristic plugins (shared libraries that provide operation selection policies).

| Value      | Description                                            |
|------------|--------------------------------------------------------|
| (unset)    | Uses default path: `hipdnn_plugins/heuristics/` (relative to the hipDNN backend library's directory) |
| `<path>`   | Search for heuristic plugins in the specified directory |

When set, this variable completely overrides the default search path. The path can be absolute or relative. A relative path is resolved against the hipDNN backend library's directory, not the current working directory.

**Example:**
```bash
export HIPDNN_HEURISTIC_PLUGIN_DIR=/opt/rocm/lib/hipdnn/plugins/heuristics
```

**Notes:**
- Heuristic plugins must implement the Heuristic Plugin API (see `HeuristicsPluginApi.h`)
- Heuristic plugins have independent API versioning from engine plugins
- Only plugins with API version matching the Heuristic API major version will be loaded
- Each heuristic plugin must provide a unique policy ID and policy name
- See the [Plugin Development Guide](PluginDevelopment.md) for details on creating heuristic plugins
- Ignored in a secure execution environment, for the same reason as `HIPDNN_PLUGIN_DIR`

#### HIPDNN_CACHE_PLUGIN_DIR

Specifies `;`-separated directory or shared-library paths where hipDNN searches for external cache-store plugins (`HIPDNN_PLUGIN_TYPE_CACHE`, see `CachePluginApi.h`).

| Value      | Description                                            |
|------------|--------------------------------------------------------|
| (unset)    | Uses default path: `hipdnn_plugins/cache/` (relative to the hipDNN backend library's directory, or sibling `../lib/hipdnn_plugins/cache` on Linux) |
| `<paths>`  | `;`-separated directories or plugin library paths replacing the default search path |

**Example:**
```bash
export HIPDNN_CACHE_PLUGIN_DIR=/opt/site/hipdnn_plugins/cache
```

**Notes:**
- Cache-store plugins register URL schemes via `hipdnnCachePluginGetSchemes()` (for example `postgresql;postgres`) and open stores via `hipdnnCachePluginOpen()`. Duplicate scheme claims are logged and skipped.
- Search paths can also be configured programmatically before creating a `hipdnnHandle_t` via `hipdnnSetCachePluginPaths_ext()` / `hipdnn_frontend::setCachePluginPaths()`.
- Ignored in a secure execution environment (`AT_SECURE` on Linux), for the same reason as `HIPDNN_PLUGIN_DIR`.

### Kernel Ingestor Descriptors

Providers built with `HIPDNN_ENABLE_KERNEL_INGESTOR` (the hip-kernel-provider) build engines from descriptor trees: JSON descriptors and the model artifacts they name. Each process reads these variables once, the first time the provider discovers its descriptors. The provider loads its own tree first and then any additional roots, in the order listed below. Within one root, two files that define the same descriptor id with different contents are both ignored. An additional root cannot replace what an earlier root defined: a file redefining an id already loaded is ignored with an error, and the earlier definition stands.

#### HIPDNN_DESCRIPTOR_DIR

Replaces the provider's own descriptor tree. This is the only variable that can remove shipped descriptors.

| Value      | Description                                            |
|------------|--------------------------------------------------------|
| (unset)    | Uses the `arch_content/hip-kernel-provider` directory beside the loaded provider library, else the configure-time install location |
| `<path>`   | Loads this directory instead of the provider's own tree |

A value that is not an existing directory is ignored with a warning, and the default tree is used.

#### HIPDNN_DESCRIPTOR_RUNTIME_DIR

An additional descriptor root loaded after the provider's tree (or `HIPDNN_DESCRIPTOR_DIR`). It adds descriptors beside the shipped ones and never replaces them. A value that is not an existing directory is ignored with a warning.

#### HIPDNN_DESCRIPTOR_PATH

A list of additional descriptor roots, loaded in order after `HIPDNN_DESCRIPTOR_RUNTIME_DIR`. Entries are separated by `:` on Linux and `;` on Windows; empty entries are skipped. Like `HIPDNN_DESCRIPTOR_RUNTIME_DIR` it is additive. Entries are not checked for existence: an entry that is not installed on this machine contributes nothing, without a warning.

**Example:**
```bash
export HIPDNN_DESCRIPTOR_RUNTIME_DIR=/opt/site/hipdnn-descriptors
export HIPDNN_DESCRIPTOR_PATH=/opt/vendor-a/descriptors:/opt/vendor-b/descriptors
```

**Notes:**
- On Linux, all three variables are ignored in a secure execution environment, for the same reason as `HIPDNN_PLUGIN_DIR`: a descriptor can name a shared library (`custom_library`) that the provider then loads. Windows has no equivalent execution mode, so they are always honored there.
- A descriptor directory that cannot be read is skipped and logged at `ERROR`, which appears only when `HIPDNN_LOG_LEVEL` enables errors.

#### HIPDNN_DISABLE_ENGINES

A comma-separated list of ingestor engines to skip before registration. Each entry can be an engine name, a 64-bit engine ID (decimal or `0x` hex), or the engine descriptor UUID. Engine names and decimal IDs are matched exactly, so they are case-sensitive. Hex IDs and UUIDs are matched case-insensitively. An entry that matches nothing is ignored, so one list can span providers. The list is read on every descriptor load.

```bash
export HIPDNN_DISABLE_ENGINES="hipkernel:SomeEngine,0x1A2B3C4D5E6F7080"
```


### Heuristic Policy Selection

hipDNN's heuristic framework selects an engine for each graph by running a configurable list of selection policies (the *outer loop*). The following variables tune that loop and the behavior of two built-in policies.

#### HIPDNN_HEUR_POLICY_ORDER

Overrides the heuristic policy order for the outer loop. Read by every `EngineHeuristicDescriptor::finalize()` call.

| Value      | Description                                                |
|------------|------------------------------------------------------------|
| (unset)    | Use the descriptor's `HIPDNN_ATTR_ENGINEHEUR_POLICY_ORDER_EXT` attribute if set; otherwise use the list the descriptor's heuristic mode (`HIPDNN_ATTR_ENGINEHEUR_MODE`) selects. `HIPDNN_HEUR_MODE_FALLBACK`: `[SelectionHeuristic::Config, SelectionHeuristic::StaticOrdering]`. `HIPDNN_HEUR_MODE_A` / `HIPDNN_HEUR_MODE_INSTANT`: `[SelectionHeuristic::Config, SelectionHeuristic::ModeA, SelectionHeuristic::StaticOrdering]`. `HIPDNN_HEUR_MODE_B`: `[SelectionHeuristic::Config, SelectionHeuristic::ModeB, SelectionHeuristic::StaticOrdering]`. There is no mode-independent default list. `ModeA` ranks engines by their engine-level (L1) prediction and declines, leaving `StaticOrdering` to decide, when no applicable engine has one. |
| `<list>`   | Comma-separated tokens consulted in the order written. Each token is either a policy name (hashed via `policyNameToId`) or a raw decimal int64 policy ID. Whitespace around tokens is trimmed; empty tokens are skipped. |

This variable has the **highest priority**: it overrides both the descriptor attribute and the list the heuristic mode selects.

The list **replaces** the defaults: nothing is appended, so `SelectionHeuristic::StaticOrdering` runs only if it is listed. When the graph has applicable engines and no listed policy succeeds (each one declines, throws or is not loaded), `finalize()` fails with `HIPDNN_STATUS_INTERNAL_ERROR` ("No heuristic policy succeeded"). A value with no usable token (for example `,`) is an empty list and fails the same way. The default list is used only when the variable is unset or empty and the descriptor attribute is not set.

**Example:**
```bash
# By name
export HIPDNN_HEUR_POLICY_ORDER="SelectionHeuristic::Config,SelectionHeuristic::StaticOrdering"

# By raw ID (or mixed names + IDs)
export HIPDNN_HEUR_POLICY_ORDER="-1234567890123456789,SelectionHeuristic::StaticOrdering"
```

#### HIPDNN_HEUR_RANKING_METRIC

Overrides the ranking metric the prediction policies (`SelectionHeuristic::ModeA` / `SelectionHeuristic::ModeB`) order engines by (RFC 0019 §4.4, §11.4). Read by every `EngineHeuristicDescriptor::finalize()` call, with the same precedence as `HIPDNN_HEUR_POLICY_ORDER`: this variable, then the descriptor's `HIPDNN_ATTR_ENGINEHEUR_RANKING_METRIC_EXT` attribute, then the default.

| Value      | Description                                                |
|------------|------------------------------------------------------------|
| (unset or empty) | Use the descriptor attribute if set; otherwise `tflops`. |
| `tflops`   | Calibrated throughput in TFLOPS; higher ranks first. |
| `time`     | Predicted device time in milliseconds; lower ranks first. |

Any other value is logged as an error and ignored: the descriptor attribute, else `tflops`, applies as if the variable were unset. Engines are never ranked by a metric other than the effective one. The effective metric is stamped into every configuration in `HIPDNN_ATTR_ENGINEHEUR_RESULTS`, so the chosen engine picks its kernel by the same metric at plan build. It affects only engine heuristic descriptors; the per-query `HIPDNN_ATTR_ENGINE_PREDICTION_METRIC_EXT` and `HIPDNN_ATTR_ENGINECFG_RANKING_METRIC_EXT` attributes are not overridden.

**Example:**
```bash
export HIPDNN_HEUR_RANKING_METRIC=time
```

#### HIPDNN_HEUR_CONFIG_PATH

Path to a JSON rule file consumed by the `SelectionHeuristic::Config` built-in policy. The file maps convolution op + tensor-shape patterns to a preferred engine name; the policy walks conv-like nodes in the serialized graph and, on the first matching rule, reorders the candidate engines so the chosen one runs first. Re-read on every `Finalize` invocation — there is no process-wide cache.

| Value      | Description                                                |
|------------|------------------------------------------------------------|
| (unset)    | The `SelectionHeuristic::Config` policy declines, allowing subsequent policies to run. |
| `<path>`   | Absolute or working-directory-relative path to a JSON rule file. |

If the file is missing, unreadable, fails to parse, no rule matches, or the matched engine name is not among the current candidates, the policy declines (so the outer loop continues with the next policy).

**Example:**
```bash
export HIPDNN_HEUR_CONFIG_PATH=/etc/hipdnn/engine_overrides.json
```

#### HIPDNN_HEUR_FALLBACK_ENGINE_ORDER

Replaces the built-in ordering used by `SelectionHeuristic::StaticOrdering`, `SelectionHeuristic::ModeA` and `SelectionHeuristic::ModeB`. When set, **only** engines named here are eligible — anything else is dropped from the candidate list, however well a prediction policy would score it.

`SelectionHeuristic::ModeA` and `SelectionHeuristic::ModeB` still rank the listed engines by prediction; unscored engines (and ties between equal scores) follow the order written here.

| Value      | Description                                                |
|------------|------------------------------------------------------------|
| (unset)    | Use the built-in static ordering (MIOpen-first, deterministic engines last). |
| `<list>`   | Comma-separated engine names or raw IDs, applied in the order written. Whitespace is trimmed and empty tokens are skipped. |

Each entry accepts any spelling `hipdnn_list_engines` prints an engine under: the name it declares, or — for an engine that declares none — its ID in `0x`-prefixed hexadecimal. A decimal ID is also accepted. A registered name is resolved as a name even if it reads as a number.

Entries that are not among the current candidates are silently skipped. If multiple entries identify the same engine, only the first entry is used. If no listed engine matches any candidate, the policy declines so the outer loop can try the next policy.

**Example:**
```bash
# By name
export HIPDNN_HEUR_FALLBACK_ENGINE_ORDER="MIOPEN_ENGINE,HIPBLASLT_ENGINE"

# By ID, in the form printed for an engine that declares no name, mixed with a name
export HIPDNN_HEUR_FALLBACK_ENGINE_ORDER="0x1A2B3C4D5E6F7080,MIOPEN_ENGINE"
```

#### HIPDNN_DISABLE_EXACT_ENGINE_CACHE

> [!NOTE]
> This name is **provisional**. It may be renamed or superseded by a future shared
> cache-configuration mechanism.

Disables the exact-match autotune cache consulted by `SelectionHeuristic::Config`: a
machine-written record, keyed on the full serialized graph plus device properties, that
captures the engine order measured by a prior exhaustive-autotune run. When enabled (the
default), a cache hit for the current graph wins outright and pre-empts the fuzzy
`HIPDNN_HEUR_CONFIG_PATH` rules. This variable only toggles that lookup on or off — it does
not select or move the cache's on-disk location, which remains `HIPDNN_CACHE_DIR`.

| Value      | Description                                                |
|------------|------------------------------------------------------------|
| (unset)    | Exact-match cache enabled (default). |
| `1`, `true`, `on`, `yes`, `enable`, `enabled` | Disable the exact-match cache; the policy falls through directly to the fuzzy rules and static ordering. |
| Anything else (including `0`, `false`, `off`) | Cache remains **enabled**. Presence alone does not disable it, and an operator scripting `HIPDNN_DISABLE_EXACT_ENGINE_CACHE=0` gets the behavior that spelling implies. |

Values are matched case-insensitively against the literal truthy set above after trimming surrounding whitespace. An unrecognized value is silently treated as unset rather than rejected. Read fresh on every `policyFinalize()` call, so a change takes effect without a process restart.

**Example:**
```bash
# Disable the exact-match cache for this run; only fuzzy rules and static
# ordering are consulted.
export HIPDNN_DISABLE_EXACT_ENGINE_CACHE=1
```

**Notes:**
- Disabling this cache does not disable the fuzzy `HIPDNN_HEUR_CONFIG_PATH` mechanism — the two are independent policies within `SelectionHeuristic::Config`.
- A cache entry that names a candidate engine never actually benchmarked is rejected automatically regardless of this variable; this variable is the coarse-grained on/off switch, not a way to tune that per-entry applicability check.

### Benchmarking

#### HIPDNN_FORCE_BENCHMARKING

A process-wide override for the `global.benchmarking` knob, independent of any engine's own knob setting. Every provider implementing `global.benchmarking` -- today the generic kernel ingestor engine and the MIOpen provider -- consults it.

| Value      | Description                                            |
|------------|--------------------------------------------------------|
| (unset)    | No effect. Benchmarking is whatever the `global.benchmarking` knob says (the default) |
| `1`, `true`, `on`, `yes`, `enable`, `enabled` | Force benchmarking **on**, regardless of the knob |
| `0`, `false`, `off`, `no`, `disable`, `disabled` | Force benchmarking **off**, overriding the knob and autotune's EXHAUSTIVE priming |

Values are case-insensitive and tolerant of surrounding whitespace (`ON`, ` On `, `TRUE`, `Off` all resolve). Any value not in the table is ignored and treated as unset, never as on, and logs a warning naming the variable and the value. The empty string is indistinguishable from unset and is silently ignored.

The override needs no autotune call and no knob setting to take effect: setting it to `1` benchmarks a plain `hipdnnExecute()` with no other configuration.

**Example:**
```bash
# Force benchmarking on for every provider that implements the knob
export HIPDNN_FORCE_BENCHMARKING=1

# Force it off, even if a caller's knob or autotune run asked for it
export HIPDNN_FORCE_BENCHMARKING=0
```

**Notes:**
- With benchmarking on, the first `execute()` of a plan cannot be captured into a hipGraph: the plan times its candidates and synchronizes streams and events, which breaks the capture. Run the plan once eagerly before the capture. Later executes use the chosen candidate and can be captured. See [Capture hipDNN graphs in a hipGraph](./user-guides/how-to/capture-hipgraph.rst).
- With benchmarking on, the kernel ingestor prepares every candidate kernel left after the knob filter and `global.workspace_size_limit` at plan build and samples them on the plan's first `execute()`, so plan-build cost grows with the candidate count and the first `execute()` is slower than subsequent calls. With `HIPDNN_LOG_LEVEL=info` it logs the count as `ingestor: engine '<name>' will benchmark N candidate(s) (M before knob filtering), ranked front <id>`, where N is counted after both filters. The line is absent when a benchmarked record is served. The ingestor memoizes the ranking (a benchmarked record) per (graph content, device); it survives the plan and persists across processes when disk caching is enabled.
- A benchmarked record is served only when it covers every kernel that applies to the graph on that device, before any filtering. A run records only the candidates it measured that sampled successfully, and the write-back appends that record without merging it into an earlier one. When the knob filter or workspace limit removes a kernel, or a candidate cannot be built or fails sampling, the record misses that kernel: it is written but never served, and every later plan build for that graph and device benchmarks again.
- A covering record is served whether or not benchmarking is on. The build prepares only the highest-ranked entry that passes the current filters, moving to the next ranked entry if that kernel cannot be built, and falls back to normal selection if none can. Without a covering record and with benchmarking off, the build stops at the first buildable candidate.
- Preparation errors are reported at plan build: a malformed kernel descriptor stops the build, a candidate that cannot be built is dropped with a warning, and the build fails only if no candidate can be built. A candidate that fails while being sampled on the first `execute()` is left out of the ranking and logged as failed, not raised. If every candidate fails sampling, the plan logs an error, records no ranking, and runs the first candidate; that run can raise.
- Code-object modules the ingestor loads from kpack archives stay resident for the life of the process, including those of candidates that do not win.
- A winner cache serves only the build that wrote it: its shard path carries the version stamp, which changes with each commit unless the build had no git metadata (see [HIPDNN_CACHE_DIR](#hipdnn_cache_dir)), and the engine revision and model hash. The shard is opened read-write, so a read-only cache directory always misses. A winner cache therefore cannot be shipped with an engine. Within one build, a warm-up run against a writable `HIPDNN_CACHE_DIR` lets later processes skip the sweep; each still builds the winner's plan. A record is keyed by the device's arch, warp size, CU count, total memory, memory bus width, memory clock and shared memory per block, so boards that report the same values share a record and a board that differs in any of them benchmarks cold.
- For MIOpen convolution, forcing benchmarking on makes plans without `global.workspace_size_limit` use the maximum workspace MIOpen reports, which can be far larger than the default.
- The variable is process-wide, with no per-provider or per-engine granularity: a leaked value from one test or shell changes an unrelated run.
- `HIPDNN_FORCE_BENCHMARKING=0` also defeats `Graph::autotune()` in EXHAUSTIVE mode, which otherwise sets `global.benchmarking=1` on its priming plans.
- Sampling executes each candidate against the buffers you passed in, so benchmarking assumes idempotent execution or separate input and output buffers -- the same assumption `autotune()` documents. A graph whose output tensor is also one of its inputs is recomputed in place once per sample, so each sample reads what the previous one wrote. The winner runs last, but the final contents are correct only when in-place execution is idempotent. `Graph::autotune()` also runs its winner last, after every timed pass, and waits for that run to finish, so on success the buffers you passed hold the winner's output, with the same in-place caveat.

### Ingestor Shortlist Limit

#### HIPDNN_INGESTOR_SHORTLIST_LIMIT

A process-wide cap on how many of the best-ranked candidates the generic kernel ingestor
(`GenericPlanBuilder`) builds a plan from. Only kernel-ingestor engines consult it; it has no
effect on the MIOpen provider or any other engine kind. It is read fresh on every plan build
and every prediction query -- there is no process-wide cache of the parsed value.

| Value        | Description                                                |
|--------------|------------------------------------------------------------|
| (unset)      | No limit: every candidate left after knob and workspace filtering is eligible (default) |
| `<n>`, n > 0 | Keep only the best-ranked `n` candidates of the filtered set |
| `0`, a negative value, non-numeric text, or a value past `size_t` | Ignored; logged as a warning naming the variable and the value, treated as unset |

**Example:**
```bash
export HIPDNN_INGESTOR_SHORTLIST_LIMIT=8
```

**Notes:**
- Primarily a tuning/test knob: an engine with thousands of applicable kernels otherwise
  loads and benchmarks every one of them on a cold plan build. It is not meant to be left set
  in a normal deployment.
- With benchmarking off, a build whose entire shortlist fails to prepare throws
  `throwNoBuildableKernel` even when a lower-ranked kernel outside the limit would have built;
  without a limit the same graph falls through to that lower-ranked candidate instead.
- Setting any limit, even one larger than the knob-filtered candidate set, changes winner-cache
  behavior: a benchmarked record that covers only that (possibly smaller) set is trusted and
  serves the build, where without a limit the same record would be ignored as partial coverage
  and the candidates re-benchmarked.
- `predictConfiguration` (the `HIPDNN_ATTR_ENGINE_PREDICTION_METRIC_EXT` query path) applies
  the same limit to the candidates it predicts over, so its answer names a configuration plan
  build could actually shortlist.
- A slotted engine's `slotCandidates` path applies this limit too, on its ranked (plan-building
  and predicting) call only: each slot's knob- and workspace-filtered catalog is further cut to
  the best-ranked `n`. The unranked call `getMaxWorkspaceSize` uses keeps the full catalog, since
  it must report the largest scratch any surviving kernel could need. A slot benchmark due to
  a shortlist limit records nothing, the same as under a knob filter or workspace limit.

### Engine Applicability Threading

The hip-kernel-provider finishes its kernel ingestor engines' applicability checks on worker threads when that pays for itself. A check that misses the engine's catalog cache walks every arch-eligible kernel variant, about 0.26 µs per variant. With at least two ingestor engines pending in one call, all but the largest can run beside the calling thread. It does so only when enough variants can be handed off; below that, and with fewer than two ingestor engines, every check still runs on the calling thread. Internally, a provider with two or more ingestor engines reaches that point through a begin-all, finish-all sequence in which the engines share one device lookup and one catalog key, rather than the one-engine-at-a-time loop. This is an implementation detail of the hip-kernel-provider, not a stable interface; it can change without notice, and nothing here depends on it.

Applicability results are identical either way: the same engines, in the same order. An engine whose check throws a `std::exception` is skipped with a warning on both paths; any other exception type ends that provider's applicability query, and the host then skips the provider with a warning on the heuristic path.

The threshold is the only setting. A call uses at most min(pending engines, CPUs the process may run on, 9) threads, the calling thread included.

#### HIPDNN_APPLICABILITY_MIN_OFFLOAD_VARIANTS

Overrides the threshold, for calibration. The least work, in kernel variants, a call must be able to hand to other threads before it uses any. The offloadable work is the sum of the pending engines' arch-eligible variants minus the largest engine's, which stays on the calling thread. Calls under the threshold, or with fewer than two pending engines, stay on the calling thread.

| Value      | Description                                            |
|------------|--------------------------------------------------------|
| (unset)    | `50` variants (the default) |
| `<n>`, n ≥ 0 | Offload when at least `n` variants can be offloaded; `0` offloads whenever two engines are pending |

Anything that is not a non-negative integer is ignored, treated as unset, and logs a warning naming the variable and the value.

**Example:**
```bash
#Offload whenever two or more engines are pending, to measure the dispatch cost
export HIPDNN_APPLICABILITY_MIN_OFFLOAD_VARIANTS=0
```

**Notes:**
- The variable is read on every call that has at least two pending engines.
- Engines that answer from their catalog cache, or decline the graph before walking variants, are never pending.
- Worker threads belong to the plugin and live until the last hipDNN handle is destroyed. They are created on the first call that offloads work.
- Workers are limited process-wide to half the CPUs the process may run on (at least 1), shared by every concurrent call. A call that finds none free runs on its own thread; it never waits for a worker.

### Caching

#### HIPDNN_CACHE_DIR

The root directory hipDNN writes its file-backed caches to. Three features share it: the backend-owned unified cache (JIT-compiled GPU code objects under `rotating/plugins/<plugin>/code/` and local file-digest records under `rotating/identity/files/`), the kernel ingestor's winner cache (`ingestor-winners/`), and the autotune exact-match ranking cache (`autotune-rankings/`, see below).

| Value      | Description                                            |
|------------|--------------------------------------------------------|
| (unset)    | A per-user default is used: `~/.cache/hipdnn/` on Linux, `%USERPROFILE%\.hipdnn\cache\` on Windows (the default) |
| `<path>`   | Use the given directory as the cache root instead       |

A leading `~` alone or followed by a path separator (and, on Windows, a leading `%USERPROFILE%`) is expanded to the home directory (`HOME`, or `USERPROFILE` on Windows);
every other character is left alone, so an embedded `~` is never substituted and a `~user` form is not expanded. If the value still starts with `~` or `%USERPROFILE%` after expansion, because the home variable is unset or empty or because the value uses a `~user` form, hipDNN logs a warning once and disables on-disk caching instead of creating a directory with that literal name. Relative paths resolve against the current working directory. Each consumer creates its directory on first write rather than on lookup alone.

In a setuid or otherwise secure-execution process (Linux `AT_SECURE`), both `HIPDNN_CACHE_DIR` and the default `~`-expanded per-user cache root are disabled and code-object namespaces stay in process memory (`L0`) only: a cache can hold code that runs on the GPU, so the invoking user's environment does not choose where it comes from.

For the unified cache, hipDNN checks whether the resolved root sits on a local or RAM-backed filesystem (`ext2`/`ext3`/`ext4`, `xfs`, `btrfs`, `f2fs`, `zfs`, `bcachefs`, `overlayfs`, `tmpfs`, `ramfs` on Linux; fixed or RAM drives on Windows). When the root is on a shared or network filesystem (such as NFS, Lustre, GPFS, CIFS, or UNC paths), the unified cache logs a warning once and relocates its writable `L1` store to a private node-local directory (`${TMPDIR:-/tmp}/hipdnn-<uid>` with mode `0700` on Linux, `%TEMP%\hipdnn-<SID>` with an owner-only DACL on Windows), refusing symlinks or directories owned/writable by other users. Set `HIPDNN_CACHE_SHARED_L1=1` to keep `L1` on the shared root.

Each feature owns child directories beneath its root, so caches never collide: the unified cache writes SHA-256-verified binary frames under `<root>/<pinned|rotating>/<namespace>/<aa>/<bb>/<sha256>`; the ingestor's winner cache lives under `ingestor-winners/`, further split per hipDNN version, per engine, and per GPU architecture; the autotune exact-match ranking cache lives under `autotune-rankings/`, further split per `data_sdk` library version (see below).

**Example:**
```bash
# Point every hipDNN cache at a scratch directory, e.g. for a CI job
export HIPDNN_CACHE_DIR=/tmp/hipdnn-cache

# Isolate one reproduction from a developer's normal cache
export HIPDNN_CACHE_DIR=$PWD/.hipdnn-cache
```

**Notes:**
- Caching is **on by default**. Setting `HIPDNN_CACHE_DIR` to an empty string does **not**
  disable caching -- an empty value is treated as unset and the per-user default applies,
  leaving the cache enabled. Use `HIPDNN_DISABLE_CACHE` (below) to turn it off.
- Cache entries are stamped with the hipDNN version that produced them, so an upgrade does not read measurements taken by a different build. Stale directories from older versions are not removed automatically. A build made without git metadata cannot tell commits apart, so its stamp changes with the release version, not with each commit.
- The ingestor winner-cache shard path is `ingestor-winners/<version>/<engine>/<uhd-id>/<engine-revision>-<model-hash>/<arch>/winners.jsonl`. The engine directory name is a filesystem-safe form of the engine name. `<uhd-id>` is `no-uhd` for an engine without a UHD, and `<model-hash>` is the first 16 hex digits of the engine's model content hash, or `unhashed` when it ships no heuristic. The architecture is the base target id with its feature suffixes stripped, so `gfx942:sramecc+:xnack-` appears as `gfx942`.
- To clear a cache, stop its writers first. If a previously validated relocated directory goes missing or fails the privacy checks, the unified cache falls back to process memory for that root. Restart after fixing the directory.
- On Windows, another program, such as an antivirus scanner or an indexer, can hold a cache file open without delete sharing, which blocks replacing it. A unified cache write that replaces such a file retries for up to about 0.1 s and is then skipped with a one-time warning. With the built-in file store, a warning about a failed read or write names the file operation that failed and its system error code.
- Two checkouts, or two CI jobs, that should not share measurements need different values here. Records are keyed by graph content and device, not by checkout.
- The winner cache is append-only and is never compacted, so a long-lived cache directory grows with the number of distinct graphs benchmarked.
- A lookup in the ingestor winner cache can create a file. A read miss still leaves an empty shard file, stamped with the version, behind. A lookup in the autotune ranking cache creates nothing (see [Autotune Ranking Cache](#autotune-ranking-cache-autotune-rankings)).

#### HIPDNN_DISABLE_CACHE

Turns hipDNN's on-disk caching off entirely, regardless of `HIPDNN_CACHE_DIR`. This is the
dedicated kill switch: no directory is created, no cache file is opened, and every consumer
falls back to its in-memory-only behavior (e.g. the kernel ingestor re-benchmarks every
process instead of reusing a persisted ranking).

| Value      | Description                                            |
|------------|--------------------------------------------------------|
| (unset)    | No effect. Caching follows `HIPDNN_CACHE_DIR` as described above (the default) |
| `1`, `true`, `on`, `yes`, `enable`, `enabled` | Disable on-disk caching |
| Any other value | Ignored; treated as unset (fails open, not silently on) |

Values are case-insensitive and tolerant of surrounding whitespace, matching `HIPDNN_FORCE_BENCHMARKING`'s parsing.

**Example:**
```bash
# Disable the on-disk cache for one run, e.g. to force a clean re-benchmark
export HIPDNN_DISABLE_CACHE=1
```

**Notes:**
- Takes precedence over `HIPDNN_CACHE_DIR`: both set is not an error, but the disable wins.
- Honored even in a secure execution environment (`AT_SECURE` on Linux), so an operator or wrapper can still disable caching on a privileged process.
- Read each time hipDNN resolves the cache root, not once per process, so it can be toggled between runs without restarting anything long-lived.
- Takes precedence over `HIPDNN_CACHE_STORE_URL` and programmatic `hipdnnBackendSetCacheConfig_ext()` / `hipdnn_frontend::setCacheConfig()`; in-process `L0` memoization stays active.

#### HIPDNN_CACHE_STORE_URL

Selects the persistent `L1` backing store for the unified cache by URL, overriding `HIPDNN_CACHE_DIR` and `hipdnnBackendSetCacheConfig_ext()`.

| Value            | Description                                            |
|------------------|--------------------------------------------------------|
| (unset or empty) | Use the built-in `file` store at `HIPDNN_CACHE_DIR` (or the default cache root) |
| `file://<path>`  | Use the built-in per-entry file store at `<path>` (`~` expanded as for `HIPDNN_CACHE_DIR`) |
| `<scheme>://...` | Open the store through the loaded cache-store plugin serving `<scheme>` (e.g. `postgresql://host:5432/db`) |

Credentials in userinfo (`user:password@`) must percent-encode reserved RFC 3986 delimiters (`/` as `%2F`, `?` as `%3F`, `#` as `%23`, and `@` as `%40`) so URL parsing does not split the authority early. Userinfo passwords and secret query parameters (`password`, `passwd`, `token`, `access_token`, `api_key`, `secret`, `signature`, `x-amz-signature`) are redacted in logs and in `hipdnnBackendGetCacheConfig_ext()`. Node-local file identities (`identity/files`) stay in process memory on shared filesystems and plugin stores. Ignored under secure execution (`AT_SECURE`).

If opening a plugin store fails, the unified cache continues in memory. A later access retries the open after one second. Each unsuccessful retry doubles the delay up to five minutes. There is no background retry or replay of earlier writes.

#### HIPDNN_CACHE_SHARED_L1

When set to a truthy value (`1`, `true`, `on`, `yes`, `enable`, `enabled`), keeps the unified cache's `L1` file store on `HIPDNN_CACHE_DIR` even when filesystem detection classifies that root as shared/network storage, suppressing automatic relocation to `${TMPDIR:-/tmp}/hipdnn-<uid>` and disabling runtime pruning on that shared tree.

##### Multi-node and container launches on Linux

For distributed jobs, choose a **node-local** cache directory before starting the ranks. For example, have the job launcher provision a private directory on local SSD and mount it at `/cache/hipdnn` in each container on that node. Use the same directory only for ranks that trust each other: the cache holds executable GPU code. Set these variables inside the container:

```bash
unset HIPDNN_CACHE_STORE_URL HIPDNN_CACHE_SHARED_L1
export HIPDNN_CACHE_DIR=/cache/hipdnn
```

Use a Docker bind mount, an Apptainer `--bind` or a node-local Kubernetes volume. An `emptyDir` is shared only within one pod. With Slurm, use the site's node-local scratch path; hipDNN does not interpret scheduler variables. Query `hipdnnBackendGetCacheConfig_ext()` inside each container to check the effective store URL. An empty URL means there is no active persistent store.

- **NFS home or explicit NFS root:** Only the unified cache relocates. It does not read the original directory as a second tier or publish entries back to it. The ingestor winner and autotune ranking caches still use their configured root. If `TMPDIR` is set but shared or unsafe, the unified cache falls back to memory, not another search of `/tmp`.
- **Cold starts:** Concurrent ranks can compile the same missing kernel before any of them writes it. Atomic publication prevents partial reads, not duplicate compilation. To reduce duplication, run a representative warm-up once per node and GPU target before launching the other ranks, using the same cache mount and compiler settings.
- **Container storage:** A private `/tmp` gives each container a separate cache. OverlayFS is classified as local even if the underlying storage is remote. A `tmpfs` cache can count against the job's memory limit. Budget `HIPDNN_CACHE_L0_MAX_SIZE` per process and `HIPDNN_CACHE_MAX_SIZE` per independent local directory.
- **NFS outages:** Even the initial filesystem probe can block on a hard-mounted NFS path. Store retries cannot interrupt a blocked filesystem call. Set an explicit local root to avoid probing an NFS home for cache placement. If you force shared `L1`, every rank can generate metadata traffic, cross-node record merges are not atomic, and size limits do not trigger runtime pruning. Arrange quotas and cleanup outside the job.

#### Unified-Cache Size Limits

Every limit the unified cache places on memory and disk use can be set from the environment. Each value is read on every cache lookup.

| Variable | Limit | Default | Accepted Values |
|----------|-------|---------|-----------------|
| `HIPDNN_CACHE_MAX_SIZE` | `L1` bytes | `10GiB`, on any filesystem | Size |
| `HIPDNN_CACHE_MAX_ENTRIES` | `L1` entries | `1000000` | Count |
| `HIPDNN_CACHE_MAX_PINNED_SIZE` | `L1` bytes kept for pinned entries | 25% of the `L1` byte cap, at most `128MiB` | Size, at most the `L1` byte cap |
| `HIPDNN_CACHE_MAX_PINNED_ENTRIES` | `L1` entries kept for pinned entries | 25% of the `L1` entry cap | Count, at most the `L1` entry cap |
| `HIPDNN_CACHE_L0_MAX_SIZE` | In-process (`L0`) bytes, per process | `1GiB` | Size; `0` keeps nothing in `L0` |
| `HIPDNN_CACHE_L0_MAX_ENTRIES` | In-process (`L0`) entries, per process | `1000000` | Count; `0` keeps nothing in `L0` |
| `HIPDNN_CACHE_MAX_CODE_ENTRY_SIZE` | Largest code object cached | `16MiB` | Size |
| `HIPDNN_CACHE_MAX_RECORD_ENTRY_SIZE` | Largest record cached | `1MiB` | Size |
| `HIPDNN_CACHE_MIN_FREE_PERCENT` | Free space `L1` leaves on its filesystem | `10` | `0` to `99`, with an optional `%`; `0` turns the check off |

- The defaults are sized not to limit a normal workload. Lower them where memory or disk is short.
- A size is a positive number of bytes, optionally with a binary suffix: `K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB`, `T`/`TB`/`TiB`. A count uses the same parser. Zero (except for the `L0` caps), negative, overflowing and malformed values are ignored, and the default applies.
- `HIPDNN_CACHE_MAX_SIZE` and `HIPDNN_CACHE_MAX_ENTRIES` override `maxSizeBytes` and `maxEntries` in `hipdnnBackendSetCacheConfig_ext()`. The other limits have no API setting.
- On a RAM-backed filesystem (`tmpfs`, `ramfs`; for example a RAM-backed `/tmp` that `L1` was relocated to), cached entries occupy memory charged to the job, and on APUs such as MI300A that memory is the GPU's. Lower `HIPDNN_CACHE_MAX_SIZE` there if memory is tight.
- When usage passes either `L1` cap on a node-local store, pruning removes rotating entries, least recently used first, down to 90% of the cap. Pinned entries are removed only when they exceed their own reserve.
- A lowered `L1` cap applies at the next write; a lowered `L0` cap applies at the next insertion into process memory.
- A value larger than its entry limit is returned to the caller but not cached. The built-in file store also refuses any entry file over `64MiB`, so a larger entry limit only affects process memory and cache-store plugins.
- While less than `HIPDNN_CACHE_MIN_FREE_PERCENT` of the filesystem under `L1` is free, new entries stay in process memory. Free space is checked at most every 30 seconds.
- Ignored in a secure execution environment (`AT_SECURE` on Linux); only `HIPDNN_DISABLE_CACHE` is still honored there.

#### HIPDNN_CACHE_NAMESPACES

`;`-separated `pattern=mode` rules controlling per-namespace tier participation in the unified cache (later matching rules win; `*` matches one `/` component).

| Mode     | Behavior                                               |
|----------|--------------------------------------------------------|
| `off`    | Bypass both `L0` and `L1`                              |
| `memory` | Keep entries in process memory (`L0`) only             |
| `local`  | Use `L0` and node-local `L1`                           |
| `full`   | Use all enabled tiers (default)                        |

**Example:**
```bash
export HIPDNN_CACHE_NAMESPACES="selection=memory;plugins/*/code=local"
```

#### HIPDNN_CACHE_SALT

Mixes an arbitrary string into every unified-cache key in this process, isolating cache entries logically without changing directories. Ignored under secure execution (`AT_SECURE`).

#### HIPDNN_CACHE_VERIFY and HIPDNN_CACHE_TRACE

Diagnostic switches for the unified cache (truthy values `1`, `true`, `on`, `yes`, `enable`, `enabled`):

- `HIPDNN_CACHE_VERIFY=1`: On a hit, still runs the producer (for example recompiling the kernel via hipRTC) and compares the freshly produced bytes against the cached entry, logging a warning if they differ.
- `HIPDNN_CACHE_TRACE=1`: Logs every `hit L0`, `hit L1`, `miss`, `write L0`, and `write` event at `INFO` level with its namespace and 16-hex entry digest prefix (requires `HIPDNN_LOG_LEVEL=info`).

#### Compiler and Runtime Environment Mixed into Unified-Cache Keys

The cache distinguishes code generated with different compiler settings, including `GPU_ENABLE_WGP_MODE`, `AMD_COMGR_USE_EMBEDDED_LIBCXX`, `CLANG_NO_DEFAULT_CONFIG` and supported flags in `HIPRTC_COMPILE_OPTIONS_APPEND`, `HIPRTC_LINK_OPTIONS_APPEND` and `AMD_COMGR_DRIVER_OPTIONS_APPEND`. Set the environment before launching workers. Do not change it during a compilation.

The HIP kernel provider bypasses reuse for unrecognized options, debug and temporary output, and inputs such as `-include`, `--config` and `@response` files whose contents can change without a change to the command line. Nonempty `AMD_COMGR_SAVE_LLVM_TEMPS`, `HIP_DEVICE_LIB_PATH`, `LLVM_PATH` or `CLANG_CONFIG_PATH` also prevent reuse.

### Autotune Ranking Cache (`autotune-rankings/`)

The second `HIPDNN_CACHE_DIR` consumer: the exact-match engine-ranking record consulted by the
`SelectionHeuristic::Config` built-in policy and gated by `HIPDNN_DISABLE_EXACT_ENGINE_CACHE` (above).
It persists the engine order an exhaustive autotune run measured, keyed on the (graph, device) pair
that produced it, so a later process facing the identical graph on the identical device can reuse
the ranking instead of re-benchmarking.

**On-disk layout:**
`$HIPDNN_CACHE_DIR/autotune-rankings/<data_sdk-version>/<combined-key-hex>.jsonl` -- one shard
file per key, named by the hex encoding of a 64-bit hash of the serialized graph's
cache-relevant content concatenated with a 64-bit hash of the serialized device properties. The
graph hash ignores fields the schema marks `(cache_ignore)` and resolves `(cache_uid)` tensor
references positionally, so two graphs that differ only there share a shard.

The directory component is the `data_sdk` library's version string
(`MAJOR.MINOR.PATCH.TWEAK`), where `TWEAK` is the short git commit hash the build was configured
from (or the literal `unknown` if that git command failed at configure time). A rebuild from a
different commit therefore reads and writes a different subdirectory: a field-deployed cache can
never be misread by a newer build, but a developer who rebuilds every few minutes will rarely see
a hit at all, since every rebuild starts that commit's subtree empty.

**What populates it.** `Graph::autotuneExhaustiveSweep()` (Python:
`autotune_exhaustive_sweep()`). A record is keyed on the graph and device *only* -- not on
knobs, engine filters, or the workspace budget -- and every later run of that graph consults
it however that run is configured. A ranking is written only when the sweep covered every
engine a later run could see: one candidate per engine with no knob variants, no
`engineIdFilter` or deselect filter, and a workspace at least as large as
`get_autotune_workspace_size()` reports. A sweep that does not meet this still runs and still
returns its results, but declines the write and reports `NOT_ATTEMPTED_PARTIAL_SWEEP`.

**A re-tune refreshes the record.** Writing a ranking identical to what a shard already holds
for that key is a no-op. Writing a ranking that measured the same
engines in a different order appends a new line -- lookups resolve multiple lines for one key
last-line-wins, so the newest measurement is what a later process sees. The one write that is
*not* accepted as a refresh: one whose sampled-engine set is a strict subset of what the shard
already has recorded (e.g. a run scoped with an engine filter) is declined outright, so a
narrower sweep can never regress a full-coverage record to one that then fails every later
lookup.

**A lookup never creates anything.** A key with no stored ranking is an ordinary miss. It leaves
no file behind and holds no open file handle; only a write creates the versioned subtree and its
shards. This matters because `Config` heads every mode's heuristic policy list, so the lookup runs
for every graph, over an unbounded key space: a lookup that created files would leave one empty
file per distinct graph ever looked up.

**Decline modes visible in `HIPDNN_LOG_LEVEL=info` logging**, each with its own distinguishable
`[BuiltInConfig] policyFinalize:` log fragment:

| Log fragment                            | Meaning                                                            |
|------------------------------------------|---------------------------------------------------------------------|
| `disabled`                              | `HIPDNN_DISABLE_EXACT_ENGINE_CACHE` is set; lookup skipped entirely |
| `unkeyable(no device properties set)`   | The descriptor never had device properties set |
| `unkeyable(empty graph or device view)` | The serialized graph or device buffer was empty |
| `exact-match cache miss`                | The (graph, device) key has no shard record |
| `exact-match cache unavailable` (warn)  | The shard could not be opened, locked, or read, or its version line did not match this build |
| `rejected--unsampled`                   | A live candidate engine was never sampled by the stored ranking |
| `declined--malformed record` (warn)     | The stored order holds an engine id more than once, so it cannot be applied to the candidate set. Re-run the exhaustive sweep to replace it |
| `declined--fewer than 2 candidates`     | Fewer than two ids remain after filtering the stored order to live candidates |
| `hit(exact)`                            | Every stored id is a live candidate; the stored order applies unchanged |
| `hit(partial)`                          | The stored order applies after dropping sampled-but-now-absent ids |

Every one of these is a fall-through, not an error: on any decline the outer heuristic loop simply
continues to the fuzzy `HIPDNN_HEUR_CONFIG_PATH` rules and static ordering, exactly as if the
exact-match cache did not exist.

**Deleting `autotune-rankings/` is always safe.** Every read path above fails soft to "consult the
fuzzy rules instead" -- there is no path that treats a missing, empty, or unreadable shard as an
error. The next matching graph simply autotunes and repopulates it.

### Logging Variables

hipDNN provides the following environment variables to control logging behavior:

#### HIPDNN_LOG_LEVEL

Sets the minimum severity that will be emitted. Levels are inclusive: choosing a level enables
messages at that level and all higher severities.

| Level | Description |
|-------|-------------|
| `off` | Disables all logging (default) |
| `info` | General informational messages |
| `warn` | Potential issues that do not interrupt execution |
| `error` | Recoverable errors that may affect results or performance |
| `fatal` | Unrecoverable errors; the operation will not continue |

#### HIPDNN_LOG_FILE

Specifies the file path where logs will be **appended**. If not set, logs are written to `stderr`.

hipDNN reads this variable and opens the file the first time logging is enabled, by `HIPDNN_LOG_LEVEL` or by `setGlobalLogLevel()`; while the level is `off`, no file is created. The destination then stays fixed for the process. If the file cannot be opened (for example, the path is a directory or its parent cannot be created), hipDNN prints one warning naming `HIPDNN_LOG_FILE` on `stderr` and writes the logs to `stderr` instead.

**Example:**
```bash
export HIPDNN_LOG_FILE=/path/to/hipdnn.log
```

#### HIPDNN_LOG_GRAPH_DIR

Controls graph structure logging. When set to a non-empty directory path, graphs are written as JSON files during finalization.

| Value      | Description                                            |
|------------|--------------------------------------------------------|
| (unset)    | Graph logging disabled (default)                       |
| `<path>`   | Write graph structures as JSON files to the given directory |

Graph JSON files are written to the directory specified by `HIPDNN_LOG_GRAPH_DIR`. If the directory does not exist, it is created automatically. Relative paths are resolved against the current working directory. Files are named `graph_<id>.json` after the graph's own ID, so finalizing a graph again, or replaying a serialized one, reuses a single file. A graph rebuilt from scratch is a new graph with a new ID and is written separately; point the variable at a per-process directory if many processes share one output location.

Names that are not valid UTF-8 are written with the invalid bytes replaced by U+FFFD. A graph that cannot be written is reported as a warning in the log; finalization succeeds regardless. A graph holding a NaN or infinity is not written at all, because JSON cannot represent it; the warning names the field.

This variable is independent of `HIPDNN_LOG_LEVEL` and `HIPDNN_LOG_FILE`.

**Example:**
```bash
export HIPDNN_LOG_GRAPH_DIR=/tmp/hipdnn_graphs
```

#### Execution plan run counts

With `HIPDNN_LOG_LEVEL=info`, each successful `hipdnnBackendExecute` call writes one log line. The line identifies the execution plan and shows how many times that plan has been submitted:

```text
API success: [hipdnnBackendExecute] executionPlan=ExecutionPlanDescriptor: {planId=3, graphId=1b4e28ba-2fa1-4d3b-a3f5-ef19b5a7633b, workspaceSize=0, engineId=..., engineConfig=0x...}, executionCount=42
```

- `planId` is unique for each execution plan in the process.
- `graphId` is the ID of the graph that the plan was finalized from. It matches the `graph_<id>.json` file name from `HIPDNN_LOG_GRAPH_DIR`. A plan loaded from a serialized plan shows `graphId=(none)`.
- `executionCount` starts at 1 for each plan and increases by 1 for each successful submission of that plan. A call that returns an error does not increase the count.

`hipdnnBackendExecute` queues the work on the handle's stream and can return before the GPU work finishes. `executionCount` therefore counts successful submissions, not completed GPU executions.

To get the submission count for each plan, use the largest `executionCount` value for each `planId`.

### MIOpen Plugin Logging

> [!TIP]
> 💡 When using the MIOpen Provider Plugin, you can use MIOpen-specific environment variables to control the underlying library's logging behavior.

For more details about MIOpen logging, see the latest [MIOpen Debug and Logging documentation](https://rocm.docs.amd.com/projects/MIOpen/en/develop/how-to/debug-log.html). All MIOpen environment variables remain compatible with hipDNN's MIOpen Provider Plugin.

### Test Configuration

#### HIPDNN_GLOBAL_TEST_SEED

Controls the random number generator seed used across hipDNN tests. This allows for reproducible test runs or full randomization when needed.

| Value        | Description                                                |
|--------------|------------------------------------------------------------|
| (not set)    | Uses default seed value of `1` (default behavior)         |
| `<number>`   | Uses the specified decimal seed, from `0` to `4294967295` (e.g., `42`, `12345`) |
| `RANDOM`     | Generates a random seed using `std::random_device`        |

> [!NOTE]
> The `RANDOM` value is case-insensitive (`random`, `Random`, `RANDOM` all work).
>
> Any other value that is not a plain decimal number in the accepted range uses the default seed `1`. This includes an empty value, a sign (`-1`, `+42`), surrounding whitespace, trailing characters (`12abc`) and values above `4294967295`.

**Examples:**
```bash
# Use a specific seed for consistent results
export HIPDNN_GLOBAL_TEST_SEED=42

# Use default seed (1) for reproducible tests
unset HIPDNN_GLOBAL_TEST_SEED

# Use random seed for each test run
export HIPDNN_GLOBAL_TEST_SEED=RANDOM
```

**Best Practices:**
- Use the default seed (1) for CI/CD pipelines to ensure consistent test results
- Use a specific numeric seed when debugging to reproduce exact test conditions
- Use `RANDOM` during development to catch edge cases with different data patterns

---


## Logging Configuration APIs

### User Log Callbacks

One or more user callback functions can be registered to receive log messages from the hipDNN library. User callbacks do not replace console/file logging, rather they provide an additional parallel method to receive log messages.

Each callback is uniquely identified by the composite key `(callback, userHandle)`, which allows registering the same callback function multiple times with different user handles (e.g., for different logging destinations).

#### Callback Signature

User callbacks must conform to the following C signature:

```c
typedef void (*hipdnnUserLogCallback_t)(hipdnnUserLogCallbackHandle_t userHandle,
                                        hipdnnSeverity_t severity,
                                        const char* message);
```

- `userHandle` — The opaque user-provided pointer passed back on each invocation
- `severity` — The severity level of the log message
- `message` — The formatted log message (null-terminated string)

#### Registering a Callback

The frontend API function `setUserLogCallback()` registers, updates, or removes a callback:

```cpp
Error setUserLogCallback(hipdnnUserLogCallback_t callback,
                         hipdnnSeverity_t minLevel,
                         LogCallbackMode mode,
                         hipdnnUserLogCallbackHandle_t userHandle);
```

**Parameters:**
- `callback` — The callback function to invoke (must be non-null)
- `minLevel` — Minimum severity level for messages delivered to this callback. Use `HIPDNN_SEV_OFF` to remove the callback.
- `mode` — `LogCallbackMode::ASYNC` (default, non-blocking) or `LogCallbackMode::SYNC` (blocking)
- `userHandle` — Non-null opaque pointer passed to the callback and used as part of the unique ID

**Behavior:**
- If `(callback, userHandle)` is not yet registered: **adds** a new registration
- If `(callback, userHandle)` is already registered: **updates** the level and/or mode
- If `minLevel` is `HIPDNN_SEV_OFF`: **removes** the registration

> [!NOTE]
> * The messages delivered to the callback are also subject to the global log level set by the `HIPDNN_LOG_LEVEL` environment variable or the `setGlobalLogLevel()` API. A callback registered at `HIPDNN_SEV_INFO` will not receive info-level messages if the global level is set to `HIPDNN_SEV_WARN` or higher.
> * The hipDNN logger has an internal log message queue of 8192 messages. Once the message queue is full, the
> hipDNN library will block on subsequent logging calls until space is made available in the queue. The
> callbacks must ensure that they are consuming messages and returning promptly to avoid stalling hipDNN.

#### Callback Modes

| Mode | Description |
|------|-------------|
| `LogCallbackMode::ASYNC` | Callback is invoked on a background worker thread. hipDNN is not blocked while the callback runs. Recommended for production use. |
| `LogCallbackMode::SYNC` | Callback is invoked on the calling thread. hipDNN blocks until the callback returns. Recommended only for debugging or testing. |

#### Removing a Callback

To remove a callback, call `setUserLogCallback()` with `minLevel` set to `HIPDNN_SEV_OFF`:

```cpp
auto error = setUserLogCallback(myCallback, HIPDNN_SEV_OFF, LogCallbackMode::ASYNC, myHandle);
```

After this call returns:
- The callback will not be invoked again
- Any pending async log messages for this callback are abandoned
- The caller can safely destroy data referenced by `userHandle`

#### Example

```cpp
#include <hipdnn_frontend.hpp>

using namespace hipdnn_frontend;

struct MyLogContext {
    std::ofstream logFile;
};

void myLogCallback(hipdnnUserLogCallbackHandle_t userHandle,
                   hipdnnSeverity_t severity,
                   const char* message) {
    auto* ctx = static_cast<MyLogContext*>(userHandle);
    ctx->logFile << message << std::endl;
}

// Register an async callback at INFO level
MyLogContext ctx{std::ofstream("my_log.txt")};
auto error = setUserLogCallback(&myLogCallback, HIPDNN_SEV_INFO,
                                LogCallbackMode::ASYNC, &ctx);

// ... use hipDNN APIs ...

// Remove the callback when done
error = setUserLogCallback(&myLogCallback, HIPDNN_SEV_OFF,
                           LogCallbackMode::ASYNC, &ctx);
// ctx can now be safely destroyed
```

### Log Level APIs

The following frontend API functions can programatically read and override the log level set by the `HIPDNN_LOG_LEVEL` environment variable:
```
Error getGlobalLogLevel(hipdnnSeverity_t& level)
```
Returns the current log level in use by the hipDNN library, including `HIPDNN_SEV_OFF` if logging is not enabled.
```
Error setGlobalLogLevel(hipdnnSeverity_t level)
```
Sets hipDNN to the specified log level. Use `HIPDNN_SEV_OFF` to disable logging.

## Error Handling

hipDNN provides functions for retrieving error information:

### Getting Error Strings

``` const c
// Convert status code to string
 char* error_str = hipdnnGetErrorString(status);

// Get detailed error message for the current thread
char message[HIPDNN_ERROR_STRING_MAX_LENGTH];
hipdnnGetLastErrorString(message, sizeof(message));
```

### Best Practices

1. Check return status codes from all hipDNN API calls
2. Use `hipdnnGetLastErrorString` for detailed error context
3. Enable appropriate logging levels during development and debugging
4. Configure logging to files for production deployments
