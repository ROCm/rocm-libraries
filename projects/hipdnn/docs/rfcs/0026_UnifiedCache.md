# RFC 0026: hipDNN unified cache

- Contributors: Brock Hargreaves, Adam Dickin, Chris Miserva
- **Status**: Planned
- **Status notes**: Proposed. Every open question has a proposed decision (§17); any decision can still change in review or when implementation shows it is wrong. Steps 1-3, the cache-store plugin C ABI (`CachePluginApi.h` 1.0.0) with L1 plugin routing, and the initial six public C cache configuration/discovery/plugin-path calls are open in PR [#17820](https://github.com/ROCm/rocm-libraries/pull/17820); `libhipdnn_cache_postgres` and the L2/maintenance surface of step 8 are implemented on follow-on unmerged branches (§13); nothing is on `develop` yet. The per-consumer caches described in §3 are on `develop` today. Tracking: ALMIOPEN-1870 (epic), ALMIOPEN-3470 (this RFC).
- **Last verified**: 2026-12-18 against `develop`, PR [#17820](https://github.com/ROCm/rocm-libraries/pull/17820), and the follow-on implementation branches listed in §13
- **Related**: [RFC 0005: Versioning](./0005_Versioning.md), [RFC 0008: Overridable tensor shapes](./0008_OverridableTensorShapesDesign.md), [RFC 0009: Execution plan serialization](./0009_CompiledPlanSerialization.md), [RFC 0012: cuDNN shim](./0012_CuDNN_Shim.md), [RFC 0013: Autotuning](./0013_Autotune.md), [RFC 0019: Universal heuristic descriptor](./0019_UniversalHeuristicDescriptor.md), RFC 0023: Runtime kernel compilation (draft, [#14574](https://github.com/ROCm/rocm-libraries/pull/14574))

## Table of Contents

1. [Summary](#1-summary)
2. [Motivation](#2-motivation)
3. [Current state](#3-current-state)
4. [Requirements](#4-requirements)
5. [Consumers and data classes](#5-consumers-and-data-classes)
6. [Architecture](#6-architecture)
7. [Keys](#7-keys)
8. [Storage layer](#8-storage-layer)
9. [Shared and distributed filesystems](#9-shared-and-distributed-filesystems)
10. [Interaction with comgr and MIOpen caches](#10-interaction-with-comgr-and-miopen-caches)
11. [Public API](#11-public-api)
12. [Failure handling and observability](#12-failure-handling-and-observability)
13. [Migration](#13-migration)
14. [Known failure modes and how they are closed](#14-known-failure-modes-and-how-they-are-closed)
15. [Risks](#15-risks)
16. [Test plan](#16-test-plan)
17. [Design decisions](#17-design-decisions)
18. [Appendix A: Measurements](#appendix-a-measurements)
19. [Appendix B: MIOpen caching history](#appendix-b-miopen-caching-history)
20. [Appendix C: cuDNN cache surface](#appendix-c-cudnn-cache-surface)
21. [Appendix D: Prior art](#appendix-d-prior-art)

## 1. Summary

hipDNN gets one unified cache, owned by the backend and used by every consumer, the way logging is: autotuning, graph-level heuristics, and each engine plugin (kernel benchmarking results, kernel tuning, JIT-compiled code objects). The backend stores opaque values under opaque keys, in namespaces that belong to those consumers. It runs inside the application's process; it is not a separate process or server. Plugins reach the cache through a callback set and never open cache files themselves.

**First priority: JIT-compiled code objects.** hipDNN compiles kernels at plan build, and today only comgr's own cache keeps them between processes; it switches itself off on network filesystems (§9.1). A `hip_mlops` compile costs about 180 ms without a cache and 19 ms from comgr's cache (Appendix A); in a prototype of this design, a hit in the node-local tier cost 0.29 ms per kernel. The first consumer to ship is therefore runtime-compiled code (`plugins/<name>/code`, §7.3), on a node-local disk, without waiting for the shared tier (§13 steps 1-3). Engine selection, kernel benchmarking and cross-node sharing follow.

**Scope.** PR [#17820](https://github.com/ROCm/rocm-libraries/pull/17820) covers L0 and L1. L2, publish, pre-warm and the PostgreSQL results below belong to the follow-on design and prototypes (§13), not that PR.

The proposed cache has three tiers: an in-process memo (L0), a node-local writable tier (L1), and a shared tier (L2) that processes read and do not write, except for an opt-in runtime writer; it is filled by an explicit publish or pre-warm step or by that writer (§8.6). Each tier exists for a different reason (§8.5). Every tier below the in-process memo is a store behind one interface with a written contract (§8.3, §8.4): whole-entry reads, safe concurrent writes, no locks held between calls, read-only operation, deadlines for network services and non-fatal errors (including the limits of filesystem I/O, §12). The core frames and verifies every entry itself, so the storage technology can change without touching consumers, plugins or the public API. More stores, such as a networked database that every node writes during a run, are added behind the same interface without changing consumers, the plugin callback set or the public API (R3, §8.3); sites and users can supply their own as cache-store plugins (§8.3, R17).

hipDNN's default store is one immutable file per entry, written with an atomic rename and read without `mmap` (§8.8). It takes no file locks on shared storage, which is what lets the cache work on network and distributed filesystems, where MIOpen's and comgr's caches either fail or turn themselves off (§9, Appendix B). A PostgreSQL store is the first networked store (§8.3); on 8 nodes it served every JIT code object to 32 processes with no compiles (§16.5). Engine selection keeps one record per graph, device, ranking metric and effective heuristic policy configuration, from autotuning or a heuristic model, with its origin and the provenance of every candidate engine. A change to one of the record's own candidates makes it a miss, or for an autotune record whose chosen engine did not change, stale; a change to an engine that does not apply to the graph never touches it (§7.4).

The public API matches cuDNN where cuDNN has an equivalent: the dynamic-shape flag, the application-owned `KernelCache` with JSON serialization, and the default kernel cache controls. cuDNN has no cache-directory control in its library (Appendix C), so the persistent tiers, their locations and their limits are hipDNN extensions.

## 2. Motivation

- **Every consumer built its own cache.** Autotune rankings, ingestor winners and JIT modules each have their own path, key, format, locking and switches (§3). ALMIOPEN-2465 gave them a shared root, but the stores are still separate.
- **The caches cannot be shared across jobs and nodes.** Cluster jobs land on different nodes, home directories are on NFS, Lustre or GPFS, and node-local `/tmp` is usually wiped between jobs. MIOpen moves its default caches to `$TMP` on recognised network filesystems, and comgr turns its default cache off (§9). The cost of starting cold is large: in [rocm-libraries#876](https://github.com/ROCm/rocm-libraries/issues/876), 32× MI250X under SLURM took 545 min per 5k steps cold against 110 min warm, every job. hipDNN's own JIT compiles cost about 180 ms per `hip_mlops` kernel variant without a cache and 19 ms with one (Appendix A).
- **The failure modes are known.** MIOpen has six years of cache defects on shared storage: corrupted SQLite files, lock timeouts, cross-node locking that was merged and then reverted (Appendix B). comgr crashed with `SIGBUS` on NFS and now disables its cache there. cuDNN shipped false cache hits. A new design should close each of these by construction.
- **Shared storage is where the complexity is.** On one node's local disk a cache is simple: an atomic rename or a local lock is enough, and almost any format works. The hard requirements come from network and distributed filesystems, where nodes see each other's writes late, locks do not work reliably across nodes, `mmap` can fault when another node replaces a file, and metadata operations are slow. Half of the failures in §14 happen only on shared storage, and every cache surveyed in Appendix D that writes to shared storage has open bugs there. Most of this design exists for that case (§9).
- **cuDNN parity.** hipDNN defines the cuDNN kernel-cache enums but does not implement them, and the cuDNN shim ignores `set_kernel_cache` and `set_dynamic_shape_enabled` (§3.4).

## 3. Current state

### 3.1 Persistent caches on `develop`

| | Autotune exact-match rankings | Ingestor winner cache |
|---|---|---|
| Owner | Backend (`AutotuneRankingStore.hpp` in `heuristics/config/`); written by `Graph::autotuneExhaustiveSweep()` through `hipdnnBackendWriteEngineRankingResults_ext`; read by the `SelectionHeuristic::Config` policy | plugin_sdk (`ingestor/WinnerCacheFile.hpp`, `KernelIngestorStateManager.hpp`), opened by the plugin itself |
| Location | Under `<root>/autotune-rankings/`: `<data_sdk version>/<key hex>.jsonl` | Under `<root>/ingestor-winners/`: `<version>/<engine>/<uhd id>/<revision>-<model hash>/<arch>/winners.jsonl` |
| Key | `GraphContentKey` hash plus a hash of serialized `DeviceProperties`, which includes `device_id`, the HIP ordinal (`heuristics/DeviceProperties.cpp:29`) | `GraphContentKey` plus `DeviceKey` (arch with features, warp size, CU count, memory size, bus width and clock, LDS; no ordinal, `ingestor/DeviceKey.hpp`) |
| Concurrency | `LineStore`: in-process mutex plus `fcntl`/`LockFileEx` whole-file lock; append-only | `LineStore`, as for autotune |
| Controls | `HIPDNN_CACHE_DIR`, `HIPDNN_DISABLE_CACHE`, `HIPDNN_DISABLE_EXACT_ENGINE_CACHE` | Same root and kill switch |

The shared root comes from `data_sdk/.../utilities/CacheRoot.hpp`: `HIPDNN_DISABLE_CACHE` first, then `HIPDNN_CACHE_DIR`, then `~/.cache/hipdnn/` on Linux or `%USERPROFILE%\.hipdnn\cache\` on Windows. It is re-read on every call and never throws. `HIPDNN_HEUR_CONFIG_PATH` is a separate user-supplied rules file, re-parsed on every `policyFinalize`.

Problems with these stores:

- Both version directories change on every git commit, so every rebuild starts empty and old directories are never removed (`docs/Environment.md`, `HIPDNN_CACHE_DIR`).
- The autotune key contains the HIP ordinal, so a ranking measured on GPU 0 misses on GPU 1 of the same node.
- A winner-cache lookup that misses creates an empty shard file. Its shard is always opened read-write, so a read-only cache directory always misses and a winner cache cannot ship with an engine (`docs/Environment.md`).
- `LineStore` keeps one never-closed file descriptor per shard touched, and locks on every read.
- Neither store checks what filesystem the root is on.

### 3.2 In-memory caches

hip-kernel-provider keeps loaded modules in process-wide maps that are never evicted: `SdpaModuleCache` (key: arch, TOC key, function; no device ordinal), `HipMlopsModuleCache` (key: kernel file and compile options; no device ordinal; tracked as ALMIOPEN-2550, `compilation/Kernel.hpp:22`), and one `KpackModuleCache` per ingestor pack (key includes the device ordinal and SHA-256). The ingestor also keeps LRU caches of catalogs, verdicts and winners per state manager. The backend memoizes per-descriptor results (serialized graph, engine details, workspace size, serialized plan bytes). These stay in memory; this RFC does not persist them, but they are the in-process tier the unified cache sits behind.

### 3.3 Runtime compilation

`hip_mlops` (BatchNorm, LayerNorm, RMSNorm, Resample) compiles embedded HIP source with hipRTC at plan build and caches the loaded module in memory only. hipRTC compiles through comgr, whose own disk cache is the only persistence today (§10). Shapes such as `INNER_SIZE` and `STRIDE` are compiled in as `-D` defines, so each shape is a separate compile.

### 3.4 cuDNN kernel-cache surface

| Item | State |
|---|---|
| `HIPDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR` (12) | Enum only. `DescriptorFactory` returns `NOT_SUPPORTED`. |
| `HIPDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE` (306) | Enum only. Get and set return `NOT_SUPPORTED` (`ExecutionPlanDescriptor.cpp:163,221`). |
| `HIPDNN_ATTR_KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED` (1100) | Enum only |
| `HIPDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED` (603) | Enum only; `GraphDescriptor` does not handle it |
| Kernel-cache `OPERATION_GRAPH`, `JSON_REPRESENTATION`, `REVISION`, `ENTRY_COUNT` | Missing |
| Native frontend `set_dynamic_shape_enabled`, `KernelCache`, `set_kernel_cache` | Missing |
| cuDNN shim | `set_dynamic_shape_enabled` and `set_kernel_cache` log and ignore (`detail/graph_wrapper.h:539-552`); `KernelCache` is an empty placeholder and a non-null cache makes `ExecutionPlanBuilder::build()` return `NOT_SUPPORTED` (`detail/frontend_types.h:101-105`) |
| `Graph::key()` | Missing (ALMIOPEN-2523) |

## 4. Requirements

The requirements come from ALMIOPEN-1870. Each has a check.

| ID | Requirement | Check |
|---|---|---|
| R1 | One key-value cache in the backend, used by every consumer in §5 | Each consumer stores and restores through the unified cache; no consumer opens a cache file |
| R2 | Plugins use the unified cache through a callback set and do not choose paths, open files or evict | Grep of plugins and plugin_sdk finds no cache file I/O; plugin tests pass unchanged with the in-memory reference store and with the default store |
| R3 | hipDNN can add stores later, such as a database or site store, without changing consumers or the plugin callback set and without breaking changes to the public API | A test store that reports `persistent` and `shared_read_safe` is added as an extra L2 source; an entry held only in that store is a hit for each consumer, including plugins through the callback set, with no change to consumer code or to the callback struct |
| R4 | Per-consumer key schemes, with shared key builders | Each consumer's key is specified (§7.3) and covered by key-completeness tests (§16) |
| R5 | Versioned: entries from an incompatible build are never used | Changing any versioned key component is a miss |
| R6 | Device specific without being ordinal specific (§7.2) | Same SKU at a different ordinal hits; a different SKU or target ID misses |
| R7 | Safe for multiple processes, users and nodes, on Linux and Windows, including network and distributed filesystems | Store contract suite (§16.1) on each supported medium; core tests (§16.2) |
| R8 | Size measured and bounded; rotating entries evicted; pinned entries kept within a reserved budget | Size and eviction tests |
| R9 | Never fatal: a missing, unwritable, corrupt or foreign cache degrades to no persistence and is logged | Fault-injection tests |
| R10 | No filesystem lock across nodes, and no lock held between calls | Contract rule C5; design review |
| R11 | Storage technology chosen with evidence; no raw text files; SQLite not assumed | §8.8 and §17 record the choice; contract-suite and benchmark results in the step 1 PR |
| R12 | cuDNN-compatible API where cuDNN has an equivalent; everything else as hipDNN extensions | §11 parity table |
| R13 | Each known MIOpen, comgr and cuDNN cache failure mode is covered or explicitly out of scope | §14 |
| R14 | Invalidation documented per consumer | §7.3 |
| R15 | Results can be shared across jobs and nodes and shipped pre-filled | Publish and pre-warm tests (§8.6) |
| R16 | The default store's technology can be replaced without changing consumers, plugins, the plugin ABI or the public API | Contract suite and core tests pass against at least two store implementations, one of them the in-memory reference store |
| R17 | A user or site can replace or add a store with their own, as a plugin, without rebuilding hipDNN (ALMIOPEN-1870: "a user can inject their own cache callback or plugin that overrides the default store") | A test cache-store plugin selected by URL scheme serves L1 and L2 and passes the contract suite (§16.1); invalid frames produce misses; plugin code itself must be trusted (§9.3) |

## 5. Consumers and data classes

### 5.1 Consumers

| Consumer | Runs in | Stores | Namespace owner |
|---|---|---|---|
| Engine selection | Autotune sweeps (frontend runs, backend stores); heuristic policies and heuristic plugins (model predictions) | One selection record per graph, device, ranking metric and effective policy configuration: every candidate's engine config with its knobs, timing or score and provenance, the ranking, the chosen config, origin (§7.4) | Backend |
| Heuristic policy data | Heuristic plugins | Data private to a policy that is not one graph's selection | Heuristic plugin |
| Kernel benchmarking inside an engine | Engine plugins (ingestor) | One record per graph, device and engine: kernel timings, selected kernel per slot and the program record (§7.4) | Engine plugin |
| Kernel tuning | Engine plugins | Tuned parameters per kernel and problem | Engine plugin |
| Kernel compilation | Engine plugins (`hip_mlops`, RFC 0023 engines) | Code objects | Engine plugin |
| cuDNN `KernelCache` | Application, frontend, backend | Code objects for dynamic-shape graphs | Application (§11.1) |
| Serialized plans | Application | Plan bytes ([RFC 0009](./0009_CompiledPlanSerialization.md)) | Application; not stored by the unified cache |

### 5.2 Data classes

| Class | Examples | Size | Write pattern | Persisted |
|---|---|---|---|---|
| Small records | Selection records, kernel benchmark records, tuning parameters | Bytes to a few KB; at most 1 MiB (§8.7) | Replaceable: the merge rule for `selection` (§7.4), last writer wins for every other namespace | Yes |
| Immutable blobs | Code objects | About 6 KB per `hip_mlops` kernel (Appendix A); FlyDSL medians 6.1 to 67 KB, largest 118 KB; at most 16 MiB (§8.7) | Write once; the same key always has equivalent bytes | Yes |
| Process handles | Loaded modules, catalogs, device properties | – | – | No. They stay in each consumer's in-memory map, keyed by device. |

## 6. Architecture

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart LR
    subgraph FE["Frontend"]
        AT["autotune sweep"]
        KC["KernelCache<br/>(cuDNN API)"]
    end
    subgraph PL["Engine + heuristic plugins"]
        P1["ingestor winners"]
        P2["JIT code objects"]
        P3["kernel tuning"]
    end
    subgraph BE["Backend (owns the cache)"]
        API["public cache API<br/>env + attribute controls"]
        CB["plugin cache<br/>callbacks"]
        HEUR["heuristic policies"]
        CORE["cache core<br/>namespaces, tiers,<br/>size limits"]
        STORE["file store<br/>L1 node-local<br/>L2 shared"]
    end
    KEYS["key builders (data_sdk / plugin_sdk)<br/>GraphContentKey, shape-free key,<br/>DeviceKey, target ID, revisions"]
    AT --> API
    KC --> API
    PL --> CB
    API --> CORE
    CB --> CORE
    HEUR --> CORE
    CORE --> STORE
    PL --> KEYS
    BE --> KEYS
```

Not yet on `develop`. §13 lists what is open in PR [#17820](https://github.com/ROCm/rocm-libraries/pull/17820) and on the follow-on branches.

- **Backend.** Owns the unified cache: configuration, entry framing, tiers and the built-in stores. It is the only component that the frontend, the heuristic policies and every plugin all reach.
- **Frontend.** Never touches cache files. It forwards autotune results and the cuDNN `KernelCache` object to the backend, as autotune already does today.
- **Plugins.** Receive a cache callback set from the backend, the same way they receive the logging callback (`hipdnnPluginSetLoggingCallback`, `plugin_sdk/.../PluginApi.h:146`). A plugin that does not export the setter does not use the cache. A backend that does not provide callbacks leaves plugin caching off; neither case is an error.
- **Stores.** Every tier below the in-process memo is a store behind one interface (§8.3). The file store and any later store, such as a networked one, implement it; the core places each store only in the tiers its capabilities allow (§8.5, §9.2).
- **data_sdk / plugin_sdk.** Shared code only: key builders and entry framing. No global state. The store interface stays inside the backend (§8.3). `CacheRoot.hpp` stays as the root resolver for file-based stores; `LineStore.hpp` is retired with its consumers (§13).

## 7. Keys

Not yet on `develop`. §7.1 to §7.3 are implemented across PR [#17820](https://github.com/ROCm/rocm-libraries/pull/17820) and the follow-on branches in §13; §7.4 is §13 step 4.

### 7.1 Key builders

The core never interprets keys. Consumers combine shared builders:

| Builder | Exists | Contents |
|---|---|---|
| `GraphContentKey` | Yes (`flatbuffers_sdk`) | Hash of graph content; `(cache_ignore)` fields skipped; tensor UIDs folded to position. To add: canonical key bytes, below |
| Shape-free graph key | No | Canonical graph bytes without dims and strides, for engines that declare shape-generic code (§7.3). cuDNN's `graph.key()` does the same when dynamic shapes are on (ALMIOPEN-2523). |
| `DeviceKey` | Yes (`plugin_sdk/ingestor/DeviceKey.hpp`) | GPU SKU and configuration; no ordinal. To add: compute partition mode (PyTorch's ROCm key includes `xcc_count`, Appendix D). Moves to data_sdk so the backend can use it. |
| Target ID | No | Full `gcnArchName` including feature flags |
| Compiler fingerprint | PR #17820 | Identity of the loaded comgr, hipRTC and hipRTC-builtins libraries (plus any dynamically linked `libLLVM` or `libclang-cpp` on distro builds) and of the device-library bitcode, plus the environment variables that change generated code without changing a file: `AMD_COMGR_DRIVER_OPTIONS_APPEND`, `AMD_COMGR_USE_EMBEDDED_LIBCXX`, `AMD_COMGR_SAVE_LLVM_TEMPS`, `GPU_ENABLE_WGP_MODE`, `HIPRTC_COMPILE_OPTIONS_APPEND`, `HIPRTC_LINK_OPTIONS_APPEND`, `LLVM_PATH`, `CLANG_NO_DEFAULT_CONFIG`, `CLANG_CONFIG_PATH`. A library is identified by its ELF GNU build ID on Linux or PE CodeView PDB GUID and age on Windows when present, which avoids hashing comgr's ~197 MB (about 0.6-0.8 s); a library without one (such as hipRTC and hipRTC-builtins in TheRock wheels) is hashed with SHA-256. Libraries are recorded under fixed logical names, not their versioned file names, so a versioned and a bare install of the same bytes agree. For cacheable requests, bitcode is read from `<lib>/llvm/amdgcn/bitcode` (`<prefix>/lib/llvm/amdgcn/bitcode` on Windows wheels), else `<lib>/../amdgcn/bitcode`. An unreadable bitcode directory prevents persistence; finding none is not an error because comgr embeds its own device libraries. Explicit search path overrides bypass reuse (below). On node-local disk each file's hash is memoized in L1 by file identity (device, inode, size, mtime), in a local-only namespace (§8.5). The fingerprint is binary identity, not semantic identity: hipRTC is keyed on its build ID or bytes, not its major.minor version, because hipRTC sets compile defaults and a patch release can change output. The cost is a miss after a build that changes these libraries without changing code generation; between two nightlies four days apart, all three libraries and the bitcode changed while a test kernel's `.text` and `.note` did not. |
| Engine revisions | PR #17820 | Two per engine, queried lazily at most once per admitted engine on first cache-key need through the optional export `hipdnnEnginePluginGetEngineRevisions` (§11.3), preserving UED-only lazy engine loading (RFC 0028, [#18098](https://github.com/ROCm/rocm-libraries/pull/18098)). The selector revision covers what the engine would pick for a graph: descriptors, knobs, kernel catalog, matchers, dispatch, `FEATURE_SEMANTICS_REVISION` (RFC 0019 §6.9), and the ranking models it carries (the layer-2 models of RFC 0019, distinguishing loaded model artifacts from `awaitingArtifact` fallbacks so deploying a missing artifact changes the revision). The codegen revision covers the code it runs for that pick. An engine that hands its work to another library (the MIOpen and hipBLASLt providers) folds that library's identity, such as its build ID and version, into both. hip-kernel-provider reports the revisions it already computes for descriptor engines (`engineSelectorRevision`, `engineCodegenRevision`), which hash content, not source files, so comment and formatting edits do not change them; ASM SDPA reports its selector revision and a digest of its shipped code objects. An engine that reports none, including engines whose code the host or the plugin build compiles (HIP MLOps, HIP Flash2), falls back to the plugin library's build ID (ELF GNU build ID on Linux, PE CodeView GUID and age on Windows), else its SHA-256, computed lazily once per plugin after verifying that the library's on-disk `FileStamp` (device, inode, size, mtime) still matches its load-time stamp (failing closed to L0 if replaced or unreadable); that fallback changes on every build of the plugin. |
| Candidate provenance | No | For a selection record: per candidate engine, its selector revision, codegen revision and model entries (§7.4). Validity and staleness are judged over the graph's applicable engines, not every loaded engine, so a change to an unrelated operation's engine does not touch the record. |
| Model entry | Partly (ingestor, UHD) | One heuristic model that a result depends on and that is not already inside a selector revision: its role, metric, UHD ID, model hash and feature-semantics revision (RFC 0019 §6.9). Today that is the layer-1 model (`predict_engine`) for the metric in use; a later JIT-time model is another role, with no schema change. A missing model is recorded as an entry with no hash. |

**Canonical key bytes.** A key is the bytes the core frames and compares (§8.2), not a hash of them. `GraphContentKey` gains a byte form: the same walk that feeds its FNV-1a `Hasher` writes each folded value, length-prefixed, into a buffer instead. The byte form has the same `(cache_ignore)` and UID rules as the hash, contains no tensor names, raw UIDs or per-finalize UUIDs, and two logically equal graphs from different processes give the same bytes. Consumers put these bytes in their keys, never the 64-bit hash and never the retained flatbuffer. Plugin keys arrive as raw bytes through §11.3; the plugin SDK provides the same builders, and the core checks only that a plugin key starts with the namespace's key-schema tag.

The core frames every value with its full key material and compares it on read (§8.2). A hash collision or foreign data is then a miss, never a wrong hit. NVIDIA's frontend compiled-plan cache and comgr's cache both do this.

Rules for every key, taken from failures in other projects (Appendix D):

- Each field is framed with its length, and the key starts with a versioned tag for the namespace's key schema, so two different field lists cannot produce the same bytes.
- Each namespace keeps one registry of the options and environment variables that can change a result. A test fails if a consumer reads an option that the registry does not classify as part of the key, irrelevant or a reason to bypass caching.
- The cache's own path and process-local values (pointers, pids, ordinals) never enter a key.
- Attributes that vary between nodes of the same SKU, such as interconnect topology, never enter a key. Ranks that compute different keys for the same work miss each other's entries; in JAX this hung a job.
- If an identity cannot be computed (no build ID and the file cannot be read), the namespaces that depend on it run memory-only (L0) instead of persisting entries that could be wrong after an upgrade. MIGraphX does the same.
- No global build stamp enters any key. Each namespace's key carries the code identities that can change its result (§7.3), so entries survive rebuilds that do not change those identities. The one addition is for code: the backend adds the owning plugin's version and library build ID to every `plugins/<name>/code` key (§7.3), because a plugin can compile in a value that its key does not name. Every rebuild of a plugin therefore recompiles its code objects once, and the old ones age out of L1 under the shared cap; nothing is wiped at start-up, so processes of two versions on one node keep their entries. Shipped entries (R15) carry the build ID of the plugin they ship with. Changing a record's format bumps the namespace's schema version.

**Compiler identity versus settings.** The loaded toolchain's immutable binary IDs can be memoized. Its effective settings cannot: sample the code-generation environment for each code lookup and write, including L0 fallback and the provider's binary and loaded-module lookups. For example, changing `HIPRTC_COMPILE_OPTIONS_APPEND` to `-ffast-math` between requests must not hit the old module or publish new code under the old key. Applications must not mutate the environment concurrently with a request, including compilation and insertion.

**Bypass, not memory-only.** Reuse can suppress requested side effects or return stale bytes even within one process. Check explicit options and `HIPRTC_COMPILE_OPTIONS_APPEND`, `HIPRTC_LINK_OPTIONS_APPEND` and `AMD_COMGR_DRIVER_OPTIONS_APPEND` against a conservative set of understood options. Bypass all hipDNN code-cache reads and writes, including L0 and binary/module reuse, for:

- Debug, relocatable or temp-producing options such as `-g` (not `-g0`), `--gpu-debug`, `-fdebug-info-for-profiling`, `--gpu-rdc`/`-fgpu-rdc` and `-save-temps*`, or nonempty `AMD_COMGR_SAVE_LLVM_TEMPS`.
- Untracked external inputs such as `-include`, `--config`, `@response` files and include search paths, unknown or forwarded options, or nonempty `CLANG_CONFIG_PATH`, `LLVM_PATH` or `HIP_DEVICE_LIB_PATH`. A stable pathname does not identify its contents.

The bypass takes precedence over unknown-identity L0 fallback and does not disable unrelated record caches. It does not control comgr's own cache (§10.1).

### 7.2 Device identity

| Data | Device part of the key |
|---|---|
| Code objects | Target ID and compiler fingerprint. Never the ordinal. |
| Rankings, winners, tuning | `DeviceKey` (SKU and configuration). Never the ordinal. |
| In-memory handles | The ordinal, because a loaded module belongs to one device (ALMIOPEN-2550) |

The autotune store moves from `DeviceProperties` (which includes `device_id`) to `DeviceKey`. Code objects match the target ID exactly. A code object built for a less specific target (xnack or sramecc unspecified, `gfx11-generic`) is not looked up for a full target ID. JIT code is always compiled for the full ID, so it needs no fallback, and shipped code objects are built and published once per full target ID they serve (§8.6).

### 7.3 Per-consumer keys and invalidation

| Namespace | Key | Invalidated by |
|---|---|---|
| `selection` | Canonical graph bytes, `DeviceKey`, ranking metric, effective policy order (heuristic mode or explicit `HIPDNN_HEUR_POLICY_ORDER` / attribute policy order), and any engine shortlist (`HIPDNN_HEUR_FALLBACK_ENGINE_ORDER`) | Record rules in §7.4, judged per candidate over the graph's applicable engines |
| `heuristics/<policy>` | Defined by the policy, with the model hash | Model hash or policy schema version |
| `plugins/<name>/winners` | Canonical graph bytes, `DeviceKey`, engine ID, the engine's selector and codegen revisions, model hash | Any key component changing; records for old revisions are never read again and age out of L1 (§8.7). The existing coverage check rejects a record that misses kernels. |
| `plugins/<name>/tuning` | Defined by the plugin, with the engine's revisions | Any key component changing, or plugin schema version |
| `plugins/<name>/code` | Defined by the plugin: target ID, exact ordered compile options (sort only independent generated defines before compilation), SHA-256 of the full source and every header, symbol. The backend adds the compiler fingerprint and the plugin's version and library build ID (§7.1). `hip_mlops` keys on the target ID, the exact option list, the program name and the SHA-256 of the source and of every embedded header. | Any key component changing |
| `kernel-cache` (§11.1) | Canonical graph bytes (with dims and strides), engine config, the engine's codegen revision, target ID, compiler fingerprint. The shape-free graph key replaces the graph bytes only for an engine config whose engine declares its code shape- and layout-generic (§11.3). | Any key component changing |
| `identity/files` | Local path, device, inode, size and mtime of a file the compiler fingerprint reads | Any key component changing. Local-only (§8.5): it describes this node, so it never reaches a shared tier. |

Every engine today compiles shapes and layouts into its code (§3.3; `KernelCompileOptions.hpp`), so no engine declares shape-generic code and every `kernel-cache` key holds the exact shape. An NCHW and an NHWC graph with the same topology never share an entry.

### 7.4 Selection records and staleness

Engine selection keeps one record per graph, device, ranking metric and effective policy configuration, whichever way it was produced. The metric (`HIPDNN_HEUR_RANKING_METRIC`, `tflops` or `time`), the effective policy order (`ModeA`, `ModeB`, fallback, or an explicit `HIPDNN_HEUR_POLICY_ORDER` / attribute list) and any `HIPDNN_HEUR_FALLBACK_ENGINE_ORDER` shortlist are in the key because they change the ranking or candidate domain; records for different configurations never mix. User rules in `HIPDNN_HEUR_CONFIG_PATH` run inside `SelectionHeuristic::Config` after an `autotune` hit check and ahead of `model:` records, keeping `develop`'s precedence (`autotune` > config rules > `model:` > static order). MIOpen kept the timings and the chosen solution in separate caches, and they could disagree; here they are one record, at the cost of a larger value.

| Field | Contents |
|---|---|
| Origin | `autotune`, or `model:<policy>` for a heuristic prediction |
| Candidates | Every applicable engine, in rank order: engine config with its knobs (for autotune with knob variants, the fastest valid config swept for that engine, breaking ties by smallest canonical config bytes), measured time (autotune) or score (model), whether plan build/benchmark succeeded, and its provenance: selector revision, codegen revision and model entries (§7.1). Also list unswept engines and engines with no score, such as a missing model or an intrinsic plan build failure. A transient failure does not count as a completed observation. |
| Chosen | First ranked buildable candidate, or none (a lookup miss) |
| Swept set | For autotune, the applicable engine IDs the sweep covered, including engines tried whose plan build or benchmark failed intrinsically (marked unbuildable in `Candidates` so they are not returned as buildable plans, while counting as covered so the record does not miss forever) |
| Observed at | Per swept engine: UTC Unix nanoseconds when its measurement or intrinsic failure was observed. An unswept engine has no observation, config or timestamp. A model prediction has one timestamp for the whole prediction. Neither copying nor merging resets a timestamp. |

**What a hit returns.** A hit returns buildable candidates in rank order, and the frontend applies its filters to them exactly as it does to a fresh heuristic result: engine deselection, numerical and behaviour notes such as `NONDETERMINISTIC`, and workspace limits. (Explicit caller knob settings use `create_execution_plan_ext` or `add_engine_*`, which bypass `EngineHeuristicDescriptor` and `selection` altogether.) It never serves `Chosen` alone. A constrained caller therefore never gets an engine its filters reject, and the filters need no key component. If plan build fails for a candidate, the caller moves to the next one, as today.

**Valid and stale records.** "Live" means the engines and models loaded in the process. For the merge and publish maintenance calls (§11.2) run outside a workload, it means the engines and models of the hipDNN installation that runs them; the calls load its plugins the same way the backend does. "Applicable" means the engines that report support for the graph. The rules depend on the origin, as RFC 0019 §8.1 does for heuristic models:

| Change since the record was written | `model:` record | `autotune` record |
|---|---|---|
| Chosen candidate's selector revision | Miss | Miss |
| Chosen candidate's codegen revision | Ignored (RFC 0019 §8.1: models stay valid across codegen changes) | Miss: the timings measured other code |
| Another candidate's selector revision or model entries, including one that appeared or disappeared | Miss: another candidate's new score could change the order | Stale |
| Another candidate's codegen revision | Ignored | Stale |
| An applicable live engine that the record does not list, or that the sweep did not cover | Miss | Miss, as `develop` rejects an unsampled candidate (`REJECT_UNSAMPLED`, `ConfigBuiltIn.cpp:589-624`) |
| An engine that is not applicable to the graph changed | No effect | No effect |

- A **miss** is a miss at its tier, and the lookup continues to the next tier. A changed engine may no longer support a configuration, so such a record is never used as a hint. A `model:` record is never stale: re-running a model costs about 2 ms, far less than running a worse engine.
- A **stale** record is used: unchanged measured candidates keep their measured rank and knobs, while any swept candidate whose revisions changed has its stored config and timing discarded and is appended after the unchanged measured candidates with a fresh default or heuristic `EngineConfig`. No out-of-date knobs are served, and a constrained caller whose filters reject `Chosen` still receives every live fallback candidate instead of failing plan creation. Each stale use is counted per namespace, reported by the info call (§11.2) and logged once per process (§12). `HIPDNN_CACHE_STALE_SELECTION=reject` (§11.2) makes stale records misses.

With these rules, `develop`'s behaviour is kept for an added engine: an uncovered applicable engine is a miss for both origins. What a stale record keeps is an autotune choice whose own engine did not change while another swept engine did; that is cheaper than a sweep, and a new sweep replaces it.

**Writing records.** The backend stamps the origin and every candidate's provenance itself, for its built-in policies and for autotune. An autotune sweep (`Graph::autotuneExhaustiveSweep()`) never reads the cache: it always measures and then writes its record through the merge rule. Ordinary caller-constrained sweeps (workspace ceilings, note filters, `deselect_engines`, or an `engineIdFilter` without the distributed partial-sweep option) still decline the cache write with `NOT_ATTEMPTED_PARTIAL_SWEEP`, so a constrained sweep never writes an incomplete record. Today `autotuneExhaustiveSweep()` writes through `hipdnnBackendWriteEngineRankingResults_ext`, which takes only engine IDs in rank order; §13 step 4 extends that call with an origin, coverage and per-candidate configs, results and observation timestamps (and adds `model_hash` and `feature_semantics_revision` to `engine_prediction.fbs`), so built-in policies and heuristic plugins merge under the same rules.

Caching model results is worthwhile because a lookup is cheaper than the model: an L1 hit cost 0.29 ms per kernel in the demo, against about 2 ms for a LightGBM prediction. A policy whose prediction is cheaper than an L0 lookup sets the namespace's minimum cost (§12) and is not persisted.

**Merge rule.** For one key, fix the applicable engine IDs, revisions and model entries at the start of the reduction, including the destination, all shards and any resolver retries. Distributed reducers must use the same snapshot. A revision change starts a new reduction, not a change of comparator midway. If the snapshot cannot be obtained, skip the merge. The lookup rules above still use the reader's own live installation.

Normalize each input independently against that snapshot. The following classes are ordered highest first; the higher class wins across classes:

1. **Autotune with at least one fresh observation.** Keep only swept engines with matching selector and codegen revisions, including intrinsic failures. For each applicable engine take the later observation, carrying its timestamp, status, config, timing and provenance together. A missing observation loses to any observation. At equal timestamps prefer success over failure, then lower measured time for two successes, then lexicographically smaller canonical observation bytes, including knobs and provenance. Two failures go straight to the byte comparison. Never compare record write times.
2. **Fresh model.** A prediction must cover the applicable engines with matching selector revisions and model entries. Keep one complete prediction, never mix scores from different predictions. Later prediction wins; at equal timestamps take the smaller canonical record bytes.
3. **No usable evidence.** All-unswept autotune records, records with no fresh swept engines and invalidated predictions contribute nothing. They normalize to absence, the identity for merge. An empty result does not install a selection. This is a merge rule, not a reason to delete a stale entry on read.

For class 1, rebuild `Swept set` from the retained observations. Fill every remaining applicable ID with the same unswept placeholder from the snapshot, not a candidate copied from either input. Rank successes by increasing measured time, then ascending engine ID; append intrinsic failures and then unswept engines, each in ID order. Recompute `Chosen`. For models, preserve policy score order, break equal scores by ascending engine ID and list unscored engines last by ascending ID. Canonical bytes use the schema's fixed field order, length framing and sorted map keys; compare as unsigned bytes, not hashes or native structs. Reject malformed observations (including non-finite times or scores) before comparison.

For a fixed snapshot the merge is **associative, commutative and idempotent** on normalized records: a maximum by class, then a per-engine maximum in a total order or a whole-model maximum. Ranking and coverage are derived, not inputs to the next comparison. Clock skew can select an older real-world observation, so distributed jobs should synchronize clocks. Use the recorded timestamps exactly, with no local-time clamping, expiry or pairwise skew tolerance. Time orders competing evidence; it never makes a revision fresh.

**Example.** Three shards for the same key and revisions (UTC on one day; `—` means unswept):

| Sweep | A | B |
|---|---|---|
| S1 | 5 ms at 10:00 | — |
| S2 | — | 3 ms at 10:10 |
| S3 | 2 ms at 10:05 | — |

Merging S1 and S2 leaves A at 10:00, not 10:10. S3 therefore replaces A. Merging S1 and S3 first gives the same result: A (2 ms) ahead of B (3 ms). Even if S3 also said 10:00, A's lower time would win. A fourth shard listing both engines but sweeping neither cannot erase either result or add coverage.

The core applies the rule through the store's `merge` operation (§8.3), which reads the existing entry, applies the rule and writes the result as one step. The file store does this on node-local L1 under a shard lock with a bounded wait (C5), so a narrower sweep cannot replace a wider one there; today's store gets the same guarantee from its shard lock (`AutotuneRankingStore.hpp:189-237`). In a review experiment, a separate `get` and `put` broke the narrower-sweep rule in 41 of 150 trials and one locked step in none. A networked store does it in one transaction. A shared file root (L1 or L2) has no `atomic_merge`, so the core reads and then writes. Runtime writers of different jobs, and a publish from a job that has just ended, can race there; the cost is a narrower or older record until the next merge (§8.6), never an invalid one, because the read rules still apply.

**Distributed tuning.** A tuning job that gives each node different graphs writes disjoint keys, so it needs nothing beyond the rules above; every node and every later job reads the others' records. A job that splits the candidates of one graph across nodes opts into partial-sweep writes in `AutotuneConfig` and writes partial `autotune` records under one key. With serialized merges or `atomic_merge`, disjoint or overlapping shards keep one fresh observation per swept engine. A model cannot displace even one such observation. On shared files, stage shards separately and use a single merger (§8.6); deterministic resolution cannot restore a lost concurrent write. The key already holds the `DeviceKey`, so only times measured on the same SKU and configuration combine. A record whose `Swept set` does not yet cover every applicable engine is a miss under the lookup table above, so a partial result is never served as a final one.

Kernel benchmarking inside an engine follows the same shape. One `plugins/<name>/winners` record per graph, device, engine, engine revision and model holds the kernel timings, the selected kernel for every slot and the program record, so slot records and the program record cannot disagree. Each key holds one value; no store needs a list-by-key operation.

## 8. Storage layer

PR #17820 covers L1. L2 and PostgreSQL are follow-on prototypes (§13).

This section separates what the core does from what a store does, and states the contract every store must meet. hipDNN's default store is per-entry files (§8.8), for L1 and for L2. A PostgreSQL store is implemented behind the same interface (§8.3), and further stores come from cache-store plugins (§8.3, R17).

### 8.1 Layers

| Layer | Owns | Changes if the storage technology changes |
|---|---|---|
| Consumers and plugins | Namespaces, keys, values, entry flags | No |
| Cache core | Entry framing and verification (§8.2), tiers and promotion (§8.5), publish (§8.6), size accounting and eviction policy (§8.7), shared-storage policy (§9.2), logging and counters (§12) | No |
| Store interface (§8.3) and contract (§8.4) | Operations, capability flags, required behaviour | No |
| Store implementations | How bytes are kept: files, a database, a remote service | Yes; only this layer |

L1 and each L2 source are instances of the store interface. A store never sees full keys and never interprets values.

### 8.2 Entry framing

The core wraps every value before it reaches a store: format version, namespace, schema version, flags (pinned or rotating; immutable or replaceable; negative), key length, key bytes, value length, value bytes, checksum. The store keeps the framed bytes under a digest of the namespace, `schemaVersion` and key, so entries of different `schemaVersion` values coexist at distinct store addresses.

On read, the core checks format version, lengths, checksum, flags, namespace, schema version and full key. Any mismatch is a miss. Corrupt or misaddressed entries (truncated bytes, bad magic, bad checksum, or a same-address `NAMESPACE_MISMATCH`, `SCHEMA_MISMATCH` or `KEY_MISMATCH`) are counted as bad entries and, if the store is writable, removed so the next write replaces them; every store therefore gets the same protection against hash collisions, foreign data and corruption. An intact entry whose checksum passes but whose frame carries an unknown format version (`UNSUPPORTED_FORMAT`) or unknown flag bits (`UNSUPPORTED_FLAGS`) is a miss that is left in place, and `publish` and `merge` keep it rather than overwriting it: a newer build that bumps the frame format or adds a flag, such as a compressed value, can then share a writable or published store with an older build without either deleting the other's entries. Writers never set an unknown flag.

**Compression.** Values are stored uncompressed in v1. Compression is a later frame flag that the core applies on write and removes on read, so consumers always see uncompressed bytes; it follows §13 step 3. It adds a link dependency on zstd (shipped in TheRock's `rocm_sysdeps`) to the backend, and the gain depends on the namespace: zstd shrank raw code objects 3-6×, but Tensile's `.co` files about 1×, because they are already compressed bundles. A networked store can compress on its own; PostgreSQL held 54 MB of `hip_mlops` code objects in 29 MB of table and index (§16.5).

The digest and the checksum are both SHA-256, the digest kept at the full 256 bits so no later store has to widen it. One implementation moves into data_sdk without a build gate (today plugin_sdk's compiles only with `HIPDNN_ENABLE_KERNEL_INGESTOR`). It is scalar C++: 17-18 µs on a 6,000-byte code object, against about 0.3 ms of file I/O per hit, and 48 ms for a 16 MiB entry at the §8.7 limit, paid only for the largest entries. The CPU's SHA extensions (7.6 ms for 16 MiB) are a later optimization if large entries become common; the costliest hash at start-up, comgr's 197 MB, is avoided by its build ID (§7.1). Key components that stand in for content (compiler fingerprint, source hash, engine revisions) use the same hash.

A negative entry records a stable result, such as "this configuration is unsupported on this target and toolchain", so later processes skip the work. It is never written for a transient failure such as out of memory or a timeout. llama.cpp's OpenCL cache keeps rejected programs this way (Appendix D).

If a consumer needs a file path, for example to load a code object, it writes the verified bytes to a private location. It never uses a file from a store directly. PyTorch ran another graph's code because it loaded unverified side files from its cache directory (Appendix D).

### 8.3 Store interface

| Operation | Behaviour |
|---|---|
| `get(address)` | Framed bytes, a miss, or an error |
| `put(address, bytes, mode)` | Stores the bytes; returns success or an error. Mode `replace` overwrites; mode `if_absent` keeps an existing entry and reports that it did. The address holds the namespace, the digest and whether the entry is pinned. |
| `merge(address, resolve)` | Reads the existing entry, passes it to the core's `resolve` callback, and stores what `resolve` returns, as one step. Only for stores with `atomic_merge`; for other stores the core calls `get` and then `put`. |
| `remove(address)` | Removes the entry if present |
| `touch(address)` | Records a use, for least-recently-used eviction (§8.7). Best effort; a failure is not reported. |
| `enumerate(namespace)` | Lists digests, for publish, size accounting and pruning. Only for stores with `enumerable`. |
| `usage()` | Bytes and entry count, split into pinned and rotating |
| `prune(target)` | Removes entries, least recently used first, until usage is under the target; pinned entries go only beyond their own budget. Not offered by read-only stores. |
| `clear()` | Removes every entry, for the clear call (§11.2) |
| `capabilities()`, `describe()`, `failureDetail()` | The flags below, a description for logs (such as a root path or a redacted URL), and the operation and system/backend error detail behind the calling thread's most recent failed store call (§12) |

| Capability | Meaning |
|---|---|
| `writable` | `put`, `remove`, `usage` and `prune` are required (C7); `merge` additionally requires `atomic_merge` |
| `persistent` | Entries outlive the process |
| `shared_read_safe` | Safe to read while processes on other nodes write the same medium |
| `shared_write_safe` | Safe for processes on different nodes to write concurrently |
| `enumerable` | `enumerate` is supported. Required of L1, of every pre-warm or publish source, and of any store that `prune` runs on. |
| `atomic_merge` | `merge` is one step with respect to other writers of the store. The file store provides it on a node-local root with a per-shard lock held only inside the call; a networked store provides it with a transaction. |

The interface is internal C++ in the backend. Every operation reports failure through its status and never throws (C4). `file://` is built into hipDNN; every other store comes from a cache-store plugin, below, without rebuilding hipDNN (R17), so the backend gains no client-library dependency and neither the public C API nor the engine plugin ABI changes.

**PostgreSQL store.** The interface does not assume files, so a database server or key-value service fits it. A server such as PostgreSQL keeps its locks in its own memory and releases them when a client disconnects, so many nodes can write one store without the filesystem locks that failed for MIOpen on NFS and Lustre (Appendix B). The PostgreSQL store is built as the cache-store plugin `libhipdnn_cache_postgres` with `HIPDNN_CACHE_ENABLE_POSTGRES` (off by default; links `libpq` into the plugin alone, never the backend). It meets C2 with `INSERT … ON CONFLICT DO NOTHING` and a merge under a per-entry advisory transaction lock, C5 and C9 with non-blocking libpq calls under a deadline and the server's `statement_timeout`, and C7 with a prune by last use under a cross-node prune lock. A timed-out call drops its connection rather than cancelling the statement, because `PQcancel` blocks on a frozen server. It reports `shared_write_safe` and `atomic_merge`, so every process of a job can write it during the run (§8.6). It is selected by URL: as an L2 source in `HIPDNN_CACHE_L2` (read-only, a plain `SELECT` with no last-use refresh), or as L1 itself with `HIPDNN_CACHE_STORE_URL`, which replaces the node-local file store (local-only namespaces then stay in memory, §8.5). The password is redacted wherever a URL is logged or returned (§12). It is Linux-only for now: it waits on the libpq socket with `poll()`, and configuring it on Windows fails at configure time. §16.5 has the multi-node results.

**Cache-store plugins (R17).** A site or user supplies a store as a shared library, so a Redis, S3, artifact-store or framework-provided store needs no hipDNN rebuild, and libpq leaves the backend.

- **Discovery.** A cache-store plugin kind (`HIPDNN_PLUGIN_TYPE_CACHE`) next to engine and heuristic plugins, loaded from `hipdnn_plugins/cache/`, from `;`-separated directory or shared-library file entries in `HIPDNN_CACHE_PLUGIN_DIR`, or from paths configured through `hipdnnSetCachePluginPaths_ext` (§11.2). `HIPDNN_CACHE_PLUGIN_DIR` is read with `getSecureEnv`, so it is ignored under secure execution, like the other plugin paths. A plugin stays loaded for the life of the process.
- **C ABI (`CachePluginApi.h` 1.0.0).** `hipdnnCachePluginGetSchemes` names the lowercase URL scheme or `;`-separated scheme aliases it serves (such as `postgresql;postgres` or `redis`), matched case-insensitively; a duplicate scheme is logged and skipped. `hipdnnCachePluginOpen(const hipdnnCachePluginOpenOptions_t* options, hipdnnCacheStoreTable_t* table)` takes versioned open options (`struct_size` validated against `HIPDNN_CACHE_PLUGIN_OPEN_OPTIONS_V1_SIZE`, `url`, `flags` with `HIPDNN_CACHE_PLUGIN_OPEN_FLAG_WRITABLE` and `HIPDNN_CACHE_PLUGIN_OPEN_V1_KNOWN_FLAGS`, and zero `reserved`) and a caller-sized table (`table->struct_size = sizeof(*table)` on entry), refuses if smaller than its v1 table, fills within that bound, and writes `table->struct_size` to what it populated: `struct_size` first, then `version`, `user_data`, a capabilities bitmask, `get` with `release`, `put`, `remove`, `destroy`, `merge`, `touch`, `enumerate`, `usage`, `prune`, `clear` and `describe`. Every struct crossing the callback boundary starts with `size_t struct_size` paired with a `*_V1_SIZE` minimum (`hipdnnCacheStoreAddress_t`, `hipdnnCacheStoreValue_t`, `hipdnnCacheStoreUsage_t`, `hipdnnCacheStorePruneTarget_t`, `hipdnnCacheStorePruneResult_t`) so fields can be appended in minor revisions without breaking existing plugins. `prune(user_data, target, result, remaining)` takes four arguments, where `remaining` (`hipdnnCacheStoreUsage_t*`, nullable; when non-null, the caller initializes `remaining->struct_size = sizeof(*remaining)`) receives post-prune usage when `result->remaining_known` is non-zero, avoiding a separate `usage` scan.
- **Callback requirements.** All stores require `get` and `release`. The adapter grants write access only for a writable open with `writable` set and all four of `put`, `remove`, `usage` and `prune` present (C7). A plugin claiming write access without any one of the four callbacks is downgraded to read-only; it cannot serve as writable L1. `merge` and `enumerate` each require both the corresponding capability and callback. `destroy`, `touch`, `clear` and `describe` are optional.
- **Resolver lifetime.** A plugin may call `resolve` more than once inside a `merge`, for example on transaction retry. Return `1` to write the returned bytes, `0` to keep the entry or `-1` to abort without writing. The core's `resolve_context` owns **every** returned buffer and keeps it unchanged until the enclosing `merge` returns, even across later resolver calls. The plugin neither frees the bytes nor retains pointers after return.
- **Backend.** `file://` stays built in. Any other scheme in `HIPDNN_CACHE_STORE_URL`, `hipdnnBackendSetCacheConfig_ext`, `HIPDNN_CACHE_L2` or `cache-l2.conf` goes to the plugin that serves it, wrapped in an adapter to the internal interface and the C9 back-off. When a writable plugin store returns `READ_ONLY`, the adapter latches `writable` off for that instance (C6). Once process exit begins, the adapter short-circuits to misses without calling into the plugin, so static destructors inside the plugin library cannot race a leaked cache singleton. Where a plugin omits `describe`, the core formats the URL with userinfo passwords and secret query parameters (`password`, `passwd`, `token`, `access_token`, `api_key`, `secret`, `signature`, `x-amz-signature`) redacted after decoding parameter names. The core keeps framing, verification, tiering and eviction; malformed frames produce misses, not protection against malicious plugins (§9.3).
- **Limits.** A plugin is code in the process. hipDNN cannot hold it to C4 and C5: a plugin can hang, crash the process or report capabilities it does not have, so a plugin store is trusted like the ROCm installation (§9.3). It must pass the contract suite (§16.1) on every medium it claims.
- **Order.** `CachePluginApi.h` (`1.0.0`), cache-store plugin discovery, the adapter and L1 plugin routing (`HIPDNN_CACHE_STORE_URL`, `hipdnnBackendSetCacheConfig_ext`) ship in PR [#17820](https://github.com/ROCm/rocm-libraries/pull/17820) alongside §13 steps 1–3, so out-of-tree and networked L1 stores do not wait for step 8's L2/maintenance surface. The separate `libhipdnn_cache_postgres` prototype is its first plugin (§13).

### 8.4 Store contract

Every store implementation must meet these rules. The contract suite (§16.1) checks each one.

| ID | Rule |
|---|---|
| C1 | `get` returns the complete bytes of one earlier `put` for that key, or a miss. Never partial bytes. |
| C2 | Concurrent `put` of the same key from several processes, and from several nodes if the store is `shared_write_safe`, leaves one of the written values. No corruption and no error to any writer. A `put` with `if_absent` never replaces an existing entry, even under concurrency: the file store uses `link()`, a networked store `ON CONFLICT DO NOTHING`. With `atomic_merge`, concurrent `merge` calls on one key behave as if run one after another. |
| C3 | `get` creates nothing and works when the store's medium is read-only. |
| C4 | Failures come back as error codes. Nothing throws across the interface, and no failure ends the process (for example through `SIGBUS`). |
| C5 | No lock is held between calls. Any lock taken inside a call is bounded in time. A lock that another node can hold is allowed only when a server owns it and releases it if the holder disconnects; a filesystem lock never waits on another node. |
| C6 | Capability flags are accurate for the medium the store is on. A store that cannot tell whether its medium is shared reports the more restrictive flags. A writable store that gets `EROFS` or `EACCES` reports itself read-only from then on. |
| C7 | Every writable store must implement both `usage` and `prune`, even when its placement disables runtime pruning. Neither is required for read-only access. |
| C8 | The store's own format is versioned. On an incompatible format the store reports misses, not errors. |
| C9 | Network service stores must enforce deadlines: 100 ms by default for reads (`get`, `touch`) and 500 ms for writes (`put`, `remove`), configurable per store. This does not bound synchronous filesystem calls (§12). After repeated timeouts or connection errors, the core skips the store for a back-off period that doubles up to 5 minutes, and logs it once. A per-lookup timeout alone makes every lookup wait on an unhealthy server (sccache #2968). |

R7, R9 and R10 follow from the core using only stores that meet C1–C9, together with the shared-storage policy (§9.2).

### 8.5 Tiers

Each tier meets a need that the others cannot. Process memory is lost when the process exits. A node-local disk is not visible to other nodes, and cluster jobs often get a fresh one. A shared directory that many nodes write at the same time is where shared caches break (§9, §14).

| Tier | Why it exists | Why it has this shape |
|---|---|---|
| L0, process memory | A process that needs the same result again gets it from memory, with no file I/O. | It holds bytes only. Loaded modules stay in each consumer's own map, keyed by device (§5.2). It ends with the process. |
| L1, node-local disk | Results outlive the process, so the next process on the same machine skips the work. A `hip_mlops` compile costs about 180 ms without a cache (Appendix A), and an autotune sweep times every candidate engine. | It is writable because every process adds its results here. It is node-local because a local disk gives atomic rename and allows a local lock for pruning (§8.8), with none of the shared-storage failures in §9. |
| L2, shared | Results reach other nodes and later jobs, and pre-filled entries can ship with a release (R15). Without it, every cluster job starts cold; MIOpen users see each job repeat the slow start ([rocm-libraries#876](https://github.com/ROCm/rocm-libraries/issues/876)). | Processes only read it, unless the application names one runtime writer, because many nodes writing one shared directory is the failure that MIOpen and comgr hit (§14, Appendix B). Entries enter through an explicit publish step or that writer (§8.6). A store that reports `shared_write_safe`, such as a networked database, can take writes from every process. MIOpen's shipped system databases work the publish way: one offline step writes them, and every process only reads them. |

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart LR
    A["plan build needs<br/>a code object or selection"] --> L0["L0 in-process map<br/>hit: use it"]
    L0 --> L1["L1 node-local tier<br/>hit: use it"]
    L1 --> L2["L2 shared tier<br/>hit: copy into L1, use it"]
    L2 --> J["compile or benchmark<br/>write entry to L1, use it"]
    J -.-> P["publish, pre-warm<br/>or runtime writer"]
    P -.-> L2
```

A lookup moves one tier to the right on each miss. The dotted path is the publish or pre-warm step, or the named runtime writer (§8.6), not part of a lookup.

| Tier | Store | Required capabilities | Eviction |
|---|---|---|---|
| L0 | None: one process-wide LRU map in the core | – | Process lifetime, or L0 caps (§8.7) |
| L1 | One writable store, normally node-local | `writable`, `persistent`, `enumerable`; `atomic_merge` except on a shared root kept with `HIPDNN_CACHE_SHARED_L1` (§9.2), where a narrower sweep can again replace a wider one | The core asks the store to `prune` when usage passes the cap, except on an explicitly retained shared file root (§8.8); pinned entries kept within a reserved budget |
| L2 | One or more stores in the order given in §11.2: sources in `HIPDNN_CACHE_L2`, the user's relocated root (§9.2), site sources, entries shipped with ROCm | `persistent`, `shared_read_safe`; `enumerable` for a pre-warm source or a store that the prune call runs on | None at runtime; the prune call (§11.2) or the store's own eviction |

On an L2 hit the core copies the entry into L1: an immutable entry with `put` in `if_absent` mode, and a record through `merge`, so a copy from L2 never overwrites a better record that another process has written to L1 in the meantime. Sources are tried in order and the first hit that verifies and, for a record, is valid (§7.4) wins, for code objects and records alike; records from several sources are combined only by the merge and publish calls (§8.6), which apply the merge rule. L0 allows one compile per key at a time in the process. Across processes, each cold process compiles for itself; the cost is a repeat compile, and hipDNN takes no cross-process claim lock.

**Ranks that start together.** Because each cold process compiles for itself, many identical processes that start at the same moment, such as the ranks of a data-parallel job, gain little from a shared tier: they all miss before the first result is stored. With 32 processes on 8 nodes writing PostgreSQL, 3.8 % of lookups hit, and the store still ended with exactly one entry per key (§16.5). The tier pays off for every process that starts after the results are stored, and for work split across processes with different keys, such as distributed tuning (§7.4). A job that needs its first ranks warm runs a pre-warm or publish step first (§8.6). A cross-process single-flight lease per key is possible later on a store with `atomic_merge`; it is not in this design.

**Local-only namespaces.** A namespace whose entries describe one node is marked local-only and never reaches a shared tier. Its mode is capped at `local`, so it is never read from or written to L2, and publish, merge, export, import and pre-warm skip it, even in a maintenance-only process that never registered it, because the core knows the namespaces it owns. Decide from the resolved placement, not from the absence of a URL. Only a node-local file L1 may persist these entries. For plugin stores, unknown placement or a shared file L1 (including `HIPDNN_CACHE_SHARED_L1=1` on NFS or Lustre), force L0 only on both reads and writes. Two nodes can have identical file metadata but different bytes. `identity/files` (§7.3) is the first: its keys are local paths and inodes, and before it was marked, a runtime writer pushed it to PostgreSQL next to the code objects (78 rows for 6 code objects) and every cold process looked each entry up in L2.

### 8.6 Publish and pre-warm

Publishing copies entries from one store to another through the interface: `enumerate` and `get` on the source, `put` on the destination. Pre-warm is the same copy in the other direction, from an L2 source into a node's L1 before work starts. The export and import calls build and unpack packages, so pre-filled entries can ship for supported targets.

**Proposed defaults in step 8.** Users who do nothing get correct, isolated caches and reuse within a node: each user has their own L1, and all of that user's processes on a node share it. When the default root is on shared storage, it also becomes that user's L2 and default publish target (§9.2), so one publish with no arguments at the end of a job script makes the job's results visible to the user's later jobs on every node; the framework calls `hipdnnBackendCachePublish_ext`, or the script runs `hipdnn-cache publish` (§11.2). Reuse across users goes through a shared source that a site administrator or AMD's release publishes (§8.6 table). A networked store (§8.3) is the route to sharing with no publish step at all.

| L2 | Publisher | When |
|---|---|---|
| A user's or project's directory | The user's job, through the publish call | After the workload, before the job ends |
| A site directory or site store | A site administrator | On the site's schedule, from results that jobs staged |
| Entries shipped with ROCm (R15) | AMD's release pipeline, per architecture | At release |

An administrator can set L2 sources once for every user of an installation (§11.2), so users read the site's L2 without knowing it exists. MIOpen's shipped system databases work this way: one offline step writes them, and every process only reads them.

**How publishing is triggered.**

- **Publish (default).** A publish copies a node's L1 or a staging directory into an L2. For a job on several nodes, each node publishes into its own staging directory, and one merge with a fixed revision snapshot (§7.4) writes the L2, so no two nodes write the same entry. Both are maintenance calls in the backend API (§11.2); the Python module and the `hipdnn-cache` command line call them.
- **Runtime writer (opt-in).** A process becomes a runtime writer through `hipdnnBackendSetCacheL2Writer_ext` or `HIPDNN_CACHE_L2_WRITER` (§11.2), and then also writes every new entry to the writer target: the first writable source in `HIPDNN_CACHE_L2`, else the user's relocated root. It never writes site or shipped sources. If there is no target (a local root and no writable source in `HIPDNN_CACHE_L2`), the writer mode is refused with a warning. Records go through the merge rule (§7.4). Results survive a job that ends before a publish step runs. The modes are `off` (default), `this-process` and `all`. hipDNN never infers the writer from launcher variables: under `srun` with `torchrun`, every worker on the first node sees `SLURM_PROCID=0`; frameworks name the writer. `all` is refused, with a warning, unless the target reports `shared_write_safe` and `atomic_merge`; the file store does not on shared media, and a networked store can. With one writer per job, entries that only other ranks compute (pipeline or model-parallel ranks, other shapes) reach L2 only through publish.

**What a publish does.**

- It copies the namespaces the caller selects, for example code objects but not selection records.
- For an immutable entry it keeps an existing entry and skips the new one (`link()`, §8.8).
- For a replaceable record it applies the namespace's merge rule: §7.4 for `selection`, and last writer wins for every other namespace, the same rule as at `put` time (§11.3). Records for older engine revisions sit under different keys (§7.3), so they never block newer ones.
- It can publish only the entries a run used. PyTorch's mega-cache records used entries the same way (`torch.compiler.save_cache_artifacts`).
- It skips entries whose bytes already match the destination, so readers on other NFS clients do not get `ESTALE` from a needlessly replaced file.
- It makes destination directories and entries readable by the destination's group, so a team or site cache can be read by its users.
- It reports the entries it added, skipped and found in conflict. A conflict keeps the existing entry. Code objects compiled under two different install prefixes have identical code but different bytes, because of an embedded library path (§10.1), so publishing from two prefixes reports them as conflicts although either serves; the count is reliable only within one prefix until comgr stops embedding the path.
- An interrupted publish leaves only whole entries (C1), and running it again completes it. Visibility is per entry; a package import that must appear all at once imports into a fresh directory and then adds that directory as an L2 source.

A package carries a header with a format version and compatibility stamps (target IDs, toolchain fingerprint, hipDNN version range) and a checksum per entry. Import verifies every entry in a staging area before any entry reaches the destination, so a damaged package adds nothing, and importing the same package twice changes nothing.

### 8.7 Eviction and limits

Only L0 and L1 evict at runtime. The core decides when and what may go; for L1 the store carries out the removal.

| Limit | Default | Notes |
|---|---|---|
| L1 bytes | 10 GiB, on any filesystem | One cap for all of L1. A RAM-backed root (tmpfs, ramfs) counts against the job's memory cgroup, and on MI300A that memory is the GPU's HBM; a site that is short of memory lowers the cap. |
| L1 entries | 1,000,000 | Set so the byte cap binds first at today's entry sizes. On GPFS and Lustre the inode limit can be reached before the byte limit (PyTorch #196993); the file store uses about two inodes per entry. |
| Pinned budget | min(25 % of the byte cap, 128 MiB); 25 % of the entry cap | Pinned: selection, kernel benchmark and tuning records, which cost a sweep to remake. Rotating: code objects, heuristic outputs and everything else. The 128 MiB ceiling keeps a large L1 from reserving gigabytes for small records. A configured reserve replaces the default share and never exceeds its cap. |
| L0 bytes and entries | 1 GiB and 1,000,000 entries per process | Each entry is charged its key bytes and a fixed overhead as well as its value, so empty negative entries cannot grow L0 without bound. Least recently used first. A cap of 0 keeps nothing in L0. |
| Largest entry | 1 MiB for records, 16 MiB for code objects | A larger entry is not stored and is counted (§12). The file store also refuses an entry file over 64 MiB. |
| Free-space floor | 10 % of the filesystem | Below it, L1 stops writing until space recovers. A floor of 0 turns the check off. |

- Defaults are sized so they do not limit a normal workload; a site that is short of memory or disk lowers them. Every limit in this table can be set with an environment variable (§11.2). Caps are fixed numbers, not shares of free space: they do not move with other users' writes, and tests can rely on them.
- Rotating entries go first, least recently used first. An L1 hit refreshes the entry's last-use time at most once an hour, best effort; a failed refresh is ignored. An L0 hit on an entry that is also in L1 refreshes it the same way, so other processes do not evict an entry this process keeps using from memory. Pinned entries go only when the pinned budget is exceeded, least recently used first.
- One budget covers all namespaces and plugins. A plugin can fill the rotating share; it cannot evict pinned records beyond the budget.
- Usage is tracked incrementally, not by scanning the store on every write (JAX #42080). Every 1,000 writes, 10 minutes, or one eighth of the byte cap written since the last scan, whichever comes first, the core reads usage from the store again, so processes that share an L1 do not each overshoot the caps on their own estimate.
- L2 has no cap at runtime. Processes do not prune a shared tier: on a shared filesystem the prune would run without a lock from many nodes, and readers never refresh last use there (C3), so least-recently-used order means little. Publish, merge and import do not prune either. Whoever publishes an L2 bounds it with the prune call (§11.2) on their own schedule; a networked store prunes under its own lock.
- Pruning tolerates entries that disappear during the prune or were left behind by another process.
- `EDQUOT` and `ENOSPC` are recoverable write failures (§12), not permanent read-only transitions.
- The defaults hold a normal working set: at the sizes in §5.2, the 10 GiB byte cap binds before the 1,000,000-entry cap and holds about 890,000 code objects of 12 KB. With a 32 MB driver cache and 54 MB of kernels, llama.cpp users got no hits at all (#29513). The §13 step 1 census for `hip_mlops`, over the nine MLOps integration bundles (about 10,000 tests), stored 4,525 code objects in 54 MB, about 12 KB each: 0.5 % of the 10 GiB cap. The census for autotune and ingestor records follows their steps (4 and 5).

### 8.8 Default store: per-entry files

This store backs L1 and every file-based L2 source.

- **Layout.** `<root>/<pinned|rotating>/<namespace>/<aa>/<bb>/<hex digest>`. The schema version is part of the digest, not a directory, so entries of an old schema version are simply never read again and age out under the cap. Splitting pinned from rotating entries at the top keeps usage accounting per class cheap. Two levels of hex directories keep directories small on parallel filesystems. One level (256 directories, about 390 entries each at the entry cap) was considered and not taken: the cost of a usage scan is one `stat` per file either way, so it would cut inodes by only about 1.5×, and it would make each shard's merge lock cover 256 times as many entries.
- **Write.** Create `<final name>.<host>.<pid>.<thread>.<random>.tmp` in the destination directory with `O_EXCL`, write the framed bytes, and then either rename over the final name (`replace`) or `link()` it to the final name and remove the temp file (`if_absent`, and every immutable entry). Pinned entries, and every write to a shared or publish destination, are flushed to stable storage before the rename; rotating L1 entries are not, because they are recomputable and verified on read, so one torn by a crash is a miss that is removed (§8.2). `link()` keeps an existing good entry; `RENAME_NOREPLACE` would fail with `EINVAL` on NFS, CephFS, Lustre and BeeGFS. Where `link()` is not supported (FAT and exFAT, some SMB servers), an immutable entry is written with a replacing rename instead, because any two writes of it have equivalent bytes; only a plugin record written with `if_absent` is skipped and reported. On Windows, `replace` uses a POSIX-semantics replacing move (Windows 10 1607 and later), which succeeds while readers hold the file open. Where that move is not available (older Windows, FAT and exFAT, some SMB servers) or still fails with a sharing violation, a write over an existing immutable entry counts as success, because the bytes are equivalent, and any other write is a logged failure and a later miss. The temp file is removed on every error path. Rename replaces the whole file at once, which gives C1 and C2. Once the rename or link succeeds, `put` reports success, and a failure in any later cleanup is only logged (Triton #11512).
- **Merge.** On a node-local root, `merge` locks a `.lock` file in the entry's shard directory (`flock`; `LockFileEx` on Windows), waits at most 50 ms for it, reads, resolves, writes as above and unlocks. The lock file is created by the first write to the shard, never by a read (C3). A timed-out wait returns an error, and the record is not written; the cost is a repeat sweep later. On a shared root the store does not report `atomic_merge`, because the lock would have to cross nodes (C5).
- **Read.** Open, `read()` the whole file, close. Never `mmap`: comgr's `SIGBUS` crash on NFS came from reading cache entries through `mmap` while another node replaced them. On Windows, readers open with delete sharing so a concurrent replace succeeds. A read never creates a file (C3).
- **Prune.** Removes files in last-use order (§8.7). On a node-local root a local lock around pruning is allowed (C5). On a shared root kept as L1 with `HIPDNN_CACHE_SHARED_L1`, processes skip usage scans and pruning at runtime, because many nodes reaching the cap together would walk and unlink the shared tree at once; that root is bounded only by the prune call (§11.2). Remove abandoned temp files older than one day only in recognized cache shards and only with the store's temporary name format, never arbitrary `.tmp` files in the root.
- **Capabilities.** Always `shared_read_safe` and `enumerable`. Never `shared_write_safe` on a root the placement check (§9.2) finds shared. Used as a writable store, it also probes the root at start-up (create, rename and remove a temp file), and becomes read-only after `EROFS` or `EACCES` (C6). A symlinked root and a missing `TMPDIR` must work or give misses; llama.cpp broke on symlinked cache directories (#29759) and aborted without `TMPDIR`.
- **Windows paths and reparse tags.** Paths are passed to Windows as extended-length paths (`\\?\`), so an application without a `longPathAware` manifest is not limited to 260 characters; a default root gives paths of about 195-206 characters, temp names included, so long custom roots need it. Where symlinks are refused (store files, shard directories and relocated roots, §9.2), Windows reparse points are classified with `IsReparseTagNameSurrogate`, blocking name-surrogate links such as symlinks and junctions while allowing benign filesystem filter tags (`DEDUP`, `CLOUD*`, `WCI`, `WOF`).

Not chosen:

| Option | Why not |
|---|---|
| SQLite for L1 | WAL mode fails C3 and does not work over a network filesystem ([SQLite documentation](https://www.sqlite.org/wal.html)); rollback mode failed some `get`s during commits. On local ext4 with 64 writers and a 50 ms timeout, WAL lost 0.8-2.7 % of puts and rollback 18.4 %. MIOpen's SQLite cache failed on NFS and Lustre (Appendix B). |
| A packed file per generation for every L2 | One open per generation instead of one per lookup, but it needs a generation build, an atomic switch and `ESTALE`-tolerant cleanup. A networked store (§8.3) is the answer to lookup cost at job scale. For entries shipped with ROCm, which are built once per release and never change, these costs mostly disappear: a pack is written once under a new name and read with `pread()`, so step 8 may ship entries as a pack per architecture behind the same source interface instead of tens of thousands of loose files. |
| A storage-helper process (ccache protocol) | No library, but a helper on every node, and the protocol has no usage, `prune` or authentication. |

## 9. Shared and distributed filesystems

PR #17820 covers L1. L2 and PostgreSQL are follow-on prototypes (§13).

A cache that only ever lived on a node-local disk would need little of this RFC: one writable directory, atomic rename, a local lock for pruning, and almost any format. Most of the complexity comes from network and distributed filesystems (NFS, Lustre, GPFS, BeeGFS and others), because on them:

- a write on one node becomes visible on another late or, without care, partially, depending on the filesystem's consistency model;
- file locks either do not cross nodes or do so slowly, and fail in ways that leave locks held (MIOpen's cross-node lock, [#1612](https://github.com/ROCm/rocm-libraries/pull/1612), was reverted after a field failure);
- a file read through `mmap` can fault with `SIGBUS` when another node replaces it (comgr);
- metadata operations (`open`, `stat`, directory scans) cost far more than on a local disk, and inodes can run out before bytes do;
- SQLite in WAL mode does not work at all.

The parts of this design that exist mainly for shared storage are contract rules C1, C2, C3, C5 and C6, the capability flags, an L2 tier that only publish or a named writer fills, the policy below, the fallback logging, and the multi-node tests. A design for node-local caches only could drop them, but then results could not be shared across nodes or jobs, which is the cost measured in [rocm-libraries#876](https://github.com/ROCm/rocm-libraries/issues/876). No project surveyed in Appendix D has a multi-node write path to shared storage that works.

### 9.1 What goes wrong today

| Component | Behaviour on a network or distributed filesystem |
|---|---|
| comgr | The default cache directory is disabled if it is not local. The check uses LLVM's `sys::fs::is_local`, which recognises NFS, SMB and CIFS, and since [llvm/llvm-project#242009](https://github.com/llvm/llvm-project/pull/242009) also DVS, Lustre, GPFS, CephFS, AFS and BeeGFS. The message is only printed with verbose logging. An explicit `AMD_COMGR_CACHE_DIR` is used as given. |
| MIOpen | The default kernel cache and user databases move to `$TMP` on NFS, SMB, SMB2, CIFS, Coda, OCFS2, AFS, Lustre and Ceph; GPFS and BeeGFS are not recognised. Explicit `MIOPEN_CUSTOM_CACHE_DIR` and `MIOPEN_USER_DB_PATH` are used as given; a warning is proposed in [#15406](https://github.com/ROCm/rocm-libraries/pull/15406). |
| hipDNN | No check |

### 9.2 Policy

- The core asks each store for its capabilities and places tiers accordingly. Local-only data also requires node-local placement (§8.5).
- **Detection.** hipDNN decides whether a root is shared with its own allowlist, not LLVM's `sys::fs::is_local`. hipDNN does not link LLVMSupport, and `is_local` is a denylist that calls unknown types local: at TheRock's pinned compiler it recognises only NFS, SMB and CIFS, so DVS, Lustre, FUSE and 9p read as local. On Linux, `statfs` types ext2/3/4, XFS, Btrfs, F2FS, ZFS, bcachefs, overlayfs, tmpfs and ramfs are local; every other type is shared. On Windows, `GetDriveTypeW` `DRIVE_FIXED` and `DRIVE_RAMDISK` are local; everything else, and every UNC path, is shared. A root that does not exist yet is judged by its nearest existing parent. One known gap: overlayfs is always local, but a rootless container can put an overlayfs upper directory on NFS, Lustre or FUSE, and hipDNN cannot see the filesystem underneath. Such a container sets `HIPDNN_CACHE_DIR` to a node-local path.
- **L1 on shared storage.** L1 must be writable and node-local unless its store is `shared_write_safe`. If the root (`HIPDNN_CACHE_DIR` or the default) is shared, the core relocates L1 to a per-user node-local directory. PR #17820 does not look up entries in the original root after relocation. Only step 8 proposes using it as an L2 source after `HIPDNN_CACHE_L2` (§11.2) and as the default publish target (§8.6). The directory is `${TMPDIR:-/tmp}/hipdnn-<uid>` (`%TEMP%\hipdnn-<user SID>` on Windows), created on first write with mode 0700 (an owner-only DACL on Windows) so another user's processes do not mix into it. Because it sits in a potentially shared temp directory under a predictable name, it is used — for reads before the first write as well as writes — only if it is not a symlink or junction, is owned by the effective user and is not writable by group or others (on Linux, checked on an `O_NOFOLLOW` handle and walking the ancestor chain: each ancestor must be owned by `0`, `euid`, or the kernel's `overflowuid` when host `0` is unmapped in a rootless user namespace via `/proc/self/uid_map`, never world-writable without the sticky bit, and never non-sticky group-writable when `st_uid == 0 || st_gid != euid` so `0775` user-private-group ancestors with `st_uid == euid && st_gid == euid` remain usable; on Windows, checked via `IsReparseTagNameSurrogate` (§8.8) and the directory's owner SID and DACL); otherwise, or if it is itself on shared storage, the process runs L0 only, with a warning. Without those checks, another local user could create or swap the directory and plant code objects in it for a user who never chose a shared location. `HIPDNN_CACHE_SHARED_L1=1` keeps a shared root as L1, with a warning; per-entry rename keeps C1 and C2 there, but `merge` is no longer atomic (§8.5), processes skip runtime usage scans and pruning (§8.8), and nothing bounds the metadata load (a compiler cache in a DVS-mounted NFS home has hung large multi-node jobs).
- **Node-local scratch.** Relocation uses `TMPDIR`, else `/tmp`. Where `/tmp` is RAM-backed, cached entries use memory charged to the job; a site that is short of memory lowers the L1 cap (§8.7). A cluster whose node-local disk is under another path, such as a scheduler's job directory, points `TMPDIR` at it, or sets `HIPDNN_CACHE_DIR` to it, which is local and so is not relocated at all. hipDNN does not read scheduler-specific variables; their names differ from site to site.
- Every L2 store must be `shared_read_safe`. The core rejects one that is not, and logs it.
- Tier placement is logged once at info level, and every fallback once at warning level (§12). The info call (§11.2) returns the result. comgr and MIOpen fall back silently today.

### 9.3 Trust

**Threat model.** hipDNN protects users from accidents, not from other users. A local user who can write into someone's cache directory, or a site administrator who publishes a cache, is trusted the same way as anyone who can write that user's files or the ROCm installation. Deliberately planted cache entries are out of scope, as they are for JAX's cache and comgr's.

Treat a cache of executable GPU code like a software distribution channel:

- For a private cache, protect the root and its ancestors from modification by other users. For an administrator-published or shipped cache, restrict publication to trusted producers and give consumers read-only access. Publishing does not make untrusted staging data safe.
- In a writable team store every writer must be trusted by every reader. This applies equally to shared file L1, remote plugins and proposed L2 sources. For remote stores, authenticate the endpoint, protect the transport and restrict write credentials. A read-only client cannot compensate for untrusted writers or a compromised server.
- Do not configure an untrusted source, import its packages or load its plugins. If those guarantees are unavailable, use a private local path or disable persistence. Sites requiring signed artifacts must authenticate them outside hipDNN before making them available in a protected store.

What protects a cache from accidents:

- **Verified entries.** Every read checks the full key and checksum (§8.2), so corruption, truncation, collisions and entries from another key, toolchain or GPU are misses. Verified does **not** mean signed. Anyone who can change the bytes can recompute the checksum. This design neither signs entries or packages nor verifies publisher signatures.
- **Per-user locations.** Default roots and relocated directories are per user and created with mode 0700, so two users' processes never write into one directory by accident or trip over each other's permissions. hipDNN checks the owner and mode of the relocated directory (§9.2), because hipDNN chose it in a shared location without the user asking; it does not check or repair a directory the user named. An explicit `HIPDNN_CACHE_DIR` may be a symlink; the relocated directory may not.
- **Records.** Selection, kernel benchmark, tuning and heuristic records are checked on read by the consumer (the engine must support the configuration), so a stale or foreign record costs performance, not correctness. Every record namespace must do this check; plugin namespaces that cannot are memory-only.
- **Secure execution.** A setuid or otherwise secure-execution (`AT_SECURE`) process reads path, store-URL, limit, salt and plugin-directory variables with `getSecureEnv`, so the invoking user's environment cannot steer what cache locations or plugins a privileged process loads or writes. By contrast, `HIPDNN_DISABLE_CACHE` (and `HIPDNN_DISABLE_EXACT_ENGINE_CACHE`) is read with plain `getEnv`, so the kill-switch is still honored under `AT_SECURE` (an invoker can turn persistence off, never redirect or re-enable it). The default root is derived from `HOME` or `USERPROFILE`, so under secure execution it is suppressed too. Code namespaces then use no L1 and no environment-named or `HOME`-derived L2; only administrator-set and shipped sources are read.
- **Not in this design.** Ownership and permission checks on directories the user names, and package signatures.

## 10. Interaction with comgr and MIOpen caches

Not yet built.

### 10.1 comgr

hipRTC compiles through comgr, and comgr's cache works well when enabled: on today's nightly a `hip_mlops` compile drops from about 180 ms to 19 ms on a hit (Appendix A). Its limits are why the code-object namespace exists:

- It is disabled by default on remote filesystems, and nothing reports it.
- It has one directory, no read-only tier and no way to ship pre-filled entries.
- Its key includes the order of `-D` options. hipDNN builds them from an `unordered_map` (`compilation/KernelCompileOptions.hpp`), so hipDNN must sort them.
- By default the compile uses the host's C++ standard library headers. `AMD_COMGR_USE_EMBEDDED_LIBCXX=force` on its own does not change that; only `force` together with `-nostdinc++` uses comgr's embedded libc++ (Appendix A). The environment variable is process-wide, so hipDNN does not set it.

**Hermetic kernels.** Runtime-compiled plugin kernels do not include host standard headers. They compile with `-nostdinc -nostdinc++` and take the few integer types and traits they use from embedded headers; about ten lines of freestanding traits gave a byte-identical `RMSNormFwd.cpp` code object and identical `ResampleFwd.cpp` instructions. The code-object key then needs no standard library identity, shipped entries hit on any host with the same target ID and toolchain, and the JIT failures caused by host headers (ALMIOPEN-3443) go away. For `hip_mlops` the headers are `FixedWidthTypes.hpp` and `TypeTraits.hpp`, already on `develop`; with these flags their `__has_include(<cstdint>)` branch is never taken. A provider unit test fails if any embedded kernel or header includes a standard header hipRTC would read, or names `std`. A kernel with untracked inputs bypasses hipDNN code caching (§7.1).

With a hipDNN code-object namespace, a hit skips hipRTC entirely, so comgr's cache only matters on a miss.

**Code-object bytes depend on the install prefix.** Every code object hipRTC produces carries a `DT_RUNPATH` holding the absolute path of the compiler's runtime-library directories, although it has no `DT_NEEDED` entries and ROCr's loader does not use it. Three things combine ([ROCm/llvm-project#5813](https://github.com/ROCm/llvm-project/issues/5813)): TheRock's `rocm.cfg` turns on `-frtlib-add-rpath` and `--enable-new-dtags` for host links, comgr's in-process clang driver loads that default config file, and clang's `addArchSpecificRPath` does not exclude GPU targets. `-fno-rtlib-add-rpath` passed to hipRTC does not remove it, because hipRTC does not forward options to the link action. The same toolchain installed under two prefixes therefore gives code objects with identical `.text` and `.note` but different bytes; with clang's default config files off, the two are byte-identical. The key does not name the prefix, which is correct: either object runs. What breaks is every check that compares bytes, and only across prefixes: verification mode (§12) reports a mismatch, publish reports a conflict (§8.6), and shipped-entry CI (§16.2) fails unless it builds and tests under one prefix. Shipped entries are built under the release's canonical prefix. hipDNN does not compare ELF sections itself, because that would make the backend parse code objects, and the check would then hide a real difference in a section it skipped. hipDNN cannot use the workaround either: `CLANG_NO_DEFAULT_CONFIG=1` is process-wide and changes every clang driver in the application. Until the issue is fixed, these byte checks hold within one prefix. A path embedded in the code object also leaks the publisher's install location into a shared cache.

**What hipDNN does about comgr's cache.** It documents and checks; it does not steer. §10 documents each external cache's variables and defaults, with a cluster recipe: set before the process starts, comgr's cache off or node-local on a filesystem other than L1's, MIOpen's caches node-local, one hipBLASLt tuning file per rank. At start-up hipDNN reads those variables and comgr's computed default, runs the §9.2 check on each path, and warns once per path on shared storage. It does not set them, because the HIP runtime can fix comgr's directory before hipDNN runs. The two comgr defects found while measuring (an injected `ENOSPC` that ended the process, and a 4-byte payload change served as a hit) are to be filed against comgr, with a request for a per-compile cache bypass; none is filed yet.

### 10.2 MIOpen

MIOpen keeps its own kernel cache, find-db and perf-db, configured only through environment variables (Appendix B). They stay out of scope. The MIOpen provider does not use the unified cache for MIOpen's data; documentation explains how to place MIOpen's caches next to hipDNN's, and the info call lists them (§10.1, §11.2).

## 11. Public API

Not yet on `develop`. The six cache-plugin path, backend-discovery and L1 configuration calls and their `hipdnn_frontend` wrappers ship in PR [#17820](https://github.com/ROCm/rocm-libraries/pull/17820) (§11.2, §13); the cuDNN `KernelCache` surface (§11.1) and the step 8 maintenance and writer calls (§11.2) are still proposals.

### 11.1 cuDNN parity

| cuDNN | hipDNN |
|---|---|
| `graph.set_dynamic_shape_enabled(bool)` | Native frontend and Python; backend handles `HIPDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED`; the shim forwards instead of ignoring |
| `cudnn_frontend::KernelCache` with `build()`, `to_json()`, `from_json()`, `revision()`, `size()` | `hipdnn_frontend::KernelCache` with the same members and semantics; internally synchronized. `revision()`, `size()` and the internal lock arrived after cudnn-frontend 1.24 (cuDNN 9.27); the native frontend targets that surface, and the shim exposes them when its pinned frontend version does. |
| `graph.set_kernel_cache(cache)` | Native frontend and Python; the shim forwards |
| `CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR` with `OPERATION_GRAPH`, `IS_ENGINECFG_KERNEL_CACHED`, `JSON_REPRESENTATION`, `REVISION`, `ENTRY_COUNT` | `HIPDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR` with `HIPDNN_ATTR_KERNEL_CACHE_*` equivalents: `IS_ENGINECFG_KERNEL_CACHED` is 1100 (exists); the four new ones take 1101-1104. cuDNN numbers them 2400-2404, which in hipDNN are already RMSNorm attributes, so these numbers differ from cuDNN's on purpose, as 1100 already does. |
| `CUDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE` | `HIPDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE` (306, exists) |
| Default kernel cache: one per device, in memory, LRU | One per device in memory, LRU, separate from the cache core's process-wide L0 (§8.7) so it honours per-device sizing and the `0` (no inserts) and negative (unlimited) values of `HIPDNN_KERNEL_CACHE_SIZE_MB`. A graph with no `KernelCache` set uses it, as in cudnn-frontend 1.24, which the shim pins. |
| `CUDNN_ENABLE_DEFAULT_KERNEL_CACHE`, `CUDNN_KERNEL_CACHE_SIZE_MB` | `HIPDNN_ENABLE_DEFAULT_KERNEL_CACHE`, `HIPDNN_KERNEL_CACHE_SIZE_MB`, with the same values and defaults (100 MiB default per device, `0` = read-only / no inserts, `< 0` = unlimited). The shim also reads the `CUDNN_*` names; where both are set, `HIPDNN_*` wins. |

The serialized form behind `JSON_REPRESENTATION` is hipDNN's own; cuDNN does not specify its contents. It carries version, target and compiler stamps, and entries that do not match are dropped on load.

Attribute semantics that differ from the usual get and set, kept as cuDNN defines them:

- `IS_ENGINECFG_KERNEL_CACHED` takes the engine config descriptor as a constant input through the array argument (`HIPDNN_TYPE_BACKEND_DESCRIPTOR`) and answers in the element count: 0 if not cached, greater than 0 if cached.
- `JSON_REPRESENTATION` returns `HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT` with the updated element count if the cache grew between the size query and the read.
- Setting a kernel cache on a graph whose dynamic shapes are off is refused, as cudnn-frontend refuses it with `GRAPH_NOT_SUPPORTED`.

**Override shapes.** RFC 0008 kept `IS_DYNAMIC_SHAPE_ENABLED` (603) and `IS_OVERRIDE_SHAPE_ENABLED_EXT` (609) separate, and they stay independent; both may be set. The kernel cache is consulted at plan build, never at execute, so shapes overridden at execute never look it up: the plan runs the code it was built with, which its engine declared able to run them.

**Persistence.** Both the default kernel cache and application-owned `KernelCache` objects are memory-only, as in cuDNN. cuDNN leaves their persistence to the application through JSON, and §11.1 promises the same semantics (R12). Code bytes still persist across processes when the engine also writes them to `plugins/<name>/code`, which is keyed on every compiled-in value and so is safe to share; in memory, the `kernel-cache` entry and L0 share the immutable code buffer by reference count rather than copying it, while `JSON_REPRESENTATION` embeds the full code bytes so exported JSON works on a cold host or with persistent caching off.

**Module lifetime.** A loaded module stays loaded for the life of the process, in the consumer's per-device map (§3.2). LRU eviction in a kernel cache drops code bytes, never a module that a plan or a captured hipGraph can launch; cuDNN 9.27.0 and 9.28.0 fixed faults and a deadlock from unloading such code.

Without dynamic shapes, cuDNN's default cache still caches some operations whose key encodes problem structure (Appendix C). The equivalent for hipDNN is the `plugins/<name>/code` namespace.

### 11.2 hipDNN extensions

"Exists" means on `develop`, "PR #17820" in the initial unified-cache PR (§13), "Branches" on the follow-on implementation branches (§13), "New" not built.

| Control | Purpose | State |
|---|---|---|
| `HIPDNN_CACHE_DIR` | L1 root for the file store; relocated if shared (§9.2); reuse as L2 is step 8 only | Exists |
| `HIPDNN_DISABLE_CACHE` | Two-state kill-switch: truthy disables all persistence (read with `getEnv`, so honored even under `AT_SECURE`, §9.3); unset, empty or any non-truthy value (such as `0`) leaves it not-disabled and never overrides programmatic `persistenceDisabled`. Ranks above every other control. | Exists |
| `HIPDNN_CACHE_L2` | L2 sources, a `;`-separated list of store URLs in lookup order. A bare path means `file://`; `postgresql://` selects the PostgreSQL store, and other schemes go to cache-store plugins (§8.3). | Branches |
| `HIPDNN_CACHE_STORE_URL` | A store URL that replaces the node-local file store as L1, for example a PostgreSQL store every process writes (§8.3); overrides `HIPDNN_CACHE_DIR` and `hipdnnBackendSetCacheConfig_ext` | PR #17820 |
| `HIPDNN_CACHE_PLUGIN_DIR` | `;`-separated directories or plugin shared-library paths for cache-store plugins (§8.3); read with `getSecureEnv` so ignored under secure execution | PR #17820 |
| `<install prefix>/etc/hipdnn/cache-l2.conf`, then `/etc/hipdnn/cache-l2.conf` | Site L2 sources, one URL per line, set by an administrator for every user of the installation. The install's own file is in the branches. A pip wheel's prefix is inside each virtual environment, which an administrator cannot configure host-wide, so the system-wide file is read after it. On Windows the system-wide file is `%ProgramData%\hipdnn\cache-l2.conf`, read only if the file and its directory are writable by administrators alone, because `%ProgramData%` is writable by users and a planted file there could name a source that serves code. | Branches, New |
| `<install prefix>/share/hipdnn/cache/<arch>/` | Entries shipped with ROCm (R15), one directory per base architecture of each visible device, so TheRock can split them into the per-architecture device packages (`rocm-sdk-device-<gfx>`) instead of the target-neutral library package | Branches |
| `HIPDNN_CACHE_L2_DEFAULTS=0` | Do not read the site and shipped sources | Branches |
| L2 lookup order | 1. `HIPDNN_CACHE_L2`, in list order. 2. The user's relocated root (§9.2). 3. Site sources: the install's `cache-l2.conf`, then the system-wide one, each in file order. 4. Shipped entries (resolved lazily when an L2 lookup needs them, so CPU-only maintenance calls and pre-`fork` setup do not initialize the HIP runtime). The runtime writer targets the first writable source in 1, else 2 (§8.6). | Branches, New |
| `HIPDNN_CACHE_STALE_SELECTION` | `use` (default) uses stale selection records; `reject` treats them as misses (§7.4) | New |
| `HIPDNN_CACHE_L2_WRITER` | Runtime writer mode: `off` (default), `this-process`, `all` (§8.6) | Branches |
| `HIPDNN_CACHE_MAX_SIZE`, `HIPDNN_CACHE_MAX_ENTRIES` | L1 caps (§8.7) | PR #17820 |
| `HIPDNN_CACHE_MAX_PINNED_SIZE`, `HIPDNN_CACHE_MAX_PINNED_ENTRIES` | Pinned reserve within the L1 caps (§8.7) | PR #17820 |
| `HIPDNN_CACHE_L0_MAX_SIZE`, `HIPDNN_CACHE_L0_MAX_ENTRIES` | L0 caps per process; `0` keeps nothing in L0 (§8.7) | PR #17820 |
| `HIPDNN_CACHE_MAX_RECORD_ENTRY_SIZE`, `HIPDNN_CACHE_MAX_CODE_ENTRY_SIZE` | Largest record and code object stored (§8.7) | PR #17820 |
| `HIPDNN_CACHE_MIN_FREE_PERCENT` | Free-space floor for L1 writes; `0` turns it off (§8.7) | PR #17820 |
| `HIPDNN_CACHE_NAMESPACES` | Per-namespace mode, for example `selection=memory;plugins/*/code=local`. Modes: `off`, `memory` (L0), `local` (L0 and L1), `full` (default, all tiers). Local-only namespaces never go above `local` (§8.5). | PR #17820 |
| `HIPDNN_DISABLE_EXACT_ENGINE_CACHE` | Same as `selection=off`, and wins over `HIPDNN_CACHE_NAMESPACES` (read with `getEnv`, so honored under `AT_SECURE`). Today it gates only autotune rankings; because `selection` also holds model results, it now turns their caching off too. | Exists |
| `HIPDNN_CACHE_SHARED_L1` | Keep a shared root as L1 (§9.2) | PR #17820 |
| `HIPDNN_CACHE_TRACE`, `HIPDNN_CACHE_VERIFY`, `HIPDNN_CACHE_SALT` | Trace, verification mode, key salt (§12) | PR #17820 |
| `hipdnnSetCachePluginPaths_ext`, `hipdnnGetLoadedCachePluginPaths_ext` | Configure (`ABSOLUTE` or `ADDITIVE`, refused with `HIPDNN_STATUS_NOT_SUPPORTED` while any `hipdnnHandle_t` is live) and query loaded cache-store plugin paths, matching engine and heuristic plugin path calls (`hipdnn_backend` 0.7.0) | PR #17820 |
| `hipdnnBackendGetCacheBackendCount_ext`, `hipdnnBackendGetCacheBackendInfo_ext` | Enumerate available cache backends (the built-in `file` store plus loaded cache-store plugins) via `hipdnnCacheBackendInfo_ext_t` (`structSize`, `isBuiltIn`, `schemeCount`, packed NUL-delimited `schemes`, `schemesBufLen`, `pluginName`, `pluginVersion`, `apiVersion`, using two-call size-query + fill) (`hipdnn_backend` 0.7.0) | PR #17820 |
| `hipdnnBackendSetCacheConfig_ext`, `hipdnnBackendGetCacheConfig_ext` | Process-wide programmatic configuration (`hipdnnCacheConfig_ext_t`: `structSize`, `flags` with `HIPDNN_CACHE_CONFIG_HAS_PERSISTENCE_DISABLED`, `HAS_STORE_URL`, `HAS_MAX_SIZE_BYTES`, `HAS_MAX_ENTRIES`, `persistenceDisabled`, `storeUrl`, `maxSizeBytes`, `maxEntries`) and effective resolved configuration (`hipdnnEffectiveCacheConfig_ext_t`: `structSize`, `flags`, `persistenceDisabled`, `overriddenByEnv`, `maxSizeBytes`, `maxEntries`, `activeScheme`, redacted `effectiveStoreUrl`) (ALMIOPEN-2465, `hipdnn_backend` 0.7.0). Step 8 can append L2 sources, namespace modes and writer mode under new `HAS_*` flags without an ABI break. | PR #17820 |
| `hipdnn_frontend` C++ cache wrappers | `setCachePluginPaths`, `getLoadedCachePluginPaths` (`PluginPaths.hpp`); `getAvailableCacheBackends`, `setCacheConfig`, `resetCacheConfig`, `getCacheConfig` (`Cache.hpp`, with `CacheBackendInfo`, `CacheConfig`, `EffectiveCacheConfig` and `snake_case` aliases; `hipdnn_frontend` 0.8.0) | PR #17820 |
| `hipdnnBackendSetCacheL2Writer_ext` | Names this process as the runtime writer (§8.6) | New |
| Maintenance calls: `hipdnnBackendCacheInfo_ext`, `…Clear_ext`, `…Publish_ext`, `…Merge_ext`, `…Export_ext`, `…Import_ext`, `…Prewarm_ext`, `…Prune_ext` | Info: every cache location with usage, covering hipDNN's tiers and their placement, stale selection uses (§7.4), and comgr's, MIOpen's and hipBLASLt's caches. Clear: the user's L1 on this node; L0 ends with the process. Publish: this process's L1 or a named store into an L2. Merge, export, import, prewarm and prune: §8.6 and §8.7. Each takes stores by URL and reports what it did, with store URLs redacted. | Branches: publish, merge, export, import, prewarm, prune. New: info, clear |
| `hipdnn.cache` Python module | `configure`, `set_l2_writer` and every maintenance call | New |
| `hipdnn-cache` command line | A convenience front end over the maintenance calls, one subcommand each. It holds no cache logic of its own; anything it does, an application can do through the API. | New, optional |

**One implementation, several front ends.** The maintenance calls are the supported interface, and the only code that implements these operations. The Python module and the command line are thin wrappers that parse arguments, call the API and print the result, so a framework, a job script and an administrator get the same behaviour. The command line is a convenience: a site that does not install it loses nothing it cannot do through the API or Python.

**Evolving the C structs.** Every public C struct in this section starts with `structSize`, set by the caller (`HipdnnBackendCacheConfig.h`). A call refuses a struct smaller than its `*_V1_SIZE` minimum (`HIPDNN_CACHE_CONFIG_EXT_V1_SIZE`, `HIPDNN_EFFECTIVE_CACHE_CONFIG_EXT_V1_SIZE`, `HIPDNN_CACHE_BACKEND_INFO_EXT_V1_SIZE`, and step 8's `hipdnnCacheReport_ext_t`) with `HIPDNN_STATUS_BAD_PARAM`, clamps output `structSize` to `min(callerSize, sizeof(*out))`, and reads or writes only the fields that fit, so fields are appended without an ABI break. In `hipdnnCacheConfig_ext_t`, each field is applied if and only if its `HIPDNN_CACHE_CONFIG_HAS_*` bit is set in `flags` (`flags == 0` with all fields `0`/`NULL` resets programmatic configuration to defaults); any non-zero/non-`NULL` field without its `HAS_*` bit, non-zero `reserved`, or `HAS_MAX_SIZE_BYTES` / `HAS_MAX_ENTRIES` with a zero cap returns `HIPDNN_STATUS_BAD_PARAM`, while unknown flag bits (`(flags & ~HIPDNN_CACHE_CONFIG_V1_KNOWN_FLAGS) != 0`) return `HIPDNN_STATUS_NOT_SUPPORTED` for clean minor-version rejection. `hipdnnEffectiveCacheConfig_ext_t` and `hipdnnCacheBackendInfo_ext_t` use two-call buffer-size query + fill for variable-length strings (`activeScheme`, redacted `effectiveStoreUrl`, `schemes`, `pluginName`, `pluginVersion`, `apiVersion`). Unlike the plugin export in §8.3, `schemes` contains `schemeCount` consecutive lowercase NUL-terminated strings. For example, `postgresql\0postgres\0` has count 2 and `schemesBufLen` 20 bytes including both terminators (capacity on input, required size on output). Step 8's multi-location info call returns nested, variable-length data (one record per location), so it fills a caller's byte buffer with the size query that other hipDNN calls use, rather than a C struct. Serialized FlatBuffers for every payload were considered; plain structs with `structSize` cover the flat cases with less machinery.

**Configuration scope.** Configuration is process-wide; there is no per-handle setting, because neither ALMIOPEN-2465 nor ALMIOPEN-1870 asks for one and handles have no attributes for it. Mutating cache-store plugin paths (`hipdnnSetCachePluginPaths_ext`) or changing programmatic cache configuration (`hipdnnBackendSetCacheConfig_ext` when the resulting state differs from the current one) while any `hipdnnHandle_t` is active returns `HIPDNN_STATUS_NOT_SUPPORTED` (setting an identical configuration succeeds as a no-op). Environment variables rank above the API: a truthy two-state `HIPDNN_DISABLE_CACHE` (`getEnv`) disables all persistence above everything; otherwise an explicit `HIPDNN_CACHE_STORE_URL` overrides `HIPDNN_CACHE_DIR` and programmatic `hipdnnBackendSetCacheConfig_ext` settings (including `persistenceDisabled = 1`), and an explicit `HIPDNN_CACHE_DIR` overrides programmatic settings, while `HIPDNN_CACHE_MAX_SIZE` and `HIPDNN_CACHE_MAX_ENTRIES` override programmatic caps (`hipdnnBackendGetCacheConfig_ext` reports `overriddenByEnv = 1` whenever any recognized cache environment variable is active). The configuration is resolved on each lookup, as `cacheRoot()` is today, so test helpers that change environment variables keep working; resolving creates nothing. L0 is keyed by store identity, so a root or store change in the process never serves entries from the old store. Placement is logged once; a cached probe does not establish trust in a replacement directory (§12).

**Clearing.** The clear call (`hipdnn-cache clear` on the command line) removes the user's L1 on this node. It never touches L2: a shared L2 is cleared only by whoever publishes it, with the prune call on that destination.

### 11.3 Plugin callback set

A plugin that wants the cache exports `hipdnnPluginSetCacheCallbacks(const hipdnnPluginCacheCallbacks_t*)` (engine plugin API 1.8.0, `PluginCacheApi.h`). A plugin that does not export it, or a backend that does not call it, leaves plugin caching off; neither is an error. The plugin SDK wraps the table in `PluginCache.hpp`: `get` returns a move-only entry that releases its buffer exactly once, and `get` and `put` never throw and miss when no table is installed.

| Item | Contract |
|---|---|
| Struct | `struct_size` first, then `version`, `user_data` (passed back unchanged to every callback) and `process_scope`, then the function pointers. New members are appended; the plugin reads only what `struct_size` covers. |
| `get` | Takes a scope, a namespace suffix, a schema version and key bytes. Returns `HIT`, `HIT_NEGATIVE`, `MISS` or `ERROR`. A negative entry has its own status, so it is never mistaken for an empty value. On a hit, the backend hands over a pointer to its own buffer, a size and a `release_context`: the complete value of one earlier `put` (C1), with no copy, no size query and no truncation. The plugin passes the context to `release` exactly once. |
| `release` | `release(user_data, release_context)` returns the buffer. A null context is allowed and does nothing. |
| `put` | Takes the same arguments plus value bytes and flags: `NEGATIVE` (`0x1U`), `IF_ABSENT` (`0x2U`) and `REPLACE` (`0x4U`, `HIPDNN_PLUGIN_CACHE_FLAG_REPLACE`; `IF_ABSENT` and `REPLACE` are mutually exclusive and return `ERROR` if combined). `IF_ABSENT` keeps an existing entry, atomically on every store (C2), which is the normal write rule for winners and fresh JIT compiles. In L0-only mode, checking absence and inserting are one critical section. The suffix `code` is the write-once code namespace, whose keys the backend wraps (§7.3); `HIPDNN_PLUGIN_CACHE_FLAG_REPLACE` explicitly overwrites an existing entry in `code` too, so when `hip_mlops` hits a cached code object that fails `hipModuleLoadData`, it logs a warning, recompiles via hipRTC, loads the fresh module and attempts to repair the cached entry (§12). For non-`code` suffixes without `IF_ABSENT`, last writer wins, the same rule publish applies to plugin namespaces (§8.6). |
| `remove` | Not in version 1; appended when a consumer needs it |
| Scope | An opaque handle. Version 1 passes only the process scope. A plan's scope, which lets a plan's `KernelCache` reach the engine (§11.1, step 7), arrives as a parameter of an optional create-execution-context entry point, in the style of `hipdnnEnginePluginExecuteOpGraphWithOverrides`. It is not a separate call made before build, which would leave state between calls and could leak a scope across an error or between concurrent builds. A plugin without that entry point uses the process scope. |
| Namespaces | The backend prefixes `plugins/<plugin name>/` for engine plugins (and `heuristics/<plugin name>/` when heuristic plugins adopt the same callback table). The name is sanitized as for paths. Each plugin manager owns its name registry: a second plugin with the same name gets no table, and that is logged; unloading a plugin removes its name, so a plugin reloaded under eager unloading gets its table again. Suffixes allow lower-case letters, digits, `_`, `-` and `/`, never `..`. |
| Lifetime | The table and its per-plugin context are never freed, and the cache itself is never destroyed, so a plugin that calls its table during process exit, or after a `dlclose` that did not unmap it, never reaches freed memory. Once process exit has begun, or when the plugin manager unloads or clears its plugins (including eager unload), every `get` misses and every `put` is dropped. Reloading the same plugin build revives its context with the same opaque `process_scope`. The backend rotates a separate monotonic instance ID on each activation. This ID isolates L0 entries when a compiler or plugin binary identity is unavailable, subject to the bypass rules in §7.1. The scope pointer is not a key or a generation number. |
| Threading | Every callback is thread-safe and may be called from any thread. Installation and snapshot acquisition are synchronized. An in-flight call and its matching `release` use the same callback table and context even during replacement. The backend never calls into the plugin from inside a callback. |
| Compile once | Within a process, the plugin makes sure one thread compiles a given key. Across processes, each cold process compiles (§8.5). |
| Secure execution | Code stays in memory (§9.3): a `code` entry is never written to L1. |

**Engine revisions.** `hipdnnEnginePluginGetEngineRevisions(engine_id, &selector_revision, &codegen_revision)` is an optional export. The host resolves the symbol at load and queries it lazily at most once per admitted engine on first cache-key need, preserving UED-only lazy engine loading (RFC 0028, [#18098](https://github.com/ROCm/rocm-libraries/pull/18098)); §7.1 defines the two strings. The SDK generates it from an optional container hook. An unknown engine ID returns `NOT_APPLICABLE`, and a plugin or engine that reports nothing falls back to the plugin library's build ID after verifying its load-time `FileStamp` (§7.1). A second new engine attribute, a flag that the engine's code is shape- and layout-generic, allows the shape-free `kernel-cache` key (§7.3); it comes with step 7.

The callback set is part of the plugin contract. Because a v1 plugin keeps loading until the next engine API major version (RFC 0005 §4.6.4), the scope parameter, `IF_ABSENT`, the negative status and the backend-owned buffer with its release context ship in the first version, so the backend never needs a second path for older plugins.

## 12. Failure handling and observability

**Runtime recovery contract.** A failed read is a miss at that tier: continue to the next eligible tier or compute normally. A failed write loses persistence, not a successful result. Do not cache transient errors as negative results. Maintenance calls report failures explicitly. The rules below describe the design; see §13 for implementation scope.

| Failure | Recovery |
|---|---|
| Entry or shard disappears, including during prune | Treat absence as a miss, not corruption. Reads create nothing; a later write can recreate missing directories and entries. Removing files does not invalidate L0 or already loaded modules. |
| Root removed or replaced | A missing user-configured root can be created on a later write subject to placement and permissions. For a prepared automatic relocation (§9.2), bind operations to the validated directory, not just its pathname. If it disappears, changes identity or becomes unsafe, stop using that store and retain L0. Never rebind the pinned Linux handle to a replacement; a new process must validate or create its own root. |
| Low space, `ENOSPC` or `EDQUOT` | Skip the write, clean up any incomplete temp file and keep reads available. Recheck the floor on later writes; retry on subsequent demand when space or quota permits. No permanent latch or backlog of failed writes. By contrast, `EROFS`, `EACCES` or a plugin's `READ_ONLY` disables writes for that store instance (C6); restoring permissions requires a fresh instance. |
| Plugin unavailable at open | Skip that store for 1 s, retry opening on subsequent demand after the interval and double the delay on each failed retry up to 5 min. Success resets the delay. A failed open is not a permanent read-only decision. |
| Network service timeout or disconnect after open | Return an error at the deadline. During C9 back-off skip only that store, without sleeping on the lookup path. Retry on demand after the interval; successful service resets back-off. A timed-out write may have committed; never assume rollback. |
| Cached code fails `hipModuleLoadData` | Warn and bypass the rejected bytes. Compile and load fresh once per request, then attempt `REPLACE` only after a successful load. Keep using the fresh module even if repair fails. If fresh compilation or loading fails, return the normal provider error without another cache retry or negative entry. A later request encountering the same bad bytes follows the same bound, including for read-only sources. |

**Blocked filesystem calls.** File stores use synchronous OS calls. Even probing placement (`statfs`), opening, reading or renaming on a hard-mounted NFS export can block indefinitely. C5 bounds lock waits and C9 covers network service clients; neither interrupts a blocked filesystem syscall. Fallback starts only after the OS returns an error. To isolate a launch, point `HIPDNN_CACHE_DIR` directly at trusted node-local scratch visible inside each container before startup, rather than relying on relocation from an unavailable mount. Avoid shared overrides and unavailable plugin paths; place external compiler caches separately (§10). A shared path is not a cross-rank compile lock (§8.5).

**Observability.**

- Each kind of failure is logged once per process per tier, with the store description, status and, for read, write and merge store failures, the underlying operation and error reported by the store's `failureDetail()`. A store URL is logged and returned with its password and secret query parameters redacted, in logs, `hipdnnBackendGetCacheConfig_ext`, the info call and maintenance reports.
- Tier placement is logged once at info level; a fallback from §9.2 at warning level.
- Per-namespace counters for hits, misses, writes, evictions and failures, for logs and tests, plus stale selection uses and hits per origin (§7.4). The info call (§11.2) returns them, so stale uses are visible without logging, which is off by default. NVIDIA's frontend compiled-plan cache exposes a similar `stats()`.
- A trace switch that logs every hit, miss and write with namespace and digest.
- On a miss, a debug log lists the hash of each key component, so logs from two processes show which component differed (PyTorch Inductor's `debug_lines`).
- A counter of compiles and benchmarks that bypassed the cache, so a consumer that never reaches it is visible. llama.cpp's flash-attention kernels bypassed its cache and paid 2–4 s on every launch.
- A verification mode for CI: compute the value anyway and compare it with the cached entry. A difference means the key is incomplete. JAX and MIGraphX both have one. For code objects the comparison holds within one install prefix (§10.1).
- A user key salt mixed into every key, to separate caches without changing directories.
- A per-namespace minimum cost below which entries are not persisted, so cheap results do not fill the cap.

## 13. Migration

Not yet on `develop`. JIT-compiled code objects come first (§1); every other consumer follows. Order:

1. Cache core, entry framing, SHA-256 in data_sdk, store interface, contract suite with an in-memory reference store, the per-entry file store, placement and the secure-execution rule (§9.2, §9.3), the key builders including canonical graph bytes and the compiler fingerprint, the cache-store plugin C ABI (`CachePluginApi.h` 1.0.0, §8.3) with L1 plugin routing (`HIPDNN_CACHE_STORE_URL`), and the six public C cache plugin-path, backend-discovery and L1 configuration calls plus their `hipdnn_frontend` wrappers (§11.2). Alongside: a census of entry counts and sizes (`hip_mlops` over one model, an autotune sweep, the ingestor graph with the most candidates) that checks the §8.7 defaults.
2. Plugin callback set (§11.3, including `HIPDNN_PLUGIN_CACHE_FLAG_REPLACE`) and the lazy per-engine `hipdnnEnginePluginGetEngineRevisions` export (§7.1), which hipDNN's in-tree plugins implement. The MIOpen and hipBLASLt providers implement the export with their delegated library's identity before step 4 needs it.
3. `hip_mlops` code objects in `plugins/<name>/code`, with hermetic kernels (§10.1), sorted options, and recompile/repair on `hipModuleLoadData` failure. This is the first consumer, and it works on a node-local disk or an L1 cache-store plugin with nothing from step 8.
4. Selection records: autotune rankings and heuristic model results in one `selection` namespace (§7.4), with per-candidate provenance and observation timestamps, additive `model_hash` and `feature_semantics_revision` fields on `engine_prediction.fbs`, the extended write call, and the partial-sweep union merge for distributed tuning. The device key changes to `DeviceKey`.
5. Ingestor winners move onto the callback set, as one record per graph, device, engine, engine revisions and model. `WinnerCacheFile.hpp` and `LineStore.hpp` are removed once no consumer uses them.
6. `HIPDNN_HEUR_CONFIG_PATH`: default location under the cache root (ALMIOPEN-2465).
7. cuDNN kernel-cache API, with dynamic shapes, the exact-shape key (§7.3) and the plan scope (§11.3). Its first real consumers are RFC 0023 engines, the next JIT-compiled code after `hip_mlops`.
8. L2 sources, the maintenance calls (info, clear, publish, merge, export, import, prewarm, prune) and their front ends, the runtime writer, site and shipped sources, and the CI check on shipped entries (§16.2). Steps 4-7 do not wait for it.

Dependencies: every step needs step 1. Steps 3, 5 and 7 need step 2. Steps 4 and 6 need only step 1 and can run alongside steps 2 and 3.

A networked store (§8.3) can follow at any point after step 1 as a cache-store plugin behind its CMake option, with no change to steps 2-8.

**Implementation status.** Steps 1–3, `CachePluginApi.h` (`1.0.0`) with cache-store plugin discovery and L1 routing, and the six public C configuration/discovery/plugin-path calls plus `hipdnn_frontend` wrappers (`hipdnn_data_sdk` 0.3.0, `hipdnn_flatbuffers_sdk` 0.4.0, `hipdnn_plugin_sdk` 1.3.0, `hipdnn_backend` 0.7.0, `hipdnn_frontend` 0.8.0) are open in PR [#17820](https://github.com/ROCm/rocm-libraries/pull/17820), consolidated from the `foundations`, `core`, `keys`, `plugin-callbacks`, `hip-mlops-jit` and L1 `store-plugins` prototype branches. Two follow-on prototype branches remain unmerged ahead of it:

| Artifact / branch | State / tip | Covers |
|---|---|---|
| PR [#17820](https://github.com/ROCm/rocm-libraries/pull/17820) | Open | Steps 1–3 (`foundations`, `core`, `keys`, `plugin-callbacks`, `hip-mlops-jit`), `CachePluginApi.h` 1.0.0 with L1 plugin routing (`HIPDNN_CACHE_STORE_URL`, C9 back-off, local-only namespaces), and the six public C cache plugin-path, backend-discovery and L1 configuration calls + `hipdnn_frontend` wrappers (§8.3, §11.2, §11.3) |
| `…-l2` | `b3c4206` | Step 8 in part: `file://` and plugin L2 sources, runtime writer, six maintenance calls (`Publish`, `Merge`, `Export`, `Import`, `Prewarm`, `Prune`), per-arch shipped entries |
| `…-postgres-store` | `197785f` | `libhipdnn_cache_postgres` cache-store plugin (§8.3) and multi-node Slurm tests (§16.5) |

Decided above but not yet in PR [#17820](https://github.com/ROCm/rocm-libraries/pull/17820) or on the follow-on branches: the `Info` and `Clear` maintenance calls, `hipdnnBackendSetCacheL2Writer_ext`, the Python module and command line, and steps 4-7.

Old `autotune-rankings/` and `ingestor-winners/` directories are not migrated; their entries are already invalidated by every rebuild (§3.1). Documentation tells users they can delete them.

## 14. Known failure modes and how they are closed

| Failure | Source | How this design closes it |
|---|---|---|
| Shared text database corrupted or lost by concurrent multi-node writers | MIOpen [#114](https://github.com/ROCm/MIOpen/issues/114); whole-file rewrite through a fixed temp name | No shared mutable files: entries are written whole and replaced at once (C1, C2). File store: unique temp names and rename. |
| Lock timeouts that throw (`Db lock has failed to lock`) | MIOpen [#124](https://github.com/ROCm/MIOpen/issues/124); the reverted cross-node lock ([#3538](https://github.com/ROCm/rocm-libraries/pull/3538)) | No lock held between calls or waiting on another node (C5) |
| SQLite `database disk image is malformed` and `locking protocol` on NFS and Lustre | MIOpen [#1878](https://github.com/ROCm/MIOpen/issues/1878), [#2214](https://github.com/ROCm/MIOpen/issues/2214); [SQLite WAL documentation](https://www.sqlite.org/wal.html): WAL does not work over a network filesystem | A store on shared media must meet C1, C2 and C6 there; SQLite in WAL mode cannot (§8.8) |
| Kernel cache on NFS makes Find time out | [rocm-libraries#15406](https://github.com/ROCm/rocm-libraries/pull/15406) | Use node-local scratch; single-entry reads avoid a shared database but cannot bound blocked filesystem calls (§12) |
| Cross-node locking merged and reverted | MIOpen [#1612](https://github.com/ROCm/rocm-libraries/pull/1612), [#3538](https://github.com/ROCm/rocm-libraries/pull/3538), [#5401](https://github.com/ROCm/rocm-libraries/pull/5401) | Not needed: C2 holds without locks |
| Freshness tracked with a per-machine clock (`steady_clock` in `.time` files) | MIOpen `RamDb` | No freshness inference; entries are immutable or replaced under the namespace's merge rule, and verified on read (§7.4, §8.2). Per-candidate observation times order competing measurements; revision checks and coverage decide validity. |
| Tuning lost between jobs on clusters | [rocm-libraries#876](https://github.com/ROCm/rocm-libraries/issues/876) | L2 tier and publish step (§8.5, §8.6) |
| Silent fallback when the cache is on network storage | MIOpen [#2092](https://github.com/ROCm/MIOpen/pull/2092); comgr verbose-only message | Logged at warning level (§9.2, §12) |
| Cache errors throw | MIOpen user database and lock paths | C4 and R9 |
| Incomplete keys give wrong results | MIOpen invoker cache (ALMIOPEN-3310, [#16024](https://github.com/ROCm/rocm-libraries/issues/16024)); cuDNN false hits for LayerNorm and RMSNorm backward (9.22 release notes) | Key specified per namespace; full key framed and compared (§8.2); key-completeness tests |
| Unbounded growth | MIOpen, hipDNN `LineStore` | Core size accounting and L1 `prune` (C7, §8.7) |
| `SIGBUS` reading cache entries through `mmap` on NFS | comgr | C4; the file store reads with `read()`, never `mmap` |
| Corrupt entry never repaired | comgr before the current nightly (Appendix A) | The core removes a bad entry from a writable store; the next write replaces it (§8.2) |
| Option order changes the key | comgr (Appendix A) | Options canonicalized |
| Host C++ headers in the compile | comgr default (Appendix A) | Hermetic kernels (§10.1) |
| Default kernel cache data corruption causing segfaults | cuDNN 9.22–9.24 (fixed 9.25.1) | Checksum and full-key check in the core before use (§8.2) |
| Read creates files; read-only directory always misses | hipDNN winner cache | C3; processes read L2 without writing, except the opt-in runtime writer (§8.6) |
| Key contains the device ordinal | hipDNN autotune store | `DeviceKey` |
| File descriptor per shard never closed | hipDNN `LineStore` | Nothing held between calls (C5); the file store opens, reads and closes |
| Temp-file name collision on NFS loads another graph's code | PyTorch [#201688](https://github.com/pytorch/pytorch/issues/201688) | Unique temp names created with `O_EXCL` (§8.8); consumers never load unverified side files (§8.2) |
| Zero-byte or truncated entries served as hits, or kept forever | llama.cpp [#30633](https://github.com/ggml-org/llama.cpp/issues/30633); JAX [#42197](https://github.com/jax-ml/jax/issues/42197) | Framing checks length and checksum; bad entries are removed (§8.2) |
| Cleanup failure after a successful write crashes one rank and hangs the job | Triton [#11512](https://github.com/triton-lang/triton/issues/11512) | After the rename, `put` succeeds; later cleanup failures are only logged (§8.8) |
| Inode exhaustion on GPFS and Lustre | PyTorch [#196993](https://github.com/pytorch/pytorch/issues/196993) | Entry-count cap (§8.7) |
| Cap smaller than the working set: no hits | llama.cpp [#29513](https://github.com/ggml-org/llama.cpp/issues/29513) | Default sized to the working set; oversize entries skipped (§8.7) |
| Directory scan on every write | JAX [#42080](https://github.com/jax-ml/jax/issues/42080) | Incremental usage tracking (§8.7) |
| Ranks compute different keys for the same work and hang | JAX [#40940](https://github.com/jax-ml/jax/issues/40940) | Node-varying attributes excluded from keys (§7.1) |
| Remote-filesystem check treats unknown types as local | LLVM `sys::fs::is_local`: DVS mounts read as local before [llvm/llvm-project#242009](https://github.com/llvm/llvm-project/pull/242009) | hipDNN's own allowlist; unknown types are shared (§9.2) |
| Timings and selected solution stored apart and out of step | Review comment on MIOpen's separate timing and selection caches | One selection record holds both (§7.4) |
| Cached choice kept after its engine changed | MIOpen find-db across library upgrades; review comment on obsolescence | Every candidate's revisions in the record. A change to the chosen engine, or an added applicable engine, is a miss; a change to another swept engine marks an autotune record stale; engines that do not apply to the graph are ignored (§7.4) |
| Hot entries evicted first | FIFO by write time | LRU with throttled last-use refresh on L1 hits, and on L0 hits of entries also in L1 (§8.7) |
| A directory pre-created in a shared `/tmp` serves another user's code | Review of the relocated root (§9.2) | The relocated root is used only if the effective user owns it and group and others cannot write it, checked without following symlinks (§9.2) |
| Many processes each overshoot the cap on their own usage estimate | Review of incremental usage tracking | Usage re-read from the store every 1,000 writes, `maxBytes / 8` written, or 10 minutes (§8.7) |
| Node-local metadata copied into a shared tier | Found in the PostgreSQL run: the fingerprint's file-hash memo reached L2 | Local-only namespaces (§8.5) |

## 15. Risks

- **Plugin ABI.** The callback set becomes part of the plugin contract and needs versioning. Mitigation: optional symbol, versioned struct, absent means disabled.
- **Metadata cost on parallel filesystems (file store).** Every L2 miss is an `open()` on shared storage. Mitigation: directory sharding; a networked store (§8.3) for sites where this matters.
- **Code loaded from shared storage.** Code objects run on the GPU, so whoever can write a store can run code in every process that reads it; JAX documents the same for its cache. The design does not defend against that (§9.3): cache locations are per user by default, shared sources are written only by publish or the opt-in runtime writer (§8.6), and whoever can write them is trusted. A site that needs more must restrict write access to its shared sources.
- **Stale autotune records hold back a changed engine.** An autotune record whose chosen engine did not change is still used when another swept engine changed (§7.4), so if the changed engine is now faster, it is not tried until someone re-tunes. An added applicable engine is a miss, as on `develop`, and model records are never stale. Mitigation: stale uses are counted and returned by the info call; `HIPDNN_CACHE_STALE_SELECTION=reject` makes them misses; a new autotune sweep replaces a stale record through the merge rule, and publish carries it to L2.
- **Plugins and engines without revisions.** Their records fall back to the plugin library's build ID, which changes on every build (§7.1), so they lose all records on every build. Mitigation: hip-kernel-provider reports revisions for its descriptor engines and ASM SDPA from step 2; the MIOpen and hipBLASLt providers add the export, with their delegated library's identity, before step 4; out-of-tree plugins can add it.
- **Dependency approval for a networked store.** A database client library may not be approved for every distribution. Mitigation: `libhipdnn_cache_postgres` is a separate cache-store plugin built only behind `HIPDNN_CACHE_ENABLE_POSTGRES` (§8.3), so `libpq` never enters `libhipdnn_backend` and the default build and every consumer work without it.
- **Plugin stores are code in the process.** A cache-store plugin can hang, crash or misreport its capabilities, and hipDNN cannot stop it (§8.3). Mitigation: plugins come only from plugin directories that secure execution ignores; the core checks framing but cannot authenticate data from an untrusted plugin; the contract suite is a precondition for claiming a capability.
- **Loaded modules are never unloaded.** Modules stay loaded for the life of the process (§11.1), which a plan or captured hipGraph needs, but with one compile per shape (§7.3) a long-lived server that sees many shapes grows GPU and driver memory without bound. This is `develop`'s behaviour today (§3.2). Mitigation, later: a counter of loaded modules and their bytes (§12), and unloading a module once no plan holds it and no captured graph references it.
- **Windows (file store).** A classic replacing move fails while another process has the file open, even when readers open with delete sharing. Mitigation: a POSIX-semantics move (Windows 10 1607 and later); where it is not available, a write over an existing immutable entry counts as success and any other write is a logged miss (§8.8); covered by tests. The POSIX move can still fail for a few milliseconds: with path not found on some hosts, or with a sharing violation while another program, such as an antivirus scanner, has a file open without delete sharing. The store retries both for up to about 0.1 s, with Git for Windows' rename delays, before the write counts as failed.
- **Shared-tier growth.** L2 is never pruned at runtime (§8.7). Mitigation: the prune call and documentation.
- **Multi-node validation needs hardware.** Done so far: 4 nodes with 8 processes each, with a file-store L2 on NFS and PostgreSQL in the five cases of §16.5, and 8 nodes with 4 processes each on PostgreSQL with real `hip_mlops` code (§16.5). Still needed before the status moves past `Planned`: Lustre and GPFS. MIOpen #1612 used a 4-node NFS cluster.
- **Contract gaps.** A store can pass the contract suite and still misbehave on a medium the suite did not cover. Mitigation: run the suite on each supported medium (local disk, NFS, Lustre, Windows) before a store reports `shared_read_safe` or `shared_write_safe` there.

## 16. Test plan

### 16.1 Store contract suite

Runs against every store implementation: the in-memory reference store, the file store, the PostgreSQL store (when `HIPDNN_TEST_POSTGRES_URL` names a server) and every later store, including cache-store plugins, on each medium the store claims (local disk, NFS, Lustre, Windows, and at least four nodes for `shared_write_safe`).

- **C1:** readers during repeated replacement of the same key see whole values or misses.
- **C2:** many processes, and many nodes where claimed, writing the same keys; one written value remains and no writer sees an error.
- **C3:** `get` on a read-only medium and on a missing root creates nothing.
- **C4:** injected I/O errors, full disk and permission denied come back as errors; the process survives.
- **C5:** contend for the local merge lock and verify bounded waiting; no filesystem lock across nodes.
- **C6:** capability flags match the medium.
- **C7:** verify usage before and after pruning. Omit each of `put`, `remove`, `usage` and `prune` in turn from a plugin claiming write access; expect read-only operation and no writes.
- **C8:** an incompatible format reports misses.
- **C9:** a network service that stalls or refuses connections returns within its deadline. With a controlled clock, check skipped calls during back-off, retry and reset on recovery, including failed initial plugin opens and the five-minute cap.

### 16.2 Core

- **Framing:** round trip; truncation; bit flips; wrong magic, namespace, schema version, key or checksum; coexistence of distinct `schemaVersion` values via the address digest; a forced same-address collision; unknown format version or flag bits. Corrupt or same-address mismatched entries (`NAMESPACE_MISMATCH`, `SCHEMA_MISMATCH`, `KEY_MISMATCH`) are misses and are removed from a writable store; intact entries with an unknown format version (`UNSUPPORTED_FORMAT`) or flag bit (`UNSUPPORTED_FLAGS`) are misses and are kept in place.
- **Key completeness:** for each namespace, changing each key component one at a time is a miss, and changing only the ordinal (same SKU) is a hit.
- **Tiers:** an L2 hit is promoted to L1; an entry held only in an extra L2 source is a hit, with no change to consumers or the callback set (R3); an invalid record at one tier falls through to the next; publishing twice changes nothing.
- **Selection records:** each row of the §7.4 table for both origins, including a changed chosen-engine selector or codegen revision, a changed or added candidate, a missing model deployed later, a change to an engine that is not applicable (no effect), the stale case (a miss with `HIPDNN_CACHE_STALE_SELECTION=reject`), the stale list keeping changed candidates at the tail with fresh configs so constrained callers never fail plan build, and a model result never replacing an autotune result with fresh measurements. A hit replays the candidates through each frontend filter, so a filtered-out engine is never returned. Many processes on one node racing narrower and wider sweeps through `merge` always leave the widest, and partial sweeps (disjoint or overlapping) combine into one without being blocked or overwritten by a model record; on a store without `atomic_merge` the test only requires a valid record.
- **Selection merge:** for the three sweeps in §7.4 exercise all six permutations and both parenthesizations, replay duplicates and assert identical canonical bytes, timestamps, coverage, ranking and `Chosen` (A at 2 ms). Shuffle larger sets with a fixed seed and compare to a single per-engine reduction. Include equal timestamps with conflicting status, time or knobs, equal-ranked engines, skewed clocks, all-unswept records, intrinsic failures, stale revisions, tied model predictions and missing coverage. Repeat with a different fixed revision snapshot; check that no stale observation wins and that merging an unswept shard alone produces no selection.
- **Merge and publish:** divergent `selection` sources merged and published serially in shuffled orders under one snapshot give the same destination; `all` writer mode is refused on a store without `shared_write_safe` and `atomic_merge`; `if_absent` from many processes leaves the first entry.
- **Placement:** each filesystem type on the allowlist and a sample of others; a root that does not exist yet; relocation of a shared root to the per-user directory, created 0700; a relocation path that is a symlink, not a directory, owned by another user, or writable by group or others gives L0 only with a warning (allowing `0775` user-private-group ancestors and rootless user-namespace `overflowuid` ancestors on Linux, and benign non-surrogate reparse filter tags on Windows); secure execution ignores environment-named and `HOME`-derived sources while honoring a truthy `HIPDNN_DISABLE_CACHE` kill-switch.
- **Local-only namespaces:** never read from or written to L2, and skipped by every maintenance call, including in a process that never registered them. Simulate two nodes with identical file stamps but different bytes: no `identity/files` reads or writes on shared file L1 even with `HIPDNN_CACHE_SHARED_L1=1`, or on a plugin store. No runtime usage scan or prune on the shared file root.
- **Fault injection:** fail each operation in turn; reads fall through, failed writes preserve successful work, diagnostics are rate-limited and redact encoded credential names. Exercise repeated load failures, fresh-load failure and failed repair (§12); assert at most one fresh compile per request and no replacement before a successful load.
- **Plugin ABI:** round-trip multiple aliases through packed discovery; retain and inspect the first resolver output after a second call inside `merge`; unload and revive a plugin with stable scope but distinct unknown-identity L0 entries. Race callback replacement with lookups and releases, re-enter discovery from logging and race `IF_ABSENT` writers in L0 only.
- **Compiler settings:** change fast math between requests and compare cold, warm and bypassed results under each setting. Change an external header or config at the same path; check no reuse, including modules. Exercise debug and unsafe options through each append variable, including link options.
- **Eviction:** caps respected; pinned budget respected; a recently hit entry outlives an older unused one.
- **Verification mode:** CI runs every namespace with verification on (§12); any difference between a cached and a recomputed value fails the run.
- **Shipped entries:** for each target with shipped entries, CI runs a fixed workload with only the shipped source and fails if a shipped entry misses or differs from a fresh compile. The build and the test use the same install prefix (§10.1).
- **Key hygiene:** the cache root path, pid and ordinal do not change a key; an unclassified option read by a consumer fails.

### 16.3 Default store

For the file store: replacement with open readers on Windows, cleanup of abandoned cache temps while preserving unrelated `.tmp` files, a symlinked root, a missing `TMPDIR`, `EROFS` and `EACCES` after start-up, `link()` publish on NFS and Lustre, and a crash between write and rename. Remove an entry, a shard and a prepared relocated directory; replace the last with a foreign directory or symlink and assert no access. Restore free space after `ENOSPC` or `EDQUOT` and check writes resume. On Linux, exceed `RLIMIT_FSIZE` and check a failed write rather than `SIGXFSZ`. Distinguish returned NFS errors from a blocked mount; exercise the latter only in an isolated process with an external watchdog.

### 16.4 cuDNN parity

`revision()` increments on insert and not on lookup; `size()`; JSON round trip into a new cache; foreign or stale JSON entries dropped; behaviour of `set_dynamic_shape_enabled` and `set_kernel_cache` compared with cudnn-frontend.

### 16.5 Multi-node results

Prototype results from the unmerged branches in §13, not PR #17820. Two runs on a Slurm cluster, each with PostgreSQL 17 in Docker on the first node and every process starting with an empty node-local L1. Neither is in CI; the driver for the first is `backend/tests/cache/multinode/run_multinode.sh` on the `l2` branch.

**Store behaviour, synthetic entries.** 4 nodes with 8 processes each, in five cases:

| Case | Result |
|---|---|
| Entries written on one node are read on every other node | 6,400 L2 writes; 204,800 L2 hits into fresh L1s, then 204,800 L1 hits; no misses or wrong values |
| All 32 processes write the same write-once keys and merge the same records at once | Every key holds one whole value; every record ends at the widest sweep; no damaged entries and no write or merge failures |
| PostgreSQL stopped for 15 s while every process keeps writing | Every write stored in L1; slowest call 83 ms against a 3 s limit; 3,680 L2 writes failed during the outage and 687 succeeded after the restart |
| Each node publishes into an NFS staging directory, one merge writes the NFS L2, read while rewritten | 6,400 entries staged and merged; no misses, damaged or torn reads; 1,919 records read mid-rewrite; a second publish added nothing |

**Real JIT code.** 8 nodes, each with three MI210 (gfx90a), 4 processes per node. Each process ran the nine `hip_mlops` integration bundles of hip-kernel-provider (9,186 tests, 4,525 distinct code objects, 54 MB), with comgr's cache off. All tests passed in every phase.

| Phase | Processes | Compiles | L2 hits | L2 writes | Wall per process (median) |
|---|---|---|---|---|---|
| Populate: one process, runtime writer | 1 | 4,525 | 0 | 4,525 | 2,738 s |
| Fan-out: read PostgreSQL | 32 | 0 | 144,800 | 0 | 823 s |
| Lockstep: empty PostgreSQL, every process writes at once | 32 | 139,232 | 5,568 | 4,525 | 2,754 s |
| Outage: fan-out with PostgreSQL stopped for 73 s | 32 | 3,009 | 141,791 | 0 | 854 s |

- A process with a shared tier compiled nothing and finished 3.3× faster than a cold one; the difference, about 32 minutes per process, is JIT compilation. On one MI210 workstation the same sweep took 1,178 s cold and 351 s from L1.
- PostgreSQL served about 145,000 reads in 15 minutes with no errors, and held the 54 MB of code objects in 29 MB of table and index.
- The lockstep phase is the limit described in §8.5: 3.8 % of lookups hit, and the store ended with exactly one entry per key, with no conflicts or deadlocks. Writing cost nothing measurable: 2,754 s against 2,738 s for one cold process.
- During the outage, processes compiled locally and returned to L2 hits after the restart; compiles and hits add up to 32 × 4,525, and the outage cost about 31 s per process.
- An earlier single-node run against PostgreSQL found the compiler fingerprint's node-local file-hash memo in the shared store, which led to local-only namespaces (§8.5); this run is after that fix.

## 17. Design decisions

Each question raised in review has a proposed decision, so implementation can start without waiting on an open question. The decisions are not final: any of them can change through review of this RFC or of an implementation PR, and this table is updated when one does. The table keeps the old IDs so earlier comments still map. The census in §13 step 1 checks the §8.7 defaults, and API names are proposals (§11).

| ID | Question | Decision |
|---|---|---|
| OQ-1 | Storage technology for L1 and L2 | Per-entry files for both (§8.8), two levels of shard directories. Not chosen: SQLite for L1, a packed L2 per generation (except possibly for shipped entries), a storage-helper process. |
| OQ-2 | Digest, checksum and content hash | SHA-256 for all three, full 256-bit digest, one ungated implementation in data_sdk (§8.2). |
| OQ-3 | Are kernel caches persisted? | No. The default kernel cache and application `KernelCache` objects are memory-only, as in cuDNN; code bytes persist through `plugins/<name>/code` (§11.1). |
| OQ-4 | Global build stamp in keys? | No. Each namespace keys on its own code identities: engine revisions, compiler fingerprint, source hash, model entries (§7.1, §7.3). Code keys also carry the owning plugin's version and build ID. Unknown binary identity means memory-only unless §7.1 requires bypass. |
| OQ-5 | Runtime writes to L2 | Publish call by default; opt-in runtime writer, `this-process` or `all`, named by the application, never inferred; `all` only on a store with `shared_write_safe` and `atomic_merge` (§8.6). Maintenance is API-first; the Python module and the optional `hipdnn-cache` command line wrap the calls (§11.2). Identical ranks that start together gain little; a pre-warm step covers them (§8.5). |
| OQ-6 | L1 caps, pinned budget, order | Default caps: 10 GiB and 1,000,000 entries on any filesystem, sized not to limit a normal workload; pinned reserve min(25 %, 128 MiB) for records; one budget for all namespaces; LRU with throttled refresh from L1 and L0 hits; usage re-read every 1,000 writes, 10 minutes or 1/8 of the byte cap written; L0 caps of 1 GiB and 1,000,000 entries; no runtime cap on L2. Every memory and disk limit is configurable from the environment, so a site short of memory or disk lowers them (§8.7, §11.2). |
| OQ-7 | L1 on shared storage | hipDNN's own filesystem allowlist; unknown types are shared. A shared root moves L1 to a per-user node-local directory; only step 8 makes the original root an L2 and publish target. `HIPDNN_CACHE_SHARED_L1=1` keeps it, with a warning (§9.2). |
| OQ-8 | Host standard headers in JIT kernels | Hermetic kernels, enforced by a provider test; a kernel with untracked inputs bypasses caching (§10.1). |
| OQ-9 | Entry counts and sizes | Limits set from known sizes (§5.2, §8.7); the §13 step 1 census checks the defaults before the first consumer ships (step 3). Winner records do not store a second copy of the graph; the key holds it. |
| OQ-10 | External caches (comgr, MIOpen, hipBLASLt) | Document and check, never steer; the info call lists them; comgr defects to be filed; the embedded `DT_RUNPATH` is [ROCm/llvm-project#5813](https://github.com/ROCm/llvm-project/issues/5813) (§10.1). |
| OQ-11 | L2 control, order, site and shipped sources, secure execution | `HIPDNN_CACHE_L2` store-URL list; first verified hit wins; site file under `etc/hipdnn`; shipped entries read last by default; `getSecureEnv` (§11.2, §9.3). |
| OQ-12 | Configuration scope | Process-wide; mutating `hipdnnSetCachePluginPaths_ext` or `hipdnnBackendSetCacheConfig_ext` while any `hipdnnHandle_t` is active returns `HIPDNN_STATUS_NOT_SUPPORTED`; two-state `HIPDNN_DISABLE_CACHE` (`getEnv`, honored under `AT_SECURE`) ranks above `HIPDNN_CACHE_STORE_URL`, then `HIPDNN_CACHE_DIR`, then programmatic API; resolved per lookup; L0 keyed by store (§11.2, §9.3). |
| OQ-13 | Plugin callback ABI | Versioned struct with `struct_size` first and `user_data`; `get` returns a backend-owned buffer with a release context, and a distinct negative-hit status; atomic `IF_ABSENT` put, explicit `REPLACE` (`0x4U`, `HIPDNN_PLUGIN_CACHE_FLAG_REPLACE`) so consumers such as `hip_mlops` can recompile and repair a cached code object rejected by `hipModuleLoadData`, else last writer wins for record suffixes; opaque scope, with the plan scope passed to an optional create-execution-context entry point; `plugins/<name>/` prefix, with the name registry in the plugin manager; tables never freed, inert after exit or unload, and unknown-identity memory-only contexts isolated by monotonic instance IDs; lazy per-engine `hipdnnEnginePluginGetEngineRevisions` export (queried at most once per admitted engine on first cache-key need, with load-time `FileStamp` verification for build-ID fallbacks); shape-generic attribute with step 7 (§11.3). |
| OQ-14 | Trust model | Protect against accidents, not other users: verified entries, per-user 0700 locations, records checked on read, secure execution reads only administrator and shipped sources (while still honoring `HIPDNN_DISABLE_CACHE` via `getEnv`). The relocated root, which hipDNN chooses in a shared directory, must be owned by the user and private; directories the user names are not checked. No signing (§9.3). |
| OQ-15 | RFC 0023 I4 code-object cache | Modules stay loaded for the process; compile-once is in-process; compiler fingerprint hashes the loaded libraries; `kernel-cache` key holds the exact shape unless the engine declares shape-generic code (§7.3, §11.1, §11.3). |
| OQ-16 | Stores besides the file store | Versioned C ABI `CachePluginApi.h` (`1.0.0`, shipped in PR [#17820](https://github.com/ROCm/rocm-libraries/pull/17820) alongside steps 1–3): `hipdnnCachePluginOpen(options, table)` with `HIPDNN_CACHE_PLUGIN_OPEN_FLAG_WRITABLE`, `struct_size` + `*_V1_SIZE` on `OpenOptions`, `Address`, `Value`, `Usage`, `PruneTarget`, `PruneResult` and `Table`, 4-arg `prune(..., result, remaining)`, and `;`-separated dir/file entries in `HIPDNN_CACHE_PLUGIN_DIR`. `libhipdnn_cache_postgres` builds as a separate plugin behind `HIPDNN_CACHE_ENABLE_POSTGRES` (Linux only for now), keeping `libpq` out of `libhipdnn_backend` and letting users supply stores for L1 (`HIPDNN_CACHE_STORE_URL`, `hipdnnBackendSetCacheConfig_ext`) or L2 without rebuilding hipDNN (§8.3, R17). |
| OQ-17 | Several values per key? | No. One value per key; selection keys on graph, device, metric, effective policy order and shortlist with a merge rule (§7.4); `kernel-cache` puts every baked value in the key. |
| OQ-18 | Less specific target IDs | Exact match only; shipped code objects are built per full target ID (§7.2). |
| OQ-19 | Selection key, filters and staleness | Key adds the ranking metric, effective policy order and engine shortlist. A hit replays buildable candidates through the frontend's filters, and stale autotune hits keep changed candidates at the tail with fresh configs. Per-candidate provenance (selector and codegen revisions, model entries) replaces the library revision and the single model hash; rules depend on the origin and only the graph's applicable engines count. Model records are never stale; an uncovered applicable engine is a miss for both origins (§7.4). |
| OQ-20 | Compression | Not in v1. A later frame flag, applied by the core; unknown flag bits on an intact frame are non-destructive misses (never deleted or overwritten by an older build), so an older build can share a store with a newer one (§8.2). |
| OQ-21 | Public C payloads | `structSize` first in every public struct (`hipdnnCacheConfig_ext_t` with `HAS_*` presence flags and `NOT_SUPPORTED` on unknown flags, `hipdnnEffectiveCacheConfig_ext_t`, `hipdnnCacheBackendInfo_ext_t`, and step 8's `hipdnnCacheReport_ext_t`); smaller than `*_V1_SIZE` is `BAD_PARAM`; output `structSize` clamped to `min(callerSize, sizeof(*out))` with two-call size-query + fill for strings; `hipdnn_frontend` C++ wrappers in `Cache.hpp` and `PluginPaths.hpp`. Step 8's multi-location info call fills a byte buffer (§11.2). |
| OQ-22 | Code objects that differ only by install prefix | Keys do not name the prefix; byte comparisons (verification, publish conflicts, shipped-entry CI) hold within one prefix; no ELF-aware comparison; debug, relocatable, temp-producing or externally dependent compiles bypass all hipDNN code caches (§7.1, §10.1). |
| OQ-23 | Distributed tuning | Disjoint keys need nothing new; opt-in partial sweeps of one graph (disjoint or overlapping) merge per engine by observation time with deterministic ties under a fixed revision snapshot. Fresh observations outrank model records; incomplete coverage is a miss (§7.4). |
| OQ-24 | cuDNN `KernelCache` details | Target cuDNN 9.27's `KernelCache` surface; new attributes at 1101-1104; cuDNN's attribute semantics kept; default kernel cache has its own per-device LRU honoring `HIPDNN_KERNEL_CACHE_SIZE_MB` (`0` = no inserts, `< 0` = unlimited) and shares code buffers in memory while embedding bytes in JSON; independent of override shapes, which never look up the cache; the shim reads `CUDNN_*` variables, `HIPDNN_*` winning (§11.1). |
## Appendix A: Measurements

Measured on one node: gfx90a, `/home` on NFSv4, `/tmp` on local NVMe. Nightly wheel `rocm[libraries,devel,device-gfx90a]==10.3.0a20261125` (comgr 3.5.0, hipRTC 7.18). The harness compiled `hip_mlops` kernels the way `compilation::Program` does: embedded source, every kernel header passed, the same `-D` defines. Median of 7 fresh processes; time inside `hiprtcCompileProgram`, in ms.

| Kernel | Cache off | Miss, local | Hit, local | Miss, NFS | Hit, NFS |
|---|---|---|---|---|---|
| `RMSNormFwd.cpp` | 173.8 | 180.4 | 19.8 | 193.7 | 20.7 |
| `LayernormFwd.cpp` | 179.5 | 190.7 | 18.7 | 198.2 | 20.6 |

- Code object: 6,000 bytes for RMSNorm. Each compile stores two comgr entries.
- Sixteen RMSNorm hidden sizes: 3.02 s cold, 0.32 s warm, 32 entries, 169 KB.
- A hit spends about 18 ms in comgr's source-compile action, because preprocessing runs on every hit, 0.6 ms linking and 0.3 ms in file I/O.
- 8, 32 and 64 processes on one local or NFS directory: all succeeded, one identical binary, two entries. Processes that start cold together each compile.
- Default cache with `$HOME` on NFS: disabled; the message appears only with `AMD_COMGR_EMIT_VERBOSE_LOGS=1`.
- Corrupt entries: recompiled and repaired on the nightly. ROCm 7.14 and the 2026-10-26 build recompiled but never repaired; ROCm 7.1.0 did not cache hipRTC's compile step at all.
- Shuffled `-D` order: full miss, identical binary.
- Standard library used by a probe including `<type_traits>`: host libstdc++ by default and with `AMD_COMGR_USE_EMBEDDED_LIBCXX=force`; embedded libc++ only with `force` plus `-nostdinc++`, which gave a byte-identical RMSNorm binary.

## Appendix B: MIOpen caching history

| Date | Source | What happened | Response |
|---|---|---|---|
| 2019 | [MIOpen#114](https://github.com/ROCm/MIOpen/issues/114) | Multi-node job with the find-db on shared storage: write errors and abort; on GPFS from 4 nodes up | Advice to keep databases on local volumes; per-rank `MIOPEN_USER_DB_PATH` |
| 2019 | [MIOpen#124](https://github.com/ROCm/MIOpen/issues/124) | `Db lock has failed to lock` with `mpirun -np 2` | Lock files moved |
| 2022 | [MIOpen#1878](https://github.com/ROCm/MIOpen/issues/1878) | SQLite kernel cache on NFS home: `database disk image is malformed` | Correctness only guaranteed on local volumes; per-process caches lose kernel sharing |
| 2023 | [MIOpen#2214](https://github.com/ROCm/MIOpen/issues/2214) | `locking protocol` from `PRAGMA journal_mode=WAL` on Lustre | Closed without a fix |
| 2023 | [MIOpen#2092](https://github.com/ROCm/MIOpen/pull/2092) | Default user paths move to `$TMP` on recognised network filesystems | Silent |
| 2024– | [rocm-libraries#876](https://github.com/ROCm/rocm-libraries/issues/876) | Per-job caches: 545 min cold against 110 min warm per 5k steps, every job | Open |
| 2025 | [#1612](https://github.com/ROCm/rocm-libraries/pull/1612), [#3538](https://github.com/ROCm/rocm-libraries/pull/3538) | Hard-link cross-node lock merged, then reverted after a field failure | Redesign [#5401](https://github.com/ROCm/rocm-libraries/pull/5401) closed as stale |
| 2026 | [#15406](https://github.com/ROCm/rocm-libraries/pull/15406) | Find: 19 s with the kernel cache on tmpfs, 150 s timeout on NFS, about 80 s on Lustre; the find-db on NFS was fine | Warning only, open |
| 2026 | [#11933](https://github.com/ROCm/rocm-libraries/pull/11933), [#15112](https://github.com/ROCm/rocm-libraries/pull/15112), [#15155](https://github.com/ROCm/rocm-libraries/pull/15155) | Kernel database I/O reduced | No NFS measurements |

MIOpen's current design: an SQLite kernel cache in WAL mode (`src/binary_cache.cpp`, `src/sqlite_db.cpp`), text find-db and perf-db held in memory and rewritten whole (`src/ramdb.cpp`, `src/db.cpp`), node-local `fcntl` lock files under `$TMP` (`src/lock_file.cpp`), filesystem detection by `statfs` magic number (`src/filesystem_checker.cpp`), and a read-only system tier that AMD ships per architecture. Lookups check the user tier first. Cache errors throw.

## Appendix C: cuDNN cache surface

Sources: [Dynamic Shapes and Kernel Cache](https://docs.nvidia.com/deeplearning/cudnn/latest/utilities/dynamic-kernel-cache.html), [backend graph library reference](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html), [backend release notes](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/release-notes.html), and the cudnn-frontend repository's `docs/developer/graph-api.mdx` ("Using the Default Kernel Cache or a Custom Kernel Cache").

- **Library.** No cache directory and no on-disk persistence.
  - Default kernel cache (9.22 and later): in memory, one per CUDA device by ordinal, LRU. `CUDNN_ENABLE_DEFAULT_KERNEL_CACHE=0` turns it off; `CUDNN_KERNEL_CACHE_SIZE_MB` sets the cap (default 100, `0` means no inserts, negative means unlimited). It is used when no `KernelCache` is set on the graph.
  - Keys: topology based when dynamic shapes are on. Without dynamic shapes, only C1K1 convolution, LayerNorm, InstanceNorm, SGBN BatchNorm and Tensor-IR engines are cached, because their keys encode problem structure.
  - Application-owned `KernelCache`: no size limit, persisted by the application through `CUDNN_ATTR_KERNEL_CACHE_JSON_REPRESENTATION` (9.10 and later); `revision()` and `size()` from 9.27; internally synchronized.
  - Known issues: a data corruption in the default cache that could segfault (9.22–9.24, fixed in 9.25.1); false cache hits for LayerNorm and RMSNorm backward.
- **Python frontend (open-source kernels only).** Directory controls exist for NVIDIA's own runtime-compiled kernels: `CUDNN_FRONTEND_COMPILED_CACHE` (default `$XDG_CACHE_HOME/cudnn_frontend/compiled_plans`, 4 GiB cap, `set_cache_dir()`), `CUDNN_FRONTEND_GEMM_KERNEL_CACHE`, `TVM_FFI_CACHE_DIR`, `FLEX_ATTENTION_CUTE_DSL_CACHE_DIR`. The compiled-plan cache keys a directory per environment (frontend version, source digest, driver, device name, compute capability, SM count, L2 size), stores the full key with each entry, writes by temp file and rename, and treats every failure as a miss. Its documentation advises a job-local directory for CI.

## Appendix D: Prior art

Source read at pinned commits on 2026-11-24 and 2026-11-25: ROCm/hrx-system (Loom) `5fbb30ba847f`, ggml-org/llama.cpp `5917b39ff7b5`, triton-lang/triton `b96b9571fb3e`, pytorch/pytorch `a35fc9b7771b`, jax-ml/jax `73df676`, mozilla/sccache `1c7b8fc`, ROCm/AMDMIGraphX `00262ad`. The CUDA driver cache is described from NVIDIA's documentation.

| Project | Persistent kernel cache | Store abstraction | Write; full key in entry / checksum | Shared or network filesystem; eviction |
|---|---|---|---|---|
| Loom (hrx-system) | None; in memory only. `loomc` leaves persistence to the application. | None | Full key / checksum: in memory, compares full key bytes | Eviction: operator-triggered trim |
| llama.cpp | OpenCL program binaries only (since 2026-07); other backends rely on driver caches; HIP is ahead-of-time only | None | Temp `.tmp.<pid>` and rename. Full key / checksum: no / no | Not handled. Eviction: none |
| Triton | Yes | `CacheManager` (returns paths), `RemoteCacheBackend` (Redis) | Temp directory and `os.replace`; multi-file entries with a manifest. Full key / checksum: no / no | Open races on Lustre and DFS ([#11512](https://github.com/triton-lang/triton/issues/11512)). Eviction: none locally |
| PyTorch Inductor | Yes, several caches | `RemoteCacheBackend`, bytes in and out; the local file store uses the same interface | `.pid.tid.tmp` and rename. Full key / checksum: partly | Wrong code from temp-name collisions on NFS ([#201688](https://github.com/pytorch/pytorch/issues/201688)); inode exhaustion on GPFS and Lustre ([#196993](https://github.com/pytorch/pytorch/issues/196993)). Eviction: none |
| JAX | Yes | `CacheInterface`: `get` and `put` only | Direct write (atomic write [#42198](https://github.com/jax-ml/jax/issues/42198) still open). Full key / checksum: no / no | Documentation requires a shared filesystem; only rank 0 writes. Eviction: optional LRU; scans the directory on every write ([#42080](https://github.com/jax-ml/jax/issues/42080)) |
| sccache | Yes (build outputs) | `CacheStorage` trait: local disk, S3, GCS, Redis and others; read-only wrapper; multi-level chain | `NamedTempFile` and rename. Full key / checksum: no / zip CRC | Local disk cannot be shared ([#944](https://github.com/mozilla/sccache/issues/944)); Redis or S3 instead. Eviction: local LRU, 10 GiB default; remote stores rely on TTLs |
| CUDA driver | Yes (`~/.nv/ComputeCache`) | – | One central index file with `fcntl` locks. Full key / checksum: – | Slow on NFS per NVIDIA's documentation; a third-party trace shows a hang on NFS locks. Eviction: 1 GiB default, 4 GiB maximum |
| MIGraphX | Yes | Backend concept: `load` must not throw; full key checked when entries are addressed by hash | Random-suffix temp and rename, or SQLite. Full key / checksum: yes / – | SQLite with a 5 s busy timeout as the only cross-process handling. Eviction: none |

- Of the projects in this table, only MIGraphX stores the full key in each entry and checks it on read, as §8.2 does; outside it, NVIDIA's frontend compiled-plan cache and comgr's cache do the same (§7.1). The projects in the table without this check each have bugs where a corrupt or foreign entry was served as a hit.
- Only sccache has a general pluggable store with read-only tiers. PyTorch's bytes-in, bytes-out backend serves local files and Redis through one interface. Triton's `CacheManager` returns file paths, which forces every backend to write local files; its "file vanished" failures happen there.
- The patterns that work on shared storage are the ones in §8: a read-only shared tier filled by an explicit step (sccache's read-only wrapper, JAX's rank-0 writes, MIGraphX's system tier) and per-entry files replaced by rename. Caches where every process writes the shared directory (sccache local disk, Triton, the CUDA driver index) are the ones that break.
- Triton creates a directory on every lookup, and JAX and sccache write access times on every hit, so none can run on a read-only medium (C3).
- None of them has a working multi-node write path to shared storage or eviction on a shared tier.
