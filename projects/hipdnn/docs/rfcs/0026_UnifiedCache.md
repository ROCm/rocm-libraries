# RFC 0026: hipDNN unified cache

- Contributors: Brock Hargreaves, Adam Dickin, Chris Miserva
- **Status**: Planned
- **Status notes**: Proposed. Every open question now has a proposed decision (§17), so the design is complete enough to start implementing; any decision can still change in review or when implementation shows it is wrong. No unified cache, plugin cache callback set, or cuDNN-compatible kernel cache exists. The per-consumer caches described in §3 are on `develop` today. Tracking: ALMIOPEN-1870 (epic), ALMIOPEN-3470 (this RFC).
- **Last verified**: 2026-11-25 against `develop` (`73045008a15`)
- **Related**: [RFC 0009: Execution plan serialization](./0009_CompiledPlanSerialization.md), [RFC 0012: cuDNN shim](./0012_CuDNN_Shim.md), [RFC 0013: Autotuning](./0013_Autotune.md), RFC 0023: Runtime kernel compilation (draft, [#14574](https://github.com/ROCm/rocm-libraries/pull/14574))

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

The cache has three tiers: an in-process memo (L0), a node-local writable tier (L1), and a shared tier (L2) that processes read and do not write, except for an opt-in runtime writer; it is filled by an explicit publish or pre-warm step or by that writer (§8.6). Each tier exists for a different reason (§8.5). Every tier below the in-process memo is a store behind one interface with a written contract (§8.3, §8.4): whole-entry reads, safe concurrent writes, no locks held between calls, read-only operation, bounded calls, never fatal. The core frames and verifies every entry itself, so the storage technology can change without touching consumers, plugins or the public API. hipDNN can add more stores later, such as a networked database that every node writes during a run, without changing consumers, the plugin callback set or the public API (R3, §8.3).

hipDNN ships one store: one immutable file per entry, written with an atomic rename and read without `mmap` (§8.8). It takes no file locks on shared storage, which is what lets the cache work on network and distributed filesystems, where MIOpen's and comgr's caches either fail or turn themselves off (§9, Appendix B). Engine selection keeps one record per graph and device, from autotuning or a heuristic model, with its origin and the engine revisions it depends on. A record whose chosen engine has changed is never used, and a record written before other engines changed is used but flagged as stale (§7.4).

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

## 5. Consumers and data classes

### 5.1 Consumers

| Consumer | Runs in | Stores | Namespace owner |
|---|---|---|---|
| Engine selection | Autotune sweeps (frontend runs, backend stores); heuristic policies and heuristic plugins (model predictions) | One selection record per graph and device: per-engine timings or scores, ranking, chosen engine config with its knobs, origin (§7.4) | Backend |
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

Not yet built.

- **Backend.** Owns the unified cache: configuration, entry framing, tiers and the built-in stores. It is the only component that the frontend, the heuristic policies and every plugin all reach.
- **Frontend.** Never touches cache files. It forwards autotune results and the cuDNN `KernelCache` object to the backend, as autotune already does today.
- **Plugins.** Receive a cache callback set from the backend, the same way they receive the logging callback (`hipdnnPluginSetLoggingCallback`, `plugin_sdk/.../PluginApi.h:146`). A plugin that does not export the setter does not use the cache. A backend that does not provide callbacks leaves plugin caching off; neither case is an error.
- **Stores.** Every tier below the in-process memo is a store behind one interface (§8.3). The file store and any later store, such as a networked one, implement it; the core places each store only in the tiers its capabilities allow (§8.5, §9.2).
- **data_sdk / plugin_sdk.** Shared code only: key builders and entry framing. No global state. The store interface stays inside the backend (§8.3). `CacheRoot.hpp` stays as the root resolver for file-based stores; `LineStore.hpp` is retired with its consumers (§13).

## 7. Keys

Not yet built.

### 7.1 Key builders

The core never interprets keys. Consumers combine shared builders:

| Builder | Exists | Contents |
|---|---|---|
| `GraphContentKey` | Yes (`flatbuffers_sdk`) | Hash of graph content; `(cache_ignore)` fields skipped; tensor UIDs folded to position. To add: canonical key bytes, below |
| Shape-free graph key | No | Canonical graph bytes without dims and strides, for engines that declare shape-generic code (§7.3). cuDNN's `graph.key()` does the same when dynamic shapes are on (ALMIOPEN-2523). |
| `DeviceKey` | Yes (`plugin_sdk/ingestor/DeviceKey.hpp`) | GPU SKU and configuration; no ordinal. To add: compute partition mode (PyTorch's ROCm key includes `xcc_count`, Appendix D). Moves to data_sdk so the backend can use it. |
| Target ID | No | Full `gcnArchName` including feature flags |
| Compiler fingerprint | No | SHA-256 over the loaded comgr and hipRTC libraries and the device-library bitcode, computed once per process. Each file's hash is memoized in L1 by file identity (device, inode, size, mtime), because hashing comgr takes 0.57 s. |
| Engine revision | No | Per engine. The revision ID the plugin reports for the engine (§11.3), for example a hash of that engine's source files. A plugin that reports none falls back to the plugin library's ELF build ID, else its SHA-256, memoized like the compiler fingerprint. The plugin version string, which contains the git hash, is compiled into every plugin library (`dnn-providers/cmake/VersionUtils.cmake`), so the fallback changes on every commit and invalidates all of that plugin's records on every build, as §3.1 describes for today's stores. hipDNN's in-tree plugins report per-engine revisions from §13 step 2, so only engines whose sources changed lose their records. |
| Library revision | No | SHA-256 over the sorted (engine ID, engine revision) pairs of every loaded engine. It changes when any engine changes or the set of engines changes. |
| Model hash | Partly (ingestor) | Hash of the heuristic model file a result came from |

**Canonical key bytes.** A key is the bytes the core frames and compares (§8.2), not a hash of them. `GraphContentKey` gains a byte form: the same walk that feeds its FNV-1a `Hasher` writes each folded value, length-prefixed, into a buffer instead. The byte form has the same `(cache_ignore)` and UID rules as the hash, contains no tensor names, raw UIDs or per-finalize UUIDs, and two logically equal graphs from different processes give the same bytes. Consumers put these bytes in their keys, never the 64-bit hash and never the retained flatbuffer. Plugin keys arrive as raw bytes through §11.3; the plugin SDK provides the same builders, and the core checks only that a plugin key starts with the namespace's key-schema tag.

The core frames every value with its full key material and compares it on read (§8.2). A hash collision or foreign data is then a miss, never a wrong hit. NVIDIA's frontend compiled-plan cache and comgr's cache both do this.

Rules for every key, taken from failures in other projects (Appendix D):

- Each field is framed with its length, and the key starts with a versioned tag for the namespace's key schema, so two different field lists cannot produce the same bytes.
- Each namespace keeps one registry of the options and environment variables that can change a result. A test fails if a consumer reads an option that the registry does not classify as either part of the key or irrelevant.
- The cache's own path and process-local values (pointers, pids, ordinals) never enter a key.
- Attributes that vary between nodes of the same SKU, such as interconnect topology, never enter a key. Ranks that compute different keys for the same work miss each other's entries; in JAX this hung a job.
- If an identity cannot be computed (no build ID and the file cannot be read), the namespaces that depend on it run memory-only (L0) instead of persisting entries that could be wrong after an upgrade. MIGraphX does the same.
- No global build stamp enters any key. Each namespace's key carries the code identities that can change its result (§7.3), so entries survive rebuilds that do not change those identities, and shipped entries (R15) serve every build with the same identities. Changing a record's format bumps the namespace's schema version.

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
| `selection` | Canonical graph bytes, `DeviceKey` | Record rules in §7.4: a changed revision of the chosen engine is a miss; a changed library revision marks the record stale |
| `heuristics/<policy>` | Defined by the policy, with the model hash | Model hash or policy schema version |
| `plugins/<name>/winners` | Canonical graph bytes, `DeviceKey`, engine ID, engine revision, model hash | Any key component changing; records for old revisions are never read again and age out of L1 (§8.7). The existing coverage check rejects a record that misses kernels. |
| `plugins/<name>/tuning` | Defined by the plugin, with the engine revision | Any key component changing, or plugin schema version |
| `plugins/<name>/code` | Target ID, compiler fingerprint, canonicalized options (sorted, duplicates removed), SHA-256 of the full source and every header, symbol | Any key component changing |
| `kernel-cache` (§11.1) | Canonical graph bytes (with dims and strides), engine config, engine revision, target ID, compiler fingerprint. The shape-free graph key replaces the graph bytes only for an engine config whose engine declares its code shape- and layout-generic (§11.3). | Any key component changing |

Every engine today compiles shapes and layouts into its code (§3.3; `KernelCompileOptions.hpp`), so no engine declares shape-generic code and every `kernel-cache` key holds the exact shape. An NCHW and an NHWC graph with the same topology never share an entry.

### 7.4 Selection records and staleness

Engine selection keeps one record per graph and device, whichever way it was produced. MIOpen kept the timings and the chosen solution in separate caches, and they could disagree; here they are one record, at the cost of a larger value.

| Field | Contents |
|---|---|
| Origin | `autotune`, or `model:<policy>` for a heuristic prediction |
| Candidates | Engine config, engine revision and measured time (autotune) or score (model), in rank order |
| Chosen | The selected engine config with its knobs |
| Swept set | For autotune, the engine IDs the sweep covered |
| Library revision | At the time the record was written (§7.1) |
| Model hash | For a model origin |
| Written at | Wall-clock time of the write, used only to break ties in the merge rule |

**Valid and stale records.** "Live" means the engines and model loaded in the process. For the merge and publish maintenance calls (§11.2) run outside a workload, it means the engines and model of the hipDNN installation that runs them; the calls load its plugins the same way the backend does.

- A record is **invalid** if its chosen engine is not live, if that engine's live revision differs from the record, or if it has a model origin and its model hash differs from the live model. An invalid record is a miss at its tier, and the lookup continues to the next tier. A changed engine may no longer support the configuration, so an invalid record is never used as a hint.
- A valid record is **stale** if its library revision differs from the live one, or if, for an autotune record, its swept set does not include every live candidate. An engine was added, removed or changed, so a better choice may exist. A stale record is used, and each stale use is counted and logged once per process at info level (§12).

This changes today's behaviour. Today `policyFinalize` rejects a ranking that does not cover every live candidate during ordinary selection (`REJECT_UNSAMPLED`, `ConfigBuiltIn.cpp:589-624` and `:967-968`), so adding an engine sends every graph back to the heuristic. Here the previous choice is kept until someone re-tunes. `HIPDNN_CACHE_STALE_SELECTION=reject` (§11.2) restores today's behaviour by treating stale records as misses.

An autotune sweep (`Graph::autotuneExhaustiveSweep()`) never reads the cache: it always measures and then writes its record through the merge rule.

Caching model results is worthwhile because a lookup is cheaper than the model: an L1 hit cost 0.29 ms per kernel in the demo, against about 2 ms for a LightGBM prediction. A policy whose prediction is cheaper than an L0 lookup sets the namespace's minimum cost (§12) and is not persisted.

**Merge rule.** When a new record meets an existing one for the same key, the first rule that applies decides:

1. A valid record replaces an invalid one, and an invalid record never replaces a valid one. Two invalid records go on to the rules below.
2. An autotune record replaces a model record.
3. A model record never replaces a valid autotune record.
4. Between two autotune records, one whose swept set strictly contains the other's wins. Otherwise the one whose library revision is live wins. Otherwise the later write wins.
5. Between two model records, the later write wins.

The core applies the rule through the store's `merge` operation (§8.3), which reads the existing entry, applies the rule and writes the result as one step. The file store does this on L1 under a node-local lock with a bounded wait (C5), so a narrower sweep cannot replace a wider one there; today's store gets the same guarantee from its shard lock (`AutotuneRankingStore.hpp:189-237`). In a review experiment, a separate `get` and `put` broke the narrower-sweep rule in 41 of 150 trials and one locked step in none. A networked store does it in one transaction. A shared file L2 has no `atomic_merge`, so the core reads and then writes. Runtime writers of different jobs, and a publish from a job that has just ended, can race there; the cost is a narrower or older record until the next merge (§8.6), never an invalid one, because the read rules still apply.

Kernel benchmarking inside an engine follows the same shape. One `plugins/<name>/winners` record per graph, device, engine, engine revision and model holds the kernel timings, the selected kernel for every slot and the program record, so slot records and the program record cannot disagree. Each key holds one value; no store needs a list-by-key operation.

## 8. Storage layer

Not yet built.

This section separates what the core does from what a store does, and states the contract every store must meet. hipDNN ships one store, per-entry files (§8.8), for L1 and for L2. A networked store, such as a database server, can be added later behind the same interface (§8.3).

### 8.1 Layers

| Layer | Owns | Changes if the storage technology changes |
|---|---|---|
| Consumers and plugins | Namespaces, keys, values, entry flags | No |
| Cache core | Entry framing and verification (§8.2), tiers and promotion (§8.5), publish (§8.6), size accounting and eviction policy (§8.7), shared-storage policy (§9.2), logging and counters (§12) | No |
| Store interface (§8.3) and contract (§8.4) | Operations, capability flags, required behaviour | No |
| Store implementations | How bytes are kept: files, a database, a remote service | Yes; only this layer |

L1 and each L2 source are instances of the store interface. A store never sees full keys and never interprets values.

### 8.2 Entry framing

The core wraps every value before it reaches a store: format version, namespace, schema version, flags (pinned or rotating; immutable or replaceable; negative), key length, key bytes, value length, value bytes, checksum. The store keeps the framed bytes under a digest of the namespace and key.

On read, the core checks format version, lengths, checksum and full key. Any mismatch is a miss, and if the store is writable the core removes the bad entry so the next write replaces it. Every store therefore gets the same protection against hash collisions, foreign data and corruption.

The digest and the checksum are both SHA-256, the digest kept at the full 256 bits so no later store has to widen it. One implementation moves into data_sdk without a build gate (today plugin_sdk's compiles only with `HIPDNN_ENABLE_KERNEL_INGESTOR`), and uses the CPU's SHA extensions when present. Scalar SHA-256 takes 17-18 µs on a 6,000-byte code object, against about 0.3 ms of file I/O per hit; the 16 MiB entry limit (§8.7) takes 48 ms scalar and 7.6 ms accelerated, paid only for the largest entries. Key components that stand in for content (compiler fingerprint, source hash, engine revision) use the same hash.

A negative entry records a stable result, such as "this configuration is unsupported on this target and toolchain", so later processes skip the work. It is never written for a transient failure such as out of memory or a timeout. llama.cpp's OpenCL cache keeps rejected programs this way (Appendix D).

If a consumer needs a file path, for example to load a code object, it writes the verified bytes to a private location. It never uses a file from a store directly. PyTorch ran another graph's code because it loaded unverified side files from its cache directory (Appendix D).

### 8.3 Store interface

| Operation | Behaviour |
|---|---|
| `get(namespace, digest)` | Framed bytes, a miss, or an error |
| `put(namespace, digest, bytes, flags, mode)` | Stores the bytes; returns success or an error. Mode `replace` overwrites; mode `if_absent` keeps an existing entry and reports that it did. |
| `merge(namespace, digest, bytes, resolve)` | Reads the existing entry, passes it and the new bytes to the core's `resolve` callback, and stores what `resolve` returns, as one step. Only for stores with `atomic_merge`; for other stores the core calls `get` and then `put`. |
| `remove(namespace, digest)` | Removes the entry if present |
| `enumerate(namespace)` | Lists digests, for publish, size accounting and pruning. Only for stores with `enumerable`. |
| `usage()` | Bytes and entry count, split by flags |
| `prune(target)` | Removes rotating entries until usage is under the target; not offered by read-only stores |
| `capabilities()` | The flags below |

| Capability | Meaning |
|---|---|
| `writable` | `put`, `merge`, `remove` and `prune` are allowed |
| `persistent` | Entries outlive the process |
| `shared_read_safe` | Safe to read while processes on other nodes write the same medium |
| `shared_write_safe` | Safe for processes on different nodes to write concurrently |
| `enumerable` | `enumerate` is supported. Required of L1, of every pre-warm or publish source, and of any store that `prune` runs on. |
| `atomic_merge` | `merge` is one step with respect to other writers of the store. The file store provides it on a node-local root with a per-shard lock held only inside the call; a networked store provides it with a transaction. |

The interface is internal C++ in the backend, so every store is built as part of hipDNN. Adding a store (R3) needs a hipDNN release but changes neither the public API, the SDKs nor the plugin ABI. A store that needs a library hipDNN does not otherwise use is built only when a CMake option enables it, so the default build gains no dependency.

**A networked store later.** The interface does not assume files, so a database server or key-value service fits it. A server such as PostgreSQL keeps its locks in its own memory and releases them when a client disconnects, so many nodes can write one store without the filesystem locks that failed for MIOpen on NFS and Lustre (Appendix B). Such a store meets C2 with an upsert (`INSERT … ON CONFLICT`), C5 with a statement timeout, and C7 with a `DELETE` ordered by last use. It can report `shared_write_safe`, which lets every process of a job write it during the run (§8.6), so the shared cache grows while jobs run. It is selected by a URL in the L2 source list (§11.2, for example `postgresql://host/db`), so adding one changes no consumer, plugin or public API. Until then, cross-node sharing uses the file store and the publish step.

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
| C7 | A writable store reports usage and supports `prune`. |
| C8 | The store's own format is versioned. On an incompatible format the store reports misses, not errors. |
| C9 | Every call returns within a deadline: 100 ms by default for `get` and `put` on a networked store, set per store. After repeated timeouts or connection errors, the core skips the store for a back-off period that doubles up to 5 minutes, and logs it once. A per-lookup timeout alone makes every lookup wait on an unhealthy server (sccache #2968). |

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
| L0 | None: process memory in the core, per namespace | – | Process lifetime, or namespace limit |
| L1 | One writable store, normally node-local | `writable`, `persistent`, `enumerable`; `atomic_merge` except on a shared root kept with `HIPDNN_CACHE_SHARED_L1` (§9.2), where a narrower sweep can again replace a wider one | The core asks the store to `prune` when usage passes the cap; pinned entries kept within a reserved budget |
| L2 | One or more stores in the order given in §11.2: sources in `HIPDNN_CACHE_L2`, the user's relocated root (§9.2), site sources, entries shipped with ROCm | `persistent`, `shared_read_safe`; `enumerable` for a pre-warm source or a store that the prune call runs on | None at runtime; the prune call (§11.2) or the store's own eviction |

On an L2 hit the core copies the entry into L1: an immutable entry with `put` in `if_absent` mode, and a record through `merge`, so a copy from L2 never overwrites a better record that another process has written to L1 in the meantime. Sources are tried in order and the first hit that verifies and, for a record, is valid (§7.4) wins, for code objects and records alike; records from several sources are combined only by the merge and publish calls (§8.6), which apply the merge rule. L0 allows one compile per key at a time in the process. Across processes, each cold process compiles for itself; the cost is a repeat compile, and hipDNN takes no cross-process claim lock.

### 8.6 Publish and pre-warm

Publishing copies entries from one store to another through the interface: `enumerate` and `get` on the source, `put` on the destination. Pre-warm is the same copy in the other direction, from an L2 source into a node's L1 before work starts. The export and import calls build and unpack packages, so pre-filled entries can ship for supported targets.

**What users get without setup.** Users who do nothing get correct, isolated caches and reuse within a node: each user has their own L1, and all of that user's processes on a node share it. When the default root is on shared storage, it also becomes that user's L2 and default publish target (§9.2), so one publish with no arguments at the end of a job script makes the job's results visible to the user's later jobs on every node; the framework calls `hipdnnBackendCachePublish_ext`, or the script runs `hipdnn-cache publish` (§11.2). Reuse across users needs a publisher that the readers trust, because a code object in L2 runs on the GPU in every process that reads it (§15). That publisher is a site administrator or AMD's release. A networked store (§8.3) is the route to sharing with no publish step at all.

| L2 | Publisher | When |
|---|---|---|
| A user's or project's directory | The user's job, through the publish call | After the workload, before the job ends |
| A site directory or site store | A site administrator | On the site's schedule, from results that jobs staged |
| Entries shipped with ROCm (R15) | AMD's release pipeline, per architecture | At release |

An administrator can set L2 sources once for every user of an installation (§11.2), so users read the site's L2 without knowing it exists. MIOpen's shipped system databases work this way: one offline step writes them, and every process only reads them.

**How publishing is triggered.**

- **Publish (default).** A publish copies a node's L1 or a staging directory into an L2. For a job on several nodes, each node publishes into its own staging directory, and one merge writes the L2, so no two nodes write the same entry. Both are maintenance calls in the backend API (§11.2); the Python module and the `hipdnn-cache` command line call them.
- **Runtime writer (opt-in).** A process becomes a runtime writer through `hipdnnBackendSetCacheL2Writer_ext` or `HIPDNN_CACHE_L2_WRITER` (§11.2), and then also writes every new entry to the writer target: the first writable source in `HIPDNN_CACHE_L2`, else the user's relocated root. It never writes site or shipped sources. If there is no target (a local root and no writable source in `HIPDNN_CACHE_L2`), the writer mode is refused with a warning. Records go through the merge rule (§7.4). Results survive a job that ends before a publish step runs. The modes are `off` (default), `this-process` and `all`. hipDNN never infers the writer from launcher variables: under `srun` with `torchrun`, every worker on the first node sees `SLURM_PROCID=0`; frameworks name the writer. `all` is refused, with a warning, unless the target reports `shared_write_safe` and `atomic_merge`; the file store does not on shared media, and a networked store can. With one writer per job, entries that only other ranks compute (pipeline or model-parallel ranks, other shapes) reach L2 only through publish.

**What a publish does.**

- It copies the namespaces the caller selects, for example code objects but not selection records.
- For an immutable entry it keeps an existing entry and skips the new one (`link()`, §8.8).
- For a replaceable record it applies the namespace's merge rule: §7.4 for `selection`, and last writer wins for every other namespace, the same rule as at `put` time (§11.3). Records for older engine revisions sit under different keys (§7.3), so they never block newer ones.
- It can publish only the entries a run used. PyTorch's mega-cache records used entries the same way (`torch.compiler.save_cache_artifacts`).
- It skips entries whose bytes already match the destination, so readers on other NFS clients do not get `ESTALE` from a needlessly replaced file.
- It makes destination directories and entries readable by the destination's group, and refuses a destination that other users can write (§9.3).
- It reports the entries it added, skipped and found in conflict.
- An interrupted publish leaves only whole entries (C1), and running it again completes it. Visibility is per entry; a package import that must appear all at once imports into a fresh directory and then adds that directory as an L2 source.

A package carries a header with a format version and compatibility stamps (target IDs, toolchain fingerprint, hipDNN version range) and a checksum per entry. Import verifies every entry in a staging area before any entry reaches the destination, so a damaged package adds nothing, and importing the same package twice changes nothing.

### 8.7 Eviction and limits

Only L1 evicts at runtime. The core decides when and what may go; the store carries out the removal.

| Limit | Default | Notes |
|---|---|---|
| L1 bytes | 2 GiB; 256 MiB on a RAM-backed root (tmpfs, ramfs) | One cap for all of L1. A RAM-backed root counts against the job's memory cgroup, and on MI300A that memory is the GPU's HBM. |
| L1 entries | 100,000 | On GPFS and Lustre the inode limit can be reached before the byte limit (PyTorch #196993). The file store uses about two inodes per entry. |
| Pinned budget | 25 % of each cap | Pinned: selection, kernel benchmark and tuning records, which cost a sweep to remake. Rotating: code objects, heuristic outputs and everything else. |
| Largest entry | 1 MiB for records, 16 MiB for code objects | A larger entry is not stored and is counted (§12). |
| Free-space floor | 10 % of the filesystem | Below it, L1 stops writing until pruning recovers space. |

- Caps are fixed numbers, set with `HIPDNN_CACHE_MAX_SIZE` and `HIPDNN_CACHE_MAX_ENTRIES` (§11.2). They do not move with other users' writes, and tests can rely on them.
- Rotating entries go first, least recently used first. An L1 hit refreshes the entry's last-use time at most once an hour, best effort; a failed refresh is ignored. Pinned entries go only when the pinned budget is exceeded, least recently used first.
- One budget covers all namespaces and plugins. A plugin can fill the rotating share; it cannot evict pinned records beyond the budget.
- Usage is tracked incrementally, not by scanning the store on every write (JAX #42080).
- Pruning tolerates entries that disappear during the prune or were left behind by another process.
- `EDQUOT` and `ENOSPC` are write failures: a miss for the consumer, logged once (§12).
- The defaults hold a normal working set: at the sizes in §5.2, the rotating share of 2 GiB holds about 24,000 code objects of 67 KB. With a 32 MB driver cache and 54 MB of kernels, llama.cpp users got no hits at all (#29513). The census in §13 step 1 checks the defaults against real workloads before the first consumer ships (step 3).

### 8.8 Default store: per-entry files

This store backs L1 and every file-based L2 source.

- **Layout.** `<root>/<namespace>/<schema version>/<aa>/<bb>/<hex digest>`. Two levels of hex directories keep directories small on parallel filesystems.
- **Write.** Create `<final name>.<host>.<pid>.<thread>.<random>.tmp` in the destination directory with `O_EXCL`, write the framed bytes, flush them to stable storage, and then either rename over the final name (`replace`) or `link()` it to the final name and remove the temp file (`if_absent`, and every immutable entry). `link()` keeps an existing good entry; `RENAME_NOREPLACE` would fail with `EINVAL` on NFS, CephFS, Lustre and BeeGFS. Where `link()` is not supported (FAT and exFAT, some SMB servers), an immutable entry is written with a replacing rename instead, because any two writes of it have equivalent bytes; only a plugin record written with `if_absent` is skipped and reported. On Windows, `replace` uses a POSIX-semantics replacing move (Windows 10 1607 and later), which succeeds while readers hold the file open. Where that move is not available (older Windows, FAT and exFAT, some SMB servers) or still fails with a sharing violation, a write over an existing immutable entry counts as success, because the bytes are equivalent, and any other write is a logged failure and a later miss. The temp file is removed on every error path. Rename replaces the whole file at once, which gives C1 and C2. Once the rename or link succeeds, `put` reports success, and a failure in any later cleanup is only logged (Triton #11512).
- **Merge.** On a node-local root, `merge` locks a `.lock` file in the entry's shard directory (`flock`; `LockFileEx` on Windows), waits at most 50 ms for it, reads, resolves, writes as above and unlocks. The lock file is created by the first write to the shard, never by a read (C3). A timed-out wait returns an error, and the record is not written; the cost is a repeat sweep later. On a shared root the store does not report `atomic_merge`, because the lock would have to cross nodes (C5).
- **Read.** Open, `read()` the whole file, close. Never `mmap`: comgr's `SIGBUS` crash on NFS came from reading cache entries through `mmap` while another node replaced them. On Windows, readers open with delete sharing so a concurrent replace succeeds. A read never creates a file (C3).
- **Prune.** Removes files in last-use order (§8.7). On a node-local root a local lock around pruning is allowed (C5). On a shared root kept as L1 with `HIPDNN_CACHE_SHARED_L1`, pruning takes no lock, because the lock would have to cross nodes; concurrent prunes from several nodes only cost `ENOENT`. Abandoned temp files older than one day are removed during a prune.
- **Capabilities.** Always `shared_read_safe` and `enumerable`. Never `shared_write_safe` on a root the placement check (§9.2) finds shared. Used as a writable store, it also probes the root at start-up (create, rename and remove a temp file), and becomes read-only after `EROFS` or `EACCES` (C6). A symlinked root and a missing `TMPDIR` must work or give misses; llama.cpp broke on symlinked cache directories (#29759) and aborted without `TMPDIR`.

Not chosen:

| Option | Why not |
|---|---|
| SQLite for L1 | WAL mode fails C3 and does not work over a network filesystem ([SQLite documentation](https://www.sqlite.org/wal.html)); rollback mode failed some `get`s during commits. On local ext4 with 64 writers and a 50 ms timeout, WAL lost 0.8-2.7 % of puts and rollback 18.4 %. MIOpen's SQLite cache failed on NFS and Lustre (Appendix B). |
| A packed L2 file per generation | One open per generation instead of one per lookup, but it needs a generation build, an atomic switch and `ESTALE`-tolerant cleanup. The networked store (§8.3) is the answer to lookup cost at job scale. |
| A storage-helper process (ccache protocol) | No library, but a helper on every node, and the protocol has no usage, `prune` or authentication. |

## 9. Shared and distributed filesystems

Not yet built.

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

- The core asks each store for its capabilities and places tiers accordingly.
- **Detection.** hipDNN decides whether a root is shared with its own allowlist, not LLVM's `sys::fs::is_local`. hipDNN does not link LLVMSupport, and `is_local` is a denylist that calls unknown types local: at TheRock's pinned compiler it recognises only NFS, SMB and CIFS, so DVS, Lustre, FUSE and 9p read as local. On Linux, `statfs` types ext2/3/4, XFS, Btrfs, F2FS, ZFS, bcachefs, overlayfs, tmpfs and ramfs are local; every other type is shared. On Windows, `GetDriveTypeW` `DRIVE_FIXED` and `DRIVE_RAMDISK` are local; everything else, and every UNC path, is shared. A root that does not exist yet is judged by its nearest existing parent.
- **L1 on shared storage.** L1 must be writable and node-local unless its store is `shared_write_safe`. If the root (`HIPDNN_CACHE_DIR` or the default) is shared, the core puts L1 in a per-user node-local directory and uses the original root as an L2 source, after those in `HIPDNN_CACHE_L2` (§11.2), and as the default publish target (§8.6). The directory is `${TMPDIR:-/tmp}/hipdnn-<uid>`. The core creates it with mode 0700, opens it with `O_NOFOLLOW | O_DIRECTORY` and checks the owner on the open handle. If the name already exists as a symlink or belongs to another user, which any local user can arrange in a shared `/tmp`, the core tries `$XDG_RUNTIME_DIR/hipdnn` (per-user and 0700, but usually RAM-backed, so the smaller cap in §8.7 applies), and otherwise runs L0 only. The warning names the path and its owner, so the user can see the squatting. If the chosen directory is itself shared, the process also runs L0 only. `HIPDNN_CACHE_SHARED_L1=1` keeps a shared root as L1, with a warning; per-entry rename keeps C1 and C2 there, but `merge` is no longer atomic (§8.5) and nothing bounds the metadata load (a compiler cache in a DVS-mounted NFS home has hung large multi-node jobs).
- Every L2 store must be `shared_read_safe`. The core rejects one that is not, and logs it.
- Tier placement is logged once at info level, and every fallback once at warning level (§12). The info call (§11.2) returns the result. comgr and MIOpen fall back silently today.

### 9.3 Trust

A code object from the cache runs on the GPU, so whoever can write a store that a process reads code from can run code in that process (§15). The checksum detects corruption; it is not authentication.

- **L1.** The core creates L1 directories 0700 and sets the mode itself, because pam_umask on Ubuntu 24.04 can make them 0775. On the open directory handle it checks the owner and mode. A root owned by another user is not used: there is no L1, and the process runs L0 only. A root the user owns but that group or others can write is reset to 0700; if that fails, code namespaces run memory-only and record namespaces stay persisted, because records are checked on read (below). An explicit `HIPDNN_CACHE_DIR` may be a symlink; the relocated directory in §9.2 may not.
- **L2.** Code is loaded from an L2 source only if it is owned by the user, by root, or by the owner of the hipDNN installation, and is writable by no one else. `HIPDNN_CACHE_TRUST_GROUP=1` also accepts a source writable by its group, for team caches; the user takes the trust decision. A networked store is trusted through its own authentication, because the user or administrator named it.
- **Records.** Selection, kernel benchmark, tuning and heuristic records are checked on read by the consumer (the engine must support the configuration), so a planted record costs performance, not correctness. Every record namespace must do this check; plugin namespaces that cannot are memory-only.
- **Secure execution.** Cache variables are read with `getSecureEnv`. The default root is derived from `HOME`, which is read with plain `getEnv`, so under secure execution it counts as environment-named too. Under secure execution, code namespaces therefore use no L1 and no environment-named or `HOME`-derived L2; only administrator-set and shipped sources are read.
- **Not in this design.** Package signatures. Trust in a site cache comes from filesystem ownership or the networked store's authentication. Site administrators and AMD's release are the publishers other users trust (§8.6).

## 10. Interaction with comgr and MIOpen caches

Not yet built.

### 10.1 comgr

hipRTC compiles through comgr, and comgr's cache works well when enabled: on today's nightly a `hip_mlops` compile drops from about 180 ms to 19 ms on a hit (Appendix A). Its limits are why the code-object namespace exists:

- It is disabled by default on remote filesystems, and nothing reports it.
- It has one directory, no read-only tier and no way to ship pre-filled entries.
- Its key includes the order of `-D` options. hipDNN builds them from an `unordered_map` (`compilation/KernelCompileOptions.hpp`), so hipDNN must sort them.
- By default the compile uses the host's C++ standard library headers. `AMD_COMGR_USE_EMBEDDED_LIBCXX=force` on its own does not change that; only `force` together with `-nostdinc++` uses comgr's embedded libc++ (Appendix A). The environment variable is process-wide, so hipDNN does not set it.

**Hermetic kernels.** Runtime-compiled plugin kernels do not include host standard headers. They compile with `-nostdinc -nostdinc++` and an in-tree header that supplies the few traits and integer types they use; about ten lines of freestanding traits gave a byte-identical `RMSNormFwd.cpp` code object and identical `ResampleFwd.cpp` instructions. The code-object key then needs no standard library identity, shipped entries hit on any host with the same target ID and toolchain, and the JIT failures caused by host headers (ALMIOPEN-3443) go away. A lint rejects standard includes in kernel sources, and CI builds them against `#error` stubs. A kernel that cannot be made hermetic is cached memory-only (L0).

With a hipDNN code-object namespace, a hit skips hipRTC entirely, so comgr's cache only matters on a miss.

**What hipDNN does about comgr's cache.** It documents and checks; it does not steer. §10 documents each external cache's variables and defaults, with a cluster recipe: set before the process starts, comgr's cache off or node-local on a filesystem other than L1's, MIOpen's caches node-local, one hipBLASLt tuning file per rank. At start-up hipDNN reads those variables and comgr's computed default, runs the §9.2 check on each path, and warns once per path on shared storage. It does not set them, because the HIP runtime can fix comgr's directory before hipDNN runs. The two comgr defects found while measuring (an injected `ENOSPC` that ended the process, and a 4-byte payload change served as a hit) are filed against comgr, with a request for a per-compile cache bypass.

### 10.2 MIOpen

MIOpen keeps its own kernel cache, find-db and perf-db, configured only through environment variables (Appendix B). They stay out of scope. The MIOpen provider does not use the unified cache for MIOpen's data; documentation explains how to place MIOpen's caches next to hipDNN's, and the info call lists them (§10.1, §11.2).

## 11. Public API

Not yet built. Names in this section are proposals.

### 11.1 cuDNN parity

| cuDNN | hipDNN |
|---|---|
| `graph.set_dynamic_shape_enabled(bool)` | Native frontend and Python; backend handles `HIPDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED`; the shim forwards instead of ignoring |
| `cudnn_frontend::KernelCache` with `build()`, `to_json()`, `from_json()`, `revision()`, `size()` | `hipdnn_frontend::KernelCache` with the same members and semantics; internally synchronized |
| `graph.set_kernel_cache(cache)` | Native frontend and Python; the shim forwards |
| `CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR` with `OPERATION_GRAPH`, `IS_ENGINECFG_KERNEL_CACHED`, `JSON_REPRESENTATION`, `REVISION`, `ENTRY_COUNT` | `HIPDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR` with `HIPDNN_ATTR_KERNEL_CACHE_*` equivalents (1100 exists; the rest are new) |
| `CUDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE` | `HIPDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE` (306, exists) |
| Default kernel cache: one per device, in memory, LRU | Same, as the `kernel-cache` namespace's L0. A graph with no `KernelCache` set uses it, as in cudnn-frontend 1.24, which the shim pins. |
| `CUDNN_ENABLE_DEFAULT_KERNEL_CACHE`, `CUDNN_KERNEL_CACHE_SIZE_MB` | `HIPDNN_ENABLE_DEFAULT_KERNEL_CACHE`, `HIPDNN_KERNEL_CACHE_SIZE_MB`, with the same values and defaults |

The serialized form behind `JSON_REPRESENTATION` is hipDNN's own; cuDNN does not specify its contents. It carries version, target and compiler stamps, and entries that do not match are dropped on load.

**Persistence.** Both the default kernel cache and application-owned `KernelCache` objects are memory-only, as in cuDNN. cuDNN leaves their persistence to the application through JSON, and §11.1 promises the same semantics (R12). Code bytes still persist across processes when the engine also writes them to `plugins/<name>/code`, which is keyed on every compiled-in value and so is safe to share; the `kernel-cache` entry then holds a reference to that code entry.

**Module lifetime.** A loaded module stays loaded for the life of the process, in the consumer's per-device map (§3.2). LRU eviction in the `kernel-cache` L0 drops bytes, never a module that a plan or a captured hipGraph can launch; cuDNN 9.27.0 and 9.28.0 fixed faults and a deadlock from unloading such code.

Without dynamic shapes, cuDNN's default cache still caches some operations whose key encodes problem structure (Appendix C). The equivalent for hipDNN is the `plugins/<name>/code` namespace.

### 11.2 hipDNN extensions

| Control | Purpose | State |
|---|---|---|
| `HIPDNN_CACHE_DIR` | L1 root for the file store; becomes an L2 source if shared (§9.2) | Exists |
| `HIPDNN_DISABLE_CACHE` | All persistence off; ranks above every other control | Exists |
| `HIPDNN_CACHE_L2` | L2 sources, a `;`-separated list of store URLs in lookup order. A bare path means `file://`. Later stores add schemes, for example `postgresql://` (§8.3). | New |
| `<install prefix>/etc/hipdnn/cache-l2.conf` | Site L2 sources, one URL per line, set by an administrator for every user of the installation. Read only if owned by root or the installation's owner. | New |
| `<install prefix>/share/hipdnn/cache/` | Entries shipped with ROCm (R15) | New |
| `HIPDNN_CACHE_L2_DEFAULTS=0` | Do not read the site and shipped sources | New |
| L2 lookup order | 1. `HIPDNN_CACHE_L2`, in list order. 2. The user's relocated root (§9.2). 3. Site sources from `cache-l2.conf`, in file order. 4. Shipped entries. The runtime writer targets the first writable source in 1, else 2 (§8.6). | – |
| `HIPDNN_CACHE_STALE_SELECTION` | `use` (default) uses stale selection records; `reject` treats them as misses, as `develop` does today (§7.4) | New |
| `HIPDNN_CACHE_L2_WRITER` | Runtime writer mode: `off` (default), `this-process`, `all` (§8.6) | New |
| `HIPDNN_CACHE_MAX_SIZE`, `HIPDNN_CACHE_MAX_ENTRIES` | L1 caps (§8.7) | New |
| `HIPDNN_CACHE_NAMESPACES` | Per-namespace mode, for example `selection=memory;plugins/*/code=local`. Modes: `off`, `memory` (L0), `local` (L0 and L1), `full` (default, all tiers). | New |
| `HIPDNN_DISABLE_EXACT_ENGINE_CACHE` | Same as `selection=off`, and wins over `HIPDNN_CACHE_NAMESPACES`. Today it gates only autotune rankings; because `selection` also holds model results, it now turns their caching off too. | Exists |
| `HIPDNN_CACHE_SHARED_L1`, `HIPDNN_CACHE_TRUST_GROUP` | Keep a shared root as L1; trust group-writable sources (§9.2, §9.3) | New |
| `HIPDNN_CACHE_TRACE`, `HIPDNN_CACHE_VERIFY`, `HIPDNN_CACHE_SALT` | Trace, verification mode, key salt (§12) | New |
| `hipdnnBackendSetCacheConfig_ext` | Process-wide call with the same settings as the variables: root, L2 sources, caps, namespace modes, writer mode (ALMIOPEN-2465). A set environment variable wins over the call. | New |
| `hipdnnBackendSetCacheL2Writer_ext` | Names this process as the runtime writer (§8.6) | New |
| Maintenance calls: `hipdnnBackendCacheInfo_ext`, `…Clear_ext`, `…Publish_ext`, `…Merge_ext`, `…Export_ext`, `…Import_ext`, `…Prewarm_ext`, `…Prune_ext` | Info: every cache location with usage, covering hipDNN's tiers and their placement and comgr's, MIOpen's and hipBLASLt's caches. Clear: the user's L1 on this node; L0 ends with the process. Publish: this process's L1 or a named store into an L2. Merge, export, import, prewarm and prune: §8.6 and §8.7. Each takes stores by URL and reports what it did. | New |
| `hipdnn.cache` Python module | `configure`, `set_l2_writer` and every maintenance call | New |
| `hipdnn-cache` command line | A convenience front end over the maintenance calls, one subcommand each. It holds no cache logic of its own; anything it does, an application can do through the API. | New, optional |

**One implementation, several front ends.** The maintenance calls are the supported interface, and the only code that implements these operations. The Python module and the command line are thin wrappers that parse arguments, call the API and print the result, so a framework, a job script and an administrator get the same behaviour. The command line is a convenience: a site that does not install it loses nothing it cannot do through the API or Python.

**Configuration scope.** Configuration is process-wide; there is no per-handle setting, because neither ALMIOPEN-2465 nor ALMIOPEN-1870 asks for one and handles have no attributes for it. Environment variables rank above the API, and `HIPDNN_DISABLE_CACHE` above everything. The configuration is resolved on each lookup, as `cacheRoot()` is today, so test helpers that change the root keep working; resolving creates nothing. L0 is keyed by store identity, so a root change in the process never serves entries from the old root. Each root is probed and its placement logged once.

**Clearing.** The clear call (`hipdnn-cache clear` on the command line) removes the user's L1 on this node. It never touches L2: a shared L2 is cleared only by whoever publishes it, with the prune call on that destination.

### 11.3 Plugin callback set

A plugin that wants the cache exports `hipdnnPluginSetCacheCallbacks(const hipdnnPluginCacheCallbacks_t*)`. A plugin that does not export it, or a backend that does not call it, leaves plugin caching off; neither is an error. Function names are proposals; the semantics below are the contract.

| Item | Contract |
|---|---|
| Struct | Starts with its size and a version. New members are appended; the backend fills only what the plugin's version knows. |
| `get` | Takes a scope, a namespace suffix, a schema version and key bytes. Returns hit, miss or error. On a hit, the backend hands over a backend-owned buffer with the complete value of one earlier `put` (C1), which the plugin returns with `release`. No size query and no truncation. |
| `put` | Takes the same arguments plus value bytes and flags: immutable or replaceable, pinned, negative, and `if_absent`. `if_absent` keeps an existing entry, atomically on every store (C2), which is today's fresh-miss rule for winners. Otherwise last writer wins, the same rule publish applies to plugin namespaces (§8.6). |
| `remove` | Removes the entry from L0 and L1 |
| Scope | An opaque handle. The backend passes a process scope at load. Engine API calls that build a plan receive the plan's scope through a new optional export, called before build, so a plan's `KernelCache` reaches the engine. A plugin without that export uses the process scope. |
| Namespaces | The backend prefixes `plugins/<plugin name>/`. The name is sanitized as for paths; a second plugin with the same name gets no callbacks, and that is logged. Suffixes allow lower-case letters, digits, `_`, `-` and `/`, never `..`. |
| Threading | Every callback is thread-safe and may be called from any thread. The backend never calls into the plugin from inside a callback. |
| Compile once | Within a process, the plugin makes sure one thread compiles a given key; plugin_sdk provides a single-flight helper. Across processes, each cold process compiles. |
| Engine attributes | Two new optional engine attributes: a revision ID per engine (for example a hash of the engine's source files), used as the engine revision (§7.1); and a flag that the engine's code is shape- and layout-generic, which allows the shape-free `kernel-cache` key (§7.3). |

The callback set is part of the plugin contract. Because a v1 plugin keeps loading until the next engine API major version (RFC 0005 §4.6.4), scope, `if_absent` and the backend-owned buffer ship in the first version, so the backend never needs a second path for older plugins.

## 12. Failure handling and observability

Not yet built.

- Every failure is a miss: a missing or unwritable store, a full disk, a permission error, a store error, a corrupt, truncated or foreign entry, a format or schema version mismatch. Nothing in the cache path throws to the caller.
- Each kind of failure is logged once per process per tier, with the path and the reason.
- Tier placement is logged once at info level; a fallback from §9.2 at warning level.
- Per-namespace counters for hits, misses, writes, evictions and failures, for logs and tests, plus stale selection uses and hits per origin (§7.4). NVIDIA's frontend compiled-plan cache exposes a similar `stats()`.
- A trace switch that logs every hit, miss and write with namespace and digest.
- On a miss, a debug log lists the hash of each key component, so logs from two processes show which component differed (PyTorch Inductor's `debug_lines`).
- A counter of compiles and benchmarks that bypassed the cache, so a consumer that never reaches it is visible. llama.cpp's flash-attention kernels bypassed its cache and paid 2–4 s on every launch.
- A verification mode for CI: compute the value anyway and compare it with the cached entry. A difference means the key is incomplete. JAX and MIGraphX both have one.
- A user key salt mixed into every key, to separate caches without changing directories.
- A per-namespace minimum cost below which entries are not persisted, so cheap results do not fill the cap.

## 13. Migration

Not yet built. JIT-compiled code objects come first (§1); every other consumer follows. Order:

1. Cache core, entry framing, SHA-256 in data_sdk, store interface, contract suite with an in-memory reference store, the per-entry file store, placement and trust checks (§9.2, §9.3), the key builders including canonical graph bytes and engine and library revisions, and the info and clear calls with their Python and command-line front ends. Alongside: a census of entry counts and sizes (`hip_mlops` over one model, an autotune sweep, the ingestor graph with the most candidates) that checks the §8.7 defaults.
2. Plugin callback set (§11.3), including the per-engine revision attribute, which hipDNN's in-tree plugins report from a hash of each engine's source files.
3. `hip_mlops` code objects in `plugins/<name>/code`, with hermetic kernels (§10.1) and sorted options. This is the first consumer, and it works on a node-local disk with nothing from step 8.
4. Selection records: autotune rankings and heuristic model results in one `selection` namespace (§7.4). Backend-internal, so no plugin ABI is needed. The device key changes to `DeviceKey`.
5. Ingestor winners move onto the callback set, as one record per graph, device, engine, engine revision and model. `WinnerCacheFile.hpp` and `LineStore.hpp` are removed once no consumer uses them.
6. `HIPDNN_HEUR_CONFIG_PATH`: default location under the cache root (ALMIOPEN-2465).
7. cuDNN kernel-cache API, with dynamic shapes and the exact-shape key (§7.3). Its first real consumers are RFC 0023 engines, the next JIT-compiled code after `hip_mlops`.
8. L2 sources, the remaining maintenance calls (publish, merge, export, import, prewarm, prune) and their front ends, the runtime writer, site and shipped sources, and the CI check on shipped entries (§16.2). Steps 2-7 do not wait for it; until then, sharing stays within a node.

Dependencies: every step needs step 1. Steps 3, 5 and 7 need step 2. Steps 4 and 6 need only step 1 and can run alongside steps 2 and 3.

A networked store (§8.3) can follow at any point after step 1, behind its CMake option, with no change to steps 2-8.

Old `autotune-rankings/` and `ingestor-winners/` directories are not migrated; their entries are already invalidated by every rebuild (§3.1). Documentation tells users they can delete them.

## 14. Known failure modes and how they are closed

| Failure | Source | How this design closes it |
|---|---|---|
| Shared text database corrupted or lost by concurrent multi-node writers | MIOpen [#114](https://github.com/ROCm/MIOpen/issues/114); whole-file rewrite through a fixed temp name | No shared mutable files: entries are written whole and replaced at once (C1, C2). File store: unique temp names and rename. |
| Lock timeouts that throw (`Db lock has failed to lock`) | MIOpen [#124](https://github.com/ROCm/MIOpen/issues/124); the reverted cross-node lock ([#3538](https://github.com/ROCm/rocm-libraries/pull/3538)) | No lock held between calls or waiting on another node (C5) |
| SQLite `database disk image is malformed` and `locking protocol` on NFS and Lustre | MIOpen [#1878](https://github.com/ROCm/MIOpen/issues/1878), [#2214](https://github.com/ROCm/MIOpen/issues/2214); [SQLite WAL documentation](https://www.sqlite.org/wal.html): WAL does not work over a network filesystem | A store on shared media must meet C1, C2 and C6 there; SQLite in WAL mode cannot (§8.8) |
| Kernel cache on NFS makes Find time out | [rocm-libraries#15406](https://github.com/ROCm/rocm-libraries/pull/15406) | L2 lookups are single-entry `get`s on a `shared_read_safe` store; the file store keeps no database on shared storage |
| Cross-node locking merged and reverted | MIOpen [#1612](https://github.com/ROCm/rocm-libraries/pull/1612), [#3538](https://github.com/ROCm/rocm-libraries/pull/3538), [#5401](https://github.com/ROCm/rocm-libraries/pull/5401) | Not needed: C2 holds without locks |
| Freshness tracked with a per-machine clock (`steady_clock` in `.time` files) | MIOpen `RamDb` | No freshness inference; entries are immutable or replaced under the namespace's merge rule, and verified on read (§7.4, §8.2). A wall-clock write time only breaks ties between two selection records that are both valid or both invalid. |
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
| Cached choice kept after its engine changed | MIOpen find-db across library upgrades; review comment on obsolescence | Engine revision in the record; a changed engine is a miss, a changed engine set marks the record stale (§7.4) |
| Hot entries evicted first | FIFO by write time | LRU with throttled last-use refresh on L1 hits (§8.7) |

## 15. Risks

- **Plugin ABI.** The callback set becomes part of the plugin contract and needs versioning. Mitigation: optional symbol, versioned struct, absent means disabled.
- **Metadata cost on parallel filesystems (file store).** Every L2 miss is an `open()` on shared storage. Mitigation: L0 remembers misses for the process; directory sharding; a networked store (§8.3) for sites where this matters.
- **Code loaded from shared storage.** Code objects run on the GPU, so whoever can write a store can run code in every process that reads it; JAX documents the same for its cache. The checksum in §8.2 detects corruption; it is not authentication. Mitigation: L2 written only by publish or the opt-in runtime writer (§8.6); ownership checks on every code source (§9.3).
- **Stale selections hold back new engines.** A stale record is still used (§7.4), so a new, faster engine is not tried until someone re-tunes. This is a change from `develop`, which rejects a ranking that does not cover every live engine. Mitigation: stale uses are counted and logged; `HIPDNN_CACHE_STALE_SELECTION=reject` restores today's behaviour; a new autotune sweep replaces a stale record through the merge rule, and publish carries it to L2.
- **Plugins without a revision attribute.** Their records fall back to the library build ID, which changes on every commit (§7.1), so they lose all records on every build. Mitigation: hipDNN's in-tree plugins report per-engine revisions from step 2 (§13); out-of-tree plugins can add the attribute.
- **Dependency approval for a networked store.** A database client library may not be approved for every distribution. Mitigation: the store is built only behind its CMake option (§8.3), and the default build and every consumer work without it.
- **Windows (file store).** A classic replacing move fails while another process has the file open, even when readers open with delete sharing. Mitigation: a POSIX-semantics move (Windows 10 1607 and later); where it is not available, a write over an existing immutable entry counts as success and any other write is a logged miss (§8.8); covered by tests.
- **Shared-tier growth.** L2 is never pruned at runtime. Mitigation: the prune call and documentation.
- **Multi-node validation needs hardware.** The development machines are single-node. Mitigation: a multi-node NFS and Lustre run before the status moves past `Planned`; MIOpen #1612 used a 4-node NFS cluster.
- **Contract gaps.** A store can pass the contract suite and still misbehave on a medium the suite did not cover. Mitigation: run the suite on each supported medium (local disk, NFS, Lustre, Windows) before a store reports `shared_read_safe` or `shared_write_safe` there.

## 16. Test plan

### 16.1 Store contract suite

Runs against every store implementation: the in-memory reference store, the file store and every later store, such as a networked store, on each medium the store claims (local disk, NFS, Lustre, Windows, and at least four nodes for `shared_write_safe`).

- **C1:** readers during repeated replacement of the same key see whole values or misses.
- **C2:** many processes, and many nodes where claimed, writing the same keys; one written value remains and no writer sees an error.
- **C3:** `get` on a read-only medium and on a missing root creates nothing.
- **C4:** injected I/O errors, full disk and permission denied come back as errors; the process survives.
- **C5:** a stalled peer never blocks a call beyond its bound.
- **C6:** capability flags match the medium.
- **C7:** usage reporting and `prune`.
- **C8:** an incompatible format reports misses.
- **C9:** a store that stalls or refuses connections returns within its deadline, and the core backs off.

### 16.2 Core

- **Framing:** round trip; truncation; bit flips; wrong format version, key or checksum; a forced digest collision. Every case is a miss, and the entry is removed from a writable store.
- **Key completeness:** for each namespace, changing each key component one at a time is a miss, and changing only the ordinal (same SKU) is a hit.
- **Tiers:** an L2 hit is promoted to L1; an entry held only in an extra L2 source is a hit, with no change to consumers or the callback set (R3); an invalid record at one tier falls through to the next; publishing twice changes nothing.
- **Selection records:** each read rule and merge rule in §7.4, including a changed chosen-engine revision (invalid), a changed library revision or uncovered live engine (stale; a miss with `HIPDNN_CACHE_STALE_SELECTION=reject`), and a model result never replacing a valid autotune result. Many processes on one node racing narrower and wider sweeps through `merge` always leave the widest; on a store without `atomic_merge` the test only requires a valid record.
- **Merge and publish:** divergent `selection` sources merged and published in shuffled orders give the same destination; `all` writer mode is refused on a store without `shared_write_safe` and `atomic_merge`; `if_absent` from many processes leaves the first entry.
- **Placement and trust:** each filesystem type on the allowlist and a sample of others; a root that does not exist yet; a foreign-owned root gives no L1; a group-writable root is reset to 0700; a pre-created or symlinked `/tmp/hipdnn-<uid>` falls back to `$XDG_RUNTIME_DIR` or L0 with a warning that names the owner; secure execution ignores environment-named and `HOME`-derived sources.
- **Fault injection:** a test store that fails each operation in turn; each failure degrades to a miss and logs once.
- **Eviction:** caps respected; pinned budget respected; a recently hit entry outlives an older unused one.
- **Verification mode:** CI runs every namespace with verification on (§12); any difference between a cached and a recomputed value fails the run.
- **Shipped entries:** for each target with shipped entries, CI runs a fixed workload with only the shipped source and fails if a shipped entry misses or differs from a fresh compile.
- **Key hygiene:** the cache root path, pid and ordinal do not change a key; an unclassified option read by a consumer fails.

### 16.3 Default store

For the file store: replacement with open readers on Windows, cleanup of abandoned temp files, a symlinked root, a missing `TMPDIR`, `EROFS` and `EACCES` after start-up, `link()` publish on NFS and Lustre, and a crash between write and rename.

### 16.4 cuDNN parity

`revision()` increments on insert and not on lookup; `size()`; JSON round trip into a new cache; foreign or stale JSON entries dropped; behaviour of `set_dynamic_shape_enabled` and `set_kernel_cache` compared with cudnn-frontend.

## 17. Design decisions

Each question raised in review has a proposed decision, so implementation can start without waiting on an open question. The decisions are not final: any of them can change through review of this RFC or of an implementation PR, and this table is updated when one does. The table keeps the old IDs so earlier comments still map. The census in §13 step 1 checks the §8.7 defaults, and API names are proposals (§11).

| ID | Question | Decision |
|---|---|---|
| OQ-1 | Storage technology for L1 and L2 | Per-entry files for both (§8.8). Not chosen: SQLite for L1, a packed L2 per generation, a storage-helper process. |
| OQ-2 | Digest, checksum and content hash | SHA-256 for all three, full 256-bit digest, one ungated implementation in data_sdk (§8.2). |
| OQ-3 | Are kernel caches persisted? | No. The default kernel cache and application `KernelCache` objects are memory-only, as in cuDNN; code bytes persist through `plugins/<name>/code` (§11.1). |
| OQ-4 | Global build stamp in keys? | No. Each namespace keys on its own code identities: engine revision, library revision, compiler fingerprint, source hash, model hash (§7.1, §7.3). Unknown identity means memory-only. |
| OQ-5 | Runtime writes to L2 | Publish call by default; opt-in runtime writer, `this-process` or `all`, named by the application, never inferred; `all` only on a store with `shared_write_safe` and `atomic_merge` (§8.6). Maintenance is API-first; the Python module and the optional `hipdnn-cache` command line wrap the calls (§11.2). |
| OQ-6 | L1 caps, pinned budget, order | Fixed caps: 2 GiB and 100,000 entries, 256 MiB on RAM-backed roots; 25 % pinned for records; one budget for all namespaces; LRU with throttled refresh (§8.7). |
| OQ-7 | L1 on shared storage | hipDNN's own filesystem allowlist; unknown types are shared. A shared root moves L1 to a per-user node-local directory and becomes the user's L2 and publish target. `HIPDNN_CACHE_SHARED_L1=1` keeps it, with a warning (§9.2). |
| OQ-8 | Host standard headers in JIT kernels | Hermetic kernels, enforced by lint and CI; a kernel that cannot be made hermetic is memory-only (§10.1). |
| OQ-9 | Entry counts and sizes | Limits set from known sizes (§5.2, §8.7); the §13 step 1 census checks the defaults before the first consumer ships (step 3). Winner records do not store a second copy of the graph; the key holds it. |
| OQ-10 | External caches (comgr, MIOpen, hipBLASLt) | Document and check, never steer; the info call lists them; comgr defects filed (§10.1). |
| OQ-11 | L2 control, order, site and shipped sources, secure execution | `HIPDNN_CACHE_L2` store-URL list; first verified hit wins; site file under `etc/hipdnn`; shipped entries read last by default; `getSecureEnv` (§11.2, §9.3). |
| OQ-12 | Configuration scope | Process-wide; environment above API; resolved per lookup; L0 keyed by store (§11.2). |
| OQ-13 | Plugin callback ABI | Versioned struct; backend-owned `get` buffer; atomic `if_absent` put, else last writer wins on every path; opaque scope including a plan scope; `plugins/<name>/` prefix; thread-safe; optional per-engine revision and shape-generic attributes (§11.3). |
| OQ-14 | Trust model | Ownership and mode checks on every code source; group trust opt-in; records checked on read; secure execution reads only administrator and shipped sources; no signing (§9.3). |
| OQ-15 | RFC 0023 I4 code-object cache | Modules stay loaded for the process; compile-once is in-process; compiler fingerprint hashes the loaded libraries; `kernel-cache` key holds the exact shape unless the engine declares shape-generic code (§7.3, §11.1, §11.3). |
| OQ-16 | More than one built-in store | One in v1: the file store. A networked store (for example PostgreSQL) can be added later behind the same internal interface and a CMake option, selected by URL, with no consumer, plugin or API change (§8.3). |
| OQ-17 | Several values per key? | No. One value per key; selection uses graph and device as key with a merge rule (§7.4); `kernel-cache` puts every baked value in the key. |
| OQ-18 | Less specific target IDs | Exact match only; shipped code objects are built per full target ID (§7.2). |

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
