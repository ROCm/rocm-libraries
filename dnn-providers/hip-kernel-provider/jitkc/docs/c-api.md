# Using the C API

`libjitkc` lets a library or application compile jitKC kernels on demand and launch them on its
own HIP streams. This guide walks through the calls in the order a host makes them. The header,
[`include/jitkc/jitkc.h`](../include/jitkc/jitkc.h), is the reference for every
signature; a complete program is in [`examples/c_api_vecadd/main.c`](../examples/c_api_vecadd/main.c).

## What the library does and does not do

- **It compiles one kernel at a time**, from a descriptor, a kernel file, knob values, a target and an optional
  fusion request, and returns an artifact: a code object plus launch metadata.
- **Compiling never touches a GPU.** To run a kernel, call `jitkcLaunch` with your own HIP stream, or load the
  code object and launch it yourself with the launch helpers: kernel-argument offsets and packing, and
  evaluation of the launch grid, workgroup size and dynamic LDS. The library loads the HIP runtime only when it
  launches, and has no link-time dependency on it.
- **It links no LLVM.** Every compile runs in `jitkc-worker`, a separate, supervised process, so a compiler crash,
  hang or memory blow-up is a failed compile, never a crash of your application.
- **It keeps an in-process cache, not a disk cache.** It gives you each artifact's content key and lets you save
  and reload artifacts, so you can build a persistent cache that fits your system.
- **It does not select, rank or tune kernels, or chain several kernels.** Those are the caller's decisions; see
  the [design](design.md#7-the-c-api-works-on-single-kernels).

## Conventions

- Every call returns a `jitkcStatus_t`; `JITKC_STATUS_SUCCESS` is 0.
- Objects are opaque handles that the caller owns and destroys (`jitkc*Destroy`).
- Strings returned through out-parameters live as long as the object that returned them.
- A failing call can return a diagnostic through an optional `jitkcDiag_t**` argument. Pass `NULL` if you do not
  want it; otherwise destroy it with `jitkcDiagDestroy`.
- File paths are UTF-8 strings on every platform, both ones you pass (`descriptorPath`, `stdDir`, `modulePaths`,
  `workerPath`) and ones you get back (the `workerPath` from `jitkcContextJitAvailable`, paths in diagnostics). On
  Windows a path that is not valid UTF-8 is read in the ANSI code page instead, so older ANSI callers keep working
  for paths the code page can represent.
- Option structs start with `structSize`. Set it to `sizeof` the struct and zero the rest; zero fields take the
  defaults. This lets the structs grow without breaking callers.
- `jitkcApiVersion()` returns the API version (`JITKC_API_VERSION`, currently 9) and `jitkcBuildId()` the compiler
  build: `jitkc-<version>+<commit>`, the last commit that touched the jitKC sources, with `-dirty` when they were
  modified (or an id the packager set). The build identity is part of every content key, so two compiler builds never share
  keys.

## 1. The context and the compile worker

A context holds module search settings and a pool of compile workers.

```c
jitkcContextOptions_t opts;
memset(&opts, 0, sizeof opts);
opts.structSize = sizeof opts;
opts.workerPoolSize = 2;             /* concurrent worker processes, started lazily */
jitkcContext_t* ctx;
jitkcContextCreate(&opts, &ctx);
```

| Option | Default | Environment override | Meaning |
|---|---|---|---|
| `stdDir` | the std compiled into the library | — | A directory that replaces the built-in std for `std.*` modules |
| `modulePaths`, `modulePathCount` | none | — | Extra roots for other `jitkc.import` names, searched after the descriptor's own `module_paths` |
| `workerPoolSize` | 2 | `JITKC_WORKER_POOL` (at most 64) | Worker processes that may run at once |
| `workerDeadlineMs` | 120000 | `JITKC_WORKER_DEADLINE_MS` (at most 86400000) | Time limit per compile; past it the worker is killed |
| `workerMemoryCapBytes` | 4 GiB | `JITKC_WORKER_MEMORY_MB` (at most 1048576) | Address-space limit per worker; none in a sanitizer build ([kb/policy/memory.md](../kb/policy/memory.md)) |
| `workerPath` | searched (below) | `JITKC_WORKER_PATH` | The worker executable |

- Workers start on the first compile that needs one and stay alive for later compiles.
- Contexts in one process with the same worker settings share one pool.
- If no worker can be started, compiles fail with `JITKC_STATUS_WORKER_ERROR` and failure class `JITKC_FAILURE_SPAWN`, and the
  diagnostic begins `JIT unavailable`. There is no fallback to compiling inside your process. Checks that need
  no code generation, such as knob validation, still work.
- `jitkcContextWorkerStatsJson(ctx)` returns the pool's size (`pool_size`, after `JITKC_WORKER_POOL`) and its
  counters: workers started, requests, failures, cache hits, and round-trip times. A host that compiles from
  several threads at once can run up to `pool_size` compiles in parallel.
- `jitkcContextJitAvailable(ctx, &workerPath, &diag)` answers "can this context compile?" before any kernel is
  compiled: it starts a worker (or reuses an idle one) and returns `JITKC_STATUS_SUCCESS` with the worker
  executable it ran (`""` for a context that compiles in its own process). Otherwise it returns
  `JITKC_STATUS_WORKER_ERROR`, failure class `JITKC_FAILURE_SPAWN`, and a diagnostic naming every path it searched.
  A test or tool that needs JIT calls it first and fails with that diagnostic instead of skipping.

Install `jitkc-worker` next to `libjitkc` (the build and `install` targets already do), or point
`JITKC_WORKER_PATH` at it.

### Where the worker and its libraries live

The library uses the first of these that exists (**finding the worker**):

1. `JITKC_WORKER_PATH`, else the context's `workerPath`. When either is set, nothing else is searched. On Linux,
   `JITKC_WORKER_PATH` is ignored in secure execution (a set-user-ID or set-group-ID process, or one that gained
   capabilities), so the invoker's environment cannot choose the program the library starts.
2. The directory of the module that contains the library code: `libjitkc` itself, or the program or plugin that
   links jitKC's client library statically (the hipDNN kernel provider plugin).
3. The directory of the running executable: a test binary built beside `jitkc-worker` finds it here.
4. The directory jitKC installs the worker to (`<prefix>/<libdir>` on Linux, `<prefix>/<bindir>` on Windows),
   fixed when the library is built.

| | Linux | Windows |
|---|---|---|
| Worker | `jitkc-worker`, in `<prefix>/lib` beside `libjitkc.so` | `jitkc-worker.exe`, in `<prefix>\bin` beside `jitkc.dll` and `jitkc.exe` |
| Code generator libraries | `libLLVM` and comgr from the ROCm SDK, found through the worker's `RUNPATH`: `$ORIGIN`-relative directories for an install into the SDK's own prefix (an installed tree names no directory of the build machine; the build tree's binaries name the SDK they link). Installed outside the SDK prefix: set `LD_LIBRARY_PATH`; it is forwarded to the worker except under secure execution | `LLVM-C.dll` and comgr (`amd_comgr<version>.dll`), delay-loaded and loaded by absolute path at start: from the executable's own directory, executable-relative SDK directories for relocated installs, the SDK root of an already-loaded `amdhip64*.dll` in the host process (split Python wheel installs, via `JITKC_HOST_ROCM_PATH`), `<sdk>\bin` and `<sdk>\lib\llvm\bin` for an absolute `JITKC_ROCM_PATH` / `ROCM_PATH` / `HIP_PATH` (a relative one is ignored), then the build-time SDK DLL directories |

On Windows the worker never searches `PATH` for these libraries, so an older copy elsewhere on the system (for
example an `amd_comgr.dll` in `System32`) is never loaded in their place. On Linux a forwarded `LD_LIBRARY_PATH`
comes before the `RUNPATH`, so point it at the same SDK as `ROCM_PATH`. On Windows, if a DLL is
missing from every directory, the worker exits at once and writes the directories it searched to standard error.

### The worker's process

- The worker talks to the library over a private channel (a socket on Linux, a named pipe on Windows) that is the
  only handle it inherits. Its standard input is empty, and its standard output goes to the same place as its
  standard error, which is your process's standard error. Output that the compiler or its libraries print never
  reaches the channel.
- The worker gets a reduced environment: `HOME`, the temporary-directory and locale variables, `ROCM_PATH`
  and `HIP_PATH` (on Windows also `PATH`, `SystemRoot`, `USERPROFILE` and the other variables a Windows process
  needs; on Linux also `LD_LIBRARY_PATH`, outside secure execution), and every `JITKC_*` variable except `JITKC_HOST_ROCM_PATH` (which is stripped from the host
  environment—even if listed in `JITKC_WORKER_ENV_PASS`—and populated internally on Windows from the host's
  already-loaded HIP runtime), plus `AMD_COMGR_CACHE=0`: comgr, which links each code object, runs without its
  cache. Everything else, including `PATH` on Linux, `LD_PRELOAD` and every
  `AMD_COMGR_*` variable you set, stays in your process. To pass more variables to the worker (for example
  `LD_DEBUG` while debugging), list their names in `JITKC_WORKER_ENV_PASS`, separated by commas.
- In secure execution (a set-user-ID or set-group-ID process, or one that gained capabilities) the library
  ignores `JITKC_WORKER_ENV_PASS` and reads none of its secure-read variables: the program and library choices
  (`JITKC_WORKER_PATH`, `JITKC_HIP_RUNTIME`), the code switches (`JITKC_LLVM_ARGS`, `JITKC_KERNARG_PRELOAD`,
  `JITKC_DEBUG_LINES`), the check-relaxing switches (`JITKC_EXPERIMENT_NO_INTRINSIC_TABLE` drops the
  intrinsic-table check, `JITKC_WORKER_CORE` lifts the worker's core-dump limit) and the limit settings
  (`JITKC_WORKER_POOL`, `JITKC_WORKER_DEADLINE_MS`, `JITKC_WORKER_MEMORY_MB`, `JITKC_INPUT_LIMITS`,
  `JITKC_KNOB_WALK_BUDGET`, `JITKC_MEMORY_CAP_MB`). None of them, and not `LD_LIBRARY_PATH`, reaches the
  worker: it is not itself in secure execution and would apply them.
- `JITKC_LLVM_ARGS` (a debugging aid: LLVM command-line options for every compile) is part of the worker's
  toolchain identity, so it changes every content key while it is set.

## 2. Loading a kernel

From files:

```c
jitkcKernel_t* k;
jitkcDiag_t* d = NULL;
if(jitkcKernelLoadFile(ctx, "examples/vector_add/vector_add.jitkcd.json", &k, &d) != JITKC_STATUS_SUCCESS) { /* report d */ }
```

The descriptor names its kernel file, which must be a relative path inside the descriptor's directory.
Modules the kernel imports are resolved when it compiles.

From memory, when the descriptor and kernel text come from somewhere other than files (an embedded resource, a
generator, a network):

```c
jitkcKernelLoad(ctx, descriptor_json_text, kernel_file_text, &k, &d);
```

A kernel loaded from memory has no directory, so relative `module_paths` in its descriptor cannot be resolved;
pass module roots in the context options instead.

Useful queries:

- `jitkcKernelName(k)`: the kernel's name;
- `jitkcKernelSchemaJson(k)`: knobs (types, domains, defaults, roles), parameters (with each pointer parameter's
  `tensor`), constraints, applicability, `let` and the `op` binding, as JSON;
- `jitkcKernelModulesJson(ctx, k, &json, &d)`: every module the kernel imports, transitively, and where each
  resolves, plus any that are missing.

## 3. Knobs, and checking without compiling

A `jitkcKnobs_t` starts from the descriptor's defaults:

```c
jitkcKnobs_t* kn;
jitkcKnobsCreate(k, &kn);
jitkcKnobsSetJson(kn, "{\"dtype\": \"f32\", \"block\": 256}", &d);   /* or one at a time: */
jitkcKnobsSetInt(kn, "block", 256, &d);
jitkcKnobsSetEnum(kn, "dtype", "f32", &d);
jitkcKnobsSetBool(kn, "causal", 1, &d);                              /* for a kernel with a bool knob */
```

A value outside a knob's domain is refused at once with `JITKC_STATUS_UNSUPPORTED`:

```text
knob 'block' = 100 is not in its domain {64, 128, 256, 512}
```

`jitkcCheck(k, kn, target, &d)` checks the knob values and the descriptor's constraints for a target, without
compiling. A violated constraint names itself:

```text
constraint violated: dtype != "f32" || vec <= 4  (knobs: {"block":256,"dtype":"f32","vec":8}, target gfx942)
```

To check whether a variant applies to a problem, still without compiling, bind the problem's runtime values
(section 6) and call `jitkcKernelCheckArgs(k, kn, target, args, &d)`. It checks knobs and constraints, then the
parameters' facts and the descriptor's applicability expressions. **Today, an expression that names a parameter
you did not bind is skipped**, so you can check with the values you have. A three-state result (pass, fail,
cannot evaluate) that fails closed is planned.

Enumerating all valid knob vectors is available from the command line (`jitkc enumerate`); an enumeration call in
the C API is planned.

### Tensors, lets and the operation

A descriptor can say how each pointer parameter addresses its tensor (`tensor`: extents and element strides),
name values that several expressions share (`let`), and name the operation the kernel computes, with each
parameter bound to the operation's roles (`op`). Two calls evaluate them, so a consumer never parses the
descriptor's expressions itself:

```c
const char* json;
/* lets and tensors for a knob assignment and the runtime values bound so far (section 6) */
jitkcKernelResolveJson(k, kn, "gfx1151", args, &json, &d);
/* {"let": {}, "tensors": {"gamma": {"dims": [4096], "strides": [1]}, "x": {"dims": [64, 4096], "strides": [4096, 1]}, ...}} */

/* the kernel's arguments for one problem of its operation, by role */
jitkcKernelBindJson(k, kn, "gfx1151", "{\"rows\": 64, \"cols\": 4096, \"eps\": 1e-6}", &json, &d);
/* {"op": "rmsnorm", "values": {"cols": 4096, "eps": 1e-06, "gamma": "gamma", "rows": 64, "x": "x", "y": "y"}} */
```

A value whose expression names a parameter (or role) that was not given is `null`, so a caller can evaluate with
what it has: resolve with the problem's sizes before binding strides, or bind with `kn == NULL` to learn the knobs
a problem determines (an `op.bind` entry on a semantic knob such as `causal`) before setting them. Pointer
parameters bind to the name of the tensor role they read. A `require` condition of the binding that does not hold
for the problem is `JITKC_STATUS_UNSUPPORTED`. Each string lives until the calling thread's next call of the same
function on the kernel, or `jitkcKernelDestroy`.

## 4. Compiling, with an optional fusion request

```c
jitkcCompileOptions_t co;
memset(&co, 0, sizeof co);
co.structSize = sizeof co;
co.fusionJson = NULL;                  /* or a fusion request, below */
co.emit = 0;                           /* or JITKC_EMIT_BIR | JITKC_EMIT_LLVM | JITKC_EMIT_ISA */
co.flags = 0;                          /* or JITKC_COMPILE_DEBUG_LINES */
jitkcArtifact_t* art;
jitkcStatus_t s = jitkcCompile(ctx, k, kn, "gfx1151", &co, &art, &d);
```

- **Target** is a processor (`gfx1151`, `gfx942`, `gfx950`) or a generic target (`gfx11-generic`,
  `gfx12-generic`, `gfx9-4-generic`). `jitkcTargetFactsJson(target)` returns the facts jitKC uses for a
  target, or `NULL` if it does not support it. A HIP device reports its processor in `gcnArchName`, followed by
  feature flags such as `:xnack-`; strip them.
- **Emit** keeps intermediate text in the artifact: the BIR, the optimized LLVM IR, or the ISA (the code
  object's code; `docs/cli.md`, `--emit`). Read it with `jitkcArtifactText(art, "bir" | "llvm" | "isa")`. Compiles
  that emit text bypass the in-process cache; the text never changes the code object or its key.
- **Source-line tables.** `JITKC_COMPILE_DEBUG_LINES` in `flags` (or `JITKC_DEBUG_LINES=1` in the environment of
  the process that calls `jitkcCompile`) adds DWARF `.debug_*` sections that map each instruction to the kernel-file
  line, and the module line, that built it, for thread trace and PC sampling (`rocprofv3 --att`) and
  `llvm-objdump --line-numbers`. The code is unchanged; the content key differs. File names in the tables are the
  relative names the kernel and its modules have (`vector_add.jitkc`, `std/math.lua`), under the compilation
  directory `.`.
  [`kb/skills/jitkc-inspect`](../kb/skills/jitkc-inspect/SKILL.md) describes the use. Unknown `flags` bits are
  `JITKC_STATUS_INVALID_ARGUMENT`. `flags` is new in API version 9; a `structSize` that ends before it means no
  flags.
- **Fusion request.** Kernels declare *hooks* in their descriptor: points where pointwise operations may be
  applied to an input after it is loaded (prologues) or to an output before it is stored (epilogues). A fusion
  request attaches a chain of operations to a hook and may add parameters. For example, on `vector_add`'s
  epilogue hook `c`, this computes `c = relu(alpha * (a + b))` with `alpha` passed at launch:

  ```json
  {"schema": "jitkc.fusion/v0",
   "params": [{"name": "alpha", "type": "f32"}],
   "hooks": {"c": [{"op": "mul", "rhs": {"param": "alpha"}}, {"op": "relu"}]}}
  ```

  Operations include `add`, `sub`, `mul`, `div`, `min`, `max` (with a scalar, a by-value parameter, or a tensor
  operand indexed by the hook's coordinates), and unary operations such as `relu` (with clip and slope),
  `clamp`, `sigmoid`, `tanh`, `silu`, `gelu_tanh`, `gelu_erf`, `exp`, `log`, `sqrt`, `rsqrt`, `elu`, `softplus`
  and `swish`. The full format is in [`kb/language/fusion.md`](../kb/language/fusion.md). The request is part of
  the content key. A hook name, parameter or coordinate the kernel does not have is rejected.
- A compile is **deterministic**: the same inputs and compiler build give the same bytes and the same key.

## 5. Artifacts

| Call | Returns |
|---|---|
| `jitkcArtifactCodeObject(art, &bytes, &size)` | The code object (an AMDGPU ELF), ready for `hipModuleLoadData` |
| `jitkcArtifactSymbol(art)` | The kernel symbol, for `hipModuleGetFunction` |
| `jitkcArtifactKey(art)` | The content key: a hash of every input that affects the bytes |
| `jitkcArtifactMetadataJson(art)` | Launch metadata (schema `jitkc.artifact/v0`) |
| `jitkcArtifactText(art, what)` | Emitted BIR, LLVM IR or ISA, or `NULL` |

The metadata includes the parameters with their kernel-argument offsets, sizes and facts; the launch formulas
for the grid, workgroup and dynamic LDS; the applicability expressions; resources (VGPRs, SGPRs, AGPRs, LDS,
scratch, spills, wave size); the knob values and target; the fusion request and hooks; every imported module
with its digest; and the compiler and LLVM versions.

**Saving and reloading.** To persist an artifact, store its code object and metadata JSON under its key. To use
it later, possibly in another process:

```c
jitkcArtifact_t* again;
jitkcArtifactLoad(code_object, size, metadata_json, &again, &d);
```

A loaded artifact supports every query and launch helper, without a compile. The library itself never writes
files; where your cache lives, how it is shared and when it is cleaned are your decisions.

**Cache lookup before compiling.** `jitkcCompileKey` returns the key `jitkcCompile` would give the same request,
without compiling, so you can look up your own cache before a worker round trip.

## 6. Arguments and launch helpers

Bind the runtime values by the descriptor's parameter names, plus the names of any parameters the fusion request
added:

```c
jitkcArgs_t* a;
jitkcArgsCreate(&a);
jitkcArgsSetPtr(a, "a", d_a);
jitkcArgsSetPtr(a, "b", d_b);
jitkcArgsSetPtr(a, "c", d_c);
jitkcArgsSetInt(a, "n", n);
jitkcArgsSetFloat(a, "alpha", -0.5);  /* a fusion parameter */
```

Then, for each launch:

| Helper | What it does |
|---|---|
| `jitkcArtifactCheckArgs(art, a, &d)` | Checks the parameters' facts and the applicability expressions for these values |
| `jitkcArtifactPackKernargs(art, a, NULL, 0, &size, &d)` | Returns the kernel-argument segment size |
| `jitkcArtifactPackKernargs(art, a, buf, size, &size, &d)` | Packs the arguments into `buf`, zero-filled to the segment size |
| `jitkcArtifactLaunchDims(art, a, grid, block, &lds, &d)` | Evaluates the grid (in workgroups), the workgroup size (in threads) and the dynamic LDS bytes |
| `jitkcArtifactArgOffsets(art, offsets, cap, &count)` | The offset of each kernel argument, in signature order: descriptor parameters, then fusion parameters |

## 7. Launching

`jitkcLaunch` launches an artifact on your stream:

```c
jitkcStatus_t s = jitkcLaunch(art, a, stream, &d);   /* stream: a hipStream_t; NULL = the null stream */
```

It checks the parameters' facts, packs the arguments, evaluates the launch geometry, loads the code object on the
calling thread's current device if that device does not have it yet, and enqueues the kernel. It does not create
streams and does not synchronize: it returns once the launch is enqueued, and you may destroy `a` then.

- **Modules.** Loaded code objects are kept in a process-wide cache, one module per code object and device,
  shared by every artifact with the same bytes, for the life of the process. Any number of threads may launch
  at once.
- **HIP graphs.** A module cannot be loaded while a stream is capturing. Call `jitkcArtifactPrepare(art, device,
  &d)` before the capture; captured launches then only enqueue the kernel, with the arguments recorded by value.
  A launch during capture of an artifact not prepared for the device returns a diagnostic saying so.
- **The HIP runtime** is loaded on the first `jitkcLaunch` or `jitkcArtifactPrepare`: the copy your process
  already has, else `libamdhip64.so` (`amdhip64_N.dll` on Windows) by its standard names. On Windows a name is
  never looked up in the current directory or `PATH`: it loads from the application's directory, System32 and
  `AddDllDirectory` directories, then `<root>\bin` of an absolute `HIP_PATH`, `ROCM_PATH` or `JITKC_ROCM_PATH`.
  `JITKC_HIP_RUNTIME` names the one library to use, a bare name or an absolute path (a relative path is refused;
  the variable is ignored in secure execution on Linux, like `JITKC_WORKER_PATH`). If it cannot be
  loaded, or a HIP call fails, the status is `JITKC_STATUS_RUNTIME_ERROR` and the diagnostic names the call and
  HIP's message.

To launch with your own HIP calls instead, use the helpers above:

```c
hipModule_t module;
hipFunction_t fn;
hipModuleLoadData(&module, code_object);
hipModuleGetFunction(&fn, module, jitkcArtifactSymbol(art));

void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, kernargs,
                  HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
hipModuleLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
                      lds, stream, NULL, config);
```

Load the module once and reuse it for many launches. HIP copies the kernel-argument buffer when the launch is
enqueued, so you may reuse or free it afterwards.

Reporting of the workspace a kernel needs and of preconditions (such as an output that must be zeroed before
launch) is planned. Until then, kernels that need a workspace or a precondition document it, and the caller
provides it.

## 8. Diagnostics, failure classes and logging

`jitkcDiagMessage(d)` returns the diagnostic text, which is the same text `jitkc` prints. The status says what
kind of failure it was:

| Status | Meaning |
|---|---|
| `JITKC_STATUS_INVALID_ARGUMENT` | A bad handle, an unknown name, or a value of the wrong type |
| `JITKC_STATUS_PARSE_ERROR` | The descriptor or kernel file is malformed |
| `JITKC_STATUS_UNSUPPORTED` | A knob outside its domain, a violated constraint, or a false applicability expression |
| `JITKC_STATUS_GENERATE_ERROR` | The kernel code failed while building the kernel |
| `JITKC_STATUS_COMPILE_ERROR` | Code generation or linking failed |
| `JITKC_STATUS_IO_ERROR` | A file could not be read |
| `JITKC_STATUS_INTERNAL_ERROR` | An internal error |
| `JITKC_STATUS_WORKER_ERROR` | The compile worker crashed, aborted, timed out, exceeded its memory limit, broke the protocol, or could not be started |
| `JITKC_STATUS_RUNTIME_ERROR` | `jitkcLaunch` or `jitkcArtifactPrepare`: the HIP runtime could not be loaded, or a HIP call failed |

For compile failures in or around the worker, `jitkcDiagFailure(d)` gives the failure class:

| Class | Meaning |
|---|---|
| `JITKC_FAILURE_CRASH`, `JITKC_FAILURE_ABORT` | The worker died from a signal or exited unexpectedly, or aborted |
| `JITKC_FAILURE_TIMEOUT` | The compile passed the deadline; the worker was killed |
| `JITKC_FAILURE_INPUT_LIMIT` | An input is over its size limit: a descriptor or kernel file or text, a module, the modules one kernel imports (their total size or number), a fusion request or a knob JSON. Status `JITKC_STATUS_INVALID_ARGUMENT` (`JITKC_STATUS_PARSE_ERROR` from a compile when a module is too large); the diagnostic starts `input limit:` and names the input, its size and the limit. `JITKC_INPUT_LIMITS` changes the limits (`descriptor=8MiB,module=16MiB`; kinds `descriptor`, `kernel`, `module`, `modules`, `module_count`, `fusion`, `knobs`; defaults 4 MiB, 4 MiB, 4 MiB, 64 MiB, 1,024, 1 MiB, 1 MiB; at most 4 GiB for a size and 65,536 for `module_count`; not read in secure execution) |
| `JITKC_FAILURE_MEMORY` | The worker passed its memory limit. The diagnostic names the phase that was growing, the worker's peak RSS and address space, and the kernel, target and knob vector; a hit is a defect to root-cause ([memory policy](../kb/policy/memory.md)) |
| `JITKC_FAILURE_LLD`, `JITKC_FAILURE_LLVM_FATAL` | A linker error, or an LLVM fatal error caught in the worker (status `JITKC_STATUS_COMPILE_ERROR`) |
| `JITKC_FAILURE_PROTOCOL` | A malformed or inconsistent reply from the worker |
| `JITKC_FAILURE_SPAWN` | No worker could be started |

After a worker failure, the worker is replaced and the next compile proceeds normally.

**Failures are remembered.** A compile that fails is recorded, by content key, for the life of the process; the
same request fails again at once without compiling, and `jitkcDiagCached(d)` returns 1. `jitkcNegativeCacheClear()`
forgets these records, for example after you change the worker settings.

**Logging.** The library's own messages (worker starts, worker failures, JIT unavailable) go to a process-wide
callback; by default, warnings and errors go to standard error.

```c
static void on_log(int level, const char* message, void* user) { /* 0 error, 1 warning, 2 info */ }
jitkcSetLogCallback(on_log, NULL);   /* NULL restores the default */
```

Structured diagnostics (records with stage, code, file, line and column) are planned; today a diagnostic is one
message string, and kernel-source errors include the kernel file's line in the text.

## 9. The in-process artifact cache

A successful compile that asked for no emitted text is kept by content key for the life of the process, up to
256 MiB (oldest out first). A later request with the same key returns a copy with no worker round trip; the pool
counters show it as a cache hit. `jitkcArtifactCacheClear()` empties the cache.

## 10. Thread safety

- Any number of threads may call `jitkcCompile` through one context, and may share loaded `jitkcKernel_t` handles
  while doing so. Concurrent compiles give the same bytes as one thread; the robustness tests check this.
- Give each thread its own `jitkcKnobs_t` and `jitkcArgs_t` while it modifies them.
- `jitkcKernelModulesJson`, `jitkcKernelResolveJson` and `jitkcKernelBindJson` may be called concurrently on one
  kernel: each thread gets a string of its own, which lives until that thread's next call of the same function on
  the kernel, or `jitkcKernelDestroy`.
- `jitkcContextWorkerStatsJson` overwrites its string on the next call on the same context; do not make it
  concurrently on one context.
- The log callback, the negative cache, the artifact cache and the module cache of `jitkcLaunch` are process-wide.
  They are released when the library is unloaded, so a host that unloads and loads it again (a hipDNN plugin under
  `HIPDNN_PLUGIN_UNLOAD_EAGER`) does not grow with each cycle; HIP modules `jitkcLaunch` loaded stay with the HIP
  runtime. The caches are never destroyed while the library is loaded, so a thread may still compile or launch
  while the process exits.
- Any number of threads may call `jitkcLaunch` and `jitkcArtifactPrepare` on one artifact.

A written thread-safety contract for every handle is planned together with a library version (SOVERSION) and an
ABI policy.

## The example program

[`examples/c_api_vecadd/main.c`](../examples/c_api_vecadd/main.c) does everything above with the shipped
`vector_add` kernel, in plain C:

1. creates a context with one worker, and loads the kernel;
2. sets knobs, checks them, and shows the diagnostic for an out-of-domain knob;
3. compiles, prints the kernel-argument offsets, launches `c = a + b` on 100,000 elements with `jitkcLaunch` on
   its own stream, and checks every element;
4. compiles with the fusion request above, binds `alpha`, launches, and checks `c = relu(alpha * (a + b))`;
5. saves the fused artifact's code object and metadata, loads them back, and compares the keys;
6. prepares the reloaded artifact on the device, captures a `jitkcLaunch` into a HIP graph, replays it, and
   checks the result;
7. compiles the first variant again, which the in-process cache answers, and prints the pool counters.

It is built with the tests, because it needs HIP, and registered as a `gpu` test:

```bash
ninja -C build jitkc_example_c_api_vecadd
build/examples/jitkc_example_c_api_vecadd                       # target = HIP device 0
build/examples/jitkc_example_c_api_vecadd examples/vector_add/vector_add.jitkcd.json gfx1151
ctest --test-dir build -R jitkc_example_c_api_vecadd
```

On a gfx1151 GPU its output looks like this (keys and timings vary by build):

```text
[jitkc info] compile worker 3396849 started (build/jitkc-worker)
jitkc jitkc-0.0.1+5f0fee611d0a (C API 4), target gfx1151
loaded kernel 'vector_add'
a block of 100 is refused before any compile: unsupported
  knob 'block' = 100 is not in its domain {64, 128, 256, 512}
compiled vector_add: 4176-byte code object, key 66e6da1ced58900e048f1a06bbafa37e
  kernarg offsets (a, b, c, n): 0 8 16 24
  launch vector_add: grid 391 x 1 x 1 workgroups, workgroup 256 x 1 x 1, 0 bytes dynamic LDS
  c = a + b: ok (100000 elements)
compiled fused variant, key 435802dcd192bd5366fda575ec3aae83
  launch vector_add: grid 391 x 1 x 1 workgroups, workgroup 256 x 1 x 1, 0 bytes dynamic LDS
  c = relu(alpha * (a + b)): ok (100000 elements)
reloaded artifact: key matches
  graph replay of the reloaded artifact: ok (100000 elements)
compiled again: key matches
worker pool: {"cache_hits":1,"failures":0,...,"requests":2,"spawn_failures":0,"spawns":1,...}
PASSED
```

The fused variant's kernel-argument segment is 4 bytes larger than the plain one's: `alpha` follows the
descriptor's parameters.

## See also

- [`kb/language/c-api.md`](../kb/language/c-api.md): the call sequence in brief, and the test helpers in `tests/`.
- [Command line](cli.md): the same compiler from the shell and from CMake.
- [hipDNN integration](hipdnn-integration.md): how hipDNN's kernel provider uses this API.
