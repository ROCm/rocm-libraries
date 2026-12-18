/* Copyright © Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * jitkc C API: compile a kernel (descriptor + kernel file + knob values + target) into a
 * code object plus launch metadata, at build time or at runtime. Compiling never touches a GPU. A
 * caller either launches an artifact on its own HIP stream with jitkcLaunch (the library loads the HIP
 * runtime on first use; it has no link-time dependency on it), or loads the code object and launches
 * it itself, using the helpers below to pack kernel arguments and evaluate launch geometry.
 *
 * Conventions: every call returns jitkcStatus_t; objects are opaque and owned by the caller until
 * destroyed; strings returned through out-params stay valid for the life of their owning object.
 * Failing calls optionally return a diagnostic (jitkcDiag_t) that the caller destroys. File paths
 * passed in or returned (descriptorPath, stdDir, modulePaths, workerPath, diagnostics) are UTF-8 on
 * every platform; on Windows a path that is not valid UTF-8 is read in the ANSI code page instead.
 */
#ifndef JITKC_JITKC_H
#define JITKC_JITKC_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(JITKC_BUILDING)
#define JITKC_API __declspec(dllexport)
#else
#define JITKC_API __declspec(dllimport)
#endif
#else
#define JITKC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* NOLINTNEXTLINE(modernize-macro-to-enum): public constant; clients may test it with #if */
#define JITKC_API_VERSION \
    9 /* 9: jitkcCompileOptions_t.flags, JITKC_COMPILE_DEBUG_LINES (source-line tables)
                              8: on Windows, file paths in and out of the API are UTF-8 (they were the ANSI code page);
                              a path that is not valid UTF-8 is still read in the ANSI code page
                              7: jitkcContextJitAvailable; the worker is also searched beside the executable and in the
                              install directory
                              6: names follow hipDNN's C API style: jitkcCamelCase functions, jitkc*_t types,
                              JITKC_STATUS_* status codes, camelCase option fields
                              5: jitkcKernelResolveJson and jitkcKernelBindJson (descriptor lets, tensors and op
                              binding); the schema JSON carries "let", "op" and per-param "tensor"
                              4: jitkcLaunch and jitkcArtifactPrepare (launch on the caller's HIP stream);
                              JITKC_STATUS_RUNTIME_ERROR
                              3: jitkcCompileKey (the content key before compiling); artifact metadata
                              "notes" and "std_version"; std compiled into the library
                              2: compiles always in jitkc-worker (no isolation modes); no jitkc_link_artifacts;
                              no disk cache (cache_dir), an in-process artifact cache instead
                              1: isolation modes, compile worker, failure classes, log callback */

typedef enum JitkcStatus
{
    JITKC_STATUS_SUCCESS = 0,
    JITKC_STATUS_INVALID_ARGUMENT = 1, /* bad handle, unknown name, wrong value type */
    JITKC_STATUS_PARSE_ERROR = 2, /* descriptor or kernel file is malformed */
    JITKC_STATUS_UNSUPPORTED = 3, /* knob outside its domain, constraint or applicability false */
    JITKC_STATUS_GENERATE_ERROR = 4, /* the kernel code failed while building IR */
    JITKC_STATUS_COMPILE_ERROR = 5, /* codegen / link failure */
    JITKC_STATUS_IO_ERROR = 6,
    JITKC_STATUS_INTERNAL_ERROR = 7,
    JITKC_STATUS_WORKER_ERROR
    = 8, /* the compile worker crashed, aborted, timed out, hit its memory cap, broke the
                             protocol, or could not be started; jitkcDiagFailure says which */
    JITKC_STATUS_RUNTIME_ERROR
    = 9 /* jitkcLaunch / jitkcArtifactPrepare: the HIP runtime could not be loaded, or a HIP
                             call failed (the diagnostic names the call and HIP's error) */
} jitkcStatus_t;

/* Why a compile failed in or around its worker (jitkcDiagFailure); JITKC_FAILURE_NONE for ordinary
 * diagnostics. */
typedef enum JitkcFailure
{
    JITKC_FAILURE_NONE = 0,
    JITKC_FAILURE_CRASH = 1, /* signal or unexpected exit */
    JITKC_FAILURE_ABORT = 2,
    JITKC_FAILURE_TIMEOUT = 3, /* past the request deadline; the worker was killed */
    JITKC_FAILURE_MEMORY = 4, /* past the worker's memory cap */
    JITKC_FAILURE_LLD = 5, /* lld error (status JITKC_STATUS_COMPILE_ERROR) */
    JITKC_FAILURE_LLVM_FATAL
    = 6, /* LLVM fatal error, contained (status JITKC_STATUS_COMPILE_ERROR) */
    JITKC_FAILURE_PROTOCOL = 7, /* malformed or inconsistent worker reply, version mismatch */
    JITKC_FAILURE_SPAWN
    = 8, /* JIT unavailable: no worker could be started (status JITKC_STATUS_WORKER_ERROR) */
    JITKC_FAILURE_INPUT_LIMIT
    = 9 /* an input (descriptor, kernel file, module, fusion request, knob JSON) is over its size limit
           (JITKC_INPUT_LIMITS); status JITKC_STATUS_INVALID_ARGUMENT */
} jitkcFailure_t;

typedef struct JitkcContext jitkcContext_t;
typedef struct JitkcKernel jitkcKernel_t; /* a loaded descriptor + kernel file */
typedef struct JitkcKnobs jitkcKnobs_t;
typedef struct JitkcArtifact jitkcArtifact_t;
typedef struct JitkcArgs jitkcArgs_t; /* runtime param values, by descriptor param name */
typedef struct JitkcDiag jitkcDiag_t;

JITKC_API int jitkcApiVersion(void);
JITKC_API const char* jitkcBuildId(void);
JITKC_API const char* jitkcStatusString(jitkcStatus_t s);
/* Hardware facts jitkc uses for a target, as JSON ({"name","wave_size","lds_bytes","has_wmma",
 * "has_mfma","is_rdna","is_cdna","gfx_major","buffer_rsrc_word3","wmma_layout","min_llvm"}), or NULL for a target it does not
 * support. The string lives as long as the process. */
JITKC_API const char* jitkcTargetFactsJson(const char* target);

JITKC_API const char* jitkcDiagMessage(const jitkcDiag_t* d);
JITKC_API void jitkcDiagDestroy(jitkcDiag_t* d);
/* The failure class of a failed compile (JITKC_FAILURE_NONE for ordinary diagnostics). */
JITKC_API jitkcFailure_t jitkcDiagFailure(const jitkcDiag_t* d);
/* 1 when the failure came from the per-process negative cache (the key failed before and was not
 * compiled again), else 0. */
JITKC_API int jitkcDiagCached(const jitkcDiag_t* d);
JITKC_API const char* jitkcFailureString(jitkcFailure_t f);

/* Log sink for the compiler's own messages (worker failures and starts, JIT unavailable). Process-wide;
 * level 0 error, 1 warning, 2 info. NULL restores the default: warnings and errors to stderr. */
typedef void (*jitkcLogFn_t)(int level, const char* message, void* user);
JITKC_API void jitkcSetLogCallback(jitkcLogFn_t fn, void* user);

/* Forgets every remembered compile failure (the per-process negative cache). */
JITKC_API void jitkcNegativeCacheClear(void);

/* In-process artifact cache: a successful jitkcCompile that asked for no emitted text (JITKC_EMIT_*) is
 * kept by content key for the life of the process (bounded to 256 MiB, oldest first out); the next
 * request with that key returns a copy without a worker round trip. The library keeps no disk cache:
 * a consumer persists artifacts itself (jitkcArtifactCodeObject + jitkcArtifactMetadataJson, back
 * with jitkcArtifactLoad) under jitkcArtifactKey. This forgets every cached artifact. */
JITKC_API void jitkcArtifactCacheClear(void);

/* ---- context ---------------------------------------------------------------------------- */

typedef struct JitkcContextOptions
{
    size_t structSize; /* sizeof(jitkcContextOptions_t) */
    /* Modules (jitkc.import). stdDir: a jitkc-std directory for "std.*" names; NULL = the std compiled
     * into the library. modulePaths: extra search roots for other names, searched after the
     * descriptor's own "module_paths". Each module's jkl token stream is part of every artifact
     * key (comment and layout edits do not re-key). */
    const char* stdDir;
    const char* const* modulePaths;
    size_t modulePathCount;
    /* Compile workers: every compile runs in a supervised jitkc-worker process; the
     * library links no code generator. If no worker can be started, jitkcCompile fails with
     * JITKC_STATUS_WORKER_ERROR / JITKC_FAILURE_SPAWN ("JIT unavailable"); there is no in-process fallback.
     * Zero fields take the defaults. The environment overrides: JITKC_WORKER_PATH, JITKC_WORKER_POOL,
     * JITKC_WORKER_DEADLINE_MS, JITKC_WORKER_MEMORY_MB. */
    uint32_t
        workerPoolSize; /* concurrent worker processes, started lazily; default 2. Contexts with the
                                  same worker settings share one pool (and its workers) in a process. */
    uint32_t workerDeadlineMs; /* per compile request; default 120000 */
    uint64_t workerMemoryCapBytes; /* address space per worker; default 4 GiB */
    const char* workerPath; /* jitkc-worker executable; NULL = searched (see below) */
} jitkcContextOptions_t;

JITKC_API jitkcStatus_t jitkcContextCreate(const jitkcContextOptions_t* opts, jitkcContext_t** out);
JITKC_API void jitkcContextDestroy(jitkcContext_t* ctx);
/* Worker pool size and counters as JSON ({"pool_size" (concurrent workers, the environment applied),
 * "spawns","spawn_failures","requests","failures",
 * "negative_hits","cache_hits","round_trip_us","worker_us","last_startup_us","retired","pids":[...]}).
 * "retired": workers that exited by design after a compile that set LLVM options (jitkc.llvm_option);
 * the next compile starts a fresh worker.
 * The string lives until the next call on `ctx` or jitkcContextDestroy. */
JITKC_API const char* jitkcContextWorkerStatsJson(jitkcContext_t* ctx);
/* Whether this context can compile: starts a compile worker (or reuses an idle one). SUCCESS, with
 * *workerPath (optional) the worker executable it ran ("" when the context compiles in its own
 * process; valid until the next call on `ctx` or jitkcContextDestroy); else
 * JITKC_STATUS_WORKER_ERROR with failure JITKC_FAILURE_SPAWN and a diagnostic listing every path
 * searched. The search order: JITKC_WORKER_PATH, else opts->workerPath (alone when set); else beside
 * the library (or the program linking jitkc's client), beside the executable, then the directory
 * jitkc installs the worker to (docs/c-api.md, "Finding the worker"). */
JITKC_API jitkcStatus_t jitkcContextJitAvailable(jitkcContext_t* ctx,
                                                 const char** workerPath,
                                                 jitkcDiag_t** diag);

/* ---- kernels and knobs ------------------------------------------------------------------ */

/* Loads <descriptor>.jitkcd.json and the kernel file it names (resolved relative to it). */
JITKC_API jitkcStatus_t jitkcKernelLoadFile(jitkcContext_t* ctx,
                                            const char* descriptorPath,
                                            jitkcKernel_t** out,
                                            jitkcDiag_t** diag);
/* Loads from memory. */
JITKC_API jitkcStatus_t jitkcKernelLoad(jitkcContext_t* ctx,
                                        const char* descriptorJson,
                                        const char* kernelText,
                                        jitkcKernel_t** out,
                                        jitkcDiag_t** diag);
JITKC_API void jitkcKernelDestroy(jitkcKernel_t* k);
JITKC_API const char* jitkcKernelName(const jitkcKernel_t* k);
/* The descriptor's knob and param schema as JSON (names, types, domains, roles, defaults). */
JITKC_API const char* jitkcKernelSchemaJson(const jitkcKernel_t* k);
/* The modules the kernel imports (transitively, every string-literal jitkc.import), resolved as a
 * compile in `ctx` resolves them: {"modules":[{"name","path","bundle_path"}],"missing":[{"name",
 * "searched"}]}. bundle_path is where the module goes in a bundle directory "jitkc_modules" beside a
 * descriptor ("std/wmma.lua"); the compiler searches such a bundle last. The string belongs to `k` and the
 * calling thread: it lives until this thread's next jitkcKernelModulesJson call on `k`, or
 * jitkcKernelDestroy. Thread-safe: several threads may call it (and jitkcKernelResolveJson,
 * jitkcKernelBindJson) on one kernel at once; each gets a string of its own. */
JITKC_API jitkcStatus_t jitkcKernelModulesJson(jitkcContext_t* ctx,
                                               const jitkcKernel_t* k,
                                               const char** out,
                                               jitkcDiag_t** diag);

JITKC_API jitkcStatus_t jitkcKnobsCreate(const jitkcKernel_t* k, jitkcKnobs_t** out);
JITKC_API void jitkcKnobsDestroy(jitkcKnobs_t* kn);
JITKC_API jitkcStatus_t jitkcKnobsSetInt(jitkcKnobs_t* kn,
                                         const char* name,
                                         int64_t v,
                                         jitkcDiag_t** diag);
JITKC_API jitkcStatus_t jitkcKnobsSetBool(jitkcKnobs_t* kn,
                                          const char* name,
                                          int v,
                                          jitkcDiag_t** diag);
JITKC_API jitkcStatus_t jitkcKnobsSetEnum(jitkcKnobs_t* kn,
                                          const char* name,
                                          const char* v,
                                          jitkcDiag_t** diag);
/* Sets several knobs from a JSON object, e.g. {"block":256,"dtype":"f16"}. */
JITKC_API jitkcStatus_t jitkcKnobsSetJson(jitkcKnobs_t* kn, const char* json, jitkcDiag_t** diag);

/* Checks knob domains and descriptor constraints for a target without compiling. */
JITKC_API jitkcStatus_t jitkcCheck(const jitkcKernel_t* k,
                                   const jitkcKnobs_t* kn,
                                   const char* target,
                                   jitkcDiag_t** diag);

/* ---- compile ---------------------------------------------------------------------------- */

enum
{
    JITKC_EMIT_BIR = 1u << 0, /* keep the BIR text */
    JITKC_EMIT_LLVM = 1u << 1, /* keep optimized LLVM IR text */
    JITKC_EMIT_ISA = 1u << 2 /* keep the disassembly */
};

enum
{
    /* Source-line tables: the code object carries DWARF .debug_* sections that map each instruction to
     * the kernel-file line (and, as an inline frame, the module line) that built it, for profilers'
     * thread trace and PC sampling (rocprofv3 --att) and llvm-objdump --line-numbers. The code itself
     * is unchanged; the content key differs. JITKC_DEBUG_LINES=1 in the environment sets it for every
     * compile. */
    JITKC_COMPILE_DEBUG_LINES = 1u << 0
};

typedef struct JitkcCompileOptions
{
    size_t structSize; /* sizeof(jitkcCompileOptions_t) */
    uint32_t emit; /* JITKC_EMIT_* bits */
    /* Fusion request (schema jitkc.fusion/v0): pointwise chains attached to the hook points
     * the kernel's descriptor declares, plus any extra params they read. NULL = unfused. */
    const char* fusionJson;
    uint32_t flags; /* JITKC_COMPILE_* bits (API version 9; a smaller structSize means 0) */
} jitkcCompileOptions_t;

/* target: a processor ("gfx1151", "gfx950") or generic target ("gfx11-generic").
 * Thread-safe: any number of threads may compile through one context. The in-process artifact
 * cache and the negative cache are checked in the calling process, a miss goes to a pooled
 * worker, and a worker failure returns JITKC_STATUS_WORKER_ERROR (or JITKC_STATUS_COMPILE_ERROR for lld and LLVM
 * fatal errors) with the failure class in the diagnostic; the host process is never at risk. A key
 * that failed once fails again from the negative cache without compiling. */
JITKC_API jitkcStatus_t jitkcCompile(jitkcContext_t* ctx,
                                     const jitkcKernel_t* k,
                                     const jitkcKnobs_t* kn,
                                     const char* target,
                                     const jitkcCompileOptions_t* opts,
                                     jitkcArtifact_t** out,
                                     jitkcDiag_t** diag);
JITKC_API void jitkcArtifactDestroy(jitkcArtifact_t* a);

/* The content key jitkcCompile would give this request (the same 32 hex digits as jitkcArtifactKey), without
 * compiling: a consumer looks up its own persistent cache (jitkcArtifactLoad) before paying for a worker
 * round trip. The key covers the descriptor, kernel text, module token streams and the std version, knobs,
 * target, fusion request, line tables (JITKC_COMPILE_DEBUG_LINES or JITKC_DEBUG_LINES=1) and the worker's
 * toolchain; the emit flags do not change it. Learning the
 * toolchain may start one compile worker once per process (no compile runs). Pre-codegen errors (unknown
 * target, knob domain, std pin) are returned as jitkcCompile returns them. key: at least JITKC_KEY_BYTES. */
/* NOLINTNEXTLINE(modernize-macro-to-enum): public constant; clients may use it in #if and array bounds */
#define JITKC_KEY_BYTES 33
JITKC_API jitkcStatus_t jitkcCompileKey(jitkcContext_t* ctx,
                                        const jitkcKernel_t* k,
                                        const jitkcKnobs_t* kn,
                                        const char* target,
                                        const jitkcCompileOptions_t* opts,
                                        char* key,
                                        size_t cap,
                                        jitkcDiag_t** diag);

JITKC_API jitkcStatus_t jitkcArtifactCodeObject(const jitkcArtifact_t* a,
                                                const void** bytes,
                                                size_t* size);
JITKC_API const char* jitkcArtifactSymbol(const jitkcArtifact_t* a);
/* Launch metadata (schema jitkc.artifact/v0): params with kernarg offsets, workgroup size,
 * grid formulas, resources, knobs, target, key; "std_version" when the kernel imports jitkc-std; "notes"
 * (an object of JSON values the kernel or std published with jitkc.note, e.g. layouts for tools). */
JITKC_API const char* jitkcArtifactMetadataJson(const jitkcArtifact_t* a);
/* Content key: identical inputs and compiler build give the identical key and bytes. */
JITKC_API const char* jitkcArtifactKey(const jitkcArtifact_t* a);
/* "bir", "llvm" or "isa"; NULL if not emitted. */
JITKC_API const char* jitkcArtifactText(const jitkcArtifact_t* a, const char* what);
/* Loads a previously written artifact (code object + metadata JSON). When the metadata carries
 * code_object.fnv1a64 (every compile writes it), the code object's digest must equal it, else
 * JITKC_STATUS_INVALID_ARGUMENT: the bytes are not the ones the metadata describes. The digest is an
 * integrity check against damaged or swapped files, not authentication. */
JITKC_API jitkcStatus_t jitkcArtifactLoad(const void* codeObject,
                                          size_t size,
                                          const char* metadataJson,
                                          jitkcArtifact_t** out,
                                          jitkcDiag_t** diag);

/* ---- launching helpers ------------------------------------------------------------------ */

JITKC_API jitkcStatus_t jitkcArgsCreate(jitkcArgs_t** out);
JITKC_API void jitkcArgsDestroy(jitkcArgs_t* a);
JITKC_API jitkcStatus_t jitkcArgsSetPtr(jitkcArgs_t* a, const char* name, const void* p);
JITKC_API jitkcStatus_t jitkcArgsSetInt(jitkcArgs_t* a, const char* name, int64_t v);
JITKC_API jitkcStatus_t jitkcArgsSetFloat(jitkcArgs_t* a, const char* name, double v);

/* Applicability without compiling: knob domains and constraints for the target, then the
 * descriptor's param facts and applicability for these runtime values, then the launch: every grid and
 * workgroup extent at least 1, at most 1024 threads a workgroup, and at most 2^32 - 1 work items along an
 * axis (JITKC_STATUS_UNSUPPORTED otherwise). Expressions naming a param absent from args are skipped, so a
 * caller may check with the problem values it has. */
JITKC_API jitkcStatus_t jitkcKernelCheckArgs(const jitkcKernel_t* k,
                                             const jitkcKnobs_t* kn,
                                             const char* target,
                                             const jitkcArgs_t* args,
                                             jitkcDiag_t** diag);

/* Evaluates the descriptor's lets and each pointer param's tensor (dims and element strides; packed
 * row-major strides where the descriptor gives none) for a knob assignment (defaults for knobs not set;
 * domains and constraints are checked) and runtime values: {"let": {name: value}, "tensors": {param:
 * {"dims": [...], "strides": [...]}}}. A value whose expression names a param absent from args is null,
 * so a caller can resolve with the values it has. The string lives until this thread's next
 * jitkcKernelResolveJson call on `k`, or jitkcKernelDestroy (thread-safe, as jitkcKernelModulesJson). */
JITKC_API jitkcStatus_t jitkcKernelResolveJson(const jitkcKernel_t* k,
                                               const jitkcKnobs_t* kn,
                                               const char* target,
                                               const jitkcArgs_t* args,
                                               const char** out,
                                               jitkcDiag_t** diag);

/* The kernel's runtime names for one problem of its operation (the descriptor's "op"): problem_json is
 * an object of role values (integers, booleans, strings; a float role binds only by bare name). Returns
 * {"op": name, "values": {kernel name: value}}: each op.bind entry evaluated over the roles, the knobs
 * of `kn` (NULL: no knobs, so entries that read one are null) and target facts; each param or struct
 * field absent from bind with a role of its own name; and pointer params as the name of the tensor role they
 * read.
 * An entry naming a role absent from the problem is null. A false op.require is JITKC_STATUS_UNSUPPORTED.
 * A descriptor without "op" is JITKC_STATUS_INVALID_ARGUMENT. The string lives until this thread's next
 * jitkcKernelBindJson call on `k`, or jitkcKernelDestroy (thread-safe, as jitkcKernelModulesJson). */
JITKC_API jitkcStatus_t jitkcKernelBindJson(const jitkcKernel_t* k,
                                            const jitkcKnobs_t* kn,
                                            const char* target,
                                            const char* problemJson,
                                            const char** out,
                                            jitkcDiag_t** diag);

/* Kernarg offset of each kernel argument, in signature order (descriptor params, then fusion params). */
JITKC_API jitkcStatus_t jitkcArtifactArgOffsets(const jitkcArtifact_t* a,
                                                uint32_t* offsets,
                                                size_t cap,
                                                size_t* count);

/* Checks param facts and applicability for these runtime values. */
JITKC_API jitkcStatus_t jitkcArtifactCheckArgs(const jitkcArtifact_t* a,
                                               const jitkcArgs_t* args,
                                               jitkcDiag_t** diag);
/* Packs the explicit kernel arguments into buf (zero-filled up to the kernarg segment size).
 * Pass buf=NULL to query the size. */
JITKC_API jitkcStatus_t jitkcArtifactPackKernargs(const jitkcArtifact_t* a,
                                                  const jitkcArgs_t* args,
                                                  void* buf,
                                                  size_t cap,
                                                  size_t* size,
                                                  jitkcDiag_t** diag);
/* Evaluates launch geometry: grid in workgroups, workgroup size in threads, dynamic LDS bytes. */
JITKC_API jitkcStatus_t jitkcArtifactLaunchDims(const jitkcArtifact_t* a,
                                                const jitkcArgs_t* args,
                                                uint32_t grid[3],
                                                uint32_t block[3],
                                                uint32_t* dynamicLds,
                                                jitkcDiag_t** diag);

/* ---- launching on the caller's stream ------------------------------------------------------ */

/* The HIP runtime (libamdhip64 / amdhip64_N.dll) is loaded on the first call of these two functions, from
 * the copy the process already has or by its standard name (JITKC_HIP_RUNTIME overrides the path); the library
 * has no link-time dependency on it, so compiling needs neither HIP nor a GPU. Code objects are loaded into a
 * process-wide module cache, one module per (code object, symbol, device), shared by every artifact with the
 * same bytes and kept for the life of the process. Both functions are thread-safe; neither creates a stream
 * nor synchronizes. */

/* Loads the artifact's code object on HIP device `device` ahead of time, so that jitkcLaunch on that device does
 * no module load: call it before capturing a HIP graph (a module load is not allowed during stream capture). The
 * calling thread's current device is unchanged on return. */
JITKC_API jitkcStatus_t jitkcArtifactPrepare(const jitkcArtifact_t* a,
                                             int device,
                                             jitkcDiag_t** diag);

/* Launches the artifact on `stream` (a hipStream_t; NULL = the null stream) on the calling thread's current
 * device: checks the param facts and applicability for `args` (jitkcArtifactCheckArgs), packs the kernel
 * arguments, evaluates grid, workgroup and dynamic LDS, loads the module if this device has none yet, and
 * enqueues hipModuleLaunchKernel. Args whose names, kinds and integer values equal the last ones that passed
 * on this artifact reuse that check and geometry (pointers and floats enter no expression), so a repeated
 * launch only packs and enqueues. It returns after the enqueue (no synchronization); `args` may be destroyed
 * then. Capturable into a HIP graph once the artifact is prepared for the device. A HIP failure returns
 * JITKC_STATUS_RUNTIME_ERROR with the call and HIP's message. */
JITKC_API jitkcStatus_t jitkcLaunch(const jitkcArtifact_t* a,
                                    const jitkcArgs_t* args,
                                    void* stream,
                                    jitkcDiag_t** diag);

#ifdef __cplusplus
}
#endif

#endif /* JITKC_JITKC_H */
