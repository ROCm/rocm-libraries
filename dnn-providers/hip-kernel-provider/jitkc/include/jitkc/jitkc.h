/* Copyright © Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * jitkc C API: compile a kernel (descriptor + kernel file + knob values + target) into a
 * code object plus launch metadata, at build time or at runtime. Compiling never touches a GPU. A
 * caller either launches an artifact on its own HIP stream with jitkc_launch (the library loads the HIP
 * runtime on first use; it has no link-time dependency on it), or loads the code object and launches
 * it itself, using the helpers below to pack kernel arguments and evaluate launch geometry.
 *
 * Conventions: every call returns jitkc_status; objects are opaque and owned by the caller until
 * destroyed; strings returned through out-params stay valid for the life of their owning object.
 * Failing calls optionally return a diagnostic (jitkc_diag) that the caller destroys.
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

#define JITKC_API_VERSION \
    5 /* 5: jitkc_kernel_resolve_json and jitkc_kernel_bind_json (descriptor lets, tensors and op
                              binding); the schema JSON carries "let", "op" and per-param "tensor"
                              4: jitkc_launch and jitkc_artifact_prepare (launch on the caller's HIP stream);
                              JITKC_ERROR_RUNTIME
                              3: jitkc_compile_key (the content key before compiling); artifact metadata
                              "notes" and "std_version"; std compiled into the library
                              2: compiles always in jitkc-worker (no isolation modes); no jitkc_link_artifacts;
                              no disk cache (cache_dir), an in-process artifact cache instead
                              1: isolation modes, compile worker, failure classes, log callback */

typedef enum jitkc_status
{
    JITKC_OK = 0,
    JITKC_ERROR_INVALID_ARGUMENT = 1, /* bad handle, unknown name, wrong value type */
    JITKC_ERROR_PARSE = 2, /* descriptor or kernel file is malformed */
    JITKC_ERROR_UNSUPPORTED = 3, /* knob outside its domain, constraint or applicability false */
    JITKC_ERROR_GENERATE = 4, /* the kernel code failed while building IR */
    JITKC_ERROR_COMPILE = 5, /* codegen / link failure */
    JITKC_ERROR_IO = 6,
    JITKC_ERROR_INTERNAL = 7,
    JITKC_ERROR_WORKER
    = 8, /* the compile worker crashed, aborted, timed out, hit its memory cap, broke the
                             protocol, or could not be started; jitkc_diag_failure says which */
    JITKC_ERROR_RUNTIME
    = 9 /* jitkc_launch / jitkc_artifact_prepare: the HIP runtime could not be loaded, or a HIP
                             call failed (the diagnostic names the call and HIP's error) */
} jitkc_status;

/* Why a compile failed in or around its worker (jitkc_diag_failure); JITKC_FAILURE_NONE for ordinary
 * diagnostics. */
typedef enum jitkc_failure
{
    JITKC_FAILURE_NONE = 0,
    JITKC_FAILURE_CRASH = 1, /* signal or unexpected exit */
    JITKC_FAILURE_ABORT = 2,
    JITKC_FAILURE_TIMEOUT = 3, /* past the request deadline; the worker was killed */
    JITKC_FAILURE_MEMORY = 4, /* past the worker's memory cap */
    JITKC_FAILURE_LLD = 5, /* lld error (status JITKC_ERROR_COMPILE) */
    JITKC_FAILURE_LLVM_FATAL = 6, /* LLVM fatal error, contained (status JITKC_ERROR_COMPILE) */
    JITKC_FAILURE_PROTOCOL = 7, /* malformed or inconsistent worker reply, version mismatch */
    JITKC_FAILURE_SPAWN
    = 8 /* JIT unavailable: no worker could be started (status JITKC_ERROR_WORKER) */
} jitkc_failure;

typedef struct jitkc_context jitkc_context;
typedef struct jitkc_kernel jitkc_kernel; /* a loaded descriptor + kernel file */
typedef struct jitkc_knobs jitkc_knobs;
typedef struct jitkc_artifact jitkc_artifact;
typedef struct jitkc_args jitkc_args; /* runtime param values, by descriptor param name */
typedef struct jitkc_diag jitkc_diag;

JITKC_API int jitkc_api_version(void);
JITKC_API const char* jitkc_build_id(void);
JITKC_API const char* jitkc_status_string(jitkc_status s);
/* Hardware facts jitkc uses for a target, as JSON ({"name","wave_size","lds_bytes","has_wmma",
 * "has_mfma","is_rdna","is_cdna","gfx_major","buffer_rsrc_word3","wmma_layout","min_llvm"}), or NULL for a target it does not
 * support. The string lives as long as the process. */
JITKC_API const char* jitkc_target_facts_json(const char* target);

JITKC_API const char* jitkc_diag_message(const jitkc_diag* d);
JITKC_API void jitkc_diag_destroy(jitkc_diag* d);
/* The failure class of a failed compile (JITKC_FAILURE_NONE for ordinary diagnostics). */
JITKC_API jitkc_failure jitkc_diag_failure(const jitkc_diag* d);
/* 1 when the failure came from the per-process negative cache (the key failed before and was not
 * compiled again), else 0. */
JITKC_API int jitkc_diag_cached(const jitkc_diag* d);
JITKC_API const char* jitkc_failure_string(jitkc_failure f);

/* Log sink for the compiler's own messages (worker failures and starts, JIT unavailable). Process-wide;
 * level 0 error, 1 warning, 2 info. NULL restores the default: warnings and errors to stderr. */
typedef void (*jitkc_log_fn)(int level, const char* message, void* user);
JITKC_API void jitkc_set_log_callback(jitkc_log_fn fn, void* user);

/* Forgets every remembered compile failure (the per-process negative cache). */
JITKC_API void jitkc_negative_cache_clear(void);

/* In-process artifact cache: a successful jitkc_compile that asked for no emitted text (JITKC_EMIT_*) is
 * kept by content key for the life of the process (bounded to 256 MiB, oldest first out); the next
 * request with that key returns a copy without a worker round trip. The library keeps no disk cache:
 * a consumer persists artifacts itself (jitkc_artifact_code_object + jitkc_artifact_metadata_json, back
 * with jitkc_artifact_load) under jitkc_artifact_key. This forgets every cached artifact. */
JITKC_API void jitkc_artifact_cache_clear(void);

/* ---- context ---------------------------------------------------------------------------- */

typedef struct jitkc_context_options
{
    size_t struct_size; /* sizeof(jitkc_context_options) */
    /* Modules (jitkc.import). std_dir: a jitkc-std directory for "std.*" names; NULL = the std compiled
     * into the library. module_paths: extra search roots for other names, searched after the
     * descriptor's own "module_paths". Each module's Lua token stream is part of every artifact
     * key (comment and layout edits do not re-key). */
    const char* std_dir;
    const char* const* module_paths;
    size_t module_path_count;
    /* Compile workers: every compile runs in a supervised jitkc-worker process; the
     * library links no code generator. If no worker can be started, jitkc_compile fails with
     * JITKC_ERROR_WORKER / JITKC_FAILURE_SPAWN ("JIT unavailable"); there is no in-process fallback.
     * Zero fields take the defaults. The environment overrides: JITKC_WORKER_PATH, JITKC_WORKER_POOL,
     * JITKC_WORKER_DEADLINE_MS, JITKC_WORKER_MEMORY_MB. */
    uint32_t
        worker_pool_size; /* concurrent worker processes, started lazily; default 2. Contexts with the
                                  same worker settings share one pool (and its workers) in a process. */
    uint32_t worker_deadline_ms; /* per compile request; default 120000 */
    uint64_t worker_memory_cap_bytes; /* address space per worker; default 4 GiB */
    const char* worker_path; /* jitkc-worker executable; NULL = beside the library */
} jitkc_context_options;

JITKC_API jitkc_status jitkc_context_create(const jitkc_context_options* opts, jitkc_context** out);
JITKC_API void jitkc_context_destroy(jitkc_context* ctx);
/* Worker pool counters as JSON ({"spawns","spawn_failures","requests","failures",
 * "negative_hits","cache_hits","round_trip_us","worker_us","last_startup_us","retired","pids":[...]}).
 * "retired": workers that exited by design after a compile that set LLVM options (jitkc.llvm_option);
 * the next compile starts a fresh worker.
 * The string lives until the next call on `ctx` or jitkc_context_destroy. */
JITKC_API const char* jitkc_context_worker_stats_json(jitkc_context* ctx);

/* ---- kernels and knobs ------------------------------------------------------------------ */

/* Loads <descriptor>.jitkcd.json and the kernel file it names (resolved relative to it). */
JITKC_API jitkc_status jitkc_kernel_load_file(jitkc_context* ctx,
                                              const char* descriptor_path,
                                              jitkc_kernel** out,
                                              jitkc_diag** diag);
/* Loads from memory. */
JITKC_API jitkc_status jitkc_kernel_load(jitkc_context* ctx,
                                         const char* descriptor_json,
                                         const char* kernel_text,
                                         jitkc_kernel** out,
                                         jitkc_diag** diag);
JITKC_API void jitkc_kernel_destroy(jitkc_kernel* k);
JITKC_API const char* jitkc_kernel_name(const jitkc_kernel* k);
/* The descriptor's knob and param schema as JSON (names, types, domains, roles, defaults). */
JITKC_API const char* jitkc_kernel_schema_json(const jitkc_kernel* k);
/* The modules the kernel imports (transitively, every string-literal jitkc.import), resolved as a
 * compile in `ctx` resolves them: {"modules":[{"name","path","bundle_path"}],"missing":[{"name",
 * "searched"}]}. bundle_path is where the module goes in a bundle directory "jitkc_modules" beside a
 * descriptor ("std/wmma.lua"); the compiler searches such a bundle last. The string lives until the
 * next call on `k` or jitkc_kernel_destroy. */
JITKC_API jitkc_status jitkc_kernel_modules_json(jitkc_context* ctx,
                                                 const jitkc_kernel* k,
                                                 const char** out,
                                                 jitkc_diag** diag);

JITKC_API jitkc_status jitkc_knobs_create(const jitkc_kernel* k, jitkc_knobs** out);
JITKC_API void jitkc_knobs_destroy(jitkc_knobs* kn);
JITKC_API jitkc_status jitkc_knobs_set_int(jitkc_knobs* kn,
                                           const char* name,
                                           int64_t v,
                                           jitkc_diag** diag);
JITKC_API jitkc_status jitkc_knobs_set_bool(jitkc_knobs* kn,
                                            const char* name,
                                            int v,
                                            jitkc_diag** diag);
JITKC_API jitkc_status jitkc_knobs_set_enum(jitkc_knobs* kn,
                                            const char* name,
                                            const char* v,
                                            jitkc_diag** diag);
/* Sets several knobs from a JSON object, e.g. {"block":256,"dtype":"f16"}. */
JITKC_API jitkc_status jitkc_knobs_set_json(jitkc_knobs* kn, const char* json, jitkc_diag** diag);

/* Checks knob domains and descriptor constraints for a target without compiling. */
JITKC_API jitkc_status jitkc_check(const jitkc_kernel* k,
                                   const jitkc_knobs* kn,
                                   const char* target,
                                   jitkc_diag** diag);

/* ---- compile ---------------------------------------------------------------------------- */

enum
{
    JITKC_EMIT_BIR = 1u << 0, /* keep the BIR text */
    JITKC_EMIT_LLVM = 1u << 1, /* keep optimized LLVM IR text */
    JITKC_EMIT_ISA = 1u << 2 /* keep the disassembly */
};

typedef struct jitkc_compile_options
{
    size_t struct_size; /* sizeof(jitkc_compile_options) */
    uint32_t emit; /* JITKC_EMIT_* bits */
    /* Fusion request (schema jitkc.fusion/v0): pointwise chains attached to the hook points
     * the kernel's descriptor declares, plus any extra params they read. NULL = unfused. */
    const char* fusion_json;
} jitkc_compile_options;

/* target: a processor ("gfx1151", "gfx950") or generic target ("gfx11-generic").
 * Thread-safe: any number of threads may compile through one context. The in-process artifact
 * cache and the negative cache are checked in the calling process, a miss goes to a pooled
 * worker, and a worker failure returns JITKC_ERROR_WORKER (or JITKC_ERROR_COMPILE for lld and LLVM
 * fatal errors) with the failure class in the diagnostic; the host process is never at risk. A key
 * that failed once fails again from the negative cache without compiling. */
JITKC_API jitkc_status jitkc_compile(jitkc_context* ctx,
                                     const jitkc_kernel* k,
                                     const jitkc_knobs* kn,
                                     const char* target,
                                     const jitkc_compile_options* opts,
                                     jitkc_artifact** out,
                                     jitkc_diag** diag);
JITKC_API void jitkc_artifact_destroy(jitkc_artifact* a);

/* The content key jitkc_compile would give this request (the same 32 hex digits as jitkc_artifact_key), without
 * compiling: a consumer looks up its own persistent cache (jitkc_artifact_load) before paying for a worker
 * round trip. The key covers the descriptor, kernel text, module token streams and the std version, knobs,
 * target, fusion request and the worker's toolchain; the emit flags do not change it. Learning the
 * toolchain may start one compile worker once per process (no compile runs). Pre-codegen errors (unknown
 * target, knob domain, std pin) are returned as jitkc_compile returns them. key: at least JITKC_KEY_BYTES. */
#define JITKC_KEY_BYTES 33
JITKC_API jitkc_status jitkc_compile_key(jitkc_context* ctx,
                                         const jitkc_kernel* k,
                                         const jitkc_knobs* kn,
                                         const char* target,
                                         const jitkc_compile_options* opts,
                                         char* key,
                                         size_t cap,
                                         jitkc_diag** diag);

JITKC_API jitkc_status jitkc_artifact_code_object(const jitkc_artifact* a,
                                                  const void** bytes,
                                                  size_t* size);
JITKC_API const char* jitkc_artifact_symbol(const jitkc_artifact* a);
/* Launch metadata (schema jitkc.artifact/v0): params with kernarg offsets, workgroup size,
 * grid formulas, resources, knobs, target, key; "std_version" when the kernel imports jitkc-std; "notes"
 * (an object of JSON values the kernel or std published with jitkc.note, e.g. layouts for tools). */
JITKC_API const char* jitkc_artifact_metadata_json(const jitkc_artifact* a);
/* Content key: identical inputs and compiler build give the identical key and bytes. */
JITKC_API const char* jitkc_artifact_key(const jitkc_artifact* a);
/* "bir", "llvm" or "isa"; NULL if not emitted. */
JITKC_API const char* jitkc_artifact_text(const jitkc_artifact* a, const char* what);
/* Loads a previously written artifact (code object + metadata JSON). */
JITKC_API jitkc_status jitkc_artifact_load(const void* code_object,
                                           size_t size,
                                           const char* metadata_json,
                                           jitkc_artifact** out,
                                           jitkc_diag** diag);

/* ---- launching helpers ------------------------------------------------------------------ */

JITKC_API jitkc_status jitkc_args_create(jitkc_args** out);
JITKC_API void jitkc_args_destroy(jitkc_args* a);
JITKC_API jitkc_status jitkc_args_set_ptr(jitkc_args* a, const char* name, const void* p);
JITKC_API jitkc_status jitkc_args_set_int(jitkc_args* a, const char* name, int64_t v);
JITKC_API jitkc_status jitkc_args_set_float(jitkc_args* a, const char* name, double v);

/* Applicability without compiling: knob domains and constraints for the target, then the
 * descriptor's param facts and applicability for these runtime values. Expressions naming a
 * param absent from args are skipped, so a caller may check with the problem values it has. */
JITKC_API jitkc_status jitkc_kernel_check_args(const jitkc_kernel* k,
                                               const jitkc_knobs* kn,
                                               const char* target,
                                               const jitkc_args* args,
                                               jitkc_diag** diag);

/* Evaluates the descriptor's lets and each pointer param's tensor (dims and element strides; packed
 * row-major strides where the descriptor gives none) for a knob assignment (defaults for knobs not set;
 * domains and constraints are checked) and runtime values: {"let": {name: value}, "tensors": {param:
 * {"dims": [...], "strides": [...]}}}. A value whose expression names a param absent from args is null,
 * so a caller can resolve with the values it has. The string lives until the next call on `k` or
 * jitkc_kernel_destroy. */
JITKC_API jitkc_status jitkc_kernel_resolve_json(const jitkc_kernel* k,
                                                 const jitkc_knobs* kn,
                                                 const char* target,
                                                 const jitkc_args* args,
                                                 const char** out,
                                                 jitkc_diag** diag);

/* The kernel's runtime names for one problem of its operation (the descriptor's "op"): problem_json is
 * an object of role values (integers, booleans, strings; a float role binds only by bare name). Returns
 * {"op": name, "values": {kernel name: value}}: each op.bind entry evaluated over the roles, the knobs
 * of `kn` (NULL: no knobs, so entries that read one are null) and target facts; each param or struct
 * field absent from bind with a role of its own name; and pointer params as the name of the tensor role they
 * read.
 * An entry naming a role absent from the problem is null. A false op.require is JITKC_ERROR_UNSUPPORTED.
 * A descriptor without "op" is JITKC_ERROR_INVALID_ARGUMENT. The string lives until the next call on `k`
 * or jitkc_kernel_destroy. */
JITKC_API jitkc_status jitkc_kernel_bind_json(const jitkc_kernel* k,
                                              const jitkc_knobs* kn,
                                              const char* target,
                                              const char* problem_json,
                                              const char** out,
                                              jitkc_diag** diag);

/* Kernarg offset of each kernel argument, in signature order (descriptor params, then fusion params). */
JITKC_API jitkc_status jitkc_artifact_arg_offsets(const jitkc_artifact* a,
                                                  uint32_t* offsets,
                                                  size_t cap,
                                                  size_t* count);

/* Checks param facts and applicability for these runtime values. */
JITKC_API jitkc_status jitkc_artifact_check_args(const jitkc_artifact* a,
                                                 const jitkc_args* args,
                                                 jitkc_diag** diag);
/* Packs the explicit kernel arguments into buf (zero-filled up to the kernarg segment size).
 * Pass buf=NULL to query the size. */
JITKC_API jitkc_status jitkc_artifact_pack_kernargs(const jitkc_artifact* a,
                                                    const jitkc_args* args,
                                                    void* buf,
                                                    size_t cap,
                                                    size_t* size,
                                                    jitkc_diag** diag);
/* Evaluates launch geometry: grid in workgroups, workgroup size in threads, dynamic LDS bytes. */
JITKC_API jitkc_status jitkc_artifact_launch_dims(const jitkc_artifact* a,
                                                  const jitkc_args* args,
                                                  uint32_t grid[3],
                                                  uint32_t block[3],
                                                  uint32_t* dynamic_lds,
                                                  jitkc_diag** diag);

/* ---- launching on the caller's stream ------------------------------------------------------ */

/* The HIP runtime (libamdhip64 / amdhip64_N.dll) is loaded on the first call of these two functions, from
 * the copy the process already has or by its standard name (JITKC_HIP_RUNTIME overrides the path); the library
 * has no link-time dependency on it, so compiling needs neither HIP nor a GPU. Code objects are loaded into a
 * process-wide module cache, one module per (code object, symbol, device), shared by every artifact with the
 * same bytes and kept for the life of the process. Both functions are thread-safe; neither creates a stream
 * nor synchronizes. */

/* Loads the artifact's code object on HIP device `device` ahead of time, so that jitkc_launch on that device does
 * no module load: call it before capturing a HIP graph (a module load is not allowed during stream capture). The
 * calling thread's current device is unchanged on return. */
JITKC_API jitkc_status jitkc_artifact_prepare(const jitkc_artifact* a,
                                              int device,
                                              jitkc_diag** diag);

/* Launches the artifact on `stream` (a hipStream_t; NULL = the null stream) on the calling thread's current
 * device: checks the param facts and applicability for `args` (jitkc_artifact_check_args), packs the kernel
 * arguments, evaluates grid, workgroup and dynamic LDS, loads the module if this device has none yet, and
 * enqueues hipModuleLaunchKernel. It returns after the enqueue (no synchronization); `args` may be destroyed
 * then. Capturable into a HIP graph once the artifact is prepared for the device. A HIP failure returns
 * JITKC_ERROR_RUNTIME with the call and HIP's message. */
JITKC_API jitkc_status jitkc_launch(const jitkc_artifact* a,
                                    const jitkc_args* args,
                                    void* stream,
                                    jitkc_diag** diag);

#ifdef __cplusplus
}
#endif

#endif /* JITKC_JITKC_H */
