# The C API from a test or host program

Header: `B/include/jitkc/jitkc.h` (read it for signatures; this page is the call sequence).
Library: `libjitkc.so` in the build dir. It links no LLVM: every `jitkc_compile` runs in a supervised
`jitkc-worker` process, found beside the library (or `JITKC_WORKER_PATH`). If no worker can be started the compile fails
with `JITKC_ERROR_WORKER`, failure class `JITKC_FAILURE_SPAWN` and a `JIT unavailable: ...` diagnostic; there is no
in-process fallback. `jitkc` (CLI, AOT) compiles through `jitkc-worker` too, with the same limits and bytes. The API
is single-kernel: one descriptor + `.jitkc` is one kernel; chain launches yourself.
Caching: successful compiles without emitted text are kept in a process-wide in-process artifact cache by content key
(`jitkc_artifact_cache_clear()` forgets them). There is no disk cache in the library: to persist, store
`jitkc_artifact_code_object` + `jitkc_artifact_metadata_json` under `jitkc_artifact_key` and reload with `jitkc_artifact_load`.
`jitkc --cache DIR` is a CLI-only disk cache. **Check a persistent cache before compiling:**
`jitkc_compile_key(ctx, k, kn, target, opts, key, JITKC_KEY_BYTES, &diag)` returns the key `jitkc_compile` would give
(it may start one worker once per process to learn the code generator's toolchain; no compile runs);
`jitkc key D.jitkcd.json --target T --knobs '{..}'` prints it. Metadata also carries `"std_version"` (kernels
that import std) and `"notes"` (JSON values the kernel or std published with `jitkc.note`, e.g. std.mma's lane
maps from `mma.publish`: opaque to the compiler, for tools).
`jitkc_launch` loads the HIP runtime on first use (the process's copy, else `libamdhip64.so`; `JITKC_HIP_RUNTIME`
names it); the library never links it, so compiles need no GPU runtime. Modules are cached process-wide per
(code object, device). `jitkc_build_id()` is the source commit of the build (`-dirty` for a modified tree) and is
part of every key. Every call returns `jitkc_status` (`JITKC_OK` = 0); failures fill an
optional `jitkc_diag**` whose `jitkc_diag_message(d)` is the same text `jitkc` prints.

## Reusable harness: `tests/common/rowwise_test_util.h`

There are two helper headers. `tests/common/test_util.h` is the older one (HIP error checks, f16/bf16 host conversion,
device buffers), used by the kernel trees' conv, norm and attention tests. `tests/common/rowwise_test_util.h` adds compile, launch and
timing wrappers on top of the C API. Merging the two is still open.

Use it instead of re-writing the boilerplate (the compiler tests `tests/test_launch.cpp` and `tests/test_mm.cpp` use it):

| Helper | Does |
|---|---|
| `rw::Compiled c; c.build(ctx, k, knobsJson, target [, fusionJson])` | knobs from JSON, `jitkc_compile`, `hipModuleLoadData`; `c.err` holds the diagnostic (also for constraint rejections) |
| `c.check(args)` | `jitkc_artifact_check_args`; returns `""` when accepted, else the failing fact/applicability expression |
| `c.launch(args [, iters])`, `c.time(args, warmup, iters)` | pack kernargs, `jitkc_artifact_launch_dims`, `hipModuleLaunchKernel`; hipEvent ms per launch |
| `rw::DevBuf`, `.upload/.download/.fill(0xff)` | device buffers; `fill(0xff)` makes unwritten f16/bf16/f32 elements read back as NaN |
| `rw::roundTo / pack / unpack (dtype, ...)` | host f16 (`_Float16`), bf16 (round-to-nearest-even) and f32 conversion |
| `rw::randomVec(dtype, n, lo, hi, seed)` | deterministic data already rounded to the dtype (the reference then uses exactly what the GPU sees) |
| `rw::maxRelErr(got, ref)` | max `|got-ref| / max(1,|ref|)`, NaN = infinite |

A new `test_<name>.cpp` in a kernel family's `tests/` directory needs no registration: the kernel tree's
`jitkc_add_kernel_tests` (`B/cmake/JitkcTesting.cmake`, from the jitkc CMake package) globs `test_*.cpp` into
`jitkc_test_<name>` (linked with `jitkc::jitkc`, `jitkc::test_support` (the `common/` helpers above) and
`amdhip64`) and registers it as a `gpu` ctest, `jitkc_test_<name> <family dir> <target>`. An optional `// jitkc-ctest:`
line in the source changes that: `labels=slow`, `dir=<path under the family>` (or `dir=none`), or `off (<why>)`.

## Call sequence

```c++
jitkc_context* ctx; jitkc_context_create(nullptr, &ctx);              // or options: std_dir, module paths, worker pool
jitkc_kernel* k;    jitkc_kernel_load_file(ctx, "<family>/<algorithm>/<n>.jitkcd.json", &k, &diag);
jitkc_knobs* kn;    jitkc_knobs_create(k, &kn);                        // descriptor defaults
jitkc_knobs_set_json(kn, "{\"dtype\":\"bf16\",\"block\":256}", &diag); // or _set_int/_set_bool/_set_enum
jitkc_compile_options o{}; o.struct_size = sizeof(o); o.fusion_json = req; // NULL = unfused; o.emit = JITKC_EMIT_ISA...
jitkc_artifact* art; jitkc_compile(ctx, k, kn, "gfx1151", &o, &art, &diag);   // constraint violation -> JITKC_ERROR_UNSUPPORTED

jitkc_args* a; jitkc_args_create(&a);
jitkc_args_set_ptr(a, "x", dx);          // pointer params, and fusion-request params by their request name
jitkc_args_set_int(a, "rows", rows);     // integer params (i32 verified)
jitkc_args_set_float(a, "eps", 1e-5);    // float params (f32 verified: layernorm_fwd eps)
jitkc_launch(art, a, stream, &diag);     // check facts, pack, dims, load the module once per device, enqueue on `stream`
                                       // (no stream creation, no sync); JITKC_ERROR_RUNTIME for HIP failures
jitkc_artifact_prepare(art, device, &diag); // before a HIP graph capture: no module load is allowed during capture

// Or launch with your own HIP calls:
jitkc_artifact_code_object(art, &co, &size);  hipModuleLoadData(&mod, co);
hipModuleGetFunction(&fn, mod, jitkc_artifact_symbol(art));
jitkc_artifact_check_args(art, a, &diag);                    // facts + applicability; do it before every launch
jitkc_artifact_pack_kernargs(art, a, nullptr, 0, &ks, &diag); // size query, then pack into a ks-byte buffer
jitkc_artifact_launch_dims(art, a, grid, block, &dyn_lds, &diag); // grid in workgroups
void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, buf, HIP_LAUNCH_PARAM_BUFFER_SIZE, &ks, HIP_LAUNCH_PARAM_END};
hipModuleLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], dyn_lds, stream, nullptr, cfg);
```

`jitkc_kernel_check_args(k, kn, target, a, &diag)` answers applicability without compiling (it skips expressions
naming params you did not set). API version 5 adds two calls that evaluate the descriptor's `let`, `tensor` and
`op` (`language/descriptor.md`), so a host never parses descriptor expressions:
`jitkc_kernel_resolve_json(k, kn, target, a, &json, &diag)` returns `{"let": {..}, "tensors": {param: {"dims", "strides"}}}`,
and `jitkc_kernel_bind_json(k, kn, target, problem_json, &json, &diag)` returns the kernel's runtime names for one problem
of its operation (`{"op", "values": {name: value}}`; pointer params as the tensor role they read; a false `require` is
`JITKC_ERROR_UNSUPPORTED`). A value naming an absent param or role is `null`; both strings live until the next call on `k`. Destroy with `jitkc_args_destroy`, `jitkc_artifact_destroy`, `jitkc_knobs_destroy`,
`jitkc_kernel_destroy`, `jitkc_context_destroy`; `hipModuleUnload` the module.

Minimal standalone hosts (no CMake): `kb/gpu/probes/*/host.cpp`, built with the `g++` line in `kb/gpu/probes/README.md`.
