# The descriptor (`<name>.jitkcd.json`)

The descriptor is the single source of truth for a kernel's params, knobs, constraints, applicability,
launch geometry and fusion hooks. The kernel file uses these names and never redeclares them. Anything the
compiler observes (kernarg offsets, resources) is derived and lands in the artifact metadata.
Unknown keys are rejected in every section the loader parses (top level, params, fields, knobs, launch, fusion,
hooks, tensor, op, hipdnn, hipdnn.symbols). Source: `src/desc/descriptor.{h,cpp}`, `src/desc/expr.{h,cpp}`, `src/core/fusion.cpp` (`parseHooks`),
`tools/jitkc.cpp` (`hipdnn`).

The descriptor holds only what the compiler and the kernel's consumers use; its text is part of the artifact
key. A kernel's test policy (its own tolerance rows and resource budgets) lives beside it in
`<name>.test.json` (`kb/policy/tolerances.md`, `kb/policy/testing.md`), which no compile reads.

## Top-level keys

| Key | Required | Meaning |
|---|---|---|
| `schema` | yes | exactly `"jitkc.descriptor/v0"` |
| `name` | yes | kernel family name; also the default entry symbol and kernel file stem |
| `kernel` | no | kernel file, relative to the descriptor (default `<name>.jitkc`) |
| `entry` | no | kernel symbol (default `<name>`) |
| `params` | no | runtime parameters, **in kernarg order** |
| `knobs` | no | compile-time parameters with domains |
| `constraints` | no | knob/target-only boolean expressions |
| `applicability` | no | per-problem boolean expressions (may use params) |
| `launch` | no | `workgroup`, `grid`, `dynamic_lds` expressions |
| `fusion` | no | prologue/epilogue hook points (fusion.md) |
| `hipdnn` | no | engine name and escape-hatch symbols for `jitkc hipdnn` |
| `module_paths` | no | directories inside the descriptor's directory (relative; no absolute path, drive or `..`) searched for non-std `jitkc.import` names, before the context's roots (modules.md) |
| `catalog` | no | the exact variant list per arch (below) |
| `let` | no | named values `{name: expression}` every descriptor expression may read (below) |
| `op` | no | the operation the kernel computes and how its params follow from the operation's roles (below) |

## `params[]`

| Key | Meaning |
|---|---|
| `name` | identifier visible in the kernel code and in expressions. Must differ from every knob name. |
| `type` | type string; may reference knobs as `${knob}`, e.g. `"ptr<${dtype},global>"`. Scalars: `i32` and `i64` (bind with `jitkcArgsSetInt`; a value that does not fit the param's width, read as signed or unsigned, is refused by the argument check and by packing, never cut to its low bits: declare an extent, stride or offset that can pass 2^31 `i64`) and `f32` (`jitkcArgsSetFloat`, e.g. a norm's `eps`); only integer params may appear in expressions (64-bit there whatever the param's width). Binding: `language/c-api.md`. |
| `noalias`, `readonly`, `writeonly` | LLVM pointer attributes. They are promises: `noalias` on aliasing buffers is undefined behavior. |
| `align` | pointer alignment promise in bytes; lets wide loads be emitted without a runtime check |
| `facts` | boolean expressions over integer params and knobs (e.g. `"n >= 1"`, `"P == (H + 2*pad - dil*(R-1) - 1)/stride + 1"`). The host checks them before launch (`jitkcArtifactCheckArgs`); codegen does not use them today. |
| `doc` | free text: layout, packing, units. Write it; agents read it. |
| `fields` | with `"type": "struct"`: a by-value C-layout struct kernarg (natural alignment) of scalar fields `[{name, type, doc}]`. Each field is a named value in kernel code and expressions and is set through `jitkcArgs_t` by its field name (e.g. a `{i32 M, i32 N, i64 stride}` tensor descriptor). |
| `tensor` | pointer params only: `{"dims": [...], "strides": [...]}`, expressions over params, knobs, lets and target facts, in the bound operation's logical axis order (a channels-last conv input: dims `[N, C, H, W]`, strides `[H*W*C, 1, W*C, C]`). `strides` omitted: packed row-major. Dims and strides counts must match. |
| `host_only` | `true`: a launch value (e.g. a grid's batch count) usable in `launch`/applicability/facts and set through `jitkcArgs_t`, but not a kernel argument and not visible to the kernel code. |

## `knobs[]`

| Key | Meaning |
|---|---|
| `name` | identifier; `knob.<name>` in kernel code, bare `<name>` in expressions |
| `type` | `int` (default), `enum` (strings; `values` required) or `bool` |
| `values` | explicit domain |
| `range`, `step`, `pow2` | integer domain `[lo, hi]` inclusive, on `lo + k*step`, optionally powers of two only |
| `default` | must be in the domain. A knob without a default must be given at compile time. |
| `role` | `tuning` (default: speed only), `semantic` (changes what is computed: dtype, layout, mask) or `bucket` (a baked shape class: filter size, head_dim). The hipDNN generator lists only `tuning` knobs as engine knobs. |
| `doc` | what the knob does, and units |

Every knob is part of the artifact key: there is no separate `identity` list yet.
`jitkc enumerate` and `jitkc hipdnn` walk the Cartesian product of all domains (ranges are expanded), one knob at
a time, and prune a subtree as soon as a constraint or a `hipdnn.catalog` entry rules it out: a constraint is
checked once the knobs it reads (through lets) are bound, and earlier when what is bound already decides it (an
implication `variant != "floor" || (kd == 0 && ...)` fails once `variant` and `kd` are bound; a target-only
constraint such as `target.has_mfma` empties the whole space for a target at once). The walk's cost is the points it
cannot prune, not the product; it stops at a budget of visited nodes (2^25 by default; `--walk-budget N`,
`JITKC_KNOB_WALK_BUDGET`) with a `"stage": "knob space"` diagnostic naming the descriptor, the targets, the visited
nodes and the product. A budget hit is a descriptor (or jitKC) defect to root-cause, never a budget to raise
(`kb/policy/memory.md`): write constraints so a few early knobs decide them, name every knob in a catalog entry, and
keep TEMP/experiment knobs out of shipped descriptors.

## Expression language (one language for every descriptor expression)

Constraints, applicability, facts, launch, `tensor`, `let`, `op.bind` and `op.require` share it; only the core
evaluates it (through the C API).

- Values: 64-bit integers, booleans, strings. No floating point.
- Literals `42`, `true`, `false`, `"f16"`. Names: knobs, integer params, lets, `target.<fact>`.
- Operators, lowest precedence first: `?:`, `||`, `&&`, `== !=`, `< <= > >=`, `+ -`, `* / %`, unary `! -`.
  `/` and `%` truncate toward zero (C semantics). `&&`/`||` short-circuit. Strings support `==`/`!=` only.
- Functions: `ceil_div(a, b)`, `align_up(a, b)`, `min(...)`, `max(...)`, `log2(a)` (floor; a > 0), `pow2(n)` (2^n, 0 <= n <= 62), `is_pow2(a)`, and the magic-number division helpers `udiv_shift(d)` (ceil(log2 d)), `udiv_magic32(d)` (1 <= d < 2^31) and `udiv_magic64(d)` (1 <= d < 2^32): the biased magic numbers `std.index.divisor_from` / `divisor64_from` take as kernel lets.
- Target facts: `target.name`, `target.wave_size`, `target.lds_bytes`, `target.is_rdna`, `target.is_cdna`,
  `target.has_wmma`, `target.has_mfma`, `target.gfx_major`, `target.buffer_rsrc_word3`, `target.wmma_layout`, and the register file (`target.vgpr_file`, `target.vgpr_granule`, `target.max_waves`, `target.agpr`, `target.sgpr_full_occupancy`: occupancy as a constraint), `target.has_packed_fp32`, from an explicit per-target table (reference.md, Targets); an unknown target is an error.
- Errors (unknown name, type mismatch, division by zero) are diagnostics, never crashes.

## Constraints vs applicability

| | Constraints | Applicability |
|---|---|---|
| Question | Can this knob vector be built for this target? | Can this built kernel run this problem? |
| May use | knobs, `target.*` (a param name is a parse error) | knobs, integer params, `target.*` |
| Checked by | `jitkc check/enumerate/compile`, `jitkcCheck`, before any codegen | `jitkcKernelCheckArgs` (no compile; skips expressions naming params the caller did not supply) and `jitkcArtifactCheckArgs` (all params required) |
| On failure | `JITKC_STATUS_UNSUPPORTED`, `constraint violated: <expr> (knobs ..., target ...)` | `JITKC_STATUS_UNSUPPORTED`, names the failing expression |
| Typical | `block % target.wave_size == 0`, `stages * (bm + bn) * (bk + pad) * 2 <= target.lds_bytes`, `target.has_wmma` | `M % bm == 0`, `cols % vec == 0`, `N * P * Q * K < 2147483647` |

Third stage: `jitkc.require(cond, msg)` inside the kernel code rejects a combination only the generator can
judge. Prefer a declarative constraint whenever the condition can be written as one, because constraints are
evaluated without compiling (search, catalog generation, hipDNN).

Index-width rule: kernels index with `i32`. A kernel whose element offsets can exceed 2^31-1 must either
declare that in applicability (`N * H * W * C < 2147483647`) or use `i64` offsets.

## `launch`

| Key | Meaning |
|---|---|
| `workgroup` | 1-3 expressions over **knobs and target facts only**. Baked into the kernel (`amdgpu-flat-work-group-size`) and readable in code as `jitkc.block_size(d)`. |
| `grid` | 1-3 expressions, **in workgroups** (not threads), over integer params, knobs and target facts. Evaluated at launch by `jitkcArtifactLaunchDims`. Missing dimensions are 1. |
| `dynamic_lds` | bytes of dynamic LDS, evaluated at launch. The kernel language has no way to address dynamic LDS yet; use `jitkc.lds` (static). |

## `let`

`"let": {"tiles": "(N / bn) * (M / bm)"}` names an expression over params, knobs, target facts and other lets (no
cycles; a let name must not be a param or knob name). Launch, applicability, constraints, facts and tensors read lets
like params; a let read by `launch.workgroup` or a constraint must itself read only knobs and target facts.
Artifacts carry the lets (`"let"` in the metadata), so launch dims and applicability evaluate from metadata alone.
`jitkcKernelResolveJson` evaluates them (`language/c-api.md`).

A let the kernel needs is marked for it: `"let": {"total": {"expr": "N * K * P * Q", "kernel": "i64"}}`
(`"kernel"`: `i32` or `i64`; optional `"doc"`). It becomes a wave-uniform kernel argument after the params
(and fusion params). `jitkcArtifactCheckArgs` and `jitkcArtifactPackKernargs` evaluate it from the other
arguments, and refuse a value that does not fit the type. The caller sets nothing for it. Kernel code reads it
with `jitkc.let("total")`. A let that a launch dimension uses (`"grid": ["blocks"]`) is read the same way once it
is marked, so the kernel sees the exact value the launch was sized with. An unmarked let is host-only, and
`jitkc.let` of it is a compile error.

## `op`

```json
"op": {"name": "conv2d_fwd",
       "bind": {"R": "R", "S": "S", "stride": "stride_h", "pad": "pad_h", "dil": "dil_h"},
       "require": ["G == 1", "stride_w == stride_h", "pad_w == pad_h", "dil_w == dil_h"]}
```

- `name`: an operation of the library, `B/ops/<name>.json` (roles, tensors, references, tolerance classes, smoke
  problems; format in the header of `B/tools/jitkc_run/ops.py`), or one that a `<kernel>.run.py` beside the
  descriptor defines.
- `bind`: a param, struct field or knob, given as an expression over the operation's roles, knobs and target facts.
  A param or struct field absent from `bind` takes the role of its own name. A knob in `bind` is set by the problem
  (softmax `causal`). A pointer param binds to a tensor role by name, or to an expression giving the name
  (`write_lse != 0 ? "lse" : "o"`). Bind the fields of a struct param, not the struct. An enum role is a
  string (`flip`: `conv_mode == "CONVOLUTION" ? 1 : 0`). A stride role a kernel does not address the same way
  (another layout, a view) makes `jitkc-tools run` decline the problem.
- `require`: conditions over roles that the kernel needs and no bound name expresses (`G == 1`, square-only
  `stride_w == stride_h`).

`jitkcKernelBindJson` evaluates the binding for a problem. `B/tools/check_kernel_tree.py` checks the bound names
against the library and flags a run file beside a descriptor whose operation is in the library.

## `fusion`

```json
"fusion": {
  "prologues": [{"name": "x", "param": "x", "coords": ["n","h","w","c"], "vector_axis": "c", "compute": "f32"}],
  "epilogues": [{"name": "y", "param": "y", "coords": ["n","p","q","k"], "compute": "f32"}]
}
```

`name` is what the code passes to `jitkc.prologue/epilogue`; `param` the tensor the hook sits on; `coords`
the coordinate names the code must supply at the call; `vector_axis` the coordinate that advances across the
lanes when the hooked value is a vector; `compute` the precision of the fused chain (`f32`, `f16`, `bf16`).
Semantics and the request format: fusion.md.

## `catalog`

`"catalog": "<file>.catalog.json"` (beside the descriptor): `{"archs": {arch: [{"name", "priority", "knobs"}]}}`, the exact
variant list per arch (e.g. another library's instance table). `jitkc hipdnn` emits these UKDs (names and priorities kept) instead of the
Cartesian product; a catalog variant that fails the constraints is an error.

## `hipdnn`

```json
"hipdnn": {"engine": "jitkc:<engine>",
           "symbols": {"graph_match": "...", "kernel_match": "...", "score": "...", "dispatch": "..."}}
```

All four symbols are required by `jitkc hipdnn`. Optional: `metadata_knobs` (the knob names that become KMD fields / UKD
metadata; default all knobs), `behavior_notes` and `numerical_notes` (copied to the UED in hipDNN's vocabulary: a JIT-only
engine says `runtime_compilation`; an exact engine claims `numerical_notes: []`; an unknown or repeated note is an
error), `revision` (the UED's content revision, `"major.minor"`, copied to the UED: a kernel or catalog change bumps
it while the UED id stays fixed; absent, hipDNN reads 1.0), `auxiliaries` (descriptors of the auxiliary kernels the engine launches beside this one, relative to this
descriptor: each ships as its own bundle in `<out>/jitkc_aux/<name>/` and every UKD names them in the KMD field
`jitkc_auxiliaries`, a JSON object `{name: path}`). Every name `jitkc hipdnn` writes (the descriptor's and each
auxiliary's name, the descriptor and kernel file names, module paths) must be portable: not a Windows device name
(CON, PRN, AUX, NUL, CONIN$, CONOUT$, COM0-9, LPT0-9, COM/LPT with a superscript 1-3; any case, with or without an
extension), not ending in a dot or space, without `<>:"|?*/\` or control characters, and not differing from another
output path only in case; otherwise it fails before writing (docs/cli.md). By default a JIT UKD's `kernel_source` has only `kind` and `descriptor`, its metadata
is its knob vector, and a JIT provider compiles knobs left out of `metadata_knobs` at their defaults. With
`jitkc hipdnn --emit-knobs` (opt-in) every JIT UKD also carries its full knob vector in `kernel_source.knobs`, and the
provider compiles that vector instead of the metadata; the metadata may then hold only the KMD fields, for example
another producer's variant fields. AOT (`hsaco`) UKDs never carry `knobs`. The symbols name native escape-hatch
functions in the provider until declarative graph matching exists.
`engine` defaults to `jitkc:<name>`. One descriptor is one kernel and every code object holds one kernel: an
operation with several launches (split-KV decode + merge, RMSNorm-bwd partial + reduce) has one descriptor per launch,
and the consumer ships one code object per kernel; `auxiliaries` ships the other launches' descriptors with the engine.

## Artifact metadata (`<out>.json`, schema `jitkc.artifact/v0`)

Written by `jitkc compile` and `jitkcArtifactMetadataJson`: `kernel`, `symbol`, `target`, `key`,
`compiler {jitkc, llvm}`, `knobs`, `params[] {name, type, offset, size, facts}` (descriptor params then
fusion params), `kernarg_size`, `launch {workgroup (numbers), grid (expressions), dynamic_lds}`,
`applicability`, `let` (when the descriptor has lets), `hooks`, `fusion` (canonical request or null), `resources {vgpr, sgpr, agpr, vgpr_spill,
sgpr_spill, sgpr_spill_lanes, sgpr_spill_memory, lds_bytes, scratch_bytes, wavefront_size}`, and `amdhsa` (the raw code-object kernel metadata).

The **key** is a content hash of: compiler build id, descriptor text, kernel file text, resolved knobs,
target, front-end language and the canonical fusion request. Same inputs and same compiler build give the same
key and bytes. Editing a comment in either file changes the key.

## `jitkc` (every subcommand prints JSON with `"ok"` on stdout; exit 0 on success)

| Command | Use |
|---|---|
| `jitkc compile D.jitkcd.json [--target gfx1151] [--knob k=v]... [--knobs '{json}'] [--fusion req.json] [-o OUT] [--emit bir,llvm,isa] [--cache DIR]` | writes `OUT.co`, `OUT.json` and, with `--emit`, `OUT.bir`, `OUT.ll`, `OUT.s`. Prints key, `compile_ms`, resources, knobs, files. `OUT` defaults to `<name>.<target>` in the current directory. `--emit` bypasses the cache. |
| `jitkc check D --target T [--knob k=v]...` | knob domains + constraints, no compile |
| `jitkc enumerate D --target T [--limit N]` | every knob vector that passes `check` (`space`, `rejected`, `variants`) |
| `jitkc schema D` | knobs (with enumerated `values`), params, constraints, applicability as JSON |
| `jitkc hipdnn D -o DIR [--arch gfx950,gfx1151]` | the hipDNN descriptor set (KMD, UED, UMD, UHD, UDD, KDP with one `jitkc` UKD per knob vector valid on at least one listed arch; `hipdnn.catalog` filter entries limit the vectors, a `catalog` file fixes them per arch) plus copies of the descriptor (byte-identical) and kernel file, and every module the kernel imports in `DIR/jitkc_modules/` (`std/wmma.lua`, `a/b.lua`), so `DIR` compiles without the source tree with the same artifact key; an imported module that resolves nowhere fails the command. The JSON result lists the bundled `modules`, the `archs` used and `outside_catalog` (null when the knob product is past 2^64; such a descriptor needs a `hipdnn.catalog` filter, which walks only the entries it spans). `--arch` defaults to `gfx1151`; an unknown arch is an error. Drop `DIR` in at runtime with `HIPDNN_DESCRIPTOR_RUNTIME_DIR`. |
| `jitkc hipdnn D -o DIR --arch A,B --aot [--aot-select all\|defaults] [--[no-]artifact-fields] [--manifest F] [--verify] [--depfile F] [--cache DIR]` | compiles the shipped UKDs (`all`) or those whose tuning knobs sit at their defaults (`defaults`) for each arch (in `jitkc-worker`) into content-keyed `<name>-<key>.co` files, one kernel each; one `<name>.<arch>.kdp.json` per arch of `{"kind": "hsaco", "file", "symbol"}` UKDs with a specialization-contract provenance; the rest ship as `jitkc` UKDs in `<name>.kdp.json`. `--artifact-fields` (default) adds KMD string fields `jitkc_artifact` (artifact metadata without module paths, compact, sorted keys) and `jitkc_descriptor` (bundled descriptor), and rejects generic archs and `hipdnn.metadata_knobs`; a knob named `jitkc_*` is always an error. The bundle ships when the KMD has those fields or a JIT KDP is written. The manifest (`--manifest F` outside `DIR`, else `DIR/<name>.manifest.json`) is written last, with `objects` (sha256 per `.co`); on every run its mtime and the KMD/UED/UMD/UHD/UDD files' is when the inputs were read. `--verify` / `--verify-only` check keys, digests, artifact fields, stray objects and the bundle. Other unchanged files keep their mtime; stale `.co`/KDP files are removed. CMake: `cmake/Jitkc.cmake` `jitkc_add_aot_catalog(...)`. Full contract: `docs/cli.md`. |

Failures print `{"ok": false, "stage": ..., "status": ..., "diagnostic": ...}` and exit 1 (usage errors exit 2).
Knob values on the command line: integers, `true`/`false`, anything else is an enum string.
Targets: any processor (`gfx1151`, `gfx942`, `gfx950`) or generic target (`gfx11-generic`).
