# The command line: `jitkc`

`jitkc` is jitKC's compiler as a command. Build systems use it to compile kernels ahead of time and to
write hipDNN descriptor files; kernel authors use it to check knobs, list variants and inspect what the compiler
built. Every compile runs in `jitkc-worker`, exactly as it does for a [C API](c-api.md) host: the same limits and
the same bytes.

```text
jitkc {compile|check|enumerate|schema|key|bir} <descriptor.jitkcd.json> [--target T] [--knob k=v]... [--knobs JSON]
     [-o OUT] [--emit bir,llvm,isa] [--fusion FILE] [--cache DIR] [--limit N]
     [--std-dir DIR] [--module-path DIR]... [--debug-lines]
jitkc hipdnn <descriptor.jitkcd.json> -o DIR [--arch gfx950,gfx1151] [--aot] [--depfile F] [--cache DIR]
     [--aot-select all|defaults] [--artifact-fields|--no-artifact-fields] [--manifest F] [--verify|--verify-only]
```

Every command except a successful `bir` prints one JSON object on standard output, with `"ok": true` or `false`. On failure it also
gives the `stage` that failed, the `status` and the `diagnostic`, and exits with status 1. A usage error exits
with status 2.

The examples below run from the jitKC source directory, with the build in `build/`.

## Common options

| Option | Meaning |
|---|---|
| `--target T` | A processor (`gfx1151`, `gfx942`, `gfx950`, ...) or generic target (`gfx11-generic`, `gfx12-generic`, `gfx9-4-generic`) |
| `--knob k=v` | Set one knob. Integers, `true`/`false`, and otherwise enum strings. Repeatable |
| `--knobs JSON` | Set several knobs from a JSON object; `--knob` values are applied after it |
| `--std-dir DIR` | Find `std.*` modules in `DIR` instead of the built-in location |
| `--module-path DIR` | An extra root for other `jitkc.import` names. Repeatable |
| `--cache DIR` | A disk cache of code objects and metadata by content key. This is a `jitkc` convenience; the C API has no disk cache |

Knobs not given take the descriptor's defaults.

## `schema`: what a kernel declares

```bash
build/jitkc schema tests/kernels/rownorm/rownorm.jitkcd.json
```

Prints the kernel's knobs (type, domain, default, role), parameters (type, facts), constraints and applicability
expressions.

## `check`: validate knobs for a target, without compiling

```bash
build/jitkc check tests/kernels/rownorm/rownorm.jitkcd.json --target gfx942 --knob dtype=bf16 --knob vec=8
build/jitkc check tests/kernels/rownorm/rownorm.jitkcd.json --target gfx942 --knob dtype=f32 --knob vec=8
```

The first succeeds. The second fails, naming the constraint:

```json
{
  "diagnostic": "constraint violated: dtype != \"f32\" || vec <= 4  (knobs: {\"block\":256,\"dtype\":\"f32\",\"vec\":8}, target gfx942)",
  "ok": false,
  "stage": "check",
  "status": "unsupported"
}
```

## `enumerate`: list the valid variants

```bash
build/jitkc enumerate tests/kernels/rownorm/rownorm.jitkcd.json --target gfx942
build/jitkc enumerate tests/kernels/rownorm/rownorm.jitkcd.json --target gfx942 --limit 3
```

Walks the Cartesian product of the knob domains and keeps every vector that passes `check` for the target, in
index order (the first knob varies fastest). The result gives the size of the space, how many vectors were rejected,
and the valid ones (`variants`). For `rownorm` on gfx942 the space is 60 vectors, 5 are rejected and 55 are valid.
`--limit N` stops after `N` valid vectors (default 100,000; `rejected` then counts the vectors up to the last one
kept). `enumerate` lists the whole space; `--knob` does not filter it.

The walk binds one knob at a time and drops a subtree as soon as a constraint fails on what is bound (fully, or
already decided by part of it), so its cost is the vectors it cannot rule out, not the product: a target where no
vector is valid answers at once. It stops at a budget of visited nodes (2^25; `--walk-budget N` or
`JITKC_KNOB_WALK_BUDGET=N`, 0 for none) with `{"ok": false, "stage": "knob space", "visited", "space"}` and a
diagnostic naming the descriptor and target. `hipdnn` uses the same walk (with its `hipdnn.catalog` entries pruning
too) and the same budget. A budget hit is a defect to root-cause ([memory policy](../kb/policy/memory.md)).

## `compile`: produce a code object

```bash
build/jitkc compile tests/kernels/rownorm/rownorm.jitkcd.json --target gfx942 \
    --knobs '{"dtype": "bf16", "block": 256, "vec": 8}' -o out/rownorm
```

This writes `out/rownorm.co` (the code object) and `out/rownorm.json` (the launch metadata, the same JSON as
`jitkcArtifactMetadataJson`), creating `out/` if needed, and prints a summary (a file that cannot be written fails
the command, with `"stage": "write"`). Without `-o` the files are `<kernel name>.<target>.co` and `.json` in the
current directory; a kernel name that is not portable (a Windows device name such as `aux`, see
[`hipdnn`](#hipdnn-hipdnn-descriptor-files)) then fails the command, and `-o` names the files instead:

```json
{
  "bytes": 6336,
  "compile_ms": 55.3,
  "files": ["out/rownorm.co", "out/rownorm.json"],
  "key": "014e627656cef6afceb62a0b0990e89f",
  "knobs": {"block": 256, "dtype": "bf16", "vec": 8},
  "ok": true,
  "resources": {"agpr": 0, "lds_bytes": 1024, "scratch_bytes": 0, "sgpr": 32, "sgpr_spill": 0,
                "vgpr": 31, "vgpr_spill": 0, "wavefront_size": 64},
  "symbol": "rownorm",
  "target": "gfx942",
  "warnings": []
}
```

`jitkc key` prints the content key a `compile` of the same request would get (`{"key": ..., "target": ...}`),
without compiling. `jitkc bir` runs the front end only and prints the BIR text, with no code generation and no
worker; `--batch` reads one knob JSON object per line on standard input and prints a hash of each variant's BIR.
`bir` takes `--fusion FILE` like `compile`. `--locations` adds each op's source location (`; @kernel.jitkc:12 via
std/frag.lua:40`), the exact bits of float constants and the artifact notes to the text, so two builds' front-end
output can be compared exactly.

Without `-o`, the files are named `<kernel>.<target>` in the current directory:

```bash
build/jitkc compile examples/vector_add/vector_add.jitkcd.json --target gfx1151   # vector_add.gfx1151.{co,json}
```

### `--emit`: see what the compiler built

```bash
build/jitkc compile tests/kernels/rownorm/rownorm.jitkcd.json --target gfx1151 --knob dtype=bf16 \
    --emit bir,llvm,isa -o out/rownorm-gfx1151
```

Adds `out/rownorm-gfx1151.bir` (jitKC's own IR, as the front end built it), `.ll` (the optimized LLVM IR)
and `.s` (the code object's code). The `.s` is a side output, made after the code object is final: asking for it
never changes the code object, its key or a cache entry, and it is never assembled. It is LLVM's annotated
listing (block names, loop headers, `; Occupancy:`) from a second codegen run that starts from the same input as
the code object's (the emitted module read again from the same bitcode, then the same pipeline), checked against
the code object instruction for instruction (its first line says so). Should they ever differ, the `.s` is the
code object disassembled, with its resource counts, occupancy, kernel descriptor fields and metadata, and a first
line naming the first difference. `JITKC_ISA_DISASSEMBLE=1` always gives the disassembly (every instruction with
its address).

### `--debug-lines`: source lines for profilers

```bash
build/jitkc compile examples/vector_add/vector_add.jitkcd.json --target gfx942 --debug-lines -o out/vadd-lines
llvm-objdump -d --line-numbers out/vadd-lines.co      # each instruction under the jkl line that built it
```

Adds DWARF line tables (`.debug_line`, `.debug_info` and their string sections) to the code object: each
instruction maps to the kernel-file line whose op built it. An op built inside a module (`std/mma.lua`, or a
module of your own) maps to the module line, as an inline frame of the kernel line that called into it, the way
a C function inlined into its caller does; a `jitkc.func` is a function of its own (or, with `inline = true`,
inline frames at each call). Profilers that read line tables then name a source line for each instruction:
`rocprofv3 --att` thread trace and PC sampling, `llvm-objdump --line-numbers`, `llvm-symbolizer --inlining`.

- The code is the same: every section other than the `.debug_*` ones is byte-identical to the default compile's,
  so a trace of a line-table build measures the shipped code. The content key differs (`jitkc key --debug-lines`
  predicts it), so caches never mix the two.
- File names are the relative names the kernel and its modules have (`vector_add.jitkc`, `std/math.lua`), under the
  compilation directory `.`: run the tool that reads them from the kernel's directory (or point it at the source).
  No machine path enters the object.
- `rocprofv3 --att` shows them per instruction, a module line with the kernel line it was inlined into
  (`std/math.lua:97 -> debug_lines.jitkc:19`; verified on gfx950).
- `JITKC_DEBUG_LINES=1` in the environment of the process that compiles (a `jitkc` command, or a C API host such
  as hipDNN's provider) does the same for every compile and key; the C API flag is `JITKC_COMPILE_DEBUG_LINES`.
- Line rows come from the BIR locations (`jitkc bir --locations`): a kernel line and at most one module line. A
  line LLVM merged from two sources is line 0 ("no line"), as in any optimized build.

### `--fusion`: compile with a fusion request

Given `relu_scale.json`, which multiplies `rownorm`'s output by a per-column scale and applies ReLU:

```json
{"schema": "jitkc.fusion/v0",
 "params": [{"name": "scale", "type": "ptr<f32,global>", "readonly": true}],
 "hooks": {"y": [{"op": "mul", "rhs": {"param": "scale", "index": ["col"]}},
                 {"op": "relu"}]}}
```

```bash
build/jitkc compile tests/kernels/rownorm/rownorm.jitkcd.json --target gfx1151 --fusion relu_scale.json -o out/rownorm-fused
```

The added parameter `scale` follows the descriptor's parameters in the kernel arguments (offset 40 here), and the
request is part of the content key. The format is in [`kb/language/fusion.md`](../kb/language/fusion.md).

### `--cache` and the compile worker

```bash
build/jitkc compile examples/vector_add/vector_add.jitkcd.json --target gfx11-generic --cache out/cache -o out/vadd
```

Run the command twice: the second run is answered from `out/cache`, keyed by the request's content key
(`jitkcCompileKey`). Requests that emit text (`--emit`) do not use the cache.

`jitkc` compiles in `jitkc-worker`, under the worker's limits: a 120-second deadline per compile, a 4 GiB
address-space cap, and at most 262,144 BIR operations per kernel. It uses the worker that `JITKC_WORKER_PATH`
names; otherwise the one beside its own executable (the resolved file, also when `jitkc` runs from `PATH` or
through a symlink), then the one in the installed library directory (`<prefix>/lib/jitkc-worker`), then the one in
its build tree. `JITKC_WORKER_DEADLINE_MS` and `JITKC_WORKER_MEMORY_MB` change the limits, as for a C API host
(bounded, and not read in secure execution; [kb/policy/memory.md](../kb/policy/memory.md)).

Every input `jitkc` and a C API host read has a size limit: descriptor 4 MiB, kernel file 4 MiB, each module 4 MiB,
the modules of one kernel 64 MiB together and 1,024 in number, fusion request 1 MiB, knob JSON 1 MiB, hipdnn catalog
file 64 MiB. `--input-limits` or `JITKC_INPUT_LIMITS` changes them (`descriptor=8MiB,module_count=2048`; kinds
`descriptor`, `kernel`, `module`, `modules`, `module_count`, `fusion`, `knobs`, `catalog`; sizes in bytes or with
`K`/`KiB`, `M`/`MiB`, `G`/`GiB`; at most 4 GiB for a size and 65,536 for `module_count`). An input over its limit fails with a diagnostic `input limit: <input> is N bytes,
more than the limit of M on <kind> (...)`. A JSON input nested deeper than 64 levels (objects and arrays) fails with
a diagnostic `... nests deeper than 64 levels`.

`jitkc` caps its own memory too, for the work it does itself (descriptors, `enumerate`, `hipdnn` catalogs, and
the front end for `bir`): 16 GiB by default (address space on Linux, private commit on Windows), `--memory-cap-mb N` or `JITKC_MEMORY_CAP_MB=N` to
change it, 0 for none (a sanitizer build sets none; [kb/policy/memory.md](../kb/policy/memory.md)). A run that reaches the cap prints one JSON result with `"stage": "memory"` and a `memory`
object (phase, cap, peak RSS, the size the cap measures, command, descriptor, target, knobs) and exits with code 86;
a cap the OS refuses is a warning, and the run continues uncapped. A cap hit
is a defect to root-cause ([memory policy](../kb/policy/memory.md)).

## `hipdnn`: hipDNN descriptor files

`jitkc hipdnn` turns a jitKC descriptor into the descriptor files hipDNN's kernel provider loads: the
engine (UED), knob metadata (KMD), kernel matcher (UMD), heuristic (UHD), dispatch (UDD), and a kernel descriptor
pack (KDP) listing one kernel descriptor (UKD) per variant. The [hipDNN integration](hipdnn-integration.md) guide
explains how hipDNN uses them.

The jitKC descriptor needs a `hipdnn` section. Its fields:

| Field | Meaning |
|---|---|
| `symbols` | Required: the native symbols the provider registers for `graph_match`, `kernel_match`, `score` and `dispatch` |
| `engine` | The engine name; default `jitkc:<kernel name>` |
| `sdk_version` | The newest hipDNN graph schema version the engine's graph matcher handles |
| `catalog` | Optional filter: which enumerated vectors ship. Each entry names some knobs with one value or a list |
| `metadata_knobs` | Optional: which knobs appear in the KMD (default all). Not allowed with `--aot --artifact-fields` |
| `behavior_notes` | Optional: the UED's behavior notes, copied as written (`runtime_compilation`, `supports_graph_capture`). An engine that compiles at plan build says `runtime_compilation`, so a caller who deselects that note does not get it |
| `auxiliaries` | Optional: paths (relative to this descriptor) of the descriptors of auxiliary kernels the engine launches beside this one (a pre-pass, a transform, a reduction). Each ships as its own bundle (descriptor, kernel file, `jitkc_modules/`) in `<out>/jitkc_aux/<name>/`, beside `jitkc_modules/`, and every UKD names them in the KMD string field `jitkc_auxiliaries`: a JSON object `{name: "jitkc_aux/<name>/<file>"}`, relative to the UKD's directory. Two auxiliaries with one name, one with this descriptor's name, a name that is not portable (see below), or a kernel file outside its descriptor's directory is an error |
| `numerical_notes` | Optional: the UED's numerical notes, copied as written (hipDNN's ten cuDNN names, such as `nondeterministic`, `tensor_core`). Present, even empty, it is the engine's claim; absent, the engine makes none. An unknown or repeated note in either list is an error, since hipDNN's loader would drop the engine |

A descriptor may also name a per-target catalog file (`"catalog"` at the top level) that lists the variants to
ship on each target, with names and priorities; without one, `jitkc` ships every valid vector the `hipdnn.catalog`
filter keeps.

hipDNN's descriptor loader keys each kernel by its **metadata tuple**: the value of every KMD field, or the
field's default when the UKD omits it. When two kernels that reach one device at the same arch tier carry the same
tuple, the loader drops the whole engine. The UKDs of one KDP share its arch, so `jitkc hipdnn` fails, before it
compiles or writes anything, when two UKDs of one KDP (AOT or JIT) carry the same tuple. The tuple here leaves
out `jitkc_artifact` and `jitkc_descriptor` (`jitkc_auxiliaries` is one value for every UKD). This happens when `metadata_knobs` leaves out a knob that tells two
variants apart: add that knob to the KMD. The report lists every such UKD under `failures`.

Every name in the output tree must be one Windows, Linux and macOS can all create, open and check in: the
descriptor's name (it starts every output file's name), each auxiliary's name (its `jitkc_aux/<name>/` folder),
the descriptor and kernel file names, and each imported module's path under `jitkc_modules/`. `jitkc hipdnn`
fails, before it writes anything, when a name

- is a Windows device name, in any case, alone or before an extension: `CON`, `PRN`, `AUX`, `NUL`, `CONIN$`,
  `CONOUT$`, `COM0`-`COM9`, `LPT0`-`LPT9`, or `COM`/`LPT` with a superscript `¹`, `²` or `³` (so `aux`, `Con.x` and
  a module `mylib.nul`, bundled as `nul.lua`, are all refused);
- ends in a dot or a space;
- holds `<`, `>`, `:`, `"`, `|`, `?`, `*`, `/`, `\` or a control character;
- differs from another path of the tree only in case (two auxiliaries `Reduce` and `reduce`).

jitkc never renames such a file; rename the kernel, auxiliary or module.

### Compile on demand (JIT)

```bash
build/jitkc hipdnn tests/kernels/rownorm/rownorm.jitkcd.json -o out/rownorm-jit --arch gfx1151,gfx942
```

- Each UKD has `"kernel_source": {"kind": "jitkc", "descriptor": "rownorm.jitkcd.json"}` and its knob vector as
  metadata. hipDNN compiles it when a plan is built. The source has no other key: hipDNN's plugin SDK (1.3.0)
  refuses any other, `knobs` included, so knobs that `metadata_knobs` leaves out compile at their defaults.
- `--arch` lists the targets; a vector ships when it is valid on at least one of them. An unknown target is an
  error. `<kernel>.kdp.json` holds the processors' UKDs: its `arch` lists the processors with a shipped vector,
  and a host compiles each entry for its device's processor.
- A generic target (`gfx11-generic`) gets a JIT KDP of its own, `<kernel>.<generic>.jit.kdp.json`. Its `arch`
  lists the generic target's members (no KDP's `arch` names a generic target), and each of its UKDs carries the
  KMD string field `jitkc_target`, the generic target. A host compiles such an entry for the generic target on
  every member, so the members share one object per knob vector. The KMD declares `jitkc_target` (default `""`,
  matcher-only in every KDP's specialization contract, never a UED knob) only when a listed target is generic.
- A UKD that a device cannot take is declined at matching by the descriptor's constraints.
- The output directory is self-contained: it holds copies of the descriptor and kernel file and, under
  `jitkc_modules/`, every module the kernel imports, so it compiles without the source tree.

For `rownorm`, this writes 55 UKDs.

### Prebuilt (AOT): `--aot`

```bash
build/jitkc hipdnn tests/kernels/rownorm/rownorm.jitkcd.json -o out/rownorm-aot --arch gfx1151,gfx942 \
    --aot --manifest out/rownorm-aot.manifest.json --verify --cache out/cache --depfile out/rownorm-aot.d
```

The variants that **ship** on a target are the same as for JIT: the catalog file's list for that target, or the
valid vectors the `hipdnn.catalog` filter keeps. `--aot` compiles a selection of them and ships the rest for
compiling on demand:

| Option | Meaning |
|---|---|
| `--aot-select all` | Default. Compile every shipped variant |
| `--aot-select defaults` | Compile the variants whose `tuning` knobs (the default role) are at their default values; the other knobs are enumerated. A catalog descriptor must then list only such variants: its variants have no tag to name a JIT UKD with |
| `--artifact-fields` | Default. Each prebuilt UKD carries its launch metadata and its descriptor, so the provider can check it and compile fused variants of it |
| `--no-artifact-fields` | Leave those two fields out. For catalogs too large to carry the metadata |
| `--manifest F` | Write the manifest to `F`, which must lie outside `-o`. Default: `<DIR>/<kernel>.manifest.json` |
| `--verify` | Read the output back and check it (below), before writing the manifest. A failure exits with status 1 |
| `--verify-only` | Check an existing output without compiling or writing anything. Takes the same `--arch`, `--manifest`, `--aot-select` and `--[no-]artifact-fields` as the run that wrote it |

`--aot` writes:

- **One KDP per target with prebuilt variants**, `<kernel>.<arch>.kdp.json`, with `"arch": [<arch>]` and one
  `hsaco` UKD per compiled variant. A target whose selection is empty gets no KDP: a KDP must list at least one
  UKD. Each code object holds one kernel and is named `<kernel>-<key>.co` by its content key:

  ```json
  {"version": "1.0", "id": "...", "name": "rownorm.dtype=f16_block=256_vec=4", "arch": ["gfx942"],
   "kernel_source": {"kind": "hsaco", "file": "rownorm-<key>.co", "symbol": "<symbol>"},
   "metadata": {"dtype": "f16", "block": 256, "vec": 4,
                "jitkc_artifact": "{\"applicability\":[...],...,\"schema\":\"jitkc.artifact/v0\",...}",
                "jitkc_descriptor": "rownorm.jitkcd.json"},
   "priority": 0}
  ```

  This is the form the hip kernel provider's descriptor packer packs into per-architecture kernel packs. A
  generic target's objects are compiled for the generic target; its KDP and UKDs list every processor they run
  on, so a packer places the object in each member's pack.
- **With `--artifact-fields`**, two string fields in the KMD after the knob fields, both with default `""`:
  - `jitkc_artifact`: the artifact's launch metadata (`jitkcArtifactMetadataJson`) without the module paths,
    compact, with sorted keys. It holds the full knob vector the object was compiled from (`knobs`), so the UKD
    metadata is always a subset of it.
  - `jitkc_descriptor`: the bundled descriptor, relative to the KDP.

  The UED's knob list never includes them, and every KDP's specialization contract lists them as matcher-only
  fields. For a generic target the artifact names the generic target, which the host compares with its device's
  membership, so it runs the object on any member without recompiling. A descriptor knob whose
  name starts with `jitkc_` is always an error.
- **The JIT KDPs**, only when some shipped variants are not compiled (`--aot-select defaults`), as without
  `--aot`: `<kernel>.kdp.json` for the processors, its `arch` the processors where at least one of them is valid,
  and `<kernel>.<generic>.jit.kdp.json` per generic target, its `arch` the members and its UKDs carrying
  `jitkc_target`. Their UKDs are `jitkc` UKDs without `arch`.
- **The bundle** (the descriptor, the kernel file and `jitkc_modules/`), when the KMD has the artifact fields or a
  JIT KDP is written.
- **The manifest**, last. With `--aot` it also maps each code object to its SHA-256:
  `"objects": {"rownorm-<key>.co": "<sha256>", ...}`. The packer writes the same digest into the object's kernel
  pack entry.

For `rownorm` on two targets with `--aot-select all`, this compiles 110 code objects. `--depfile` writes a
Make-style dependency file: the descriptor, the kernel file, any catalog, and every imported module.

`--verify` and `--verify-only` check, from the files on disk:

1. Each prebuilt UKD's content key, computed from the bundled descriptor (or the source descriptor without a
   bundle), its full knob vector and its target, equals the key in its object's name.
2. Each object's SHA-256 equals the manifest's entry, so an object changed after the build is caught.
3. `jitkc_artifact`, when present, names the object's key, the UKD's symbol and the KDP's target. A prebuilt
   UKD's knob metadata is a subset of its full knob vector (the artifact's `knobs`, else the shipped variant's).
4. Every `<kernel>-<key>.co` in the directory or the manifest is named by a UKD, every named object exists, and
   exactly the targets with prebuilt variants have a KDP.
5. When a UKD uses the bundle, the descriptor, the kernel file and every module are bundled, and every module
   `digests.json` lists is present. A kernel whose imports cannot be resolved fails this check.
6. No two UKDs of one KDP carry the same metadata tuple over `<kernel>.kmd.json`'s fields (as above).
7. A JIT UKD's `kernel_source` is exactly `{"kind": "jitkc", "descriptor": <the bundled descriptor>}`: the plugin
   SDK refuses any other key.
8. `<kernel>.kdp.json`'s `arch` names no generic target and its UKDs carry no `jitkc_target`; each generic
   target's `<kernel>.<generic>.jit.kdp.json` lists the generic target's members, and each of its UKDs carries
   `jitkc_target`, the generic target.
9. A JIT UKD's metadata without the `jitkc_*` fields is a knob vector the descriptor accepts: each field a knob
   it declares, with a value of the knob's type and domain.

The report lists every failure under `failures`. `--verify` checks before the manifest is written: when a check
fails, no manifest is left (an earlier run's is removed), so the next build reruns the step.

In both modes `jitkc` writes the manifest last, listing the inputs it read and the files it wrote. On every run,
the manifest and the generic descriptors (`<kernel>.{kmd,ued,umd,uhd,udd}.json`) get as their timestamp the time
`jitkc` started reading its inputs, not the time they were written. A build system that uses them as the rule's
outputs then reruns the rule when an input is saved while `jitkc` runs (Ninja's restat rules included, in every
Ninja version: no output is ever left unchanged). Other files whose content has not changed keep their
timestamps, and unchanged inputs give identical outputs. Code objects and KDPs
of the kernel that an earlier run wrote and this run did not (after an edit or a dropped target) are removed, as
is a manifest an earlier run left in `-o`. Artifact metadata in the output names no build path.

## Prebuilt catalogs in CMake

The jitKC CMake package provides `jitkc_add_aot_catalog` (`cmake/Jitkc.cmake`), which runs
`jitkc hipdnn --aot` at build time:

```cmake
find_package(jitkc REQUIRED)     # an installed jitkc (CMAKE_PREFIX_PATH)
jitkc_add_aot_catalog(NAME rownorm_aot
                    DESCRIPTOR tests/kernels/rownorm/rownorm.jitkcd.json
                    ARCHS gfx1151 gfx942
                    OUTPUT_DIR aot/rownorm
                    MANIFEST aot_stamps/rownorm.manifest.json
                    VERIFY)
```

| Argument | Meaning |
|---|---|
| `NAME` | The custom target to create (built by `all`) |
| `DESCRIPTOR` | The jitKC descriptor |
| `ARCHS` | Targets to compile for. `JITKC_TARGETS` lists every target `jitkc` knows |
| `OUTPUT_DIR` | Where to write; relative paths are under the current binary directory |
| `MANIFEST` | Optional: passed as `--manifest`; relative paths are under the current binary directory. Default: in `OUTPUT_DIR` |
| `AOT_SELECT` | Optional: `all` (default) or `defaults`, passed as `--aot-select`; or `none`, which runs `jitkc hipdnn` without `--aot`: every shipped variant becomes a JIT UKD in `<kernel>.kdp.json`, with the descriptor bundle, and nothing is compiled. `none` takes neither `ARTIFACT_FIELDS` nor `VERIFY` (a configure error) |
| `ARTIFACT_FIELDS` | Optional: `ON` (default) or `OFF`, passed as `--artifact-fields` or `--no-artifact-fields`. Any other value is a configure error |
| `VERIFY` | Optional: run `--verify` in the build step, and register a CTest (labels `nogpu;jitkc`) that runs `--verify-only` |
| `TEST_NAME` | Optional: the name of that CTest. Default: `jitkc_aot_verify_<NAME>` |
| `DEPENDS` | Optional: targets or files the build step runs after, such as generator checks |
| `JITKC` | Optional: a `jitkc` path or target. Default: the `jitkc` target if this project builds jitKC, else the package's `jitkc::jitkc_cli`, else `jitkc` on the path |
| `CACHE_DIR` | Optional: passed as `--cache` |

- It sets `<NAME>_MANIFEST` and `<NAME>_DIR` in the caller's scope, and the target properties `JITKC_AOT_DIR` and
  `JITKC_AOT_MANIFEST`.
- The rule's output is the manifest; its dependencies come from `jitkc`'s depfile. So the catalog rebuilds only
  when the descriptor, the kernel file, the catalog, an imported module, `jitkc` or `jitkc-worker` changes. Touching one kernel
  rebuilds only its catalog, an edit saved while `jitkc` compiles is picked up by the next build, and a clean
  rebuild gives identical file names and bytes. The generic descriptors (`<kernel>.{kmd,ued,umd,uhd,udd}.json`)
  are byproducts, so deleting the output tree also reruns the rule. The `jitkc_cmake_aot` test checks all of
  this, the output shapes above, `--verify` and `--verify-only` against changed inputs, a changed object, a stray
  object, changed metadata and a missing module, and the option errors.
- `jitkc`'s build id is the last commit that touched the jitKC directory, so commits elsewhere in the repository do
  not change any content key or rebuild any catalog. `-DJITKC_BUILD_ID=<id>` sets it.
