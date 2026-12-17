# Python to C++ translator

The translator (`tr/`) turns a rocKE Python kernel-builder module (for
attention backward `library/kernels/common/<module>.py`) into its C++ twin
(`platform/cpp/instances/common/<module>.cpp`) and, with the generated ABI,
the module's C header (`platform/cpp/include/rocke/`). Other packages, such
as the platform's kernel instances, live elsewhere (Packages, below). It translates every
function it has a rule for, uses a hand-written fill for the rest, and refuses
to write output while any function is still a hole. The byte-identity gate
then verifies Python-to-C++ IR parity on every parity config.

What the translator writes is a first draft. Its first lines say so
(`first draft from library/kernels/common/<module>.py:<sha> by tr/translate.py;
hand-maintained from here`). Once a file is in the tree it is ordinary hand
code: edit it by hand or with an agent like any other twin. `tr.regen` never
writes over an existing file unless it is given `--overwrite`, and nothing
checks that a file still matches the translator's output. `--overwrite`
replaces only the named modules' sources and headers, never the shared
support headers (`--overwrite-support` does that). The byte-identity
gate is the IR parity guard, as for every twin; numeric correctness is verified
separately by on-silicon and oracle tests.

The translator is an experimental porting assistant. It owns no file outside
this directory, and nothing in the build or CI runs it: it can be ignored or
removed with no effect on the tree. What a first port adds to the tree is
listed in the RFC
(`platform/dsl_docs/architecture/python_cpp_translator_rfc.md`, section 4.8).

## Layout

| Path | What it is |
|---|---|
| `tr/` | The translator. `tr/regen.py` is the one command. |
| `tr/prelude/rocke_py.hpp` | The prelude: C++ helpers (Python semantics) every translated source includes as `"rocke_py.hpp"`. The single home is `library/cpp/instances/common/rocke_py.hpp`, which the library twins compile; this is a byte-identical copy that `tr.regen` copies into `platform/cpp/instances/common/` when a written source needs it (never over an existing copy; that copy is private, not installed, not API, and is maintained there by hand). `tests/test_prelude_matches_library.py` fails if this copy drifts from the library header; change both together. |
| `tr/prelude/rocke_py_adapters.hpp` | Adapters between Python helper shapes and their C twins (listed in `tr/adapters.py`), for any package. A generated source includes it only when it uses one; `tr.regen` copies it like the prelude. |
| `tr/packages/<package>/` | A package's own support headers: `rocke_py_adapters_<package>.hpp` holds the adapters that need that package's headers (for attention backward, `eval_layout` of `_attention_bwd_frag`). A generated source includes it only when it uses one of them, and it includes the generic adapters itself; `tr.regen` copies both. |
| `tools/` | `cscan.py` (C/C++ declaration scanner), `rsrc.py` and `mine_maps.py` (mine the code maps from the tree). |
| `designs/generated_abi.md` | The rules that turn a Python module into its C header. |
| `designs/tagged_values.md` | A value that can be one of several classes becomes one tagged C struct with generated dispatch. |
| `designs/host_clones.md` | Code that runs on host ints and on IR values is generated once per value kind. |
| `data/facts/<module>.json` | Types recorded from the parity configs (`tr.record`), keyed by function qualname. Added with each translated module. |
| `data/abi/<module>.names.json` | Generated names that keep an existing spelling. Added with each translated module. |
| `holes/<module>/` | Hand fills (`<function>.cpp`) and C-only struct fields (`<Class>.fields`). Added with each translated module. |
| `tests/` | The self-test (pytest) and its fixture root: pinned modules, their data and the goldens. |

## Setup

- The Python rocKE uses, with its requirements and the
  `clang-format==18.1.4` wheel (the version the repository's pre-commit hook
  pins; another version can change the formatting). The translator imports the
  real Python modules of the tree it reads.
- The rocKE tree to read: `--rocke <root>` or `ROCKE_ROOT`, else the tree this
  directory sits in. `<root>` is `.../dnn-providers/hip-kernel-provider/rocke`.
- clang-format: `--clang-format <exe>`, else `CLANG_FORMAT`, else the one
  installed next to the running Python, else `clang-format` on PATH.
- Data: `TR_DATA` replaces `data/` (facts, names, maps), `TR_HOLES` replaces
  `holes/`, and `TR_LIBRARY` replaces the tree's `library/` as the place the
  Python modules are read and imported from. The self-test sets all three.
- Code maps (`sigmap.json`, `twin_map.json`): `TR_MAPS`, else `data/maps`.
  Neither is checked in here, so `tr.regen` mines them from the tree first
  (`tools/mine_maps.py`, mined on demand).
- Package: `TR_PACKAGE` (or `tr.regen --package`) picks the package in
  `tr/package.py`: its C naming and where its files live (next section). The
  default, `attention_bwd`, gives `rocke_attn_bwd_*` and `ROCKE_ATTN_BWD_*`.
  Another package is one more entry in `PACKAGES`.
- Parity drivers: `TR_PARITY` replaces the package's driver directory, for a
  driver drafted outside the tree.

## Packages

A package says where its files live, so the same commands work on any of them:

| | Attention backward | A platform instance (`platform_instance()`) | A library instance (`library_instance()`) |
|---|---|---|---|
| Python module | `library/kernels/common/<m>.py`, imported as `kernels.common.<m>` | `platform/python/rocke/instances/<arch>/<m>.py`, imported as `rocke.instances.<arch>.<m>` | `library/kernels/<arch>/<m>.py`, imported as `kernels.<arch>.<m>` |
| C++ source | `platform/cpp/instances/common/<m>.cpp` | `platform/cpp/instances/<arch>/<m>.cpp` | `library/cpp/instances/<arch>/<m>.cpp` |
| Header dir | `platform/cpp/include/rocke/` | `platform/cpp/include/rocke/` | `library/cpp/include/rocke/` (`header_dir`) |
| Header | `helper_rocke.instances.common.<m>.h` | `instance_<m>.h` | `instance_<arch>_<m>.h` |
| Parity driver | `library/tests/parity/<m>_emit.py` | `platform/tests/instances/parity/<m>_emit.py` | `library/tests/parity/<arch>_<m>_emit.py` |
| C names | `rocke_attn_bwd_*` | `rocke_<prefix>_*`, one prefix per instance | `rocke_<prefix>_*`, artifacts qualified by `<arch>_<m>` |

The code maps are mined from the package's own files (its `*_globs`), so
`tr.regen` mines them per package. An import from a parent package
(`from ...helpers.spec import kernel_name_join`) is read by its absolute name
(`rocke.helpers.spec`).

A platform instance needs its parity driver before it can be recorded. An
instance with no C++ twin has none yet: write `<m>_emit.py` first, in the
style of the drivers next to it (a `_spec(idx)` that returns one spec per
config index, a build function and `run_emit`). The byte-identity gate needs
it anyway, with its C side (`<m>_emit.c`), which calls the header the
translator generates. For example, for `batched_transpose`:

```
export TR_PACKAGE=batched_transpose
python -m tr.record batched_transpose_emit batched_transpose
python -m tr.abi batched_transpose --header /tmp/abi
python -m tr.translate batched_transpose --abi /tmp/abi --analyze
```

`transpose` (the 2D transpose, ported by hand) is a package too: the
self-test records it from the tree to check the platform paths.

## The one command

The examples name the attention backward modules, the package the translator
was built on. Those modules and their data arrive with that package. From this
directory:

```
python -m tr.regen _attention_bwd_addr _attention_bwd_valu _attention_bwd_counted attention_bwd_aux
```

For each module this generates the header (`tr.abi`) and the `.cpp`
(`tr.translate`), then writes the sources to
`platform/cpp/instances/common/` and the headers to
`platform/cpp/include/rocke/`. If any hole is left, it lists the holes and
writes nothing (exit 1). It prints each module's summary (as `--analyze`
does, below) and lists every ABI refusal: a refused item is missing from the
generated header, so callers that need it will not compile.

Only files that do not exist yet are written. For every source, header or
support header already in the tree it prints `skip <path> (exists)` and
leaves the file alone; the exit code stays 0. `--overwrite` writes over
the named modules' existing sources and headers (review the diff: it drops
any hand edit) and nothing else. The support headers (`rocke_py.hpp`,
`rocke_py_adapters*.hpp`) are shared by every translated source in the
directory and may carry hand fixes, so `--overwrite` keeps an existing one;
`--overwrite-support` replaces them (alone, or with `--overwrite` to replace
everything). `--pretend` lists what would be written or skipped and writes
nothing. When every file
a run would write is already there (each module's source and header, and the
support headers they include), nothing is translated: a second run of the
same command lists the skips and exits 0. Temporary directories (mined maps,
headers) are removed on exit.

- Name every module whose generated header the others use in the same command
  (addr needs valu, counted and aux, as above).
- `--into <root>` writes into another tree. `--abi-dir <dir>` keeps the
  generated headers.
- The ABI: when every module named already has its header in the tree
  (`helper_rocke.instances.common.<module>.h`, hand-written or an earlier
  draft), the sources are translated against those headers and no header is
  generated (it prints `header ... exists; using its ABI`). This keeps a new
  draft in step with existing callers. `--generated-abi` generates the
  headers anyway; `--hand-abi` forces the tree's headers. When only some of
  the modules have one, name the ABI with one of the two flags. If the
  headers were picked this way and holes are left, the message says so; the
  tree's headers may be older than the Python, and `--generated-abi` is the
  usual way out.

## Steps in a port

1. Record types. The translator types unannotated code from a recording of
   the parity configs:
   `python -m tr.record <module>_emit <module>` writes
   `data/facts/<module>.json`. The driver is read from the package's parity
   directory. Functions are keyed by qualname, so moving code
   around does not lose the types. Each entry also stamps the function's
   source; when a body changes after the recording, the translator prints
   `facts stale for <module>.<function>; re-run tr.record` and translates as
   before. Re-record after any change to the Python that a warning names.
   A facts file keyed the older way (`<qualname>@<line>`) is still read;
   `python -m tr.rekey <module>` converts it while its lines still match.
2. Look before writing:
   `python -m tr.translate <module> --abi <dir> --analyze` lists each function
   as `translated`, `derived` (a C-only companion such as `_free` or
   `_default`, generated whole), `filled` (a hand fill, with the reason the
   rule failed) or `hole` (with the reason and the Python line), then one
   summary line: `<m>/<n> functions mechanical (<t> translated, <d> derived),
   <f> hand fills, <h> holes, <r> ABI refusals`. Mechanical is translated
   plus derived; a hand fill is not a hole. An ABI refusal is a struct,
   function or constant `tr.abi` left out of the generated header (no C type
   for it); each is listed as `refused <name> (not exported: <why>)`, and
   `tr.abi` prints them as `not exported: ...`. While any is left the header
   is incomplete, even with no hole. `tr.regen` prints the same summary per
   module and lists the refusals.
   An include conflict is listed as `conflict <type> (...)`: two headers the
   source needs (it calls functions of each) define that type differently,
   so no source including both compiles. When a type is defined in several
   headers, the source includes the one of the functions it calls with it,
   never two different definitions. A conflict is left to you (change the
   headers or which functions the code calls); `tr.translate` exits 1 and
   `tr.regen` writes nothing while one is open.
   `TR_DEBUG=1` adds tracebacks for internal errors.
3. Fill only the holes it reports (next section).
4. Run `tr.regen`, then the gate.

## Holes and hand fills

A hole is a function with no translation rule. The generated `.cpp` then holds
`#error "hole: <name>: <reason> (line <n>)"` in its place. You write a fill:

- `holes/<module>/<function>.cpp` replaces the C entry of a refused function.
  Methods use `Class_method`. A C-only function with no Python twin (an ABI
  companion such as a `_count` function) uses its C name. The fill is plain
  C++ with the header's signature. Start it with a comment that quotes the
  Python it stands for. A filled function keeps its C entry, so its callers
  translate and call that entry (its header signature) instead of becoming
  holes themselves.
- A dispatch fill (first lines contain `hole fill (dispatch`) is used even
  though the function translates. Its C entry first dispatches on a C-only
  struct field. That field is declared in `holes/<module>/<Class>.fields`,
  which `tr.abi` adds to the generated struct.

- An ABI hole is a function that translates but whose C entry does not fit
  the existing header (the hand ABI), for example a Python int behind a C
  `int` when the header documents no value for a failure. The source holds
  `#error "abi hole: <c name>: <reason>"`, and it is a hole like any other:
  `--analyze` lists it (`hole <name> (abi hole: ...)`), it is counted, and
  `tr.regen` writes nothing while it is open. A fill of the function
  (`holes/<module>/<function>.cpp`) replaces its C entry. A Python int
  behind a narrower C `int` is narrowed, with a range check, when the
  header's comment documents the entry's failure value ("Returns 0 for a
  NULL spec or vec == 0"): a NULL argument it names, a Python raise and an
  out-of-range result return that value.

Fills and the hand routines in `tr/adapters.py` and the prelude are data
keyed by module and function name.

## The self-test

From `platform/`, before and after any change under `tools/translator/`:

```
python -m pytest tools/translator/tests
```

It translates pinned copies of the attention backward `valu` and `counted`
modules (with `addr`'s header) from `tests/fixtures/` and compares the
headers and sources with `tests/fixtures/golden/`, checks that two runs are
byte-identical, and checks the facts keys and stale warnings. It needs the
pinned clang-format (it skips without it), and runs quickly on CPU with no GPU
or engine build required. It also records the `transpose` platform instance from the
real tree, to check the platform paths. No CMake target or CI lane runs it. A change that is meant
to alter the output updates the goldens explicitly:

```
python -m pytest tools/translator/tests --update-goldens
```

then review the golden diff with the change.

## The gate

From `platform/`, at each LLVM flavor:

```
ROCKE_LLVM_FLAVOR=llvm20 python tools/check_byte_identity.py --only attention
ROCKE_LLVM_FLAVOR=llvm22 python tools/check_byte_identity.py --only attention
ROCKE_LLVM_FLAVOR=llvm23 python tools/check_byte_identity.py --only attention
ROCKE_LLVM_FLAVOR=llvm24 python tools/check_byte_identity.py --only attention
```

The translated modules are shared by every attention backward family, so gate
all attention families, not only the module's own parity pair. Build the
engine with gcc and clang as CI does (warnings are errors). A low config count
means the run stopped early, not that coverage is complete.

## Limits

No module in this tree is translated yet. The translator was built and checked
on the attention backward port: its `valu`, `counted`, `aux` and `addr`
modules regenerate byte-identical to the Python on every attention parity
config (31 families, 3,083 configs per LLVM flavor, gcc and clang). Over the
eight larger backward modules (addr, band, sinks, ring, frag, gemm, sched,
lds), about 77% of the Python lines translate mechanically; hand fills count
as not mechanical.

- Packages: `tr/package.py` has `attention_bwd`, the platform instances
  `transpose`, `batched_transpose`, `transpose_bc`, `batched_contraction` and
  the gfx1250 `qwen3_kv_cache`, `qwen3_qk_norm_rope`, `qwen3_sampler` and
  `qwen3_token_embedding`, and the arch-qualified library instances
  `gfx942_kda_chunkwise`, `gfx950_kda_chunkwise`, and `gfx950_gdn_decode`
  (which write generated headers into `library/cpp/include/rocke/` via
  `header_dir`). A module that names its C entries another way (for example
  `rocke_fmha_varlen_*`) needs its own entry before the translator pairs its
  functions with the C twins.
- Platform helpers: the maps list the `rocke.helpers` functions a package
  imports and their C twins, and a call to one goes through its twin when
  the Python and C parameters pair up (by name, then position; out, count
  and builder parameters by role). A method of the rocke.* class such a
  helper returns (`TensorView.tile`, `TileWindow.load_vec`) goes through
  `rocke_<stem>_<method>` when its header documents it as
  `<Class>.<method>`. A Python argument with no C parameter (for example
  `make_lds_view(exclusive=True)`) is a hole unless it is the default.
- Types come from a parity driver `<module>_emit` (`tr.record`); a module
  with no driver cannot be recorded.
- Not handled yet: mixed-arity tuples, `next()` over a generator, a
  module-level dataclass instance, an `@cache` keyed by a tuple, `==` on an
  optional int, a staticmethod whose first parameter looks like `self`, `set`
  values, calls into modules with no C twin (`rocke.analysis`), and generators
  as a C ABI (the `_count` / `_round` split is hand-listed in
  `tr/adapters.py` GENERATORS).
