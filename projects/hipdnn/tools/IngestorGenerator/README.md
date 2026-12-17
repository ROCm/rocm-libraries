# hipDNN IngestorGenerator

Generates a hipDNN generic-kernel-ingestor descriptor bundle from a YAML config:
KMD/UED/UMD/UHD/UDD/KDP JSON, a native-symbol stub, a complete pack-shape census test, a
matcher-test stub, and five CMake/registration text fragments. It follows
`projects/hipdnn/tools/DescriptorGenerator`'s conventions with two deviations:
`undefined=StrictUndefined`, so an unset UUID cross-reference fails at generation time,
and a required `--force` to overwrite a non-empty output directory. Descriptor ids stay
stable across regenerations (see [Descriptor ids](#descriptor-ids)), but the C++ files are
regenerated from scratch: generate into scratch space, including when extending an engine,
and splice addition-only with `tools/splice_additions.py` (see
[Extending a live engine](#extending-a-live-engine)).

Generation is toolchain-free and issues **no compiler evidence**: a complete integration
also needs artifact agreement, real native loading and engine-attributed numerical device
proof. The [ingestor RUNBOOK](../ai/skills/hipdnn-ingestor-engine/RUNBOOK.md) owns the
only ordered create/extend procedure.

## Prerequisites

- Python 3.10+
- PyYAML >= 6.0
- Jinja2 >= 3.1

## Setup

```bash
cd projects/hipdnn/tools/IngestorGenerator
/absolute/path/to/python3.10+ -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Name the interpreter by absolute path; `python3` resolves through `PATH`. On a Windows
checkout every `.venv/bin/<tool>` below is `.venv/Scripts/<tool>.exe`.

Introspecting a rocKE builder (`codegen.sources.introspect`, and every config or tool that
resolves a `kernel_source.kind: rocke` builder) imports the kernel module, so the rocKE
library must be on `PYTHONPATH`. From this directory, for the in-tree provider:

```bash
PROVIDER=../../../../dnn-providers/hip-kernel-provider
export PYTHONPATH="$PROVIDER/rocke/library:$PROVIDER/rocke/platform/python"
```

Without it the import fails with `RockeIntrospectionError: module not importable ...
No module named 'kernels'`. On Windows the separator is `;`.

### The optional archive dependency

`tests/test_verify_variant_sets.py`'s `TestRealArchiveSelectedConsumer` writes a real kpack
archive and needs `rocm_kpack`, which ships in the rocm-kpack checkout rather than on PyPI.
Point `HIPKERNELPROVIDER_ROCM_KPACK_DIR` at that checkout's `python` directory, the same one
the packaging suite's `PYTHONPATH` entry and `--kpack-python-dir` name:

```bash
export HIPKERNELPROVIDER_ROCM_KPACK_DIR=/opt/rocm-kpack/python
```

Unset -- or exported empty, which counts as unset -- that class runs if `rocm_kpack` is
importable anyway and **skips** otherwise; set but wrong fails loudly, because naming one is
a request to run the class. See the
[packaging reference](../../../../dnn-providers/hip-kernel-provider/descriptor-packaging/README.md).

## Usage

```bash
# Preview what would be generated, without writing anything or creating the
# output directory.
.venv/bin/python generate.py \
    --config configs/scale_add.yaml \
    --output-dir /tmp/scale-add-bundle \
    --dry-run

# Generate for real.
.venv/bin/python generate.py \
    --config configs/scale_add.yaml \
    --output-dir /tmp/scale-add-bundle

# Regenerate into a disposable output directory, never a live engine directory: --force
# overwrites every file, hand-filled C++ included. --force is REQUIRED for a non-empty
# output directory.
.venv/bin/python generate.py \
    --config configs/scale_add.yaml \
    --output-dir /tmp/scale-add-bundle \
    --force

# Do not generate. Report unfilled stub markers in the files this config's
# engine emits. --emitted-root is repeatable and defaults to --output-dir.
.venv/bin/python generate.py \
    --config configs/scale_add.yaml \
    --output-dir /tmp/scale-add-bundle \
    --check-placeholders \
    --emitted-root <provider-engine-dir> \
    --emitted-root <provider-tests-dir>

# Regenerate an engine that is already installed in the provider tree: its descriptor
# ids are reused automatically ("Reusing ids from the installed bundle <path>").
.venv/bin/python generate.py \
    --config configs/gfx1151_wmma_attention.yaml \
    --output-dir /tmp/gfx1151-bundle

# Continue from a previous scratch directory instead (the next pass of a new engine).
.venv/bin/python generate.py \
    --config configs/scale_add.yaml \
    --output-dir /tmp/scale-add-bundle-2 \
    --ids-from /tmp/scale-add-bundle/test_descriptors/unit/<slug>

# Give every descriptor a new id: an engine that is being replaced or renamed.
.venv/bin/python generate.py \
    --config configs/scale_add.yaml \
    --output-dir /tmp/scale-add-bundle-3 \
    --new-ids
```

With `--stamp-provenance`, every KDP the run writes carries `provenance.generated_from`:
the `--config` (and `--manifest`, when given) path, plus `generator_commit` and
`rocke_commit`, each the last commit touching that tree (`-dirty` when it has local edits).
It is informational: `catalog_diff` compares only `provenance.specialization_contract`, so
a regeneration at a later commit still diffs clean. It is off by default because the
commits change with every checkout, so a stamped KDP never regenerates byte-identical. A config kernel may carry `provenance.rocke_spec_id` /
`rocke_tuning_id`, which `registry_enumerator.py` fills from the pin and the registry. Only the
expanded (`kernels:`) form carries it: the compact `variants:` form that `factorise_config.py`
writes, and so `variant_reduce.py`'s reduced selection, has no per-kernel provenance, and neither
do the shipped selections.

Exit codes: `0` success; `1` a gate refusal or internal failure: with `--strict`, a pack
arch over `reduction.aot_budget_per_arch` (checked before anything is written),
`--check-placeholders` findings, an emitted file that cannot be read back, or a template
error; `2` unusable input: a missing or invalid config, a non-existent `--emitted-root`, an
`--output-dir` that is not a directory, a non-empty output directory without `--force`,
a config the renderer rejects, `--check-placeholders` on a slotted config (descriptors
only: nothing to check), an `--ids-from` or `--engine-ids-from` that does not exist,
is not a directory or does not yield usable ids (ambiguous, wrong bundle, missing KDP),
`--new-ids` together with `--ids-from` or `--engine-ids-from`, or a bad flag (argparse).
`--dry-run` resolves ids too, so it exits 2 for an unusable previous bundle. A default run
and `--dry-run` read the previous version, so on a checkout where the previous version's KDP
is a DVC output that has not been pulled they exit 2, for a home and a satellite bundle
alike. The message names the `.dvc` pointer: run `dvc pull` first, or pass `--new-ids`.
`--check-placeholders` resolves ids only when sibling bundles are found or
`--engine-ids-from` is given, and then exits 2 the same way. Otherwise it reads no ids, and
the unpulled KDP is reported as a missing file, so it exits 1 (the gfx950 config does).

## Descriptor ids

Every descriptor (the UED, KMD, UHD, UDD, each UMD and KDP, and every kernel) carries a
UUID. A UUID is never derived from content: a new descriptor gets a random one, and a
regeneration reuses the id of every descriptor it can match in the previous version of the
bundle. Reuse is the default. The previous version is the first of these that holds a
bundle (a UED or a KDP):

1. `--ids-from DIR`, the previous version of this bundle;
2. the bundle installed in the provider tree,
   `dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/<descriptor-dir>`
   (the generator prints `Reusing ids from the installed bundle <path>`);
3. `<output-dir>/<descriptor-dir>`, when it already holds a bundle. When a bundle is
   installed, this one is also read as a second, gap-filling source (below).

`--new-ids` reads nothing and gives every descriptor a new id; use it for an engine that is
being replaced or renamed. It contradicts `--ids-from` and `--engine-ids-from`, and it
turns off sibling discovery (below).

An installed or `--ids-from` bundle is read strictly: an unusable one is an error. When the
installed bundle is used by default and the output directory also holds a bundle (a previous
scratch pass), that bundle is read as a second, gap-filling source (`Also reading <dir> for
the ids of descriptors added since installation, slot descriptors included; installed ids win
wherever both have one.`). A scratch bundle made with different engine ids (say a `--new-ids` run), or one that
cannot be read, is ignored with a stderr warning. An explicit `--ids-from` replaces the
default, and the installed bundle is then not consulted. Regenerating an
unchanged config rewrites every descriptor byte for byte, and adding a kernel adds only
that kernel's id. JSON is written with LF on every OS, so it matches the git blobs and the
DVC-stored KDP.

| Descriptor | Matched on |
|---|---|
| UED, KMD, UHD, UDD, kernel-scoped UMD | present in the previous bundle (UHD only when the config still declares a heuristic; the UED references it as `sort_kernel_catalog.default`) |
| KDP (pack) | `<namespace>:<kdp stem>` |
| Operation UMD (multi-pack) | the matched KDP's operation matcher |
| Kernel | the kernel's metadata, completed with the **current** KMD defaults, plus its effective arch (`kernel.arch`, else the pack's); the new `kernel_source` (a multi-launch kernel's `sources`) must still say what the prior one said |

Kernels are matched on the whole key (completed metadata tuple plus effective arch) first.
A kernel left over then takes a left-over prior id when each side has exactly one kernel
with that tuple, so widening or narrowing a kernel's arch keeps its id. A tuple shipped at
several arch tiers is told apart by arch alone. Names and positions play no part, so
inserting, reordering, renaming or moving a kernel between packs keeps its id, and so does
a priority-only change (only the source counts: `kernel_source`, or a multi-launch kernel's
`sources`). A metadata (tuple) change or an ambiguous tuple gets a new id.

A reused id also requires the new source to still say everything the prior one said, at the
same values (compared recursively, the spec included). A multi-launch kernel (one carrying
`sources`, a map of launch name to `kernel_source`) is compared launch by launch, and the
two sources must name the same launches. A value the prior stated that the new source
changes or drops is a **retune**: the same completed tuple built from different compiled
bytes gets a new id (the old id is retired, so the summary shows the name once under
retired and once as minted), because RFC 0017 (Identity collisions) leaves open whether an
id may stay with changed compiled bytes, and a plan that records only which kernel was
picked would resolve a reused id to different code on replay. An arch move combined with
such a change also gets a new id. A field only the new source carries is tolerated only
inside `spec` (inside each launch's `spec` for a multi-launch kernel), the convention
`catalog_diff.py` uses by default but applied per kernel: the spec is keyed on the previous
kernel's own fields, not on every field the shipped KDP states. A new spec field is
tolerated because it cannot be told from a knob newly stated at its default (the enumerated
registry states `lds_k_row_pad` where the shipped specs omit
it). Any other field the new source adds or changes, such as a newly stated `target`,
changes the compiled bytes and is a retune. The limitation: a spec knob newly stated at a
**non-default** value under an unchanged tuple is not detected and keeps the id. To force
new ids for a deliberate retune, change the metadata tuple or use `--new-ids`. Retuning
retained kernels is therefore not reliably detected, and `tools/splice_additions.py`
refuses it as a changed retained kernel.

A retuned kernel keeps the id minted for its new source across reruns: when the
scratch pass already holds the kernel's key with the new source, its id is used even though
the installed bundle holds that key with the old source. The installed id still wins
whenever the installed source covers the new one.

An id that is no longer used (a removed or changed kernel, a dropped pack) is not given to
an unrelated descriptor. One case follows the tuple instead: a kernel removed and a
different kernel added with the same tuple at another arch are paired by the second pass,
because an arch move cannot be told from a removal plus an addition, so the new kernel
takes the old id (the summary's arch clause, below, names it). Prior kernels that share one
tuple and one effective arch are all dropped from reuse rather than guessed.

The command prints the outcome after generation:
`Ids: reused T from <src> (engine E, packs P[, operation UMDs O], kernels K), minted M,
retired R[: name, name (+N more)][; engine ids from <dir>][; X kept an id across an arch
change: a, b (+N more)]`. The retired names follow `retired R` directly; `; engine ids
from <dir>` appears when the engine-level ids came from a different bundle than `<src>`
(a satellite reading its home); the arch clause is always last. `--dry-run` prints the same
account as `Ids (would be): ...` after its file list. A first run for a brand-new engine
prints `Ids: none found to reuse; minted N (new bundle)`, and `--new-ids` prints
`Ids: --new-ids; every id is new (minted N)`.

- A directory with a UED but no KDP is an error, not an empty history. The shipped gfx950
  KDP is stored with DVC (`artifacts.dvc` in its descriptor directory): fetch it into
  `artifacts/` before regenerating, or generation refuses rather than give every kernel a
  new id.
- A document id that appears twice under the previous bundle is an error (exit 2), usually
  a stale KDP left beside a renamed pack's new one. The message names both files: delete
  the stale one.
- A kernel id held by both this bundle's previous KDP and a sibling's KDP is an error
  (exit 2) that names both KDP paths (`also in`): ids must be unique across the engine's
  bundles, so remove the duplicate from the one that should not own it.
- A run that would write a top-level KDP for a pack whose KDP the target bundle already
  holds as a DVC artifact under `artifacts/` is refused (exit 2) before anything is
  written: the next run would find the pack id twice. Generate into scratch and splice
  (see [Extending a live engine](#extending-a-live-engine)).
- `--ids-from` must be this bundle's own directory (its path, taken as given and not
  resolved through symlinks, ends with the config's descriptor directory); a sibling
  bundle is found automatically when installed, and otherwise goes to `--engine-ids-from`.
- Anything in a live KDP that is not in the config (a hand-appended kernel) is reported as
  retired and dropped.
- Warnings on stderr, none fatal: a DVC pointer whose tracked output does not hash to the
  recorded md5 (a stale or edited local artifact: `dvc pull` to restore it, `dvc add` to
  record it); a previous KDP that holds no kernels while the config has some (`Warning: ...
  holds no kernels`: a truncated or placeholder artifact would remint every kernel); a
  directory beside the bundle that holds no UED and no KDP but does hold a
  `*.dvc` pointer whose artifact is absent (an unpulled satellite KDP is invisible to
  sibling discovery and to the duplicate check: `dvc pull`; a directory already identified
  by a UED or KDP is not repeated, and a home whose KDP is unfetched is an error when read);
  with `--engine-ids-from`, another bundle of the same engine in the
  same family folder that is not named; and, before anything is written, descriptor files
  in the output descriptor directory that this run will not write and that stay there,
  usually a removed pack's KDP. Delete that file: the next run would read it as part of the
  previous bundle.
- The summary line ends with `; N kept an id across an arch change: <names>` when a kernel
  kept its id although its effective arch changed. The tuple-only second matching pass can
  also pair two different kernels this way, so that clause is the place to look.
- An engine renamed since the output directory was generated is an error for the output
  directory fallback, with a hint: use `--new-ids` or clear the directory.

### Iterating within a ticket

**An extension of an installed engine.** Regenerating into the **same** output directory
with `--force` keeps the ids of both the installed kernels and the kernels added since
(see the gap-filling source above). Generating into a **new** directory on each pass has
nothing to read for the added kernels, so they are reminted (the generator warns when
descriptors got new ids and a directory beside `--output-dir` holds an earlier generation
of this engine that was not read: `Warning: N descriptor(s) got new ids, and <dir> holds
an earlier generation of this engine that was not read. If it is the previous pass, run
again with --ids-from <dir>.`): pass `--ids-from <previous
scratch>/descriptors/rocKE/<slug>` instead (an explicit `--ids-from` replaces the default,
so the installed bundle is not consulted).

**A new engine, nothing installed yet.** Each pass generates into a **new** scratch
directory with `--ids-from <previous scratch>/descriptors/rocKE/<slug>`
(`test_descriptors/<set>/<slug>` for a direct-load bundle). The **same** directory needs
`--force` and also keeps the ids, since the output tree is the previous version.

Either way, regenerating into the same directory regenerates the C++ stubs from scratch and
overwrites hand-filled bodies. Hand-fill and splice only once the descriptors settle, or
keep the hand-filled C++ outside the scratch directory.

### More than one bundle for one engine

Several bundles of one engine are a **home** (it holds the UED, KMD, UHD, UDD and
kernel-scoped UMD) and **satellites** (each holds only its KDP). For a packaged config the
other bundles installed beside this bundle's installed directory (the same family folder
under `.../kernel_ingestor_engine/descriptors/`) are **found automatically**: a directory
counts when it holds the engine's UED (by name) or a KDP naming that UED's id. A home finds
its satellites, and a brand-new satellite, whose own directory is not installed yet, finds
its home. The generator prints `Reusing the engine's ids from the installed bundle(s)
<dirs>`. A satellite then reuses the home's engine-level ids, so the loader sees one
engine, and the kernels of the other bundles seed the engine-wide de-dup, so an equal kernel
at an equal arch is dropped and a competing one is refused. A satellite's own KDP and
kernel ids are always its own. Two UEDs with one name and different ids make the loader
drop both.

`--engine-ids-from DIR` (repeatable) is the **override**, for bundles outside the provider
tree such as scratch directories. Naming any turns discovery off, so name **every** other
bundle of the engine, the home included; a bundle left out drops out of the duplicate check,
and a stderr warning names an unnamed sibling in the same family folder. `--new-ids` turns
discovery off as well. If discovered siblings sit beside a config that cannot be a satellite
(multi-pack), the error says the installed bundles were picked up
automatically. `--check-placeholders` resolves ids when siblings are found, and a
satellite's placeholder check expects its KDP alone (`Located 1 of this engine's 1
shippable files`).

- Sibling mode is for **packaged**, **single-pack** bundles whose descriptor directories
  share the home's first component under `descriptors/`.
- A satellite needs its own `authored_subpath`; it must not write into the home's folder.
- The engine block of a satellite's config must equal the home's. A mismatch is an error:
  change the engine block in the home and regenerate every satellite after it.
- A satellite writes only its KDP. Its C++ and fragments name the engine's existing classes
  and are not spliced.

### Extending a live engine

A scratch render also holds the engine-level files and hand-fillable stubs, so never copy a
scratch descriptor directory over a live one: that replaces shared objects and hand-filled
bodies, which [extend.md](../ai/skills/hipdnn-ingestor-engine/extend.md) forbids. Ids are
reused by default (see [Descriptor ids](#descriptor-ids)), so the render already carries
the retained ids. Render the edited config into an empty scratch directory (generating in
place over a bundle whose KDP is a DVC artifact is refused), then splice
only the additions:

```bash
.venv/bin/python tools/splice_additions.py \
    --scratch <scratch>/descriptors/<producer>/<bundle> \
    --live <provider>/src/engines/kernel_ingestor_engine/descriptors/<producer>/<bundle> \
    --report splice_report.json      # add --check to verify without writing
```

The tool pairs documents by file name and kernel entries by `name`, maps every scratch UUID
to its live twin (the identity for everything retained when the installed ids were reused), and refuses (exit 1, nothing written) if a live file or kernel is missing
from scratch, or if any retained document or kernel differs beyond that UUID map. New
kernel entries are appended after the live ones with their new ids; a scratch-only file
(for example a new pack's KDP) is written whole with its references remapped. Retained
bytes and line endings are kept, so the KDP change is a pure insertion.

A KDP stored with DVC (gfx950: `<bundle>/artifacts/`) is not in the bundle directory, so
`--live <bundle>` does not see it and would write a second whole KDP beside `artifacts/`.
Splice that KDP by hand, or with the tool on the KDP alone: copy the scratch KDP into an
otherwise empty directory, pass that as `--scratch`, and pass `--live <bundle>/artifacts`.
Then record the new bytes with `dvc add artifacts` there, not `git add`.

The generated census test (`tests/Test<Name>Packs.cpp`) carries no UUIDs and is emitted in
the provider's clang-format form, so copy it over the live one. The native and matcher
stubs are never copied over hand-maintained files.

For a provider that exports an engine-name constant in
`IngestorPacks.hpp`, set `engine.census_name_symbol` to that C++ identifier.
The generated census then uses the provider's name for its lookup and names
a descriptor/pack mismatch explicitly. Omit the field for engines without
an exported constant; their census uses the literal `engine.name`.

Review descriptor diffs with `--diff-algorithm=histogram` (or `patience`). Kernel entries
are near-identical blocks, and Git's default (Myers) algorithm can pair the wrong ones:
inserting 52 entries between existing ones in an 840-entry KDP (the gfx950 dense catalog
before its head-count collapse) reads as 5249 insertions and 2493 deletions by default,
and as 2756 insertions and 0 deletions under histogram or patience. To make that the
default for KDPs in your clone only:

```bash
git config diff.kdp.algorithm histogram
echo '*.kdp.json diff=kdp' >> "$(git rev-parse --git-path info/attributes)"
```

The splice tool appends rather than interleaves, so its output reads as pure insertion
under every algorithm.

### Shipping a trained model

`uhd_gen promote` copies a trained model into the bundle's `heuristics/` subtree and adds
its UHD id to the UED, per arch: `sort_kernel_catalog.<arch>` after `default`, or a new
role (`predict_engine`, `predict_applicable_kernels`) at the end of the document. The
generator writes the UED too, so record the same binding in the config, or the next
regeneration drops it (and the regeneration gate's byte compare fails):

1. Run `uhd_gen promote` on the bundle. It prints the arch and the model's UHD id.
2. Add them to `engine.heuristics`, in the order promote added them. For a registry-driven
   engine put them in the manifest's `engine` block (`configs/<bundle>.engine.yaml`) **and**
   the selection (`configs/<bundle>.yaml`): `registry_enumerator.py` copies the manifest's
   `engine` into every config it writes, and regeneration gate g4 requires the selection's
   engine to equal it, so a binding only in the selection fails g4 and the next
   enumeration drops it.

   ```yaml
   engine:
     heuristics:
       sort_kernel_catalog:
         gfx942: [4b750e22-2656-46ce-89e7-be9ba588d732]
     trained_catalog_sha256:
       gfx942: <tools/catalog_fingerprint.py>
     trained_codegen:
       gfx942:
         llvm_flavor: llvm24
         sha256: <tools/codegen_fingerprint.py>
         trained_at: <commit the timings were taken at>
         basis: retrained
   ```

   For a rocke catalog, record beside the binding what the models were trained on:
   `trained_catalog_sha256` and `trained_codegen` for the same arch keys (see "Trained
   rankers and catalog changes"). The loader refuses a `sort_kernel_catalog` binding over a
   rocke catalog without both. Other kernel kinds may omit them.

3. Regenerate. The UED comes out byte-identical to the promoted one; nothing else
   changes, and the reader still resolves the native UHD from `default` only, so the
   model UHD under `heuristics/` mints and reuses no id.
4. Add the model's DVC pointer: in its leaf folder
   (`heuristics/<ued-id>/<role>/<arch>/<metric>/`) run `dvc add model.bin`, append
   `remote: ingestor` to the new `model.bin.dvc`, and commit the pointer and the `.gitignore`
   `dvc add` writes beside it, with `heuristic.uhd.json`. One pointer per model, not one for
   `heuristics/`; the provider's configure scan and `dvc pull -r ingestor` read it. A build
   that did not pull the model ships without it and warns; one built with
   `HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON` fails instead.
5. Add a `TRAINING.md` beside the model (in its `sort_kernel_catalog/<arch>/` or metric folder): the
   catalog and codegen fingerprints, the commit and toolchain it was trained at, and the
   shape sets it was trained and validated on. Later re-records and revalidations append
   to it (see "Trained rankers and catalog changes").

Roles are the three promote accepts. Keys are one concrete arch (`gfx942`, not `gfx9` or
`gfx950-dcgpu`); `default` is allowed except under `sort_kernel_catalog`, whose `default`
is the generator's native UHD (so that role also needs `heuristic: native`). Values are
what promote writes: a non-empty list of distinct UUIDs for every role -- one model per
ranking metric for `sort_kernel_catalog` and `predict_engine`, and the candidate generators
(`predict_applicable_kernels`) for future JIT spaces. A slotted engine refuses the key: it
binds its rankers per slot, with `slots[].heuristics` (see "Slotted engines"). Without
`engine.heuristics` every output is unchanged.

## Output

The descriptor directory mirrors the authored root, so the emitted tree copies across
verbatim. `direct_load` emits under `test_descriptors/<set>/<slug>/`, `<set>` being the
`authored_subpath` the config must name. A `direct_load` bundle the plugin ships instead
names `authored_subpath: descriptors/<producer>/<bundle>` and emits there verbatim: the
packer passes its `embedded_source` descriptors into the production shard unchanged, and
its kernel sources must be embedded in `hip_kernel_provider_impl` under keys equal to each
`source_file` (`hkp_verify_embedded_sources` checks both). `packaged` emits under
`descriptors/<producer>/<bundle>/`, defaulting the subpath to `<kernel_source_kind>/<slug>`.
`<slug>` is the engine slug, the snake_case of the engine's local name; it names the files.
The folder is the `authored_subpath` and may differ from it:
`hipkernel:Gfx942AttentionUnified3d` writes `gfx942_attention_unified3d.*` files into
`rocKE/gfx942_attention_unified_3d/`.

```
<output-dir>/
  <descriptor-dir>/                 # test_descriptors/<set>/<slug>/ (direct_load)
                                    # descriptors/<producer>/<bundle>/ (packaged, or
                                    # direct_load shipped by the plugin)
    <slug>.kmd.json                 # KMD -- the engine's per-kernel metadata schema
    <slug>.ued.json                 # UED -- the engine descriptor
    <slug>.udd.json                 # UDD -- dispatch symbol (a slotted engine: one
                                    # <slug>_<slot>.udd.json per slot)
    <slug>.uhd.json                 # UHD -- only when engine.heuristic != "none"
    kernel_dtype_matches_graph.umd.json   # the one shared kernel-scoped matcher
    <slug>.kdp.json                 # single-pack engine: one KDP named after the slug
    <slug>_<pack>.kdp.json          # multi-pack engine: one KDP per pack
    operation_is_<disc>.umd.json    # multi-pack engine with discriminators ONLY -- one
                                     # operation-scoped UMD per pack. A single-pack or
                                     # sharded engine emits ZERO of these; see "UMD
                                     # policy" below.
  packs/<Name>Native.cpp            # native-symbol stub (graph_match/kernel_match/
                                    # score/dispatch bodies are all `// TODO`)
  tests/Test<Name>Packs.cpp         # COMPLETE pack-shape census -- not a stub
  tests/Test<Name>Matchers.cpp      # matcher-test stub (fixture shape only)
  fragments/*.txt                   # 5 CMake/registration fragments, see below
```

### UMD policy

A UMD is emitted **only** for genuine per-pack narrowing; topology/shape/dtype
applicability belongs in the UED's `graph_match`. A **single-pack** engine gets **zero**
graph-scoped UMDs, its one pack's `matchers[]` naming only the shared kernel-scoped dtype
matcher; a **multi-pack** engine gets **one** graph-scoped operation-matcher UMD per pack
(each pack setting a unique `discriminator`), plus that same shared matcher.

A multi-pack engine whose packs declare **no** `discriminator` is one catalog sharded
across KDP files, for example one pack per dtype so that no file holds the whole catalog.
It is treated like a single pack: zero graph-scoped UMDs, every shard naming only the
shared kernel-scoped matcher, and the engine's `graph_match` admitting every shard. Either
every pack of an engine declares a `discriminator` or none does.

### Native-symbol stub shape

`packs/<Name>Native.cpp` declares symbol names and registers hooks through typed
`SymbolScope<Handle>` calls in `register<Name>Symbols()`. Fill every applicable
placeholder. Returning `std::nullopt` from `graph_match` empties the **whole** engine
catalog; it is not a per-candidate decline. A heuristic-disabled engine has no scorer
declaration, implementation or registration, and no UHD.

### `graph_match` arms

A UED's `graph_match` takes one of two arms. The generator emits the `native` arm:
`<slug>.ued.json` carries `"graph_match": {"native": "<namespace>.graph_match"}`, and
`packs/<Name>Native.cpp` declares and registers that symbol. Keep the `native` arm when
an engine uses `shared_workspace` or computed tokens that a declarative pattern cannot
publish. The declarative `nodes` arm
([RFC 0020 §4.3](../../docs/rfcs/0020_UniversalEngineDescriptor.md#43-the-nodes-pattern-normative))
is also supported. The generator does not emit it, so write it by hand:

1. In the emitted UED, replace the `native` key with a `nodes` array. Take each opcode,
   operand name and result name from the op-schema registry
   (`projects/hipdnn/flatbuffers_sdk/op_schema_registry.json`). A binary pointwise engine
   looks like this:

   ```json
   "graph_match": {
     "nodes": [
       {"kind": "op", "id": "pointwise", "op": "pointwise",
        "operands": {"in_0": "$input_a", "in_1": "$input_b"},
        "results": {"out_0": "$output"}}
     ]
   }
   ```

2. Name the node `id` values and the `$` variables as your criteria and dispatch read
   them. The pattern publishes each variable as a tensor root and each node `id` as a
   node root (RFC 0020 §6). When converting from `native` to `nodes`, preserve any
   applicability checks beyond graph topology in your criteria or dispatch logic.
3. Delete the stub's graph_match function and its registration, or leave them (applies
   only to bundles that emit native stubs). Nothing resolves the symbol once the UED
   names no `native` arm.
4. For a single-pack engine bundle that emits pack-shape tests, change
   `CarriesNoGraphScopedMatcher` in `tests/Test<Name>Packs.cpp`. It asserts the `native`
   arm.
5. Validate the bundle and verify kernel selection. `hkp_pack` checks the pattern
   against the registry when it packs the root, and `hipdnn_validate_descriptors`
   compiles it when it loads the bundle
   ([The generate -> validate round trip](#the-generate---validate-round-trip)). Both
   reject a pattern the runtime would refuse. Also run a representative graph through
   the engine to confirm the expected kernel selects.

A `--force` regeneration writes the `native` arm back. Regenerate into a scratch
directory and copy the pattern across.

### Matcher-test stub

`tests/Test<Name>Matchers.cpp` constructs its `DeviceProperties` fixture **by value**,
never by querying the host (`hipGetDeviceProperties`/`getDeviceProperties()`), which
would make an arch-gated matcher test vacuous everywhere except CI's own arch
(`TestSdpaFwdPlanBuilder.cpp`).

### Pack-shape census test

`tests/Test<Name>Packs.cpp` exercises `discoverDescriptorSets()` and the provider's typed
registration/loading path against the finalized emitted inventory: pack/kernel identities,
counts, SDK version and runtime source kind come from the actual output, after
normalization and deduplication. Packaged runtime source kind is KPACK, not the authored
builder kind. The file is emitted in the form the provider's `.clang-format` (pre-commit
pins clang-format 18.1.4) produces, so a copy is not reformatted later;
`tests/test_packs_formatting.py` checks each manifest-backed shipped config against its live file and,
with `HIPDNN_CLANG_FORMAT` naming a binary, every shipped config against clang-format.

**The census lives in its own binary.** `Test<Name>Packs.cpp` is spliced into
`hip_kernel_provider_census_tests`; the generated matcher test stays in the ordinary
`hip_kernel_provider_tests`. Every census case needs a descriptor shard and the census
environment, so a census case inside the ordinary unit binary makes an ordinary unit run
require package state it should never need. The `cmake_test_sources.txt` fragment emits
the two `target_sources()` lines separately for exactly this reason; splice them into the
two different blocks rather than merging them.

Declare the literal `Test<Name>Packs` suite in one `hkp_register_census_tests()` call in
`.../src/tests/CMakeLists.txt`, beside `hkp_verify_embedded_sources()` and after the test
target exists:

```cmake
hkp_register_census_tests(
    TARGET hip_kernel_provider_census_tests
    PACK_NAME <the pack target holding this bundle's shard>
    ARCHES <the architectures this bundle actually emitted>   # optional; see below
    SUITES Test<Name>Packs
    EXPECTED_CASES
        <one line per case name the suite registers>
)
```

`EXPECTED_CASES` pins the suite's case-name set: optional to CMake, required for the census
to mean anything, since the execution half takes its obligations from the registered cases.
The `cmake_test_sources.txt` fragment emits it pre-filled; re-splice when the bundle's shape
changes.

`PACK_NAME` selects the wired pack target whose `OUT_ROOT` and arch list the entries
address.

**Shard eligibility is restricted, not universal.** `ARCHES` narrows registration to the
architectures the bundle emitted, intersected with the pack target's wired list, and the
fragment fills it in from this run's own inventory. The three spellings are distinct:

| `ARCHES` | Meaning |
|---|---|
| omitted | every arch the pack target was wired for -- the right answer for a bundle whose descriptors name no architecture |
| given | the intersection with the wired list; an arch the bundle ships nothing for is not registered at all |
| present with no values | a configure error, not "no restriction" |

`ARCHES *` is never correct: `*` is how a descriptor says it ships everywhere, and no
shard is named after it. Registering a bundle's suite for every product arch is the
failure this prevents -- a gfx950-only bundle otherwise gets a gfx942 entry that asserts
a gfx950 inventory against a gfx942 shard.

CMake registers one `hip-kernel-provider-hkp-census-<arch>-Test<Name>Packs` per eligible
arch, each running `hip_kernel_provider_census_tests --gtest_filter=Test<Name>Packs.*`
directly, with:

- `HIPDNN_TEST_CENSUS_SUITE=Test<Name>Packs`
- `HIPDNN_TEST_EXPECTED_ARCH=<arch>` (from the eligible list, not detected or read from descriptors)
- `HIPDNN_DESCRIPTOR_DIR=<that pack target's OUT_ROOT>/<arch>` -- its own shard, not a shared stage tree
- `HIPDNN_TEST_CENSUS_EXPECTED_CASES=<the pinned case names, comma-separated>`

Run it from the build-tree provider CTest directory:

```bash
ctest --test-dir <build>/dnn-providers/hip-kernel-provider \
  --no-tests=error -V -R '^hip-kernel-provider-hkp-census-<arch>-Test<Name>Packs$'
```

Nonempty `HIPDNN_TEST_CENSUS_SUITE` enables the native strict guard: an existing explicit
descriptor root and a nonempty expected arch are required before default-root setup, and
every registered case must execute and pass without skipping in **every** iteration,
including cases excluded by filters, disable flags or sharding. Listing only, zero
iterations, partial repeated runs, missing suites, wrong-arch data and missing/extra
identities fail. Without that variable, ordinary GoogleTest behavior applies.

**Eligibility follows the shard count, not the dialect.** An entry hands the binary one
directory, so declare a suite only where every case reads one pack target's shard;
`direct_load` qualifies on the same terms as packaged (the shipped `TestPointwisePacks` is
censused although `unit/pointwise/` is `embedded_source`). A suite reading two shards is
censused nowhere and states its inventory through its ordinary host run. Declaring one
suite at two pack targets is a configure error: the entry name carries arch and suite
alone. Host registration/loading proves nothing about dispatch or numerical correctness.

**The generator writes the call for a kpack bundle only.** A packaged bundle lowers to
one production pack target with a known arch list, so the fragment can emit a complete,
arch-restricted, case-pinned call. A direct-load bundle's authored set is chosen by the
author, so its call is hand-added -- and it **omits `ARCHES` entirely**, because its
descriptors declare no architecture and ship on every arch its pack target carries.
Writing `ARCHES *` or a bare `ARCHES` keyword there turns "unrestricted" into a shard
name nothing materializes or into a configure error.

## The five CMake/registration splice points

`fragments/*.txt` are text for a human (or the driving skill's extend flow) to hand-apply;
**nothing is auto-applied**. Each fragment names its splice point in a leading comment:

| Fragment | Splices into |
|---|---|
| `cmake_descriptor_files.txt` | Nothing -- a **statement** that no CMake edit installs descriptors; see below |
| `cmake_target_sources.txt` | `.../kernel_ingestor_engine/CMakeLists.txt`'s `target_sources(hip_kernel_provider_impl ...)` block |
| `ingestor_packs.hpp.txt` | `.../kernel_ingestor_engine/IngestorPacks.hpp` -- the `register<Name>Symbols` declaration |
| `ingestor_packs.cpp.txt` | `.../kernel_ingestor_engine/IngestorPacks.cpp` -- the `s_packs` table row |
| `cmake_test_sources.txt` | `.../src/tests/engines/kernel_ingestor_engine/CMakeLists.txt` -- **two** blocks: the census source into `target_sources(hip_kernel_provider_census_tests ...)`, the matcher source into `target_sources(hip_kernel_provider_tests ...)`. For a kpack bundle it also carries the `hkp_register_census_tests()` call for `.../src/tests/CMakeLists.txt` |

**`cmake_descriptor_files.txt` names no splice target because there is none.** The packer
walks a source root recursively and no descriptor is named in CMake, so installing a bundle
means placing its files under the right root: `test_descriptors/<set>/<slug>/` for
direct-load, `descriptors/<producer>/<bundle>/` for packaged. Each set is a separate pack
target walked by directory, so a bundle in the wrong set installs cleanly and is invisible
to the binary meant to read it. Authors repoint only
`HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT` and
`HIPKERNELPROVIDER_TEST_DESCRIPTOR_SOURCE_ROOT`.

A **satellite** bundle (a further bundle of an engine another bundle already installed;
the home is found automatically, or named with `--engine-ids-from`) installs only its KDP, under its own folder within the
home's family folder. The packer rejects a repeated descriptor id even when the content is
identical, so the engine-level files are never installed twice. The satellite's native stub,
tests and fragments name the engine's existing classes and are not spliced; the engine's
census test (`Test<Name>Packs.cpp`) asserts its own emitted kernel and pack names, so merge
the satellite's names into it by hand.

An `embedded_source` engine additionally needs an
`add_kernels_for_embedding(TARGET … FILES … KEYS …)` entry in
`.../src/tests/CMakeLists.txt`, each `KEYS` value equal to the `source_file` string its
descriptor authors; that belongs to the kernel source, so no fragment carries it. Authored
`hip`, `rocke` and `hsaco` are packaged into the shipped `kpack`.

**Both `IngestorPacks.hpp` and `IngestorPacks.cpp` edits are required.** A pack registered
in the header but missing from the `.cpp` `s_packs` table silently vanishes from the
unit-test binary (the static-archive linker drops an unreferenced object) while still
working in the plugin `.so`.

**The `s_packs` row's `resetModuleCache` follows cache ownership, not the dialect.** A
packaged row names `reset<Name>ModuleCache`, whose generated stub the implementation fills
in to clear its module cache; a packaged row set to `nullptr` still links and passes, and
the cache is never dropped. A `direct_load` row is `nullptr` unless the implementation
caches modules, as `hipkernel:Pointwise` does although its `unit/pointwise/` kernels are
`embedded_source`; that implementation defines its reset outside the pack's anonymous
namespace, declares it in `IngestorPacks.hpp` and names it in the spliced row.

## The generate -> validate round trip

`hipdnn_validate_descriptors` requires a build configured with
`-DHIPDNN_ENABLE_KERNEL_INGESTOR=ON` (default **ON**) and the validator target built; a
missing binary means an unbuilt target, disabled capability or wrong build/install path.
Feed it runtime descriptors -- authored direct-load output or packed per-architecture
output, never unlowered rocKE authoring input.

```bash
# 1. Generate a bundle.
.venv/bin/python generate.py --config configs/scale_add.yaml --output-dir /tmp/scale-add

# 2. Validate it structurally, with no GPU and no linked provider. The path is the
#    bundle's own descriptor directory, which mirrors the authored root: scale_add
#    is direct_load with authored_subpath `unit`.
<build-dir>/bin/hipdnn_validate_descriptors \
    /tmp/scale-add/test_descriptors/unit/scale_add \
    --expect-engine hipkernel:ScaleAdd \
    --json
```

Exit 0 establishes descriptor parsing, cross-references and the expected engine's presence
within the validator's structural scope, and certifies nothing about native registrations,
matcher semantics, compiled specialization or device correctness.

`tests/test_round_trip.py` keeps this as a regression, opt-in under `-m round_trip` because
it needs a validator binary this repo does not build by default: point
`HIPDNN_VALIDATE_DESCRIPTORS` at your build's binary and run
`.venv/bin/python -m pytest -m round_trip`.

## Updating the captured catalog

The descriptors under `src/engines/kernel_ingestor_engine/descriptors/rocKE/<slug>/` are
generated (never at build time) from the selection `configs/<slug>.yaml`, drawn from the
registry space its manifest `configs/<slug>.engine.yaml` enumerates (RUNBOOK stages 2 and
6). `tests/test_registry_regeneration.py` gates the three against each other, once per `configs/*.engine.yaml`. The gates
compare specs, not code: `hkp_pack` builds unshipped spec fields at their current default
with the builder's current code, so review rocKE default and builder changes as changes to
the shipped engine.

| Gate | Fails when |
|---|---|
| g1 In registry | a selection kernel is not in the manifest's enumeration (name, shipped spec fields, metadata, `kernel_source` kind/source/builder, `default` marker, launch names/builders/roles), or omits a spec field the registry holds off its dataclass default |
| g2 Selection regenerates shipped | the shipped descriptors differ from `generate.py`'s output for the selection (`catalog_diff --strict-spec`, native symbols included) |
| g3 Registry regenerates shipped | the shipped descriptors differ from `generate.py`'s output for the manifest's enumeration, compared on the shipped spec fields; a `space: full` (reduced) catalog must be a `--subset` of it |
| g4 Header matches manifest | the selection's `engine`, `dialect`, `kernel_source_kind`, `workspace_policy`, `authored_subpath`, `kmd_fields`, `specialization`, `reduction` or launch set differs from the manifest's |
| g5 Vocabulary matches the matcher | a `specialization.vocabulary.dtype` spelling is not one the C++ matcher compares (or the matcher produces one the vocabulary lacks), or the matcher's source or dtype literals can no longer be read |
| g6 Specs hydrate | an enumerated or shipped spec (every launch of a multi-launch kernel) cannot be built by `hkp_pack`'s own `build_spec`, or the builder's support predicate declines it, or a module builder's kernels are not exactly the launched roles (the pack-time checks that need no comgr) |
| g7 Metadata is observed | an enumerated kernel's metadata differs from what its hydrated spec reports through the manifest's `specialization.bindings` (a field, or a bound method such as `mask_type`), or a binding names an attribute the spec lacks: `hkp_pack`'s agreement check, without the compile |

To update a catalog, from this directory: run the gates, diff the edited selection against
the shipped bundle (the report is the change under review), and check with
`catalog_diff.py --subset` that the shipped catalog is a subset of the regenerated registry,
which also lists the registry kernels the selection does not ship (none while the manifest
is `space: slice`):

```bash
PY="$PWD/.venv/bin/python"
SLUG=gfx950_attention_dense   # bundle folder and config stem (configs/$SLUG.yaml)
STEM=gfx950_attention_dense   # descriptor file stem: the engine slug. Not always $SLUG:
                              # gfx942_attention_unified_3d's files are gfx942_attention_unified3d.*
SHIPPED="$PWD/../../../../dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors/rocKE/$SLUG"
SCRATCH=$(mktemp -d)
D="descriptors/rocKE/$SLUG/$STEM"
"$PY" -m pytest tests/test_registry_regeneration.py -q
# Both generate runs below reuse the installed bundle's ids (the gfx950 KDP is a DVC
# object: fetch it into artifacts/ first, or generation refuses).
"$PY" generate.py --config "configs/$SLUG.yaml" --output-dir "$SCRATCH/selection"
# --strict-spec compares the FULL spec dict of every entry (not just the
# intersection of keys in the shipped catalog), catching new spec fields that
# hkp_pack would hydrate differently.  Use it whenever the shipped catalog and
# the regenerated one come from the same enumerate.spec_fields declaration.
"$PY" tools/catalog_diff.py --ignore-ids --strict-spec \
    --shipped "$SHIPPED/artifacts/$STEM.kdp.json" --shipped-kmd "$SHIPPED/$STEM.kmd.json" \
    --regenerated "$SCRATCH/selection/$D.kdp.json" --regenerated-kmd "$SCRATCH/selection/$D.kmd.json"
"$PY" tools/registry_enumerator.py --manifest "configs/$SLUG.engine.yaml" --out "$SCRATCH/registry.yaml"
"$PY" generate.py --config "$SCRATCH/registry.yaml" --output-dir "$SCRATCH/registry"
# --subset only: shipped ⊆ regenerated is the right check for the full registry
# (the registry may contain more tiles than the shipped selection). Its header
# names the regenerated-only spec fields it did not compare.
"$PY" tools/catalog_diff.py --subset --ignore-ids --shipped "$SHIPPED/artifacts/$STEM.kdp.json" --shipped-kmd "$SHIPPED/$STEM.kmd.json" \
    --regenerated "$SCRATCH/registry/$D.kdp.json" --regenerated-kmd "$SCRATCH/registry/$D.kmd.json"
```

To splice the reviewed change into `$SHIPPED`, follow [Extending a live
engine](#extending-a-live-engine): the gfx950 KDP is a DVC artifact, so splice it into
`$SHIPPED/artifacts/$SLUG.kdp.json` and run `dvc add artifacts`; copy nothing else over.
Because generation reused the installed bundle's ids, every id that stays is unchanged;
`catalog_diff.py --expect-ids` against the pre-splice KDP proves it. The gates above keep
`--ignore-ids`, which is harmless with reused ids and still required for a scratch made
with `--new-ids` or with nothing installed to reuse, which carries new ids. A metadata
change or a retune (a changed or dropped value in `kernel_source` or `sources`, or a field
added outside the spec) gives that kernel a new id; a rename or an arch change alone keeps it. A
hand-edited splice still keeps the UUID of every kernel that stays and is
checked the same way. Ship
any manifest change with it (raise `max_kernels` only deliberately), then rerun the gates.
Adding, removing or renaming kernels is also a heuristic-retraining decision.

## The pipeline tools

`generate.py` emits a bundle; the host tools below inspect distinct contracts. The engine
manifest (`configs/<slug>.engine.yaml`) is an authoring input, not compiler evidence, and
full compiled agreement reads the self-contained producing-build record, needing no rocKE
on the verifying machine.

| Tool | Answers | Invocation |
|---|---|---|
| `tools/verify_variant_sets.py` | Structural nesting/runtime tuple identity, sentinels and vocabulary; artifact-bound compiler agreement is the distinct, stronger mode. Checks every launch of a multi-launch (`sources`) descriptor: a binary's identity is its launches' `(name, builder, spec, role)` tuple (`(name, source, entry, build)` for `hip`, `(name, file, symbol)` for `hsaco`; on a packed tree each launch is keyed on `sha256` and `symbol`), a failure names its launch, and a descriptor with `sources` never nests in a single-launch one | `verify_variant_sets.py --mode {full,structural} [--provenance-root LABEL=DIR]... [--arch A] [--manifest MANIFEST] [--kpack-python-dir D] LABEL ROOT...`. `--mode` is required and has no default: `structural` reports compiled specialization agreement as NOT CHECKED by name and still exits 0 on the rest; `full` fails on a missing, unsupported or mismatched producing-build record **and** on any check that could not run (`GATE FAILED (N check(s) NOT RUN: ...)`). `--manifest` takes the engine manifest: the KDPs whose UED name equals its `engine.name` are the bundles to gate, and every pack of that engine is gated, and its `specialization.vocabulary` is the matcher vocabulary, which full mode requires over string fields no declaration spells out. `--provenance-root` names the sidecar tree mirroring that label's ROOT, needed for an installed tree, which ships no sidecars; an unknown LABEL or a malformed `LABEL=DIR` exits 2. Without `--kpack-python-dir`, full mode imports the installed `rocm_kpack`, then tries `/opt/rocm-kpack/python` (KpackPython.cmake's default); if neither imports it exits **3** with `ENVIRONMENT ERROR`, never a per-kernel gate failure |
| `tools/launch_surface.py` | Is every surface the C++ restates from the kernel's Python declared, guarded and tested? It never compares what the two halves compute | `launch_surface.py MANIFEST --check [--allow-unguarded]` |
| `tools/coverage_gate.py` | Structural, loading and serving obligations, reported separately; an unmet required obligation cannot pass | `coverage_gate.py --tree T --mode {full,structural} [--provenance-root DIR] [--arch A] [--manifest MANIFEST] [--validator V] [--expect-engine E] [--min-served N]`; `--mode` is required and governs what rung 1 may claim. `--manifest` is forwarded to rung 1 as above. A missing `--validator` makes rung 2 `loads-not-run`, a failure rather than a skip; an offline result is not serving evidence. This tool cannot run rung 3, so `--min-served N` with N > 0 fails the gate (`serving-not-run`); `tools/sweep.py`'s `min_served` is the device gate. `--provenance-root` mirrors `--tree`, for an installed tree, and is forwarded to rung 1 |
| `tools/registry_enumerator.py` | Which kernels does the rocKE registry offer this engine? Expands an engine manifest into a generator config; reports how a shape corpus falls on its cells (by cell axes; it does not check that a sequence length can be served); prints the space by knob with exact instance counts | `registry_enumerator.py --manifest M --out C [--shapes S] [--strict]`, or `--manifest M --plan-space [--strict]` (`--plan-space` with `--out` or `--shapes` is a usage error). Exit 2 is unusable input, naming the field: a malformed manifest, a duplicate key, a `ground_truth.value_map` whose keys differ from a cell field's values, or a builder value with no `specialization.vocabulary` mapping; `--strict` makes exit 1 mean an instance count over `aot_budget_per_arch` or a `--shapes` GAP; an over-budget build writes nothing |
| `tools/factorise_config.py` | Compacts an enumerated config into the `variants` form, refusing output that does not re-expand to the input | `factorise_config.py --config C --out S --knobs K1,K2,... [--vocabulary 'field:from=to,...']` |
| `tools/catalog_diff.py` | Is a regenerated catalog the shipped one? Order-blind; UUID-blind with `--ignore-ids` (needed only for output generated with `--new-ids` or with nothing to reuse); `--expect-ids` requires the shipped ids to be reused, as after a splice or a `generate.py` run that reused the installed bundle's ids; `--subset` requires only that every shipped kernel is present. An entry is its name, whole `kernel_source` (every key, the spec as below) or, for a multi-launch entry, its `sources` map by launch name, `arch`, metadata, priority and version. Without `--strict-spec` (and with `--subset`) the spec comparison is keyed on the shipped fields: the header's `spec fields` line lists the regenerated-only fields it did not compare. A malformed entry or KMD exits 2, as does an `--expect-ids` name present in both catalogs used a different number of times | `catalog_diff.py --shipped K --regenerated K2 [--ignore-ids] [--expect-ids] [--strict-spec \| --subset] [--shipped-kmd M --regenerated-kmd M2]` |
| `tools/variant_reduce.py` | Which variants of a selection do autotune rankings justify? Reports the ε curve and per-variant reasons and proposes knob-level rules. Rule ids (`R` and six hex digits) are derived from the rule text, so an id is stable while the text is; a `keep X=v only for <cells>` rule's cells, and so its id, can change with `--budget`; a rule no longer proposed exits 2. Exit 1: over budget, or the applied rules together lose more of some graph's best time than the rules' ε (the report names those graphs); a slotted engine is checked per slot, see [Reducing a slotted engine](#reducing-a-slotted-engine); 2: unusable input; 3: a failed correctness verdict, timing phases missing for some (round, corpus), or the reduced arm's sweep is incomplete (no `summary.json` or no usable `expected_phases`, no expected timing phase for the arm, an expected phase with no record, a timing phase with no winners, for a slotted engine in any slot). `--out` is never written on 1 or 3; the report is, except for an incomplete sweep, which writes nothing. A sweep of fewer than 2 rounds warns that its noise floor is assumed (`reduction.single_round_epsilon`) | `variant_reduce.py --selection S --kdp INSTALLED_KDP [--kdp ...] --sweep-output DIR [--arm A] --out S2 --report R [--budget N] [--apply-rules ID,ID]` |
| `tools/ground_truth.py` | How does hipDNN compare with the kernel owner's numbers? | `ground_truth.py {ingest,graphs,layouts,compare}`; see RUNBOOK stages 2 and 6. `graphs` records each graph's semantic identity and its row's digest; `compare` exits 2 when a row or a swept graph no longer matches that record (rerun `graphs`), and otherwise 0 whatever it finds (the report is for review; an accepted exception is a normal outcome); `compare --strict` exits 1 unless every row is within `--margin`, not declined in any timing round, and has a passing correctness verdict (a timing-only sweep, or a row with no usable reference, refuses). `layouts --manifest M --shapes S --out DIR` needs no owner numbers: it crosses the shapes file's dtypes, head sizes, masks and shapes with the Q/K/V/O layouts (`bshd`, `bhsd`, `packed_qkv`, `packed_kv`, `batch_slice`), writes one graph per combination to `DIR` and the join map `DIR.layouts.yaml` (graph name, family, shape id, layout, strides, `same_as_bshd`) beside it; it exits 2 on a non-empty `DIR`, a malformed shapes file (unknown keys, sizes that are not positive integers, `nhead_q` not a multiple of `nhead_k`) and a template that tags one `layout_role` twice |
| `tools/catalog_sweep_report.py` | Does the shipped catalog hold, on strided graphs, a kernel as fast as the best of the whole enumeration? Per cell (dtype, head size, mask, layout) the geomean of best shipped time over best enumerated time, against a pre-registered band; a best shipped kernel that failed its numeric check fails its cell. A kernel is its catalog entry without the shape fields, so one binary shipped for several head-count cells counts once | `catalog_sweep_report.py report --sweep-output DIR --arm A --arm-kdp K... --shipped-kdp K... --map GRAPHS.layouts.yaml --out R [--manifest M] [--control-arm A2] [--check-arm A]... [--full-kdp K]... [--strict]`, and `screen` (same inputs plus `--out-names FILE`) to pick the candidates of a one-round screening sweep worth a stage-2 measurement; a screen never gives a verdict. `--manifest` completes spec fields an entry omits, and is needed when the shipped and enumerated catalogs spell the same binary differently (the tool refuses a shipped set that shares no binary with the arm). `report --strict` exits 1 unless every cell is PASS, every best shipped kernel has a passing numeric check from a `--check-arm` correctness phase (default: `--arm`), and every winner entry matched a `--arm-kdp` kernel; 2 is unusable input, naming the file or map entry. See [the sweep reference](tools/README-sweeps.md) for the sweep that produces the winners |
| `tools/ranker_check.py` | Does the shipped ranker pick the catalog's best kernel on strided graphs as well as on the BSHD twin? Compares two arms of one sweep, `--ranker-arm` (an arm with `benchmarking: false`, which serves the ranker's top-1) and `--best-arm` (forced benchmarking); a cell is MIS-RANKED when its regret exceeds the BSHD twin's, on the same shapes, by more than 3 points or any graph's regret is above 10% | `ranker_check.py --sweep-output DIR --ranker-arm A --best-arm B --map GRAPHS.layouts.yaml --out R [--strict]`. A layout whose graphs all repeat the BSHD twin is no cell and is listed under `repeats_twin`. `--strict` exits 1 when a cell is MIS-RANKED or INCOMPLETE (a graph or its twin unmeasured); 2 is unusable input |
| `tools/mine_shapes.py` | Build the attention shape corpus, refusing categoricals it does not recognise. | see `--help` |
| `tools/field_audit.py` | Which schema fields are never named as an accessor call in the native sources? A lexical inventory bounding the unchecked set | `field_audit.py SCHEMA.fbs SOURCE...`; prints `UNCHECKED: <field>` per unreferenced field and exits 1. Exits 2 on a schema that parses to zero fields, so an unparsed schema cannot read as a clean audit |
| `tools/splice_additions.py` | Is a scratch render an addition-only change of the live engine, and what does it add? Applies only the additions | `splice_additions.py --scratch S --live L [--report R] [--check]`; see [Extending a live engine](#extending-a-live-engine). Exit 1 on any conflict, with nothing written |
| `tools/inventory.py` | What does an installed (or authored) tree hold for one engine: kernels per KDP, source kinds, distinct metadata tuples, catalog digest, validator verdict? | `inventory.py ROOT --engine E [--group-by F1,F2] [--validator V] [--json J]`. Counts come from `kernelDescriptors`; a KDP without that key fails. A multi-launch kernel counts once per launch under each launch's kind, so per-kind counts can exceed the kernel count. The digest is RUNBOOK stage 8's recipe over the engine's bundle directory. Validator diagnostics are folded per message, so a warning repeated once per kernel is one line |

A green tool proves only the properties it checked: missing, unsupported or mismatched
required evidence fails full agreement, and structural-only results satisfy no
compiled-agreement or device gate.

`tools/sweep.py --config <absolute-YAML>` drives measurement with declarative input. Use
`configs/reduction.sweep.yaml.example` and the
[sweep reference](tools/README-sweeps.md) for exact input keys, hazard exclusions, engine
attribution, correctness gates and current-input-bound resume semantics.

### Retired tools

| Retired tool | What it checked | Now |
|---|---|---|
| `dispatch_parity` | a config generated from rocKE's per-shape dispatcher resolution for a hand-written profile | `registry_enumerator.py` plus `catalog_diff.py` (gates g1–g3). Per-shape dispatcher parity is no longer checked; the profile it read was already broken |
| `knob_sweep` | isolate and pairwise sweep configs, planned without measuring | `variant_reduce.py` over a measured sweep (`configs/reduction.sweep.yaml.example`). The planning convenience is gone |
| `reconcile_applicability` | candidate declines against a reference library | none: the runtime ledger and explicit scope decisions (RUNBOOK stage 7) |
| `variant_reachability` | that every shipped variant is selected by some corpus shape, offline | none offline: `variant_reduce.py` reports "never ranked" after a GPU sweep; `registry_enumerator.py --shapes` classifies shapes, not variants |

## Specialization agreement

The producing compiler -- not the generator or a later verifier's installed library -- is
authoritative for effective specialization. Generation carries declarations as data in each
UKD's ignored provenance extension:

```yaml
provenance:
  specialization_contract:
    schema_version: 1
    consumers:
      - engine_id: <UED UUID>
        kmd_id: <KMD UUID>
        metadata_fields: [dtype, use_v_swizzle]
        matcher_only_fields: [layout]
        bindings:
          dtype: {field: dtype}
          use_v_swizzle: {method: resolved_use_v_swizzle}
        vocabulary:
          dtype: {bf16: BF16}
```

That consumer is illustrative; real names and accessors come from the builder's
source-use-site audit. Per consumer:

- `metadata_fields` and `matcher_only_fields` exhaustively and disjointly partition the
  referenced KMD fields.
- `bindings` keys are exactly `metadata_fields`, each value exactly `{field: "<attr>"}` or
  `{method: "<accessor>"}`, read off the hydrated spec object passed to the builder.
- IDs reference existing descriptors; KMD types and defaults are not duplicated. A UKD
  shared by engines carries each consumer's entry; duplicate or conflicting entries fail.
- A direct field is legal only where the builder consumes it without further resolution.
  Where it consumes an effective accessor, read that zero-argument bound method **even if
  the raw field is non-null**: coupling can override explicit values. Missing or
  noncallable readouts, exceptions, unsupported values, unresolved `None` and
  non-repeatable resolution block full agreement.
- Metadata completion and comparison use the referenced KMD's defaults and types: BOOL
  stays boolean, a builder boolean may deliberately project to 0/1 for INT, FLOAT values
  are canonicalized numerically.

`None` is authored intent, **never a compiled-artifact wildcard**. Authored
`provenance.spec` stays distinct and preserved; only the producing compiler writes
`provenance.effective_spec`, and authored inputs supplying that reserved record are
rejected. Matcher-only classification requires a source-use-site audit and independent
review; a consumed field with no authoritative binding stays unsupported.

Packaging observes the actual builder object and compares **every consumer** independently
before publication, recording effective values and declaration digests, authored inputs,
producer identities and origins, descriptors, KMD content, completed metadata, architecture
and library/toc-key/symbol/payload hashes; authored passthrough never overwrites fresh
observations. That record, like all of a packed UKD's provenance, ships in the
descriptor's type-named sidecar (`foo.kdp.provenance.json.gz` beside `foo.kdp.json`,
format v1), bound to its UKD by `ukd_sha256`, not inline. Every checker reads a
descriptor as packed exactly when its directory holds the packer's empty
`hkp-packed.marker`, which ships with the runtime tree; a copied tree without it reads
as authored. The runtime package carries no sidecars; with tests enabled they install
under `test_arch_content/hip-kernel-provider/provenance/`, mirroring the descriptor
tree, and a checker pointed at an installed tree takes that folder through
`--provenance-root`, without which a marked descriptor fails on its missing sidecar.
Full checking verifies that record against the current descriptors and named payload
bytes without importing rocKE on the verifier,
structural-only checking cannot supply missing compiler agreement, and neither proves
machine-code equivalence, native semantics or numerical correctness -- see the
[packaging reference](../../../../dnn-providers/hip-kernel-provider/descriptor-packaging/README.md).
There is no packaging `--profile`, CMake `PROFILES` or external root manifest.

## Configs

| Config | Shape |
|---|---|
| `configs/scale_add.yaml` | Single-pack engine, like the shipped `conv_fwd`: one pack, one operation, its `graph_match` both admits the node type and validates shape |
| `configs/binary_ops.yaml` | Multi-pack engine, like the shipped `pointwise`: one pack per operation sharing one KMD/UED/UHD/UDD, each naming its own operation-scoped UMD via `discriminator` |
| `configs/gfx950_attention_dense.yaml` | The authored selection for the shipped `hipkernel:Gfx950AttentionDense` descriptors: 60 rocKE kernels (52 plus 8 additive-bias) in the `variants` form, a builder lowered by `hkp_pack` at build time |
| `configs/gfx950_attention_dense.engine.yaml` | That engine's manifest: the registry space the selection is drawn from, its `reduction:` classification, ground-truth graph template and `launch_surface:` audit |
| `configs/gfx950_conv_fwd_aot_seed.yaml` | Sharded multi-pack engine: one pack per dtype and no `discriminator`, so no operation-scoped UMD. It is also an engine that names another engine's native symbols (`native_symbols_from`): the test-only seed of `hipkernel:Gfx950ConvFwdAot`, written by `tools/make_conv_aot_config.py` |
| `configs/gfx950_attention_unified_2d.yaml` | The authored selection for the shipped `hipkernel:Gfx950AttentionUnified2D` descriptors: rocKE prefill kernels per head/dtype/mask cell, served through a host-derived identity paged-KV block table. Kernel and geometry counts: the bundle README, `rocKE/gfx950_attention_unified_2d/README.md` |
| `configs/gfx950_attention_unified_2d.engine.yaml` | That engine's manifest: the `unified_tuning` geometries, the batch capacity (`enumerate.fixed.batch` -> the spec's `num_seqs`, which bounds the sequences one launch resolves at `2^ceil(log2(num_seqs+1)) - 1`), `mask_type` as the KMD's mask field, and the `engine.slug` override |
| `configs/gfx950_attention_unified_3d.yaml` | The authored selection for the shipped `hipkernel:Gfx950AttentionUnified3D` descriptors: split-KV decode kernels, each one code object launched as a `segment` and a `reduce` launch (UKD 1.1 `sources`). Counts: the bundle README, `rocKE/gfx950_attention_unified_3d/README.md` |
| `configs/gfx950_attention_unified_3d.engine.yaml` | That engine's manifest: the registry space, the `num_segments` knob, the host-derived identity block table staged beside the segment scratch, and the `engine.slug` override |
| `configs/axes_example.yaml` | Pack-level `axes`: one `kernel_template` crossed with value lists, expanded at load time |
| `configs/variants_example.yaml` | Pack-level `variants`: a shape list crossed per-shape with a named knob set (below) |
| `configs/gfx1151_wmma_attention.yaml` | The shipped `hipkernel:Gfx1151WmmaAttention` catalog: packaged rocKE runtime-shape kernels under `rocKE/gfx1151_wmma_attention` |
| `configs/attention_general_bwd.yaml` | The slotted `hipkernel:AttentionGeneralBwd` catalog (SDPA backward, gfx942 and gfx950): a single-launch `prep` slot and a multi-launch `main` slot (`main`, `dq`, `convert_dk`, `convert_dv`), one pack per slot and arch plus `main_splitdq_gfx950`. Generated, not hand-written: `dnn-providers/hip-kernel-provider/descriptor-packaging/tools/general_bwd_catalog.py` writes it from rocKE's catalog and regenerates the descriptors |
| `configs/attention_general_bwd.profile.yaml` | Not a generator config: the `launch_surface:` audit of `hipkernel:AttentionGeneralBwd`, for `tools/launch_surface.py --check` |

## Generated variant sets: `variants`

An enumerated gfx942 attention_dense set runs to **89,265 lines for 2,710 kernels**;
`variants` states it in **about 1,150 lines**, generating byte-identical descriptors:

```yaml
packs:
  - name: attention_dense
    kernel_defaults:                        # constant across every kernel
      kind: rocke
      source: kernels/gfx942/attention_dense.py
      builder: build_attention_dense
    variants:
      - name: dense.{dtype}_sq{seqlen_q}_bm{block_m}_{tag}
        metadata: [dtype, seqlen_q, block_m, use_exp2_fast]
        vocabulary: {dtype: {bf16: BF16}}     # the spelling the MATCHER compares
        policy_knobs: [use_exp2_fast]         # the kernel's policy decides these
        spec_order: [dtype, seqlen_q, block_m]  # key order reaches the descriptor
        spec_defaults: {block_n: 64}          # constant across THIS group
        knob_sets:
          pair:
            - {block_m: 128, tag: 'e{md_use_exp2_fast}'}
            - {block_m: 256, use_exp2_fast: false, tag: ed}
        shapes:
          - {dtype: bf16, seqlen_q: 512, knobs: pair, resolved: {use_exp2_fast: 1}}
```

`configs/variants_example.yaml` is the runnable version, exercising every key.

**Why not `axes`.** `axes` crosses ONE `kernel_template`, and a dispatcher-derived set has
none: `registry_enumerator.py` asks the registry for specs per cell, so every entry
carries its own resolved values for the fields the dispatcher derives.

**It is not a grid.** Each shape names its own knob set; on the shipped sets most shapes
carry four arms and 63 carry six.

**Shared shape lists.** Where every shape of a group repeats the same values, the group's
`shape_axes` states them once: a mapping of spec field to a non-empty value list, crossed
with each shape first axis outermost (`shape_axes: {dtype: [fp16, bf16], head_size: [64,
128]}` with one shape `{knobs: rt}` expands to four shapes). An axis must name a spec field
of the group, and a shape may not restate an axis field.
`configs/gfx1151_wmma_attention.yaml` and `configs/gfx1151_wmma_attention_decode.yaml` keep
their dtype list there.

**The tri-state.** An omitted or null policy knob retains the builder's policy intent, not
an explicit false. `resolved` supplies an authored metadata projection, not compiler
evidence; final composition includes pack defaults before projection, and the producing
compiler compares metadata against the declared effective readout. A metadata override is
legal only under its reviewed binding or matcher-only classification.

**Names.** The name must encode everything that varies; the loader rejects an expansion
producing two kernels with the same name. A slot is a spec field, an `md_<field>` metadata
mirror, the arm's `{tag}`, or `{ordinal}`. A shape sets its serial with `ordinal:`;
each arm shifts it with `ordinal_offset:`.

**Arch restriction.** A group may carry its own `arch`, emitted as each expanded kernel's
UKD `arch` exactly like a hand-authored kernel's: it must be a subset of the pack's, and an
absent one inherits the pack's. Use it for kernels only some of the pack's architectures
can run, or that differ per architecture -- `configs/gfx1151_wmma_attention.yaml` gives its
gfx11 and gfx12 shards their own wide-Q prefill geometries, and
`configs/gfx1151_wmma_attention_decode.yaml` their own D256 decode geometries.

Expansion runs at load time (`codegen/config_loader.py`), so `generate.py`, the emitters and
the dedup pass see ordinary kernel dicts. `tools/registry_enumerator.py` emits the enumerated form;
`tools/factorise_config.py` converts an enumerated config, re-expanding its own
output and refusing to write anything that does not reproduce the input kernel-for-kernel.

## Config surface

```yaml
engine:
  name: hipkernel:MyEngine        # required, scoped namespace:local. The LOCAL half
                                  # must derive a valid C++ identifier and a valid
                                  # single path stem: PascalCase, snake_case and
                                  # kebab-case work; a '.' or a leading digit is
                                  # rejected here though the scoped-name regex takes it.
  sdk_version: "1.0.0"            # optional, three components, default "1.0.0"
  behavior_notes: [runtime_compilation]   # optional, closed vocabulary
  numerical_notes: [nondeterministic]     # optional, closed vocabulary of the ten lowercase
                                  # cuDNN numerical-note names (tensor_core,
                                  # down_convert_inputs, reduced_precision_reduction, fft,
                                  # nondeterministic, winograd, winograd_tile_4x4,
                                  # winograd_tile_6x6, winograd_tile_13x13,
                                  # strict_nan_prop); an unknown, repeated or wrong-case
                                  # name is a config error. Absent emits no key (the engine
                                  # states nothing); an explicit [] is emitted as
                                  # "numerical_notes": [] (a claim that no note applies);
                                  # an explicit null is a config error. Any list without
                                  # nondeterministic is also a determinism claim to
                                  # hipDNN's consumers, so list nondeterministic with any
                                  # other note unless a test proves bitwise reproducibility.
  slug: conv_fwd                  # optional; the descriptor directory, file stem and native
                                  # symbol namespace. Derived by default by splitting the
                                  # local name before every capital, which turns a name ending
                                  # in a digit-capital pair (Unified2D) into `unified2_d`.
                                  # Must be a single path stem (^[A-Za-z0-9_][A-Za-z0-9_-]*$).
  knobs: [block_size]             # optional; must all be int-typed kmd_fields
  heuristic: native | none        # optional, default "native"; "none" omits the UHD
  native_symbols_from: hipkernel.other_engine   # optional: another engine's dotted
                                  # native-symbol namespace, stated exactly as that
                                  # engine registers it (`<namespace>.<its slug>`, any
                                  # '-' folded to '_'; e.g.
                                  # hipkernel.gfx950_attention_unified_2d). The
                                  # descriptors name its registered native symbols
                                  # instead of minting this engine's own (e.g. a
                                  # test-only engine serving a subset of a shipped
                                  # catalog). Only an engine's own namespace is derived,
                                  # so a borrowed one never guesses at the other
                                  # engine's `slug`. Ignore the emitted native stub
                                  # then: nothing registers it.
  heuristics:                     # optional; per-arch model UHDs `uhd_gen promote` bound,
    sort_kernel_catalog:          # role -> arch -> [UHD id]. See "Shipping a trained
      gfx942: [<uhd-uuid>]        # model". Not allowed beside `slots`
                                  # (a slotted engine uses `slots[].heuristics`).
  trained_catalog_sha256:         # per arch bound under sort_kernel_catalog (all
    gfx942: <64 hex>              # of them), the catalog its models were trained on. See
                                  # "Trained rankers and catalog changes"; required
                                  # with trained_codegen for a rocke catalog.
  trained_codegen:                # per arch bound (all of them), the code the
    gfx942:                       # catalog's kernels compiled from when its models were
      llvm_flavor: llvm24         # trained, at that flavor (tools/codegen_fingerprint.py),
      sha256: <64 hex>            # the commit the models were trained at and how the value
      trained_at: <commit>        # relates to it: retrained | unchanged | re-recorded |
      basis: retrained            # revalidated. See "Trained rankers and catalog changes".

kmd_fields:                       # the KMD's fields[] -- one per axis this engine's
  - name: block_size              # kernels vary along
    type: int                     # bool | int | float | string | int_list
    default_value: 64             # omit entirely for a MANDATORY field
    builder_default: false        # optional, generator-only: true lets a kernel
                                  # state this field in neither metadata nor
                                  # kernel_source.spec because the builder's spec
                                  # dataclass defaults it to default_value too
                                  # (adding a field to a shipped engine without
                                  # changing its descriptors). Needs default_value.
  - name: dtype
    type: string

graph_match:                      # documentation of shape, not consumed by templates
  shape: shared_shape | disjoint_attributes
  discriminator: none | field_value | disjoint_topology

dialect: direct_load | packaged   # optional, default "direct_load"
kernel_source_kind: embedded_source   # direct-load example; packaged sources use
                                        # their build-time source kind: hip | rocke |
                                        # hsaco
authored_subpath: unit            # REQUIRED for direct_load, naming one of the four
                                    # authored sets: shared | unit | integration |
                                    # archive_fixture. Each is a separate pack target
                                    # reaching a different binary. A direct_load
                                    # bundle the plugin ships states
                                    # descriptors/<producer>/<bundle> instead (relative,
                                    # under descriptors/). Optional for
                                    # packaged, defaulting to <kernel_source_kind>/<slug>;
                                    # must be RELATIVE and stay under descriptors/.
workspace_policy: none | fixed | derived

packs:
  - name: add
    arch: [gfx942]                # optional; empty means arch-independent
    discriminator: add             # on every pack or none of a >1-pack engine; forbidden
                                    # for a single-pack engine
    dispatch: split_c              # optional: a dispatch handler of its own (own UDD),
                                    # for kernels of another launch set
    kernels:
      - name: my_engine.f32_block64
        kernel_source:
          kind: embedded_source
          source_file: MyEngine.cpp
          entry_point: MyEngine
        metadata: { block_size: 64, dtype: FLOAT }
        priority: 0
        arch: []                   # optional; must be a subset of the pack's arch
```

### Trained rankers and catalog changes: `engine.trained_catalog_sha256` and `engine.trained_codegen`

The descriptor loader ties a model only to its engine's UED/KMD/UMD ids, so a catalog edit
that keeps those ids (a kernel added, removed or renamed) would leave a model bound under
`engine.heuristics.sort_kernel_catalog` ranking a catalog it never saw, silently.
`engine.trained_catalog_sha256` records, per bound arch, the catalog the models were trained
on (`tools/catalog_fingerprint.py`, which hashes each kernel's `catalog_diff.entry_key`, the
identity the regeneration gate g3 compares, independent of ids and order). When set, its keys
must equal the arch keys under `heuristics.sort_kernel_catalog`, and like `heuristics` it goes
in both the manifest and the selection. Set it whenever you bind a trained ranker; the loader
refuses a binding over a rocke catalog without it.
`tests/test_trained_rankers.py` fails when the shipped KDP no longer matches. After a
catalog change, retrain on the new catalog and record the new fingerprint:

```bash
python3 tools/catalog_fingerprint.py <bundle>/artifacts/<pack>.kdp.json
```

The catalog fingerprint hashes descriptor fields only, so an edit to a builder, a helper it
calls or rocKE's lowering that changes the code a kernel emits under an unchanged spec does
not move it. For a rocke catalog, `engine.trained_codegen` records, per bound arch, the
fingerprint of the code the catalog's kernels compile from (`tools/codegen_fingerprint.py`:
each launch built from its `kernel_source` as the packer builds it, lowered at one LLVM flavor,
and hashed as the packer's `code_object_identity` of its IR, COMGR ISA name and COMGR options;
no COMGR or device needed). Each launch's value is the `identity` a pack at that flavor stamps
on it, and the same test fails when the shipped kernels compile from other code. A compiler
update within the flavor only rebuilds the code objects and moves neither fingerprint. The
loader refuses a binding over a rocke catalog without it; its keys must equal the bound arch
keys, and it goes in both the manifest and the selection. Record it with the flavor the
timings were taken at:

```bash
python3 tools/codegen_fingerprint.py <bundle>/artifacts/<pack>.kdp.json --arch gfx942 --llvm-flavor llvm24
```

Several KDPs (the packs of one catalog) give one fingerprint; `--per-kernel` prints each
launch's identity, to find which kernels moved.

The per-launch identity is the descriptor packer's digest (`hkp_pack.rocke_compile`), computed
from rocKE's Python lowering. It stands in for a compile key the rocKE compiler would own and
report before compiling. When rocKE provides one, the fingerprint is to be computed from it, from
the kernel metadata rocKE publishes rather than from the KDP. That changes every recorded
value once; re-record each (`basis: re-recorded`) with evidence that the code objects did not
change.

Each entry also states where the value comes from. `trained_at` is a commit (12 to 40 hex
digits) whose kernels compile from the code the models were timed on: the commit they were
trained at, or one whose code objects are the same. It must stay reachable, since the
re-record methods below rebuild at it: a commit on develop, or one a pull request's head ref
keeps (`refs/pull/<number>/head`, which GitHub does not delete with the branch); the model's
`TRAINING.md` names that ref. `basis` is one of:

- `retrained`: the models were trained at `trained_at`, and `sha256` was computed there;
- `unchanged`: the kernels' code has not changed since `trained_at`, so `sha256` is the
  value computed there;
- `re-recorded`: `sha256` moved since `trained_at` while the kernels' instructions did not, for
  example when the IR's local values or a kernel argument were renamed or the fingerprint's
  formula changed, and was re-recorded without a retrain;
- `revalidated`: the kernels' code changed since `trained_at`, and the models, not retrained,
  passed Stage V on the code `sha256` names;
- `stale`: the models are not known to rank the current code well. `sha256` keeps the value
  the entry held when it was marked and is not compared; `stale_since` (required with this
  basis only) is the develop commit it was marked on top of. A release ships no stale entry.

Re-record only when the code objects are unchanged apart from symbol and metadata names (a
renamed kernel argument changes the AMDGPU metadata note, and the offsets of the sections
after it, but no instruction). Show it on machine code: build the code objects at
`trained_at` and at the new commit under one compiler, and show their sha256 are equal, or
that they differ only in those names (equal instruction streams, and metadata equal once the
names are mapped). Equal IR after renumbering local names is not enough on its own: a change
the IR does not show, such as the datalayout, can still change the code. Record the
comparison, and the compiler it ran with, in the model's `TRAINING.md`.

When the code changed, revalidate instead: run the `hipdnn-uhd` skill's Stage V for the role
(`sort_kernel_catalog`: the shipped root against a copy whose UED drops that arch's binding,
paired interleaved rounds) on a build whose code objects are those of the new commit, on graphs
where the catalog offers the model more than one kernel (held out from its training data when
that is kept), and record `sha256` at that commit only if the model passes. The model's
`TRAINING.md` names what changed in the code, the commit and toolchain Stage V ran on, the
sample and how it was drawn (commit the sample's shapes and seed beside the model when they are
not a `hipdnn_corpus_gen` seed), and the verdict per metric. The measured ratios go in the pull
request that records the value, not in the tree. A model that fails needs a retrain or the
binding removed; so does any other move.

The model passes when, on at least 30 graphs where it has a choice, the mean of its per-graph
ratio (model median over native median) is at most 1.005 (the noise slack the `hipdnn-uhd`
skill's `decide.py` allows), and at most 5% of those graphs are more than 10% slower than the
native scorer's choice. Report the mean ratio, the count over 10% and the worst graph in the
pull request; reviewers judge whether the sample and the worst cases are enough. A model
within these numbers may still be marked stale (below) when a reviewer judges a worst case too
costly.

#### During development and at release

During development a moved codegen fingerprint does not hold up the pull request that moves
it. `tests/test_trained_rankers.py` fails and names the fix. Either re-record (above), or mark
the record stale:

```bash
python3 tools/ranker_records.py mark-stale
```

It recomputes every bound ranker's fingerprint from the KDPs this checkout has (pull them
with DVC first), sets `basis: stale` and `stale_since` (HEAD's merge-base with
`origin/develop`, or `--base`/`--since`) on each moved record in every file that holds it,
both configs and, for the backward main slot,
`descriptor-packaging/tools/general_bwd_trained_rankers.yaml`, and notes it in the model's
`TRAINING.md`. `--engine <name> --arch <arch> [--slot <slot>] --reason <text>` marks one
record without a moved fingerprint, such as a model whose revalidation a reviewer did not
accept. The gate then skips a stale record's code comparison. A catalog change is not marked
stale: it still needs a retrain, since the model would rank kernels it has no features for.

Before a release branch is cut, every stale model is retrained or revalidated, the trained
rankers (`sort_kernel_catalog`) first, then the engine predictors trained under them, then
Stage V on both. Retraining a trained ranker expires the engine predictors trained above it.
`python3 tools/ranker_records.py report --fail-on-stale` lists every record and exits 1 while
any is stale. A release build registers it as the CTest entry `hipdnn_ranker_release_check`
by configuring with `-DHIPDNN_ENABLE_TOOLING_TESTS=ON -DHIPDNN_ENABLE_RANKER_RELEASE_CHECK=ON`.
Other builds leave it unregistered, since CI runs every registered test and development
branches may carry stale records.

The same test checks that the shipped UED binds exactly the configured ids and, with the
heuristics pulled from DVC, that each is installed.

A slotted engine records the same facts per slot, as `slots[].heuristics`,
`slots[].trained_catalog_sha256` and `slots[].trained_codegen` (see "Slotted engines"). A slot
ranker is trained on every pack serving its slot on that arch, so its fingerprints hash all of
those KDPs together: name each of them, `python3 tools/catalog_fingerprint.py <kdp> [<kdp>...]`
and `python3 tools/codegen_fingerprint.py <kdp> [<kdp>...] --arch <arch> --llvm-flavor <flavor>`
(one KDP gives the same value as above). `TestShippedSlotRankers` in `tests/test_trained_rankers.py` is the slot
form of the gate: it recomputes the fingerprint from the shipped KDPs of every slot that binds
a ranker and compares it with the config.

### The engine manifest and `reduction:`

A rocKE registry-backed engine's `configs/<slug>.engine.yaml`, expanded by
`tools/registry_enumerator.py`, carries the generator config's engine header plus:

```yaml
pack: gfx950_attention_dense      # the one pack's name and slug
arch: gfx950                      # must equal enumerate.fixed.arch
provider_root: dnn-providers/hip-kernel-provider   # rocke/library is imported from here
source: kernels/gfx950/attention_dense.py   # the builder; no candidate exposes it
builder: build_attention_dense
kernel_name_template: attention_dense.{dtype}_d{head_size}_bm{block_m}_bn{block_n}.gfx950
# launches: {segment: {}, reduce: {role: reduce}}  # optional; copied into every kernel_source.
#   attention_dense has one launch; configs/gfx942_attention_unified_3d.engine.yaml sets this.

enumerate:
  candidates: dispatch.attention:attention_candidates  # module:function -> KernelCandidate tuple
  request: dispatch.attention.common:AttentionRequest  # module:Class, the OperatorRequest
  pin: {algorithm: attention_dense_grid, spec_id: gfx950_dense_grid}  # selects ONE candidate
  fixed: {arch: gfx950, batch: 1, seqlen_q: 512, seqlen_k: 512}  # request fields, every cell
  cells:                          # crossed, first group outermost, values in order
    - fields: [hdim_q, hdim_v, nhead_q, nhead_k]
      values: [[64, 64, 8, 1], [128, 128, 8, 8]]
    - fields: [dtype]             # a one-field group may list scalars
      values: [bf16, fp16]
    - fields: [mask_type]         # enum request fields take member names
      values: [TOP_LEFT_CAUSAL, NO_MASK]
  sweep_level: production         # the registry sweep level
  space: slice | full             # full: every sweep spec sharing the cell's feature fields (a feature entry may narrow it)
  free_fields: [block_m, block_n] # slice only: fields that may differ from select_spec
  feature_fields:                 # optional: boolean spec fields a cell turns on; declared here
                                  # only, and applied to every `also` section too
    use_additive_bias:            # must be a metadata field, in every section's spec_fields (if
                                  # set) and in reduction.fields.feature (with a reduction
                                  # block: an empty or absent list names no feature), and not
                                  # in free_fields
      name_token: _addb           # inserted after the template's last slot: ..._bn64_addb.gfx950
      free_fields: [block_m]      # optional: the fields the cell sweeps. slice: a subset of
                                  # free_fields. full: a subset of reduction.fields.performance,
                                  # and every other performance knob stays at the cell default
      select: {block_m: 128}      # optional: keep only the specs with these values. Keys come
                                  # from this entry's free_fields, else free_fields (slice) or
                                  # every performance knob (full). The cell's default is the
                                  # kept spec equal to the registry default elsewhere. Two
                                  # features' selects must agree
  spec_fields: [dtype, head_size, use_additive_bias]  # slice only: spec fields the KDP carries
  max_kernels: 60                 # slice only: more is an error. Every space refuses two
                                  # kernels with one name
  # The two keys below serve a rule-driven candidate (attention_dense is not one); see
  # configs/gfx942_attention_unified_3d.engine.yaml and the text below.
  # selector_fields: [batch, seqlen_k, kv_block_size]  # optional: cell fields that only steer select_spec
  # neutral_fields: [num_seqs]    # optional: spec fields proven not to change the kernel
  # spec_overrides: {kv_cache_policy: stream}  # optional: pin a spec field the candidate picks
  # cell_keyed_by: [num_queries_per_kv]  # optional: spec attributes of the pick that key a merged cell
  # hold_fields: [use_k_sliced_ring]  # optional, per section (inherited): performance fields kept at the default spec
  also:                           # optional: more sections in the same pack, each its own
    - pin: {...}                  #   pin/fixed/cells/free_fields/spec_fields/max_kernels;
      space: full                 #   candidates/request/sweep_level/space inherited unless set;
                                  #   selector_fields/cell_keyed_by/hold_fields inherited, a different
                                  #   selector_fields/cell_keyed_by list exits 2
      spec_overrides: {emit_lse: true}  # optional: spec fields this section's kernels take
      kernel_name_template: "..."       # optional: this section's own names (needed when
                                        #   an override would otherwise repeat a name)
launches:                         # optional: copied onto every kernel's kernel_source
  segment: {}                     #   a KernelModule builder's primary kernel
  reduce: {role: reduce}          #   and each companion, by role

reduction:                        # copied into the selection; read by tools/variant_reduce.py
  fields:
    feature: [dtype, head_size, use_additive_bias]   # spec/metadata fields that define a cell
    performance:                  # tuning knobs, in priority order
      - {name: block_m, divides: seqlen_q}   # applicable when seqlen_q % block_m == 0; the target must be a kmd_fields name
      - {name: exp_per_pv_step, unset_resolves_by: resolved_exp_per_pv_step}  # resolves a None knob
    ignored: []                   # held at the registry default, no warning
  aot_budget_per_arch: 1000       # optional, default 1000; generate.py and registry_enumerator.py warn above it, --strict fails
  single_round_epsilon: 0.05      # optional; variant_reduce's assumed noise floor for a one-round sweep
  drift_multiplier: 2             # optional; floor = multiplier x measured round-to-round drift
                                  # both: finite numbers >= 0

ground_truth:                     # optional; read by tools/ground_truth.py graphs
  graph_template: templates/attention_sdpa_fwd.graph.json   # manifest-relative; "stride_order" orders packed strides
  value_map:                      # request value -> template scalar, or patches
    dtype: {bf16: bfloat16, fp16: half}
    # A patch pointer's list segments are element names (preferred) or indices.
    mask_type: {NO_MASK: {/nodes/sdpa_node/attributes/causal_mask: false}}
```

Each cell's request is `Request(**fixed, **pin, **cell)`; a declined cell exits 2. Metadata
fields and name slots the spec lacks are read from the request. `--shapes` keys a shape by
its cell fields; one the shape omits takes the request class's default (a shape with no
`use_attn_bias` is a bias-off shape, not a GAP). A field sits in at most
one `reduction.fields` list; in `space: full`, a varying field in none is held at its
registry default with a WARN. `reduction:` never reaches a descriptor; a selection's arm
or flat kernel may carry `default: true`, the variant its cell always keeps. An optional
`launch_surface:` block feeds `tools/launch_surface.py`. An optional
`launches: {<name>: {<overrides>}}` mapping is copied verbatim into every generated
kernel's `kernel_source`, making each one a multi-launch descriptor; its rules are the
config's `launches` rules below, checked when the generated config loads.

Five optional `enumerate` keys serve a rule-driven candidate, one that returns one spec per
request and picks a knob from request fields (rocKE's strided split-KV decode picks
`num_segments` from `batch` and `seqlen_k`, and its spec `block_size` from the request
field `kv_block_size`, the KV keys per inner-loop step). Without them each request combo
is a cell, so many cells name the same kernel and `--out` fails on duplicate names.

- `selector_fields` lists cell fields that only steer the candidate's choice. Combos
  equal in every other cell field merge into one cell, without the selector fields, at
  the position of its first combo. Its specs are the union of each combo's `select_spec`
  then `sweep_space` specs, combo by combo in catalog order, first occurrence kept; its
  default spec is the first combo's `select_spec`. The `space` rules then apply as usual,
  so a knob the combos vary (`num_segments`) must be a `performance` knob to reach the
  name. Every combo's own `select_spec` must survive into its cell, or the run exits 2
  naming the combo. A selector field must be a cell field and must not be a `feature` or
  `performance` field. `--shapes` keys a shape's cell without the selector fields too: a
  graph need not set them (a dense hipDNN graph has no `kv_block_size`) nor take a listed
  value.
- `neutral_fields` lists spec fields that do not change the compiled kernel. Before
  merging, each spec's neutral fields take the cell's default spec's value, so specs
  differing only there are one kernel. The manifest author owns that claim: a field is
  neutral only if a test proves it IR-neutral. `num_seqs` on the gfx942 split-KV decode
  grid is proven by rocKE's `test_num_seqs_is_ir_neutral_on_the_decode_grid`
  (`dnn-providers/hip-kernel-provider/rocke/library/tests/test_attention_tiled_3d_module_gfx942.py`).
  A neutral field must be a spec field and must not be a `feature` or `performance` field.
- `spec_overrides` maps spec fields to one value every spec takes, applied first, before
  `neutral_fields` and the merge. It is a deliberate departure from the candidate's own
  pick, for a field that changes the kernel but whose other values the catalog chooses not
  to ship: the gfx942 split-KV decode pins `kv_cache_policy: stream` (why: the header of
  `configs/gfx942_attention_unified_3d.engine.yaml`). The spec's own validation decides whether
  the value builds; a value it refuses exits 2 naming the request. An overridden field must
  be a spec field, and must not be a neutral field. It may be a `performance` field: each
  section then pins one value of it (`hold_fields` below keeps the sections that do not
  override it from sweeping it). It must not be a `feature` field, unless another section
  pins it differently (another value, or none): then the field takes more than one value
  across the catalog, so it is a feature axis. The gfx950 unified engines' `also` sections
  override `emit_lse` for their LSE-on twins this way, beside a primary section that leaves
  it off. `spec_overrides` is not inherited by `also` sections: each sets its own. The g3
  regeneration gate compares the shipped catalog against the overridden picks.
- `cell_keyed_by` lists attributes of each combo's `select_spec` (a property is fine)
  that also key the merged cell, so combos merge only when they agree on them. It serves
  a kernel that reads some shape values at run time but bakes a value derived from
  them: the gfx942 split-KV decode reads the head counts as kernel arguments and bakes
  only the GQA ratio, so `nhead_q`/`nhead_k` are selector fields, `num_query_heads`/
  `num_kv_heads` neutral (rocKE's `test_head_counts_are_ir_neutral_at_a_fixed_gqa_ratio`),
  and `cell_keyed_by: [num_queries_per_kv]` keeps one cell per ratio. The merged cell
  carries the attribute, so the name template and metadata can use it, and `--shapes`
  keys a shape by its own pick's value. A keyed attribute must not be a cell field, and
  every spec a cell holds must keep the cell's values, or the run exits 2: a neutral
  field or sweep spec that moves one would silently file a kernel in the wrong cell.
- `hold_fields` lists `performance` fields a section keeps at its default spec's value
  instead of varying and projecting them, so a section that leaves a stack of codegen
  flags alone does not also sweep it. It applies to `space: full` sections only: a `slice`
  section projects no performance field, so one that sets it (or inherits it, where an `also`
  section's `hold_fields: []` opts out) exits 2. It is inherited by `also` sections unless they
  set their own, must name spec fields (checked when the section is read, in every section),
  and applies after `spec_overrides` (a section may
  override and hold the same field: the override moves the default, the hold keeps every spec
  there). The gfx942 unified 2D engine uses the pair for rocKE's production stacks: three
  `also` sections override the stack on the geometry rocKE selects (D64 for both dtypes,
  fp16 D128, bf16 D128), while every geometry section holds the five stack fields
  (`configs/gfx942_attention_unified_2d.engine.yaml`).

Without any of the five keys (or with all empty) the output is byte-identical to a manifest
that never had them. `--plan-space` counts merged cells and prints the combo count beside
them; duplicate kernel names after merging still exit 2.

A `space: full` section (the primary or an `also`) projects its own varying performance
knobs; the catalog's projected knobs are the union over sections, and `--plan-space`
counts every section.

A `feature_fields` entry's `free_fields` and `select` narrow a full space per cell, before
the knobs are projected: a cell turning the feature on varies only the performance knobs
`free_fields` names (every other one stays at the cell's registry default, without a
WARN), keeps only the specs with the values `select` names, and counts against
`aot_budget_per_arch` as narrowed. A cell turning on two features varies the intersection of
their `free_fields`. A knob no cell still varies after narrowing is not projected.
`feature_fields` is declared on `enumerate` only and applies to every `also` section too:
each section narrows its own cells in its own space (a `space: slice` section against its
`free_fields`, a `space: full` one against the performance knobs). The manifest check reads
`free_fields` and `select` against the space of `enumerate` itself. A narrowing that leaves a
cell with no spec exits 2, in the build and in `--plan-space`.

A registry candidate that pairs its kernel with a reduce kernel (a `reduce_spec` beside
the `kernel_spec`, as the attention split-KV tuning specs do) needs `launches`, built from
one module builder, or the enumerator exits 2: the catalog would ship the kernel without
the reduce the dispatcher launches after it.

A packaged `rocke` `kernel_source` (or the pack's `kernel_defaults`, which every kernel
inherits) may set `target: native | generic`, the processor `hkp_pack` compiles each shard
for: `native` (the default when absent) is the shard arch, `generic` its LLVM generic
processor (`gfx11-generic`, `gfx12-generic`), so one kernel set serves the whole family.
Any other value is a `ConfigError`; the key is rejected for every other kind. See the
[packaging reference](../../../../dnn-providers/hip-kernel-provider/descriptor-packaging/README.md).

A packaged `rocke`, `hip` or `hsaco` `kernel_source` (or `kernel_defaults`) may also set
`launches: {<name>: {<overrides>}}` to declare the launches of a multi-stage kernel
([RFC 0017 §15.1](../../docs/rfcs/0017_UniversalKernelDescriptor.md)). Each value is merged
onto the base `kernel_source`: `{role: merge}` selects a companion kernel of the same
builder's `KernelModule`, and a different `builder` and `spec` name another builder
entirely. A launch has its base source's kind and an override never states `kind`, so one
descriptor's launches never mix kinds. The override keys are per kind: `rocke` takes
`source`, `builder`, `target`, `spec` and `role`; `hip` takes `source`, `entry` and `build`
(an override `build` replaces the base `build`); `hsaco` takes `file` and `symbol`. Two
`hip` launches sharing `source` and `build` compile once, and two `hsaco` launches sharing
`file` share one code object. `role` on a `hip` or `hsaco` launch is a `ConfigError`, and a
`hsaco` launch still needs the kernel or pack `arch`. The generator then emits the
authored descriptor with a `sources` map keyed by launch name, in place of
`kernel_source`, and the descriptor declares UKD 1.1. Launch names are lowercase
identifiers (`[a-z][a-z0-9_]*`), and at least two are required. Anything else is a
`ConfigError`, and so is the key on an `embedded_source`. Two launch names may name one
kernel (a stage that runs one kernel twice with different arguments), so equal launches
are valid config. A kernel's launches are part of its candidate identity, so two entries
that differ only in their launches are not de-duplicated. A config with no `launches` key
generates exactly what it did before.

A launch's `spec` override **replaces** the spec for that launch and is never varied by
`variants`, `axes` or `shape_axes`: it is the same static spec in every expanded kernel. It
may not state a metadata field at a value that differs from the variant being generated,
which is a `ConfigError` naming the variant and the field, so a launch whose spec depends
on an expanded axis cannot be spelled this way. A launch with no `spec` override takes the
variant's own expanded spec. The packer checks each declared consumer field against the
launches that report it (see the packaging reference).

The descriptor only lists the launches: the pack's native dispatch handler declares the
names it launches and owns their order, and the provider drops a kernel whose launch names
differ from the handler's when it builds its catalog. The packs of an unslotted engine
share its handler, so every kernel launched through one handler must name the same set of
launches: a config mixing single- and multi-launch kernels, or two different sets, on one
handler is a `ConfigError`. A pack whose kernels launch another set names a handler of its
own with `dispatch: <name>` (a lowercase identifier): the generator emits one more UDD,
`<slug>_<name>.udd.json`, with the native symbol `<namespace>.<name>_dispatch`, and the
pack's KDP references it. `hipkernel:Gfx950ConvFwdAot` does so for its split-C kernels
(`dispatch: split_c`), which launch a conv pass and a fold. In a slotted engine the rule
holds per slot instead, because each slot has its own handler (see "Slotted engines"), and
there is no per-pack `dispatch` override. An operation whose variants need different launch
counts, such as a single-launch prefill and a two-launch decode of SDPA forward, is
therefore split into separate slots (or separate engines, for an unslotted one), one per
launch set. The generated native stub declares `launchNames()` from the config's launches
and notes in `prepare()` that each launch is built with `launchKernelDefinition`; the
generated census test checks each kernel's `sources` entries against the emitted source
kind. See the
[packaging reference](../../../../dnn-providers/hip-kernel-provider/descriptor-packaging/README.md#multi-launch-kernels-sources).

## Slotted engines: `slots`

A config with a `slots` list describes a slotted engine (RFC 0021): `engine.shared_workspace`
names the shared-workspace token, each slot declares `name`, `kmd_fields`, `knobs`, `ranker`,
`specialization` and, for a slot with `ranker: true`, optionally `heuristics`,
`trained_catalog_sha256` and `trained_codegen` (both required when it binds a ranker over
rocke packs), and every pack names its `slot`. The loader refuses `kmd_fields`,
`specialization`, `engine.knobs` and a non-`none` `engine.heuristic` beside `slots`, so a
slotted config declares them per slot. `tests/fixtures/slotted_three_slot.yaml` is the
reference. A slotted config generates descriptors only: no native stub, census, matcher test or fragments,
and no provider splice (`generate.py` prints `Descriptors only: no provider splice for slotted
engines`), and `--check-placeholders` is refused for it (exit 2). The slotted engine's runtime
behavior, benchmarking and tooling are in the
[RUNBOOK](../ai/skills/hipdnn-ingestor-engine/RUNBOOK.md#slotted-engines-rfc-0021).

A slot with `ranker: true` binds the native default in its `sort_kernel_catalog`. To record the
trained rankers `uhd_gen promote --slot` installed for it, add the per-arch UHD ids and the
fingerprint of the catalog they were trained on, so a regeneration keeps the binding and the
catalog gate covers it:

```yaml
slots:
- name: main
  ranker: true
  heuristics:
    sort_kernel_catalog:          # role -> arch -> [UHD id]; the only role a slot takes
      gfx942: [<uhd-uuid>]        # concrete arch keys only: `default` is the native UHD
  trained_catalog_sha256:         # per bound arch, the fingerprint of every KDP of the slot
    gfx942: <64 hex>              # on that arch (`tools/catalog_fingerprint.py <kdp>...`)
  trained_codegen:                # per bound arch, as engine.trained_codegen, over every
    gfx942:                       # KDP of the slot on that arch
      llvm_flavor: llvm24
      sha256: <64 hex>
      trained_at: <commit>
      basis: retrained
```

These keys need `ranker: true`; the fingerprint keys must equal the arches bound under
`heuristics`. The UED's slot entry is written `{"default": <native id>, "<arch>": [ids]}`, the
form `promote` produces, and the fingerprint stays in the config only.

Each slot emits its own KMD, its own UDD (`<slug>_<slot>.udd.json`, dispatch symbol
`<namespace>.<slot>_dispatch`) and, when it ranks, its own UHD; a slot's KDPs name the slot's
UDD. Packs with different launch sets need different dispatch descriptors (RFC 0021 §4), so
a single-launch `prep` slot can sit beside a multi-launch `dkdv` slot. In the packaged
dialect a slotted `rocke`, `hip` or `hsaco` pack accepts `launches` exactly as an unslotted
one does and emits the authored UKD with a `sources` map (UKD 1.1); the launch-set check
runs per slot, and a slot mixing single- and multi-launch kernels is a `ConfigError`. For
`hsaco`, `sources` is the default route to launches that live in one code object. The
alternative is one single-launch UKD whose slot native handler launches the other kernels by
symbol names its KMD records; it needs no launch set and no per-launch signature (RFC 0021
§3). Regenerating into an existing tree keeps ids as for an unslotted
engine ([Descriptor ids](#descriptor-ids)): each slot's KMD, UDD and UHD are matched by slot
name, its kernels within the slot, and only a new slot or a retuned kernel gets a new id. The
scratch bundle (`also_from`) supplies the same ids for a slot added since installation. A slotted
engine is one bundle, so `--engine-ids-from` (sibling mode) is refused for it. Unslotted output
is byte-identical to a generator without slots (`tests/test_slots.py` pins it against a golden).

### Reducing a slotted engine

`variant_reduce.py` reduces a slotted selection per slot. A slot's rankings are the `v:3` slot
records of the sweep's winner shards, keyed by graph, device and slot; its floor, coverage,
noise floor and ε use that slot's kernels and the `reduction.fields` its own `kmd_fields`
declare. Its `v:3` program lines are validated against the selection's slots (exit 2 in
an unslotted sweep, or for a pick naming an unknown slot) and never ranked. A slot's cells lead with the pack, so
a slot's packs (its discriminators) are floored apart. Pass `--kdp` once per pack; each KDP
pairs with the pack whose kernel names it holds.

- **Budget.** `reduction.aot_budget_per_arch` and `--budget` bound each pack per arch, the
  count `generate.py` warns on, not a slot or the engine.
- **Loss.** `--apply-rules` ids are per slot (a slot's id hashes the slot with the rule text); a
  slot with no chosen rule keeps all its kernels. The applied rules' loss is checked per
  slot: it bounds each slot with the other slots at their reference picks, not the whole
  program, so the final full-corpus sweep stays the program-level check.
- **Sweep.** A slotted selection needs slot records (`v:3`) and an unslotted one whole-graph
  records (`v:2`); the other kind is exit 2. A timing phase with no records for a slot is exit 3.
- **Output.** One selection with every pack kept, each filtered to its slot's kept kernels;
  `slot`, `arch`, `discriminator`, `default` markers and `reduction:` are preserved, so
  `generate.py` consumes it unchanged.

The line versions `variant_reduce.py` accepts are pinned to the SDK writer by
`tests/fixtures/winner_lines_golden.jsonl`, which `tests/test_winner_line_golden.py` and the SDK
test `TestWinnerLineGolden` both read.

CI covers slots through the validator roots (`hipdnn_validate_descriptors_slotted_*`) and this
suite; the `uhd_gen` slot tests run locally only (see the uhd_gen README).

## The five pre-mint config-loader checks

Run, in this order, **before any UUID is minted**:

1. `engine.name` matches the scoped `namespace:local` regex.
2. Every `engine.knobs` entry names a declared **and int-typed** `kmd_fields` entry: the
   real loader takes a non-int knob and silently yields no usable knob, visible only at
   plan-build time against a real device.
3. Every kernel's `metadata` type-checks against the KMD, with no mandatory field (one with
   no `default_value`) omitted; the real loader drops the whole pack instead.
4. Every kernel's `arch` is a subset of its pack's `arch`.
5. Every `arch` entry is a plausible `gfx`-prefixed base id (lowercase, no feature suffix):
   an error if malformed, a **warning** if well-formed but unrecognized (e.g. `gfx94` for
   `gfx942`), since either looks like an ordinary INFO decline at match time and this tool
   keeps no exhaustive arch list.

### Generic targets

Configs accept generic `arch` targets under the
[packaging rules](../../../../dnn-providers/hip-kernel-provider/descriptor-packaging/README.md#generic-gpu-targets).
`build_kdp` refuses a tuple shared by two kernels only at the same arch tier
([RFC 0017](../../docs/rfcs/0017_UniversalKernelDescriptor.md#81-applicability-once-per-engine)). The generated census gives every member of
a generic row the generic's descriptors.

## Source adapters (`codegen/sources/`)

One protocol (`SourceAdapter.infer(*sources) -> SourceAdapterResult`), three
implementations:

- `InteractiveAdapter` -- no inference; a human or the driving skill fills every field.
- `HiprtcAdapter` -- scans `.cpp`/`.hip` files for `extern "C" __global__` entry points and
  candidate KMD fields (externally-supplied `HIP_PLUGIN_*` defines, template parameters).
- `RockeAdapter` -- introspects a rocKE builder (`source`/`builder` pair) and reports its
  spec dataclass fields as candidate KMD fields. rocKE is imported lazily; an
  unreadable builder raises `RockeIntrospectionError`.

`rocke` authoring uses the packaged path, its effective policy observations belonging to the
producing compiler. `hsaco` authoring also uses the packaged path: `kernel_source` is
`{kind: hsaco, file, symbol}`, `file` naming a prebuilt code object relative to the
descriptor that names it and `symbol` its kernel. `file` must stay inside the source root,
with no root-relative fallback. `hkp_pack` packs that object as-is, without compiling, so
like `hip` the specialization declares `metadata_fields: []`. The packer does not check the
object's format or target processor; `arch` follows
[hsaco kernels and `arch`](../../../../dnn-providers/hip-kernel-provider/descriptor-packaging/README.md#hsaco-kernels-and-arch).
`hsaco_file` is rejected explicitly, naming `supportsSourceKind()` as the missing
prerequisite on `IKernelDispatchHandler`.

## Tests

CTest registers this suite as `hipdnn_ingestor_generator_pytest` when hipDNN is configured
with `HIPDNN_ENABLE_TOOLING_TESTS=ON` (which also needs `HIPDNN_ENABLE_KERNEL_INGESTOR=ON`),
and superbuild CI turns that option on. That run sets `HIPDNN_VALIDATE_DESCRIPTORS` and
deselects `tests/test_coverage_gate.py::TestAgainstTheRealBuild`. Run by hand, cases
needing `HIPDNN_VALIDATE_DESCRIPTORS` (`-m round_trip`) skip when it is unset; the
real-archive class above skips only when `HIPKERNELPROVIDER_ROCM_KPACK_DIR` is unset and
`rocm_kpack` is not importable.

```bash
.venv/bin/python -m pytest
```

That form collects no coverage, so the `fail_under = 80` floor `pyproject.toml` configures
is never applied. To enforce it:

```bash
.venv/bin/python -m pip install pytest-cov   # not in requirements.txt
.venv/bin/python -m pytest --cov --cov-report=term-missing
```

The floor covers `codegen/` alone. `tools/` and `generate.py` sit outside the configured
`source`: the tools are gated by the suites that drive each script as a subprocess
(`tests/test_sweep_tools.py`, `tests/test_launch_surface.py`, `tests/test_coverage_gate.py`,
`tests/test_verify_variant_sets.py`, `tests/test_device_probe.py`,
`tests/test_registry_enumerator.py`, `tests/test_splice_additions.py`,
`tests/test_inventory.py`), and the spawned CLI is traced only under
`COVERAGE_PROCESS_START` plus a `coverage.process_startup()` `.pth`.

The suite exercises descriptor identities, declaration carriage, semantic deduplication,
emitted inventory and CLI outcomes. Native registration, loading and runtime correctness
require the compiled provider and create/extend execution gates.

### Native-stub compilation (`tests/test_native_stub.py`)

```bash
.venv/bin/python -m pytest tests/test_native_stub.py
```

`TestRealCompile` host-compiles emitted single-pack, multi-pack, packaged-dialect and
matcher-test stubs with `g++`/`clang++`, plus an intentionally broken source control.
`-fsyntax-only` proves parsing and type-checking only. The fixture uses the
plugin/data/flatbuffers SDK and provider sources beside this checkout plus
`flatbuffers/array.h` under `/opt/rocm/include`, and generates stand-ins for the
CMake-configured `version.h`/`CacheRootDefaults.h` headers. Missing prerequisites skip
explicitly, so a checkout with no compiler or ROCm headers still runs green. Setting
`HIPDNN_INGESTOR_STUB_INCLUDE_FILE` to a file of include directories (one per line,
containing `flatbuffers/array.h` and `hip/hip_runtime.h`) replaces the
`/opt/rocm/include` probe, and a bad value then fails rather than skips.

Under `HIPDNN_ENABLE_TOOLING_TESTS` the hipDNN build runs this suite with the
`tools/pytest_plugins/hipdnn_strict_skips.py` plugin (`-p hipdnn_strict_skips`), which turns
every skip into a failure, so a missing compiler, validator binary, `hkp_pack` or
`rocm_kpack` fails CI instead of passing by not running. A skip that is correct by design
(an author-supplied input such as `HIPDNN_INGESTOR_SHAPES` or an authoring profile, or the
POSIX-only sweep tests on Windows) carries `@pytest.mark.allow_skip(reason="...")` beside the
skip. Run by hand, the plugin is not loaded: `python -m pytest -p hipdnn_strict_skips` (with
`tools/pytest_plugins` on `PYTHONPATH`) reproduces the CI behavior.

### Fragment contracts (`tests/test_fragment_contracts.py`)

```bash
.venv/bin/python -m pytest tests/test_fragment_contracts.py
```

Contracts between the emitted fragments, checked against each other:

- `IngestorPacks.hpp` and the `IngestorPacks.cpp` `s_packs` row name the same register
  function.
- A packaged engine carries a reset pointer whose symbol is defined somewhere; a
  direct-load engine defines none and leaves it null.
- `cmake_test_sources.txt` names files this run wrote.
- The census case pin is exactly the case set the emitted suite renders, follows the suite's
  conditional arms, and survives the wire to the binary.
- The emitted `ARCHES` restriction is exactly the concrete architectures of the emitted
  inventory: never the `*` wildcard, and never the keyword with nothing after it. A
  direct-load bundle's documented call carries no `ARCHES` at all.
- The placeholder scan sees every emitted file across the two provider trees, reports an
  unlocatable one as missing, and treats two files at one spliced path as ambiguous.

Agreement with the provider's own headers is deliberately not checked here: the compiler
catches that at the splice.
