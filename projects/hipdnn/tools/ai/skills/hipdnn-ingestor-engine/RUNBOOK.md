# Runbook: create or extend an ingestor engine

The **only ordered create/extend workflow**. [SKILL.md](SKILL.md) holds entry and
completion requirements; the linked domain pages hold the contracts. Every gate needs
current evidence — an old install or a copied command is not an observation.

## Paths and interpreters

Resolve absolute paths before running anything. These are explicit arguments, not
implicit tool inputs:

```bash
REPO=/absolute/path/to/rocm-libraries
PROVIDER="$REPO/dnn-providers/hip-kernel-provider"
GEN="$REPO/projects/hipdnn/tools/IngestorGenerator"
PY="$GEN/.venv/bin/python"
BUILD=/absolute/path/to/build
INSTALL=/absolute/path/to/future-install
SWEEP_ROOT=/existing/device-visible/writable/experiment-root
GENERATED=/absolute/path/to/empty-generation-destination  # a new one per pass needs --ids-from <previous>/<descriptor dir>; the same one needs --force
CONFIG=/absolute/path/to/generator-config.yaml  # a registry-backed engine's authored selection, configs/<slug>.yaml
MANIFEST=/absolute/path/to/<slug>.engine.yaml   # rocKE registry-backed engines
SHAPES=/absolute/path/to/request-shapes.json
CORPUS_DIR=/absolute/path/to/graph-corpora
SCRATCH=/absolute/path/to/scratch-dir          # disposable tool output
EVIDENCE=/absolute/path/to/per-run-evidence-dir
ARCH=gfx950
ENGINE=<your-bundle-engine-id>
```

Replace `<your-bundle-engine-id>` with your bundle's engine ID; it is consumed verbatim
as `--expect-engine` below. The worked example's is `hipkernel:Gfx950AttentionDense`.

Follow the **Setup** section of `$GEN/README.md`; its venv holds only PyYAML, Jinja2 and
pytest. Authoring and mining tools also import the rocKE library
(`kernels`, `builders`, `dispatch`, which need `numpy`), so editable-install both rocKE
roots into the same venv, `platform` first, as `$PROVIDER/rocke/BUILDING.md` *Manual
setup* describes. Do not build a second venv for them:

```bash
"$PY" -m pip install --config-settings editable_mode=compat -e "$PROVIDER/rocke/platform"
"$PY" -m pip install --config-settings editable_mode=compat --no-deps \
  -e "$PROVIDER/rocke/library"
"$PY" -c "import yaml, jinja2, numpy, rocke, kernels, builders, dispatch"
```

Without it the builder check fails with `RockeIntrospectionError: module not importable
... No module named 'kernels'`. After a rocKE-enabled build, `$BUILD/rocke-pyenv/bin/python`
already imports rocKE and numpy but has no Jinja2, so it cannot run `generate.py`.
Production packaging uses its own selected compiler/wheel interpreter. Full artifact
checking also needs `rocm_kpack` and its dependencies (`zstandard`, `msgpack`) importable
from `$PY`; `--kpack-python-dir` supplies an import root, not missing dependencies.

Verify every path on the actual execution host. Host-local backing paths and symlink
targets are not automatically visible on a different host, even when the link itself
is on shared storage. On a cluster with shared login and compute nodes, do not run GPU
work on a shared login node: use shared source, or stage the exact checkout and
artifacts to the execution host through your scheduler or remote-execution tooling.
Record commands and source/artifact, machine and device identities, plus allocation
identity when applicable. Follow a configured local evidence policy when one exists;
otherwise retain logs, manifests, reports and outcomes in `$EVIDENCE`, a user-selected
per-run evidence directory outside product source. `$SCRATCH` holds regenerable tool
output; create both before the first command that writes there:

```bash
mkdir -p "$SCRATCH" "$EVIDENCE"
```

The agent host (where the agent reads these pages) and the execution host (where it
builds and runs) may differ, for example an agent on a laptop driving a GPU node over
ssh. `install-skills.py` copies into the home directory of the host it runs on, so run
it where the agent reads skills, from any checkout of `projects/hipdnn/tools/ai`, or pass
`--target` with that agent's skills directory. A skills-only checkout is enough there:

```bash
git clone --depth 1 --filter=blob:none --sparse --branch develop \
  https://github.com/ROCm/rocm-libraries.git rocm-libraries-skills
git -C rocm-libraries-skills sparse-checkout set projects/hipdnn/tools/ai
```

Every command on these pages still runs on the execution host against `$REPO`, the
checkout being built; the agent-host copy is for reading only and must match `$REPO`'s
revision.

## 1. Entry and early feasibility

Record the entry contract; for extend, inventory the installed baseline per
[extend.md](extend.md) with `"$PY" "$GEN/tools/inventory.py"` (the command is there).
Select `direct_load` or `packaged` before staging files.
Establish representability and a capable independent numerical reference using
[graph-contract.md](graph-contract.md); a reference's skip is not verification, and
unavailable semantics require an explicit scope/reference decision.

On the actual execution host:

```bash
"$PY" "$GEN/tools/device_probe.py" \
  --mode early --arch "$ARCH" --sweep-root "$SWEEP_ROOT"
```

Early mode requires the requested device and an existing writable root. It ignores
inherited `INSTALL` and rejects `--install`, so `$INSTALL` may name a future directory.
Exits: 0 feasible, 1 device/path/write failure, 2 invalid invocation, 3 neither
`rocminfo` nor `hipInfo` could run. Exit 3 means the device was never observed, not that
it is absent: obtain an inspection utility on this host. For rocKE, confirm the actual
builder/spec and its `(spec, *, arch)` interface; an unknown architecture inventory
needs source investigation. A packaged engine whose kernel is a prebuilt per-arch code
object plus its symbol is authored as `hsaco`, not mined for a rocKE builder; see the
authored-source table in [SKILL.md](SKILL.md).

**rocKE: find the registry candidate.** In the family's dispatch module (attention:
`$PROVIDER/rocke/library/dispatch/attention/`), find the candidate that builds the user's
spec. Its `KernelCandidate` tuple function, the family's `OperatorRequest` class and the
attributes selecting exactly that candidate become the manifest's `enumerate.candidates`,
`enumerate.request` and `enumerate.pin`. Author `source`/`builder` by hand: no candidate
exposes them.

**Gate:** feasible target/workspace, representable scope and capable reference. A
missing dependency blocks its gate; host-only research may continue while a device
allocation is pending but cannot discharge device proof.

## 2. Contracts, corpus and the variant space

Record [graph-contract.md](graph-contract.md)'s topology/UID edges and field
dispositions, then [rocke-mining.md](rocke-mining.md)'s applicability, specialization,
layout, geometry/workspace and ABI evidence. Direct-load engines take these facts from
HIP source without inventing an engine manifest. Reuse unchanged extension contracts; reopen any
topology or feature the addition changes.

This stage mines a rocKE registry family; gfx950 dense attention
(`configs/gfx950_attention_dense.engine.yaml`) is the worked example. A hand-authored
source (`hip`, `hsaco`, a hand-written rocKE selection) writes its selection, `reduction:`
block and each cell's `default: true` arm directly and continues at stage 3.

### Corpus

External graph corpora come from `ROCm/dnn-benchmarking`: its `Workloads/` tree holds
only DVC pointers (`*.tar.gz.dvc`) to an anonymous-read S3 remote. Fetch and unpack the
corpora you need on the execution host; [workloads.md](workloads.md) *Fetching the
external corpora* has the commands and the read-only `/var/tmp` fix.

Inventory owner-published results, owner benchmark shapes and external graphs per
[workloads.md](workloads.md). `$SHAPES` is a JSON list of semantic requests; the
benchmark consumes actual graph JSON under `$CORPUS_DIR/<corpus>`. `mine_shapes.py`
mines attention only; another family hand-authors `$SHAPES` and its graph corpus. For
the attention miner:

```bash
"$PY" "$GEN/tools/mine_shapes.py" \
  --published /absolute/path/to/owner-results.csv \
  --graphs "$CORPUS_DIR/servable" --arch "$ARCH" \
  --include-windowed --out "$SHAPES"
```

Add `--rocke-bench <actual-benchmark-tree>` when applicable. A dense prefill
benchmark (`benchmark_dense_prefill_live.py`) keeps its shapes in Python, so the tree
alone misses them. `--rocke-bench` takes one tree, and a repeated flag keeps only the
last one, so copy the benchmark tree, emit the dense shapes into the copy and mine the
copy in place of the original tree. Emitting needs no GPU, torch or numpy, only an
interpreter that imports the rocKE library:

```bash
OWNER_BENCH=/absolute/path/to/owner-bench-tree   # a new directory; cp creates it
cp -r "$PROVIDER/rocke/library/benchmarks/$ARCH/attention" "$OWNER_BENCH"
"$PY" "$PROVIDER/rocke/library/benchmarks/$ARCH/attention/prefill/benchmark_dense_prefill_live.py" \
  --emit-shapes "$OWNER_BENCH/dense_prefill_live_shapes.json" \
  --dtype bf16 --hq 128 --hkv 8 --d 128
```

Repeat the emit with another file name per dtype or head configuration the owner
measures, then pass `--rocke-bench "$OWNER_BENCH"`. Packed varlen rows are skipped and
counted. Reconcile each source's
total, parsed, servable, covered and excluded counts; do not discard window/sink or
independent operand dimensions to fit the request schema.

### Engine manifest and shapes report

The engine manifest (`$MANIFEST`) states what the dispatcher registry cannot: engine
identity, KMD schema, metadata mapping, native symbols, the builder, the request space
(`enumerate:`) and how it is reduced (`reduction:`). The README's *Config surface*
documents every key. Choose `enumerate.cells` from `$SHAPES`, then report how the corpus
falls on them:

```bash
"$PY" "$GEN/tools/registry_enumerator.py" --manifest "$MANIFEST" \
  --out "$SCRATCH/registry.yaml" --shapes "$SHAPES"
```

Each shape lands in the first category that applies: `outside cell axes` (it sets a field
neither `fixed` nor in `cells`), `declined by registry` (with the candidate's reason),
`covered`, or `GAP` (admitted, but its cell is not listed). This is offline applicability
against the registry, not runtime coverage
([workloads.md](workloads.md#applicability-and-reference-contract)).

### User checkpoints

Ask each question and record the answer in `$EVIDENCE`; accepting what was presented is a
valid answer.

- **Corpus:** present the sources, distinct shapes and graphs per source, and the
  `--shapes` categories; ask for shapes or graphs to add or drop. Rerun the report if the
  corpus changed.
- **Ground truth:** always ask, never block on the answer: does the user have the kernel
  owner's performance or accuracy data? If not, record "no ground truth supplied".
- **Knobs:** after enumerating the variant space below, ask whether to exclude or
  prioritise knobs or narrow cells, using `--plan-space`'s exact instance counts; above
  `reduction.aot_budget_per_arch` the user narrows them, or approves the count in
  `$EVIDENCE`, before any pack. Estimate compile time as instances × seconds per kernel
  compile, measured on the build machine.

**Owner data.** Set `OWNER_DATA` to the owner's file (CSV with a header, or a JSON list
of rows) and convert each row into a graph of a separate `ground_truth` corpus. Pass one
`--map <request-field>=<owner-column>` for each `graph_template` placeholder and
`value_map` key, and no other field (gfx950: `batch, seqlen_q, seqlen_k, nhead_q, nhead_k,
hdim_q, hdim_v, dtype, mask_type`); an unconvertible value exits 2, so rewrite other
spellings first. Set `<owner-time-column>` and drop other architectures' rows with
`--filter <column>=<value>`:

```bash
GT="$EVIDENCE/ground_truth.json"
"$PY" "$GEN/tools/ground_truth.py" ingest --input "$OWNER_DATA" --manifest "$MANIFEST" \
  --map <request-field>=<owner-column> --map <request-field>=<owner-column> \
  --time-col <owner-time-column> --time-unit ms --device "$ARCH" --out "$GT"
"$PY" "$GEN/tools/ground_truth.py" graphs --gt "$GT" --manifest "$MANIFEST" \
  --out "$CORPUS_DIR/ground_truth"
```

Set `GT_MARGIN` to the comparison margin the user confirms, as a fraction (`0.05` accepts
hipDNN up to 5% slower than the owner). Keep unpublished owner data, `$GT`, its graphs and
reports local unless the owner allows publication.

### The registry variant space

Populate from the whole registry: `space: full` keeps, per cell, every production-sweep
spec sharing the cell's `select_spec` feature fields, projecting each varying performance
knob into the spec, KMD, metadata, bindings and kernel name. A varying field in no
`reduction.fields` list is held at its registry default with a `WARN`. The shipped gfx950
manifest stays `space: slice` until a full-derived selection ships with the flip; set
`space: full` in a copy beside it in `configs/` (`graph_template` is manifest-relative).

Print the space by knob first, for the knob checkpoint. Nothing is written:

```bash
"$PY" "$GEN/tools/registry_enumerator.py" --manifest "$MANIFEST" --plan-space
```

Set `KNOBS` to the comma-separated names it lists under `varying spec fields` as
`(performance)`, in `reduction.fields.performance` order. A performance name the registry
does not vary in this space is not a knob, and `factorise_config.py` refuses it. Set
`VOCABULARY` to the manifest's `specialization.vocabulary` as `field:from=to,from=to`,
fields separated by `;` (gfx950 dense: `dtype:bf16=BF16,fp16=FP16`). Then enumerate and
compact into the selection:

```bash
"$PY" "$GEN/tools/registry_enumerator.py" --manifest "$MANIFEST" --out "$SCRATCH/registry.yaml"
"$PY" "$GEN/tools/factorise_config.py" --config "$SCRATCH/registry.yaml" \
  --out "$CONFIG" --knobs "$KNOBS" --vocabulary "$VOCABULARY"
```

`registry_enumerator.py` marks each cell's `select_spec` arm `default: true`;
`factorise_config.py` keeps it and refuses output that does not re-expand. Nothing
compiles here. Record the knob answer in `$MANIFEST`
(`reduction.fields.performance` in priority order, `reduction.fields.ignored`,
`enumerate.cells`) and rerun all three commands if it changed.

**Gate:** every GAP cell added to `enumerate.cells` or excluded with its reason; recorded
checkpoint answers; a round-tripped `$CONFIG`. A shipped engine's selection is also gated
per the README's *Updating the captured catalog*.

## 3. Generate, implement and splice

Generate from the selection `$CONFIG` into a scratch directory, never over the live
engine. Descriptor ids are reused from the installed bundle by default; use `--new-ids`
only for an engine being replaced or renamed. [extend.md](extend.md) states what an
extension must keep, and the *Descriptor ids* section of `$GEN/README.md` has the rules
(lookup order, matching, retunes, the `Ids:` line, warnings, refusals, siblings).

**Tag the engine before generating.** Set `engine.operations` in `$CONFIG` (and in
`$MANIFEST`'s `engine:` block, which the enumerator copies into it) to the operation
families the engine serves; the generator then renders the UED at version `1.2` (RFC 0028).
The provider reads only UEDs at plugin load and completes an engine on the first graph that
passes its tag, so a wrong tag leaves the engine unselectable with no error. Choose the
families as follows; the vocabulary, the validation rules and the shipped tags are in
`$PROVIDER/src/engines/kernel_ingestor_engine/descriptors/README.md`
(*Operation-family tags*) and the config keys in `$GEN/README.md`'s *Config surface*:

- **From the engine's own match.** List each family whose graphs the native `graph_match`
  and the plan builder accept, by the opcodes of `OPERATION_FAMILIES`
  (`$REPO/projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/ingestor/OperationFamily.hpp`):
  an attention engine is `[sdpa]`, a fused convolution-and-bias engine `[convolution]`, an
  engine that serves two node types lists both. Record in `$EVIDENCE` the `graph_match`
  lines each family is read from.
- **`operations_match: only`** for an engine that accepts nothing but graphs whose every
  node is a listed family. A single-node engine, whose matcher rejects `nodeCount() != 1`,
  can ship `only`; the descriptors README lists the shipped engines that do today (the SDPA
  engines are single-node and ship `any`). Leave it out otherwise; absent means `any`.
- **Helper engines.** An engine whose `graph_match` admits no graph, and whose kernels other
  engines load directly, takes the family of the engines that load it (the FlyDSL
  `sdpa_dropout_mask` and `sdpa_head_pad` helpers are `[sdpa]`).
- **No wildcard.** Leaving `operations` out makes the engine considered for every graph;
  every shipped engine carries a tag. An unknown opcode, `*`, an empty list or a repeat is
  a config error here and an engine drop in the loader.

```bash
"$PY" "$GEN/generate.py" --config "$CONFIG" \
  --output-dir "$GENERATED" --dry-run
"$PY" "$GEN/generate.py" --config "$CONFIG" --output-dir "$GENERATED"
```

`--dry-run` resolves ids too, so run it first as the preflight. It and a real run exit 2
on an unusable previous bundle, including this bundle's DVC-stored KDP left unpulled (run
`dvc pull`, or pass `--new-ids`); a scripted invocation must do one or the other.
`--check-placeholders` resolves ids only when sibling bundles are in play, so on its own
it reports an unpulled KDP as a missing file (exit 1).

Read the `Ids:` line the real run prints. For an extension `minted` is the added kernels;
investigate a retired name you did not remove, a retune, and any arch clause. Read the
stderr warnings too: none is fatal, but delete any descriptor file they name that the run
will not write, or the next run reads it as part of the previous bundle.

**Iterating within a ticket.** Regenerate into the **same** output directory with
`--force`, or into a **new** one with `--ids-from <previous scratch>/<descriptor dir>`;
a new directory without it remints every added descriptor. A same-directory run
overwrites hand-filled C++ stubs: hand-fill and splice only once the descriptors settle,
or keep hand-filled C++ outside the scratch directory.

**More than one bundle for one engine.** Follow [extend.md](extend.md)'s *Sibling
bundles*. `--check-placeholders` on a satellite reports `Located 1 of this engine's 1
shippable files`: its KDP alone.

Run these against the revision you are about to splice; a render from an earlier revision
is not evidence for this one. The config loader rejects a YAML mapping that repeats a key,
including a repeated `<<`, and reports both source positions.

An engine that runs several kernels in a fixed order is a **slotted engine**; follow
[Slotted engines](#slotted-engines-rfc-0021) for what differs; the rest of this runbook
describes an unslotted engine.

The verification root follows the configured dialect (see **Descriptor placement**):
`direct_load` emits under `test_descriptors/`, `packaged` under `descriptors/`. A root
holding no `*.kdp.json` is a hard failure, so the wrong root fails immediately:

```bash
EMITTED_ROOT="$GENERATED/descriptors"        # packaged
# EMITTED_ROOT="$GENERATED/test_descriptors" # direct_load -- swap the two lines
"$PY" "$GEN/tools/verify_variant_sets.py" --mode structural \
  baseline "$EMITTED_ROOT"
```

The gate checks every launch of a multi-launch (`sources`) descriptor; a failure names
its launch.

Exactly one assignment must be live. Both commented passes an empty root, which the
descriptor index expands as the recursive glob `/**/*.json` — a walk of the whole
filesystem.

Review the finalized inventory after deduplication. Resolve KDP → UED → KMD by UUID;
tuple identity includes schema types/defaults and the arch tier at which kernels compete.
Structural mode reports compiled agreement as `NOT CHECKED` and can exit 0 with unrun
checks. `--manifest "$MANIFEST"` optionally names the bundles to gate (the KDPs whose
UED name equals the manifest's `engine.name`; every pack of that engine is gated) and
supplies the matcher vocabulary (`specialization.vocabulary`), never compiler evidence. Full artifact checking belongs
after packing.

Implement [native-pack.md](native-pack.md)'s referenced hooks and behavioral tests.
Extensions copy only additions per [extend.md](extend.md); confirm the reused ids with
`catalog_diff.py --expect-ids` against the pre-splice KDP. For descriptors,
`projects/hipdnn/tools/IngestorGenerator/tools/splice_additions.py` applies the additions
and refuses any change to a retained entry:

```bash
"$PY" "$GEN/tools/splice_additions.py" \
  --scratch "$GENERATED/descriptors/<producer>/<bundle>" \
  --live "$PROVIDER/src/engines/kernel_ingestor_engine/descriptors/<producer>/<bundle>" \
  --report "$EVIDENCE/splice_report.json"
```

A KDP stored with DVC (gfx950: `<bundle>/artifacts/`) is not in the bundle directory, so
`--live <bundle>` does not see it. Splice that KDP by hand, or copy the scratch KDP alone
into an otherwise empty directory and pass it as `--scratch` with `--live
<bundle>/artifacts`; then run `dvc add artifacts` there, not `git add`.

Copy the generated census test whole; it carries no UUIDs. Review the KDP diff with
`git diff --diff-algorithm=histogram`. Never edit packed evidence to match a changed
descriptor; rebuild from authored inputs.

Apply fragments to their actual consumers, preserving unrelated entries:

| Splice | Consumer | Required when |
|---|---|---|
| Engine `target_sources` | `$PROVIDER/src/engines/kernel_ingestor_engine/CMakeLists.txt` | Always — the native implementation |
| `IngestorPacks.hpp` declaration **and** `IngestorPacks.cpp`'s `s_packs` row | `$PROVIDER/src/engines/kernel_ingestor_engine/` | Always — both, or the pack vanishes from the static-archive binary |
| Engine test `target_sources` | `$PROVIDER/src/tests/engines/kernel_ingestor_engine/CMakeLists.txt` | Always — the applicable tests and any census suite |
| `add_kernels_for_embedding(TARGET … FILES … KEYS …)` | `$PROVIDER/src/tests/CMakeLists.txt` | Only `kernel_source.kind == "embedded_source"` — see [extend.md](extend.md) |
| `hkp_register_census_tests(TARGET hip_kernel_provider_census_tests PACK_NAME … [ARCHES …] SUITES … EXPECTED_CASES …)` | `$PROVIDER/src/tests/CMakeLists.txt` | A census suite that reads exactly one pack target's shard |
| Descriptors themselves | No CMake consumer | **Never a CMake edit.** Author them under the right root; an extension adds entries to its live bundle with `projects/hipdnn/tools/IngestorGenerator/tools/splice_additions.py` |

**Descriptors need no CMake edit.** The packer walks a source root recursively and no
descriptor is named in CMake, so installing one is dropping files under the right root.
A `cmake_descriptor_files.txt` fragment states that fact; it is not a list to paste. A
satellite bundle installs only its KDP (see [extend.md](extend.md)'s *Sibling bundles*).

**A new packaged engine shipped from `descriptors/`** with its own device tests needs
further sites that no generator fragment emits. `hipkernel:Gfx950AttentionDense`
(PR #12311) added each one; mirror its lines with your engine's names. Every per-arch
registration (the census and the engine-pinned integration targets, which install into
the arch's census shard) is gated on `hkp_product_ships_engine_for_arch()`, so a build
that does not ship the engine for an arch registers nothing for it rather than a target
whose engine never appears. Host-side test sources are gated on the arch-agnostic
`hkp_product_offers_engine()`. Both are in
`$PROVIDER/descriptor-packaging/cmake/HkpPackaging.cmake`.

| Site | Consumer (the gfx950 instance) | Purpose |
|---|---|---|
| `<engine>KpackModuleCache()` declaration | `$PROVIDER/src/engines/kernel_ingestor_engine/IngestorKernelCode.hpp` (`gfx950AttentionDenseKpackModuleCache`) | The per-pack kpack module cache the native file defines and its `reset<Engine>ModuleCache` clears; one cache per pack |
| A row in `HKP_PINNED_ATTENTION_ENGINES`: `<arch> <snake slug> <engine local name> <bundle filter variable> <TOML> <categories YAML variable>` | `$PROVIDER/src/CMakeLists.txt` (`gfx950 dense Gfx950AttentionDense HKP_SDPA_FWD_DEFAULT_GTEST_FILTER …`) | For a single-arch rocKE attention engine pinned against the `SdpaFwd` bundles, the row replaces per-engine registration calls; a row holds one arch. It drives the `hip-kernel-provider-<arch>-attention-<dashed slug>-external-integration-check` tiered suites (the loop reserves its TOML with the shard), the `hip_kernel_provider_<arch>_attention_<slug>_gpu_ref_integration_tests` engine-pinned bundle run stage 5 executes (`src/integration_tests/CMakeLists.txt`) and the generated `Test<Engine>Packs` census (`src/tests/CMakeLists.txt`), so do not also splice the fragment's census call: a suite registered twice fails configuration. `descriptor-packaging/tests/test_attention_bundle_filters.py` checks the filter against the categories YAML, and the row's arch, TOML and `Packs` suite. Any other engine, `ASM_SDPA_ENGINE` and the FlyDSL SDPA engines included, registers its targets with its own calls, as the loops do |
| `_hkp_<stem>_cases_<arch>_<snake slug>` | `$PROVIDER/src/tests/CMakeLists.txt` | Only with a hand-written companion census suite (`Test<Engine>CatalogTiles` or `Test<Engine>ModelBinding`; `_hkp_companion_suites` pairs each suite with its `<stem>`): its case names, which the census loop registers beside the generated suite |
| A knob-suite row: the device test source and the engines it pins | `$PROVIDER/src/integration_tests/CMakeLists.txt` (`IntegrationGpuGfx950AttentionDenseKnobs.cpp Gfx950AttentionDense`) | Explicit-selection cases: forced knobs, exact kernel ID, CPU reference; see stage 5. Compiled into `hip_kernel_provider_integration_tests` when the product root offers every engine the row lists |
| Categories YAML variable, its `EXISTS` check and list entry | `$PROVIDER/CMakeLists.txt` | Feeds the YAML categorization; any listed file missing drops the whole provider to legacy CTest labels |
| `hipkernel_<Family>_test_categories_integration.yaml` and `config/hipkernel_<Family>.toml`: new files for a new family, or the existing pair when the engine joins one (the gfx950 attention engines share `hipkernel_Gfx950Attention_*`) | `$PROVIDER/` | Tier patterns and the family's test config |
| Bundles plus `.support.json` claims naming the engine and arch | `dnn-providers/integration-tests/integration-test-bundles/{quick,standard}/<Op>/…` | Without matching bundles the engine-pinned target selects zero cases |

Census registration is one `hkp_register_census_tests()` call per packed target, in
`$PROVIDER/src/tests/CMakeLists.txt` beside `hkp_verify_embedded_sources()`, after the
test target exists:

```cmake
hkp_register_census_tests(
    TARGET hip_kernel_provider_census_tests
    PACK_NAME unit
    SUITES TestPointwisePacks
    EXPECTED_CASES
        EachPackShipsThreeKernelsCoveringTwoBlockSizesAndTwoDataTypes
        EveryKernelNamesItsPacksEmbeddedSource
        EveryEmbeddedSourceKeyResolvesInTheCompiledInTable
        EveryPackNamesTheArchitectureItWasPackedFor
        EveryPackSharesTheEngineDispatchAndAllButOneMatcher
        ExposesBlockSizeAsAKnobAndDtypeAsInternal
        MatchersCoverBothScopes
        SubtractsInTheRightDirection
)
```

`TARGET` is the census binary, `hip_kernel_provider_census_tests`: census suites
(`Test<Name>Packs.cpp`) are compiled into it, never into `hip_kernel_provider_tests`,
because every census case needs a shard and the census environment that an ordinary
unit run must not require. `PACK_NAME` selects the wired pack target whose `OUT_ROOT`
and recorded arch list the entries address. `ARCHES` optionally narrows that list:
omitted, the suite registers at every arch the pack target was wired for (right for a
suite whose fixtures cover the whole root, as here); given, at the intersection with
the wired list, so a bundle that emits only for gfx950 passes `ARCHES gfx950` and a
build packing other arches registers nothing for it; the keyword with no arch is fatal.
A suite is declarable **only where it reads exactly one pack's shard**:
`TestPointwisePacks` qualifies at the `unit` target, while `TestConvFwdPack` reads both
the `unit` and `unit_shared` shards and is censused nowhere. `EXPECTED_CASES` pins the
suite's case-name set and is hand-maintained for a hand-written suite: adding or
removing a `TEST()` without editing it is a red census. See **Packaged census: direct
native CTest entries** for what an unpinned call forfeits.

**Descriptor placement.** The authored subpath decides everything; there is no list to
join.

| Bundle | Authored under | Reached through |
|---|---|---|
| Shipped | `$PROVIDER/src/engines/kernel_ingestor_engine/descriptors/<producer>/<bundle>/` | `HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT`, a `CACHE PATH` defaulting to that in-tree root |
| Test | `$PROVIDER/src/engines/kernel_ingestor_engine/test_descriptors/<set>/<slug>/` | `HIPKERNELPROVIDER_TEST_DESCRIPTOR_SOURCE_ROOT`, with `<set>` one of `shared`, `unit`, `integration`, `archive_fixture` |

`descriptors/` ships; `test_descriptors/` is staged into the build tree and installed
only under `HIPKERNELPROVIDER_ENABLE_TESTS`. Overriding the production cache variable is
how a consumer repoints the shipped root; neither root is repointed by adding CMake.

Through the generator the root follows the dialect, and a packaged `authored_subpath`
resolving outside `descriptors/` is refused at config load. Hand-authored bundles are
the exception: `integration/pointwise`, `archive_fixture/pointwise` and
`shared/conv_fwd` are packaged-dialect `hip` sets under `test_descriptors/` that no
generator config produces. Author a generated bundle under the root its dialect names;
an existing bundle's root proves nothing until its dialect is checked.

Three packaging-time constraints:

- **One level of nesting in every set.** A set is packed by its top-level folder, so
  every descriptor lands in a *child* of its shard root while the archive is written at
  the shard root. The runtime containment guard checks that climb out of a child folder.
- **`archive_fixture` is a sibling of `integration`, not a child.** Packing a parent
  root sweeps a nested child's descriptors into the parent's archive; a set that must be
  able to fail on its own needs a top-level folder and its own `OUT_ROOT`.
- **No engine id in two dialects within one discovery root.** The spellings collide on
  the completed metadata tuple and remove that engine from the whole suite.
  `hipkernel:Pointwise` is authored twice for this reason — `unit/pointwise/` in the
  `embedded_source` dialect, `integration/pointwise/` in the `hip` dialect — feeding two
  roots that never merge. They are not a matched pair; edit the one whose binary reads
  it.

**There is no shared stage tree.** Each root packs straight to its own `OUT_ROOT`, so
"stage the descriptors" means "author them under the right root". Regenerate an existing
engine after every change (ids are reused as in stage 3), then compare content and
identities, not only counts. A fragment file is not
evidence that its splice was applied.

Set `SCHEMA` to the operation `.fbs` and `NATIVE_SOURCE` to its implementation; pass all
relevant source files and repeat for each schema in a fusion:

```bash
"$PY" "$GEN/tools/field_audit.py" "$SCHEMA" "$NATIVE_SOURCE"
```

Exit 0 covers lexical accessor references only; review semantic dispositions separately.
For an unspliced tree, check placeholders with:

```bash
"$PY" "$GEN/generate.py" --config "$CONFIG" \
  --output-dir "$GENERATED" --check-placeholders
```

Two roots cover **both** dialects, each searched at the engine-specific relative path
the bundle was emitted to:

```bash
"$PY" "$GEN/generate.py" --config "$CONFIG" --output-dir "$GENERATED" \
  --check-placeholders \
  --emitted-root "$PROVIDER/src/engines/kernel_ingestor_engine" \
  --emitted-root "$PROVIDER/src/tests/engines/kernel_ingestor_engine"
```

Add a third `--emitted-root` only when the production root was overridden away from its
in-tree default. With `--emitted-root`, `--output-dir` is required but not searched. The
check covers all emitted shippable files at engine-specific paths: nonexistent roots,
missing files, ambiguous matches and a file found at the same relative path under two
roots all fail, and an unrelated same-basename file cannot satisfy it. Read the reported
count of located shippable files — an unfilled-placeholder exit and a could-not-locate
exit are both `1`.

If the manifest declares a `launch_surface:` block, also run:

```bash
"$PY" "$GEN/tools/launch_surface.py" "$MANIFEST" --check
```

The audit never compares what the C++ and Python compute: record every rule the native
pack restates by hand as an unchecked agreement ([rocke-mining.md](rocke-mining.md)).

**Gate:** a current-revision dry-run and render, final authored inventory, completed hooks
and source/test splices, no selected-path placeholders, and reviewed structural/field/ABI
results. None proves native loading or numerical dispatch.

## 4. Build, pack, install and prove the host boundary

**Build and sweep plan approval comes first.** Before packing, get the user's approval of
the instances per architecture, corpus sizes, sweep rounds and estimated compile and sweep
time, and of the job envelope for any remote or cluster run; record both in `$EVIDENCE`.

Configure from `$REPO` using `hipdnn-superbuild`, with
`CMAKE_INSTALL_PREFIX="$INSTALL"`, `HIPDNN_ENABLE_KERNEL_INGESTOR=ON` and
`HIPKERNELPROVIDER_ENABLE_TESTS=ON`, plus `HIPKERNELPROVIDER_ENABLE_ROCKE=ON` when the
build packs a rocKE bundle. SDPA needs `HIPDNN_ENABLE_SDPA=ON` consistently in SDK and
provider.

The component selection must include the provider. The `hipdnn-providers` preset does
**not** build hip-kernel-provider; the presets that do are `hipdnn-providers-all`,
`hip-kernel-provider`, `hipdnn-dev-all` and `miopen-hipdnn-dev-all`.

Clang-tidy defaults and how to turn it off for local iteration are in
`projects/hipdnn/docs/Building.md` and the `ENABLE_CLANG_TIDY` row of `hipdnn-superbuild`.

**`HIPKERNELPROVIDER_ENABLE_ROCKE=ON` is required to pack a rocKE bundle.** With it ON,
rocKE is resolved once for **every** root, test roots included, so an unresolvable comgr
is fatal at configure even in a hip-only build. With it OFF the ingestor still
configures, builds and packs: the hip producer packs alone with no rocKE wheel, pip or
comgr, the `rocKE/` family folder is excluded from every root, and any `rocke` UKD
elsewhere is pruned like an arch-pruned one. HIP-only and `embedded_source` bundles pack
in either mode.

There is **no per-producer production switch**: producer selection is per-UKD on
`kernel_source.kind`, so one root feeds every producer. Two filters remove content: a
family folder (`rocKE/`) is excluded when its option is OFF, matched by exact name as a
top-level folder of a root, and only producers gated by a build option (rocKE) are
disabled by kind. Whoever adds a new
`kernel_source.kind` to the packer also adds its entry to
`descriptor-packaging/tools/hkp_probe_kinds.py`; a probe keeping a UKD of an unregistered
kind fails configure.

Every root the provider wires, production and test alike, is probed at configure with
the same filters the pack step gets. A root that is empty, or that would ship nothing
for any architecture this build packs for, is **dormant**: it is skipped at pack, any
stale output tree is removed, and one STATUS line says why. That is never an error,
whether the root was named or inherited. A root set but not a directory is fatal at configure. A KDP is
what arch pruning consumes, so standalone UKDs, kernel sources, READMEs and hidden-path
KDPs alone do not make a pack.

The large rocKE bundle files under that root (KDPs, kernel objects, heuristic model files) are DVC outputs (a `<file>.dvc` or `<folder>.dvc` pointer beside the output, remote `ingestor`), not git files: run `dvc pull -r ingestor <pointer>` before a production configure with `HIPKERNELPROVIDER_ENABLE_ROCKE=ON`. Without the pull, configure warns and the shipped bundle is not packed; `HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON` makes it an error. See `descriptors/README.md`.

The production root is `HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT`, a `CACHE PATH`
defaulting to `$PROVIDER/src/engines/kernel_ingestor_engine/descriptors/`. It carries the
rocKE `gfx950_attention_dense` bundle, so production packaging is dormant for a build
that excludes `rocKE/` or packs no arch that bundle's KDP declares. Substitute your
bundle's name wherever a bundle path appears below.
`descriptors/README.md` carries the authoring rules that root enforces, including the
native pack whose symbols a bundle's UKDs must name before it serves. The packaging
dependencies are documented from the repository root in
`dnn-providers/hip-kernel-provider/descriptor-packaging/README.md`.

Build the provider, validator and required test targets through the configured
superbuild. For packaged engines, run `hkp_packaging_product` after the full build and
after any reconfigure; require the final staged descriptors, not a packaging stamp or an
intermediate archive. Then install:

```bash
cmake --install "$BUILD" --prefix "$INSTALL"
```

**Install before provider-wide integration runs.** ASM SDPA loads loose `.co` kernels
from the configured install prefix by default; building its executable, copying kernels
into a build tree, or using its runtime override does not satisfy that path. Keep the
configured prefix aligned with `$INSTALL`.

**Reusing a build directory is allowed; reusing an install prefix is not.** An earlier
build tree of the same `$REPO` checkout (for example a develop warm-up build) may be
reconfigured and built incrementally. The pack step tracks its whole authored root:
`hkp_wire_pack_target()` in `descriptor-packaging/cmake/HkpPackaging.cmake` globs every
source file with `CONFIGURE_DEPENDS`, writes the input set to a manifest so a removed
descriptor also forces a repack, and wipes its `OUT_ROOT` before packing. The
production-root checks re-run configure when a KDP or UED is added or edited. Reconfigure
with every stage 4 flag stated explicitly, `CMAKE_INSTALL_PREFIX="$INSTALL"` included,
because the cache keeps whatever an earlier configure set. Use a fresh build directory for a
different checkout or toolchain (CMake rejects a cache from another source tree). Install
each candidate into an empty `$INSTALL`: `cmake --install` copies files but never deletes
one, so a descriptor removed since an earlier install into that prefix would stay there.
Record whether the build directory was reused.

Set `FINAL_DESCRIPTOR_ROOT` to the installed per-arch shard. Every root is staged per
architecture, `embedded_source` included: the packer stamps the shard architecture onto
a passthrough descriptor and records the authored values in the descriptor's
provenance sidecar, so there is no arch-independent installed tree. Resolve `VALIDATOR`
to the built `hipdnn_validate_descriptors` executable and validate the runtime dialect:

```bash
"$VALIDATOR" "$FINAL_DESCRIPTOR_ROOT" --expect-engine "$ENGINE" --json
```

**Where provenance lives.** The packer writes each packed descriptor's UKD provenance
to a sidecar named for the descriptor file, `foo.kdp.provenance.json.gz` beside
`foo.kdp.json` (`foo.ukd.provenance.json.gz` beside `foo.ukd.json`), so a staged
build-tree root holds descriptor JSON plus sidecars. The runtime loader
never reads provenance, so the installed runtime tree
(`<engines>/arch_content/hip-kernel-provider/`) holds **no** sidecars. With
`HIPKERNELPROVIDER_ENABLE_TESTS=ON` they install with the test content at the same
relative paths, under
`<engines>/test_arch_content/hip-kernel-provider/provenance/`, where `<engines>` is the
installed plugin engine directory (`$INSTALL/lib/hipdnn_plugins/engines` by default on
Linux, under the bindir on Windows). Set `FINAL_PROVENANCE_ROOT` to the shard's mirror
there, for example `<engines>/test_arch_content/hip-kernel-provider/provenance/$ARCH`
for `FINAL_DESCRIPTOR_ROOT=<engines>/arch_content/hip-kernel-provider/$ARCH`.

**The tree says whether it is packed.** The packer writes an empty `hkp-packed.marker`
into every directory it writes a packed descriptor into; it holds no provenance and
installs with the runtime tree. `hkp_desk_check.py`, `verify_variant_sets.py` and
`coverage_gate.py` read a descriptor as packed exactly when
its own directory holds the marker. A packed descriptor must have its sidecar, so an
installed shard read without `--provenance-root` fails, naming the first descriptor
whose sidecar is missing. A descriptor without the marker is authored: its sidecar is not
read, and a `kpack` UKD in it is an error. A tree that lost its marker (a copy that
globbed `*.json`, a tree packed before the marker existed, a hand-staged tree) reads as
authored, so a shard of only `embedded_source` UKDs then gets no provenance check.
`--provenance-root` only relocates sidecars: given for a descriptor whose directory holds
no marker, it is a usage error.

The validator also loads every UHD a role map binds (`sort_kernel_catalog`,
`predict_engine`, `predict_applicable_kernels`), for every architecture key and every
metric, and fails the run when the loader refuses one. A trained model whose recorded
`trained_against` does not match this set's UED, KMD or matchers fails here. So does a
model whose features read an undeclared KMD field or whose `features_hash` disagrees. At
runtime the same model is only disabled, with declared-order fallback. A signature that
reads dynamic bindings is extracted only for engines a `--feature-samples` entry covers;
without one the extraction check is skipped with a warning. A model that reads bare a
feature a valid graph may leave unbound (an optional attribute, a field of an optional
tensor) is warned about here and refused by `promote`; `python -m uhd_gen rewrite-signature
<installed heuristic.uhd.json>` fixes an installed model without retraining. See stage 6,
**Trained heuristics survive regeneration only by intent**.

**The embedded-source invariant.** A staged tree holds descriptor JSON, provenance
sidecars and packed markers only, so an `embedded_source` descriptor resolves its
`source_file` against a key table compiled into the binary.
`descriptor-packaging/tools/hkp_verify_embedded_sources.py`, wired by
`hkp_verify_embedded_sources()` beside the census registration, runs at build time over
emitted JSON and sidecars alone and checks **presence** (every named `source_file` is a
key of that table) and **location** (the file under that key is the file at the
authored location, joining the sidecar entry's `provenance.source_label` with `rel_dir`
and `source_file`). A separate stamp-keyed rule requires a pack root whose stamp file is
present to hold at least one descriptor. Pointed at installed roots instead, give it one
`--provenance-root` per `--staged-descriptor-root`, in the same order.

The walk runs **one way only**, staged descriptor → key table: a descriptor authored
under a folder no pack is wired to is never staged and passes unseen, and a key no
descriptor names is not an error either. **A green verification is therefore not
reachability evidence.** State whether a shard appeared under that pack target's
`OUT_ROOT`; an absent root, an empty root, a root with no `embedded_source` descriptor
and an absent key table each pass. Read the two counts a pass reports. The dormant
production root contributes no stamp and is not checked.

For packaged output, check each selected architecture using the producing-build record,
not today's imported producer:

```bash
"$PY" "$GEN/tools/verify_variant_sets.py" --mode full --arch "$ARCH" \
  --manifest "$MANIFEST" final "$FINAL_DESCRIPTOR_ROOT" \
  --provenance-root final="$FINAL_PROVENANCE_ROOT"
```

`--provenance-root LABEL=DIR` pairs with the `LABEL ROOT` of the same name and is
repeatable. For a staged build-tree root, whose sidecars sit beside the descriptors,
drop it.
`hkp_desk_check.py` takes `--provenance-root DIR` with `--descriptor-root` (the root
the provenance root mirrors, holding the KDP), and `coverage_gate.py` takes
`--provenance-root DIR` mirroring its `--tree`.

A multi-launch descriptor is checked per launch (spec, symbol and code object); a failure
names the launch.

Omit `--manifest` when neither bundle selection nor extra vocabulary needs it. Add
`--kpack-python-dir <dir>` if the reader environment requires it. Interpret outcomes
separately:

- Use full checking only for **packed `kind: kpack` descriptors**; confirm the input
  dialect rather than inferring it from exit 0. Missing declarations, mismatches and
  required checks `NOT RUN` block acceptance, including missing vocabulary.
- A packed kernel declaring no specialized `metadata_fields` and carrying no
  `effective_spec` reports **`NOT VERIFIED HERE`** when `provenance.origin_kind` is
  absent, `hip` or `hsaco`: no gate failure and no compiled-specialization proof. AOT
  HIP specialization stays outside this check.
- **The exemption does not extend to rocKE.** The same condition with
  `provenance.origin_kind` of `rocke` is a **hard failure**: the packer publishes a
  rocKE kernel's `effective_spec` when it ships it, so the pair means the archive bytes
  were never read. Relabelling its specialized fields as matcher-only does not make it
  an unspecialized source.
- For declared specialization, the per-kernel record binds the current descriptor,
  schema, metadata, architecture and named payload bytes. Generation supplies the
  declaration, not that compiler-owned evidence; see [rocke-mining.md](rocke-mining.md).
- **An `embedded_source` root legitimately produces descriptors and no archive.** It is
  a passthrough kind: emitted as authored, no producer, no code object, no archive
  entry, so its shard holds no `kpack/` directory. Compiled-specialization obligations
  stay mandatory for every compiling kind. "Descriptors but no archive" is legal, and
  so is a root with nothing to pack for the build: it is skipped, and configure leaves
  the production root dormant.
- **Two independent artifact checks bind a packed kernel to its binary.** `sha256` is
  byte identity of the *decompressed* code object, 64 lowercase hex;
  `kernel_signature.py` records the argument list read back out of the compiled object.
  They catch different drift: a TOC entry at the wrong offset decompresses cleanly and
  returns another entry's code object (digest only); changed parameters hash to whatever
  they now are (signature only). Neither is hand-authored. Argument *names* are
  producer-dependent — clang omits them for HIP `extern "C" __global__` kernels, the ASM
  producers carry them — so a missing `name` is not drift.

### Packaged census: direct native CTest entries

Run real provider registration/loading and inventory checks in fresh processes. The
census is a direct native obligation with no Python launcher and no XML guard. Shard
count decides eligibility, not the authored dialect: `TestPointwisePacks` is censused
although `unit/pointwise/` is `embedded_source`.

For each declared suite and each eligible arch (the pack target's recorded list,
narrowed by `ARCHES` when given), CMake registers **five** tests, or four when the call
has no `EXPECTED_CASES` pin. The census entry is
`hip-kernel-provider-hkp-census-<arch>-<suite>`, which invokes

```text
hip_kernel_provider_census_tests --gtest_filter=<suite>.*
```

with `HIPDNN_TEST_CENSUS_SUITE` set to that suite, `HIPDNN_TEST_EXPECTED_ARCH` to that
arch — taken from the wired arch list, never from a detected device or the descriptors —
and `HIPDNN_DESCRIPTOR_DIR` to that pack target's own `OUT_ROOT` shard for the arch,
never a shared stage tree; labelled `unit_test;hip-kernel-provider;host` plus the tier
labels `HKP_PACK_CTEST_CATEGORIES_YAML` assigns, which the installed twin carries too. The
controls append `-control-unvisited`, `-control-absent-root`,
`-control-unexpected-stamp` and `-control-unregistered-case`, the last only where a pin
exists (`_hkp_add_census_entry` in `descriptor-packaging/cmake/HkpPackaging.cmake`).
`-control-unexpected-stamp` runs the entry with an expected arch no shard can carry and
passes on the stamp comparison's refusal. Each control breaks one
precondition deliberately and passes on the census's own refusal wording rather than on
exit status, so a red control means that refusal stopped happening. Run the whole
family.

Set `CENSUS_SUITE` to the generated suite name and `PROVIDER_BUILD` to the provider's
binary directory (`$BUILD/dnn-providers/hip-kernel-provider` in the superbuild layout),
then run every requested arch's entry and its controls:

```bash
ctest --test-dir "$PROVIDER_BUILD" --no-tests=error -V \
  -R "^hip-kernel-provider-hkp-census-${ARCH}-${CENSUS_SUITE}(-control-.*)?$"
```

Those entries bind the build-tree shard. For **final installed packaged evidence**, run
the same suite against the installed shard with the same explicit environment, including
the pin that the CTest entries get from `EXPECTED_CASES`. Set `EXPECTED_CASES` to the
same reviewed comma-separated case-name list the build-tree registration pins. **Do not
derive it from the installed binary under test**: such a list agrees by construction and
pins nothing. Omitting it is silent — the listener returns early on an empty expected
list and the census still reports complete. Adjust the binary path for a nondefault
install bindir:

```bash
HIPDNN_TEST_CENSUS_SUITE="$CENSUS_SUITE" \
HIPDNN_TEST_EXPECTED_ARCH="$ARCH" \
HIPDNN_TEST_CENSUS_EXPECTED_CASES="$EXPECTED_CASES" \
HIPDNN_DESCRIPTOR_DIR="$FINAL_DESCRIPTOR_ROOT" \
"$INSTALL/bin/hip_kernel_provider_census_tests" --gtest_filter="${CENSUS_SUITE}.*"
```

A nonempty `HIPDNN_TEST_CENSUS_SUITE` activates the native strict guard: before
default-root setup it rejects an empty expected arch, a missing/empty/nonexistent
explicit descriptor root, and an absent or empty named suite. Every registered case in
that suite must execute and pass **without skipping in every iteration**, with at least
one completed iteration. Disabled, filtered-out, sharded-out, failed or skipped cases,
list-only invocations and zero iterations cannot satisfy it, and repeated partial runs
do not accumulate coverage. Invocations without the variable keep ordinary GoogleTest
filtering and skip behavior, and the production runtime's descriptor-root fallback is
unchanged.

The pin is optional to configure and required for the census to mean what it claims: the
execution half draws its obligations from the cases the suite registered, so a case that
stops being compiled takes its obligation with it. The pin is compared by name in both
directions, and an unpinned call also drops `-control-unregistered-case`.

Fatal at configure, because a census that registers nothing looks like one that passed:
a `PACK_NAME` no `hkp_wire_pack_target()` call wired and no dormancy accounts for (the
message names wired and dormant roots separately); a `TARGET` missing or not given; an
`ARCHES` keyword naming no arch; an empty recorded arch list; and one suite declared at
two pack targets, whose entry names
carry arch and suite alone, so the second registration would silently take the first
one's shard. A **dormant** `PACK_NAME` is the deliberate exception: the call registers
nothing and reports at `STATUS`, naming the suites it left unregistered.

Tests built OFF, an empty `SUITES` and a dormant `PACK_NAME` all register nothing: that
is **absence of census evidence**, not a pass. A suite reading more than one shard states
its inventory through its ordinary host suite, which invoked directly still requires an
explicit expected arch and descriptor root. Check retained extension inventory and
heuristic-disabled score absence per [native-pack.md](native-pack.md).

**Gate:** an approved build and sweep plan, current installation, artifact checks at
their stated strength, and real registration/loading plus applicable inventory/census
checks. Report `NOT VERIFIED HERE` separately. Neither the structural validator's stubs
nor host loading proves dispatch.

## 5. Baseline device proof from the installation

On the allocated target host:

```bash
"$PY" "$GEN/tools/device_probe.py" --mode installed --arch "$ARCH" \
  --sweep-root "$SWEEP_ROOT" --install "$INSTALL"
```

A missing or invisible installation fails even if early feasibility passed. Use
`hipdnn-superbuild-test` discovery with component **`hip-kernel`**, running the helper
from the checkout being built so its revision matches the source:

```bash
"$PY" "$REPO/projects/hipdnn/tools/ai/skills/hipdnn-superbuild-test/scripts/discover_test_targets.py" \
  --build-dir "$BUILD" --component hip-kernel --scope external-integration
```

Do not accept the helper's first provider-prefixed command as exact-engine proof. The
provider's default installed CTest root is **`$INSTALL/bin/hip_kernel_provider`**, not
`$INSTALL`; substitute the configured bindir if customized. The provider does register
`hip_kernel_provider_asm_sdpa_gpu_ref_integration_tests`, which is the ASM SDPA engine
reached by a different path and never ingestor evidence.

A build tree registers the same engine-pinned suites a second time, with absolute paths,
under `$BUILD/dnn-providers/hip-kernel-provider/src`. The engine label is the engine ID
with every character outside `[A-Za-z0-9_.-]` mapped to `_`:

```bash
ctest --test-dir "$BUILD/dnn-providers/hip-kernel-provider/src" -N -L hipkernel_Gfx950AttentionDense
```

The census shard runs in either tree. In the build tree it is
`$BUILD/lib/hipdnn_plugins/engines/test_arch_content/hip-kernel-provider/census/<arch>`
(`$BUILD/bin/...` on Windows), the same relative path as under `$INSTALL`:

```bash
ctest --test-dir "$BUILD/lib/hipdnn_plugins/engines/test_arch_content/hip-kernel-provider/census/gfx950" \
  -N -L hipkernel_Gfx950AttentionDense
```

The provider's `install_CTestTestfile.cmake` (or `CTestTestfile.cmake.install`) in the build
tree is a staging file for the installed root; CTest does not read it there.

Other bundles in the production root may register their own targets; they are not
evidence for yours. Replace `<your-bundle-ctest-target>` with the name your own
registration creates. A gfx942 dense bundle would be shaped like
`hip_kernel_provider_gfx942_attention_dense_gpu_ref_integration_tests`; treat it as an
illustration, not a name to copy:

```bash
CTEST_ROOT="$INSTALL/bin/hip_kernel_provider"
DEVICE_TEST=<your-bundle-ctest-target>
ctest --test-dir "$CTEST_ROOT" -N -V -R "^${DEVICE_TEST}$"
```

Require exactly your bundle's registration. Inspect its command/config for that bundle's
engine ID — `hipkernel:Gfx942AttentionDense` in the illustration — installed
executable/plugin/config paths and the intended quick/standard selection. Then execute:

```bash
ctest --test-dir "$CTEST_ROOT" --no-tests=error -V -R "^${DEVICE_TEST}$"
```

The device CTest can print nothing for a long time before its first case. Before
`--gtest_filter` applies, `hipdnn_integration_tests` registers every bundle under its
bundle root, expanding each sweep (`registerBundleTests()` runs before `RUN_ALL_TESTS()`
in `dnn-providers/integration-tests/src/main.cpp`; discovery is in `harness/bundle/BundleDiscovery.hpp`).
While it is working, the process stays busy on CPU and reads `sweep.json` files under the
bundle root; on Linux, `ls -l /proc/<pid>/fd` shows the file it is reading. A silent
process that is busy reading bundles is still working; a silent idle one needs a look.

Keep verbose output in the retained log. **`--output-on-failure` hides passing suites'
case counts; an all-skip suite can still report CTest PASS.** Record selected, served,
skipped/declined and failed counts with observed reasons. Missing registration, zero
selected, all-skipped support, wrong engine/path or numerical failure blocks this gate.
A listed engine id proves only that the engine's UED loaded: the provider completes an
engine (reads its other descriptors and builds it) on the first graph that passes its tag.
Run the device suite with `HIPDNN_LOG_LEVEL=info` and keep the log. It must hold
`ingestor: engine '<name>' completed (graph|by-id): N file(s), M kernel(s)` for the engine
and no `engine '<name>' declined at completion` ERROR; a decline names its cause and
blocks this gate, because every later request to that engine is declined until the plugin
library is loaded again.
Resolve the exact UED name → engine ID from the installation; a prefix or registry
listing is not dispatch attribution.

Use nontrivial inputs for quick feature breadth and bounded standard numerical depth.
Exercise required declines separately; another winning engine must not hide them. NaN or
unwritten output is a failure, not a tolerance adjustment.

These device tests grade at hipDNN's own test tolerance, which differs from the stage 7
benchmark's; [workloads.md](workloads.md) *Correctness tolerances* says which one
governs where and how to report a miss.

Extensions must select the addition explicitly. The disposable pointwise example adds
HALF/block_size=256 to ADD, preserves MUL/SUB and changes ADD's expected census from
three to four. Select HALF/256 on logical dims `{1,1,1,1}`, check the actual
`hipkernel:Pointwise` plan and arithmetic, and retain old ADD/MUL/SUB and required
multi-element/two-node declines. Its source computes one element, so neither a
default-FLOAT pass nor this smoke proves arbitrary-size coverage.

**Where an extension's explicit selection runs.** The engine-pinned bundle target
(`hip_kernel_provider_<engine>_gpu_ref_integration_tests`) runs only the bundles its
`GTEST_FILTER` matches, so it exercises an added variant only if a bundle at that shape
exists. Put the explicit-selection cases (forced knobs, exact kernel ID, independent
reference) in the engine's own device test in `hip_kernel_provider_integration_tests`,
for `hipkernel:Gfx950AttentionDense` that is
`$PROVIDER/src/integration_tests/kernel_ingestor_engine/IntegrationGpuGfx950AttentionDenseKnobs.cpp`,
or add bundles with `.support.json` claims so the pinned target selects them. That
binary's CTest entry is the shared `hip_kernel_provider_integration_tests_quick_suite`,
which runs every engine's cases, and `discover_test_targets.py` lists neither. Run the
engine's cases directly from the installed CTest root and count them:

```bash
cd "$CTEST_ROOT" && "$INSTALL/bin/hip_kernel_provider_integration_tests" \
  --gtest_filter='Quick/IntegrationGpuGfx950AttentionDenseKnob*'
```

Require the new cases by name in the output with zero failed and zero skipped, and the
same command on the baseline installation as the before count. A failure elsewhere in the
shared quick suite does not excuse or replace this count.

**Gate:** intended-engine dispatch, capable-reference numerics and complete case
accounting on `$ARCH`.

## 6. Reduce the variant selection

Every packaged engine whose selection carries a `reduction:` block runs this loop. An
explicitly untuned engine (a single candidate, or an extension retaining its approved
baseline) has none, skips it, and still needs stage 7's proof. Every feature cell keeps
its floor: its `default: true` variant plus the smallest `divides` values (e.g. tiles)
among variants sharing its other knobs, which divide every shape a larger tile divides.

1. **Build, pack and install the selection** through stages 3–5. Set `INSTALLED_KDP` to
   the installed `<slug>.kdp.json` under `$FINAL_DESCRIPTOR_ROOT`.
2. **Sweep it.** Populate `configs/reduction.sweep.yaml.example`: one arm (the selection's
   install; recount `expected_descriptors` after every reinstall), every approved corpus
   plus `ground_truth` when supplied, at least 2 `rounds`, `correctness.enabled: true`.
   Set `SWEEP_CONFIG` to its absolute path and `SWEEP_OUTPUT` to its `output_dir`, then
   run it to `SWEEP_DONE` under [workloads.md](workloads.md)'s *Installed measurement
   contract*:

   ```bash
   "$PY" "$GEN/tools/sweep.py" --config "$SWEEP_CONFIG"
   ```

3. **Check correctness first.** Apply no reduction while a correctness failure is
   uninvestigated. Only each graph's autotune winner is numerically checked.
4. **Reduce and present the proposal.** The report holds the ε-versus-instances curve,
   each variant's keep/drop reason and numerics tag, the cells with no corpus evidence,
   and proposed rules (`drop knob X`, `drop X=v`, `keep X=v only for <cells>`) with their
   saving and cost. Exit 2 is unusable or stale input. Exit 3: the sweep cannot support a
   reduction of this arm, because `summary.json` or its `expected_phases` is missing or unusable (the
   sweep did not finish), an expected timing or correctness phase of the arm has no
   record, or a timing phase ranked nothing (nothing is written), or timing phases are
   missing for some (round, corpus), or a correctness attempt failed (the report is
   written). No selection is written, so investigate or rerun the
   sweep. A single round warns
   that the noise floor is assumed (`reduction.single_round_epsilon`, default 0.05), not
   measured; with two or more rounds the floor is `reduction.drift_multiplier` (default
   2) times the measured drift. Exit 1: floor plus coverage alone exceed the budget; with
   the user's approval raise it (`reduction.aot_budget_per_arch` or `--budget`) or narrow
   cells, corpus or knobs and rerun from stage 2:

   ```bash
   "$PY" "$GEN/tools/variant_reduce.py" --selection "$CONFIG" --kdp "$INSTALLED_KDP" \
     --sweep-output "$SWEEP_OUTPUT" --out "$SCRATCH/reduced.yaml" \
     --report "$EVIDENCE/variant_reduce.md"
   ```

   A slotted engine reduces per slot and passes `--kdp` once per pack (each slot's KDPs under
   `$FINAL_DESCRIPTOR_ROOT`). `--budget` and `reduction.aot_budget_per_arch` bound each pack
   per arch. A timing phase with no records for a slot is exit 3. Rule ids are per slot, and
   the loss they report bounds each slot with the other slots at their reference picks, not
   the whole program; stage 7's full-corpus run is the program-level check. See the
   IngestorGenerator README, *Reducing a slotted engine*.

5. **Apply what the user picks.** Set `RULES` to the comma-separated rule ids the user
   chose from the report's rule table (`R` and six hex digits, derived from the rule
   text, so an id is stable while the rule's text is; a `keep X=v only for <cells>` rule
   names cells chosen with the budget's ε, so its text and id can change with
   `--budget`; a rule the sweep no longer proposes exits 2), then write and adopt that
   selection (or copy `$SCRATCH/reduced.yaml` if the user accepts the ε keep-set). The
   report gives the applied rules' combined worst gain lost and the graphs that lose
   their best kernel; above the rules' ε it exits 1 and writes no selection, so choose
   fewer rules:

   ```bash
   "$PY" "$GEN/tools/variant_reduce.py" --selection "$CONFIG" --kdp "$INSTALLED_KDP" \
     --sweep-output "$SWEEP_OUTPUT" --out "$SCRATCH/selection.rules.yaml" \
     --report "$EVIDENCE/variant_reduce.rules.md" --apply-rules "$RULES" &&
     cp "$SCRATCH/selection.rules.yaml" "$CONFIG"
   ```

6. **Repeat stages 3–6** with a fresh sweep `output_dir`, regenerating into the same
   destination with `--force`, or into a new empty one with `--ids-from <previous
   destination>/<descriptor dir>`. With ground truth, compare it every iteration; its
   report lists every row
   outside the margin, failing correctness, with no usable reference, or missing:

   ```bash
   "$PY" "$GEN/tools/ground_truth.py" compare --gt "$GT" --sweep-output "$SWEEP_OUTPUT" \
     --margin "$GT_MARGIN" --report "$EVIDENCE/ground_truth.md"
   ```

   This iteration's `compare` exits 0 whatever the comparison finds: its report is for
   review, and an outside-the-margin row is expected while the selection is still being
   reduced. It exits 2 when a ground-truth row, or the graph a sweep ran for it, no longer
   matches what `graphs` recorded; rerun `graphs` and the sweep. Stage 7 reruns it with
   `--strict` as the gate.

7. **Stop when the user accepts the instance count.** No served graph may lose coverage
   or regress beyond the chosen ε or the applied rules' reported worst gain lost (`inf`:
   a graph lost every ranked kernel), and the last iteration's stages 3–5 ran on exactly the
   selection being shipped. A `space: full` selection ships with the manifest's flip, per
   the README's *Updating the captured catalog*.

**Catalog size.** In the kernel ingestor, a cold benchmarked plan build prepares every
candidate left after knob and workspace filtering, so its cost grows with the candidate
count. Keep the catalog small enough to stay buildable and searchable; when it grows too
large, reduce it with this stage. A winner cache cannot ship with the engine: it serves
only the hipDNN build that wrote it and needs a writable `HIPDNN_CACHE_DIR`
(`HIPDNN_FORCE_BENCHMARKING` in `projects/hipdnn/docs/Environment.md`),
so users of every new build pay the cold build. Nothing in CI or the build checks
`reduction.aot_budget_per_arch`. This stage's `variant_reduce.py` and the stage 7
`generate.py --strict` dry run gate on it, as does `registry_enumerator.py --strict`, and
`generate.py` warns on every run. The budget counts kernels per pack per arch, but
build cost follows the per-graph candidate count N, so a catalog under budget can still
have a large N.

**Explicitly untuned engine.** To show what the shipped selection leaves on the table,
measure the cold heuristic against `dnn-benchmark --autotune` (fresh `--cache-dir` per
phase, the cohort rules in [workloads.md](workloads.md)) and report the gap and the
winning kernels as a finding; it is not a gate.

### Trained heuristics survive regeneration only by intent

Inventory the live engine's trained models before splicing a regenerated set. They are
the per-architecture lists under the UED's `sort_kernel_catalog` and `predict_engine`,
installed under `heuristics/<ued-id>/<role>/<arch>/<metric>/` beside the UED by
`uhd_gen promote`, plus any `predict_applicable_kernels` binding. The generator does not
produce or preserve them:

- **Every scratch identity is new.** A scratch UED carries fresh UUIDs for itself, its
  KMD, UMDs and UHD, no `revision`, and a single binding,
  `sort_kernel_catalog: {default: <native UHD>}`. It has no per-arch lists and no
  `predict_engine`.
- **A trained model is bound to the set it was measured on.** Its
  `trained_against` records the UED, KMD and matcher ids and revisions. The loader
  accepts the same id at the same major revision with a minor revision no older than the
  recorded one; anything else disables that `(role, arch, metric)` binding. The binding
  never falls back to the `default` key's model for the same metric: the engine still
  serves, and logs `… disabled: …; engine remains available with declared-order fallback`
  at ERROR. Numerical and census gates stay green through this, so they are not evidence
  that ranking survived.
- **`uhd_gen promote --remove-knob` edits the UED, not the generator config.** It drops
  the knob and bumps the UED's major revision. Regenerating from a config that still
  lists the knob, or that drops the revision, invalidates every model promoted against
  the revised UED.

For a set with trained models, choose one of these and record the choice in the handoff:

1. **Retain.** Splice per [extend.md](extend.md): keep the live UED, KMD, UMDs and every
   role-map entry, and copy only KDP or UKD additions. Remove knobs from the config's
   `engine.knobs` when `promote` removed them. Retained models remain valid only while
   KMD fields, matcher identities and revisions are unchanged; the stage-4 validator is
   the check.
2. **Retrain.** When identities, KMD fields, matchers or knobs legitimately change,
   regenerate the trained models against the final installed set with `uhd_gen
   generate`, once for every bound architecture and with `--metric` for every bound
   metric. See `projects/hipdnn/tools/uhd_gen/README.md`, **Reproducible generation**.
   Promotion changes the descriptor tree, so return to stages 4–5 before stage 7.
3. **Drop.** Remove the stale role-map entries and their `heuristics/<ued-id>/` subtree
   explicitly, and state that the engine now ranks with its `default` model or declared
   order.

A fourth outcome is that the inventory comes back empty, which is a no-op rather than a
choice. Record it anyway, with the evidence, so a reviewer can tell it apart from an
inventory nobody took. `hipkernel:Gfx950AttentionDense` is the worked example, and it
also shows why the record is dated rather than permanent. When its KDP was regenerated
for the head-count collapse its UHD declared `"adapter": "native"`, its UED bound
`sort_kernel_catalog` as `default` alone with no per-arch lists and no `predict_engine`,
and no `heuristics/<ued-id>/` subtree was installed, so that regeneration had nothing to
retain, retrain or drop.

Trained `tflops` and `time` models were promoted for `gfx950` later in the same change,
so the engine now binds a per-arch list beside `default` and carries an installed
`heuristics/<ued-id>/` subtree. The next regeneration therefore faces a real choice, and
`engine.trained_catalog_sha256` is what forces it: the fingerprint is of the catalog
those models were measured against, so a regeneration that changes the catalog fails the
generator's gate until the choice is made. An empty inventory is a fact about one moment,
not a property of the engine.

Never splice a scratch UED over a live one carrying role maps, and never edit
`trained_against` to match: it records what the model was measured against, and
rewriting it binds a model to a set it never saw.

**Gate:** a user-accepted selection with its applied rules recorded in `$EVIDENCE`, no
open correctness failure, and a revalidated installation of exactly that selection.

## 7. Final corpus proof and runtime reconciliation

Run the final installed selection through a fresh-output YAML sweep across the whole
corpus, plus `ground_truth` when supplied, with `correctness.enabled: true`, and require
the exact phase key set; stage 6 checked only each graph's winner.
[workloads.md](workloads.md)'s *Installed measurement contract* owns what each terminal
status means — `SWEEP_DONE`, `SWEEP_TIMING_ONLY`, `SWEEP_INCOMPLETE` — and what resume
does and does not make a single cohort. With ground truth, rerun stage 6's `compare` on
this output with `--strict`: exit 1 means a row is outside the margin, missing, declined
in any timing round, failing correctness or without a passing correctness verdict, so fix
it or record the user's acceptance of that row in `$EVIDENCE`. Check the budget the same
way; a dry run writes nothing. Exit 1 is a refusal or an internal failure, so read stderr:
`exceed the AOT budget and --strict is set` means a pack arch is over
`reduction.aot_budget_per_arch`. Reduce further, or record the user's approval of the
count in `$EVIDENCE`; once an approval is recorded, that exit 1 is expected:

```bash
"$PY" "$GEN/generate.py" --config "$CONFIG" --output-dir "$GENERATED" --dry-run --strict
```

**Large catalogs: plan-build measurement.** Before shipping a large catalog (stage 6's
*Catalog size*), measure the cold plan-build time on the final installed selection with
`HIPDNN_FORCE_BENCHMARKING=1`, `HIPDNN_LOG_LEVEL=info` and a fresh `HIPDNN_CACHE_DIR`.
Judge "large" by the per-graph candidate count N in the engine log line
`ingestor: engine '<name>' will benchmark N candidate(s) (M before knob filtering), ranked front <id>`
and by the measured time, not by the per-arch kernel total. That build loads about N
kpack modules (fewer where candidates share a code object, more where a multi-launch
kernel names one per launch), and they stay resident for the life of the process. Keep
the numbers in `$EVIDENCE` and summarise them on the Jira ticket. If the build is too slow
or N is too large, reduce the selection (stage 6) and repeat.

Harvest final phase results and available engine logs into the per-input outcome ledger,
then join within each corpus/phase.
[workloads.md](workloads.md)'s *Complete final runtime join* owns the ledger fields, the
join scope and every rejection rule. This is an explicit evidence review, not an
automatic matcher-reason extractor.

No tool reconciles declines against a reference library: the runtime ledger is the
evidence, and without the complete join the accounting is **incomplete**. Investigate
every unexplained decline and obtain explicit scope decisions for exclusions. Direct-load
pointwise instead uses its explicit one-element corpus, installed engine results and
independent arithmetic/reference correctness, with `exclude_tensors: none`.

No tool checks offline that every shipped variant is reachable from some corpus shape
(the retired `variant_reachability` check): `variant_reduce` reports a variant as "never
ranked" only after a GPU sweep, and `registry_enumerator.py --shapes` classifies shapes,
not shipped variants.

Report exactly the populations and statistics [workloads.md](workloads.md)'s *Required
reporting statistics* requires; timing is reported separately from the outcome
accounting.

**Gate:** zero wrong answers, complete final-runtime accounting, no missing, ambiguous,
erroneous or unexplained in-scope outcomes, every ground-truth row (when supplied) within
the margin or accepted, and no unjustified budget WARN. Changed installed artifacts
invalidate old evidence and return to stages 3–5.

**Final step: packaging probe.** The architecture probe is automatic and needs no edit:
every explicit `arch` of the bundle's KDPs/UKDs that the build does not target gets probe
`<arch>`, packing the default sample (for rocKE, each value of each varying `spec` field
once; combinations are not guaranteed). Optionally, when specific UKDs must be packed on
every PR, add a named probe,
`hkp_add_packaging_probe(ARCH <gfx> NAME <integration> UKDS <representative UKD names>)`,
to `dnn-providers/hip-kernel-provider/descriptor-packaging/probes/probes.cmake`. Configure
with `-DHIPKERNELPROVIDER_ENABLE_PACKAGING_PROBES=ON` and a `GPU_TARGETS` that excludes the
bundle's architecture, check the configure STATUS lines `hkp: automatic probe arches:
[...]` (the architecture is listed) and `hkp: probe <arch>: ... (<n> UKD(s) for <arch>)`,
build (`cmake --build <build> --target hkp_packaging_probes`), and run
`ctest --test-dir <build> -R '^hkp-probe-' --no-tests=error`; every `hkp-probe-*` entry must
pass. See "Packaging probes" in the descriptor-packaging README.

## Slotted engines (RFC 0021)

A slotted engine selects one kernel per slot, in slot order, on one stream: UED → slots →
KDPs → UKDs. Each slot has its own KMD, packs, knobs, optional ranker and winner records.
Kernels whose choices depend on each other belong in **one** slot, launched by that slot's
dispatch handler. A UED that carries `operations` is version `1.2`, a slotted one included;
otherwise slot-bearing UED files are `1.1`. Slot-bearing KDP and UHD files are `1.1`, and a
UKD is `1.1` only when it carries `sources` (slotted or not); every other file stays `1.0`.

- **Authoring.** Config keys and refusals (`engine.shared_workspace`, `slots[]`, a `slot` on
  every pack): the IngestorGenerator README ("Slotted engines"). A slot name matches
  `^[a-z][a-z0-9_]*$` and is never `global`; a slot without a ranker orders its catalog by
  priority, then id. `shared_workspace` without `slots` is a config error.
- **Shared workspace** (RFC 0021 §6). The native graph match publishes the `shared_workspace`
  token, `ws.scratch_offset` and one `ws.<name>.offset` per shared object; catalog build
  declines the engine on a malformed token. Handlers get the **unshifted** workspace base,
  read the offset tokens in `prepare()`, and add them at `launch()`. The `ws.` root is
  reserved: never a ranker feature, a `problem_features` entry or a training column. A slotted
  kernel's `workspaceBytes` is its scratch only: the plan's workspace is the aligned shared
  region plus the largest scratch, a null workspace is rejected when that is non-zero, and
  `global.workspace_size_limit` applies to the total.
- **Validation (stage 4).** `hipdnn_validate_descriptors` checks each slot's ranker against
  that slot's own KMD, knobs and packs, and reports it in `model_checks` with its `slot`;
  see its fixtures' README for each refusal. A slot with no loadable pack only warns:
  the engine stays registered and declines every graph.
- **Knobs and candidates.** A knob on slot `s` is `s.<field>` and filters that slot only; a
  setting that empties the slot is rejected, naming the knob. Enumeration lists the product
  of the slot catalogs, named `prep=<id>|dkdv=<id>|dq=<id>`.
- **Benchmarking and winner records.** With `global.benchmarking` on, `SlotProgramBenchmark`
  times a reference program, each other kernel against it, then the winners program, and
  writes per-slot records plus one `program` record to `winners.jsonl` v3 (RFC 0021 §7, §10).
  A covered slot is skipped; under a knob filter or workspace limit nothing is recorded. A
  program record is valid on read only if every kernel it names is in the current catalogs,
  equals the slot winner, and that slot's record covers its whole catalog.
- **Predictions and heuristics.** A configuration-kind `getPrediction` evaluated through
  `predictConfiguration` is `UNAVAILABLE` unless a valid program record exists; the
  engine-level estimate comes from the engine-level model and needs no program record. Slot
  rankers train per slot with `uhd_gen` (README,
  "Slotted engines") and install under `heuristics/<ued-id>/<slot>/sort_kernel_catalog/<arch>/`.
  Adding, removing, renaming or reordering slots is a breaking engine revision: knob ids and
  record keys change, and trained models and winner records no longer apply.

## 8. Handoff

Report [SKILL.md](SKILL.md)'s completion evidence and exact limitations. Keep experiment
copies and probes disposable and retain their inputs/results in the evidence directory
defined under **Paths and interpreters**. For blocked work, name the last completed
stage and missing prerequisite; do not substitute a proposed command or queued job for proof.

Record every checkpoint answer, the build and sweep plan approval and the applied
reduction rules; cite the local ground-truth report instead of quoting owner numbers.

Open the handoff with a scope/proof cover sheet that binds each claim to the reports
proving it:

- **Source.** The exact commit SHA. For an uncommitted candidate, add a fingerprint of
  its dirty state, for example digests of the diff against `HEAD` and of every untracked
  input.
- **Engine and scope.** The installed engine ID (`$ENGINE`) and the families and
  architectures the claims cover.
- **Catalog and artifact.** The digest of the descriptor catalog the claims are about,
  and separately the `sha256sum` of each tested artifact (packed archive, installed
  plugin). The catalog digest is the sha256 of the `sha256sum` lines
  (`<sha256>  ./<relative path>`) of every `*.json` under the compared root, in byte
  order of path. The recipe exits non-zero and prints no digest when the root is missing
  or holds no `*.kdp.json`:

  ```bash
  CATALOG_ROOT=/absolute/path/to/compared-descriptor-root
  (
    set -euo pipefail
    cd "$CATALOG_ROOT"
    [ -n "$(find . -name '*.kdp.json' -type f -print -quit)" ] ||
      { echo "no *.kdp.json under $CATALOG_ROOT" >&2; exit 1; }
    lines=$(find . -name '*.json' -type f -print0 | LC_ALL=C sort -z | xargs -0r sha256sum)
    printf '%s\n' "$lines" | sha256sum
  )
  ```
- **Evidence.** Links to the tools' unedited reports and logs; every count is derived
  from them, never retyped into a hand-maintained table.
- **Proof rung per claim.** Constructed/static, compiled, loaded/censused or GPU-served:
  the rung the linked evidence observed for that claim. A rung not run is written as not
  run; a missing report is missing, not implied by a lower or older one.
- **Outcome accounting.** Served, skipped and declined counts taken from the reports,
  with each intentional decline named as intentional.

No tool records a report's source revision or dirty-state fingerprint, or its catalog
digest in this format; record them beside the report in the evidence directory when it is
produced. A report is current proof only when its source, engine, catalog digest,
families/arches and artifact digest match the current candidate; otherwise it is
historical, cited as such and never as proof of the current catalog.
