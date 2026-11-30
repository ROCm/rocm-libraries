# Adding Tests and Updating Claims

This page shows how to add coverage to the cross-provider suite. It also shows
how to keep the metadata, support claims, golden data and engine config
consistent with that coverage. The [index](README.md#terms) defines terms such
as *cell*, *lane* and *oracle*.

- [File Formats](file-formats.md) describes the files that this page changes.
- [Running the Tests](running-tests.md) shows how to run what you added and
  how to read the result.

Run commands from the repository root. The superbuild is in `build/`.

## Pick the mechanism first

| | **Bundle** (default) | **C++ integration test** (special cases) |
|---|---|---|
| What it is | Graph JSON (single graph or sweep), metadata, a support sidecar, optional golden tensors | `buildGraph()` plus `INSTANTIATE_TEST_SUITE_P` |
| Add a case | Run a tool; no compile | Write C++, recompile |
| Built and run by default | yes | only listed files — see [the CMake rule](#c-tests-the-cmake-rule) |
| Use for | "does this graph run on this engine and match a reference" | anything else: error paths, API contracts, serialization round-trips, determinism, benchmarking knobs |

**New graph-verification coverage must be a bundle.** If a proposed C++ test is
really "build graph X, run it, compare", make it a bundle instead.

Ops with a per-op plan are written by their generator; edit the plan, not the
bundle ([test-plans/README.md](test-plans/README.md)).

Then pick the bundle kind:

- **Sweep** — the same topology across several shapes, dtypes or layouts. This
  is the common case. A new shape is one more case, not a new directory.
- **Single graph** — exactly one concrete graph with nothing to vary, a graph
  that you want to keep byte-for-byte, or cases whose *structure* differs (a
  sweep can vary values, not node count or wiring).

If you are not sure, `import_graph.py` decides. It appends to a sweep whose
skeleton matches. If no sweep matches, it creates a new one.

A bundle of any kind is complete only when it has all three required parts
([formats](file-formats.md#map)):

1. **The graph** — `{Name}.json`, or `graph.template.json` plus a `sweep.json` case.
2. **Metadata** — `{Name}.meta.json`, or `cases[].metadata` on every sweep case,
   with `format_version`, `generator` and `reference_source`.
3. **A support-claim sidecar** — `{Name}.support.json`, or the sweep's
   `support.json` — even if it claims nothing yet.

Golden data is the only optional part. An expected-rejection bundle is the
exception: it has no support claim and no golden data
([details](#add-an-expected-rejection-bundle)).

## End to end: a bundle for a new op

This is the whole path, in order. Each step links to its details.

1. **Get graph JSON.** Capture it from an existing C++ graph test. If the op
   has no test, first write a parameterized C++ graph test, then capture it.
   To take a graph from any running application, set `HIPDNN_LOG_GRAPH_DIR` to
   a directory. Each graph that is finalized is written there as
   `graph_<id>.json`
   ([details](../../../projects/hipdnn/docs/Environment.md#hipdnn_log_graph_dir)).
   See [A brand-new sweep](#a-brand-new-sweep).
2. **Import it** with `import_graph.py`
   ([details](#from-a-graph-you-already-have)). This writes the graph, the case
   metadata and an empty `support.json`, and prints the GTest name.
3. **Check the oracle.** If no reference executor supports the op, decide
   between golden data and a lower `enforcement_level`
   ([details](#when-no-reference-executor-supports-the-op)).
4. **Re-run CMake**, so the build's copy of the bundle tree gets the new
   files ([why](running-tests.md#the-build-reads-a-copy-of-the-bundles)).
5. **Run the lane** for each engine that you can run. Make the output visible
   (`ctest ... -V`, or the check target). Read both summaries.
6. **Record claims** for the engines that accept the graph
   ([details](#record-claims-with---write-support-claims)). Then re-run CMake
   and the lane to confirm the claims.
7. **Verify and commit** — run the checklist in
   [Before you open the PR](#before-you-open-the-pr).

## Add a bundle

### From a graph you already have

```bash
python3 dnn-providers/integration-tests/migration-scripts/import_graph.py \
    --graph new_conv.json \
    --bundle-dir dnn-providers/integration-tests/integration-test-bundles \
    --tier quick \
    --meta reference_source="where this graph came from"
```

The tool hashes the skeleton of the graph. Then it does one of these:

1. **Exact duplicate** (same graph, seed and inputs) → prints `DUPLICATE` and
   writes nothing. `--strict` makes that exit non-zero. `--force` appends anyway.
2. **New case for an existing topology** → appends one case to that sweep's
   `sweep.json` and leaves every existing case untouched. If no matching sweep
   is in `--tier`, it appends to a match in another tier. The printed path and
   GTest name show where the case went.
3. **New topology** → creates a new sweep directory under `{tier}/{Op}/`. It
   never writes into a directory that already holds a sweep. If the preferred
   name is taken, it uses the next free `Variant2`, `Variant3`, ….

In all cases the tool:

- prints the case id and the GTest name that the harness registers
  (`gtest name: quick_Relu_Nchw.2_3_4_5_fp32_nchw`);
- sets `generator` to `import_graph.py`, unless the capture sidecar or
  `--meta generator=…` sets one;
- warns if there is no `reference_source`;
- creates an empty `support.json` in the sweep directory if it has none. It
  never changes an existing `support.json`.

Other flags: `--seed`, `--meta key=value` (repeatable), `--dry-run`. `seed`,
`format_version`, `minimum_vram_mb` and `inputs` parse as JSON, so
`--meta seed=42` is the number 42; NaN and Infinity are refused. Any other key
is stored as the string given.

Afterwards, review `git status` and `git diff`. Expect one new case, or one new
directory with three files.

### From an existing C++ graph test

Capture its graphs, then import each one. Capture needs a build with
`-DBUILD_CPP_GRAPH_TESTS=ON`. Without it, the C++ graph tests are not
compiled.

```bash
build/bin/hipdnn_integration_tests --capture-bundles /tmp/captured \
    --gtest_filter='Smoke/IntegrationGpuMoeGroupedMatmulFp16.Correctness/*'

find /tmp/captured -name '*.json' ! -name '*.meta.json' | while read -r graph; do
    python3 dnn-providers/integration-tests/migration-scripts/import_graph.py \
        --graph "$graph" \
        --bundle-dir dnn-providers/integration-tests/integration-test-bundles
done
```

Capture writes `{suite}/{case}/{case}.json` and a `.meta.json` beside each
graph. The suite name keeps its `/` (`Full/IntegrationGpu…`). The files are
therefore one directory deeper than expected, so the example uses `find`.

`import_graph.py` reads the `.meta.json` beside the graph and uses it as the
case metadata, as `place_bundles.py` does, so no `--seed`, `--meta` or `--tier`
flags are needed:

- the seed and `inputs` fill specs carry over, so the case reproduces the
  inputs of the C++ test;
- `reference_source` is `c++ integration suite: <Suite>.<Case>`, derived from
  the sidecar's `operation` and the capture path;
- the suite prefix picks the tier: `Smoke/` → `quick`, `Full/` → `full`,
  `Standard/` → `standard`, `Comprehensive/` → `comprehensive`, anything else
  → `quick`.

A `--seed`, `--meta` or `--tier` value that contradicts the sidecar is applied
but prints a `WARN` naming both values; `--strict` makes it an error. A sidecar
that exists but is unusable (bad JSON, not an object, an `inputs` key that is
not a tensor UID, an `operation` that is not a non-empty string) fails the
import, with or without `--strict`. A graph with no sidecar lands in `--tier`
(default `quick`). After each printed test runs and passes as a bundle, delete
the C++ registration.
[`migration-scripts/README.md`](../migration-scripts/README.md) describes the
bulk pipeline and its byte-level verification.

### A brand-new sweep

No tool generates the case matrix of a sweep from a list of shapes. Cases are
not written by hand. Use a round trip through C++:

1. Write the matrix as a parameterized C++ graph test in
   `src/integration-tests/<op>/`. Follow an existing test (for example
   `src/integration-tests/rmsnorm/IntegrationGpuRMSNorm.cpp`). Register it
   with `add_cpp_graph_test_sources()` in the `CMakeLists.txt` of that
   directory.
2. Build with `-DBUILD_CPP_GRAPH_TESTS=ON`. Run the test until it passes.
3. Capture and import it as above.
4. Delete the C++ test once the bundle cases run and pass.

### When no reference executor supports the op

The harness checks the output of an engine only if an oracle exists
([Verification modes](running-tests.md#verification-modes)).
`src/harness/reference-validation/ReferenceOpCoverage.hpp` lists the ops that
each reference executor must handle. If your op is not in that list, the bundle
**fails** with an `Unverifiable: … tried: …` message, and it appears in
`UNVERIFIABLE BUNDLES`: an engine whose output nothing checks is untested. Do
one of these:

- **add golden data** produced by an independent implementation (see
  [Golden data with DVC](#golden-data-with-dvc)), or
- **add the op to a reference executor**. Then search the bundle metadata
  (`*.meta.json`, `cases[].metadata`) for the matching `no_cpu_reference` or
  `no_gpu_reference` flag, and try removing it for the ops and shapes the
  executor now handles ([Disable a reference for a bundle](#disable-a-reference-for-a-bundle)), or
- **set `enforcement_level`** in the metadata to `applicability` (the engine
  accepts the graph) or `buildable` (its plans compile), so that the bundle
  claims only what the harness can check today, or
- **quarantine the bundle** until one of the above lands: exclude it in the
  provider's `test_categories_integration.yaml` with a comment that says why.

### Freeze a fuzz finding

A [fuzz run](running-tests.md#gauntlet-fuzz-runs) writes `failures/<case>/` for each
`WRONG` and `CRASH`. The folder is outside the bundle root, so later batches never
reload it. It holds a graph whose tensor UIDs are already in canonical (by-name) order,
so an import does not renumber tensors and so does not change their per-tensor input
seeds. Import it with `import_graph.py`, which finds the sweep with the same skeleton
and appends the case, or reports a duplicate:

```bash
FAIL=<work-dir>/failures/<case>
python3 dnn-providers/integration-tests/migration-scripts/import_graph.py \
    --graph $FAIL/<case>.json \
    --bundle-dir dnn-providers/integration-tests/integration-test-bundles \
    --tier quick     # or the tier that fits the cost
```

`<case>.meta.json` next to the graph carries the data seed and `purpose: regression`,
so the case replays with the same inputs. Check `$FAIL/replay.txt` for the fill path:
a failure seen with device-filled inputs reproduces bit for bit only on the same path
(`HIPDNN_TEST_HOST_INPUT_FILL=1` forces the host fill). Then run the new case with
`--gtest_filter`, record the engine's decline or fix in the usual way, and keep the
fuzz finding's `repro.json` in the issue that reports the defect.

When the run used `--shrink`, the finding also has `failures/<case>/shrunk/`. Freeze that graph
rather than the original: it fails the same way (same outcome class) with the simplest axis
values the shrink found, so the checked-in case is small and its cause is easier to read. Use
`$FAIL/shrunk/<case>.json` in the command above; its `<case>.meta.json` sits next to it, and
`shrunk/axes.json` lists what changed. Keep the original when `axes_changed` is empty (the
two are then the same sample). The shrunk case is graded under the GTest name its `replay.sh`
shows, so check that name against the engine TOML's tolerance and skip globs before freezing a
case whose `dtype` changed.

The finding keeps the alignment it failed at. A space's `alignment` axis writes a
`tensor_patches` entry into the sweep row, and the failure's graph has that alignment
baked in. `import_graph.py` compares each tensor's `alignment` with the template's and
emits a `tensor_patches` entry (`{"uid": N, "set": {"alignment": A}}`) on the new case for
every tensor that differs, so the frozen case declares the same alignment as the
finding. A graph that matches an existing case with its patches applied, and has the same
seed and `inputs`, is reported as a duplicate. `<case>.meta.json` also carries the case's
`inputs` recipes, `validator`, `placement` and `placement_uid`, with the uids remapped
together with the graph, and `import_graph.py` copies them into the new case, so the
frozen case replays the same input values, grading and pointer placement
([formats](file-formats.md#metadata-sidecar--namemetajson)). A finding from an `under`
placement keeps `placement: "under"`, so the frozen case still expects `BAD_PARAM` and
fails until the backend rejects that pointer.

A finding from a space that switches a feature on per sample (an extra output tensor wired
into the node, a node flag) keeps that too. `import_graph.py` diffs the finding's graph
against the template's expansion and writes what differs onto the new case:
[`add_tensors`](file-formats.md#add_tensors-and-node_patches) for the tensors only the
graph has, `node_patches` for node values that changed (`set`) or keys the graph dropped
(`remove`), and `tensor_patches` for alignment, as above. When no sweep has the finding's
skeleton, a graph that has every tensor and node of one sweep's template and only adds
tensors is appended to that sweep, with the uids the case values address (matched by tensor
name). Otherwise it creates a template of its own. A difference the fields cannot say, such
as a node key the template lacks (`set` never inserts a key), fails the import round trip
and writes nothing. Either way the new case builds the graph that failed, and importing it
again is reported as a duplicate.

### Add a domain, alignment or placement axis to a space

A space (`gauntlet/spaces/<Op>[.<Name>].space.json`) renders one sweep case per sample
from its axes. The input-value, alignment and placement axes touch only the case's
`metadata` and `tensor_patches`, never the graph topology, so each is a few lines of
the space. Copy `RMSNorm.space.json`, `ResampleFwd.space.json` or `Matmul.Align.space.json` as a
model; the axes are documented in
[Gauntlet fuzz runs](running-tests.md#gauntlet-fuzz-runs).

| Step | In the space |
|---|---|
| Declare the axis | `"axes"`: `"domain": {"values": ["default", "narrow", ..., "nan", "inf"]}`, `"alignment": {"values": [1, 2, 4, ..., 256]}`, `"placement": {"values": ["default", "exact", "under"]}`. Use these names: the summary's `axis_outcomes` counts outcomes for every axis that lists `values`, so these three appear by name there next to the feature axes. |
| Mark it `late` if seeds exist | Add `"late": true` to an axis you add to a space whose `--seed` runs you want to keep reproducing: a `late` axis draws from its own stream, so the earlier axes keep their draws (a new axis in the shared stream shifts every later draw, retries included). Late axes must come last: a non-late axis after a late one is a load error. |
| Derive the recipe | `"derive"`: one expression per recipe field, selecting from the axis, for example `"dom_kind": "'fixed' if domain == 'constant' else ('special' if domain in ['nan', 'inf'] else ...)"`, `dom_lo`, `dom_hi`, `dom_value`, `dom_scale`, `dom_special`, `dom_fraction`, and `"dom_validator": "'match_nonfinite' if domain in ['nan', 'inf'] else 'default'"`. |
| Render the fills | `case.metadata.inputs`: `"<uid>": {"kind": "${dom_kind}", "lo": "${dom_lo}", "hi": "${dom_hi}", "value": "${dom_value}", "scale": "${dom_scale}", "special": "${dom_special}", "fraction": "${dom_fraction}"}`. Render every field for every kind: fields a kind does not read are ignored, so one expression picks the kind. Keep the non-finite out of an operand that spreads it over many outputs (put `nan`/`inf` on a tensor each output element meets elementwise, as the spaces do) and say why in `description`. Set `"validator": "${dom_validator}"` beside it. |
| Declare the alignment, or patch a tensor | `case.tensor_patches`: `{"uid": N, "set": {"alignment": "${alignment}"}}` for each device tensor. `set` may also name `value` and `value_type` (a by-value literal such as an epsilon), `is_runtime_pass_by_value`, `data_type`, `dims`, `strides`, `virtual`, `name` and the two ragged keys, and `remove` the optional keys; a misspelt key is a load error. `uid` and every `set` value may be `${expr}` strings; a rendered uid must be an integer and each value of its key's type (the alignment an integer of at least 1). A tensor without a patch keeps the template's value (an epsilon, a by-value tensor). |
| Place the pointers | `case.metadata`: `"placement": "${eff_placement}"` and `"placement_uid": N`, with `"eff_placement": "'exact' if placement == 'under' and alignment < 2 else placement"` in `derive` (an `under` placement needs an alignment of at least 2 to be below). `N` is the data operand whose pointer is misaligned; it must be a device buffer of the run, or the case is `UNEXERCISED`. |

| Switch a feature on per sample | `case.add_tensors`: literal tensor objects (an integer `uid`), and `case.node_patches`: `{"node", "section", "set", "remove"}` entries, as in [file-formats](file-formats.md#add_tensors-and-node_patches). Any value may be a `${expr}` string, and an entry may carry `"when": "${expr}"`: it is kept when the expression is true and dropped when false, and the `when` key never reaches the sweep row. A node patch `set` only overwrites keys the node's section already has; read the template for the section (`attributes` for SDPA forward, `parameters` for SDPA backward). A rendered row that is malformed, or that holds a `${` anywhere in these two keys, is an error naming the space. A flat key of the node itself (`padding_mode`) or a graph-level field (`compute_data_type`, `io_data_type`) is no section: set it through the template's `${case...}` placeholder, see [file-formats](file-formats.md#graphtemplatejson). `case.tensor_patches` also sets or removes tensor fields (see the row above). |

`case.metadata` must not set the driver-owned keys `format_version`, `generator`, `seed`
or `notes` (a load error). Every error in a space names the space.

Then:

1. List the new space's operands in the tables of
   `gauntlet/test_gauntlet.py` (`PRIMARY_OPERANDS`, `POISONED_OPERANDS`,
   `PLACEMENT_OPERAND`); `test_every_shipped_space_has_its_operands_listed` fails until
   each shipped space has an entry.
2. Run the driver's tests (`python -m pytest -q -p no:cacheprovider dnn-providers/integration-tests/gauntlet/test_gauntlet.py`; they need no GPU), then a short fuzz run with
   `--filter '^<Op>/<Name>$' --samples 16`, and read the
   [placement probe results](running-tests.md#reading-an-alignment-or-placement-probe).

### Disable a reference for a bundle

Set `no_cpu_reference` or `no_gpu_reference` to `true` in the metadata of the
bundle (`{Name}.meta.json`, or `cases[].metadata` of a sweep case) when that
reference executor is known to be wrong for the bundle, or too slow to run on
it. The harness never uses a disabled reference as an oracle
([format](file-formats.md#disabling-a-reference-oracle--no_cpu_reference-and-no_gpu_reference)).

```json
{ "format_version": 1, "generator": "…", "reference_source": "…", "no_cpu_reference": true }
```

- **Record why in `notes`.** Put the reason the reference is disabled (wrong
  result, too slow, op or shape it does not support) in the `notes` metadata
  field, so a later reader can tell whether it still applies.
- **Remove the flag once the reference supports the bundle.** A disabled
  reference never runs the bundle, so nothing notices when it gains the op or
  shape. When you add an op or shape to a reference executor, search the bundle
  metadata for the flag and try removing it.
- **Disabling both requires golden data.** Add it first
  ([Golden data with DVC](#golden-data-with-dvc)). A bundle with both flags and
  no declared golden data fails to load. `verify_golden_bundles.py` reports it
  as an error.
- **A known gap is a different tool.** `knownReferenceGaps()`
  (`ReferenceOpCoverage.cpp`) records an op that a reference executor cannot
  handle. If a bundle has the flag for a lane and a gap entry for the same
  lane, `hipdnn_golden_data_tests` fails that lane's test and names both. Delete
  the gap entry.
- **What a run prints.** In `auto` mode, a disabled reference appears in the
  failure message as `(disabled by bundle metadata)`. With
  `--verification-mode=cpu|gpu` for a disabled reference, the test skips. With
  both references disabled and the golden data not pulled, the test skips with
  `golden data not pulled; bundle disables both references`. In
  `hipdnn_golden_data_tests`, the disabled lane registers a skip test that names
  the flag. See [Bundle-disabled references](running-tests.md#bundle-disabled-references).

### Add an expected-rejection bundle

Use this to prove that an engine **rejects** a graph that is invalid on purpose.
The test is never executed or compared
([format](file-formats.md#expected-rejection-bundles)).

1. **Choose one engine-visible invalid property.** The graph must load and
   deserialize, and the engine must see the problem. Example: hipBLASLt
   refuses a Matmul whose batch dimensions are neither equal, nor 1 on one
   side, nor broadcast-compatible (they are invalid per the Matmul contract too),
   so change the batch dimension of one input. A property that the JSON or the graph schema cannot even load is not
   engine-visible: it is a red `Failed to load expected_rejection bundle …` test.
2. **Derive it from a claimed valid case.** Copy the graph of a case that an
   engine claims (here a hipBLASLt-claimed `quick/Matmul/Default` case) and
   change only that property. The valid twin is the **positive control**: it
   passes in the same lane, so the rejection comes from your change.
3. **Place it** at
   `integration-test-bundles/<tier>/<Op>/<Layout>/<DataType>/<Name>/<Name>.json`:
   six path segments under the bundle root, as `verify_golden_bundles.py`
   expects. Example:
   `integration-test-bundles/quick/Matmul/ncl/fp32/ExpectedRejectionMatmulBatchMismatch/ExpectedRejectionMatmulBatchMismatch.json`.
4. **Write `<Name>.meta.json`** with `format_version`, `generator` and
   `reference_source` (the verifier requires both as non-empty strings) and
   `expected_rejection: true`:

   ```json
   { "format_version": 1, "generator": "hand-authored", "reference_source": "none: expected_rejection bundle (never executed)", "expected_rejection": true }
   ```

5. **Add no sidecar and no golden data.** Do not hand-add a claim for the
   bundle. A claim that names it fails the C++ test and
   `verify_support_claims.py`. A `--write-support-claims` run skips it and writes
   no claim. Golden data next to it is a load error.
6. **Re-run CMake, then run the lane pinned to the engine** (an unpinned run
   skips with `expected_rejection requires --test-engine`):

   ```bash
   build/bin/hipdnn_integration_tests --test-article <plugin> --test-engine HIPBLASLT_ENGINE \
       --test-config dnn-providers/hipblaslt-provider/config/HIPBLASLT_ENGINE.toml \
       --gtest_filter='quick_Matmul_ncl_fp32_ExpectedRejectionMatmulBatchMismatch.*'
   ```

   The test prints `[ VERIFIER ] rejected(<stage>): <path>`. For this example
   hipBLASLt drops the graph from its ranked list (`ranked_list`). Lanes whose
   engine has no Matmul support, such as MIOpen and hip-kernel, reject vacuously at
   `ranked_list`.
7. **Run the verifiers** on the bundle directory
   ([Check the data itself](#check-the-data-itself)), and
   `python dnn-providers/integration-tests/scripts/verify_support_claims.py`.

What a failure means:

| Failure | Meaning |
|---|---|
| `Engine X accepted expected-rejection bundle …` | X ranked the graph and built its plans. The chosen property is not one that X rejects, or X now accepts it. |
| `expected-rejection bundle never reached an engine` | The graph failed `from_binary`. The invalidity is schema-level. Choose an engine-visible property. |
| `Failed to load expected_rejection bundle …` | The JSON or graph does not load, or the metadata is malformed (a non-boolean `expected_rejection`, golden data declared next to it). |
| A claim error | A sidecar claims the bundle. Remove the claim. |

### Finding existing cases

```bash
python3 dnn-providers/integration-tests/migration-scripts/find_case.py --op Batchnorm
python3 dnn-providers/integration-tests/migration-scripts/find_case.py --id f446b9 --detail   # includes the --gtest_filter
```

[`migration-scripts/README.md`](../migration-scripts/README.md) describes more
queries (`--dtype`, `--layout`, `--input`, `--shape`).

### Choosing a tier

Put the bundle in the cheapest tier that still finds the failures that the
bundle is meant to find. `quick` runs in the PR tier of every provider lane, so
put large shapes in `standard` or higher. The directory *is* the tier.
[Test tiers](running-tests.md#test-tiers) shows what each tier runs.

## Golden data with DVC

### Golden data is optional

A bundle with no golden data is still a full test: the harness compares its
output with the GPU or CPU reference executor. Add golden data if you want the
stricter golden comparison, or if no reference executor can run the op.

Run DVC commands from the repository root. Reads are anonymous. `dvc push`
needs AWS credentials. After any pull, re-run CMake so that the build's copy
has the data.

```bash
dvc pull                                                                           # everything
dvc pull -R dnn-providers/integration-tests/integration-test-bundles/quick/SdpaFwd # one op
```

### Add golden data to a single-graph bundle

```bash
BUNDLE=dnn-providers/integration-tests/integration-test-bundles/quick/ConvFwd/nhwc/fp16/resnet50_layer3

# 1. Put resnet50_layer3.json, resnet50_layer3.meta.json, resnet50_layer3.support.json
#    (empty if nothing is claimed yet) and resnet50_layer3.tensor<uid>.bin in $BUNDLE.
# 2. Write one pointer listing every .bin. New hipDNN ops route to the golden-data remote.
{ echo "outs:"; for f in "$BUNDLE"/*.tensor*.bin; do
    echo "- path: $(basename "$f")"; echo "  remote: golden-data"; done; } \
    > "$BUNDLE/resnet50_layer3.tensors.dvc"
# 3. Let DVC fill in hashes and cache the data.
dvc commit -f "$BUNDLE/resnet50_layer3.tensors.dvc"
# 4. Commit everything except the .bin files, then upload the data.
git add "$BUNDLE/resnet50_layer3.json" "$BUNDLE/resnet50_layer3.meta.json" \
        "$BUNDLE/resnet50_layer3.support.json" "$BUNDLE/resnet50_layer3.tensors.dvc"
git commit -m "Add ConvFwd resnet50_layer3 bundle"
dvc push -r golden-data
```

`dvc push` uploads from the local **cache**, not the working tree. Always run
`dvc commit` first. If you do not, the push silently skips the new files.
Legacy ops whose pointers have no `remote:` key use the default `storage`
remote (`dvc push` with no `-r`).

### Add golden data to a sweep case

Put the files in `golden/{CaseId}/` (`tensor<uid>.bin` and a `tensors.dvc`
pointer written as above). Then add `"golden": {"path":
"golden/{CaseId}/tensors.dvc"}` to that case in `sweep.json`. You can edit the
fields of an existing case by hand.

### Update or remove golden data

- **Update:** overwrite the `.bin` files. If the set of files changed,
  re-author the `outs:` list of the pointer first. Run `dvc commit -f` on the
  pointer, commit the pointer, then run `dvc push`.
- **Remove a bundle:** run `dvc remove` on its pointer, delete the directory,
  and commit.
- **Roll back:** revert the pointer in git. Then `dvc pull` gets the old data.
  The old data stays in S3 by content hash.

### Generated bundles

A generator, not a capture, produces some ops. Examples are
`integration-test-bundles/quick/SdpaFwd/generate_golden_data.sh` and the
generators in `reference-data-scripts/`. Regenerate, then run:

```bash
dvc commit -f -R <op dirs>
dvc push -r golden-data -R <op dirs>
git add <op dirs>          # .json, .meta.json, .support.json, .tensors.dvc — .bin is ignored
```

`dvc commit` keeps the existing `remote:` key of each pointer. If a generator
does not write a support sidecar, you must write it.

### Check the data itself

```bash
python dnn-providers/integration-tests/reference-data-scripts/verify_golden_bundles.py \
    --require-data <each bundle or sweep directory you added or changed>
build/bin/hipdnn_golden_data_tests --reference cpu
```

The first command checks graph JSON, metadata (including the required
`generator` and `reference_source`), tensor sizes, and NaN/Inf in outputs.
`--require-data` makes a pointer whose `.bin` was not pulled an error instead
of a warning. The second command recomputes each golden bundle with a reference
executor and compares the results.

Pass the directories that you changed. Do not pass the whole
`integration-test-bundles/` tree, because the tree does not pass today. There
are two reasons:

- The verifier expects exactly `{tier}/{Op}/{Layout}/{DataType}/{Name}/{Name}.json`.
  The SDPA single-graph bundles either carry an extra variant directory
  (`…/hd128_nomask_batch/Gqa/Gqa.json`) or sit one level up
  (`…/hd128_causal_mha/Prefill.json`). The verifier reports them as
  `graph files must be named <BundleName>/<BundleName>.json`.
- Many older sweeps lack `generator` or `reference_source` in their case
  metadata.

Your bundles must add no errors of their own.

### DVC troubleshooting

| Symptom | Fix |
|---|---|
| `dvc push` auth error | Run `aws sts get-caller-identity`. Writes need AWS credentials. Reads do not. |
| A `.dvc` pointer exists but no `.bin` on disk | `dvc pull path/to/Name.tensors.dvc` |
| A `.bin` was committed to git by accident | Run `git rm --cached` on it, then run `dvc commit -f` on its pointer. |
| Tensor files were added or removed | Re-author the `outs:` list of the pointer, then run `dvc commit -f` on it. |
| Tests do not see new data | Re-run CMake. Then run `dvc status` to check for drift between pointers and the cache. |

## Updating support claims

Support-claim sidecars ([format](file-formats.md#support-claim-sidecars--namesupportjson-and-supportjson))
record which engines accept which graphs on which arch and platform. They are
**written by the harness, reviewed by people**.

### When to update them

| Trigger | Action |
|---|---|
| A run's `SUPPORT CLAIM SUMMARY` lists entries under **`unclaimed_support`** | The engine accepts graphs that nobody has claimed. Record them. This is the main trigger. It never fails a run, so look for it. |
| You added bundles | Record claims for the engines and archs that you can run. If no engine accepts the graph, keep the [empty sidecar](#when-no-engine-accepts-the-graph-yet). |
| `verdicts` all zero while `unenforced.no_applicable_claim` > 0 | This arch/platform has no claims yet (typical on a bring-up ASIC). Record them. |
| `claim_failures` → `CLAIM_BROKEN`, and dropping the support is **intended** | [Retract the claim](#retract-a-claim). Otherwise fix the engine. |
| `failed_in_use` | A claimed cell the engine gets wrong. Fix the engine, or retract the claim until it is fixed. |

Only bundles that already have a sidecar can report `unclaimed_support`. A
bundle with no sidecar reports nothing.

An `unclaimed_support` entry names the bundle and the sweep cases. The `run`
block of the summary names the engine, arch and platform where the entry was seen:

```json
"run": { "arch": "gfx942", "engine": "MIOPEN_ENGINE", "platform": "linux" },
"unclaimed_support": [
  { "bundle": "integration-test-bundles/quick/ConvFwd/sweep.json",
    "cases": ["case_a", "case_b"], "reached": "verified", "required": "verified" }
]
```

Check `reached` before you claim. If `reached` equals `required`, the run
verified the result. If `reached` is below `required`, the engine accepts the
graph but nothing checked its output. The writer below claims it anyway, so
decide first if you want it claimed.

### Record claims with `--write-support-claims`

Run this on a machine with the arch and platform that you want to claim:

```bash
build/bin/hipdnn_integration_tests \
    --test-article <path to the provider plugin> \
    --test-engine  MIOPEN_ENGINE \
    --test-config  dnn-providers/miopen-provider/config/MIOPEN_ENGINE.toml \
    --golden-data-dir dnn-providers/integration-tests/integration-test-bundles \
    --gtest_filter='quick_*:standard_*:comprehensive_*:full_*' \
    --write-support-claims
```

- **Point `--golden-data-dir` at the source tree.** The writer edits sidecars in
  place. The next configure overwrites the copy in the build.
- **Pass `--test-engine`.** Without it, the writer records every engine in the
  plugin (hip-kernel-provider has two).
- **Pass the `--test-config` of the engine**, as the lane does. Cases that the
  TOML skips do not reach observation, so you do not claim what the lane never
  runs.
- **Filter to bundles** (as above, or narrower). The writer observes bundles
  only. Any C++ tests in the binary still run normally and can fail the run.
  Graphs that a filter removes keep their claims unchanged.
- Run only one writer at a time for each bundle tree. Concurrent writers cause
  a race condition.

For each bundle, the writer asks for the ranked list. It records the engine
**as supporting the graph if it is ranked**. Then it skips the test
(`support-claim
authoring run (--write-support-claims)`). It does not execute or compare the
bundle. It only **adds** claims, for the arch token and platform of the running
machine. It merges the claims into existing sidecars and writes them in the
normal form of the writer
([details](file-formats.md#support-claim-sidecars--namesupportjson-and-supportjson)).
It leaves no git diff when nothing changed. It does not create a sidecar for a
graph that no engine accepted.

It prints a summary instead of the claim summary:

```text
==== SUPPORT CLAIM WRITE SUMMARY ====
  graphs registered: N  observed: N  not observed: N  skipped in SetUp: N  unaccounted for: N
  observations: N  written: N  unchanged: N  skipped: N  errors: N
```

The writer exits 1 if any of these is true:

- Any test in the run failed.
- Zero tests were selected.
- Nothing was observed at all.
- A sidecar could not be written.
- A graph reached the engine but could not be observed (it failed to open, or
  the query did not resolve).
- Registered graphs are unaccounted for, and no `--gtest_filter` or shard split
  explains them.

The writer reports graphs that a filter removed or that were skipped in
`SetUp()`. Their claims stay unchanged.

### Confirm, review, commit

1. **Re-run CMake**, so the lane reads the sidecars that you just wrote.
   Alternatively, run the binary with `--golden-data-dir` set to the source tree.
2. **Run the lane enforcing** (no `--write-support-claims`) and read the claim
   summary. Expect these results: the new cells no longer appear under
   `unclaimed_support`, none is under `failed_in_use`, and `verdicts.confirmed`
   has grown. `confirmed` and `accepted` are counts only. A claimed cell that
   stayed `accepted` was never verified. Find it under `UNVERIFIABLE BUNDLES`.
3. **Review the diff.** Expect additions only. The writer never removes a claim.
4. **Verify and commit:**

   ```bash
   python dnn-providers/integration-tests/scripts/verify_support_claims.py
   ```

   Run it by hand. The pre-commit configuration currently hides
   `integration-test-bundles/` from every hook, including this one.

Each machine can only claim its own cell. Claims for other archs or platforms
come from runs on those machines.

### Harvest claims from CI logs

Instead of running `--write-support-claims` on each machine, you can take the
support that a CI run proved and add it to the sidecars. A run of
`hipdnn_integration_tests` prints a `SUPPORT CLAIM SUMMARY` whose
`unclaimed_support` names graphs that reached the depth their bundle requires but
that no sidecar claims. `scripts/harvest_support_claims.py` reads these blocks
from CI job logs. Run it from `dnn-providers/integration-tests/`. It reads first,
and only `--write` changes files:

```bash
python3 scripts/harvest_support_claims.py                                                # report every arch/platform of the latest develop nightly
python3 scripts/harvest_support_claims.py --run <id> --arch gfx942 --platform linux      # report one; name the sidecars that would change
python3 scripts/harvest_support_claims.py --run <id> --arch gfx942 --platform linux --write
```

- **Sources.** `--run <id>` fetches the logs of one workflow run with the `gh`
  CLI. A positional argument is a log file, or a directory of `*.log` files, on
  disk. With neither, the latest completed scheduled develop nightly is used.
  `--jobs <regex>` picks the jobs (default: every provider's test job).
  `--min-runs N` claims a cell only when it was kept in at least N runs.
- **A cell is kept only if its gtest printed an `OK` line.** `reached: verified`
  means that the comparison ran, not that it passed. A cell that FAILED, was
  SKIPPED, or reached less than its required depth is dropped. A drop in any run
  vetoes the cell. A block with bad JSON, an inconsistent counter or a harness
  defect rejects its whole log, and then nothing is written (exit 1).
- **`--write` needs both `--arch` and `--platform`**, so that one change covers
  one arch/platform. `--arch` takes one gfx target, not a family name such as
  `gfx94X`.
- **Add-only, and the sidecars must be current.** The script fetches the tip of
  develop. It refuses a sidecar that lacks a claim its develop version has:
  rebase onto develop first. It also refuses a sidecar that does not render back
  to its own bytes. If any sidecar or log is refused, it writes nothing.
- `claim_failures` and `failed_in_use` are listed for you to read. They are never
  written as claims.
- **`--write` does not touch `SUPPORT_MATRIX_OVERVIEW.md`**, and neither should
  you: the overview is refreshed on its own, so that open claim PRs do not all
  conflict on it. After your harvest PR merges, refresh it in a PR of its own
  (see [Support Matrix](support-matrix.md)).

Then continue with [Confirm, review, commit](#confirm-review-commit).

### When no engine accepts the graph yet

A bundle still needs a sidecar if no engine that you can run accepts it.
Examples are a new op whose engine support has not landed, or a graph for
hardware that you do not have. `import_graph.py` creates this empty sidecar for
you. Otherwise, commit it by hand, exactly as shown (include the trailing
newline):

```json
{
  "claims": {},
  "version": 1
}
```

It records that the bundle was reviewed and nothing is claimed yet. After an
engine accepts the graph, a run reports it under `unclaimed_support`. Then
`--write-support-claims` adds the claims.

### Retract a claim

Retraction is always a deliberate, reviewed edit. No tool removes a claim,
because a regression and an intended withdrawal look the same to the harness.

1. Delete the arch/platform entry of the engine by hand (or move the sweep case
   out of its group). Keep the file in the normal form of the writer.
2. If the engine still *accepts* the graph (it is broken in use, not declined),
   also add a `[[test_skips]]` entry for that case and arch to the TOML of the
   engine. If you do not, the next `--write-support-claims` run observes the
   graph as supported and adds the claim again immediately.
3. In the PR, say why the engine no longer supports the graph. Link the
   tracking issue.

## Record an engine's known limitation

Edit the engine's `config/<ENGINE_NAME>.toml`
([format](file-formats.md#per-engine-test-config--configengine_nametoml)):

- **The engine has no kernel for a case on some arch** → `[[test_skips]]` with
  `archs`/`platforms` as narrow as the evidence supports, and a `reason` that
  links the tracking issue. Every run shows the skip as `[arch …] <reason>`.
- **The engine's numerics legitimately differ** → `[[tolerance_overrides]]`
  for the affected tests only.
- **Per-element comparison is not suitable for an output** (long
  reductions whose elements cancel toward zero) → `[[validator_overrides]]`
  with `validator = "rms"` for those tensors only.
- **An output is correctly infinite on both sides** (a fully masked SDPA row's
  log-sum-exp) → `[[validator_overrides]]` with
  `validator = "allclose_matching_infinities"` for those tensors only. In a C++
  graph test it runs on the host only. The comparison must run on the host
  (`--validator cpu` or `HIPDNN_TEST_VALIDATOR=cpu`). If it does not, the tensor
  fails. A bundle test grades it on the host; on the device this applies only
  to `FLOAT`, `HALF`, `BFLOAT16` and `DOUBLE` (an FP8 output is graded
  host-only, same as a C++ graph test), and a `DOUBLE` output that fails the
  device check only on double-precision drift is re-graded by the host's
  float arithmetic.

Do not use a skip to hide a regression on a claimed cell, unless you also
retract the claim. The claim makes that regression visible.

To exclude whole suites for an arch, use the `exclude_gpu` block of the tier
YAML. It is the coarser option. A `"*"` pattern disables the suite on that arch
entirely. Add a comment and a tracking issue to it.

## Add an engine lane

To add a new engine to the suite, register a lane in the `CMakeLists.txt` of
its provider. The suite installs a CMake package, `hipdnn_integration_tests`.
The package exports the binary and `cmake/HipdnnIntegrationTestHelpers.cmake`:

```cmake
if(NOT TARGET hipdnn_integration_tests)
    find_package(hipdnn_integration_tests CONFIG QUIET)   # standalone provider build
endif()

if(TARGET hipdnn_integration_tests)
    add_external_integration_test_target(
        TARGET_NAME          ${PROJECT_NAME}-external-integration-check
        PLUGIN_TARGET        miopen_plugin                          # --test-article
        ENGINE_NAME          MIOPEN_ENGINE                          # --test-engine
        INSTALL_SUBDIR       miopen_plugin
        TEST_CONFIG          ${CMAKE_CURRENT_SOURCE_DIR}/config/MIOPEN_ENGINE.toml
        TEST_CATEGORIES_YAML ${CMAKE_CURRENT_SOURCE_DIR}/test_categories_integration.yaml
        TEST_NAME_PREFIX     ${PROJECT_NAME}-external-integration  # CTest suite prefix
    )
endif()
```

This code creates the check target. From the YAML, it also creates one CTest
suite for each tier. Each suite runs
`hipdnn_integration_tests --test-article <plugin> --test-engine <ENGINE> --test-config <toml> --gtest_filter=<tier patterns>`.
Every lane names `--test-engine`, so every lane enforces support claims. The
function also accepts `REFERENCE_EXECUTOR`, `GTEST_FILTER`, `EXTRA_ARGS`, `ENVIRONMENT`,
`ENVIRONMENT_MODIFICATION`, `FIXTURES_REQUIRED`, `INSTALL_TEST_FILE` and
`INSTALL_ENVIRONMENT`. `GTEST_FILTER` applies to the check target and to a lane
without a tier YAML. It does not apply to the tier suites. `EXTRA_ARGS` passes
further arguments, such as `--graph-capture`, to the check target, the CTest
test and every tier suite, in the build tree and the install tree. If you omit
`TEST_CATEGORIES_YAML`, the lane is one CTest test with no tier labels. If the
package is not available, the lane is skipped at configure time.

A new lane also needs its engine TOML and tier YAML
([formats](file-formats.md#per-engine-test-config--configengine_nametoml)).
Copy the files of an existing provider and keep the same tier shape.

A single-arch hip-kernel-provider rocKE attention engine pinned against the
`SdpaFwd` bundles does not call the function itself. Add a row to
`HKP_PINNED_ATTENTION_ENGINES` in
`dnn-providers/hip-kernel-provider/src/CMakeLists.txt`; the row registers the
lane, its GPU-reference target and its census for the one arch it names. A
hand-written companion census suite (`Test<Engine>CatalogTiles` or
`Test<Engine>ModelBinding`) also needs its `_hkp_<stem>_cases_<arch>_<snake slug>`
entry in `dnn-providers/hip-kernel-provider/src/tests/CMakeLists.txt`, `<stem>` as
`_hkp_companion_suites` there pairs it with the suite. `ASM_SDPA_ENGINE`
and the FlyDSL SDPA engines still call the function directly.

### Add a graph-capture lane

An engine that reports `SUPPORTS_GRAPH_CAPTURE` also needs a graph-capture
lane: a second lane pinned to the same engine, with `EXTRA_ARGS --graph-capture`
and a tier YAML that names a few quick bundle suites the engine serves. Its
`standard`, `comprehensive` and `full` tiers run the same short list, and it has
no `quick` or `ffm-quick` tier. Without the lane, nothing in CI
captures the engine's `execute()`, so a change that makes it unsafe to capture
fails no test.

- In hip-kernel-provider, call `_hkp_add_graph_capture_lane()` in
  `src/CMakeLists.txt` next to the engine's own lane, with the same engine,
  TOML and install routing. For an `HKP_PINNED_ATTENTION_ENGINES` engine, add
  its local name to `_graph_capture_attention_engines` instead. Every FlyDSL
  engine already has one. The suites are
  `GRAPH_CAPTURE_test_categories_integration.yaml`. If the engine serves none
  of them, add a suite it serves to that file and to
  `HKP_GRAPH_CAPTURE_GTEST_FILTER`.
- In hipblaslt-provider, the lane is next to the engine's own lane in
  `CMakeLists.txt`, and its suites are `test_categories_graph_capture.yaml`.

## C++ tests: the CMake rule

You must register every `.cpp` under `src/integration-tests/` with exactly one
of two functions. If you do not, configure fails and lists the file as an orphan:

| Function | Builds | Use for |
|---|---|---|
| `add_cpp_graph_test_sources(...)` | only with `-DBUILD_CPP_GRAPH_TESTS=ON` | C++ graph tests |
| `add_always_built_test_sources(...)` | always | tests that cannot be a bundle |

`add_always_built_test_sources()` also requires the file in
`HIPDNN_IT_ALWAYS_BUILT_SOURCES` at the top of
`src/integration-tests/CMakeLists.txt`. Add a comment that says why the test
cannot be a bundle. That list is the one central, reviewable place where a new
C++ test can enter CI.

To run in the PR tiers of the provider lanes, a C++ test must be instantiated
with a `Smoke`, `Quick` or `Standard` prefix. A test with no tier prefix runs
only in `comprehensive` and higher tiers
([Test tiers](running-tests.md#test-tiers)).

Put tests of behavior that is specific to one plugin in the
`integration_tests/` directory of that provider (for example
`dnn-providers/miopen-provider/integration_tests/`). Do not put them in the
shared suite.

The `*_test_name_validation` CTest entries check C++ test names. A test **case**
name must not contain the suite keywords `Test`, `Integration`, `Gpu`, or a
datatype token such as `Fp16`.

## Reference-executor tests

`tests/gpu-ref/` contains the tests for the GPU/CPU reference executors
themselves (`hipdnn_gpu_ref_tests`). It does not contain tests for any engine.
To add a test:

1. Add the `.cpp` to the `add_executable(hipdnn_gpu_ref_tests …)` list in
   `tests/CMakeLists.txt`. A file that is not in the list is never compiled.
2. Follow the shape-catalog pattern in `tests/gpu-ref/ConvShapeCatalog.hpp`.
3. Define all four tiers and name cases by shape tag. The case-list functions
   below are placeholders for the functions of your catalog:

   ```cpp
   INSTANTIATE_TEST_SUITE_P(Smoke,         MyNewOp2dTestFp32, ::testing::ValuesIn(getSmallCases()),      byTag());
   INSTANTIATE_TEST_SUITE_P(Standard,      MyNewOp2dTestFp32, ::testing::ValuesIn(getMediumCases()),     byTag());
   INSTANTIATE_TEST_SUITE_P(Comprehensive, MyNewOp2dTestFp32, ::testing::ValuesIn(getLargeEdgeCases()),  byTag());
   INSTANTIATE_TEST_SUITE_P(Full,          MyNewOp2dTestFp32, ::testing::ValuesIn(getLargeStressCases()), byTag());
   ```

The harness finds new shapes in an existing catalog automatically. Some
existing files use `Quick` instead of `Smoke` for the first tier. Match the file
that you extend. The other files directly under `tests/` are the unit tests of
the harness (`hipdnn_integration_tests_unit_tests`).

Before you add a case, check that it reaches code that no existing case
reaches. Medium and larger shapes are fp32-only, reduced-precision and
mixed-type cases run in standard on small shapes, and channel-last and
padding-mode variants are limited. The rules and the measured cost of each case
are in [GPU reference test coverage rules](gpu-ref-test-coverage.md).

## Before you open the PR

- [ ] New graph coverage is a bundle, not a C++ test.
- [ ] Every new bundle has its graph, its metadata (with `generator` and
      `reference_source`) and a support sidecar, even an empty one. No tool
      checks for a missing sidecar, so check by hand. An expected-rejection
      bundle is the exception: it has no sidecar and no golden data.
- [ ] `verify_golden_bundles.py` reports no errors for the bundle directories you
      added or changed ([Check the data itself](#check-the-data-itself)).
- [ ] You re-ran CMake after you changed bundles or sidecars or pulled data.
      You ran the lane for each engine that you changed, with its output
      visible. You read its `TEST COVERAGE SUMMARY` and `SUPPORT CLAIM SUMMARY`,
      not only the exit code.
- [ ] `unclaimed_support` for your new bundles is recorded (or deliberately left
      unclaimed), and no new claim is in `failed_in_use`.
- [ ] If there is golden data, you ran `dvc commit` and `dvc push` for it. Only
      `.json` and `.dvc` files are in git.
- [ ] `python dnn-providers/integration-tests/scripts/verify_support_claims.py`
      passes when you run it by hand.
- [ ] If you regenerated or renamed sweep cases, no sidecar names a case that no
      longer exists.
