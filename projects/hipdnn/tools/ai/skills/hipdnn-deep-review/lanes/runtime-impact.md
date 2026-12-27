# Lane: runtime integration (`IMPACT`)

Find changes that break the kernel ingestor at run time while the build stays green: a kernel's
argument list (its ABI) that no longer matches a copy, a dispatch predicate that drifts from the
kernel it selects, a descriptor or generic-target edit that changes what ships.

You judge; two scripts from the sibling skill
[hipdnn-ingestor-impact](../../hipdnn-ingestor-impact/SKILL.md) collect facts. Read its
[reference](../../hipdnn-ingestor-impact/reference.md) first: it holds the contracts, the row
statuses and rollup, the emitter's rules, how to judge each row, and the known gaps. This brief adds
what a review needs: where the evidence goes, when to stop, and how a judged row becomes a finding.
`impact_emit.py` imports and runs rocKE code from the reviewed trees: the same code execution as
`RUN` building the head.

Test code, CMake, CI test-category lists and `requirements*.txt` are not yours: they are `outside`
for status (the rollup names how many files it left to `BUILD` and `DEPS`), but tests are still
searched as copies and readers, so a stale pin or a stale import is yours.

## Method

1. Collect the facts. The report covers base to head and, when the target branch moved past the
   merge base, the head merged into `$TARGET_TIP`, where contract breaks between two PRs that each
   pass alone show up. `DRIFT` builds and tests that merge; you compare its contracts statically:

   ```bash
   . ./env.sh; mkdir -p "$SCRATCH/IMPACT" lanes/IMPACT-evidence
   IMPACT_SCRIPTS="$SKILL/../hipdnn-ingestor-impact/scripts"
   python3 "$IMPACT_SCRIPTS/impact.py" report --repo "$CLONE" --base "$BASE" --head "$HEAD" --target-tip "$TARGET_TIP" > lanes/IMPACT-evidence/report.md
   ```

   Sourcing `env.sh` moves to the round directory. Exit 1 means the script could not run: return
   `STOP:` with its message.

   The report's `heuristic` rows (also `impact.py heuristics`, with the arguments of `report`) name each shipped heuristic model
   whose selector revision a change to its engine's descriptors, packs or loader may have moved, though the model file itself did
   not change. Every such row is `changed`: no script run can tell whether the revision still matches. The row's reason carries
   the census command for the model's arch. A `merged-only` row is the race class: a model the target landed after the PR
   branched, or a model retrained on the branch while the target moved its engine.
2. Run the emitter when the reference's *The emitter* says to:

   ```bash
   . ./env.sh; IMPACT_SCRIPTS="$SKILL/../hipdnn-ingestor-impact/scripts"
   rm -f "$SCRATCH/IMPACT/emit.json"
   python3 "$IMPACT_SCRIPTS/impact_emit.py" run --repo "$CLONE" --base "$BASE" --head "$HEAD" --out "$SCRATCH/IMPACT/emit.json"
   python3 "$IMPACT_SCRIPTS/impact.py" report --repo "$CLONE" --base "$BASE" --head "$HEAD" --target-tip "$TARGET_TIP" --emit "$SCRATCH/IMPACT/emit.json" > lanes/IMPACT-evidence/report-emit.md
   ```

   The emitter exiting 1 (it could not run, or a side timed out) leaves no proof: return `STOP:`
   with its message, and never fold an `emit.json` from an earlier run. Record the flavor it used.
3. Judge every row whose status is not `inert` or `outside` with the reference's *Judging the
   rows*. Read both sides at `$HEAD` (and the merged tree when the row says `merged-only`) before
   filing. Judge each predicate-table finding not marked `at_base` with the reference's *Predicate tables*.
   For each `changed` `launch_surface` row whose C++ side is a header-only, HIP-free function, write
   the throwaway C++ table of the reference's *C++ differential tables* in `$SCRATCH/IMPACT/`
   when `Build host: yes`. Keep its driver and output under `lanes/IMPACT-evidence/`.
4. End **Checked, no finding** with the two lines the script printed last, each corrected by your
   judgment and saying why when it differs: the `Pack-time:` line (`NEW <n>`, `FIRST-SHIPPED <n>`,
   `CLEAN` or `NOT RUN`; see the reference's *Predicate tables*), then
   `Runtime impact: BREAKS | NEEDS-DEVICE <arch, ...>; NEEDS-HOST-CENSUS <arch, ...> | NEEDS-DEVICE <arch, ...> | NEEDS-HOST-CENSUS <arch, ...> | NONE (<n> files inspected) | N/A (no surface file)`,
   where `NEEDS-HOST-CENSUS` names the arches of the `heuristic` rows and `NEEDS-DEVICE` those of every other `changed` row,
   keeping any `not judged here:` note the script added. Follow them with your own
   `C++ tables: <k> of <n> disagree (...) | <n> written, all agree | none written (<why>)` line, so a
   qualifying row with no table is visible.

## From row to finding

| Judgment | Finding |
|---|---|
| A `mismatch` that holds | A `source-claim` at `BLOCKING` ([../policy.md](../policy.md): an ABI break without a migration path). **Where**: the producer line and every disagreeing copy. **Proof**: the command and both quoted lists. A `merged-only` mismatch: **Fix** is to rebase and update the named copy. The same mismatch at `$BASE` is pre-existing: `FUTURE WORK` at most |
| A dispatch divergence | A `source-claim` at `BLOCKING`, quoting both sides |
| A descriptor or generic-target value the loader rejects or ignores | A `source-claim` at `BLOCKING`, citing the loader rule |
| No break (`changed` but consistent), `inert`, `outside` | No finding. Count them under **Checked, no finding**; list each `inert` reason once |
| A predicate-table finding in state `new` or `first shipped` that holds | A `defect` at `IMPORTANT`: the packer accepts a spec its builder rejects, or a value the kernel cannot use. For `first shipped`, say the predicate is older and ships for the first time. **Proof**: the table's row (predicate, field, values, seed, the builder's error). A finding `at base` predates the change: `FUTURE WORK` at most |
| A C++ table disagreement that holds | A `source-claim`: `BLOCKING` when a valid row's values differ, or when no C++ refusal on the engine's call path refuses a row Python refuses. `IMPORTANT` when the engine path refuses it but the header's own function does not, and another caller reaches the function directly. **Proof**: the harness, the driver command and the disagreeing rows |
| An unverified `heuristic` row | No finding of `IMPACT`'s own: the row goes on its arch's census list under **Handoffs**. `RUN` files the arch's finding when that census was neither run nor covered ([build-validate.md](build-validate.md) *Shipped heuristic models*) |

For every `changed` row without a finding, except `heuristic` rows (their host census is `RUN`'s), put the device run the reference says to name under
**Approval requests**, and add `AUTH: requires <arch> <suite> with the ingestor flags ON` under
**Handoffs**; `AUTH` decides whether a run executed.

## Handoffs

- `API`: a changed declaration in a plugin_sdk header, or a `.fbs` change.
- `BUILD`: flag matrix, option defaults, test registration, install rules.
- `ROCK`, `AUTH`: whether CI builds and tests the change; you supply the required pairs only.
- `RUN`, `AUTH`: one census list per arch of the `changed` `heuristic` rows (`impact.py heuristics` lists them), even when the
  rollup reads `BREAKS` and so prints no `NEEDS-HOST-CENSUS` token: the arch, the census command its rows' reason carries, and
  each `heuristic` row's model path, trigger paths, engine family (`FlyDSL` or `rocKE`) and status (`merged-only` or not). `RUN`
  runs or credits that arch's census as [build-validate.md](build-validate.md) *Shipped heuristic models* says; `AUTH` compares
  the author's census log with the entries the arch registers.
- `DRIFT`: a `merged-only` row, so the merged build and tests cover the copy you name; and the
  conflicted files of a merged view the report marks `conflicted`, which it does not analyse.
- `TESTB`: a contract with no test that would fail on the break you describe.

Known gaps are in the reference's *Known gaps*; a row that one of them touches is not proof either
way.
