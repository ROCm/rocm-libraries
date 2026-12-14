# Lane: public API (`API`)

Every change to a public surface must be intentional and described in the PR.

## Surfaces

| Surface | Where |
|---|---|
| Backend C API and ABI | `projects/hipdnn/backend/include/` |
| Frontend C++ | `projects/hipdnn/frontend/include/`; the cuDNN shim `projects/hipdnn/frontend/include/hipdnn_compatibility/cudnn/` (default OFF, `HIPDNN_ENABLE_CUDNN_COMPATIBILITY`) |
| Plugin and heuristic API | `projects/hipdnn/plugin_sdk/include/`, including ABI version headers |
| Data and FlatBuffers SDKs | `projects/hipdnn/data_sdk/include/`, `projects/hipdnn/flatbuffers_sdk/include/` |
| Test SDK | `projects/hipdnn/test_sdk/` (installed in the Development component; providers consume it) |
| Serialized format | `projects/hipdnn/flatbuffers_sdk/schemas/*.fbs` |
| Python | `hipdnn_frontend` exports and nanobind bindings: `projects/hipdnn/python/frontend_bindings`, `projects/hipdnn/python/frontend_wheel_package` |
| CMake package | Exported targets, config files, option names consumers set |
| Runtime contract | Environment variables, file formats and paths, status codes, log formats others parse |
| Provider contracts | `dnn-providers/**` non-test source: environment variables a provider reads, engine names and IDs, `config/<ENGINE>.toml` and support-claim sidecar schemas, installed provider CMake packages and exported targets |

A header outside `detail/` is public if it is installed. The `detail` namespace and `detail/` directories are not public even
though the frontend install rule ships them; flag `detail` types in public signatures. Behavior is a surface too: status codes,
defaults, environment variables, file formats or log formats changed in source files behind unchanged signatures are API changes.

## Method

Run step 7's `versions.py check` before step 3: step 3 depends on its `SIGNAL` and `JUDGE` lines.

1. Diff the surfaces between `$BASE` and `$HEAD`. Classify each changed declaration: added, removed, signature changed,
   semantics changed, default changed.
2. Find each in the PR description. Described and intended → note it. Not described → **Needs human decision**: unintended API
   change, with the exact declaration ([../policy.md](../policy.md) *Review rules*).
3. Breaking changes (removal, signature or semantics change, enum value reuse, struct layout change, `.fbs` field reorder or ID
   change) are measured against the newest release ref, the `Release ref:` line of `versions.txt`: removing or reshaping a
   declaration that is absent at that ref reshapes unreleased API and is no break and no finding. With `Release ref: none`
   no release can be checked: a break this step finds goes under **Needs human decision** with the declaration at `$BASE`
   and at `$HEAD`, never as a tiered finding. A change named by a `SIGNAL`
   or `JUDGE` line of step 7 is filed only by step 7, whatever its tier, and this step files nothing for it; a break the
   script reports (`break-no-major`) is therefore filed once, by step 7. A break the script cannot see (a semantics change,
   enum value reuse, a struct layout change, an `.fbs` field reorder or ID change that no `SIGNAL` or `JUDGE` line names) is
   `BLOCKING` when the old declaration is present at the release ref (`git -C "$CLONE" show <release sha>:<path>`), unless
   the change is both described in the PR and allowed by `projects/hipdnn/docs/rfcs/0005_Versioning.md`: breaking changes only at a
   major release after deprecation; JSON and FlatBuffers change together; enum and union values only appended; frontend
   features needing a newer backend carry a backend-version guard. The RFC marks some sections as not yet current; cite the
   section you apply. File one finding per break. Version numbers, including the plugin ABI version where the plugin
   contract changed, are checked by step 7.
4. `.fbs` changes keep backward and forward compatibility (field order and IDs, defaults) or declare and justify the break; check
   the generated object wrappers' behavior, not only the schema text.
5. A public API meant to match cuDNN: compare signature, defaults, status behavior and ownership against `NVIDIA/cudnn-frontend`
   at the tag `v<major>.<minor>.<patch>` that the shim's `CUDNN_FRONTEND_*_VERSION` macros declare (`gh api
   repos/NVIDIA/cudnn-frontend/contents/<path>?ref=<tag>` or a clone under `$SCRATCH/API/`). If that source is unreachable, put the
   point under **Needs human decision**; never compare from memory. Divergences in `projects/hipdnn/docs/KNOWN_DIVERGENCES.md` are
   intentional; any other is a finding. Files adapted from cudnn-frontend keep the NVIDIA notice, and a version-macro bump updates
   `projects/hipdnn/frontend/THIRD_PARTY_LICENSES.md`.
6. New public declarations carry documentation per `projects/hipdnn/docs/doxygen-guidelines.md`.
7. **Package versions.** This step runs every round and every reopen, whatever the delta touches; steps 1-6 stay
   file-triggered, and a dispatch with `Overrides: step 7 only` runs this step alone. From `$EVIDENCE/r<N>/`, where `<N>` is
   the round:

   ```bash
   . ./env.sh; python3 "$SKILL/scripts/versions.py" check --evidence "$EVIDENCE" --round <N>
   ```

   `versions.py check` reads `PIN.md`, `drift.txt` and `versions.txt` (the live target tip and the newest release ref that
   the orchestrator fetched) and prints one record per line: a `COMPONENT` row for each package and plugin API, with its
   numbers at `$BASE`, the tip, `$HEAD` and the release ref and its class (`none`, `patch`, `minor`, `breaking` or
   `needs-judgement`), then the `SIGNAL`, `PROOF`, `JUDGE`, `HANDOFF DRIFT`, `HUMAN` and `UNKNOWN` records. List each
   `COMPONENT` row that leads to no finding under **Checked, no finding**. A non-zero exit of `versions.py check` ends the
   lane with `STOP:` and the script's one-line reason, as for any lane that cannot proceed; file no finding from partial
   output. The script classifies the CMake surface only through the installed package configs (`*Config.cmake.in`, and
   `hipdnn_flatbuffers_version_check.cmake` for the FlatBuffers SDK): other CMake plumbing (`CMakeLists.txt`, any other
   `*.cmake`) prints class `none` even where it changes an exported target or an option consumers set, so steps 1-3 read
   such a change as the *CMake package* surface of the table above.

   - **`SIGNAL`.** Each `SIGNAL` line is one finding of kind `source-claim`. Its tier is the tier of the matching row of
     [../policy.md](../policy.md) *Package and plugin-API versions*: cite that row; do not copy the table. **Proof** copies
     the component's `PROOF` lines: the three numbers, the changed public files, the `taken` line (the target commit that
     took the number) when there is one, and the release ref for a break.
   - **`JUDGE`.** Decide every `JUDGE` line: break or not, and minor or patch where intent decides. Give the reasoning with
     the evidence it rests on: the line's `<before> -> <after>` payload and the `$BASE` and `$HEAD` source lines it
     quotes, the declaration at the release ref, the PR text. A
     `cxx-signature-changed` whose payload declares a `friend` function present at the release ref is a break, because
     RFC 0005 §4.4 makes everything in a user header outside `detail` public, so a released friend function's signature
     change breaks callers. For `introduced-in-version-mismatch`, decide whether the comment names the wrong version, citing
     the named version, the head number and, when the tip already holds the named version, the commit that took it
     (`git -C "$CLONE" log -S'"<named version>"' --format='%h %s' <tip sha> -- <component dir>/version.json`). An
     `engine_api` or `heuristic_api` line has no `version.json`: its number lives in the `MAJOR`, `MINOR` and `PATCH`
     macros of `projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/engine_api_version.h` or
     `projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/heuristic_api_version.h`, so search that header instead, for
     the macro line that took the named number (`-S'HIPDNN_ENGINE_API_VERSION_MINOR <n>'`). The policy
     gives this record no tier; a finding it leads to takes its tier from your reasoning.
     A `no-release-ref` line (printed when `versions.txt` reads `Release ref: none`) is a removal or C-signature change
     that cannot be checked against a release: decide it from the evidence as any other `JUDGE`. A decided break cannot
     meet the release-ref condition of `break-no-major`, so it goes under **Needs human decision** with the line's
     payload, never as a tiered finding; the class rows below still apply to the decided class.
   - **Re-apply the class rows.** After deciding a `JUDGE`, re-apply every class-conditioned row of the policy for the
     decided class, so that a component the script left at `needs-judgement` never skips a row its decided class triggers.
     Decided minor or break: the script's `not-above-tip` stands when head is not above the tip. Decided patch: it stands
     only when head is above `$BASE` and not above the tip; otherwise withdraw it, and a head not above `$BASE` is the
     `behavior-no-patch` `SUGGESTION`. Decided none: withdraw the script's `not-above-tip` for that component and state why.
     The same holds for `release-target-not-above-tip` on a release-branch target. Decided break files one `break-no-major`
     `BLOCKING` finding, with the `Release ref:` line in its **Proof**, when the head major is not above the release major
     and the old declaration is present at the release ref; decided minor files one `addition-patch-only` `IMPORTANT`
     finding when head differs from `$BASE` only in the patch number; decided patch or none files neither.
   - **Revert.** A `version-decrease` `SIGNAL` whose PR text (`pr/body.md` or `intent.md`) or head commit subject
     (`git -C "$CLONE" log -1 --format=%s "$HEAD"`) marks a revert (`Revert`, `reverts #<n>`) goes under
     **Needs human decision** with the three numbers; every other decrease is the `BLOCKING` finding.
   - **Needs human decision.** List under **Needs human decision**, in the [../findings.md](../findings.md) format, every
     `HUMAN` row (a provider with non-test, non-doc files changed in `$BASE..$HEAD`, counted as `changed=<n>`, or whose
     `version.json` differs between base and head, so a version bump with no file change prints a row with `changed=0`;
     providers have no written bump rule, so their numbers are never tiered, and an unchanged provider, including one a
     tip-only bump moved, prints no row), every `UNKNOWN` row (a
     `version.json` in a component directory the script does not know), and every minor-versus-patch call left undecided,
     with the three numbers.
   - **Plugin-filter tests.** Drop `plugin-sdk-bump-filter-tests` when the PR shows that the plugin-filter tests ran.
   - **Hand-offs.** An engine's applicability floor for a graph field, and a graph field that a reachable engine receives
     unread, stay the `APPL` lane's findings ([applicability.md](applicability.md)); an engine or heuristic API number bumped
     but not above the tip, with different sets (`api-version-collision`), is this step's. A `HANDOFF DRIFT` record means the bump conflicts in the merge: file no tip
     finding for that component and route it to `DRIFT` under **Handoffs**, with the three numbers
     ([drift.md](drift.md)). A silent same-value collision (no conflict, and the tip holds head's number) is this step's
     `not-above-tip` finding. An undescribed public change stays under **Needs human decision** ([../policy.md](../policy.md)
     *Review rules*).
   - **Coverage.** Write the two lines of `versions.txt` under **Coverage** as they read: `Version tip: <sha>` or
     `Version tip: N/A (range review)`, and `Release ref: <ref> <sha>` or `Release ref: none`.
   - **Range and stacked reviews.** A range review (`Version tip: N/A (range review)`) compares base and head only. A
     stacked PR (a `Note: stacked on` line) is compared against its parent branch: state under **Checked, no finding** that
     collisions on `develop` are out of reach. Always state there that open sibling PRs not yet on the target are not
     checked.
