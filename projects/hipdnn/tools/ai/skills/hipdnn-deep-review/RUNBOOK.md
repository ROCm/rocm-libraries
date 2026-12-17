# Runbook: deep review

Each stage ends in a **Gate:**; do not start the next stage until it holds. This runbook
needs subagents; without them, stop and tell the user to run `hipdnn-pr-quality`. Variables:
[lanes/common.md](lanes/common.md). Your formats: [report.md](report.md).

## Pin and intake

`<pr>` is the PR number, `<N>` the round. `<owner>/<repo>` comes from the PR URL, else
`origin` of `$CLONE`, else `ROCm/rocm-libraries`; pass `-R <owner>/<repo>` to every `gh pr` and
`gh issue` call. `pin.py`, `partition.py`, `ledger.py`, `comments.py` and `versions.py` are in `$SKILL/scripts/` (the `IMPACT` lane's scripts are in the sibling skill `hipdnn-ingestor-impact`);
a script name below stands for `python3 "$SKILL/scripts/<name>"` (`python` or `py -3` on Windows, as in SKILL.md *Platforms*). Each prints terse results and
exits non-zero with a one-line reason. After pinning, commands run from `$EVIDENCE/r<N>/`
(sourcing `env.sh` changes to it); GNU coreutils, grep and sed are assumed.

`$KEY` is `pr<pr>`, else the branch name or `<base>..<head>` text with characters outside
`A-Za-z0-9._-` replaced (`pin.py key <text>` prints it and fails when no valid ref component
results; `init` derives it itself). `$TARGET` is the PR's base branch (a stacked PR's is not
`develop`), `develop` for `branch:<name>` unless told otherwise (`--target`), or the left side
of a range.

Before `init` of a PR review, link the comments already posted to their findings, once per
`posted.tsv` found: the `posted:<file>` input, else every `$EVIDENCE/r*/comments/*/posted.tsv`
([report.md](report.md) *posted.tsv*). Linking is idempotent and needs no thread data:

```bash
ledger.py link "$EVIDENCE" <N> --from <posted.tsv>   # or: ledger.py link "$EVIDENCE" <N> <comment URL> <ID>
```

```bash
python3 <skill dir>/scripts/pin.py init --evidence <evidence dir> --scratch <scratch dir> \
  --round <N> --owner-repo <owner>/<repo> [--clone <dir>] [--reviewer <gh login>] [--since <time>] \
  --pr <pr>   # or: --branch <name> [--target <base>]   or: --range <base>..<head>
```

`init` creates both directories and `PIN.md`, then:

- uses `$CLONE` (`--clone`, else the `CLONE` environment variable, else `$SCRATCH/clone`) as
  given, else makes a blobless clone with full history (never `--depth` or `--shallow-since`:
  a wrong merge base with exit 0), and sets `gc.auto 0`;
- fetches head and target into `refs/review/$KEY/` with `+` refspecs; a range side that is a
  SHA is set with `update-ref`, not fetched;
- appends `TARGET`, `TARGET_TIP` (the target's tip), `HEAD`, `HEAD_SHORT` and `BASE` (the merge base; the left side of a
  range) to `PIN.md` and writes `env.sh`; on an empty diff it prints `empty diff: PR already
  merged by merge commit?` to stderr;
- writes `files.txt`, `numstat.txt`, `commits.txt` and `sparse.txt`: the project root of each
  touched project (`projects/<x>`, `dnn-providers/<x>`, `shared/<x>`; all of `projects/hipdnn`
  when it is touched), each other touched directory, and root `tools/` when
  `projects/*/tools/` changes;
- writes `drift.txt` from `git merge-tree --write-tree`: the target tip, `Merge: clean | conflicts`, the conflicted paths, the
  commits in `BASE..TARGET_TIP` that touch a changed path or a file beside one, and `Trigger: yes | no (<reason>)`. The trigger
  is `yes` when the merge conflicts or a commit touches the change; it is `no` for a range review;
- adds the sparse worktrees `$REPO` (at `$HEAD`) and `$REPO_BASE` (at `$BASE`) and checks
  both are at their SHAs;
- for a PR saves `pr/pr.json` (with GitHub's `mergeStateStatus` and `mergeable`; nothing gates on them), `body.md`, `inline.json`, `files.json`, `checks.tsv` and the plain-text `branch.txt`, `pr-text.txt`, `pr-comment.txt` and `pr-inline.txt`, and
  checks `$HEAD` against `headRefOid` and the file counts (below);
- writes `Pinned:` (UTC) and, for a PR, `Reviewer:` (`--reviewer`, else `gh api user`) to `PIN.md`;
- for a PR, thread intake: saves every review thread (GraphQL `reviewThreads`; a failed read
  fails `init`, with no REST fallback) as `pr/threads.json`, fills `State`, `Last reply` and
  `Round seen` of the ledger's Threads rows, writes `threads.md` (all threads, with logins) and
  `reply-affected.txt` (the findings whose linked thread has a reply by someone other than the
  reviewer since the previous round's `Pinned:`, else `--since`; `--since` is required when that
  round has no `Pinned:`), and prints `unlinked: <URL>` for each thread no row links and
  `mismatch:` for a resolved thread whose finding is `OPEN` or `UNVERIFIED` and an unresolved
  thread whose finding is closed. Nothing is linked by inference: link an `unlinked:` thread by
  hand with `ledger.py link`. Thread state never changes a finding.

`. <evidence dir>/r<N>/env.sh` exports every `PIN.md` variable among `SKILL EVIDENCE SCRATCH
CLONE KEY TARGET TARGET_TIP HEAD HEAD_SHORT BASE REPO REPO_BASE KNOWLEDGE`, fails when `EVIDENCE`,
`SCRATCH`, `CLONE` or `KEY` is unset, and changes to the round directory. It works in a fresh
shell and in a persistent one; every later block starts by sourcing it.

A stacked PR's parent: `gh pr list -R <owner>/<repo> --head "$TARGET" --json number,url --jq '.[0]'`
(`none` for `develop`).

With no PR, save the intent document as `intent.md`. An empty description is an `ORCH`
`process` finding.

Complete `PIN.md` by appending the `report.md` fields `init` does not write: `Change`,
`Round`, `Repo`, `Files` (range and branch reviews: the `files.txt` count), `Stack parent`, `Description`, `Checks`, `PR bot`, `Build host`,
`Leak terms`. `Build host: yes` needs `cmake`, `ninja`, a C++ compiler, a ROCm install
(Linux: `${ROCM_PATH:-/opt/rocm}`; Windows: the wheel SDK, which `windows_rocm_setup.py --provision never --venv-path $SCRATCH/rocm-venv` from [hipdnn-superbuild](../hipdnn-superbuild/SKILL.md) validates; when only the wheel SDK is missing, record `yes (RUN provisions the SDK)`, since `RUN` provisions it with `--provision auto`; Clang present per that skill) and 25 GB free in `$SCRATCH`; else `no (<missing>)`. `PR bot` is
the `therock-pr-bot` check. Round N > 1 also records the previous head and base, saves `git
-C "$CLONE" range-diff <old-base>..<old-head> <new-base>..<new-head>` to `range-diff.txt` and
writes `affected.txt` (*Iterate*); `partition.py packets` lists them when `range-diff.txt` exists.

With `PIN.md` complete (`versions.py check` reads its `Stack parent`), fetch the live target tip and the newest release ref for
the `API` lane's *Package versions* step, at the intake of every round (a reopen runs it as *Iterate* says):

```bash
. <evidence dir>/r<N>/env.sh
python3 "$SKILL/scripts/versions.py" fetch --evidence "$EVIDENCE" --round <N>
```

`versions.py fetch` deletes the round's `versions.txt`, fetches the tip of `$TARGET` (not for a range review) and the newest
`release/therock-*` branch into `refs/review/$KEY/`, and writes the round file `versions.txt` (`Version tip:`,
`Release ref:`, `Target:`) only when every fetch succeeded.

**Gate:** `pin.py init` exits 0: both SHAs and both sparse worktrees exist; for a PR, `$HEAD`
equals `headRefOid` and the `--no-renames` file list equals `pr/files.json`'s (renamed files'
old paths added); a mismatch fails, naming the first differences and both counts. A match
records `Files: <count> (GitHub <count>)`. At 3000 files GitHub truncates: it records
`Files: unverifiable (>3000)` and relies on the SHA match. `versions.py fetch` exits 0 and `versions.txt` exists. On any
failure of `init` or `versions.py fetch`: `pin.py cleanup` (*Iterate*), then re-run the intake once (`init`, complete
`PIN.md`, then `versions.py fetch`) to re-fetch; if it persists, stop and report both lists (or the moved head, or the failed fetch;
re-pin only if the user wants the new head). No round runs on a stale or missing tip. When `init` rejects the key,
stop and tell the user; nothing was fetched.

## Orient

Export `$KNOWLEDGE` and append it to `PIN.md` as `KNOWLEDGE: <path>`, outside `$CLONE`, `$REPO` and `$REPO_BASE`, as the first writable of
`knowledge:<dir>`; a durable-knowledge directory the host's agent instructions name;
`${TMPDIR:-/tmp}/hipdnn-review-knowledge-${USER:-$USERNAME}/`; `$EVIDENCE/knowledge/`. Record the choice
and why an earlier one failed in `PIN.md`.

`partition.py areas` assigns each path of `files.txt` to one area and writes `areas.tsv`
(`path<TAB>slug`). `AREA_ROWS` in `scripts/partition.py` is the only copy of the area table:
the first matching row wins, so read it there. A path no row matches is `docs` when it is
documentation ([policy.md](policy.md) *Review rules*), else `<project>-<first directory below
the project root>`. Docs detection (`is_docs`): Markdown and reStructuredText
files, `LICENSE`, `CONTRIBUTING`, `SECURITY` and `README` files of any extension, and `.txt`
files under a `docs/` or `doc/` directory; config, CMake and requirements files are not
documentation. A documentation file under a row's directory keeps that row's slug but still
counts as documentation for the all-documentation check in *Partition*.

A `docs` area gets no scout; a documentation-only change gets a `SYNTH`-only `CONTEXT.md`.
For each other area, the prior file is the newest published `$KNOWLEDGE/*/<slug>.md` whose
`Describes` sha passes `git -C "$CLONE" merge-base --is-ancestor <sha> "$BASE"` (order by
`git log -1 --format=%ct <sha>`).

Dispatch one `SCOUT<k>` per area ([lanes/orient.md](lanes/orient.md)) with its prior file or
none; a scout that fails twice leaves its area without a file and `CONTEXT.md` says so. When
all have returned, dispatch `SYNTH`.

**Gate:** every area whose scout did not fail twice has `orient/<slug>.md` whose `Describes` sha is `$BASE`,
`CONTEXT.md` exists, and `partition.py orient-gate` exits 0: every repository path they cite in
backticks exists at `$BASE` or is a `files.txt` path absent at `$BASE` (a file the change adds);
a citation of `orient/<slug>.md` itself, which can appear anywhere in CONTEXT.md or orient/*.md, is
checked against this round's own `orient/` directory instead. It prints `not at base: <path> (cited
at <file>:<line>, <file>:<line>, ...)`, listing every citation site, for any other.

Fix each `not at base` citation by hand or re-dispatch the scout. Then publish `CONTEXT.md`
and `orient/*.md` to `$KNOWLEDGE/<KEY>-r<N>/` (the store's own conventions win), replacing
only this review's entry.

## Partition

`partition.py plan` proposes `owners.tsv` (`owner<TAB>path`) from `areas.tsv` and `numstat.txt`
and prints one summary line per correctness lane (`CORR<k>: <files> files, <lines> lines,
areas <slugs>`); it never reads the diff. It packs areas in first-appearance order into
lanes of about 2000 lines, splits an area over the target by file, never splits a file (a
file over the target gets its own lane), and counts lines as added plus deleted (a rename is
two `numstat.txt` rows; a binary file `-<TAB>-<TAB>path` is one owned file of zero lines).
It cannot judge context: edit `owners.tsv` by hand for what only judgment decides.

- A total at or under the target is one lane. Split only for distinct contexts (areas that
  share no contracts) and record why in the ledger Lanes table. When one `CORR<k>` would own
  two or more separate implementations of the same contract (say a Python and a native
  runtime path), split it by subsystem even under the target and record why there.
- Keep a header with its implementation and a producer with its consumer. `plan` keeps a changed test with its changed source:
  `test_<x>.py` or `Test<X>.cpp` pairs with every changed non-test file whose stem is `<x>` (case-insensitive) when they share a directory (`X.cpp` and `X.hpp`),
  in their area group; a test with no such file, or same-stem files in several directories, stays where its own area puts it. A pair over the target gets its own lane.
- Generated code, golden data and bundles get their own `CORR<k>`: list them in a `--sampled`
  file, one row per path: `path<TAB>generator-or-source-of-truth`, plus a third column
  `sample` on the files the lane reads. `plan` puts every listed path in the last lane, and
  `packets` marks it `Sampled: <generators>; sample <files>` (and fails when the lane has no
  `sample` row). Pass the same file to both.
- When every changed file is documentation (`is_docs`, *Orient*), `plan` gives all paths to
  `DOCS` and no `CORR` lane runs.

Choose the concern lanes from the table below, which owns every lane's scope. Run a lane when
its trigger holds, else mark it `N/A`; when unsure, run it.

| Lane | Brief | Reviews | Runs when |
|---|---|---|---|
| `CORR<k>` | [correctness](lanes/correctness.md) | Logic, error paths, ownership, code quality of one partition | Non-documentation file changes |
| `TESTQ` | [test-quality](lanes/test-quality.md) | Whether each test fails on a plausible bug | Non-documentation file changes |
| `TESTB` | [test-breadth](lanes/test-breadth.md) | Which changed behaviors have tests at all | Non-documentation file changes |
| `TIER` | [test-tiers](lanes/test-tiers.md) | Which tier each added test lands in, and what runtime it adds to that tier; `quick` stays ultra-fast. Its measured costs against `RUN` are the follow-up `TIER-f1` | A test source, bundle, test registration or `*test_categories*.yaml` file changes |
| `AUTH` | [author-testing](lanes/author-testing.md) | What the author and CI ran against what the change needs; M4, M5, PR bot. Its claims reconciliation against what `RUN` executed is the follow-up `AUTH-f1` | Always |
| `BUILD` | [build-packaging](lanes/build-packaging.md) | CMake targets, option defaults and registration, install rules, exported config, CI files | `CMakeLists.txt`, `*.cmake`, `*.cmake.in`, any `CMakePresets.json`, `*test_categories*.yaml`, `.github/` or `version.json` changes |
| `DEPS` | [dependencies](lanes/dependencies.md) | New dependencies and boundary crossings | CMake, `pyproject.toml`, `requirements*.txt`, `.github/` or C/C++/HIP source (`.c`, `.cc`, `.cpp`, `.cxx`, `.h`, `.hh`, `.hpp`, `.hxx`, `.hip`, `.cu`, `.cuh`) changes |
| `API` | [public-api](lanes/public-api.md) | Public surfaces, behavior changes in source, docs of new public declarations, package and plugin API version numbers | A file in the brief's surfaces table, or non-test source under `projects/hipdnn/` or `dnn-providers/`, changes; its *Package versions* step runs every round (step 7 only when no file in that trigger changes) |
| `ROCK` | [therock](lanes/therock.md) | Whether TheRock CI builds and tests the change: skip-ci, job, family and tier selection, flags, RPATH, CTest files, artifact split, target-neutral outputs, Windows lookup and path length, tier timeout baselines. Its timeout projection against what `RUN` measured is the follow-up `ROCK-f1` | Non-documentation file changes |
| `LEAK` | [leaks](lanes/leaks.md) | Private information in the change and in review output | Always |
| `DESIGN` | [design](lanes/design.md) | The contract the change adds or alters, its layer and owner, the history behind the code it changes, extensions it forecloses | Non-documentation file changes |
| `DUP` | [dedup](lanes/dedup.md) | Reuse of existing code; repetition within the change | Code is added |
| `DOCS` | [docs](lanes/docs.md) | Accuracy and concision of docs and comments, including edited public headers | A documentation or source file changes |
| `DRIFT` | [drift](lanes/drift.md) | The change merged onto the target's current tip: conflicts, broken target-side contracts, tests on the merge | `drift.txt` says `Trigger: yes` |
| `RUN` | [build-validate](lanes/build-validate.md) | Building the head and running the relevant tests | Always |
| `IMPACT` | [runtime-impact](lanes/runtime-impact.md) | Kernel ABI and dispatch contracts of the kernel ingestor (kernarg lists, launch surfaces, matchers, descriptors, generic targets) at base, head and the merged tree; which shipped variants change and which device runs would settle it. Also the selector-revision provenance of shipped heuristic models: L1 `predict_engine` and L2 `sort_kernel_catalog` models whose engine's descriptors, packs or dispatch inputs change | A file under `dnn-providers/hip-kernel-provider/`, `projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/` (any plugin SDK header: the report works out which ones the descriptor loader includes), `projects/hipdnn/tools/IngestorGenerator/`, `projects/hipdnn/plugin_sdk/data/gpu_generic_targets.json` or `projects/hipdnn/plugin_sdk/cmake/GpuGenericTargets*` changes |
| `APPL` | [applicability](lanes/applicability.md) | Graphs an engine accepts but cannot serve: reachable properties by version and schema, unread or loose gates, sibling drift, bypass paths, version raises and schema or floor changes, decline tests | A file under `dnn-providers/`, `projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/` or `projects/hipdnn/flatbuffers_sdk/schemas/` changes |
| `EXEC` | [execution-contract](lanes/execution-contract.md) | The execution contract: device or pinned host allocation and synchronization outside the variant pack and workspace, code-object loads and lazy first-use work in `execute()`, off-stream work, workspace read before write, and graph-capture support and its `SUPPORTS_GRAPH_CAPTURE` note | A production source or descriptor file under `dnn-providers/` or under `projects/hipdnn/` `backend/`, `frontend/`, `plugin_sdk/` or `data_sdk/` changes (not a test, fixture, sample or documentation file), or `projects/hipdnn/docs/PluginDevelopment.md` or `projects/hipdnn/docs/user-guides/how-to/capture-hipgraph.rst` changes |

`ORCH` (process findings you file), `SCOUT<k>`, `SYNTH` ([orient](lanes/orient.md)) and `VER`
([verify](lanes/verify.md)) are not partition choices. Merge two lanes into one agent when the
host's agent limit requires it; split a concern lane over ~4000 changed lines by area into
`<LANE><k>` (copy its packet and keep that area's files by hand). Then:

```bash
. <evidence dir>/r<N>/env.sh
partition.py plan [--sampled <file>]       # writes owners.tsv; edit it for judgment
partition.py gate                          # after every edit of owners.tsv
partition.py packets [--sampled <file>] --lanes TESTQ,TESTB,TIER,AUTH,... [--parent <PR number>]
ledger.py seed "$EVIDENCE" <N> --lane 'DEPS=N/A (no manifest or source changes)' --lane ...
```

`packets` writes `packets/<LANE>.md` ([lanes/common.md](lanes/common.md) *Context packet*) for
each lane of `owners.tsv` and each concern lane in `--lanes` (changed files in scope with their
`numstat` rows, areas and Orient paths; BUILD, DEPS, IMPACT, APPL, TIER and EXEC scope to their trigger files, and DESIGN to the non-documentation files; each prints
`<LANE>: no changed file in scope, N/A` when none; `DRIFT` adds `drift.txt` and prints
`DRIFT: N/A (<reason>)` when its trigger is `no` (give that reason to `seed` with `--lane`); `TESTQ` also lists its capture-harness files under **Capture harness**; every other concern lane takes all changed
files, so name only lanes whose trigger holds; `--parent` is the stack parent). In round 2 on,
write `range-diff.txt` and `affected.txt` first so the packets list them.

`ledger.py seed` creates `LEDGER.md` ([report.md](report.md)) in round 1; from round 2 it
appends this round's Coverage and Lanes tables and keeps every existing row (it fails on an
already seeded round). Coverage gets one row per changed file (`pending`); Lanes gets a `Ran`
row per packet and a row per `--lane NAME=<status text>`: give the reason for every `N/A`,
merge and split there (`merged into <LANE>`, `split by area`), and edit a `CORR` row's Status
by hand to record why a split was made. `LEDGER.md` holds only headings and tables; the
scripts reject any other line. Append `Lines: <total>` (the total printed by `gate`) to
`PIN.md`.

**Gate:** `partition.py gate` exits 0 only when each `numstat.txt` path is owned by exactly one
correctness lane (or by `DOCS`), every owned path is in `numstat.txt` and the owned lines sum
to the total (it prints `unowned:`, `owned twice:`, `not in numstat:` or `owned <n> of <m>
lines` otherwise, and `<n> files, <m> lines` always), and `packets` and `seed` exited 0.

## Fan out

Write `$EVIDENCE/r<N>/dispatch-context.md` once per round, before the first dispatch: the block
every agent shares.

```markdown
Env:       export SKILL=… EVIDENCE=… SCRATCH=… CLONE=… KNOWLEDGE=… REPO=… REPO_BASE=…
                  HEAD=… HEAD_SHORT=… BASE=… KEY=… TARGET=… TARGET_TIP=…   (absolute); <owner>/<repo>; PR <pr> | none
Approved:  <verbatim commands with architecture and walltime> | none
Builds:    every scratch configure (RUN, ROCK, VER) passes -DENABLE_CLANG_TIDY=OFF, and
           -DCMAKE_CXX_CLANG_TIDY= where the environment or preset sets it; each attempt sets
           its own TMPDIR (lanes/build-validate.md)
Agents:    <maximum concurrent agents>
Cores:     <CPU cores for builds and tests>
Mutation:  <host-provided recipe or wrapper command for mutating a built tree> | none
Scope:     <user's scope notes, e.g. areas being deprecated; "do not file findings in <area>"> | none
Hazard knowledge: <directory of engine-applicability hazard notes, distinct from $KNOWLEDGE> | none
Contract knowledge: <files or directories of execution-contract notes, comma-separated, distinct from $KNOWLEDGE> | none
```

`Agents:`, `Cores:`, `Mutation:`, `Scope:`, `Hazard knowledge:` and `Contract knowledge:` are inputs from the user or the host; the skill assumes no values. Dispatch each lane, scout, verifier and the
writer as its own fresh agent with shell and write access; fill this template as its first
message. Agents see only their dispatch: each begins by reading `dispatch-context.md`.

**Queue.** Run at most `Agents:` agents at once, in this priority order: `RUN` first, then `DRIFT`, then
`IMPACT` (its emitter builds every shipped variant twice), then the
longest lanes (largest `CORR<k>`, then `TESTQ`, then `DESIGN`), `DUP` and `DOCS` last. `RUN`, `DRIFT`, an approved
`ROCK` build, `ROCK`'s configure diff (`Build host: yes`), or any other lane that builds or mutates, run concurrently in their own `$SCRATCH` trees and
split `Cores:` between them while they overlap, `RUN` taking the larger share. `IMPACT`'s emitter does not
read `Cores:`: it builds the two sides on two concurrent workers, so count two cores against `Cores:` while it runs.

```markdown
Role:      <LANE> | SCOUT<k> | SYNTH | VER-<batch> | WRITER | DIGEST; round <N>; follow-up f<k> if any
Context:   read $EVIDENCE/r<N>/dispatch-context.md first (Env, Approved, Builds, Agents, Cores, Mutation, Scope, Hazard knowledge, Contract knowledge)
Read:      lanes, verifiers: $SKILL/lanes/common.md, findings.md, policy.md, then <brief path>.
           Scouts, SYNTH: lanes/common.md, lanes/orient.md. WRITER: report.md *REPORT.md*, policy.md.
           DIGEST: lanes/digest.md
Inputs:    under $EVIDENCE/r<N>/: PIN.md; pr/body.md or intent.md; CONTEXT.md and the area
           files for its areas (verifier: the areas of its findings' Where paths);
           packets/<LANE>.md; LEDGER.md rows in scope (round 2 on).
           Scout: area, slug, changed paths, prior area file or none. SYNTH: orient/*.md.
           Verifier: finding IDs and report paths; `versions.txt` (its `Version tip:` line is the live tip SHA the numbers were
           read at, which after a reopen can differ from PIN.md's `TARGET_TIP`). WRITER: LEDGER.md, verify/, PIN.md,
           pr/pr.json (title), CONTEXT.md, lanes/*.md (M-rule lines, RUN execution counts,
           ROCK not-run items). DIGEST: $SCRATCH/DIGEST/digest-input.md, REPORT.md, and
           r<N-1>/DIGEST.md (round 2 on, when present). `RUN`, `ROCK`, `AUTH`, `IMPACT`: the **Options and guards** and
           **Consumers** sections of `CONTEXT.md` and the area files. `EXEC`: the **Options and guards**
           section. Follow-up: the lane report
           path plus the approved request, decision or Handoff.
Output:    <exact file>; scratch $SCRATCH/<ID>/; first provisional ID <LANE>-p<n> (a follow-up
           continues its lane's numbering: <LANE>-p<n>, never <LANE>-f<k>-p<n>)
Overrides: anything that differs from dispatch-context.md for this agent (a narrower
           Approved command, its share of Cores) | none
Return:    at most 10 lines: IDs, tiers, one-line claims, STOP or approval requests.
           Scout, SYNTH, WRITER, DIGEST: 5 lines. Verifier: one `<ID>: <verdict> <tier>` per finding.
```

Put **Approval requests** to the user in one batch. A `STOP:` becomes a ledger row (kind
`process`, `OPEN`) and an open question. Do not wait for answers: record a pending approval
as `UNVERIFIED (approval pending)`, run every unblocked lane and verification, and let
blocked items wait. *Synthesize* then writes `REPORT.md` with `Closure: OPEN` listing what
waits; the answer resumes the round (*Iterate*, same head).

A follow-up dispatch (approved request, decision, Handoff) carries the lane's report path and
the item only, and writes `lanes/<LANE>-f<k>.md`, numbering IDs after the lane's last `p<n>`.

`AUTH`, `TESTQ`, `TIER`, `DRIFT`, `IMPACT`, `APPL` and `EXEC` run in the first fan-out without waiting for `RUN`. When `RUN` returns, dispatch
`AUTH-f1` with the `AUTH` and `RUN` report paths: it reconciles the claims and the
**Consumers** list against `RUN`'s executed counts ([lanes/author-testing.md](lanes/author-testing.md)).
When `TESTQ` wrote `M1: UNVERIFIED`, also dispatch `TESTQ-f1` with the `TESTQ` and `RUN` report paths: it settles M1 from
`RUN`'s regression-test runs ([lanes/test-quality.md](lanes/test-quality.md)). When `ROCK` wrote a `Timing-base:` line, also dispatch
`ROCK-f1` with the `ROCK` and `RUN` report paths: it projects each entry's per-shard time from `ROCK`'s CI baselines and `RUN`'s case
times ([lanes/therock.md](lanes/therock.md) section 6). When `TIER` wrote a `Tier:` line, also dispatch `TIER-f1` with the `TIER`, `RUN` and
`ROCK` report paths: it replaces the static costs with `RUN`'s case times ([lanes/test-tiers.md](lanes/test-tiers.md)). A lane's newest follow-up report wins when
`ledger.py mlines` reads an `M<n>:` line. Re-dispatch each follow-up that ran (`AUTH-f1`, `TESTQ-f1`, `ROCK-f1`, `TIER-f1`) when `RUN` is re-dispatched with an approval.

An agent that fails, times out or returns a non-conforming report twice is `FAILED
(<reason>)` in the Lanes table; split an over-large lane by area before the second attempt.
Its Coverage rows stay `pending`; you file an `ORCH` `process` finding at `IMPORTANT`
(`<lane> did not complete: <reason>`), listed under `Closure: OPEN`. A failed verifier's
findings are `UNVERIFIED`.

**Borrowed evidence and dropped lanes.** When `RUN` relies on author-supplied host logs
instead of running the tests, it compares the author's filter against the registered entries
(`ctest -N` on the same configuration, or the CMake registration) and lists every omitted one
as `UNVERIFIED`; for the host census, [lanes/build-validate.md](lanes/build-validate.md) names
the entries. A concern lane whose trigger holds but which is not run is not `N/A` or
`Findings: none` on that ground: it is `FAILED (dropped, <ORCH ID>)` in the Lanes table (the
ID `ledger.py ids` assigns), and its `ORCH` finding names the lane and its trigger. Once
*Iterate* records a human's `ACCEPTED-RISK` on that finding, edit the row by hand to `N/A
(dropped, <ORCH ID> ACCEPTED-RISK)`; until then it stays `FAILED`, so the round cannot close
and *Iterate* re-runs the lane.

**Gate:** every dispatched lane returned a conforming report ([findings.md](findings.md)
*Lane report*), `N/A` or `STOP:`, or is `FAILED`; `ledger.py coverage "$EVIDENCE" <N>` (it
copies each lane's read depth and tests into this round's Coverage rows) prints no `pending:`
row except one carried forward (edit it to `carried from r<M>` by hand) or owned by a `FAILED`
lane. An `ignored:` line names an owner lane's row that matched no changed file (a short path
or a grouped row) and why. Re-dispatch a non-conforming report once, naming the rule.

## Merge and verify

1. Collect each lane's `M<n>:` lines ([findings.md](findings.md) *Lane report*) with
   `ledger.py mlines "$EVIDENCE" <N>`: it prints one line per rule (the last line per rule
   wins; an `N/A` owner lane is a vacuous `PASS`), a `file ORCH process ...` line for each
   `FAIL` (`BLOCKING`) and `UNVERIFIED` (the tier [policy.md](policy.md) *M-rules* implies), and
   exits 1 when a lane that owns a rule has no such line (non-conforming). Write those filings,
   each `FAILED` lane's `ORCH` finding (a dropped lane's included) and each `STOP:` row into `$EVIDENCE/r<N>/lanes/ORCH.md` in the lane
   report format (`ORCH-p<n>`, Kind `process`).
2. `ledger.py ids "$EVIDENCE" <N>` assigns final `<LANE>-<n>` IDs (all `CORR<k>` share
   `CORR-<n>`), writes `ID-MAP.md` ([report.md](report.md) *Final IDs*) and adds a candidate
   row per finding; re-running keeps assigned IDs; it exits 1 when a report sits below a nested `r<k>/`
   directory, holds a finding block it cannot parse or `ID:` lines but no Findings section, cites a provisional ID no report of the round
   writes as a block, or reports a provisional ID not of the form `<LANE>-p<n>`.
   Cluster findings with the same location and claim, and those a verifier reported as
   `ORCH: cluster <ID> with <ID>` under **Handoffs**: `ledger.py cluster "$EVIDENCE" <N> <kept ID>
   <duplicate ID>...` sets each duplicate's `SUPERSEDED-BY` cell in `ID-MAP.md`, repoints cells
   and statuses that pointed at a duplicate, refuses a kept ID that is itself superseded, and
   reruns `ids`, which sets their status `SUPERSEDED-BY:<ID>`. `ledger.py coverage`
   re-copies read depth and tests after a follow-up.
3. Route **Handoffs** to a follow-up dispatch of the target lane or into the ledger as a
   candidate. A `SCOUT` handoff corrects an Orient file: edit a line in `orient/<slug>.md`
   and its published copy; for more, re-dispatch that scout, then `SYNTH`.
4. Send conflicting findings and each lane's own **Needs human decision** entries to the
   ledger's Open questions table (edit it by hand), citing [policy.md](policy.md) *Precedence*.
   A verifier's `Needs human decision:` line (`ledger.py verdicts` prints it as
   `needs-decision: <ID>: ...`) goes there too.

Verify every candidate with an agent that did not report it ([lanes/verify.md](lanes/verify.md)):
`BLOCKING` and `IMPORTANT` in batches of at most 10 per verifier, grouped by lane;
`SUGGESTION` and `FUTURE WORK` in batches of at most 30. Re-dispatch a verifier whose files
lack the fields in [findings.md](findings.md) *Verifier output*. Verify `VER` candidates (`verify/VER<batch>.md`) with
a different verifier. Send to a second verifier each `REFUTED` `BLOCKING` or `IMPORTANT`
finding and each verdict whose final tier is on the other side of the `IMPORTANT`/`SUGGESTION`
line from the reported tier ([findings.md](findings.md) *Verdicts*).

**Gate:** `ledger.py verdicts "$EVIDENCE" <N>` exits 0, which it does only when it prints no
`missing:` or `second verifier needed:` line. It sets verdict, status, final tier and (`PARTIAL`) the narrowed
claim on each ledger row from `verify/<ID>.md`; `verify/<ID>-2.md` replaces the first verdict
where it differs. Every candidate not `SUPERSEDED-BY` another has `verify/<ID>.md` (and
`<ID>-2.md` where a second verifier ran) and a ledger verdict. Dispatch the second verifier
for each `second verifier needed:` line and run it again; it exits 1 on any such line and
lists each non-conforming verify file for re-dispatch.

## Synthesize

Dispatch one `WRITER` for `REPORT.md` ([report.md](report.md) *REPORT.md*), or write it
yourself from the same inputs. Group the `OPEN` and `UNVERIFIED` findings by theme
into the fix list, ordered by tier then consequence; batch `SUGGESTION` and `FUTURE WORK` by
theme; fold M-rule failures into the **Verdict** and fix groups. The `M<n>:` lines come from
`TESTQ` (M1, M3), `TESTB` (M2) and `AUTH` (M4, M5); test execution for M1-M3 comes from `AUTH`.
List each human decision under **Decisions needed**. Set `Closure:` from `ledger.py counts
"$EVIDENCE" <N>`, which implements [SKILL.md](SKILL.md) *Completion*: it prints per-tier counts
and `Closure: OPEN; waiting: ...` or `Closure: CLOSED`. Every Open questions row and every
Decisions row with an empty Decision cell keeps `Closure: OPEN`; move an answered question
from Open questions into Decisions. Run `comments.py draft "$EVIDENCE" <N>` for `COMMENTS.md`
(needs `ID-MAP.md`): an `OPEN` or `UNVERIFIED` `BLOCKING` or `IMPORTANT` finding whose first
`Where` is `path:line` inside a changed hunk becomes an inline entry, every other one a
`## General` item; an `UNVERIFIED` one is marked `(UNVERIFIED: <verifier's Reason>)`. An `OPEN`
`SUGGESTION` or `FUTURE WORK` finding is its own `## General` item, below a `**<tier>: <kind>**`
line. Review and edit the
drafts. Generate the local plain-English digest ([report.md](report.md) *DIGEST.md*): run
`digest.py prepare "$EVIDENCE" <N> --out "$SCRATCH/DIGEST/digest-input.md"`. When it prints
`universe: 0 items`, run `digest.py write-empty "$EVIDENCE" <N>` (no extra agent). Otherwise
dispatch one fresh `DIGEST` agent ([lanes/digest.md](lanes/digest.md)) to write
`$EVIDENCE/r<N>/DIGEST.md` and pass `digest.py check "$EVIDENCE" <N>` (passing `--terms` when
a private terms file was provided). `DIGEST.md` is local-only: do not link it from `REPORT.md`
and do not publish it to the knowledge base. To turn the findings into curated, posted PR
comments after the user has discussed the round, hand off to
[hipdnn-review-comments](../hipdnn-review-comments/SKILL.md) with `findings:ledger:$EVIDENCE:<N>`.
Re-dispatch `LEAK` for
its output sweep ([lanes/leaks.md](lanes/leaks.md); output `$EVIDENCE/r<N>/lanes/LEAK-sweep.md`) before the user sees the report, digest or draft; redact each hit it reports in the output and in the published `$KNOWLEDGE` copy (the sweep reads both and fails when the copy is missing), then sweep again. Evidence subdirectories are local-only and not swept.
`comments.py check-sweep "$EVIDENCE" <N>` exits 0 only when the sweep says `Sweep: clean` and is newer than every file it read (including `DIGEST.md` when present); a later edit makes it stale.

**Gate:** every statement in `REPORT.md` traces to a ledger row or a lane report, its
`Closure:` line equals the `ledger.py counts` line, `digest.py check` exits 0, and
`comments.py check-sweep` exits 0.

## Iterate

Run `pin.py freshness --evidence "$EVIDENCE" --owner-repo <owner>/<repo> [--pr <pr>] [--reviewer <login>]`
to choose where to start. It prints one verdict: `stale: base branch changed` (the PR was
retargeted), `stale: head moved`, `new thread activity` (a comment by someone other than the
reviewer after the newest round's `Pinned:`) or `fresh`, in that priority, then `next: start
r<N+1>` or `next: reopen r<N>`; `N/A` when the review has no PR. For a round without `Pinned:`
(every round before this field, and a published-only round) pass `--prev-head <sha>`,
`--prev-pinned <time>` (a date alone is 00:00 UTC) and `--prev-target <branch>`; without a
target it skips the base check and says so. With no `PIN.md` the PR is unknown, so also pass
`--pr <pr>`, and `--reviewer <login>` when the newest round's `PIN.md` has no `Reviewer:`. Freshness
ignores movement of the target's tip; re-running `DRIFT`, `IMPACT` and the `API` lane's version step follows their own
rules below.

On a new head, start round N+1 at *Pin and intake*. In *Orient*, copy the previous round's
`orient/` and `CONTEXT.md`; scout an area the change adds and every area whose file's
`Describes` sha is not the new `$BASE` (the copied file is its prior file), then `SYNTH` again.
The affected files differ between the heads and belong to either round's change. The previous
round's file list comes from git, so a seeded round folder without `files.txt` works too:

```bash
. <evidence dir>/r<N>/env.sh
git -C "$CLONE" diff --name-only --no-renames <old-head> <new-head> | sort -u |
  comm -12 - <(git -C "$CLONE" diff --name-only --no-renames <old-base> <old-head> |
    cat - files.txt | sort -u) > affected.txt
```

Findings whose `Where` is in `affected.txt`, and every `process` finding, are affected. Re-run
each lane the delta touches, every lane `FAILED` earlier (closing its `ORCH` finding when it
completes), and always `AUTH` and `LEAK`: a new head brings new commits, PR text and CI runs.
Re-run `DRIFT` whenever the round's `drift.txt` says `Trigger: yes`: the target moves between rounds.
Re-run `IMPACT` whenever the round's pinned `TARGET_TIP` differs from the tip of its last run: its
merged view is computed against that tip and goes stale with it. Only *Pin and intake* records `TARGET_TIP`: a round
reopened on the same head keeps its pinned tip, so its `IMPACT` re-run does too. The `API` lane's version step is exempt:
it reads the live tip that the latest `versions.py fetch` wrote to `versions.txt`, never the pinned `TARGET_TIP`.
Re-run `APPL` whenever the round's delta changes a file under its trigger prefixes (an `APPL` lane that was `N/A` runs when a later head adds one).
Re-run `EXEC` whenever the round's delta changes a file in its trigger (an `EXEC` lane that was `N/A` runs when a later head adds one).
Re-run the `API` lane's version step (step 7, *Package versions*) every round and every reopen, as `AUTH` and `LEAK`
re-run, whether or not the delta touches a `version.json`, after a fresh `versions.py fetch`: the target can take a number
while the head stays the same. Round N+1 dispatches `API` whole (steps 1-7) when the delta touches a file in the `API`
trigger or `API` was `FAILED`, and for step 7 only otherwise (dispatched with `Overrides: step 7 only`). A step 7 only run writes the round's `API` lane file
(`lanes/<LANE>.md`, LANE = `API`) holding step 7's findings (`API-p<n>` counts from 1 in this round's report, per
[findings.md](findings.md)) and fresh `Version tip:` and `Release ref:` lines; the `API` lane's `LEDGER.md` Coverage
and Lanes rows are copied from the earlier round, marked `carried from r<M>`, and the two version lines are not carried.
Re-verify every affected `OPEN` or `UNVERIFIED` finding, and every finding in `reply-affected.txt`
(a reply by someone other than the reviewer on its linked thread), whatever its status. A lane not re-run carries forward
(Coverage and Lanes rows copied, marked `carried from r<M>`).

**Continuing a published review.** Earlier rounds may exist only as a published record that
someone else ran (`prior:<dir>`): a review folder holding `LEDGER.md` and `r<k>/` rounds,
without `PIN.md` or `files.txt`. Before *Pin and intake*, copy its `LEDGER*.md` and every
`r<k>/` into an empty `$EVIDENCE`, and leave the copies unchanged. `round:` then defaults to
the next round. Take the previous head and base from the record's round table or the newest
`REPORT.md` header; the record has no `Pinned:`, so pass its date to `pin.py freshness` (*Iterate*) and
to `pin.py init` as `--since`. Run `ledger.py counts "$EVIDENCE" <k>` on the newest round. For each
Open questions row the PR has since answered, ask the user and move the answer into Decisions,
or the new round cannot reach `Closure: CLOSED`. `(not published)` cells in the copies are
redactions; the scripts accept them.

On the same head, after a decision, approval, new evidence, new thread activity or to re-run a `FAILED` lane, reopen the round at *Merge and
verify*. First re-run `versions.py fetch` once (`python3 "$SKILL/scripts/versions.py" fetch --evidence "$EVIDENCE" --round <N>`),
with no `pin.py cleanup` and no `init`: the reopen keeps its pinned `TARGET_TIP` and `drift.txt`. When that `fetch` fails,
stop the reopen and report. Otherwise dispatch the step 7 only follow-up `API-f<k>` (with `Overrides: step 7 only`): it
writes its own lane file (`lanes/<LANE>.md`, LANE = `API-f<k>`) and never overwrites the `API` lane file, its finding IDs
continue after the lane's last `API-p<n>` (never `API-f<k>-p<n>`), it skips any SIGNAL row whose component and signal id the
same round's `$EVIDENCE/r<N>/lanes/API.md` already files as a finding (the key ignores the PROOF `numbers` line, which carries
the tip and differs between fetches), and any HUMAN row whose provider that file already lists under **Needs human decision**,
and its candidates are verified like any lane's.
Next, link any new `posted.tsv` (*Pin and intake*), then
`pin.py threads --evidence "$EVIDENCE" --round <N> --owner-repo <owner>/<repo> --pr <pr> [--reviewer <login>] [--since <time>]`
re-fetches the threads and refreshes `threads.md` and `reply-affected.txt`. A reply is new when it
came after `--since`, else after round `<N>`'s own `Pinned:`, so the reopened round's list holds the
replies since it was pinned; `--since` is required when round `<N>` has no `Pinned:`, and `--reviewer`
when its `PIN.md` has no `Reviewer:`, as in a published-only round. Then: record the decision, run the follow-ups, re-verify what it affects and repeat
*Synthesize*, updating the round's files in place.

Close a finding only when its proof ([findings.md](findings.md) *Proof per kind*) no longer
holds at the new head; author rationale alone closes it only as a human `ACCEPTED-RISK`. Record
the closure with `ledger.py set "$EVIDENCE" <N> <ID> FIXED@<sha> --class rerun|text-read|not-exercised --note <proof>`,
or `ledger.py set ... <ID> ACCEPTED-RISK --note <the human's decision>` (it also appends a
Decisions row); both set `Round closed`. `verdicts` never touches a `FIXED` or `ACCEPTED-RISK`
row, so when a later head breaks a closed finding, `ledger.py set ... <ID> OPEN` reopens it and
`verdicts` re-verifies it. Record other decisions and open questions as rows of the ledger's
Decisions and Open questions tables, by hand; an answered question moves from Open questions
into Decisions.

**Gate:** [SKILL.md](SKILL.md) *Completion*. On closing, `pin.py cleanup --evidence "$EVIDENCE"
--round <N>` removes the review worktrees under `$SCRATCH` (including the lanes'), the `fullclone` checkouts
`$SCRATCH/RUN/head`, `RUN/base`, `ROCK/src` and `DRIFT/merge`, and this review's refs (a head that exists only as a ref is lost); it keeps
`$EVIDENCE` and prints `removed <n> worktrees, <m> refs`.
